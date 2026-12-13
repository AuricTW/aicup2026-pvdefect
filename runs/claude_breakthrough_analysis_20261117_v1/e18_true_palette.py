"""Recover the palette actually used on the 200 pseudo-color test IR frames, from test pixels alone (no labels).
Finding (11/20): test colours lie on ONE smooth global 1-D curve (flat regions RMS ~5 to it); the large residuals of e15
(RMS ~31 to Iron Red npy) come from (a) a different palette shape (FLIR-ironbow-like: purple -> red -> orange -> yellow
-> white) and (b) chroma blur at edges (upstream 4:2:0-like). Luminance is strictly monotone along the curve and is
full-resolution, so index = position-on-curve read from luminance is robust to the chroma blur, whereas nearest-RGB
inversion (what the rule used so far) is corrupted exactly at small bright spots.
Outputs e18_palette.npz: curve (median RGB of flat pixels per luminance bin), Y of each curve point, arc length."""
import json, sys, numpy as np, cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P))
from pvdefect.experiment_budget import require_space
TE = P / 'data/official/9_30_release/9_30_test_set'
W = np.array([0.299, 0.587, 0.114], np.float32)

def flat_pixels(im, ero=5, flat_q=30):
    fg = im.max(2) > 20
    fg = cv2.erode(fg.astype(np.uint8), np.ones((ero, ero))) > 0
    Y = im @ W
    gm = np.hypot(cv2.Sobel(Y, cv2.CV_32F, 1, 0), cv2.Sobel(Y, cv2.CV_32F, 0, 1))
    g = gm[fg]; return im[fg], g < np.percentile(g, flat_q)

def dense_curve(c, n=2048):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, c[:, k]) for k in range(3)], 1)

if __name__ == '__main__':
    require_space(HERE, 5_000_000)
    cm = json.load(open(HERE / 'ir_color_map.json', encoding='utf-8'))
    ks = [k for k, c in sorted(cm.items()) if c]
    rng = np.random.default_rng(0); fl, al = [], []
    for k in ks:
        im = np.asarray(Image.open(TE / k).convert('RGB')).astype(np.float32)
        p, f = flat_pixels(im)
        fl.append(p[f][rng.choice(f.sum(), min(f.sum(), 4000), replace=False)])
        al.append(p[rng.choice(len(p), min(len(p), 4000), replace=False)])
    fl, al = np.concatenate(fl), np.concatenate(al)
    Yf = fl @ W
    edges = np.quantile(Yf, np.linspace(0, 1, 161))
    curve = np.array([np.median(fl[(Yf >= a) & (Yf <= b)], 0) for a, b in zip(edges[:-1], edges[1:])])
    # enforce monotone luminance along the curve (it already is; guard against ties)
    Yc = np.maximum.accumulate(curve @ W)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    tr = cKDTree(dense_curve(curve))
    df, _ = tr.query(fl); da, _ = tr.query(al)
    ref = np.load(P / '_runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy').astype(np.float32)
    dr, _ = cKDTree(ref).query(al)
    rep = dict(n_frames=len(ks), rms_flat_to_curve=float(np.sqrt((df ** 2).mean())), rms_all_to_curve=float(np.sqrt((da ** 2).mean())),
               rms_all_to_ironred_npy=float(np.sqrt((dr ** 2).mean())), Y_range=[float(Yc[0]), float(Yc[-1])],
               curve_every_16=np.round(curve[::16]).tolist())
    # per-frame flat RMS: a second palette would show up as an outlier frame
    pf = []
    for k in ks[::4]:
        im = np.asarray(Image.open(TE / k).convert('RGB')).astype(np.float32); p, f = flat_pixels(im)
        d, _ = tr.query(p[f]); pf.append(float(np.sqrt((d ** 2).mean())))
    rep['per_frame_flat_rms_p50_p90_max'] = [float(np.percentile(pf, q)) for q in (50, 90, 100)]
    np.savez_compressed(HERE / 'e18_palette.npz', curve=curve, Yc=Yc, arc=arc)
    json.dump(rep, open(HERE / 'e18_palette.json', 'w', encoding='utf-8'), indent=1)
    print(json.dumps(rep, indent=1))
