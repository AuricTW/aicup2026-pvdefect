"""TRAIN validation of the temperature index for pseudo-color frames, with a test-faithful simulation.
Simulation: train gray g (0..255) -> e18 test palette at luminance Y = Y0 + g/255*(Y1-Y0) (the 'Ylin' parametrization,
favoured by e19b: test luminance noise is ~constant across levels, arc-length predicts a 4x change) -> upstream JPEG
4:2:0 at quality QU (chroma blur) -> JPEG q95 4:4:4 (as test). QU is calibrated so that RMS to the curve (all module
pixels / flat pixels) matches test (16.4 / 5.2).
Indices compared, rule = rp99_img (b2/b4 definition, bbox of GT polygon, shrink 8%):
  gray (upper bound), npy (Iron Red nearest RGB: what built R), Ylin, nnarc (nearest curve point, arc position).
Reports per-group oracle F1, top-K-with-known-count F1 and LOGO F1 (threshold from other groups) for G02/G03/G04.
Fidelity check: share of module pixels whose npy index falls in 128-143 / 208-223 (test: almost none)."""
import io, json, sys, numpy as np, cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(HERE))
from pvdefect.experiment_budget import require_space
from b2_train_features import inv_lut, module_feats, bbox_pts, groups, TR
from e18_true_palette import dense_curve, flat_pixels, W
from e19_test_index_rules import idx_Ylin, idx_nnarc, Yc, curve
TRC = cKDTree(dense_curve(curve))
Yg = Yc[0] + np.arange(256) / 255 * (Yc[-1] - Yc[0])
PAL = np.stack([np.interp(Yg, Yc, curve[:, k]) for k in range(3)], 1)          # gray -> RGB (Ylin truth)

def jpeg(a, q, sub):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'JPEG', quality=q, subsampling=sub); b.seek(0)
    return np.asarray(Image.open(b).convert('RGB'))

def simulate(gray, fg, qu):
    col = np.clip(np.round(PAL[gray]), 0, 255).astype(np.uint8); col[~fg] = 0
    return jpeg(jpeg(col, qu, 2), 95, 0)

def rms_stats(syn):
    p, f = flat_pixels(syn.astype(np.float32))
    d, _ = TRC.query(p); return float(np.sqrt((d ** 2).mean())), float(np.sqrt((d[f] ** 2).mean()))

def f1_best(s, y):
    o = np.argsort(-s); tp = np.cumsum(y[o]); k = np.arange(1, len(s) + 1); f = 2 * tp / (k + y.sum()); i = int(np.argmax(f)); return f[i], s[o][i]
def f1_at(s, y, t): sel = s >= t; return 2 * (sel & y).sum() / max(sel.sum() + y.sum(), 1)
def f1_topk(s, y): k = int(y.sum()); o = np.argsort(-s)[:k]; return 2 * y[o].sum() / (2 * k) if k else np.nan

if __name__ == '__main__':
    require_space(HERE, 20_000_000)
    items = sorted(groups.items())
    def load(fid):
        rgb = np.asarray(Image.open(TR / f'IR/image/{fid}.jpg').convert('RGB')); return rgb[..., 0], rgb.max(2) > 4
    # 1) calibrate upstream quality on every 15th frame of G02-G04
    cal = [fid for fid, g in items if g in ('G02', 'G03', 'G04')][::15]
    calib = {}
    for qu in (40, 55, 70, 85):
        st = np.array([rms_stats(simulate(*load(f), qu)) for f in cal]); calib[qu] = st.mean(0).round(2).tolist()
    print('calibration (all, flat) RMS vs test (16.4, 5.2):', calib, flush=True)
    QU = min(calib, key=lambda q: abs(calib[q][0] - 16.4) + abs(calib[q][1] - 5.2))
    print('chosen upstream quality', QU, flush=True)
    rows = []; gap = np.zeros(2); tot = 0
    for n, (fid, g) in enumerate(items):
        gray, fg = load(fid); syn = simulate(gray, fg, QU); sfg = syn.max(2) > 4
        lab = json.load(open(TR / f'IR/label/{fid}.json', encoding='utf-8'))
        npy = inv_lut(syn).astype(np.float32)
        reps = {'gray': (gray.astype(np.float32), fg), 'npy': (npy, sfg), 'Ylin': (idx_Ylin(syn), sfg), 'nnarc': (idx_nnarc(syn), sfg)}
        if g in ('G02', 'G03', 'G04'):
            v = npy[sfg]; gap += [((v >= 128) & (v <= 143)).sum(), ((v >= 208) & (v <= 223)).sum()]; tot += len(v)
        fr = []
        for s in lab['shapes']:
            if s['label'] not in ('solar_panel', 'hotspot') or len(s['points']) < 2: continue
            fs = {r: module_feats(v, f, bbox_pts(s['points']), 0.08) for r, (v, f) in reps.items()}
            if any(x is None for x in fs.values()): continue
            fr.append([fid, g, s['label'] == 'hotspot'] + [fs[r][3] - fs[r][1] for r in reps])
        if fr:
            for c in range(3, 3 + len(reps)):
                med = np.median([r[c] for r in fr])
                for r in fr: r[c] -= med
        rows += fr
        if n % 300 == 0: print('train', n, flush=True)
    names = ['gray', 'npy', 'Ylin', 'nnarc']
    G = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows]); S = {r: np.array([x[3 + i] for x in rows]) for i, r in enumerate(names)}
    np.savez_compressed(HERE / 'e20_train_sim.npz', fid=np.array([r[0] for r in rows]), group=G, y=y, **S)
    rep = dict(upstream_quality=QU, calibration=calib, npy_gap_share_128_143_208_223=(gap / max(tot, 1)).round(4).tolist(), results={})
    for r in names:
        v = S[r]; held = {}
        for gg in ('G01', 'G02', 'G03', 'G04'):
            _, t = f1_best(v[G != gg], y[G != gg]); held[gg] = round(float(f1_at(v[G == gg], y[G == gg], t)), 3)
        orc = {gg: round(float(f1_best(v[G == gg], y[G == gg])[0]), 3) for gg in ('G02', 'G03', 'G04')}
        tk = {gg: round(float(f1_topk(v[G == gg], y[G == gg])), 3) for gg in ('G02', 'G03', 'G04')}
        rep['results'][r] = dict(LOGO=held, LOGO_mean_G02_04=round(float(np.mean([held[x] for x in ('G02', 'G03', 'G04')])), 3), oracle=orc, topK=tk)
        print(f'{r:6s} LOGO {held} mean {rep["results"][r]["LOGO_mean_G02_04"]}  oracle {orc}  topK {tk}', flush=True)
    print('npy index gap share (test ~0):', rep['npy_gap_share_128_143_208_223'])
    json.dump(rep, open(HERE / 'e20_train_sim.json', 'w', encoding='utf-8'), indent=1)
