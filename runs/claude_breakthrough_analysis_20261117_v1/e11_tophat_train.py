"""TRAIN validation of the 'tophat' hotspot signal suggested by e9/e10 (group-level fit to official scores).
Same definition as b10 on test: inside each module bbox shrunk by 8% (non-black pixels), white top-hat with an elliptical
structuring element of size min(crop)/3, then the 99.5th percentile (th995). Computed on gray and on synthetic Iron-Red
index (JPEG q85, like test). Reports leave-one-group-out F1 (threshold chosen on the other groups) for raw th995 and the
per-image-normalised version, next to rp99_img (gray 0.725 / syn 0.631 mean G02-G04)."""
import json, io, sys, numpy as np, cv2
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(HERE))
from pvdefect.experiment_budget import require_space
from b2_train_features import inv_lut, LUT, groups, TR

def th995(val, fg, pts, shrink=0.08):
    a = np.asarray(pts, float); x0, y0 = np.floor(a.min(0)).astype(int); x1, y1 = np.ceil(a.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, val.shape[1]), min(y1, val.shape[0]); w, h = x1 - x0, y1 - y0
    if w < 6 or h < 6: return None
    mx, my = max(1, int(shrink * w)), max(1, int(shrink * h))
    crop = val[y0 + my:y1 - my, x0 + mx:x1 - mx].astype(np.float32); m = fg[y0 + my:y1 - my, x0 + mx:x1 - mx]
    if m.sum() < 20: return None
    se = max(3, int(round(min(crop.shape) / 3)) | 1)
    t = cv2.morphologyEx(np.where(m, crop, 0).astype(np.float32), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se, se)))
    t[~m] = 0; v = crop[m]
    return float(np.percentile(t[m], 99.5)), float(np.percentile(v, 99) - np.median(v))

def f1_best(s, y):
    o = np.argsort(-s); tp = np.cumsum(y[o]); k = np.arange(1, len(s) + 1); f = 2 * tp / (k + y.sum()); i = int(np.argmax(f)); return f[i], s[o][i]
def f1_at(s, y, t): sel = s >= t; return 2 * (sel & y).sum() / max(sel.sum() + y.sum(), 1)

if __name__ == '__main__':
    require_space(HERE, 20_000_000)
    rows = []
    for n, (fid, g) in enumerate(sorted(groups.items())):
        lab = json.load(open(TR / f'IR/label/{fid}.json', encoding='utf-8'))
        rgb = np.asarray(Image.open(TR / f'IR/image/{fid}.jpg').convert('RGB')); gray = rgb[..., 0]; fg = rgb.max(2) > 4
        col = LUT[gray]; col[~fg] = 0; buf = io.BytesIO(); Image.fromarray(col).save(buf, 'JPEG', quality=85); buf.seek(0)
        syn = np.asarray(Image.open(buf).convert('RGB')); sidx = inv_lut(syn); sfg = syn.max(2) > 4
        for s in lab['shapes']:
            if s['label'] not in ('solar_panel', 'hotspot') or len(s['points']) < 2: continue
            a, b = th995(gray, fg, s['points']), th995(sidx, sfg, s['points'])
            if a is None or b is None: continue
            rows.append((fid, g, s['label'] == 'hotspot', a[0], a[1], b[0], b[1]))
        if n % 200 == 0: print('train', n, flush=True)
    fid = np.array([r[0] for r in rows]); G = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    F = {'gray_th': np.array([r[3] for r in rows]), 'gray_rp99': np.array([r[4] for r in rows]),
         'syn_th': np.array([r[5] for r in rows]), 'syn_rp99': np.array([r[6] for r in rows])}
    for k in list(F):
        v = F[k]; nv = np.empty_like(v)
        for f in np.unique(fid): m = fid == f; nv[m] = v[m] - np.median(v[m])
        F[k + '_img'] = nv
    np.savez_compressed(HERE / 'e11_train.npz', fid=fid, group=G, y=y, **F)
    print('modules', len(y), 'hotspots', int(y.sum()))
    for k, v in F.items():
        held = {}
        for g in ('G01', 'G02', 'G03', 'G04'):
            _, t = f1_best(v[G != g], y[G != g]); held[g] = round(f1_at(v[G == g], y[G == g], t), 3)
        orc = {g: round(f1_best(v[G == g], y[G == g])[0], 3) for g in ('G02', 'G03', 'G04')}
        print(f'{k:14s} LOGO mean(G02-04)={np.mean([held[g] for g in ("G02", "G03", "G04")]):.3f} {held}  per-group oracle {orc}', flush=True)
