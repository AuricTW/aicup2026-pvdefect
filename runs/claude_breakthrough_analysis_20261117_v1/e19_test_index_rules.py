"""Rule score rp99_img (module q99 - q50 inside the 8%-shrunk bbox, minus frame median; same as b2/b4/b5) on the 200
pseudo-color test frames under four temperature indices:
  npy   : nearest Iron Red npy LUT entry (what R = submitted set was built from)
  Ylin  : luminance, linearly rescaled to 0..255 over the e18 curve's luminance range
  arc   : luminance -> arc-length position on the e18 curve (0..255)
  nnarc : nearest RGB point on the e18 curve, arc-length position (shows the cost of chroma blur vs luminance read-out)
Modules / geometry = V_AGN_reasonU submission (current best). Saves e19_test_rules.npz; prints rank agreement and
top-1138 overlap with R."""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(HERE))
from b2_train_features import inv_lut, module_feats, bbox_pts
from e18_true_palette import dense_curve, W
TE = P / 'data/official/9_30_release/9_30_test_set'
pal = np.load(HERE / 'e18_palette.npz'); curve, Yc, arc = pal['curve'], pal['Yc'], pal['arc']
Yc_u, ui = np.unique(Yc, return_index=True)
def idx_Ylin(rgb): Y = rgb.astype(np.float32) @ W; return np.clip((Y - Yc[0]) / (Yc[-1] - Yc[0]), 0, 1) * 255
def idx_arc(rgb): Y = rgb.astype(np.float32) @ W; return np.interp(Y, Yc_u, arc[ui]) / arc[-1] * 255
dc = dense_curve(curve); dc_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dc, axis=0), axis=1))]; TRC = cKDTree(dc)
def idx_nnarc(rgb):
    _, i = TRC.query(rgb.reshape(-1, 3).astype(np.float32)); return (dc_arc[i] / dc_arc[-1] * 255).reshape(rgb.shape[:2])
IDX = {'npy': lambda r: inv_lut(r).astype(np.float32), 'Ylin': idx_Ylin, 'arc': idx_arc, 'nnarc': idx_nnarc}

if __name__ == '__main__':
    sub = json.load(open(HERE / 'V_AGN_reasonU_submission.json', encoding='utf-8'))
    cm = json.load(open(HERE / 'ir_color_map.json', encoding='utf-8'))
    rows = []
    for k in sorted(x for x, c in cm.items() if c):
        rgb = np.asarray(Image.open(TE / k).convert('RGB')); fg = rgb.max(2) > 4
        vals = {n: f(rgb) for n, f in IDX.items()}
        fr = []
        for j, o in enumerate(sub[k]):
            if o['label'] not in ('solar_panel', 'hotspot'): continue
            fs = {n: module_feats(v, fg, bbox_pts(o['points']), 0.08) for n, v in vals.items()}
            if any(f is None for f in fs.values()): continue
            fr.append([k, j, o['label'] == 'hotspot'] + [fs[n][3] - fs[n][1] for n in IDX])
        for c in range(3, 3 + len(IDX)):
            med = np.median([r[c] for r in fr])
            for r in fr: r[c] -= med
        rows += fr
    R = np.array([r[2] for r in rows]); S = {n: np.array([r[3 + i] for r in rows]) for i, n in enumerate(IDX)}
    print('modules', len(rows), 'R', int(R.sum()))
    names = list(IDX)
    for a in names:
        print(a, ' '.join(f'rho({b})={spearmanr(S[a], S[b])[0]:.3f}' for b in names if b != a))
    K = int(R.sum()); top = {n: set(np.argsort(-S[n])[:K]) for n in names}; r = set(np.where(R)[0])
    for n in names: print(f'top{K}({n}) & R = {len(top[n] & r)}', ' '.join(f'&{m}={len(top[n] & top[m])}' for m in names if m != n))
    np.savez_compressed(HERE / 'e19_test_rules.npz', key=np.array([r_[0] for r_ in rows]), j=np.array([r_[1] for r_ in rows]), R=R, **S)
