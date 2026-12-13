"""Separate the two factors that Z_Ylin1138 changed at once:
  (1) READ-OUT: nearest-RGB (corrupted by chroma blur at edges / small bright spots) vs luminance (full resolution);
  (2) PARAMETRIZATION of the curve (which monotone index is linear in temperature) -- NOT identifiable from test pixels
      (e22: noise-profile shapes of Ylin- and arc-truth simulations both fit the test profile poorly; corr 0.50 vs 0.29).
Indices, all read from luminance through the e18 curve:
  Ynpy : the Iron Red npy index of each curve point (= the parametrization R was built with)  -> factor (1) only
  Ylin : luminance linear; Ymid : average of normalized Ylin and arc; arc : arc length       -> factor (2) steps
White-end stretch (index change Y 215-245 / Y 150-180): npy 0.86, Ylin 1.00, arc 2.53.
Test: rp99_img (8%-shrunk bbox, frame median subtracted) for each; top-1138 overlaps with R. Saves e23_test_rules.npz.
Train sim (G02-G04, e20 chain, truth = Ylin and truth = arc): top-K F1 for npyRGB vs Ynpy vs Ylin vs arc read-outs."""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(HERE))
from pvdefect.experiment_budget import require_space
from b2_train_features import inv_lut, module_feats, bbox_pts, groups, TR
from e20_train_sim import jpeg
TE = P / 'data/official/9_30_release/9_30_test_set'
W = np.array([0.299, 0.587, 0.114], np.float32)
pal = np.load(HERE / 'e18_palette.npz'); curve, Yc, arc = pal['curve'], pal['Yc'], pal['arc']
Yu, ui = np.unique(Yc, return_index=True)
npyc = inv_lut(np.clip(np.round(curve), 0, 255).astype(np.uint8)[None])[0].astype(float)
nrm = lambda v: (v - v[0]) / (v[-1] - v[0])
PARAM = {'Ynpy': nrm(npyc), 'Ylin': nrm(Yc), 'arc': nrm(arc)}
PARAM['Ymid'] = 0.5 * (PARAM['Ylin'] + PARAM['arc'])
def read(rgb, name): return np.interp(rgb.astype(np.float32) @ W, Yu, PARAM[name][ui]) * 255
NAMES = ['Ynpy', 'Ylin', 'Ymid', 'arc']

def f1_topk(s, y): k = int(y.sum()); o = np.argsort(-s)[:k]; return 2 * y[o].sum() / (2 * k) if k else float('nan')

if __name__ == '__main__':
    require_space(HERE, 10_000_000)
    sub = json.load(open(HERE / 'V_AGN_reasonU_submission.json', encoding='utf-8'))
    d19 = np.load(HERE / 'e19_test_rules.npz'); key, J, R = d19['key'], d19['j'], d19['R']
    S = {n: np.zeros(len(key)) for n in NAMES}
    for k in np.unique(key):
        rgb = np.asarray(Image.open(TE / str(k)).convert('RGB')); fg = rgb.max(2) > 4
        vals = {n: read(rgb, n) for n in NAMES}; m = np.where(key == k)[0]
        for n in NAMES:
            v = np.array([(lambda f: f[3] - f[1])(module_feats(vals[n], fg, bbox_pts(sub[str(k)][int(J[i])]['points']), 0.08)) for i in m])
            S[n][m] = v - np.median(v)
    np.savez_compressed(HERE / 'e23_test_rules.npz', key=key, j=J, R=R, npy=d19['npy'], **S)
    K = int(R.sum()); top = {n: set(np.argsort(-s)[:K]) for n, s in dict(npy=d19['npy'], **S).items()}
    print('test top%d overlaps:' % K)
    for a in top: print(f'  {a:5s}', ' '.join(f'{b}={len(top[a] & top[b])}' for b in top if b != a), f' rho(npy)={spearmanr(dict(npy=d19["npy"], **S)[a], d19["npy"])[0]:.3f}', flush=True)
    # ---- train simulation under two truths ----
    rep = {}
    TRUTH = {t: np.stack([np.interp(np.arange(256) / 255, PARAM[t], curve[:, c]) for c in range(3)], 1) for t in ('Ylin', 'arc')}
    for t, L in TRUTH.items():
        rows = []
        for fid, g in sorted(groups.items()):
            if g not in ('G02', 'G03', 'G04'): continue
            rgb = np.asarray(Image.open(TR / f'IR/image/{fid}.jpg').convert('RGB')); gray, fg = rgb[..., 0], rgb.max(2) > 4
            col = np.clip(np.round(L[gray]), 0, 255).astype(np.uint8); col[~fg] = 0
            syn = jpeg(jpeg(col, 85, 2), 95, 0); sfg = syn.max(2) > 4
            reps = {'npyRGB': inv_lut(syn).astype(np.float32), **{n: read(syn, n) for n in NAMES}}
            lab = json.load(open(TR / f'IR/label/{fid}.json', encoding='utf-8')); fr = []
            for s in lab['shapes']:
                if s['label'] not in ('solar_panel', 'hotspot') or len(s['points']) < 2: continue
                fs = [module_feats(v, sfg, bbox_pts(s['points']), 0.08) for v in reps.values()]
                if any(x is None for x in fs): continue
                fr.append([g, s['label'] == 'hotspot'] + [x[3] - x[1] for x in fs])
            if fr:
                a = np.array([r[2:] for r in fr], float); a -= np.median(a, 0)
                rows += [[r[0], r[1]] + list(x) for r, x in zip(fr, a)]
        G = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows], bool); names = list(reps)
        rep[t] = {n: {g: round(float(f1_topk(np.array([r[2 + i] for r in rows])[G == g], y[G == g])), 3) for g in ('G02', 'G03', 'G04')} for i, n in enumerate(names)}
        print('truth', t, json.dumps(rep[t]), flush=True)
    json.dump(rep, open(HERE / 'e23_train_sim.json', 'w'), indent=1)
