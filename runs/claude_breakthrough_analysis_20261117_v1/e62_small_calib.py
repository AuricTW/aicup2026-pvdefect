"""11/24 P4 (Public validation of the #38 method): label-free proxy calibration on TRAIN small-scene IR frames (< 60 GT
modules; 812 frames, all non-dense groups). Methods per frame: PRB (official baseline boxes, yolo2dets rules), PRBgeom (PRB +
geom_poly = what the test file has), Yall / Yf0 (YOLO IR quads, conf >= 0.4, class-agnostic NMS). True module TIoU-F1
(README section 5, class-agnostic) pooled per group, and per-frame diag (e56). Proxy refit on these frames; error of the
(Yall - PRBgeom) difference -> margin = mean + 2 SD. Writes e62_small_calib.json (+ per-frame rows in e62_small_rows.json)."""
import json, sys, numpy as np, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import geom_poly
from e56_dense_geom_labelfree import diag
from e53_dense_geom import poly, score_image, TR, GRP, NAMES
TH = 0.4
def f1(t): return 2 * (t[0] / t[1]) * (t[2] / t[3]) / ((t[0] / t[1]) + (t[2] / t[3])) if t[0] > 0 and t[2] > 0 else 0.
def prb(s, W, H):
    objs = []
    for line in open(HERE / 'e62_prb/det/labels' / f'{s}.txt') if (HERE / 'e62_prb/det/labels' / f'{s}.txt').exists() else []:
        v = line.split(); lab = NAMES[int(float(v[0]))]; c = float(v[5])
        if lab not in ('solar_panel', 'hotspot') or c < 0.25: continue
        xc, yc, w, h = map(float, v[1:5]); x0, x1 = max(0., (xc - w / 2) * W), min(W, (xc + w / 2) * W); y0, y1 = max(0., (yc - h / 2) * H), min(H, (yc + h / 2) * H)
        if x1 - x0 >= 1 and y1 - y0 >= 1: objs.append((lab, (x0, y0, x1, y1)))
    iou = lambda a, b: (lambda i: i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i))(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    an = [b for l, b in objs if l == 'hotspot']
    return [b for l, b in objs if not (l == 'solar_panel' and any(iou(b, a) >= .5 for a in an))]
if __name__ == '__main__':
    Y = json.load(open(HERE / 'e62_yolo_trainsmall.json')); rows = []; acc = collections.defaultdict(lambda: np.zeros(4))
    for s in open(HERE / 'vm4090/train_small_list.txt').read().split():
        L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); W, H = L['imageWidth'], L['imageHeight']; g = GRP[s]
        G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]
        img = TR / 'image' / f'{s}.jpg'; bx = prb(s, W, H); info = geom_poly.mask_info(img, 4)
        B = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in bx]
        M = {'PRB': B, 'PRBgeom': [geom_poly.convert(p, info)[0] for p in B], 'Yall': [o[2] for o in Y['all'][s] if o[1] >= TH], 'Yf0': [o[2] for o in Y['f0'][s] if o[1] >= TH]}
        r = {'s': s, 'g': g, 'ngt': len(G)}
        for m, sh in M.items():
            t = np.array(score_image(G, [p for p in (poly(q) for q in sh) if p is not None])); acc[(m, g)] += t; acc[(m, 'ALL')] += t
            r[m] = dict(f1=f1(t), d=(diag(img, sh).tolist() if sh else [0., 0., 1.]), n=len(sh))
        rows.append(r)
    rep = {'pooled_F1': {}}
    for g in sorted({r['g'] for r in rows}) + ['ALL']:
        rep['pooled_F1'][g] = {m: round(f1(acc[(m, g)]), 4) for m in ('PRB', 'PRBgeom', 'Yall', 'Yf0')}; rep['pooled_F1'][g]['frames'] = sum(1 for r in rows if r['g'] == g) if g != 'ALL' else len(rows)
        print(g, rep['pooled_F1'][g])
    X = np.array([np.r_[1, r[m]['d']] for r in rows for m in ('PRB', 'PRBgeom', 'Yall', 'Yf0')]); F = np.array([r[m]['f1'] for r in rows for m in ('PRB', 'PRBgeom', 'Yall', 'Yf0')])
    coef = np.linalg.lstsq(X, F, rcond=None)[0]; rep['coef_small'] = coef.round(3).tolist(); rep['r_small'] = round(float(np.corrcoef(X @ coef, F)[0, 1]), 3)
    cd = np.array(json.load(open(HERE / 'e60_proxy_margin.json'))['coef']); rep['r_with_dense_coef'] = round(float(np.corrcoef(X @ cd, F)[0, 1]), 3)
    for name, c in (('small', coef), ('dense', cd)):
        e = np.array([(np.r_[1, r['Yall']['d']] - np.r_[1, r['PRBgeom']['d']]) @ c - (r['Yall']['f1'] - r['PRBgeom']['f1']) for r in rows])
        ok = np.array([(np.r_[1, r['Yall']['d']] - np.r_[1, r['PRBgeom']['d']]) @ c > 0 for r in rows]) == np.array([r['Yall']['f1'] > r['PRBgeom']['f1'] for r in rows])
        big = np.array([abs(r['Yall']['f1'] - r['PRBgeom']['f1']) >= 0.02 for r in rows])
        rep[f'err_Yall_minus_PRBgeom_{name}'] = dict(mean=round(float(e.mean()), 4), sd=round(float(e.std()), 4), sign_agree_dF_ge_002=[int(ok[big].sum()), int(big.sum())])
        print(name, rep[f'err_Yall_minus_PRBgeom_{name}'])
    rep['margin_small'] = round(float(rep['err_Yall_minus_PRBgeom_small']['mean'] + 2 * rep['err_Yall_minus_PRBgeom_small']['sd']), 4)
    print('coef_small', rep['coef_small'], 'r', rep['r_small'], 'r(dense coef)', rep['r_with_dense_coef'], 'margin_small', rep['margin_small'])
    json.dump(rep, open(HERE / 'e62_small_calib.json', 'w'), indent=1); json.dump(rows, open(HERE / 'e62_small_rows.json', 'w'))
