"""11/25 P5: EO solar geometry. TRAIN EO (1046 frames): official PRB (yolo2dets rules: conf >= 0.25, EO classes solar/crack,
solar overlapping a crack IoU >= 0.5 dropped), PRBgeom (+ geom_poly, EO mask threshold 12 = current test file), Yall / Yf0
(YOLO11m-seg EO quads, conf >= 0.4, class-agnostic NMS; f0 held out G01+G02). True class-agnostic module TIoU-F1 (README 5)
pooled per group; per-frame label-free diag (black_in, overlap, uncovered; black = max channel <= 12). Proxy refit on EO; error of
(Yall - PRBgeom) -> margin = mean + 2 SD. Writes e66_eo_calib.json and e66_eo_rows.json."""
import json, sys, numpy as np, cv2, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import geom_poly
from e53_dense_geom import poly, score_image, GRP, P
TR = P / 'data/official/9_16_train_set/train/EO'; NAMES = ['crack', 'hotspot', 'solar_panel']; TH = 0.4; THR = 12
def f1(t): return 2 * (t[0] / t[1]) * (t[2] / t[3]) / ((t[0] / t[1]) + (t[2] / t[3])) if t[0] > 0 and t[2] > 0 else 0.
def diag(fg, shapes):
    H, W = fg.shape; cnt = np.zeros((H, W), np.int16); allp = []
    for pts in shapes:
        a = np.asarray(pts, float)
        if len(a) == 2: a = np.array([[a[0, 0], a[0, 1]], [a[1, 0], a[0, 1]], [a[1, 0], a[1, 1]], [a[0, 0], a[1, 1]]])
        a = np.round(a).astype(np.int32); a[:, 0] = a[:, 0].clip(0, W - 1); a[:, 1] = a[:, 1].clip(0, H - 1); allp.append(a)
        x0, y0 = a.min(0); x1, y1 = a.max(0); loc = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); cv2.fillPoly(loc, [a - [x0, y0]], 1); cnt[y0:y1 + 1, x0:x1 + 1] += loc
    if not allp: return np.array([0., 0., 1.])
    cov = cnt > 0; hull = np.zeros((H, W), np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(allp))], 1); hull = hull > 0
    return np.array([(cnt * ~fg).sum() / max(cnt.sum(), 1), (cnt >= 2).sum() / max(cov.sum(), 1), (fg & hull & ~cov).sum() / max((fg & hull).sum(), 1)])
def prb(lbl, W, H):
    objs = []
    for line in open(lbl) if lbl.exists() else []:
        v = line.split(); lab = NAMES[int(float(v[0]))]; c = float(v[5])
        if lab not in ('solar_panel', 'crack') or c < 0.25: continue
        xc, yc, w, h = map(float, v[1:5]); x0, x1 = max(0., (xc - w / 2) * W), min(W, (xc + w / 2) * W); y0, y1 = max(0., (yc - h / 2) * H), min(H, (yc + h / 2) * H)
        if x1 - x0 >= 1 and y1 - y0 >= 1: objs.append((lab, (x0, y0, x1, y1)))
    iou = lambda a, b: (lambda i: i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i))(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    an = [b for l, b in objs if l == 'crack']
    return [b for l, b in objs if not (l == 'solar_panel' and any(iou(b, a) >= .5 for a in an))]
if __name__ == '__main__':
    Y = json.load(open(HERE / 'e65_yolo_eo_train.json')); rows = []; acc = collections.defaultdict(lambda: np.zeros(4)); MS = ('PRB', 'PRBgeom', 'Yall', 'Yf0')
    for lp in sorted(TR.glob('label/*.json')):
        s = lp.stem; L = json.load(open(lp, encoding='utf-8')); W, H = L['imageWidth'], L['imageHeight']; g = GRP[s]
        G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'crack')) if p is not None]
        if not G: continue
        img = TR / 'image' / f'{s}.jpg'; im = cv2.imread(str(img)); fg = im.max(2) > THR
        bx = prb(HERE / 'e65_prb/det/labels' / f'{s}.txt', W, H); info = geom_poly.mask_info(img, THR)
        B = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in bx]
        M = {'PRB': B, 'PRBgeom': [geom_poly.convert(p, info)[0] for p in B], 'Yall': [o[2] for o in Y['all'][s] if o[1] >= TH], 'Yf0': [o[2] for o in Y['f0'][s] if o[1] >= TH]}
        r = {'s': s, 'g': g, 'ngt': len(G)}
        for m, sh in M.items():
            t = np.array(score_image(G, [p for p in (poly(q) for q in sh) if p is not None])); acc[(m, g)] += t; acc[(m, 'ALL')] += t
            r[m] = dict(f1=f1(t), d=diag(fg, sh).tolist(), n=len(sh))
        rows.append(r)
    rep = {'pooled_F1': {}}
    for g in sorted({r['g'] for r in rows}) + ['ALL']:
        rep['pooled_F1'][g] = {m: round(f1(acc[(m, g)]), 4) for m in MS}; rep['pooled_F1'][g]['frames'] = sum(1 for r in rows if r['g'] == g) if g != 'ALL' else len(rows); print(g, rep['pooled_F1'][g])
    X = np.array([np.r_[1, r[m]['d']] for r in rows for m in MS]); F = np.array([r[m]['f1'] for r in rows for m in MS])
    coef = np.linalg.lstsq(X, F, rcond=None)[0]; rep['coef'] = coef.round(3).tolist(); rep['r'] = round(float(np.corrcoef(X @ coef, F)[0, 1]), 3)
    e = np.array([(np.r_[1, r['Yall']['d']] - np.r_[1, r['PRBgeom']['d']]) @ coef - (r['Yall']['f1'] - r['PRBgeom']['f1']) for r in rows])
    ok = np.array([((np.r_[1, r['Yall']['d']] - np.r_[1, r['PRBgeom']['d']]) @ coef > 0) == (r['Yall']['f1'] > r['PRBgeom']['f1']) for r in rows]); big = np.array([abs(r['Yall']['f1'] - r['PRBgeom']['f1']) >= 0.02 for r in rows])
    rep['err_Yall_minus_PRBgeom'] = dict(mean=round(float(e.mean()), 4), sd=round(float(e.std()), 4), sign_agree_dF_ge_002=[int(ok[big].sum()), int(big.sum())])
    rep['margin'] = round(float(e.mean() + 2 * e.std()), 4); rep['diag_max'] = X[:, 1:].max(0).round(3).tolist()
    # out-of-sample check for the proxy itself: leave-one-group-out error on the Yall - PRBgeom difference
    lg = {}
    for g in sorted({r['g'] for r in rows}):
        tr = [r for r in rows if r['g'] != g]; te = [r for r in rows if r['g'] == g]
        c = np.linalg.lstsq(np.array([np.r_[1, r[m]['d']] for r in tr for m in MS]), np.array([r[m]['f1'] for r in tr for m in MS]), rcond=None)[0]
        ee = [(np.r_[1, r['Yall']['d']] - np.r_[1, r['PRBgeom']['d']]) @ c - (r['Yall']['f1'] - r['PRBgeom']['f1']) for r in te]; lg[g] = round(float(np.mean(ee)), 4)
    rep['logo_err_mean'] = lg
    print({k: v for k, v in rep.items() if k != 'pooled_F1'})
    json.dump(rep, open(HERE / 'e66_eo_calib.json', 'w'), indent=1); json.dump(rows, open(HERE / 'e66_eo_rows.json', 'w'))
