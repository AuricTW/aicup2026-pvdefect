"""11/24 P3: test gray-dense frames where the official PRB boxes are messy (axis-box overlap >= 0.10, e57/e58: small far-away
strings, duplicates and multi-module boxes). Label-free diagnostics (e56 diag: black_in, overlap, uncovered) per frame for
PRB (candidate A boxes), current #37 shapes, YOLO IR f0/all quads (conf >= 0.4, class-agnostic NMS; VM e53 --test).
Proxy calibration on TRAIN >= 60-module frames: per-frame true TIoU F1 (README section 5) vs the same diagnostics for PRB and
YOLO f0 quads -> linear fit F1 ~ diag, and whether the fitted proxy ranks PRB vs YOLO per frame correctly.
Writes e59_testdense_yolo_vs_prb.json."""
import json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e56_dense_geom_labelfree import diag
from e53_dense_geom import prb, poly, score_image, TR, P
from shapely.geometry import box
TE = P / 'data/official/9_30_release/9_30_test_set'; TH = 0.4
f1 = lambda t: 2 * (t[0] / t[1]) * (t[2] / t[3]) / ((t[0] / t[1]) + (t[2] / t[3])) if t[0] > 0 and t[2] > 0 else 0.
# --- train calibration
Yt = json.load(open(HERE / 'e53_yolo_dense.json')); X, F, meth = [], [], []
for s in open(HERE / 'e54_ge60_list.txt').read().split():
    L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); bx = prb(s, L['imageWidth'], L['imageHeight'])
    G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]
    img = TR / 'image' / f'{s}.jpg'
    for name, shapes in (('PRB', [[[b[0], b[1]], [b[2], b[3]]] for b in bx]), ('Yf0', [o[2] for o in Yt['f0'][s] if o[1] >= TH]), ('Yall', [o[2] for o in Yt['all'][s] if o[1] >= TH])):
        if not shapes: continue
        X.append(diag(img, shapes)); F.append(f1(score_image(G, [p for p in (poly(q) for q in shapes) if p is not None]))); meth.append((s, name))
X, F = np.array(X), np.array(F); D = np.c_[np.ones(len(X)), X]; coef, *_ = np.linalg.lstsq(D, F, rcond=None); pred = D @ coef
rep = {'calib_coef[1,black_in,overlap,uncovered]': coef.round(3).tolist(), 'calib_r': round(float(np.corrcoef(pred, F)[0, 1]), 3),
       'train_diag_range_max': X.max(0).round(3).tolist()}
idx = {m: i for i, m in enumerate(meth)}; agree = tot = 0
for s in {m[0] for m in meth}:
    for other in ('Yf0', 'Yall'):
        a, b = idx.get((s, 'PRB')), idx.get((s, other))
        if a is None or b is None or abs(F[a] - F[b]) < 0.01: continue
        tot += 1; agree += (pred[a] > pred[b]) == (F[a] > F[b])
rep['calib_pairwise_rank_agreement'] = [int(agree), int(tot)]
print('calib', rep)
# --- test
col = json.load(open(HERE / 'ir_color_map.json')); A = json.load(open(HERE / 'candidate_A_submission.json', encoding='utf-8'))
cur = json.load(open(HERE / 'Z_q995K850_g40_denseNoRotLowOv_submission.json', encoding='utf-8')); Y = json.load(open(HERE / 'e59_yolo_testdense.json'))
tilt = json.load(open(HERE / 'e58_test_tilt.json'))['test']; rows = {}
for k in tilt:
    s = k.split('/')[-1][:-4]; img = TE / k; r = {'ov_prb': tilt[k]['overlap'], 'n_prb': len(A[k])}
    for name, shapes in (('PRB', [o['points'] for o in A[k]]), ('cur', [o['points'] for o in cur[k]]), ('Yf0', [o[2] for o in Y['f0'][s] if o[1] >= TH]), ('Yall', [o[2] for o in Y['all'][s] if o[1] >= TH])):
        d = diag(img, shapes) if shapes else np.array([0, 0, 1.]); r[name] = d.round(4).tolist(); r['n_' + name] = len(shapes); r['proxy_' + name] = round(float(np.r_[1, d] @ coef), 4)
    rows[k] = r
rep['test'] = rows
for lo, hi in ((0, .03), (.03, .1), (.1, 1)):
    ks = [k for k, r in rows.items() if lo <= r['ov_prb'] < hi]
    print(f'test ov {lo}-{hi} n={len(ks)}', {m: np.mean([rows[k][m] for k in ks], 0).round(4).tolist() for m in ('PRB', 'cur', 'Yf0', 'Yall')},
          'proxy', {m: round(float(np.mean([rows[k]['proxy_' + m] for k in ks])), 4) for m in ('PRB', 'cur', 'Yf0', 'Yall')},
          'count', {m: round(float(np.mean([rows[k]['n_' + m] for k in ks])), 1) for m in ('PRB', 'Yf0', 'Yall')})
json.dump(rep, open(HERE / 'e59_testdense_yolo_vs_prb.json', 'w'), indent=1)
