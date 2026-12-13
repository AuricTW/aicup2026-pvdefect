"""11/24 P4: per-frame selection on TEST gray small-scene IR frames (< 60 objects in candidate A, not pseudo-color; 425).
Proxy (e62 coef_small) gain of Yall (conf >= 0.4) over the current #38 shapes; switch iff gain > margin_small (e62, 0.0531).
Prediction for the Public readout: sum over switched frames of (gain x n_modules) as module-equivalents. Writes e63_small_select.json."""
import json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e56_dense_geom_labelfree import diag
from e53_dense_geom import P
TE = P / 'data/official/9_30_release/9_30_test_set'
cal = json.load(open(HERE / 'e62_small_calib.json')); c = np.array(cal['coef_small']); M = cal['margin_small']
cur = json.load(open(HERE / 'Z_q995K850_g40_yoloDense37_submission.json', encoding='utf-8')); Y = json.load(open(HERE / 'e62_yolo_testsmall.json'))['all']
rows = {}
for s in open(HERE / 'vm4090/test_gray_small_list.txt').read().split():
    k = f'test/IR/image/{s}.jpg'; img = TE / k; ys = [o[2] for o in Y[s] if o[1] >= 0.4]; cs = [o['points'] for o in cur[k]]
    dc = diag(img, cs); dy = diag(img, ys) if ys else np.array([0., 0., 1.])
    rows[k] = dict(n_cur=len(cs), n_y=len(ys), hot=sum(o['label'] == 'hotspot' for o in cur[k]), d_cur=dc.round(4).tolist(), d_y=dy.round(4).tolist(), gain=round(float((np.r_[1, dy] - np.r_[1, dc]) @ c), 4))
sw = sorted(k for k, r in rows.items() if r['gain'] > M)
g = np.array([r['gain'] for r in rows.values()]); n = np.array([r['n_cur'] for r in rows.values()])
rep = dict(margin=M, n_frames=len(rows), n_switch=len(sw), switch=sw, gain_q=np.quantile(g, [.05, .25, .5, .75, .95]).round(4).tolist(),
           switched_mod_equiv=round(float(sum(rows[k]['gain'] * rows[k]['n_cur'] for k in sw)), 1), switched_modules=int(sum(rows[k]['n_cur'] for k in sw)),
           switched_with_hot=sum(1 for k in sw if rows[k]['hot']), negative_frames=int((g < -M).sum()), rows=rows)
print({k: v for k, v in rep.items() if k not in ('rows', 'switch')})
for k in sorted(sw, key=lambda k: -rows[k]['gain'])[:8]: print(k, rows[k])
json.dump(rep, open(HERE / 'e63_small_select.json', 'w'), indent=1)
