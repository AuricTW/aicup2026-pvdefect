"""11/25 P5: per-frame selection on TEST EO frames. Proxy (e66 coef) gain of Yall (EO_all quads, conf >= 0.4) over the current
#39 shapes; switch iff gain > e66 margin. Frames are tagged by their IR pair (same file name, pair-level scene split per #19/#26):
'pub' = IR pair pseudo-color (all in Public), 'priv' = IR pair gray-dense (>= 60 objects in A) or close-up crack frame,
'mixed' = other. Predicted Public effect from the 'pub' frames alone (lower bound) and 'pub'+'mixed' (upper bound), in
module-equivalents (gain x n). Writes e67_eo_select.json."""
import json, sys, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e66_eo_calib import diag, THR
from e53_dense_geom import P
TE = P / 'data/official/9_30_release/9_30_test_set'
cal = json.load(open(HERE / 'e66_eo_calib.json')); c = np.array(cal['coef']); M = cal['margin']
cur = json.load(open(HERE / 'Z_q995K850_g40_yoloDense37_yoloSmall40_submission.json', encoding='utf-8')); Y = json.load(open(HERE / 'e65_yolo_eo_test.json'))['all']
A = json.load(open(HERE / 'candidate_A_submission.json', encoding='utf-8')); col = json.load(open(HERE / 'ir_color_map.json'))
closeup = {k for k, v in A.items() if '/EO/' in k and any(o['label'] == 'crack' for o in v) and 0 < len(A[k.replace('/EO/', '/IR/')]) <= 16}
rows = {}
for k, objs in cur.items():
    if '/EO/' not in k or not objs: continue
    s = k.split('/')[-1][:-4]; ir = k.replace('/EO/', '/IR/')
    tag = 'pub' if col.get(ir) else ('priv' if len(A[ir]) >= 60 or k in closeup else 'mixed')
    fg = cv2.imread(str(TE / k)).max(2) > THR; ys = [o[2] for o in Y[s] if o[1] >= 0.4]; cs = [o['points'] for o in objs]
    dc, dy = diag(fg, cs), diag(fg, ys)
    rows[k] = dict(tag=tag, n_cur=len(cs), n_y=len(ys), crack=sum(o['label'] == 'crack' for o in objs), d_cur=dc.round(4).tolist(), d_y=dy.round(4).tolist(), gain=round(float((np.r_[1, dy] - np.r_[1, dc]) @ c), 4))
sw = sorted(k for k, r in rows.items() if r['gain'] > M); rep = dict(margin=M, n_frames=len(rows), n_switch=len(sw), switch=sw)
for tg in ('pub', 'mixed', 'priv'):
    ks = [k for k in sw if rows[k]['tag'] == tg]; allk = [k for k, r in rows.items() if r['tag'] == tg]
    rep[tg] = dict(frames=len(allk), switched=len(ks), modules=int(sum(rows[k]['n_cur'] for k in ks)), mod_equiv=round(float(sum(rows[k]['gain'] * rows[k]['n_cur'] for k in ks)), 1),
                   gain_median_all=round(float(np.median([rows[k]['gain'] for k in allk])), 4) if allk else None)
rep['negative_frames'] = sum(1 for r in rows.values() if r['gain'] < -M); rep['rows'] = rows
print({k: v for k, v in rep.items() if k not in ('rows', 'switch')})
json.dump(rep, open(HERE / 'e67_eo_select.json', 'w'), indent=1)
