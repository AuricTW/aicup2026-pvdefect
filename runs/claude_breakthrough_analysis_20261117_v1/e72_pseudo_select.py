"""11/25 P7: pseudo-color IR frames (200, all Public). Current #41 shapes (candidate A boxes + geomQuad) vs YOLO IR_all / f0
quads run on the e47 gray-inverted images (conf >= 0.4, class-agnostic NMS). Label-free diag on the ORIGINAL pseudo image
(black fill = max channel <= 4). Proxy gain with both train IR calibrations (e60 dense coef, e62 small coef); a frame switches
only if BOTH gains > 0.02 (the EO threshold that held on Public in #41). Also: oversized-box share (merge check), count, and
for each current hotspot the best-IoU YOLO quad (hotspot geometry transfer needs IoU >= 0.5). Writes e72_pseudo_select.json."""
import json, sys, numpy as np, cv2
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e66_eo_calib import diag
from e53_dense_geom import P
TE = P / 'data/official/9_30_release/9_30_test_set'; TAU = 0.02
cd = np.array(json.load(open(HERE / 'e60_proxy_margin.json'))['coef']); cs = np.array(json.load(open(HERE / 'e62_small_calib.json'))['coef_small'])
cur = json.load(open(HERE / 'Z_q995K850_g40_yoloDS_yoloEOt02_submission.json', encoding='utf-8')); Y = json.load(open(HERE / 'e71_yolo_pseudo.json')); col = json.load(open(HERE / 'ir_color_map.json'))
pg = lambda pts: (lambda g: g if g.is_valid else g.buffer(0))(Polygon(pts) if len(pts) > 2 else box(*np.ravel(pts)))
def big(areas): a = np.array(areas); return float((a > 1.6 * np.median(a)).mean()) if len(a) else 0.
rows = {}
for k, c in col.items():
    if not c: continue
    s = k.split('/')[-1][:-4]; fg = cv2.imread(str(TE / k)).max(2) > 4; objs = cur[k]; cs_ = [o['points'] for o in objs]
    r = dict(n_cur=len(cs_), hot=sum(o['label'] == 'hotspot' for o in objs), d_cur=diag(fg, cs_).round(4).tolist(), big_cur=round(big([pg(q).area for q in cs_]), 3))
    for m in ('all', 'f0'):
        ys = [o[2] for o in Y[m][s] if o[1] >= 0.4]; d = diag(fg, ys)
        r[m] = dict(n=len(ys), d=d.round(4).tolist(), big=round(big([pg(q).area for q in ys]), 3),
                    gain_dense=round(float((np.r_[1, d] - np.r_[1, r['d_cur']]) @ cd), 4), gain_small=round(float((np.r_[1, d] - np.r_[1, r['d_cur']]) @ cs), 4))
    yp = [pg(o[2]) for o in Y['all'][s] if o[1] >= 0.4]
    r['hot_best_iou'] = [round(max([pg(o['points']).intersection(p).area / pg(o['points']).union(p).area for p in yp] or [0]), 3) for o in objs if o['label'] == 'hotspot']
    rows[k] = r
sw = sorted(k for k, r in rows.items() if min(r['all']['gain_dense'], r['all']['gain_small']) > TAU)
hb = [v for k in sw for v in rows[k]['hot_best_iou']]
rep = dict(tau=TAU, n_frames=len(rows), n_switch=len(sw), switch=sw,
           switched_modules=int(sum(rows[k]['n_cur'] for k in sw)), switched_hot=int(sum(rows[k]['hot'] for k in sw)),
           mod_equiv_dense=round(float(sum(rows[k]['all']['gain_dense'] * rows[k]['n_cur'] for k in sw)), 1), mod_equiv_small=round(float(sum(rows[k]['all']['gain_small'] * rows[k]['n_cur'] for k in sw)), 1),
           hot_iou_ge05=int(sum(v >= 0.5 for v in hb)), hot_iou_median=round(float(np.median(hb)), 3) if hb else None,
           big_cur_mean=round(float(np.mean([rows[k]['big_cur'] for k in sw])), 3) if sw else None, big_y_mean=round(float(np.mean([rows[k]['all']['big'] for k in sw])), 3) if sw else None,
           count_cur=int(sum(rows[k]['n_cur'] for k in sw)), count_y=int(sum(rows[k]['all']['n'] for k in sw)),
           gain_dense_q=np.quantile([r['all']['gain_dense'] for r in rows.values()], [.1, .25, .5, .75, .9]).round(4).tolist(),
           diag_cur_mean=np.mean([r['d_cur'] for r in rows.values()], 0).round(4).tolist(), diag_y_mean=np.mean([r['all']['d'] for r in rows.values()], 0).round(4).tolist(),
           diag_f0_mean=np.mean([r['f0']['d'] for r in rows.values()], 0).round(4).tolist(), rows=rows)
print({k: v for k, v in rep.items() if k not in ('rows', 'switch')})
json.dump(rep, open(HERE / 'e72_pseudo_select.json', 'w'), indent=1)
