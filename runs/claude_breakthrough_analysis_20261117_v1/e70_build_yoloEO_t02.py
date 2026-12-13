"""11/25 P6 builder (relaxed threshold, e69: train held-out view flat for tau 0.01-0.05, worse below 0): same as e68 but frames = proxy gain > 0.02 (superset of the 53). Original P5 text: #39 (Z_q995K850_g40_yoloDense37_yoloSmall40) with the solar_panel geometry of 53 TEST EO frames replaced
by YOLO11m-seg EO_all quads (conf >= 0.4, class-agnostic NMS). Frames = e67 pre-registered rule (proxy gain with e66 EO
coefficients > margin 0.0505; train EO: proxy r 0.964, sign agreement 529/538 when |dF1| >= 0.02). 22 of the 53 are paired
with pseudo-color IR frames (Public by the pair-level scene split), 31 'mixed', 0 Private-only. Crack objects untouched
(shape, reason, order) -> TEXT and crack TIoU cannot change; YOLO quads with IoU >= 0.3 to a crack are dropped.
Only TIoU_solar_panel can move. Runs the official checker."""
import json, hashlib, subprocess, sys, collections, numpy as np, cv2
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'; TE = P / 'data/official/9_30_release/9_30_test_set'
cur = json.load(open(HERE / 'Z_q995K850_g40_yoloDense37_yoloSmall40_submission.json', encoding='utf-8'))
Y = json.load(open(HERE / 'e65_yolo_eo_test.json'))['all']; TAU = 0.02; SW = sorted(k for k, r in json.load(open(HERE / 'e67_eo_select.json'))['rows'].items() if r['gain'] > TAU); st = collections.Counter()
pg = lambda pts: (lambda g: g if g.is_valid else g.buffer(0))(Polygon(pts) if len(pts) > 2 else box(*np.ravel(pts)))
iou = lambda a, b: a.intersection(b).area / a.union(b).area if a.union(b).area > 0 else 0.
for k in SW:
    H, W = cv2.imread(str(TE / k)).shape[:2]; objs = cur[k]; assert all(o['label'] in ('solar_panel', 'crack') for o in objs)
    cr = [o for o in objs if o['label'] == 'crack']; cp = [pg(o['points']) for o in cr]; sol = []
    for o in Y[k.split('/')[-1][:-4]]:
        if o[1] < 0.4: continue
        q = [[round(min(max(x, 0), W), 1), round(min(max(y, 0), H), 1)] for x, y in o[2]]; p = pg(q)
        if p.area <= 0 or any(iou(p, c) >= 0.3 for c in cp): st['yolo_dropped'] += 1; continue
        sol.append({'label': 'solar_panel', 'points': q})
    st['old_solar'] += len(objs) - len(cr); st['new_solar'] += len(sol); st['crack_kept'] += len(cr); st['frames'] += 1; cur[k] = cr + sol
print(dict(st))
dst = HERE / 'Z_q995K850_g40_yoloDS_yoloEOt02_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(cur, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base='Z_q995K850_g40_yoloDense37_yoloSmall40_submission.json', frames=SW, stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / 'Z_q995K850_g40_yoloDS_yoloEOt02_receipt.json', 'w'), indent=1); print({k: v for k, v in r.items() if k != 'frames'})
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
