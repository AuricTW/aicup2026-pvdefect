"""11/24 P4 builder (Public validation of the proxy + YOLO-geometry method): #38 (Z_q995K850_g40_yoloDense37) with the
solar_panel geometry of 40 gray small-scene IR frames (< 60 objects, not pseudo-color) replaced by YOLO11m-seg IR_all quads
(conf >= 0.4). Frames = e63 pre-registered rule (proxy gain with e62 small-scene coefficients > margin 0.0531; train small
frames: proxy r 0.966, sign agreement 347/351 when |dF1| >= 0.02). Hotspot objects untouched (shape, reason, order) -> TEXT and
hotspot TIoU cannot change; YOLO quads with IoU >= 0.3 to any hotspot are dropped. Only TIoU_solar_panel can move.
Runs the official checker."""
import json, hashlib, subprocess, sys, collections, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
cur = json.load(open(HERE / 'Z_q995K850_g40_yoloDense37_submission.json', encoding='utf-8'))
Y = json.load(open(HERE / 'e62_yolo_testsmall.json'))['all']; SW = json.load(open(HERE / 'e63_small_select.json'))['switch']
W, H = 640, 512; st = collections.Counter()
pg = lambda pts: (lambda g: g if g.is_valid else g.buffer(0))(Polygon(pts) if len(pts) > 2 else box(*np.ravel(pts)))
iou = lambda a, b: a.intersection(b).area / a.union(b).area if a.union(b).area > 0 else 0.
for k in SW:
    objs = cur[k]; assert all(o['label'] in ('solar_panel', 'hotspot') for o in objs)
    hot = [o for o in objs if o['label'] == 'hotspot']; hp = [pg(o['points']) for o in hot]
    yq = [[[round(min(max(x, 0), W), 1), round(min(max(y, 0), H), 1)] for x, y in o[2]] for o in Y[k.split('/')[-1][:-4]] if o[1] >= 0.4]
    sol = []
    for q in yq:
        p = pg(q)
        if p.area <= 0 or any(iou(p, h) >= 0.3 for h in hp): st['yolo_dropped_hot'] += 1; continue
        sol.append({'label': 'solar_panel', 'points': q})
    st['old_solar'] += len(objs) - len(hot); st['new_solar'] += len(sol); st['hot_kept'] += len(hot); st['frames'] += 1
    cur[k] = hot + sol
print(dict(st))
dst = HERE / 'Z_q995K850_g40_yoloDense37_yoloSmall40_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(cur, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base='Z_q995K850_g40_yoloDense37_submission.json', frames=SW, stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / 'Z_q995K850_g40_yoloDense37_yoloSmall40_receipt.json', 'w'), indent=1); print({k: v for k, v in r.items() if k != 'frames'})
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
