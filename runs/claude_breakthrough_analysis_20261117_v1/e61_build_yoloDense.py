"""11/24 Private track P3 builder: #37 (Z_q995K850_g40_denseNoRotLowOv) with module geometry in 37 gray-dense IR frames
(Private-only) taken from YOLO11m-seg IR_all (VM e53 --test, class-agnostic NMS, conf >= 0.4, min-area quads).
Frames = e60 pre-registered rule: proxy gain of Yall over the current shapes > margin 0.0192 (train proxy error mean + 2 SD).
Evidence: e59 proxy (train r 0.959, PRB-vs-YOLO per-frame ranking 373/386 correct, bias +0.002 SD 0.009); on these test frames
the official PRB boxes overlap each other 2-54% (duplicates / multi-module boxes, unseen far-away string layouts), YOLO 10%;
oversized-box share equal (6.5% vs 6.4%) -> no extra merging. Hotspots: each current hotspot moves to the Yall quad with
max IoU if >= 0.5 (reason kept); otherwise the current hotspot shape is kept and Yall quads with IoU >= 0.3 to it are dropped.
All other Yall quads -> solar_panel. Points clipped to the image. Public must stay identical. Runs the official checker."""
import json, hashlib, subprocess, sys, collections, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
cur = json.load(open(HERE / 'Z_q995K850_g40_denseNoRotLowOv_submission.json', encoding='utf-8'))
Y = json.load(open(HERE / 'e59_yolo_testdense.json'))['all']; SW = json.load(open(HERE / 'e60_proxy_margin.json'))['test_switch']
W, H = 640, 512; st = collections.Counter()
def pg(pts):
    g = Polygon(pts)
    return g if g.is_valid else g.buffer(0)
iou = lambda a, b: a.intersection(b).area / a.union(b).area if a.union(b).area > 0 else 0.
for k in SW:
    objs = cur[k]; assert all(o['label'] in ('solar_panel', 'hotspot') for o in objs)
    yq = [[[round(min(max(x, 0), W), 1), round(min(max(y, 0), H), 1)] for x, y in o[2]] for o in Y[k.split('/')[-1][:-4]] if o[1] >= 0.4]
    yp = [pg(q) for q in yq]; lab = ['solar_panel'] * len(yq); rea = [None] * len(yq); keep = [True] * len(yq); extra = []
    for o in objs:
        if o['label'] != 'hotspot': continue
        h = pg(o['points']) if len(o['points']) > 2 else box(*np.ravel(o['points']))
        s = [iou(h, p) if lab[j] == 'solar_panel' else -1 for j, p in enumerate(yp)]; j = int(np.argmax(s)) if s else -1
        if j >= 0 and s[j] >= 0.5: lab[j] = 'hotspot'; rea[j] = o['reason']; st['hot_moved'] += 1
        else:
            extra.append(o); st['hot_kept_shape'] += 1
            for jj, p in enumerate(yp):
                if lab[jj] == 'solar_panel' and iou(h, p) >= 0.3: keep[jj] = False; st['yolo_dropped'] += 1
    new = [({'label': 'hotspot', 'points': q, 'reason': r} if l == 'hotspot' else {'label': 'solar_panel', 'points': q}) for q, l, r, kp in zip(yq, lab, rea, keep) if kp] + extra
    st['old_objs'] += len(objs); st['new_objs'] += len(new); st['frames'] += 1; cur[k] = new
print(dict(st))
dst = HERE / 'Z_q995K850_g40_yoloDense37_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(cur, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base='Z_q995K850_g40_denseNoRotLowOv_submission.json', frames=SW, stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / 'Z_q995K850_g40_yoloDense37_receipt.json', 'w'), indent=1); print({k: v for k, v in r.items() if k != 'frames'})
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
