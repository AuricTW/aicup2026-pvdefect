"""11/27 P17 builder: e73 (12 pseudo-color frames -> YOLO IR_all module geometry) generalised to any base. Usage: e108_build_yoloPseudo_on.py <base_submission.json> <out_name>
replaced by YOLO11m-seg IR_all quads run on the e47 gray-inverted images (conf >= 0.4, class-agnostic NMS).
Frames = e72 rule (proxy gain > 0.02 under BOTH train IR calibrations). Hotspots: moved to the best-IoU YOLO quad if IoU >= 0.5
(reason kept; 32 of 34), else kept with YOLO quads of IoU >= 0.3 to them dropped. Everything else -> solar_panel.
Readout: TIoU_solar (geometry) and TIoU_hotspot (geometry of 32 hotspots) separately; crack cannot change. Runs the checker."""
import json, hashlib, subprocess, sys, collections, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
BASE, OUT = sys.argv[1], sys.argv[2]; cur = json.load(open(HERE / BASE, encoding='utf-8'))
Y = json.load(open(HERE / 'e71_yolo_pseudo.json'))['all']; SW = json.load(open(HERE / 'e72_pseudo_select.json'))['switch']
W, H = 640, 512; st = collections.Counter()
pg = lambda pts: (lambda g: g if g.is_valid else g.buffer(0))(Polygon(pts) if len(pts) > 2 else box(*np.ravel(pts)))
iou = lambda a, b: a.intersection(b).area / a.union(b).area if a.union(b).area > 0 else 0.
for k in SW:
    objs = cur[k]; assert all(o['label'] in ('solar_panel', 'hotspot') for o in objs)
    yq = [[[round(min(max(x, 0), W), 1), round(min(max(y, 0), H), 1)] for x, y in o[2]] for o in Y[k.split('/')[-1][:-4]] if o[1] >= 0.4]
    yp = [pg(q) for q in yq]; lab = ['solar_panel'] * len(yq); rea = [None] * len(yq); keep = [True] * len(yq); extra = []
    for o in objs:
        if o['label'] != 'hotspot': continue
        h = pg(o['points']); s = [iou(h, p) if lab[j] == 'solar_panel' else -1 for j, p in enumerate(yp)]; j = int(np.argmax(s)) if s else -1
        if j >= 0 and s[j] >= 0.5: lab[j] = 'hotspot'; rea[j] = o['reason']; st['hot_moved'] += 1
        else:
            extra.append(o); st['hot_kept_shape'] += 1
            for jj, p in enumerate(yp):
                if lab[jj] == 'solar_panel' and iou(h, p) >= 0.3: keep[jj] = False; st['yolo_dropped'] += 1
    new = [({'label': 'hotspot', 'points': q, 'reason': r} if l == 'hotspot' else {'label': 'solar_panel', 'points': q}) for q, l, r, kp in zip(yq, lab, rea, keep) if kp] + extra
    st['old_objs'] += len(objs); st['new_objs'] += len(new); st['frames'] += 1; cur[k] = new
print(dict(st))
dst = HERE / f'{OUT}_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(cur, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=BASE, frames=SW, stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{OUT}_receipt.json', 'w'), indent=1); print({k: v for k, v in r.items() if k != 'frames'})
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
