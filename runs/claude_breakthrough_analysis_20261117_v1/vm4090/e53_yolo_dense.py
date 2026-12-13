"""Run on the VM (11/24 Private track P2): IR YOLO-seg predictions on train dense-group IR frames (list in dense_list.txt,
one stem per line) for solar-geometry comparison against the official PRB baseline. Class-agnostic NMS (module = solar or
hotspot), conf >= 0.1 kept with scores so thresholds are swept locally. Mask -> largest contour -> min-area quad and
approxPolyDP(1%). Usage: python e53_yolo_dense.py [--test] <name>=<weights> [...] -> e53_yolo_dense.json (train) / e59_yolo_testdense.json (--test: 71 test gray-dense frames; --list <list> <test|pseudo|train> <out> for any list, 11/24 P4; pseudo = e47 gray-inverted pseudo-color frames, 11/25 P7)"""
import sys, json, numpy as np, cv2
from pathlib import Path
from ultralytics import YOLO
R = Path(__file__).resolve().parents[1]
if sys.argv[1] == '--list':  # --list <list.txt> <test|train> <out.json> name=weights ...
    LST, IMG, OUT = sys.argv[2], R / {'test': 'test/test/IR/image', 'pseudo': 'pseudo_gray/test/IR/image'}.get(sys.argv[3], 'yolo_data/IR/images'), sys.argv[4]; sys.argv = sys.argv[:1] + sys.argv[5:]
else:
    IMG, LST, OUT = (R / 'test/test/IR/image', 'test_dense_list.txt', 'e59_yolo_testdense.json') if sys.argv[1] == '--test' else (R / 'yolo_data/IR/images', 'dense_list.txt', 'e53_yolo_dense.json')
stems = [s.strip() for s in open(R / 'vm4090' / LST) if s.strip()]; out = {}
for spec in [a for a in sys.argv[1:] if a != '--test']:
    name, w = spec.split('='); m = YOLO(w); out[name] = {}
    for b in range(0, len(stems), 2):
        res = m.predict([str(IMG / f'{s}.jpg') for s in stems[b:b + 2]], imgsz=1024, conf=0.1, retina_masks=True, agnostic_nms=True, verbose=False)
        for s, r in zip(stems[b:b + 2], res):
            objs = []
            if r.masks is not None:
                for mk, c, cf in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    if not cs: continue
                    ct = max(cs, key=cv2.contourArea)
                    dp = cv2.approxPolyDP(ct, 0.01 * cv2.arcLength(ct, True), True).reshape(-1, 2).tolist(); qd = cv2.boxPoints(cv2.minAreaRect(ct)).tolist()
                    objs.append([int(c), round(float(cf), 4), [[round(x, 1), round(y, 1)] for x, y in qd], dp])
            out[name][s] = objs
    print(name, 'done', flush=True)
json.dump(out, open(R / 'vm4090' / OUT, 'w'))
