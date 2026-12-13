"""Run on the VM (11/25 P5, EO solar geometry): EO YOLO-seg predictions (class-agnostic NMS, conf >= 0.1, imgsz 1536, batch 1)
-> min-area quads with class id and score. Usage: python e65_yolo_eo.py <train|test> <out.json> name=weights [...]
train = every image in yolo_data/EO/images; test = every image in test/test/EO/image."""
import sys, json, numpy as np, cv2
from pathlib import Path
from ultralytics import YOLO
R = Path(__file__).resolve().parents[1]; part, OUT = sys.argv[1], sys.argv[2]
IMG = R / ('yolo_data/EO/images' if part == 'train' else 'test/test/EO/image'); files = sorted(IMG.glob('*.jpg')); out = {}
for spec in sys.argv[3:]:
    name, w = spec.split('='); m = YOLO(w); out[name] = {}
    for f in files:
        r = m.predict(str(f), imgsz=1536, conf=0.1, retina_masks=True, agnostic_nms=True, verbose=False, max_det=600)[0]; objs = []
        if r.masks is not None:
            for mk, c, cf in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not cs: continue
                qd = cv2.boxPoints(cv2.minAreaRect(max(cs, key=cv2.contourArea)))
                objs.append([int(c), round(float(cf), 4), [[round(float(x), 1), round(float(y), 1)] for x, y in qd]])
        out[name][f.stem] = objs
    print(name, 'done', len(files), flush=True)
json.dump(out, open(R / 'vm4090' / OUT, 'w'))
