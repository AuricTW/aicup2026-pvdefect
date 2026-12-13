"""Run on the VM: YOLO-seg predictions on test images -> JSON {key: [[cls, conf, quad(4x2), dp_poly]]}, key as in the
submission ('test/EO/image/test_001.jpg'). Mask -> largest contour -> min-area quad and approxPolyDP (1%).
Usage: python predict_test.py <weights> <EO|IR> <imgsz> <out.json> [image_root (default test/test/<MOD>/image)]"""
import sys, json, numpy as np, cv2
from pathlib import Path
from ultralytics import YOLO
W, MOD, IMGSZ, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
root = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).resolve().parents[1] / 'test' / 'test' / MOD / 'image'
imgs = sorted(root.glob('*.jpg')); m = YOLO(W); out = {}
for b in range(0, len(imgs), 2):
    for img, r in zip(imgs[b:b + 2], m.predict([str(x) for x in imgs[b:b + 2]], imgsz=IMGSZ, conf=0.1, retina_masks=True, verbose=False)):
        det = []
        if r.masks is not None:
            for mk, c, cf in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not cs: continue
                ct = max(cs, key=cv2.contourArea)
                if cv2.contourArea(ct) < 20: continue
                det.append([int(c), round(float(cf), 4), cv2.boxPoints(cv2.minAreaRect(ct)).round(1).tolist(),
                            cv2.approxPolyDP(ct, 0.01 * cv2.arcLength(ct, True), True).reshape(-1, 2).tolist()])
        out[f'test/{MOD}/image/{img.name}'] = det
json.dump(out, open(OUT, 'w')); print('images', len(out), 'detections', sum(len(v) for v in out.values()))
