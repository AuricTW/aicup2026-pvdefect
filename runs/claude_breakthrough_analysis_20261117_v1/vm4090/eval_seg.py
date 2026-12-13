"""Run on the VM: official-metric (kit README section 5, TIoU F1 per class) evaluation of a YOLO-seg model on the f0
validation images (G01+G02), using the GT polygons in yolo_data/<mod>/labels. Mask -> polygon: largest contour,
approxPolyDP (1% perimeter) and min-area quad; per-class confidence thresholds swept.
Usage: python eval_seg.py <weights> <mod EO|IR> [imgsz]  -> prints a JSON summary and writes eval_<mod>.json next to weights."""
import sys, json, numpy as np, cv2
from pathlib import Path
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid
from ultralytics import YOLO
W, MOD = sys.argv[1], sys.argv[2]; IMGSZ = int(sys.argv[3]) if len(sys.argv) > 3 else (1536 if MOD == 'EO' else 1024)
ROOT = Path(__file__).resolve().parents[1] / 'yolo_data' / MOD
NAMES = {0: 'solar_panel', 1: 'hotspot', 2: 'crack'}
def P(a):
    g = Polygon(np.asarray(a, float))
    if not g.is_valid: g = make_valid(g)
    return g if g.area > 0 else None
def score(gts, preds):
    out = {}
    for c in set(NAMES.values()):
        G = [g for k, g in gts if k == c]; Pp = [p for k, p in preds if k == c]; sr = ss = 0.0; best = {}
        for g in G:
            I = [g.intersection(p).area for p in Pp]
            if I and max(I) > 0: p = Pp[int(np.argmax(I))]; i = max(I); sr += i / g.union(p).area * i / g.area
        for p in Pp:
            I = [p.intersection(g).area for g in G]
            if not I or max(I) <= 0: continue
            gi = int(np.argmax(I)); g = G[gi]; oth = [G[t] for t in range(len(G)) if t != gi and p.intersection(G[t]).area > 0]
            o = p.intersection(unary_union(oth)).difference(g).area / p.area if oth else 0.0
            s = I[gi] / p.union(g).area * (1 - o); best[gi] = max(best.get(gi, 0), s)
        ss = sum(best.values()); out[c] = [sr, len(G), ss, len(Pp)]
    return out
def f1(t):
    r = {}
    for c, (sr, ng, ss, npd) in t.items():
        if ng == 0 and npd == 0: continue
        R = sr / ng if ng else 0; Pr = ss / npd if npd else 0; r[c] = round(2 * R * Pr / (R + Pr), 4) if R + Pr else 0.0
    return r
model = YOLO(W); imgs = [ROOT / l.strip().lstrip('./') for l in open(ROOT / 'f0_val.txt') if l.strip()]
CONF = [0.15, 0.25, 0.4, 0.55]; tot = {(m, cf): {} for m in ('dp', 'quad') for cf in CONF}
BS = 2
for b in range(0, len(imgs), BS):
    res = model.predict([str(x) for x in imgs[b:b + BS]], imgsz=IMGSZ, conf=min(CONF), retina_masks=True, verbose=False)
    for img, r in zip(imgs[b:b + BS], res):
        h, w = r.orig_shape; gts = []
        for line in open(ROOT / 'labels' / (img.stem + '.txt')):
            v = line.split()
            if len(v) >= 7: g = P(np.array(v[1:], float).reshape(-1, 2) * [w, h]); gts.append((NAMES[int(v[0])], g)) if g is not None else None
        preds = {m: [] for m in ('dp', 'quad')}
        if r.masks is not None:
            for mk, c, cf in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not cs: continue
                ct = max(cs, key=cv2.contourArea)
                dp = cv2.approxPolyDP(ct, 0.01 * cv2.arcLength(ct, True), True).reshape(-1, 2); qd = cv2.boxPoints(cv2.minAreaRect(ct))
                for m, pts in (('dp', dp), ('quad', qd)):
                    if len(pts) >= 3:
                        g = P(pts)
                        if g is not None: preds[m].append((NAMES[int(c)], g, float(cf)))
        for m in preds:
            for cf in CONF:
                sc = score(gts, [(k, g) for k, g, q in preds[m] if q >= cf])
                for c, v in sc.items(): tot[(m, cf)][c] = [a + b for a, b in zip(tot[(m, cf)].get(c, [0, 0, 0, 0]), v)]
rep = {f'{m}_conf{cf}': f1(t) for (m, cf), t in tot.items()}
print(json.dumps(rep, indent=0)); json.dump(rep, open(Path(W).parents[1] / f'eval_{MOD}.json', 'w'), indent=1)
