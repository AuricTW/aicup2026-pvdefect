"""11/30 F31: canonical 'snap to foreground' geometry rule (f26 rule with the pixel convention fixed by f30: NO +0.5 shift;
f26 shifted every corner by +0.5 px, which f30 measured as a +0.45 px centroid bias and -0.03..-0.05 F1 on small modules).
fg = max channel > THR, 3x3 open; seeds = each polygon eroded 2 px (first wins); fg pixels within FRAC*sqrt(median area) of a seed
go to the nearest seed; region -> largest component -> convex hull -> 4-corner approxPolyDP (else minAreaRect); optional outward
GROW px. Guard: IoU(new, old) >= 0.75 and area ratio 0.85-1.3, else keep old.
Validation mode (TRAIN, README s.5 TIoU, class-agnostic modules): python -B f31_snap.py validate [n_small] [n_dense]"""
import json, sys, collections, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

def _poly(pts):
    a = np.asarray(pts, float)
    g = Polygon(a) if len(a) > 2 else box(*a.ravel())
    if not g.is_valid: g = make_valid(g)
    return g if g.area > 0 else None

def snap(img, polys, thr=8, frac=0.25, grow=0.25):
    fg = (img.max(2) > thr).astype(np.uint8); fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    H, W = fg.shape; lab = np.zeros((H, W), np.int32); areas = []
    for i, a in enumerate(polys):
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(np.asarray(a, float)).astype(np.int32)], 1); areas.append(int(m.sum()))
        m = cv2.erode(m, np.ones((5, 5), np.uint8)); lab[(m > 0) & (lab == 0)] = i + 1
    if not areas or lab.max() == 0: return [np.asarray(a, float).tolist() for a in polys], 0
    seed = lab > 0
    dist, L = cv2.distanceTransformWithLabels((~seed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(L.max()) + 1, np.int32); lut[L[seed]] = lab[seed]; assign = lut[L]
    ok = (fg > 0) & (dist <= frac * np.sqrt(np.median(areas))); out = []; changed = 0
    for i, a in enumerate(polys):
        old = np.asarray(a, float); reg = (ok & (assign == i + 1)).astype(np.uint8); new = None
        if reg.sum() > 20:
            n, lb, st, _ = cv2.connectedComponentsWithStats(reg, 8); comp = (lb == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
            cs = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if cs:
                hull = cv2.convexHull(max(cs, key=cv2.contourArea)); per = cv2.arcLength(hull, True)
                for eps in (0.01, 0.02, 0.03, 0.05):
                    ap = cv2.approxPolyDP(hull, eps * per, True).reshape(-1, 2)
                    if len(ap) == 4: new = ap.astype(float); break
                if new is None: new = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
                if grow:
                    cen = new.mean(0); v = new - cen; new = cen + v * (1 + grow / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1))
        if new is not None:
            gn, go = _poly(new.tolist()), _poly(old.tolist())
            if gn is not None and go is not None and go.area > 0:
                iou = gn.intersection(go).area / gn.union(go).area; r = gn.area / go.area
                if iou >= 0.75 and 0.85 <= r <= 1.3:
                    out.append([[round(float(x), 2), round(float(y), 2)] for x, y in new]); changed += 1; continue
        out.append(old.tolist())
    return out, changed

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'validate':
    import geom_poly
    from e53_dense_geom import poly, score_image, TR, GRP
    import e53_dense_geom as E53, e62_small_calib as E62
    def f1(t):
        R = t[0] / t[1] if t[1] else 0; P = t[2] / t[3] if t[3] else 0
        return 2 * R * P / (R + P) if R + P else 0.
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else 300; ND = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    small = list(np.random.RandomState(0).choice(open(HERE / 'vm4090/train_small_list.txt').read().split(), NS, replace=False))
    dense = list(np.random.RandomState(1).choice(open(HERE / 'vm4090/dense_list.txt').read().split(), ND, replace=False))
    size = {r['s']: r['size'] for r in json.load(open(HERE / 'f28_snap_by_size.json'))['rows']}
    Ys = json.load(open(HERE / 'e62_yolo_trainsmall.json')); Yd = json.load(open(HERE / 'e53_yolo_dense.json'))
    VARS = {'t8_g0': dict(thr=8, grow=0), 't8_g0.25': dict(thr=8, grow=0.25), 't20_g0.25': dict(thr=20, grow=0.25)}
    acc = collections.defaultdict(lambda: np.zeros(4))
    for kind, stems in (('small', small), ('dense', dense)):
        for s in stems:
            Lb = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); W, H = Lb['imageWidth'], Lb['imageHeight']; g = GRP[s]
            G = [p for p in (poly(x['points']) for x in Lb['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]
            imgp = TR / 'image' / f'{s}.jpg'; img = cv2.imread(str(imgp)); info = geom_poly.mask_info(imgp, 4)
            bx = (E62.prb if kind == 'small' else E53.prb)(s, W, H); Y = Ys if kind == 'small' else Yd
            meths = {'PRBgeom': [geom_poly.convert([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], info)[0] for b in bx],
                     'Y_f0': [o[2] for o in Y['f0'].get(s, []) if o[1] >= 0.4], 'Y_all': [o[2] for o in Y['all'].get(s, []) if o[1] >= 0.4]}
            sb = 'lt45' if size[s] < 45 else 'lt70' if size[s] < 70 else 'ge70'
            for m, Pr in meths.items():
                Pr = [p for p in Pr if poly(p) is not None]
                t0 = np.array(score_image(G, [poly(p) for p in Pr]))
                for grp in (kind, f'{kind}:{g}', f'size:{sb}'): acc[(m, 'orig', grp)] += t0
                for vn, kw in VARS.items():
                    sn, _ = snap(img, Pr, **kw); t = np.array(score_image(G, [poly(p) for p in sn]))
                    for grp in (kind, f'{kind}:{g}', f'size:{sb}'): acc[(m, vn, grp)] += t
    rep = collections.defaultdict(dict)
    for (m, v, grp), t in acc.items(): rep[(m, grp)][v] = f1(t)
    for (m, grp) in sorted(rep):
        r = rep[(m, grp)]; print(f'{m:8s} {grp:14s} orig {r["orig"]:.4f} ' + ' '.join(f'{v} {r[v] - r["orig"]:+.4f}' for v in VARS))
    json.dump({f'{m}|{grp}': r for (m, grp), r in rep.items()}, open(HERE / 'f31_snap_validate.json', 'w'), indent=1)
