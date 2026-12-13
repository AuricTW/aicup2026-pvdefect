"""11/24 Private track P2: solar/module geometry in gray-dense IR frames (Private-only scenes, test nearest groups G02/G12).
TRAIN dense groups G02/G06/G08/G09/G12 (249 IR frames). Compares, with the README section-5 TIoU (d3 score_image):
  PRB      : official baseline PRB-FPN (weights shipped by the organisers; most likely trained on all train -> in-sample),
             conf >= 0.25 per class, IR classes only, solar boxes overlapping a hotspot (IoU >= 0.5) dropped (yolo2dets rules)
  PRB+geom : PRB boxes -> geom_poly.convert (what the current submission does to test boxes, op geomQuad)
  Y_f0     : YOLO11m-seg IR trained WITHOUT G01+G02 (G02 out-of-sample; G06-G12 in-sample), class-agnostic NMS, quad / dp
  Y_all    : YOLO11m-seg IR trained on all groups (in-sample everywhere)
Metric: class-agnostic module F1 (GT = solar_panel + hotspot polygons, pred = all module boxes), per group and pooled; also
solar-only F1 with the hotspot GT modules removed from both sides is not needed (hotspots are ~1% of modules).
Writes e53_dense_geom.json."""
import json, csv, sys, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
from shapely.validation import make_valid
from shapely import STRtree
from shapely.ops import unary_union
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; sys.path.insert(0, str(HERE))
import geom_poly
TR = P / 'data/official/9_16_train_set/train/IR'
GRP = {r['frame_id']: r['group'] for r in csv.DictReader(open(P / 'runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv', encoding='utf-8'))}
stems = open(HERE / 'vm4090/dense_list.txt').read().split()
def poly(pts):
    g = Polygon(np.asarray(pts, float)) if len(pts) > 2 else box(*np.asarray(pts, float).ravel())
    if not g.is_valid: g = make_valid(g)
    return g if g.area > 0 else None
def score_image(G, Pr):
    if not G or not Pr: return 0., len(G), 0., len(Pr)
    tg = STRtree(G); sr = 0.; inter = {}
    for j, p in enumerate(Pr):
        for i in tg.query(p):
            a = G[i].intersection(p).area
            if a > 0: inter[(int(i), j)] = a
    for i, g in enumerate(G):
        cand = [(a, j) for (ii, j), a in inter.items() if ii == i]
        if not cand: continue
        a, j = max(cand, key=lambda t: (t[0], -t[1])); sr += (a / g.union(Pr[j]).area) * (a / g.area)
    best = {}
    for j, p in enumerate(Pr):
        cand = [(a, i) for (i, jj), a in inter.items() if jj == j]
        if not cand: continue
        a, i = max(cand, key=lambda t: (t[0], -t[1])); others = [G[k] for (k, jj) in inter if jj == j and k != i]
        o = (p.intersection(unary_union(others)).difference(G[i]).area / p.area) if others else 0.
        s = (a / G[i].union(p).area) * (1 - o)
        if i not in best or s > best[i]: best[i] = s
    return sr, len(G), sum(best.values()), len(Pr)
NAMES = ['crack', 'hotspot', 'solar_panel']
def prb(s, W, H):
    objs = []
    for line in open(HERE / 'e53_prb/det/labels' / f'{s}.txt'):
        v = line.split(); lab = NAMES[int(float(v[0]))]; c = float(v[5])
        if lab not in ('solar_panel', 'hotspot') or c < 0.25: continue
        xc, yc, w, h = map(float, v[1:5]); x0, x1 = max(0., (xc - w / 2) * W), min(W, (xc + w / 2) * W); y0, y1 = max(0., (yc - h / 2) * H), min(H, (yc + h / 2) * H)
        if x1 - x0 >= 1 and y1 - y0 >= 1: objs.append((lab, (x0, y0, x1, y1)))
    iou = lambda a, b: (lambda i: i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i))(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    an = [b for l, b in objs if l == 'hotspot']
    return [b for l, b in objs if not (l == 'solar_panel' and any(iou(b, a) >= .5 for a in an))]
def main():
    global acc, cnt
    Y = json.load(open(HERE / 'e53_yolo_dense.json'))
    acc = {}; cnt = {}
    def add(meth, g, t):
        for k in (g, 'ALL'): acc.setdefault(meth, {}).setdefault(k, np.zeros(4)); acc[meth][k] += t
    for s in stems:
        L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); W, H = L['imageWidth'], L['imageHeight']; g = GRP[s]
        G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]
        bx = prb(s, W, H); info = geom_poly.mask_info(TR / 'image' / f'{s}.jpg', 4)
        preds = {'PRB': [box(*b) for b in bx],
                 'PRB+geom': [poly(geom_poly.convert([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], info)[0]) for b in bx]}
        for name in ('f0', 'all'):
            for th in (0.25, 0.4, 0.55, 0.7):
                ob = [o for o in Y[name][s] if o[1] >= th]
                preds[f'Y_{name}_quad_{th}'] = [poly(o[2]) for o in ob]
                preds[f'Y_{name}_dp_{th}'] = [poly(o[3]) if len(o[3]) >= 3 else None for o in ob]
        for m, Pr in preds.items():
            Pr = [p for p in Pr if p is not None]; add(m, g, np.array(score_image(G, Pr)))
            cnt.setdefault(m, {}).setdefault(g, []).append(len(Pr) - len(G))
    def f1(t):
        R = t[0] / t[1] if t[1] else 0; Pp = t[2] / t[3] if t[3] else 0; return round(2 * R * Pp / (R + Pp), 4) if R + Pp else 0.
    grps = ['G02', 'G06', 'G08', 'G09', 'G12', 'ALL']; rep = {}
    print('method'.ljust(20), ' '.join(f'{x:>7s}' for x in grps), '  mean(npred-ngt) G02/G12')
    for m in acc:
        rep[m] = {k: f1(acc[m][k]) for k in grps}; rep[m]['dcount_G02'] = round(float(np.mean(cnt[m]['G02'])), 2); rep[m]['dcount_G12'] = round(float(np.mean(cnt[m]['G12'])), 2)
        print(m.ljust(20), ' '.join(f'{rep[m][k]:7.4f}' for k in grps), f"  {rep[m]['dcount_G02']:+.2f} {rep[m]['dcount_G12']:+.2f}")
    json.dump(rep, open(HERE / 'e53_dense_geom.json', 'w'), indent=1)

acc = {}; cnt = {}
if __name__ == '__main__': main()
