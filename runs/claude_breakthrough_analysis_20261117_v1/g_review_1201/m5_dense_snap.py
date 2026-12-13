"""12/01 M5: dense-IR snap with an anti-merge guard = canonical f31.snap (unchanged parameters) + two label-free guards:
  frame guard : skip the frame when the OLD polygons already overlap each other by more than OVL_MAX of the covered area
                (raster, as e56/e59 'overlap'). Train dense frames never exceed 0.078 (ledger #27), so frames above 0.08 are
                outside the train-validated range (PRB/YOLO failure frames such as test_358) and are left untouched.
  object guard: revert a snapped polygon when its overlap with the other polygons grew by more than UP (merge symptom).
validate: TRAIN dense frames (README s.5 TIoU, class-agnostic module F1) for PRBraw / PRBgeom / Y_f0 / Y_all, canonical vs guarded.
Usage: python -B m5_dense_snap.py validate [n_dense=249]"""
import json, sys, collections, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; sys.path.insert(0, str(W))
from f31_snap import snap, _poly
from shapely.ops import unary_union
from shapely import STRtree
OVL_MAX, UP = 0.08, 0.05

def quad(a):
    return [[a[0][0], a[0][1]], [a[1][0], a[0][1]], [a[1][0], a[1][1]], [a[0][0], a[1][1]]] if len(a) == 2 else a
def frame_overlap(shape, polys):
    cnt = np.zeros(shape, np.int16)
    for a in polys:
        m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(a, float)).astype(np.int32)], 1); cnt += m
    return float((cnt >= 2).sum() / max((cnt > 0).sum(), 1))
def obj_overlap(polys):
    G = [_poly(p) for p in polys]; idx = [i for i, g in enumerate(G) if g is not None]; t = STRtree([G[i] for i in idx]); out = np.zeros(len(G))
    for a, i in enumerate(idx):
        o = [G[idx[j]] for j in t.query(G[i]) if j != a and G[idx[j]].intersects(G[i])]
        out[i] = G[i].intersection(unary_union(o)).area / G[i].area if o else 0.
    return out
def dsnap(img, polys, thr=8, frac=0.25, grow=0.25, ovl_max=OVL_MAX, up=UP):
    """returns (new_polys, n_changed, info)"""
    old = [quad(p) for p in polys]; fo = frame_overlap(img.shape[:2], old)
    if fo > ovl_max: return old, 0, dict(frame_overlap=fo, skipped=True, reverted=0)
    new, ch = snap(img, old, thr=thr, frac=frac, grow=grow)
    oo, on = obj_overlap(old), obj_overlap(new); rev = 0
    for i in np.where(on - oo > up)[0]:
        if new[i] != old[i]: new[i] = old[i]; rev += 1
    return new, ch - rev, dict(frame_overlap=fo, skipped=False, reverted=rev)

def _val(s):
    import geom_poly
    from e53_dense_geom import poly, score_image, TR, GRP
    import e53_dense_geom as E53
    global _Yd
    try: _Yd
    except NameError: _Yd = json.load(open(W / 'e53_yolo_dense.json'))
    Lb = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); Wd, H = Lb['imageWidth'], Lb['imageHeight']; g = GRP[s]
    G = [p for p in (poly(x['points']) for x in Lb['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]
    imgp = TR / 'image' / f'{s}.jpg'; img = cv2.imread(str(imgp)); info = geom_poly.mask_info(imgp, 4); bx = E53.prb(s, Wd, H)
    B = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in bx]
    meths = {'PRBraw': B, 'PRBgeom': [geom_poly.convert(p, info)[0] for p in B],
             'Y_f0': [o[2] for o in _Yd['f0'].get(s, []) if o[1] >= 0.4], 'Y_all': [o[2] for o in _Yd['all'].get(s, []) if o[1] >= 0.4]}
    row = dict(s=s, g=g)
    for m, Pr in meths.items():
        Pr = [p for p in Pr if poly(p) is not None]
        t0 = list(score_image(G, [poly(p) for p in Pr])); sn, _ = snap(img, Pr); t1 = list(score_image(G, [poly(p) for p in sn]))
        gd, _, inf = dsnap(img, Pr); t2 = list(score_image(G, [poly(p) for p in gd]))
        row[m] = dict(t0=t0, t1=t1, t2=t2, fo=inf['frame_overlap'], skipped=inf['skipped'], reverted=inf['reverted'])
    return row

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'validate':
    import multiprocessing as mp
    def f1(t):
        R = t[0] / t[1] if t[1] else 0; P = t[2] / t[3] if t[3] else 0
        return 2 * R * P / (R + P) if R + P else 0.
    allst = open(W / 'vm4090/dense_list.txt').read().split(); ND = int(sys.argv[2]) if len(sys.argv) > 2 else len(allst); NW = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    dense = allst if ND >= len(allst) else list(np.random.RandomState(1).choice(allst, ND, replace=False))
    with mp.Pool(NW) as pool: rows = list(pool.imap_unordered(_val, dense, chunksize=2))
    acc = collections.defaultdict(lambda: np.zeros(4)); st = collections.Counter(); MS = ('PRBraw', 'PRBgeom', 'Y_f0', 'Y_all')
    for r in rows:
        for m in MS:
            st[(m, 'skipped')] += r[m]['skipped']; st[(m, 'reverted')] += r[m]['reverted']; st[(m, 'frames')] += 1
            for grp in ('ALL', r['g']):
                acc[(m, 'orig', grp)] += np.array(r[m]['t0']); acc[(m, 'snap', grp)] += np.array(r[m]['t1']); acc[(m, 'dsnap', grp)] += np.array(r[m]['t2'])
    rep = collections.defaultdict(dict)
    for (m, v, grp), t in acc.items(): rep[f'{m}|{grp}'][v] = round(f1(t), 5)
    for k in sorted(rep): r = rep[k]; print(f'{k:14s} orig {r["orig"]:.4f} snap {r["snap"] - r["orig"]:+.4f} dsnap {r["dsnap"] - r["orig"]:+.4f}')
    for m in MS:
        d = np.array([f1(r[m]['t2']) - f1(r[m]['t0']) for r in rows]); fo = np.array([r[m]['fo'] for r in rows])
        print(m, 'per-frame dsnap dF1: mean %+.4f  frac>0 %.2f  frac<-0.01 %.2f  min %+.3f | frame_overlap max %.3f p95 %.3f | skipped %d reverted %d of %d frames' % (d.mean(), (d > 0).mean(), (d < -0.01).mean(), d.min(), fo.max(), np.percentile(fo, 95), st[(m, 'skipped')], st[(m, 'reverted')], st[(m, 'frames')]))
    json.dump(dict(pooled=rep, rows=rows, OVL_MAX=OVL_MAX, UP=UP), open(HERE / 'm5_dense_snap_validate.json', 'w'))
