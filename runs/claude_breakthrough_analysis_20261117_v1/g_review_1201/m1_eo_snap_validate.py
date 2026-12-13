"""12/01 M1: TRAIN validation of the canonical f31 'snap to foreground' rule on EO frames (never validated before; f31 validate
mode covers IR only). README s.5 TIoU, class-agnostic module F1 (GT = solar_panel + crack polygons), same scorer as e53/e66.
Methods (same as e66): PRBgeom (official PRB boxes + geom_poly, mask thr 12 = what non-YOLO test EO frames carry; in-sample on
train), Yf0 (YOLO EO quads trained without G01+G02 -> out-of-sample there), Yall (in-sample).
Variants: f31.snap(thr, frac=0.25, grow).  Read-only on train; writes m1_eo_snap_validate.json next to this file.
Usage: python -B m1_eo_snap_validate.py [n_frames=400] [workers=12]"""
import json, sys, collections, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; sys.path.insert(0, str(W))
VARS = {'t8_g0.25': dict(thr=8, grow=0.25), 't12_g0.25': dict(thr=12, grow=0.25), 't8_g0': dict(thr=8, grow=0)}
MS = ('PRBgeom', 'Yf0', 'Yall')

def work(s):
    import geom_poly
    from f31_snap import snap
    from e53_dense_geom import poly, score_image, GRP, P
    from e66_eo_calib import prb, THR, TH
    TR = P / 'data/official/9_16_train_set/train/EO'
    global _Y
    try: _Y
    except NameError: _Y = json.load(open(W / 'e65_yolo_eo_train.json'))
    L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); Wd, H = L['imageWidth'], L['imageHeight']
    G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'crack')) if p is not None]
    if not G: return None
    imgp = TR / 'image' / f'{s}.jpg'; img = cv2.imread(str(imgp)); info = geom_poly.mask_info(imgp, THR)
    bx = prb(W / 'e65_prb/det/labels' / f'{s}.txt', Wd, H); B = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in bx]
    M = {'PRBgeom': [geom_poly.convert(p, info)[0] for p in B], 'Yf0': [o[2] for o in _Y['f0'][s] if o[1] >= TH], 'Yall': [o[2] for o in _Y['all'][s] if o[1] >= TH]}
    med = float(np.median([np.sqrt(g.area) for g in G])); out = dict(s=s, g=GRP[s], ngt=len(G), size=med)
    for m, Pr in M.items():
        Pr = [p for p in Pr if poly(p) is not None]
        r = {'orig': list(score_image(G, [poly(p) for p in Pr]))}
        for vn, kw in VARS.items():
            sn, ch = snap(img, Pr, **kw); r[vn] = list(score_image(G, [poly(p) for p in sn])); r[vn + '_chg'] = ch
        r['n'] = len(Pr); out[m] = r
    return out

def f1(t):
    R = t[0] / t[1] if t[1] else 0; Pp = t[2] / t[3] if t[3] else 0
    return 2 * R * Pp / (R + Pp) if R + Pp else 0.

if __name__ == '__main__':
    import multiprocessing as mp
    NF = int(sys.argv[1]) if len(sys.argv) > 1 else 400; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    stems = sorted(p.stem for p in (W.parents[1] / 'data/official/9_16_train_set/train/EO/label').glob('*.json'))
    stems = list(np.random.RandomState(0).choice(stems, min(NF, len(stems)), replace=False))
    with mp.Pool(NW) as pool: rows = [r for r in pool.imap_unordered(work, stems, chunksize=2) if r]
    acc = collections.defaultdict(lambda: np.zeros(4))
    for r in rows:
        sb = 'lt60' if r['size'] < 60 else 'lt120' if r['size'] < 120 else 'ge120'
        for m in MS:
            for v in ['orig'] + list(VARS):
                for grp in ('ALL', 'g:' + r['g'], 'size:' + sb): acc[(m, v, grp)] += np.array(r[m][v])
    rep = collections.defaultdict(dict)
    for (m, v, grp), t in acc.items(): rep[f'{m}|{grp}'][v] = round(f1(t), 5)
    for k in sorted(rep):
        r = rep[k]; print(f'{k:22s} orig {r["orig"]:.4f} ' + ' '.join(f'{v} {r[v] - r["orig"]:+.4f}' for v in VARS))
    # per-frame sign statistics for the canonical variant
    for m in MS:
        d = np.array([f1(r[m]['t8_g0.25']) - f1(r[m]['orig']) for r in rows])
        print(m, 'per-frame dF1 t8_g0.25: mean %+.4f median %+.4f  frac>0 %.2f  frac<-0.01 %.2f  min %+.3f' % (d.mean(), np.median(d), (d > 0).mean(), (d < -0.01).mean(), d.min()))
    json.dump(dict(n=len(rows), pooled=rep, rows=rows), open(HERE / 'm1_eo_snap_validate.json', 'w'))
