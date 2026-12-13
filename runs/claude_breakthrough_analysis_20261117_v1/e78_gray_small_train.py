"""11/25 P10: gray small-scene IR hotspot rule on TRAIN, all groups (incl. groups without hotspots -> false positives count).
Frames with <= 59 GT modules. Module score variants (8%-shrunk bbox, gray = channel max):
  pk_c   = q99.5 - frame median(q99.5)          ; pk_cs = pk_c / sigma (frame noise, clipped std of median5 residual)
  ct_c   = (q99.5 - q50) - frame median          ; ct_cs = ct_c / sigma
Per variant: precision / recall at fixed score thresholds pooled over all groups, and per group FP counts. Writes e78 rows npz."""
import json, sys, collections, numpy as np, cv2
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e25_module_quantiles import pix
from e53_dense_geom import GRP, P
from b2_train_features import bbox_pts
TR = P / 'data/official/9_16_train_set/train/IR'
def frame_sigma(im, fg):
    m = cv2.erode(fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if m.sum() < 100: return np.nan
    lo, hi = np.percentile(im[m], [20, 80]); band = m & (im >= lo) & (im <= hi); r = (im - cv2.medianBlur(im, 5))[band]; r = r[np.abs(r) <= 6]
    return float(r.std()) + 1e-3
def feats(im, fg, polys):
    out = []
    for pts in polys:
        v = pix(im, fg, bbox_pts(pts)); out.append(None if v is None else (np.percentile(v, 99.5), np.percentile(v, 50)))
    return out
if __name__ == '__main__':
    R = []
    for lp in sorted((TR / 'label').glob('*.json')):
        s = lp.stem; L = json.load(open(lp, encoding='utf-8')); sh = [x for x in L['shapes'] if x['label'] in ('solar_panel', 'hotspot')]
        if not sh or len(sh) > 59: continue
        im = np.asarray(Image.open(TR / 'image' / f'{s}.jpg').convert('RGB')).max(2).astype(np.float32); fg = im > 4; sg = frame_sigma(im, fg)
        F = feats(im, fg, [x['points'] for x in sh]); ok = [i for i, f in enumerate(F) if f is not None]
        if not ok: continue
        pk = np.array([F[i][0] for i in ok]); q5 = np.array([F[i][1] for i in ok]); ct = pk - q5
        for i, a, b in zip(ok, pk - np.median(pk), ct - np.median(ct)): R.append((GRP[s], s, sh[i]['label'] == 'hotspot', a, b, sg, len(sh)))
    g, s, y, pk, ct, sg, nm = map(np.array, zip(*R)); y = y.astype(bool)
    np.savez(HERE / 'e78_rows.npz', g=g, s=s, y=y, pk=pk, ct=ct, sg=sg, nm=nm)
    print('modules', len(y), 'hotspots', y.sum(), 'frames', len(set(s)), 'groups', collections.Counter(g[y]))
    V = {'pk_c': pk, 'pk_cs': pk / sg, 'ct_c': ct, 'ct_cs': ct / sg}
    for k, v in V.items():
        o = np.argsort(-v); cy = np.cumsum(y[o]); line = []
        for K in (50, 100, 150, 200, 247, 300, 400):
            line.append(f'K{K}:P{cy[K-1]/K:.2f}/R{cy[K-1]/y.sum():.2f}')
        thr = v[o[246]]; fp = collections.Counter(g[(v >= thr) & ~y]); print(k.ljust(6), ' '.join(line), '| FP@K247 by group', dict(fp))
