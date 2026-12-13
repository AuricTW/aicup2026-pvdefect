"""11/25 P11: IR module correspondences between overlapping pseudo-color frames.
For EO pairs (e82, >= 30 inliers, near-translation H), estimate IR translation: initial = EO shift x scale (fitted), refined by
masked NCC search on IR luminance (+-20 px). Accept if NCC >= 0.6 on >= 15% overlap. Map module centres A->B; match to the B module
whose box contains the mapped centre (IoU of shifted boxes >= 0.5). Writes e90_pairs.json: [a, b, dx, dy, ncc, [[ia, ib, iou], ...]]."""
import pathlib as _pl; PROJECT_ROOT = _pl.Path(__file__).resolve().parents[2].as_posix()  # package root
import json, sys, numpy as np, cv2
from pathlib import Path
from multiprocessing import Pool
HERE = Path(__file__).resolve().parent
TE = Path(PROJECT_ROOT + r'/data/official/9_30_release/9_30_test_set/test/IR/image')
S = json.load(open(HERE / 'Z_q995K850_g40_yoloDS_yoloEOt02_submission.json', encoding='utf-8'))
def boxes(st): return [np.array(x['points'], float) for x in S[f'test/IR/image/{st}.jpg']]
def lum(st):
    im = cv2.imread(str(TE / f'{st}.jpg')).astype(np.float32); y = 0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]; return y, (im.max(2) > 12)
def shift_ncc(A, B, dx, dy):
    (ya, ma), (yb, mb) = A, B; h, w = ya.shape; dx, dy = int(dx), int(dy)
    x0, x1 = max(0, -dx), min(w, w - dx); y0, y1 = max(0, -dy), min(h, h - dy)
    if x1 - x0 < 50 or y1 - y0 < 50: return -1, 0
    a = ya[y0:y1, x0:x1]; b = yb[y0 + dy:y1 + dy, x0 + dx:x1 + dx]; m = ma[y0:y1, x0:x1] & mb[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    if m.sum() < 0.15 * h * w * 0.5: return -1, m.sum()
    a = a[m] - a[m].mean(); b = b[m] - b[m].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6)), int(m.sum())
def job(r):
    a, b, _, ni, H = r; H = np.array(H); A, B = lum(a), lum(b); best = (-1, 0, 0, 0)
    for sc in (0.80, 0.86):  # EO(960) -> IR pixel scale candidates; note H maps a->b in EO coords
        cx, cy = -H[0, 2] * sc, -H[1, 2] * sc   # content moves by +t in b => a pixel (x) in a is at x + t in b
        cx, cy = H[0, 2] * sc, H[1, 2] * sc
        for ddx in range(-24, 25, 2):
            for ddy in range(-24, 25, 2):
                v, m = shift_ncc(A, B, cx + ddx, cy + ddy)
                if v > best[0]: best = (v, cx + ddx, cy + ddy, m)
    v, dx, dy, m = best
    for ddx in (-1, 0, 1):
        for ddy in (-1, 0, 1):
            v2, m2 = shift_ncc(A, B, dx + ddx, dy + ddy)
            if v2 > best[0]: best = (v2, dx + ddx, dy + ddy, m2)
    v, dx, dy, m = best; mt = []
    if v >= 0.6:
        Ba = boxes(a); Bb = boxes(b); Cb = np.array([p.mean(0) for p in Bb])
        for ia, p in enumerate(Ba):
            c = p.mean(0) + (dx, dy); d = np.sqrt(((Cb - c) ** 2).sum(1)); ib = int(d.argmin())
            wa = np.ptp(p, 0); 
            if d[ib] < 0.25 * wa.min(): mt.append((ia, ib, round(float(d[ib]), 1)))
    return (a, b, int(dx), int(dy), round(v, 3), mt)
if __name__ == '__main__':
    R = [r for r in json.load(open(HERE / 'e82_overlap_eo_self.json')) if r[3] >= 30 and abs(np.array(r[4])[2, :2]).max() < 1e-3]
    print('candidate pairs', len(R), flush=True)
    with Pool(14) as P: out = P.map(job, R)
    json.dump(out, open(HERE / 'e90_pairs.json', 'w'))
    ok = [o for o in out if o[4] >= 0.6 and len(o[5]) >= 5]
    print('accepted', len(ok), 'module links', sum(len(o[5]) for o in ok), 'ncc hist', np.histogram([o[4] for o in out], bins=[-1, 0, .4, .6, .7, .8, .9, 1])[0])
