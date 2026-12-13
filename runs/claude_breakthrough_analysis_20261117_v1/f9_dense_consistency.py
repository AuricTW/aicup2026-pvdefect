"""11/28 F9: multi-view label consistency of the Private gray-dense IR frames (f6 sequences that contain >= 60-module frames).
For every pair of frames in the same dense sequence, register IR -> IR (SIFT on CLAHE gray, native 640x512, ratio 0.75,
RANSAC 3 px; accepted: inliers >= 40 and ratio >= 0.35). Map each module polygon of frame a into b; a module pair is the same
physical module when IoU >= 0.5 (one-to-one, best). Reports label agreement (hotspot / solar) and per-module max-|top-hat|
statistics (white top-hat 15x15, p99.5 inside the module, as e13 'th995'). Writes f9_dense_pairs.json and f9_dense_modules.json.
No labels are changed."""
import json, collections, numpy as np, cv2
from pathlib import Path
from shapely.geometry import Polygon
HERE = Path(__file__).resolve().parent; TE = HERE.parents[1] / 'data/official/9_30_release/9_30_test_set/test/IR/image'
sub = json.load(open(HERE / 'U3_yoloPseudo12_on_U2B_submission.json', encoding='utf-8'))
cat = {r['s']: r for r in json.load(open(HERE / 'f1_catalog.json'))}
seqs = [s for s in json.load(open(HERE / 'f6_sequences.json')) if any((not cat[x]['pseudo']) and cat[x]['nI'] >= 41 for x in s)]
key = lambda s: f'test/IR/image/{s}.jpg'
sift = cv2.SIFT_create(nfeatures=3000); bf = cv2.BFMatcher(); cl = cv2.createCLAHE(2.0, (8, 8)); cache = {}
def load(s):
    if s not in cache:
        g = cv2.imread(str(TE / f'{s}.jpg'), cv2.IMREAD_GRAYSCALE); kp, de = sift.detectAndCompute(cl.apply(g), None)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        vals = []
        for b in sub[key(s)]:
            m = np.zeros(g.shape, np.uint8); a = np.asarray(b['points'], float)
            if len(a) == 2: (x0, y0), (x1, y1) = a; a = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            cv2.fillPoly(m, [a.astype(np.int32)], 1); v = th[m > 0]
            vals.append(float(np.percentile(v, 99.5)) if v.size > 20 else 0.0)
        cache[s] = (np.float32([k.pt for k in kp]), de, g.shape, vals)
    return cache[s]
def quad(p):
    a = np.asarray(p, float)
    if len(a) == 2: (x0, y0), (x1, y1) = a; a = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return a
def poly(a):
    g = Polygon(a); return g if g.is_valid and g.area > 0 else g.buffer(0)
pairs, mods = [], {}
for si, s in enumerate(seqs):
    for x in s:
        _, _, _, vals = load(x)
        for j, b in enumerate(sub[key(x)]): mods[f'{x}:{j}'] = dict(seq=si, label=b['label'], th=round(vals[j], 1), n=len(sub[key(x)]))
    for i, a in enumerate(s):
        for b in s[i + 1:]:
            pa, da, _, _ = load(a); pb, db, shp, _ = load(b)
            if da is None or db is None: continue
            m = [p for p, q in bf.knnMatch(da, db, k=2) if p.distance < 0.75 * q.distance]
            if len(m) < 12: continue
            H, msk = cv2.findHomography(pa[[p.queryIdx for p in m]], pb[[p.trainIdx for p in m]], cv2.RANSAC, 3.0)
            if H is None or msk.sum() < 40 or msk.sum() / len(m) < 0.35: continue
            A = sub[key(a)]; B = [poly(quad(o['points'])) for o in sub[key(b)]]; img = Polygon([(0, 0), (shp[1], 0), (shp[1], shp[0]), (0, shp[0])])
            cand = []
            for j, o in enumerate(A):
                g = poly(cv2.perspectiveTransform(quad(o['points']).reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2))
                if g.area <= 0 or g.intersection(img).area / g.area < 0.9: continue
                for t, p in enumerate(B):
                    it = g.intersection(p).area
                    if it > 0:
                        u = it / g.union(p).area
                        if u >= 0.5: cand.append((u, j, t))
            used_a, used_b = set(), set()
            for u, j, t in sorted(cand, reverse=True):
                if j in used_a or t in used_b: continue
                used_a.add(j); used_b.add(t); pairs.append([f'{a}:{j}', f'{b}:{t}', round(u, 3), int(msk.sum())])
json.dump(pairs, open(HERE / 'f9_dense_pairs.json', 'w')); json.dump(mods, open(HERE / 'f9_dense_modules.json', 'w'))
agree = collections.Counter((mods[p]['label'], mods[q]['label']) for p, q, u, n in pairs)
print('dense sequences', len(seqs), 'frames', sum(len(s) for s in seqs), 'module correspondences', len(pairs), 'label pairs', dict(agree))
