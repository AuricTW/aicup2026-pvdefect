"""11/28 F11: TRAIN validation (real GT) of dense-frame hotspot rules, single-view vs multi-view.
Frames: train IR frames of the dense groups (G02, G06, G08, G09, G12). Candidate pairs: same group, top-12 by IR embedding (f2).
IR -> IR SIFT registration on CLAHE gray (ratio 0.75, RANSAC 3 px; inliers >= 40, ratio >= 0.35). GT module polygons are mapped
and matched one-to-one at IoU >= 0.5 -> physical modules (connected components). Per view th995 (e11 definition).
Rules (per view label):
  A gate2   : hot iff th >= 40 and the frame has <= 2 modules with th >= 40 (current Private rule)
  B mv      : multi-view module -> hot iff median(th over views) >= TM ; single-view -> hot iff th >= TS ; no gate
Reports per-group view-level TP/FP/FN and pooled F1 for A and a grid of (TM, TS). Writes f11_train_dense_mv.json."""
import json, csv, collections, numpy as np, cv2
from pathlib import Path
from shapely.geometry import Polygon
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; TR = P / 'data/official/9_16_train_set/train/IR'
G = {r['frame_id']: r['group'] for r in csv.DictReader(open(P / 'runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv', encoding='utf-8'))}
src = open(HERE / 'e11_tophat_train.py', encoding='utf-8').read()
exec(src[src.index('def th995'):src.index('    return float(np.percentile(t[m], 99.5))')] + '    return float(np.percentile(t[m], 99.5)), 0.0\n')
z = np.load(HERE / 'f2_embed.npz'); N, S, M, F = z['names'], z['split'], z['mod'], z['feat']
idx = {str(N[i]): i for i in range(len(N)) if S[i] == 'train' and M[i] == 'IR'}
frames = [s for s in idx if G.get(s) in ('G02', 'G06', 'G08', 'G09', 'G12')]
sift = cv2.SIFT_create(nfeatures=3000); bf = cv2.BFMatcher(); cl = cv2.createCLAHE(2.0, (8, 8))
def quad(p):
    a = np.asarray(p, float)
    if len(a) == 2: (x0, y0), (x1, y1) = a; a = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return a
def poly(a):
    g = Polygon(a); return g if g.is_valid and g.area > 0 else g.buffer(0)
D = {}
for s in frames:
    g = cv2.imread(str(TR / 'image' / f'{s}.jpg'), cv2.IMREAD_GRAYSCALE); fg = g > 4
    sh = [x for x in json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8'))['shapes'] if x['label'] in ('solar_panel', 'hotspot')]
    kp, de = sift.detectAndCompute(cl.apply(g), None)
    ths = []
    for x in sh:
        r = th995(g, fg, quad(x['points'])); ths.append(r[0] if r else 0.0)
    D[s] = dict(pts=np.float32([k.pt for k in kp]), de=de, shape=g.shape, lab=[x['label'] for x in sh], th=ths, q=[quad(x['points']) for x in sh])
pairs = set()
for s in frames:
    cand = [t for t in frames if t != s and G[t] == G[s]]
    sims = F[[idx[t] for t in cand]] @ F[idx[s]]
    for t in np.argsort(-sims)[:12]: pairs.add(tuple(sorted((s, cand[t]))))
links = []
for a, b in sorted(pairs):
    A, B = D[a], D[b]
    if A['de'] is None or B['de'] is None: continue
    m = [p for p, q in bf.knnMatch(A['de'], B['de'], k=2) if p.distance < 0.75 * q.distance]
    if len(m) < 12: continue
    H, msk = cv2.findHomography(A['pts'][[p.queryIdx for p in m]], B['pts'][[p.trainIdx for p in m]], cv2.RANSAC, 3.0)
    if H is None or msk.sum() < 40 or msk.sum() / len(m) < 0.35: continue
    BP = [poly(q) for q in B['q']]; img = Polygon([(0, 0), (B['shape'][1], 0), (B['shape'][1], B['shape'][0]), (0, B['shape'][0])]); cand = []
    for j, q in enumerate(A['q']):
        g = poly(cv2.perspectiveTransform(q.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2))
        if g.area <= 0 or g.intersection(img).area / g.area < 0.9: continue
        for t, p in enumerate(BP):
            it = g.intersection(p).area
            if it > 0 and it / g.union(p).area >= 0.5: cand.append((it / g.union(p).area, j, t))
    ua, ub = set(), set()
    for u, j, t in sorted(cand, reverse=True):
        if j in ua or t in ub: continue
        ua.add(j); ub.add(t); links.append((f'{a}:{j}', f'{b}:{t}'))
import pickle; pickle.dump(dict(links=links, D={k: dict(lab=v['lab'], th=v['th']) for k, v in D.items()}, G={s: G[s] for s in frames}), open(HERE / 'f11_cache.pkl', 'wb'))
par = {f'{s}:{j}': f'{s}:{j}' for s in frames for j in range(len(D[s]['lab']))}
def f(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in links: par[f(a)] = f(b)
comp = collections.defaultdict(list)
for m in par: comp[f(m)].append(m)
get = lambda m: (D[m.split(':')[0]], int(m.split(':')[1]))
cons = collections.Counter()
for a, b in links:
    (A, j), (B, t) = get(a), get(b); cons[(A['lab'][j], B['lab'][t])] += 1
def evaluate(rule):
    st = collections.defaultdict(lambda: [0, 0, 0])
    for v in comp.values():
        for m in v:
            d, j = get(m); g = G[m.split(':')[0]]; y = d['lab'][j] == 'hotspot'; p = rule(m, v)
            st[g][0] += p and y; st[g][1] += p and not y; st[g][2] += y and not p
    tp, fp, fn = (sum(x[i] for x in st.values()) for i in range(3))
    return dict(per_group={g: tuple(x) for g, x in sorted(st.items())}, f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4), tp=tp, fp=fp, fn=fn)
hits = {s: sum(t >= 40 for t in D[s]['th']) for s in frames}
def gate2(m, v):
    d, j = get(m); return d['th'][j] >= 40 and hits[m.split(':')[0]] <= 2
def mv(TM, TS):
    def r(m, v):
        if len(v) >= 2: return float(np.median([get(x)[0]['th'][get(x)[1]] for x in v])) >= TM
        d, j = get(m); return d['th'][j] >= TS
    return r
res = dict(n_frames=len(frames), pairs=len(pairs), links=len(links), physical=len(comp), multi=sum(len(v) > 1 for v in comp.values()),
           gt_consistency={f'{a}|{b}': n for (a, b), n in cons.items()}, A_gate2=evaluate(gate2), B={})
for TM in (30, 35, 40, 45):
    for TS in (40, 50, 60, 80):
        res['B'][f'{TM}_{TS}'] = evaluate(mv(TM, TS))
json.dump(res, open(HERE / 'f11_train_dense_mv.json', 'w'), indent=1)
print({k: v for k, v in res.items() if k not in ('B',)})
for k, v in res['B'].items(): print(k, v['f1'], v['tp'], v['fp'], v['fn'], v['per_group'])
