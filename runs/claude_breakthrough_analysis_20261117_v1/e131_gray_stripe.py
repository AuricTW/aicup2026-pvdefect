"""11/27 P25: substring ("stripe") heating in gray IR modules (bypass-diode type, train G03 reasons '條狀高溫').
Per module (gray IR frames with 1-59 modules, gray only): warp to 48x96 with the LONG side vertical, drop a 10% border, split into 3 equal bands across the short side AND along the long side (best of the two), band level = median gray. stripe = max band - median of the other two bands; flat = spread of the
other two bands (must be small). Frame-normalised: z = stripe / (frame MAD of module stripe values).
Writes e131_stripe.json {frame: [[j, label, stripe, flat, z], ...]}."""
import json, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; T = P / 'data/official/9_30_release/9_30_test_set'
d = json.load(open(HERE / 'Z_mvFuse_crack6_irScene31_submission.json', encoding='utf-8'))
W, H = 48, 96

def order(p):
    s = p.sum(1); df = np.diff(p, axis=1)[:, 0]
    return np.array([p[np.argmin(s)], p[np.argmin(df)], p[np.argmax(s)], p[np.argmax(df)]], np.float32)

def warp(g, pts):
    p = np.array(pts, np.float32)
    if len(p) != 4: x0, y0 = p.min(0); x1, y1 = p.max(0); p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    o = order(p); w = np.linalg.norm(o[1] - o[0]); h = np.linalg.norm(o[3] - o[0])
    if w > h: o = np.roll(o, -1, axis=0)
    M = cv2.getPerspectiveTransform(o, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(g, M, (W, H)).astype(np.float32), min(w, h)

PSEUDO = set(Path(str(x)).stem for x in np.load(HERE / 'e25_module_quantiles.npz', allow_pickle=True)['key'])  # all 200 pseudo-colour frames
out = {}
for k in sorted(d):
    if '/IR/' not in k or not (1 <= len(d[k]) <= 59): continue
    if Path(k).stem in PSEUDO: continue
    im = cv2.imread(str(T / k))
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    rows = []
    for j, b in enumerate(d[k]):
        w, sz = warp(g, b['points'])
        if sz < 15: rows.append([j, b['label'], 0.0, 99.0]); continue
        c = w[10:-10, 5:-5]; best = None
        for ax in (1, 0):  # 1: bands across the short side (stripe along the long side); 0: bands along the long side
            L = c.shape[ax]; bands = [np.median(c[:, i * L // 3:(i + 1) * L // 3]) if ax == 1 else np.median(c[i * L // 3:(i + 1) * L // 3, :]) for i in range(3)]
            i = int(np.argmax(bands)); o = [bands[t] for t in range(3) if t != i]
            cand = (float(bands[i] - np.median(o)), float(abs(o[0] - o[1])), ax)
            if best is None or cand[0] - cand[1] > best[0] - best[1]: best = cand
        rows.append([j, b['label'], round(best[0], 2), round(best[1], 2)])
    v = np.array([r[2] for r in rows]); mad = np.median(np.abs(v - np.median(v))) + 1.0
    for r in rows: r.append(round(r[2] / mad, 2))
    out[k] = rows
json.dump(out, open(HERE / 'e131_stripe.json', 'w'))
allv = sorted(((r[2], r[4], r[3], k, r[0], r[1]) for k, rr in out.items() for r in rr if r[3] < 0.5 * max(r[2], 1)), reverse=True)
print('modules', sum(len(v) for v in out.values()))
for a in allv[:40]: print(a[0], a[1], a[2], a[3].split('/')[-1], a[4], a[5], len(d[a[3]]))
