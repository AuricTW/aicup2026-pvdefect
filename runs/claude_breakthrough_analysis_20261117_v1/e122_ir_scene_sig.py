"""11/27 P21: IR counterpart of the repeated-scene crack module. In the gray IR of the same scene, the module at the EO crack
position (right block, first column) shows 3 hot blobs at the same places as the EO white blobs (visual check test_031/133).
Label-free matcher on gray IR frames with 16-40 modules: module warped to 64x112 (long side vertical), feature = blurred (sigma 2)
white top-hat (11x11) clipped 8..60; seed template = the module in test_031 at the EO-crack grid position (u 0.5-0.65, lower half);
no refinement. Best of 4 flips.
Writes e122_ir_sig.json {frame: [[j, label, ncc], ...]}."""
import json, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; T = P / 'data/official/9_30_release/9_30_test_set'
d = json.load(open(HERE / 'Z_yoloEOt02_mvFuse_submission.json', encoding='utf-8'))
W, H = 64, 112

def order(p):
    s = p.sum(1); df = np.diff(p, axis=1)[:, 0]
    return np.array([p[np.argmin(s)], p[np.argmin(df)], p[np.argmax(s)], p[np.argmax(df)]], np.float32)

def feat(th, pts):
    p = np.array(pts, np.float32)
    if len(p) != 4: x0, y0 = p.min(0); x1, y1 = p.max(0); p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    o = order(p); w = np.linalg.norm(o[1] - o[0]); h = np.linalg.norm(o[3] - o[0])
    if w > h: o = np.roll(o, -1, axis=0)
    M = cv2.getPerspectiveTransform(o, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    f = cv2.warpPerspective(th, M, (W, H)).astype(np.float32)
    return cv2.GaussianBlur(np.clip(f, 8, 60) - 8, (0, 0), 2), min(w, h)

def z(f): f = f - f.mean(); return f / (np.linalg.norm(f) + 1e-6)
flips = [lambda f: f, lambda f: f[::-1, :], lambda f: f[:, ::-1], lambda f: f[::-1, ::-1]]
frames = []
for k in sorted(d):
    if '/IR/' not in k or not (16 <= len(d[k]) <= 40): continue
    im = cv2.imread(str(T / k))
    if cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].mean() > 40: continue  # gray only
    frames.append(k)
F = {}
for k in frames:
    g = cv2.cvtColor(cv2.imread(str(T / k)), cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    F[k] = [feat(th, b['points']) for b in d[k]]
seed_k = 'test/IR/image/test_031.jpg'; bs = d[seed_k]
C = np.array([np.array(b['points']).mean(0) for b in bs]); lo, hi = C.min(0), C.max(0); uv = (C - lo) / (hi - lo + 1e-6)
cand = [j for j in range(len(bs)) if 0.5 <= uv[j, 0] <= 0.65 and uv[j, 1] > 0.5]
seed = max(cand, key=lambda j: F[seed_k][j][0].sum())  # the candidate with most hot-blob mass
tpl = z(F[seed_k][seed][0])
def score(tpl):
    return {k: [[j, d[k][j]['label'], round(max(float((z(fl(f)) * tpl).sum()) for fl in flips), 4) if sz >= 12 else -1.0]
                for j, (f, sz) in enumerate(F[k])] for k in frames}
res = score(tpl)
good = []  # 11/27: refinement dropped (with clip 8..60 the >= 0.7 set had 788 modules and the template became generic)
json.dump(dict(seed=[seed_k, seed], n_refine=len(good), res=res), open(HERE / 'e122_ir_sig.json', 'w'))
best = sorted(((max(rr, key=lambda r: r[2]), k) for k, rr in res.items()), key=lambda t: -t[0][2])
print('gray IR frames', len(frames), 'seed', seed_k, seed, 'refine set', len(good))
for (j, lab, v), k in best[:60]:
    sec = sorted((r[2] for r in res[k]), reverse=True)[1]
    print(f'{k.split("/")[-1]} j{j} {lab:11s} {v:.3f} margin {v - sec:.3f} n{len(d[k])} hot_in_frame {sum(b["label"] == "hotspot" for b in d[k])}')
