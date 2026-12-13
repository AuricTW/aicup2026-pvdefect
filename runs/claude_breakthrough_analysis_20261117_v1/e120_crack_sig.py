"""11/27 P20: multi-view propagation of the repeated-scene crack module (EO).
Finding: in the repeated small-array EO scene (IR 24-33 modules), our crack box sits on the same physical module (3 large white
blobs at fixed places) in 24 frames; several other frames of the scene show the identical module without a crack box.
Label-free matcher: every EO module of frames with 16-40 modules is warped to 96x160 (quad -> canonical, long side vertical);
feature = blurred (sigma 3) white top-hat 15x15 of gray, clipped at 30..120, so the large blobs dominate the busbar dots.
Template = mean feature of the scene crack crops that agree with each other (pairwise NCC > T0 with the medoid). Every module
gets NCC to the template (best of the 4 flips, because the warp's corner order may flip the module).
Usage: python -B e120_crack_sig.py -> e120_crack_sig.json {frame: [[j, label, ncc], ...]} and prints the ranking."""
import json, sys, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; T = P / 'data/official/9_30_release/9_30_test_set'
d = json.load(open(HERE / 'Z_yoloEOt02_mvFuse_submission.json', encoding='utf-8'))
W, H = 96, 160; T0 = 0.5

def order(p):
    s = p.sum(1); df = np.diff(p, axis=1)[:, 0]
    return np.array([p[np.argmin(s)], p[np.argmin(df)], p[np.argmax(s)], p[np.argmax(df)]], np.float32)

def feat(th, pts):
    p = np.array(pts, np.float32)
    if len(p) != 4: x0, y0 = p.min(0); x1, y1 = p.max(0); p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    o = order(p); w = np.linalg.norm(o[1] - o[0]); h = np.linalg.norm(o[3] - o[0])
    if w > h: o = np.roll(o, -1, axis=0)  # make the long side vertical
    M = cv2.getPerspectiveTransform(o, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    f = cv2.warpPerspective(th, M, (W, H)).astype(np.float32)
    f = cv2.GaussianBlur(np.clip(f, 30, 120) - 30, (0, 0), 3)
    return f, min(w, h)

def z(f): f = f - f.mean(); return f / (np.linalg.norm(f) + 1e-6)

frames = [k for k in sorted(d) if '/EO/' in k and 16 <= len(d[k]) <= 40]
F = {}
for k in frames:
    g = cv2.cvtColor(cv2.imread(str(T / k)), cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    F[k] = [feat(th, b['points']) for b in d[k]]
cr = [(k, j) for k in frames for j, b in enumerate(d[k]) if b['label'] == 'crack']
Z = np.stack([z(F[k][j][0]).ravel() for k, j in cr]); C = Z @ Z.T
med = int(np.argmax(np.median(C, 1))); core = [cr[i] for i in range(len(cr)) if C[med, i] > T0]
tpl = z(np.mean([F[k][j][0] for k, j in core], 0))
flips = [lambda f: f, lambda f: f[::-1, :], lambda f: f[:, ::-1], lambda f: f[::-1, ::-1]]
res = {}
for k in frames:
    res[k] = []
    for j, (f, sz) in enumerate(F[k]):
        v = max(float((z(fl(f)) * tpl).sum()) for fl in flips) if sz >= 20 else -1.0
        res[k].append([j, d[k][j]['label'], round(v, 4)])
json.dump(dict(core=[list(c) for c in core], res=res), open(HERE / 'e120_crack_sig.json', 'w'))
print('scene crack crops', len(cr), 'core', len(core), 'pairwise NCC median', round(float(np.median(C)), 3))
allv = sorted(((v, k, j, lab) for k in res for j, lab, v in res[k]), reverse=True)
print('top 60 modules by NCC:')
for v, k, j, lab in allv[:60]: print(f'  {k.split("/")[-1]} j{j} {lab:11s} {v:.3f}')
crv = sorted(v for v, k, j, lab in allv if lab == 'crack'); print('crack modules NCC', [round(x, 2) for x in crv])
best = {k: max(res[k], key=lambda r: r[2]) for k in res}
print('frames whose best module is a crack:', sum(1 for k in best if best[k][1] == 'crack'))
