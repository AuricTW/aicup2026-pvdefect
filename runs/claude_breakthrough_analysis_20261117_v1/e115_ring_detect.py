"""11/27 P19: hollow-square ("ring") markers inside pseudo-color modules.
Visual finding: some pseudo-color modules carry a small hollow square (about 5-12 px, darker outline, bright interior), often at the
centre of a hot halo; the same physical module shows it in neighbouring frames (fixed to the module, not a camera overlay).
Detector (label-free): black top-hat (5x5) on gray Y inside the module polygon eroded by 7 px, bright pixels only (Y > 150),
connected components 4-14 px wide/high; a ring needs a closed hole (HOLE=1) or, if HOLE=0, a >= 5x5 blob of area >= 12.
Usage: python e115_ring_detect.py <HOLE 0/1> <tophat threshold> -> e115_ring_h{HOLE}_t{TB}.npz (aligned with e25 rows)."""
import json, sys, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent
IMG = HERE.parents[1] / 'data/official/9_30_release/9_30_test_set/test/IR/image'
HOLE = int(sys.argv[1]); TB = float(sys.argv[2])
z = np.load(HERE / 'e25_module_quantiles.npz', allow_pickle=True); key = z['key']; J = z['j']
f = np.load(HERE / 'e92_fuse.npz')['fused']
d = json.load(open(HERE / 'Z_yoloEOt02_mvFuse_submission.json', encoding='utf-8'))
lab = np.array([d[str(k)][int(j)]['label'] == 'hotspot' for k, j in zip(key, J)])
rank = np.empty(len(f), int); rank[np.argsort(-f, kind='stable')] = np.arange(len(f))
score = np.zeros(len(f)); pos = np.zeros((len(f), 2)); nring = np.zeros(len(f), int)
for k in np.unique(key):
    im = cv2.imread(str(IMG / str(k).split('/')[-1]))
    Y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bh = cv2.morphologyEx(Y, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    for i in np.where(key == k)[0]:
        p = np.array(d[str(k)][int(J[i])]['points'], np.float32)
        m = np.zeros(Y.shape, np.uint8); cv2.fillPoly(m, [p.astype(np.int32)], 1); m = cv2.erode(m, np.ones((7, 7), np.uint8))
        if m.sum() < 50: continue
        b = (bh > TB) & (m > 0) & (Y > 150)
        n, lb, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
        best = 0
        for c in range(1, n):
            x, y, w, h, a = st[c]
            if not (4 <= w <= 14 and 4 <= h <= 14 and a >= 8): continue
            comp = (lb[y:y + h, x:x + w] == c).astype(np.uint8)
            nn, _ = cv2.connectedComponents(np.pad(1 - comp, 1, constant_values=1), connectivity=4)
            holes = nn - 2
            if holes >= 1 or (HOLE == 0 and w >= 5 and h >= 5 and a >= 12):
                nring[i] += 1; sc = a * (1 + holes)
                if sc > best: best = sc; pos[i] = (x + w / 2, y + h / 2)
        score[i] = best
out = HERE / f'e115_ring_h{HOLE}_t{int(TB)}.npz'
np.savez(out, score=score, pos=pos, nring=nring, rank=rank, lab=lab)
has = score > 0
print(out.name, 'modules with ring', int(has.sum()), 'selected', int((has & lab).sum()), 'unselected', int((has & ~lab).sum()))
for lo, hi in [(0, 200), (200, 500), (500, 850), (850, 1500), (1500, 4000), (4000, 17000)]:
    mm = (rank >= lo) & (rank < hi); print(f'  rank {lo}-{hi}: {int(mm.sum())} modules, ring share {has[mm].mean():.3f}')
