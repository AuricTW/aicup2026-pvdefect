"""g4: pseudo-colour cross-view label consistency on the CURRENT labels (U2B indexing == e25 rows for pseudo frames; identical labels
to P1_denseV4 except the 12 YOLO-geometry frames which are mapped separately). Direct links only (e95 definition). Read-only."""
import json, sys, collections, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; sys.path.insert(0, str(W))
from e26_bag_fit import prm, Q, QS, key, J, n
u2b = json.load(open(W / 'U2B_grayRm_crack4_submission.json', encoding='utf-8'))
f = prm('arc'); raw = f(Q[:, QS.index(99.5)]) - f(Q[:, QS.index(50)]); s = raw.copy()
for k in np.unique(key): m = key == k; s[m] = raw[m] - np.median(raw[m])
amb = set(map(tuple, json.load(open(W / 'e94_ambig.json'))))
row = {(Path(k).stem, int(j)): i for i, (k, j) in enumerate(zip(key, J))}
def build(thr=0.8, dmax=4, minm=5):
    nb = collections.defaultdict(set); npair = 0; fp = collections.defaultdict(set)
    for a, b, dx, dy, v, mt in json.load(open(W / 'e90_pairs.json')):
        if v < thr or len(mt) < minm or (a, b) in amb: continue
        npair += 1; cb = collections.Counter(ib for _, ib, _ in mt)
        for ia, ib, d in mt:
            if cb[ib] > 1 or d > dmax: continue
            x, y = row.get((a, ia)), row.get((b, ib))
            if x is not None and y is not None: nb[x].add(y); nb[y].add(x)
        fp[a].add(b); fp[b].add(a)
    return nb, npair, fp
nb, npair, fp = build()
hot = np.array([u2b[str(k)][int(j)]['label'] == 'hotspot' for k, j in zip(key, J)])
fused = np.array([(s[i] + sum(s[j] for j in nb[i])) / (1 + len(nb[i])) for i in range(n)])
order = np.argsort(-fused, kind='stable'); rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
print('rows', n, 'frames', len(np.unique(key)), 'hot', int(hot.sum()), 'top850 == hot?', bool((rank[hot] <= 850).all()), 'pairs used', npair, 'frames with pairs', len(fp))
pa = [(i, j) for i in nb for j in nb[i] if i < j]
hh = sum(hot[i] and hot[j] for i, j in pa); hs = sum(hot[i] != hot[j] for i, j in pa); ss = len(pa) - hh - hs
print('links', len(pa), 'hot-hot', hh, 'hot-solar', hs, 'solar-solar', ss, 'rows linked', sum(1 for i in range(n) if nb[i]))
deg = np.array([len(nb[i]) for i in range(n)]); ph = np.array([sum(hot[j] for j in nb[i]) for i in range(n)])
print('hot rows: linked', int((hot & (deg > 0)).sum()), 'of', int(hot.sum()), '| hot with all partners solar', int((hot & (deg > 0) & (ph == 0)).sum()),
      '| hot with <50% partners hot', int((hot & (deg > 0) & (ph < 0.5 * deg)).sum()))
print('solar rows with >=1 hot partner', int((~hot & (ph > 0)).sum()), '| solar with >=50% partners hot', int((~hot & (deg > 0) & (ph >= 0.5 * deg)).sum()),
      '| solar with all partners hot', int((~hot & (deg > 0) & (ph == deg)).sum()))
A = hot & (deg > 0) & (ph == 0); Bm = ~hot & (deg > 0) & (ph >= 0.5 * deg)
print('A (hot, all partners solar): rank pct', np.percentile(rank[A], [10, 50, 90]).round(0), 'deg', collections.Counter(deg[A].tolist()))
print('B (solar, >=50% partners hot): rank pct', np.percentile(rank[Bm], [10, 50, 90]).round(0), 'deg', collections.Counter(deg[Bm].tolist()))
# Candidate rules (count-neutral and not)
def inc(m): return sum(m[i] != m[j] for i, j in pa)
res = {}
# R1: second fusion iteration, top-K
f2 = np.array([(fused[i] + sum(fused[j] for j in nb[i])) / (1 + len(nb[i])) for i in range(n)])
new = np.zeros(n, bool); new[np.argsort(-f2, kind='stable')[:850]] = True
res['R1_fuse2_top850'] = new
# R2: majority vote incl. self (ties keep), one pass
v = np.array([(hot[i] + ph[i]) / (1 + deg[i]) for i in range(n)]); new = hot.copy(); new[(deg > 0) & (v > 0.5)] = True; new[(deg > 0) & (v < 0.5)] = False
res['R2_majority_selfvote'] = new
# R3: symmetric swap: flip A->solar and same number of best B (by fused) ->hot
bi = np.where(Bm)[0]; bi = bi[np.argsort(-fused[bi])]; ai = np.where(A)[0]; ai = ai[np.argsort(fused[ai])]; k = min(len(ai), len(bi))
new = hot.copy(); new[ai[:k]] = False; new[bi[:k]] = True; res['R3_swap_A_B_k%d' % k] = new
# R4: additions only: B -> hot ; R5 deletions only A-> solar
new = hot.copy(); new[Bm] = True; res['R4_add_B'] = new
new = hot.copy(); new[A] = False; res['R5_del_A'] = new
frames = np.array([Path(k).stem for k in key])
for nm, new in res.items():
    ch = new != hot
    print(nm, 'hot', int(new.sum()), 'in', int((new & ~hot).sum()), 'out', int((hot & ~new).sum()), 'inconsistent links', inc(hot), '->', inc(new), 'frames touched', len(set(frames[ch])))
np.savez(HERE / 'g4_pseudo.npz', hot=hot, fused=fused, f2=f2, rank=rank, deg=deg, ph=ph, A=A, B=Bm, **{k: v for k, v in res.items()})
# how connected is the pseudo set: frames without any accepted pair
allf = set(frames); print('pseudo frames', len(allf), 'with >=1 accepted pair', len(fp), 'median pair-degree', np.median([len(v) for v in fp.values()]))
# sensitivity to link thresholds
for thr, dmax in ((0.7, 6), (0.85, 3), (0.9, 3)):
    nb2, np2, _ = build(thr, dmax); pa2 = [(i, j) for i in nb2 for j in nb2[i] if i < j]
    print('thr', thr, 'd', dmax, 'pairs', np2, 'links', len(pa2), 'hot-hot', sum(hot[i] and hot[j] for i, j in pa2), 'hot-solar', sum(hot[i] != hot[j] for i, j in pa2))
