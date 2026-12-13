"""11/25 P11 builder: pseudo-color hotspot top-850 by multi-view fused score.
Links: e90 IR pairs with NCC >= 0.8, >= 5 module matches, not period-ambiguous (e94), one-to-one, centre distance <= 4 px.
fused_i = mean of the current score (arc q99.5 - q50, frame-median centred) over i and its direct partners (no transitive merging).
Train G02 check (e93): GT labels are identical across linked views (1896/1896 pairs), so the label is a property of the physical module.
Only pseudo-color IR labels change (hotspot <-> solar_panel); hotspot reason = the pseudo-color microcrack reason; geometry unchanged.
Usage: python -B e95_build_mv.py <base_submission.json> <out_name>"""
import json, sys, hashlib, subprocess, collections, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
from e26_bag_fit import prm, Q, QS, key, J, n
base, out = sys.argv[1], sys.argv[2]; cur = json.load(open(HERE / base, encoding='utf-8'))
f = prm('arc'); raw = f(Q[:, QS.index(99.5)]) - f(Q[:, QS.index(50)]); s = raw.copy()
for k in np.unique(key): m = key == k; s[m] = raw[m] - np.median(raw[m])
amb = set(map(tuple, json.load(open(HERE / 'e94_ambig.json'))))
row = {(Path(k).stem, int(j)): i for i, (k, j) in enumerate(zip(key, J))}; nb = collections.defaultdict(set); npair = 0
for a, b, dx, dy, v, mt in json.load(open(HERE / 'e90_pairs.json')):
    if v < 0.8 or len(mt) < 5 or (a, b) in amb: continue
    npair += 1; cb = collections.Counter(ib for _, ib, _ in mt)
    for ia, ib, d in mt:
        if cb[ib] > 1 or d > 4: continue
        x, y = row.get((a, ia)), row.get((b, ib))
        if x is not None and y is not None: nb[x].add(y); nb[y].add(x)
fused = np.array([(s[i] + sum(s[j] for j in nb[i])) / (1 + len(nb[i])) for i in range(n)])
old = np.array([cur[str(k)][int(j)]['label'] == 'hotspot' for k, j in zip(key, J)]); K = int(old.sum())
new = np.zeros(n, bool); new[np.argsort(-fused, kind='stable')[:K]] = True
reason = collections.Counter(cur[str(k)][int(j)]['reason'] for k, j, o in zip(key, J, old) if o).most_common(1)[0][0]
pa = [(i, j) for i in nb for j in nb[i] if i < j]
inc = lambda m: sum(m[i] != m[j] for i, j in pa)
for i in np.where(new != old)[0]:
    o = cur[str(key[i])][int(J[i])]
    if new[i]: o['label'] = 'hotspot'; o['reason'] = reason
    else: o['label'] = 'solar_panel'; o.pop('reason', None)
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=base, K=K, pairs_used=npair, links=len(pa), rows_linked=int(sum(1 for i in range(n) if nb[i])), swap_in=int((new & ~old).sum()),
         swap_out=int((old & ~new).sum()), inconsistent_links_before=int(inc(old)), inconsistent_links_after=int(inc(new)),
         candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w'), indent=1); print(r)
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
