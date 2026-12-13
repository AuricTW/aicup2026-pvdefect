# -*- coding: utf-8 -*-
"""Step 4 (any Python 3, standard library only): 95% CI of the wording gap reported in step 3.
gap = s_exact - s_loo per val item (loo_wording.json). The 133 items share 70 distinct gold sentences, so the bootstrap
resamples gold sentences (clusters), not items: 10,000 resamples, random.seed(0), percentile interval.
Saved on 12/12 from the one-off command that produced the interval in RESULT.md. -> gap_ci.json"""
import json, random, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = json.load(open(HERE / 'loo_wording.json', encoding='utf-8'))['rows']
gold = {r['id']: r['gold'] for r in json.load(open(HERE / 'preds.json', encoding='utf-8'))['records']}

cl = defaultdict(list)
for x in rows:
    cl[gold[x['id']]].append(x['s_exact'] - x['s_loo'])
keys = list(cl)
random.seed(0)
bs = []
for _ in range(10000):
    pick = random.choices(keys, k=len(keys))
    bs.append(statistics.mean([y for k in pick for y in cl[k]]))
bs.sort()
out = {'n_items': len(rows), 'n_clusters': len(keys), 'resamples': 10000, 'seed': 0,
       'mean_gap': statistics.mean(x['s_exact'] - x['s_loo'] for x in rows),
       'ci95_cluster_bootstrap': [bs[249], bs[9749]]}
json.dump(out, open(HERE / 'gap_ci.json', 'w', encoding='utf-8'), indent=1)
print(f"items {out['n_items']}  clusters {out['n_clusters']}  gap +{out['mean_gap']:.3f} "
      f"[{bs[249]:.3f}, {bs[9749]:.3f}]")
