# -*- coding: utf-8 -*-
"""Step 3 (added after step 2, not pre-registered): how much does a correct-cause sentence lose when its exact wording is not
among the references? For each val item, score the annotated (gold) sentence against the other pool sentences of its own
approx_group, excluding itself (leave-one-out). Same scorer settings as score.py. -> loo_wording.json"""
import json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  reuses scorer, pools and refs_for (re-running score.py's evaluation is cheap)

rows = []
for r in S.recs:
    refs = [s for s in S.refs_for(S.pool_A, r['label'], r['gold']) if s != r['gold']]
    if refs:
        rows.append({'id': r['id'], 'label': r['label'], 'n_refs': len(refs), 's_loo': S.single(r['gold'], refs),
                     's_exact': S.single(r['gold'], refs + [r['gold']])})
v = [x['s_loo'] for x in rows]
out = {'n': len(rows), 'mean_s_loo': statistics.mean(v), 'median_s_loo': statistics.median(v),
       'min_s_loo': min(v), 'max_s_loo': max(v), 'mean_s_exact': statistics.mean(x['s_exact'] for x in rows),
       'by_label': {lab: statistics.mean(x['s_loo'] for x in rows if x['label'] == lab) for lab in ['crack', 'hotspot']},
       'rows': rows}
json.dump(out, open(HERE / 'loo_wording.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in out.items() if k != 'rows'})
