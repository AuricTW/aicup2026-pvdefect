# -*- coding: utf-8 -*-
"""Step 2 (.venv-c10-text, bert_score 0.3.12): score preds.json with the official kit settings (section 7.2-7.5).
s = max over references of rescaled BERTScore F1 (bert-base-chinese, layer 8, zh baseline, no IDF).
References: hidden officially; proxy = all pool sentences in the gold sentence's approx_group (official baseline keyword
grouping). A: pool = candidates.json. B: pool = train.jsonl sentences only. -> scores.json, per_record.csv"""
import collections, csv, json, math, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
# paths can be overridden by environment variables; the defaults are the locations used on 12/12
APP = Path(os.environ.get('PV_BASELINE_APP', PROJ / '_runtime/legacy_20261030/PVBase26_20261025_v1/app'))  # official baseline app
DATA = Path(os.environ.get('PV_SFT_DATA', PROJ / 'runs/official_baseline_reproduction_20261025_v1/official_intermediates/sft_data'))
BERT = Path(os.environ.get('PV_BERT', PROJ / '_archive/codex_runs/autonomous_reset_20261010_c18_BERT_resources_v1/bert-base-chinese'))
# google-bert/bert-base-chinese, revision 8f23c25b06e129b6c986331a13d8d025a92cf0ea
sys.path.insert(0, str(APP / 'reason'))
sys.stdout.reconfigure(encoding='utf-8')
from common import approx_group  # noqa: E402
import bert_score  # noqa: E402
from bert_score import BERTScorer  # noqa: E402

BASELINE = Path(bert_score.__file__).parent / 'rescale_baseline/zh/bert-base-chinese.tsv'
scorer = BERTScorer(model_type=str(BERT), num_layers=8, lang='zh', rescale_with_baseline=True,
                    baseline_path=str(BASELINE), idf=False)
METHODS = ['generate', 'snap', 'rank', 'rule']

def single(reason, refs):
    if not isinstance(reason, str) or not reason.strip():
        return 0.0
    _, _, F = scorer.score([reason.strip()], [refs])
    s = F.item()
    return s if math.isfinite(s) else 0.0

pred = json.load(open(HERE / 'preds.json', encoding='utf-8'))
recs = pred['records']
cand = json.load(open(DATA / 'candidates.json', encoding='utf-8'))
pool_A = {k: [s for s, _ in v] for k, v in cand.items()}
pool_B = collections.defaultdict(list)
for l in open(DATA / 'train.jsonl', encoding='utf-8'):
    if l.strip():
        r = json.loads(l); s = r['messages'][2]['content']
        if s not in pool_B[r['label']]: pool_B[r['label']].append(s)

def refs_for(pool, label, gold):
    g = approx_group(label, gold)
    return [s for s in pool[label] if approx_group(label, s) == g]

sanity = {'identical_pair': single(pool_A['hotspot'][0], [pool_A['hotspot'][0]])}

def evaluate(pool, tag):
    rows, res = [], {}
    for r in recs:
        refs = refs_for(pool, r['label'], r['gold'])
        row = {'id': r['id'], 'label': r['label'], 'gold_group': approx_group(r['label'], r['gold']), 'n_refs': len(refs)}
        for m in METHODS:
            row[m + '_s'] = single(r[m], refs) if refs else float('nan')
            row[m + '_group_ok'] = approx_group(r['label'], r[m]) == row['gold_group']
        rows.append(row)
    for m in METHODS:
        by = collections.defaultdict(list)
        for row in rows:
            if row['n_refs']: by[row['gold_group']].append(row[m + '_s'])
        mk = {g: sum(v) / len(v) for g, v in sorted(by.items())}
        raw = 0.0 if min(mk.values()) <= 0 else len(mk) / sum(1 / x for x in mk.values())
        ok = [row[m + '_s'] for row in rows if row[m + '_group_ok'] and row['n_refs']]
        texts = [r[m] for r in recs]
        res[m] = {
            'mean_s': sum(row[m + '_s'] for row in rows if row['n_refs']) / sum(1 for row in rows if row['n_refs']),
            'group_m_k': mk, 'raw': raw, 'F1_TEXT': min(max((raw - 0.30) / 0.40, 0.0), 1.0),
            'group_acc': sum(row[m + '_group_ok'] for row in rows) / len(rows),
            'mean_s_group_correct': sum(ok) / len(ok) if ok else None, 'n_group_correct': len(ok),
            'exact_gold': sum(r[m] == r['gold'] for r in recs) / len(recs),
            'in_pool_A': sum(t in pool_A[r['label']] for t, r in zip(texts, recs)) / len(recs),
            'distinct_by_label': {lab: len({t for t, r in zip(texts, recs) if r['label'] == lab}) for lab in sorted(pool_A)},
        }
    both = [row for row in rows if row['generate_group_ok'] and row['snap_group_ok'] and row['n_refs']]
    res['paired_generate_vs_snap_group_correct'] = {
        'n': len(both),
        'generate': sum(r['generate_s'] for r in both) / len(both) if both else None,
        'snap': sum(r['snap_s'] for r in both) / len(both) if both else None,
        'snap_higher': sum(r['snap_s'] > r['generate_s'] + 1e-9 for r in both),
        'equal': sum(abs(r['snap_s'] - r['generate_s']) <= 1e-9 for r in both),
        'generate_higher': sum(r['generate_s'] > r['snap_s'] + 1e-9 for r in both),
    }
    res['records_without_refs'] = sum(1 for row in rows if not row['n_refs'])
    with open(HERE / f'per_record_{tag}.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return res

out = {'settings': {'bert': str(BERT), 'layer': 8, 'baseline_tsv': str(BASELINE), 'idf': False,
                    'bert_score': bert_score.__version__},
       'sanity': sanity, 'A_candidates': evaluate(pool_A, 'A'), 'B_train_only': evaluate(pool_B, 'B')}
json.dump(out, open(HERE / 'scores.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for tag in ['A_candidates', 'B_train_only']:
    print('==', tag, 'records_without_refs', out[tag]['records_without_refs'])
    for m in METHODS:
        x = out[tag][m]
        print(f"{m:9s} mean_s {x['mean_s']:.3f}  raw {x['raw']:.3f}  F1_TEXT {x['F1_TEXT']:.3f}  group_acc {x['group_acc']:.3f}  "
              f"s|group_ok {x['mean_s_group_correct']:.3f} (n={x['n_group_correct']})  exact {x['exact_gold']:.3f}  "
              f"in_pool {x['in_pool_A']:.3f}  distinct {x['distinct_by_label']}")
    print('paired', out[tag]['paired_generate_vs_snap_group_correct'])
print('sanity', sanity)
