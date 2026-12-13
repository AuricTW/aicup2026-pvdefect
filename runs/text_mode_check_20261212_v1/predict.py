# -*- coding: utf-8 -*-
"""Step 1 (baseline venv): reasons for the 133 official val prompts in four ways -> preds.json.
generate / snap / rank use the official baseline code (reason/reasoner.py) and its shipped Qwen SFT weights;
snap is applied to the same generate outputs. rule is reason/eval_val.py:baseline (no model)."""
import hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
# paths can be overridden by environment variables; the defaults are the locations used on 12/12
APP = Path(os.environ.get('PV_BASELINE_APP', PROJ / '_runtime/legacy_20261030/PVBase26_20261025_v1/app'))  # official baseline app
DATA = Path(os.environ.get('PV_SFT_DATA', PROJ / 'runs/official_baseline_reproduction_20261025_v1/official_intermediates/sft_data'))
MODEL = APP / 'weights/qwen_reason'
sys.path.insert(0, str(APP / 'reason'))
sys.stdout.reconfigure(encoding='utf-8')

import reasoner                      # noqa: E402  official code
from eval_val import baseline as rule  # noqa: E402

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

recs = [json.loads(l) for l in open(DATA / 'val.jsonl', encoding='utf-8') if l.strip()]
cands = {k: [s for s, _ in v] for k, v in json.load(open(DATA / 'candidates.json', encoding='utf-8')).items()}
prompts = [r['messages'][1]['content'] for r in recs]
labels = [r['label'] for r in recs]
gold = [r['messages'][2]['content'] for r in recs]

t0 = time.time()
tok, model = reasoner.load(str(MODEL))
gen = reasoner.generate(tok, model, prompts)
t1 = time.time()
snp = [reasoner.snap(t, cands[l]) for t, l in zip(gen, labels)]
rnk = reasoner.rank(tok, model, prompts, [cands[l] for l in labels])
t2 = time.time()
rul = [rule(p, l, cands) for p, l in zip(prompts, labels)]

out = {
    'inputs': {n: sha(DATA / n) for n in ['val.jsonl', 'candidates.json', 'train.jsonl']},
    'model_safetensors_sha256': sha(MODEL / 'model.safetensors'),
    'seconds': {'generate': round(t1 - t0, 1), 'rank': round(t2 - t1, 1)},
    'records': [
        {'id': r['id'], 'label': l, 'gold': g, 'generate': a, 'snap': b, 'rank': c, 'rule': d}
        for r, l, g, a, b, c, d in zip(recs, labels, gold, gen, snp, rnk, rul)
    ],
}
json.dump(out, open(HERE / 'preds.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('records', len(out['records']), 'seconds', out['seconds'])
