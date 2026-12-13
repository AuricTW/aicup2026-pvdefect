# Source of every reason sentence in the final submission (report section 2-4): set by a rule or kept from the baseline Qwen output.
# Rule-set: pseudo-colour IR hotspots and hotspots on the dense-rule frames (micro-crack sentence), the 5 stripe hotspots added by
# the stripe rule (bypass sentence), the 33 crack boxes of f5 scene 3 (G01 sentence; same rule as g_review_1201/m6_build_drafts.py crack=G01). Everything else: Qwen.
# 12/12: the scene crack boxes are read from f5_scenes.json (scene 3); the printed counts are the same as before.
import json, sys, collections, numpy as np
from pathlib import Path
from PIL import Image
sys.stdout.reconfigure(encoding='utf-8')
P = Path(__file__).resolve().parents[4]; W = P / 'runs/claude_breakthrough_analysis_20261117_v1'; T = P / 'data/official/9_30_release/9_30_test_set'
L = lambda f: json.load(open(f, encoding='utf-8'))
fin = L(W / 'g_review_1201/DRAFT_FINAL_v1_submission.json'); base = L(P / 'runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json')
s1 = L(W / 'S1_snapIR_on_R2_submission.json')
scene_of = {m: s['id'] for s in L(W / 'f5_scenes.json') for m in s['members']}
dense = {m.split(':')[0] for m in L(W / 'f9_dense_modules.json')}
def pseudo(k):
    a = np.asarray(Image.open(T / k).convert('RGB')).astype(int); return np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean() > 2
c = collections.Counter(); kind = {}
for k, v in fin.items():
    if '/IR/' in k: kind[k] = 'pseudo' if pseudo(k) else 'dense_rule' if Path(k).stem in dense else 'dense' if len(base[k]) >= 60 else 'small'
    for i, o in enumerate(v):
        if o['label'] == 'solar_panel': continue
        if o['label'] == 'hotspot' and kind[k] in ('pseudo', 'dense_rule', 'dense'): src = 'rule:micro'
        elif o['label'] == 'hotspot' and s1[k][i]['label'] == 'solar_panel': src = 'rule:stripe'      # added after S1 = the 5 stripe boxes
        elif o['label'] == 'crack' and '/EO/' in k and scene_of.get(Path(k).stem) == 3: src = 'rule:sceneG01'
        else: src = 'qwen'
        c[(src, kind.get(k, 'EO'), o['label'], o['reason'][:12])] += 1
for x, n in sorted(c.items()): print(x, n)
tot = collections.Counter()
for (src, *_), n in c.items(): tot[src] += n
print(dict(tot), 'total', sum(tot.values()))
