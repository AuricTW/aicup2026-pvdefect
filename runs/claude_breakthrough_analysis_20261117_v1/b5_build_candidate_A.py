"""Candidate A: relabel hotspot/solar_panel on the 200 pseudo-color test IR images ONLY, using the train-selected rule
(b4_selection.json). Geometry unchanged; every other key byte-for-byte equivalent to ac907 content."""
import json, hashlib, sys, subprocess, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P))
from pvdefect.experiment_budget import require_space
require_space(HERE, 20_000_000)
SRC = P / 'runs/hotspot_calibration_submission_20261031_v1/submission.json'
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
NEW_REASON = '推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。'  # existing train sentence (micro-crack / electrical cause)
sel = json.load(open(HERE / 'b4_selection.json', encoding='utf-8'))
variant = sel['selected'].split('|')[1]; T = sel['selected_report']['final_T']
d = np.load(HERE / 'features_test.npz')
key, idx, X, color = d['key'], d['idx'], d['X'], d['color']
def img_median(x, k):
    out = np.empty_like(x)
    for f in np.unique(k):
        m = k == f; out[m] = np.median(x[m])
    return out
def img_mad(x, k):
    out = np.empty_like(x)
    for f in np.unique(k):
        m = k == f; out[m] = 1.4826 * np.median(np.abs(x[m] - np.median(x[m])))
    return out
p999 = X[:, 4] - X[:, 1]; pmax = X[:, 5] - X[:, 1]; spread = X[:, 2] - X[:, 0]
S = {'rp999': lambda: p999 - img_median(p999, key), 'rpmax': lambda: pmax - img_median(pmax, key),
     'rp999_over_spread': lambda: (p999 - img_median(p999, key)) / (img_median(spread, key) + 1.0),
     'z999': lambda: (p999 - img_median(p999, key)) / (img_mad(p999, key) + 1.0),
     'rp99': lambda: (X[:, 3] - X[:, 1]) - img_median(X[:, 3] - X[:, 1], key)}[variant]()
decide = {(k, int(i)): bool(s > T) for k, i, s, c in zip(key, idx, S, color) if c}
src = json.load(open(SRC, encoding='utf-8'))
colmap = json.load(open(HERE / 'ir_color_map.json'))
out = {}; stat = dict(kept_hot=0, new_hot=0, demoted=0, kept_solar=0, no_feature=0)
for k, objs in src.items():
    if '/IR/' not in k or not colmap[k]:
        out[k] = objs; continue
    new = []
    for i, o in enumerate(objs):
        if (k, i) not in decide:
            stat['no_feature'] += 1; new.append(o); continue
        hot = decide[(k, i)]
        if o['label'] == 'hotspot' and hot: stat['kept_hot'] += 1; new.append(o)
        elif o['label'] == 'hotspot': stat['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
        elif hot: stat['new_hot'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': NEW_REASON})
        else: stat['kept_solar'] += 1; new.append(o)
    out[k] = new
changed_keys = [k for k in src if out[k] != src[k]]
assert all('/IR/' in k for k in changed_keys)
assert all(colmap[k] for k in changed_keys), 'only pseudo-color IR keys may change'
dst = HERE / 'candidate_A_submission.json'
with open(dst, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, allow_nan=False)
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': 'C:\\Windows'})
n_hot = sum(o['label'] == 'hotspot' for k, v in out.items() if '/IR/' in k for o in v)
n_hot_color = sum(o['label'] == 'hotspot' for k, v in out.items() if '/IR/' in k and colmap[k] for o in v)
receipt = dict(source=str(SRC), source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(), variant=variant, threshold=T,
               new_reason=NEW_REASON, stats=stat, changed_keys=len(changed_keys), hotspot_total=n_hot, hotspot_color=n_hot_color,
               candidate=str(dst), candidate_sha256=sha, bytes=dst.stat().st_size, checker_exit=chk.returncode, checker_stdout=chk.stdout[-1500:], checker_stderr=chk.stderr[-800:])
json.dump(receipt, open(HERE / 'candidate_A_receipt.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(receipt, ensure_ascii=False, indent=1))
