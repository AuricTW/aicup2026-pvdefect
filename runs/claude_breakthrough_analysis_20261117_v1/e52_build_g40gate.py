"""11/23 Private track builder: #33 (Z_arcq995_850p) with the gray-dense IR frames (>= 60 modules, not pseudo-color; 71 frames,
NOT in Public per #26) relabelled by the train-G02 rule: hotspot iff white-top-hat th995 >= 40 (e13_gray_ge60_tophat.json) AND
the frame has <= 2 such modules (frame gate; train: G02 F1 0.940 with 4 FP, other dense groups G06/G08/G09/G12 16 FP over
52 frames vs 128 FP ungated). Hotspot reason = MICRO (electrical category; all 190 train G02 hotspot reasons are electrical).
Everything else unchanged. Public score must be identical to #33. Runs the official checker."""
import json, hashlib, subprocess, sys, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
MICRO = '推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。'
T, CAP = 40.0, 2
sub = json.load(open(HERE / 'Z_arcq995_850p_submission.json', encoding='utf-8')); col = json.load(open(HERE / 'ir_color_map.json'))
th = {(k, int(i)): v for k, i, v in json.load(open(HERE / 'e13_gray_ge60_tophat.json'))}
cnt = collections.Counter(k for (k, i), v in th.items() if v >= T); st = collections.Counter()
for k, objs in sub.items():
    if '/IR/' not in k or col[k] or len(objs) < 60: continue
    new = []
    for i, o in enumerate(objs):
        if o['label'] not in ('hotspot', 'solar_panel'): new.append(o); continue
        hot = th.get((k, i), -1) >= T and cnt[k] <= CAP
        if hot: new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO}); st['hot_' + ('kept' if o['label'] == 'hotspot' else 'new')] += 1
        else:
            new.append({'label': 'solar_panel', 'points': o['points']}); st['demoted'] += o['label'] == 'hotspot'
    sub[k] = new; st['frames'] += 1
dst = HERE / 'Z_q995K850_g40gate2_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(sub, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base='Z_arcq995_850p_submission.json', stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / 'Z_q995K850_g40gate2_receipt.json', 'w'), indent=1); print(json.dumps(r, indent=1))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
