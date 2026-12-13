"""11/28 F13 builder (Private-only): re-apply the train-validated dense hotspot rule on the CURRENT module geometry of the gray
dense sequences (f6 sequences containing >= 41-module gray frames; f9 links), with the multi-view confirmation filter V4:
  gate2(view) = th995 >= 40 and the frame has <= 2 modules with th995 >= 40          (e52 rule, train dense F1 0.898)
  V4(view)    = gate2(view) and (no linked partner or >= 25% of linked partners pass gate2)   (train dense F1 0.937, f11)
Fixes the #38 label carry-over (hotspot labels moved to neighbouring YOLO quads when an old PRB box spanned several modules)
and restores the two th 146-147 modules of test_556 removed by U2B. Hotspot reason = MICRO (all 190 train G02 reasons are
electrical). Only these frames change; they are Private (#26/#36/#37/#38 left Public unchanged).
Usage: python -B f13_build_dense_v4.py <base> <out_name>"""
import json, sys, hashlib, subprocess, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
MICRO = '推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。'
base, out = sys.argv[1:3]
cur = json.load(open(HERE / base, encoding='utf-8'))
mods = json.load(open(HERE / 'f9_dense_modules.json')); pairs = json.load(open(HERE / 'f9_dense_pairs.json'))
Pn = collections.defaultdict(set)
for a, b, u, n in pairs: Pn[a].add(b); Pn[b].add(a)
hits = collections.Counter(m.split(':')[0] for m, v in mods.items() if v['th'] >= 40)
g2 = lambda m: mods[m]['th'] >= 40 and hits[m.split(':')[0]] <= 2
V4 = lambda m: g2(m) and (not Pn[m] or sum(g2(x) for x in Pn[m]) * 4 >= len(Pn[m]))
ch = collections.Counter(); frames = set()
for m in mods:
    s, j = m.split(':'); k = f'test/IR/image/{s}.jpg'; o = cur[k][int(j)]
    assert o['label'] in ('solar_panel', 'hotspot'), (k, j, o['label'])
    new = 'hotspot' if V4(m) else 'solar_panel'
    if o['label'] != new:
        ch[(o['label'], new)] += 1; frames.add(s)
        o['label'] = new
        if new == 'hotspot': o['reason'] = MICRO
        else: o.pop('reason', None)
    elif new == 'hotspot' and o.get('reason') != MICRO:
        o['reason'] = MICRO; ch['reason_to_MICRO'] += 1
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=base, changes={('->'.join(k) if isinstance(k, tuple) else k): v for k, v in ch.items()}, frames_changed=sorted(frames),
         hot_after=sum(V4(m) for m in mods), candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in r.items() if k != 'frames_changed'}, ensure_ascii=False), 'frames', len(frames))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
