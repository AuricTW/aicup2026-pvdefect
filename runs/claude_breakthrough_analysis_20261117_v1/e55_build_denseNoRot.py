"""11/24 Private track P2 builder: #36 (Z_q995K850_g40gate2) with the geomQuad 'rot' rule undone in gray-dense IR frames
(>= 60 objects, not pseudo-color; 71 frames, Private-only per #26/#36). Evidence (e53/e54, TRAIN frames with >= 60 GT modules,
official PRB boxes): module TIoU-F1 box 0.9508, quad-only 0.9516, rot-only 0.9437, both (current) 0.9445; 'rot' hurts in all
five dense groups (G02/G06/G08/G09/G12). For each object, the pre-geom box comes from candidate A (geomQuad and all later ops
keep object order in these frames; checked: same count, label-independent, bbox of the current polygon == A box for 'rot').
Objects whose A box converts with kind 'rot' get the A box back; 'quad' and 'box' unchanged. Labels/reasons unchanged.
v2 (after e56/e57): train frames all have axis-box pairwise overlap < 0.06 (90% < 0.015) while 46/71 test gray-dense frames
have >= 0.03 (27 >= 0.10, strongly tilted rows) -> the revert is applied ONLY to test frames with axis-box overlap < 0.03
(train-supported range: box 0.952 / 0.948 vs geom 0.945 / 0.944 in the 0-0.01 / 0.01-0.03 bins); tilted frames unchanged.
Public must be identical to #33/#36. Runs the official checker."""
import json, hashlib, subprocess, sys, collections, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; sys.path.insert(0, str(HERE))
import geom_poly
from e56_dense_geom_labelfree import diag
OV = 0.03
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'; TE = P / 'data/official/9_30_release/9_30_test_set'
cur = json.load(open(HERE / 'Z_q995K850_g40gate2_submission.json', encoding='utf-8')); A = json.load(open(HERE / 'candidate_A_submission.json', encoding='utf-8'))
col = json.load(open(HERE / 'ir_color_map.json')); st = collections.Counter(); bad = []
for k, objs in cur.items():
    if '/IR/' not in k or col[k] or len(objs) < 60: continue
    a = A[k]; assert len(a) == len(objs), (k, len(a), len(objs))
    ov = diag(TE / k, [o['points'] for o in a])[1]
    if ov >= OV: st['frames_tilted_kept'] += 1; continue
    info = geom_poly.mask_info(TE / k, 4); new = []
    for o, ao in zip(objs, a):
        pts, kind = geom_poly.convert(ao['points'], info)
        if np.abs(np.asarray(pts, float) - np.asarray(o['points'], float)).max() > 0.11 if len(pts) == len(o['points']) else True: bad.append((k, kind))
        st[kind] += 1
        if kind == 'rot': o = dict(o); o['points'] = ao['points']
        new.append(o)
    cur[k] = new; st['frames'] += 1
print('stats', dict(st), 'mismatch(current polygon != geom(A box))', len(bad))
assert not bad
dst = HERE / 'Z_q995K850_g40_denseNoRotLowOv_submission.json'
with open(dst, 'w', encoding='utf-8') as f: json.dump(cur, f, ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base='Z_q995K850_g40gate2_submission.json', stats=dict(st), candidate=str(dst), candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / 'Z_q995K850_g40_denseNoRotLowOv_receipt.json', 'w'), indent=1); print(json.dumps(r, indent=1))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
