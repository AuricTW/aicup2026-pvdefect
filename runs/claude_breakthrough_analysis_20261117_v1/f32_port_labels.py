"""11/30 F32: port a label experiment built on R2 onto another base with the same objects (e.g. S1 = R2 geometry-snapped).
For every object index where <donor> differs from R2 in label/reason, copy label+reason onto <newbase> (geometry of newbase kept);
objects appended by donor (counter boxes) are appended as-is. Asserts newbase has R2's labels and object counts.
Usage: python -B f32_port_labels.py <donor> <newbase> <out_name>"""
import json, sys, hashlib, subprocess, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
donor, newb, out = sys.argv[1:4]
R2 = json.load(open(HERE / 'R2_ring2t18_on_ring123_submission.json', encoding='utf-8'))
D = json.load(open(HERE / donor, encoding='utf-8')); N = json.load(open(HERE / newb, encoding='utf-8'))
st = collections.Counter()
for k in R2:
    assert len(N[k]) == len(R2[k]) and len(D[k]) >= len(R2[k]), k
    for i, (r, d, n) in enumerate(zip(R2[k], D[k], N[k])):
        assert r['label'] == n['label'] and r.get('reason') == n.get('reason') and r['points'] == d['points'], (k, i)
        if (r['label'], r.get('reason')) != (d['label'], d.get('reason')):
            n['label'] = d['label']; n['reason'] = d.get('reason'); st[f"{r['label']}->{d['label']}"] += 1
    for o in D[k][len(R2[k]):]: N[k].append(o); st[f"+{o['label']}"] += 1
dst = HERE / f'{out}_submission.json'; json.dump(N, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(donor=donor, donor_sha256=hashlib.sha256((HERE / donor).read_bytes()).hexdigest(), newbase=newb,
         newbase_sha256=hashlib.sha256((HERE / newb).read_bytes()).hexdigest(), ported=dict(st), candidate=str(dst),
         sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(r, ensure_ascii=False))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
