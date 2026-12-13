"""12/02 M12: compose geometry drafts that touch disjoint frames. Starting from the root base (STRIPE5_clean_on_S1), every frame
whose polygons differ from the root in exactly one of the given drafts is taken from that draft (a frame changed by two drafts is an
error). Labels, reasons, order and counts must be identical to the root in every input.
Usage: python -B m12_merge_geom.py <out_name> <draft_file> [<draft_file> ...]   (files in g_review_1201/)"""
import json, sys, hashlib, subprocess, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; P = W.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'; ROOT = 'STRIPE5_clean_on_S1_submission.json'
out, files = sys.argv[1], sys.argv[2:]; root = json.load(open(W / ROOT, encoding='utf-8')); cur = json.loads(json.dumps(root)); src = {}; n = collections.Counter(); shas = {}
for f in files:
    D = json.load(open(HERE / f, encoding='utf-8')); shas[f] = hashlib.sha256((HERE / f).read_bytes()).hexdigest(); assert list(D) == list(root)
    for k in root:
        assert len(D[k]) == len(root[k]) and all(a['label'] == b['label'] and (a.get('reason') or '') == (b.get('reason') or '') for a, b in zip(root[k], D[k])), (f, k)
        if any(a['points'] != b['points'] for a, b in zip(root[k], D[k])):
            assert k not in src, (k, src.get(k), f); src[k] = f; cur[k] = D[k]; n[f] += 1
dst = HERE / f'DRAFT_{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')], capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
diff = [[k, i] for k in root for i, (a, b) in enumerate(zip(root[k], cur[k])) if a['points'] != b['points']]
r = dict(name=out, base=ROOT, base_sha256=hashlib.sha256((W / ROOT).read_bytes()).hexdigest(), inputs=shas, frames_taken=dict(n), moved=len(diff), candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode,
         per_object_diff_note='moved polygons = union of the per-object diffs in the input receipts', per_object_diff=diff)
json.dump(r, open(HERE / f'DRAFT_{out}_receipt.json', 'w', encoding='utf-8'), ensure_ascii=False)
print(json.dumps({k: v for k, v in r.items() if k != 'per_object_diff'}, ensure_ascii=False, indent=1))
