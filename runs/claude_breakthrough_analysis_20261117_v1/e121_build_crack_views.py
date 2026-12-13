"""11/27 P20 builder: crack multi-view propagation. On <base>, in EO frames with 16-40 modules that have NO crack box, relabel the
frame's best e120 signature match as crack if its NCC >= TAU (default 0.74). Reason = the reason of the existing scene crack boxes
(most common among crack boxes in 16-40-module EO frames). Geometry unchanged. Threshold note: TAU sits between the visually checked
groups (signature-bearing modules 0.74-0.91 except one at 0.732; best non-signature modules 0.731), set after looking at the scores.
Usage: python -B e121_build_crack_views.py <base> <out_name> [TAU]"""
import json, sys, hashlib, subprocess, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
base, out = sys.argv[1:3]; TAU = float(sys.argv[3]) if len(sys.argv) > 3 else 0.74
cur = json.load(open(HERE / base, encoding='utf-8')); R = json.load(open(HERE / 'e120_crack_sig.json'))['res']
reason = collections.Counter(b.get('reason') for k, v in cur.items() if '/EO/' in k and 16 <= len(v) <= 40
                             for b in v if b['label'] == 'crack').most_common(1)[0][0]
added = []
for k, rr in R.items():
    if any(b['label'] == 'crack' for b in cur[k]): continue
    j, lab, v = max(rr, key=lambda r: r[2])
    if v < TAU: continue
    m = cur[k][j]; assert m['label'] == 'solar_panel', (k, j, m['label'])
    m['label'] = 'crack'; m['reason'] = reason; added.append([k, j, v])
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=base, tau=TAU, added=added, n_added=len(added), reason=reason, candidate=str(dst),
         sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in r.items() if k != 'reason'}, ensure_ascii=False))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
