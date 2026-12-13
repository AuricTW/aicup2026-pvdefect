"""11/27 P22 builder: crack propagation by grid position. EO frames whose paired gray IR passes the e122/e124 rule (3-hot-blob module
found: NCC >= 0.85, lead >= 0.08), with 32-33 EO modules (4-row layout), and still no crack box: relabel the unique EO module at
the crack grid position (normalised centre u in [0.55, 0.62], v in [0.55, 0.75]; same place as all 24 existing scene crack boxes in
4-row frames) as crack, with the scene crack reason. Expected frames: 163, 279, 363, 519 (visually showing the 3 white blobs).
Usage: python -B e128_build_crack_grid.py <base> <out_name>"""
import json, sys, hashlib, subprocess, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
base, out = sys.argv[1:3]
REASON = '模組板出現裂損，並非單純表層刮傷。'
cur = json.load(open(HERE / base, encoding='utf-8')); R = json.load(open(HERE / 'e122_ir_sig.json'))['res']
added = []
for kir, rr in sorted(R.items()):
    s = sorted(rr, key=lambda r: -r[2])
    if s[0][2] < 0.85 or s[0][2] - s[1][2] < 0.08: continue
    k = kir.replace('/IR/', '/EO/'); bs = cur[k]
    if not (32 <= len(bs) <= 33) or any(b['label'] == 'crack' for b in bs): continue
    C = np.array([np.array(b['points']).mean(0) for b in bs]); lo, hi = C.min(0), C.max(0); uv = (C - lo) / (hi - lo + 1e-6)
    sel = [j for j in range(len(bs)) if 0.55 <= uv[j, 0] <= 0.62 and 0.55 <= uv[j, 1] <= 0.75]
    if len(sel) != 1: print('skip', k, sel); continue
    m = bs[sel[0]]; assert m['label'] == 'solar_panel'; m['label'] = 'crack'; m['reason'] = REASON
    added.append([k, sel[0], [round(float(x), 3) for x in uv[sel[0]]]])
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=base, n_added=len(added), added=added, candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1)
print(json.dumps(r, ensure_ascii=False))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
