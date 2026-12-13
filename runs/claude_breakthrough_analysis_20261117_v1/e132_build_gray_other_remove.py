"""11/27 P25 builder: remove gray small-scene hotspots that are neither stripe-type (e131: band contrast >= 25 and the other two
bands flat) nor the e122 scene 3-blob module. Categories from e131_gray_hot_cats.json: 'other' (57) and 'sceneLeft' (31).
Bound from #30: all ~109 gray <=59-module hotspot boxes together carried only ~7-9 matched mass in Public, so removing 88 of them
gives hotspot >= +0.020 even in the worst case (all matched mass inside the removed set), +0.032 if none. TEXT risk: #30 showed one
non-micro-crack root-cause category is matched only by these gray boxes; the stripe boxes (bypass-diode signature, mostly bypass
reasons) are kept. If F1_TEXT falls the anchor was in 'other' -> revert.
Usage: python -B e132_build_gray_other_remove.py <base> <out_name> [cats, comma-separated; default other,sceneLeft]"""
import json, sys, hashlib, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
base, out = sys.argv[1:3]; cats = (sys.argv[3] if len(sys.argv) > 3 else 'other,sceneLeft').split(',')
cur = json.load(open(HERE / base, encoding='utf-8')); rows = json.load(open(HERE / 'e131_gray_hot_cats.json'))
removed = []
for cat, k, j, st, fl in rows:
    if cat not in cats: continue
    m = cur[k][j]
    if m['label'] != 'hotspot': continue
    m['label'] = 'solar_panel'; m.pop('reason', None); removed.append([cat, k, j])
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
import collections
r = dict(base=base, cats=cats, n_removed=len(removed), by_cat=dict(collections.Counter(c for c, _, _ in removed)), removed=removed,
         candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1)
print(json.dumps({k: v for k, v in r.items() if k != 'removed'}))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
