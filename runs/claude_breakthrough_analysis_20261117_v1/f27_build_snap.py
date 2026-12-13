"""11/30 F27 builder: apply the f26 'snap to foreground' geometry rule to IR frames of <base>. Labels, reasons, object order and
counts are unchanged; only polygons of the selected frame types move (guarded per object, see f26.snap).
Types: pseudo (pseudo-colour IR), gray (gray IR < 60 modules), dense (gray IR >= 60 modules, Private only), eo (EO frames).
Label-free sanity in the receipt: area-weighted black-inside and uncovered-foreground fractions before/after (thr 20).
Usage: python -B f27_build_snap.py <base> <out_name> <types comma> <thr> <grow>"""
import json, sys, hashlib, subprocess, collections, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]; sys.path.insert(0, str(HERE))
from f31_snap import snap  # f31 = pixel-convention-fixed rule (f26 had a +0.5 px shift bug; G1_snapGray_on_R2 used it -> superseded)
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
TE = P / 'data/official/9_30_release/9_30_test_set'
base, out, types, thr, grow = sys.argv[1], sys.argv[2], set(sys.argv[3].split(',')), int(sys.argv[4]), float(sys.argv[5])
cur = json.load(open(HERE / base, encoding='utf-8'))
cat = {c['s']: c for c in json.load(open(HERE / 'f1_catalog.json', encoding='utf-8'))}
def typ(k):
    s = Path(k).stem; mod = k.split('/')[1]; c = cat[s]
    if mod == 'EO': return 'eo'
    return 'pseudo' if c.get('pseudo') else 'dense' if c.get('nI', 0) >= 60 else 'gray'
def stats(img, polys):
    fg = (img.max(2) > 20).astype(np.uint8); cover = np.zeros(fg.shape, np.uint8); tot = bl = 0
    for a in polys:
        m = np.zeros(fg.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(a, float)).astype(np.int32)], 1)
        tot += int(m.sum()); bl += int((m & (1 - fg)).sum()); cover |= m
    return bl, tot, int((fg & (1 - cover)).sum()), int(fg.sum())
agg = collections.defaultdict(lambda: np.zeros(9)); nchg = collections.Counter(); nobj = collections.Counter()
for k in sorted(cur):
    t = typ(k)
    if t not in types: continue
    img = cv2.imread(str(TE / k)); old = [o['points'] for o in cur[k]]
    old4 = [[[a[0][0], a[0][1]], [a[1][0], a[0][1]], [a[1][0], a[1][1]], [a[0][0], a[1][1]]] if len(a) == 2 else a for a in old]
    new, c = snap(img, old4, thr=thr, grow=grow)
    for o, a, b in zip(cur[k], old4, new):
        if b is not a and b != a: o['points'] = b
    nchg[t] += c; nobj[t] += len(old)
    agg[t] += np.array(stats(img, old4) + stats(img, new) + (1,))
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
san = {t: dict(frames=int(v[8]), black_inside_before=round(v[0] / v[1], 5), black_inside_after=round(v[4] / v[5], 5),
               uncovered_before=round(v[2] / v[3], 5), uncovered_after=round(v[6] / v[7], 5), changed=nchg[t], objects=nobj[t]) for t, v in agg.items()}
r = dict(base=base, base_sha256=hashlib.sha256((HERE / base).read_bytes()).hexdigest(), types=sorted(types), thr=thr, grow=grow,
         sanity=san, candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(r, ensure_ascii=False, indent=1))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
