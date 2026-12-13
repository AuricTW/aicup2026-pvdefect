"""11/29 F17 builder: ring2 = ring-mark extension on top of the ring-only file (#53 hotspot +0.0546 confirmed ring h0_t25 + partners).
Rule (label-free, no hand-picking): a pseudo-colour module joins when
  e115 h0 detection at top-hat threshold TB (default 18) AND NOT already a t25 ring AND at least one e95 direct partner view has an
  e115 h0_t12 detection (partner confirmation: t25 rings 97%, t18-band 84%, t12-band 51%, random modules 2%; marks are fixed to the
  physical module), plus the module's e95 direct partners (same recipe as ring 123). Add-only: solar_panel -> hotspot, geometry unchanged;
  reason = the pseudo-colour MICRO reason already used by the ring boxes. 12 YOLO-geometry frames are re-indexed by IoU >= 0.5 (as g7).
Usage: python -B f17_build_ring2.py <base> <out_name> [TB=18]"""
import json, sys, hashlib, subprocess, collections, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
base, out = sys.argv[1:3]; TB = int(sys.argv[3]) if len(sys.argv) > 3 else 18
cur = json.load(open(HERE / base, encoding='utf-8')); ref = json.load(open(HERE / base, encoding='utf-8'))
u2b = json.load(open(HERE / 'U2B_grayRm_crack4_submission.json', encoding='utf-8'))
def pg(pts):
    a = np.asarray(pts, float); g = box(*a.min(0), *a.max(0)) if len(a) == 2 else Polygon(a)
    return g if g.is_valid else g.buffer(0)
def iou(a, b): u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0.0
z = np.load(HERE / 'e25_module_quantiles.npz', allow_pickle=True); key, J = z['key'], z['j']
row_of = {(Path(str(k)).stem, int(j)): i for i, (k, j) in enumerate(zip(key, J))}
NB = collections.defaultdict(set); amb = set(map(tuple, json.load(open(HERE / 'e94_ambig.json'))))
for a, b, dx, dy, v, mt in json.load(open(HERE / 'e90_pairs.json')):
    if v < 0.8 or len(mt) < 5 or (a, b) in amb: continue
    cb = collections.Counter(ib for _, ib, _ in mt)
    for ia, ib, d in mt:
        if cb[ib] > 1 or d > 4: continue
        x, y = row_of.get((a, ia)), row_of.get((b, ib))
        if x is not None and y is not None: NB[x].add(y); NB[y].add(x)
t25 = np.load(HERE / 'e115_ring_h0_t25.npz')['score'] > 0
det = np.load(HERE / f'e115_ring_h0_t{TB}.npz')['score'] > 0
t12 = np.load(HERE / 'e115_ring_h0_t12.npz')['score'] > 0
core = [i for i in np.where(det & ~t25)[0] if any(t12[j] for j in NB[i])]
rows = set(core) | {j for i in core for j in NB[i]}
st = collections.Counter(); reason = None
for k, v in ref.items():
    if '/IR/' in k and any(o['label'] == 'hotspot' for o in v): pass
ring_reason = collections.Counter(o['reason'] for k, v in ref.items() if '/IR/' in k for o in v if o['label'] == 'hotspot').most_common(1)[0][0]
for t in sorted(rows):
    k = str(key[t]); j = int(J[t]); o_old = u2b[k][j]
    if len(cur[k]) == len(u2b[k]) and cur[k][j]['points'] == o_old['points']: m = cur[k][j]
    else:
        g = pg(o_old['points']); s = [iou(g, pg(o['points'])) for o in cur[k]]; jj = int(np.argmax(s))
        if s[jj] < 0.5: st['yolo_frame_no_match'] += 1; continue
        m = cur[k][jj]; st['remapped'] += 1
    if m['label'] != 'solar_panel': st['already_hot'] += 1; continue
    m['label'] = 'hotspot'; m['reason'] = ring_reason; st['core' if t in core else 'partner'] += 1
diff = collections.Counter(); frames = set()
for k in ref:
    assert len(ref[k]) == len(cur[k])
    for a, b in zip(ref[k], cur[k]):
        assert a['points'] == b['points']
        if a['label'] != b['label']: diff[f"{a['label']}->{b['label']}"] += 1; frames.add(k)
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(base=base, base_sha256=hashlib.sha256((HERE / base).read_bytes()).hexdigest(), TB=TB, core_rows=len(core), rows=len(rows), stats=dict(st),
         diff_vs_base=dict(diff), frames=len(frames), candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode)
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(r, ensure_ascii=False))
if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
