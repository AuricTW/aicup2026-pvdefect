"""g7: DRAFT candidates on top of P1_denseV4 (nothing is uploaded; names carry DRAFT_).
 ring    : pre-registered e116 definition (e115 ring modules h0_t25 + their direct e95 partners, add-only) re-applied to P1_denseV4.
           The 12 YOLO-geometry pseudo frames (#50) are re-indexed by IoU >= 0.5 against the U2B polygons.
 restore : re-label as hotspot the gray small-scene 'other' boxes removed by U2B that are NOT in f6 sequences 0, 2 (known Public) or 1
           (dense station, governed by V4); reason = the box's original reason in #42.
Usage: python -B g7_build_drafts.py ring|restore"""
import json, sys, hashlib, subprocess, collections, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; W = HERE.parent; P = W.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
mode = sys.argv[1]
cur = json.load(open(W / 'P1_denseV4_submission.json', encoding='utf-8')); ref = json.load(open(W / 'P1_denseV4_submission.json', encoding='utf-8'))
u2b = json.load(open(W / 'U2B_grayRm_crack4_submission.json', encoding='utf-8')); b42 = json.load(open(W / 'Z_yoloEOt02_mvFuse_submission.json', encoding='utf-8'))
def pg(pts):
    a = np.asarray(pts, float)
    g = box(*a.min(0), *a.max(0)) if len(a) == 2 else Polygon(a)
    return g if g.is_valid else g.buffer(0)
def iou(a, b): u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0.0
st = collections.Counter(); info = {}
if mode == 'ring':
    z = np.load(W / 'e25_module_quantiles.npz', allow_pickle=True); key, J = z['key'], z['j']; n = len(key)
    row_of = {(Path(str(k)).stem, int(j)): i for i, (k, j) in enumerate(zip(key, J))}
    NB = collections.defaultdict(set); amb = set(map(tuple, json.load(open(W / 'e94_ambig.json'))))
    for a, b, dx, dy, v, mt in json.load(open(W / 'e90_pairs.json')):
        if v < 0.8 or len(mt) < 5 or (a, b) in amb: continue
        cb = collections.Counter(ib for _, ib, _ in mt)
        for ia, ib, d in mt:
            if cb[ib] > 1 or d > 4: continue
            x, y = row_of.get((a, ia)), row_of.get((b, ib))
            if x is not None and y is not None: NB[x].add(y); NB[y].add(x)
    ring = np.load(W / 'e115_ring_h0_t25.npz')['score'] > 0
    old = np.array([u2b[str(k)][int(j)]['label'] == 'hotspot' for k, j in zip(key, J)])
    add = ring & ~old
    for i in np.where(ring)[0]:
        for j in NB[i]:
            if not old[j]: add[j] = True
    reason = collections.Counter(u2b[str(key[t])][int(J[t])]['reason'] for t in np.where(old)[0]).most_common(1)[0][0]
    for t in np.where(add)[0]:
        k = str(key[t]); j = int(J[t]); o_old = u2b[k][j]
        same = len(cur[k]) == len(u2b[k]) and cur[k][j]['points'] == o_old['points']
        if same: m = cur[k][j]; st['direct'] += 1
        else:
            g = pg(o_old['points']); s = [iou(g, pg(o['points'])) for o in cur[k]]; jj = int(np.argmax(s))
            if s[jj] < 0.5: st['yolo_frame_no_match'] += 1; continue
            m = cur[k][jj]; st['remapped'] += 1
        if m['label'] != 'solar_panel': st['already_hot'] += 1; continue
        m['label'] = 'hotspot'; m['reason'] = reason; st['ring_module' if ring[t] else 'partner'] += 1
    info = dict(ring_modules=int(ring.sum()), ring_unselected=int((ring & ~old).sum()), add_rows=int(add.sum()), frames=len({str(key[t]) for t in np.where(add)[0]}))
    out = 'DRAFT_ring125_on_P1denseV4'
else:
    seqs = json.load(open(W / 'f6_sequences.json')); seq = {s: i for i, m in enumerate(seqs) for s in m}
    rem = json.load(open(HERE / 'g3_seq_table.json', encoding='utf-8'))['removed']; fr = []
    for s, j, c, _ in rem:
        if c != 'other' or seq[s] in (0, 1, 2): st['skip_' + ('sceneLeft' if c != 'other' else f'seq{seq[s]}')] += 1; continue
        k = f'test/IR/image/{s}.jpg'; m = cur[k][j]; assert m['points'] == b42[k][j]['points'] and m['label'] == 'solar_panel'
        m['label'] = 'hotspot'; m['reason'] = b42[k][j]['reason']; st['restored'] += 1; fr.append(s)
    info = dict(frames=sorted(set(fr)), n_frames=len(set(fr)), seqs=dict(collections.Counter(str(seq[s]) for s in fr)))
    out = 'DRAFT_restoreOther_on_P1denseV4'
# diff vs P1_denseV4: only solar_panel -> hotspot label flips are allowed
diff = collections.Counter()
for k in ref:
    assert len(ref[k]) == len(cur[k])
    for a, b in zip(ref[k], cur[k]):
        assert a['points'] == b['points']
        if a['label'] != b['label']: diff[f"{a['label']}->{b['label']}"] += 1
        elif a.get('reason') != b.get('reason'): diff['reason_changed'] += 1
dst = HERE / f'{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                     capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
r = dict(draft=True, base='P1_denseV4_submission.json', base_sha256=hashlib.sha256((W / 'P1_denseV4_submission.json').read_bytes()).hexdigest(), mode=mode,
         stats=dict(st), info=info, diff_vs_base=dict(diff), candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode,
         checker_tail=chk.stdout[-300:])
json.dump(r, open(HERE / f'{out}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(r, ensure_ascii=False)[:1800])
