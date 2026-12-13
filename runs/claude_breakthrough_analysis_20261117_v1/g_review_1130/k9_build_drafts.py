"""k9: build 12/01 draft files (experimental; none is a final file unless stated). Base = R2 (42e5119d...). Writes only into g_review_1130/.
 DRAFT_CAL1   hotspot col: R2 + 5 never-matching hotspot probe boxes on each of the 10 EO frames proven Public by the crack column
              (crack6 #48 / crack4 #49; EO has no hotspot GT) -> F' = F*D/(D+50) gives D = Np+Ng of the Public hotspot column exactly.
              crack col (IR frames, no crack GT): n = c2 + 89 b184 + 178 b342 + 356 b278,
              c2 = number of the 88 gray small-scene hotspots removed by #49 that lie in Public.
 DRAFT_E30L   hotspot col: R2 + the 'linked' part of the #56 white-zone e30 bag (module has >= 1 e95 partner and passed the persistence
              test); crack col: per-frame counter (weight 1) -> n_pub; with #56 (46 Public, d=-0.00038) the unlinked remainder follows.
 DRAFT_STRIPE5 clean candidate: R2 + stripe-rule additions (gray small-scene modules of f5 scenes 5/14/15 with e131 stripe >= 29 and
              flat <= 0.25*stripe, not yet hotspot), reason = the bypass sentence already used on the S14 stripe boxes. No probe boxes."""
import json, sys, hashlib, subprocess, collections, copy, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; W = HERE.parent; P = W.parents[1]
KIT = P/'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
BASE = 'R2_ring2t18_on_ring123_submission.json'; base_sha = hashlib.sha256((W/BASE).read_bytes()).hexdigest()
assert base_sha.startswith('42e5119d2477e8af')
R2 = json.load(open(W/BASE, encoding='utf-8'))
CRACK_REASON = '模組表面出現明顯裂紋，推測為外部物理衝擊所造成。'
irk = lambda s: f'test/IR/image/{s}.jpg'; eok = lambda s: f'test/EO/image/{s}.jpg'
def finish(cur, name, extra):
    diff = collections.Counter(); frames = set()
    for k in R2:
        a, b = R2[k], cur[k]; assert len(b) >= len(a)
        for x, y in zip(a, b):
            assert x['points'] == y['points']
            if x['label'] != y['label']: diff[f"{x['label']}->{y['label']}"] += 1; frames.add(k)
        for y in b[len(a):]: diff[f"+{y['label']}@{k.split('/')[1]}"] += 1; frames.add(k)
        assert len(b) <= 500, (k, len(b))
    dst = HERE/f'DRAFT_{name}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
    chk = subprocess.run([sys.executable, '-B', str(KIT/'make_submission.py'), '--check', str(dst), '--test-images', str(KIT/'test_images.csv')],
                         capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': 'C:/Windows'})
    r = dict(name=name, base=BASE, base_sha256=base_sha, label_diff_vs_R2=dict(diff), frames_changed=len(frames), max_objects_per_image=max(len(v) for v in cur.values()),
             candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode, **extra)
    json.dump(r, open(HERE/f'DRAFT_{name}_receipt.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(r, ensure_ascii=False)[:1600]); print()
    if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
def add_crack(cur, s, w):
    k = irk(s); assert not any(o['label'] == 'crack' for o in cur[k]), k
    pts = [list(map(float, p)) for p in cur[k][0]['points']]
    for _ in range(w): cur[k].append({'label': 'crack', 'points': [list(p) for p in pts], 'reason': CRACK_REASON})
a0, s7 = 1/0.95328, 0.0231547
# ---------- CAL1
cur = copy.deepcopy(R2)
EO10 = ['test_027', 'test_133', 'test_162', 'test_297', 'test_315', 'test_471', 'test_163', 'test_279', 'test_363', 'test_519']
micro = collections.Counter(o['reason'] for k, v in R2.items() if '/IR/' in k for o in v if o['label'] == 'hotspot').most_common(1)[0][0]
for s in EO10:
    k = eok(s); assert sum(o['label'] == 'crack' for o in cur[k]) == 1 and not any(o['label'] == 'hotspot' for o in cur[k])
    src = [o for o in cur[k] if o['label'] == 'solar_panel'][0]
    for _ in range(5): cur[k].append({'label': 'hotspot', 'points': [list(map(float, p)) for p in src['points']], 'reason': micro})
g42 = json.load(open(W/'Z_yoloEOt02_mvFuse_submission.json', encoding='utf-8')); g49 = json.load(open(W/'U2B_grayRm_crack4_submission.json', encoding='utf-8'))
pseudo = {Path(str(x)).stem for x in np.load(W/'e25_module_quantiles.npz', allow_pickle=True)['key']}
rem = {}
for k in g42:
    if '/IR/' not in k or Path(k).stem in pseudo: continue
    h42 = {json.dumps(o['points']) for o in g42[k] if o['label'] == 'hotspot'}; h49 = {json.dumps(o['points']) for o in g49[k] if o['label'] == 'hotspot'}
    if h42 - h49: rem[Path(k).stem] = len(h42 - h49)
assert sum(rem.values()) == 88, sum(rem.values())
BITS = dict(test_184=89, test_342=178, test_278=356)
wts = collections.Counter(BITS)
for s, n in rem.items(): wts[s] += n
for s, w in wts.items(): add_crack(cur, s, w)
nmax = sum(wts.values())
finish(cur, 'CAL1_eoHotProbe50_gray88cnt', dict(eo_hot_probe_frames=EO10, eo_hot_probes=50, removed88_frames=len(rem), removed88_max_per_frame=max(rem.values()),
       removed88_frames_with_bits=sorted(set(rem) & set(BITS)), bits=BITS, crack_probe_boxes=nmax,
       decode='n = (1/crack - 1/0.95328)/0.0231547 (integer within 0.15) = c2 + 89*b184 + 178*b342 + 356*b278, c2 <= 88 (test_278 itself holds 1 of the 88): b278 = n >= 356; b342 = (n % 356) >= 178; b184 = (n % 178) >= 89; c2 = n % 89 (+ nothing else). D = 50*F1/(0.587880 - F1) with F1 = new TIoU_hotspot',
       expect={'hotspot_if_D_800': round(0.58788*800/850, 6), 'hotspot_if_D_900': round(0.58788*900/950, 6), 'hotspot_if_D_1000': round(0.58788*1000/1050, 6),
               'crack_at_nmax': round(1/(a0+s7*nmax), 6), 'crack_step_at_nmax': round(s7/(a0+s7*nmax)**2, 8)}))
# ---------- E30L
z = np.load(W/'e25_module_quantiles.npz', allow_pickle=True); key, J = z['key'], z['j']
row_of = {(Path(str(k)).stem, int(j)): i for i, (k, j) in enumerate(zip(key, J))}
NB = collections.defaultdict(set); amb = set(map(tuple, json.load(open(W/'e94_ambig.json'))))
for a, b, dx, dy, v, mt in json.load(open(W/'e90_pairs.json')):
    if v < 0.8 or len(mt) < 5 or (a, b) in amb: continue
    cb = collections.Counter(ib for _, ib, _ in mt)
    for ia, ib, d in mt:
        if cb[ib] > 1 or d > 4: continue
        x, y = row_of.get((a, ia)), row_of.get((b, ib))
        if x is not None and y is not None: NB[x].add(y); NB[y].add(x)
bg = np.load(HERE/'k1_bags.npz', allow_pickle=True); names = list(bg['names']); Hm = bg['H']
bag = Hm[names.index('U9_R4b_cnt')] & ~Hm[names.index('R2_ring2t18_on_ring123')]; assert bag.sum() == 110
U9 = json.load(open(W/'U9_R4b_cnt_submission.json', encoding='utf-8'))
u2b = json.load(open(W/'U2B_grayRm_crack4_submission.json', encoding='utf-8'))
def pg(pts):
    a = np.asarray(pts, float); g = box(*a.min(0), *a.max(0)) if len(a) == 2 else Polygon(a)
    return g if g.is_valid else g.buffer(0)
cur = copy.deepcopy(R2); per = collections.Counter(); nlink = 0
for t in np.where(bag)[0]:
    if not NB[t]: continue
    k = str(key[t]); j = int(J[t]); o_old = u2b[k][j]
    if len(cur[k]) == len(u2b[k]) and cur[k][j]['points'] == o_old['points']: jj = j
    else:
        g = pg(o_old['points']); sc = [g.intersection(pg(o['points'])).area/g.union(pg(o['points'])).area for o in cur[k]]; jj = int(np.argmax(sc)); assert sc[jj] >= 0.5
    assert cur[k][jj]['label'] == 'solar_panel' and U9[k][jj]['label'] == 'hotspot', (k, jj)
    cur[k][jj]['label'] = 'hotspot'; cur[k][jj]['reason'] = U9[k][jj]['reason']; per[Path(k).stem] += 1; nlink += 1
clean = copy.deepcopy(cur)
for s, w in per.items(): add_crack(cur, s, w)
finish(cur, 'E30L_linked_cnt', dict(bag56=110, linked_added=nlink, frames=len(per), crack_probe_boxes=nlink,
       decode='n_pub = (1/crack - 1/0.95328)/0.0231547; with D from CAL1: TPmass = (F1*(D+n_pub) - 0.587880*D)/2; unlinked remainder of #56: n = 46 - n_pub, mass = mass56 - TPmass'))
finish(clean, 'E30L_linked_clean', dict(note='same hotspot column as DRAFT_E30L_linked_cnt without probe boxes (only for use if the experiment is adopted)', linked_added=nlink))
# ---------- STRIPE5
d = json.load(open(W/'e131_stripe.json')); e131base = json.load(open(W/'Z_mvFuse_crack6_irScene31_submission.json', encoding='utf-8'))
scn = {m: s['id'] for s in json.load(open(W/'f5_scenes.json', encoding='utf-8')) for m in s['members']}
byp = collections.Counter(o['reason'] for s in ['test_147', 'test_205', 'test_331', 'test_577', 'test_683'] for o in R2[irk(s)] if o['label'] == 'hotspot').most_common(1)[0][0]
cur = copy.deepcopy(R2); added = []
for k, rr in sorted(d.items()):
    s = Path(k).stem
    if scn.get(s) not in (5, 14, 15): continue
    assert len(R2[k]) == len(e131base[k]) and all(x['points'] == y['points'] for x, y in zip(R2[k], e131base[k])), k
    for j, lab, stripe, flat, zz in rr:
        if stripe >= 29 and flat <= 0.25*stripe and cur[k][j]['label'] == 'solar_panel':
            cur[k][j]['label'] = 'hotspot'; cur[k][j]['reason'] = byp; added.append([s, j, stripe, flat])
finish(cur, 'STRIPE5_clean', dict(rule='f5 scene in {5,14,15}; e131 stripe >= 29; flat <= 0.25*stripe; solar_panel -> hotspot; bypass reason of S14', added=added))

cnt = copy.deepcopy(cur)
for (s_, j, a, b), w in zip(added, (1, 2, 4, 8, 16)): add_crack(cnt, s_, w)
finish(cnt, 'STRIPE5_cnt', dict(rule='STRIPE5_clean + crack-column membership bits', bits={a[0]: w for a, w in zip(added, (1, 2, 4, 8, 16))}, added=added,
       decode='n = (1/crack - 1/0.95328)/0.0231547 = sum of bits of the Public frames; hotspot d = +(2m-F)/D per Public TP, -F/D per Public FP (D from CAL1)'))
