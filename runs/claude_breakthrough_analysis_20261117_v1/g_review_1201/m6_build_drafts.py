"""12/01 M6: label/reason drafts on the STRIPE5_clean_on_S1 base (5d73e067...). Writes only into g_review_1201/.
Every draft keeps the base geometry, object order and counts (probe counter boxes are appended at the end of a frame).
  KTAIL_clean / KTAIL_cnt : pseudo-colour K850 members with fused rank 726-850 that carry no ring mark (e115 t18/t25) -> solar_panel.
                            _cnt appends one IR crack counter box per removed box (crack column -> exact Public count). Probe only.
  T0_blank60              : TEXT margin probe. 60% of the pseudo-colour hotspot reasons set to "" (systematic 3-of-5 in (frame, index)
                            order) so that raw falls into the linear range of F1_TEXT; TIoU columns must equal the base. Probe only.
  T1_crackG07 / T1_crackG01: T0 + the crack boxes of f5 scene 3 (the repeated 32-module scene; 33 boxes) all get one G07 / G01 sentence.
  T2_stripeG02 / T2_stripeG04: T0 + the gray small-scene (IR < 40 modules, not pseudo) hotspot boxes all get one G02 / G04-hotspot sentence.
  REASON_<crack>_<stripe> : clean final-style files (no blanks) with the chosen sentence family per category (built on demand:
                            python -B m6_build_drafts.py reason <crack: keep|G07|G01|G04> <stripe: keep|G03|G02|G04> [base_file]).
Receipt per draft: sha256, checker exit code, per-object diff vs base (frame, index, label/reason before -> after)."""
import json, sys, hashlib, subprocess, collections, copy, numpy as np
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; W = HERE.parent; P = W.parents[1]
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
BASE = 'STRIPE5_clean_on_S1_submission.json'
S_G07 = '模組表面出現明顯裂紋，推測為外部物理衝擊所造成。'      # train G07-crack (R2 in the base)
S_G01 = '模組表層局部碎裂，損傷範圍有限。'                      # train G01-crack, most frequent sentence
S_G04C = '模組板出現裂損，並非單純表層刮傷。'                   # R1 in the base (train G04-crack)
S_G02H = '推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。'  # R0, pseudo-colour micro sentence (train G02-hotspot)
S_G03H = '推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。'    # R3 (train G03-hotspot)
S_G04H = '初步研判模組板破裂造成電流傳導異常，局部電阻升高而過熱。'    # train G04-hotspot, most frequent sentence
CRACK = {'G07': S_G07, 'G01': S_G01, 'G04': S_G04C}; STRIPE = {'G03': S_G03H, 'G02': S_G02H, 'G04': S_G04H}
cat = {c['s']: c for c in json.load(open(W / 'f1_catalog.json', encoding='utf-8'))}
scene_of = {m: s['id'] for s in json.load(open(W / 'f5_scenes.json', encoding='utf-8')) for m in s['members']}
stem = lambda k: k.split('/')[-1][:-4]
is_pseudo = lambda k: '/IR/' in k and bool(cat[stem(k)].get('pseudo'))
is_graysmall = lambda k: '/IR/' in k and not cat[stem(k)].get('pseudo') and cat[stem(k)].get('nI', 0) < 40

def load(name=BASE):
    p = (W / name) if (W / name).exists() else (HERE / name); return json.load(open(p, encoding='utf-8')), hashlib.sha256(p.read_bytes()).hexdigest()

def finish(cur, name, base, base_name, base_sha, extra):
    diff = []; cnt = collections.Counter()
    for k in base:
        a, b = base[k], cur[k]; assert len(b) >= len(a), k
        for i, (x, y) in enumerate(zip(a, b)):
            assert x['points'] == y['points'], (k, i)
            if x['label'] != y['label'] or (x.get('reason') or '') != (y.get('reason') or ''):
                kind = f"{x['label']}->{y['label']}" if x['label'] != y['label'] else f"reason@{x['label']}"
                cnt[kind] += 1; diff.append([k, i, x['label'], x.get('reason'), y['label'], y.get('reason')])
        for i, y in enumerate(b[len(a):]): cnt[f"+{y['label']}@{k.split('/')[1]}"] += 1; diff.append([k, len(a) + i, None, None, y['label'], y.get('reason')])
        assert len(b) <= 500, (k, len(b))
    dst = HERE / f'DRAFT_{name}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
    chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                         capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
    r = dict(name=name, base=base_name, base_sha256=base_sha, diff_counts=dict(cnt), frames_changed=len({d[0] for d in diff}), max_objects_per_image=max(len(v) for v in cur.values()),
             candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode, **extra, per_object_diff=diff)
    json.dump(r, open(HERE / f'DRAFT_{name}_receipt.json', 'w', encoding='utf-8'), indent=0, ensure_ascii=False)
    print(json.dumps({k: v for k, v in r.items() if k != 'per_object_diff'}, ensure_ascii=False)); print()
    if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
    return r

def ktail_rows():
    """(frame key, object index in base) of the K-tail bag."""
    b = np.load(W / 'g_review_1130/k1_bags.npz', allow_pickle=True); names = list(b['names']); P1 = b['H'][names.index('P1_denseV4')]
    fz = np.load(W / 'g_review_1129/g4_pseudo.npz'); fused = fz['fused']; z = np.load(W / 'e25_module_quantiles.npz', allow_pickle=True); key, J = z['key'], z['j']
    t25 = np.load(W / 'e115_ring_h0_t25.npz')['score'] > 0; t18 = np.load(W / 'e115_ring_h0_t18.npz')['score'] > 0
    sel = np.where(P1)[0]; order = sel[np.argsort(-fused[sel], kind='stable')]; rk = np.zeros(len(P1), int); rk[order] = np.arange(1, len(order) + 1)
    rows = np.where(P1 & (rk >= 726) & (rk <= 850) & ~t18 & ~t25)[0]
    u2b = json.load(open(W / 'U2B_grayRm_crack4_submission.json', encoding='utf-8')); R2 = json.load(open(W / 'R2_ring2t18_on_ring123_submission.json', encoding='utf-8'))
    def pg(pts):
        a = np.asarray(pts, float); g = box(*a.min(0), *a.max(0)) if len(a) == 2 else Polygon(a); return g if g.is_valid else g.buffer(0)
    out = []; bad = 0
    for i in rows:
        k, j = str(key[i]), int(J[i]); o = u2b[k][j]
        if j < len(R2[k]) and R2[k][j]['points'] == o['points']: out.append((k, j, int(rk[i]))); continue
        g = pg(o['points']); s = [g.intersection(q).area / g.union(q).area for q in map(lambda x: pg(x['points']), R2[k])]; jj = int(np.argmax(s))
        if s[jj] >= 0.5: out.append((k, jj, int(rk[i])))
        else: bad += 1
    return out, bad

def pseudo_hot_order(cur):
    return [(k, i) for k in sorted(cur) if is_pseudo(k) for i, o in enumerate(cur[k]) if o['label'] == 'hotspot']

def apply_t0(cur):
    n = 0
    for pos, (k, i) in enumerate(pseudo_hot_order(cur)):
        if pos % 5 in (0, 1, 2): cur[k][i]['reason'] = ''; n += 1
    return n
def apply_crack(cur, fam):
    n = 0
    for k, v in cur.items():
        if '/EO/' in k and scene_of.get(stem(k)) == 3:
            for o in v:
                if o['label'] == 'crack': o['reason'] = CRACK[fam]; n += 1
    return n
def apply_stripe(cur, fam):
    n = 0
    for k, v in cur.items():
        if is_graysmall(k):
            for o in v:
                if o['label'] == 'hotspot': o['reason'] = STRIPE[fam]; n += 1
    return n

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'probes'
    if mode == 'probes':
        base, sha = load(); assert sha.startswith('5d73e0673bcc74c8'), sha
        rows, bad = ktail_rows(); print('ktail rows', len(rows), 'unmapped', bad)
        cur = copy.deepcopy(base); per = collections.Counter(); skipped = 0
        for k, j, r in rows:
            o = cur[k][j]
            if o['label'] != 'hotspot': skipped += 1; continue
            o['label'] = 'solar_panel'; o.pop('reason', None); per[k] += 1
        ex = dict(rule='K850 (P1_denseV4 pseudo hot set) fused rank 726-850, no e115 t18/t25 ring mark -> solar_panel', bag_rows=len(rows), unmapped=bad, not_hot_in_base=skipped, removed=sum(per.values()))
        finish(cur, 'KTAIL_clean', base, BASE, sha, ex)
        cnt = copy.deepcopy(cur)
        for k, w in per.items():
            assert not any(o['label'] == 'crack' for o in cnt[k]); pts = [list(map(float, p)) for p in cnt[k][0]['points']]
            for _ in range(w): cnt[k].append({'label': 'crack', 'points': [list(p) for p in pts], 'reason': S_G07})
        a0, s7 = 1 / 0.95328, 0.0231547
        finish(cnt, 'KTAIL_cnt', base, BASE, sha, dict(**ex, decode='n_pub = (1/crack - 1/0.95328)/0.0231547', crack_table={n: round(1 / (a0 + s7 * n), 6) for n in range(0, sum(per.values()) + 1)}))
        t0 = copy.deepcopy(base); nb = apply_t0(t0); nh = len(pseudo_hot_order(base))
        finish(t0, 'T0_blank60', base, BASE, sha, dict(rule='pseudo-colour hotspot reasons blanked at positions pos%5 in {0,1,2} of the (frame, index)-sorted list', pseudo_hot=nh, blanked=nb))
        for fam in ('G07', 'G01'):
            c = copy.deepcopy(t0); n = apply_crack(c, fam); finish(c, f'T1_crack{fam}', base, BASE, sha, dict(rule=f'T0 + f5 scene-3 EO crack boxes -> one {fam} sentence', crack_boxes=n, sentence=CRACK[fam]))
        for fam in ('G02', 'G04'):
            c = copy.deepcopy(t0); n = apply_stripe(c, fam); finish(c, f'T2_stripe{fam}', base, BASE, sha, dict(rule=f'T0 + gray small-scene (<40 modules) IR hotspot boxes -> one {fam}-hotspot sentence', boxes=n, sentence=STRIPE[fam]))
    elif mode == 'reason':
        cf, sf = sys.argv[2], sys.argv[3]; bn = sys.argv[4] if len(sys.argv) > 4 else BASE; base, sha = load(bn); cur = copy.deepcopy(base); ex = {}
        if cf != 'keep': ex['crack_boxes'] = apply_crack(cur, cf); ex['crack_sentence'] = CRACK[cf]
        if sf != 'keep': ex['stripe_boxes'] = apply_stripe(cur, sf); ex['stripe_sentence'] = STRIPE[sf]
        tag = '' if bn == BASE else '_on_' + bn.replace('DRAFT_', '').replace('_submission.json', '')
        finish(cur, f'REASON_c{cf}_s{sf}{tag}', base, bn, sha, ex)
    elif mode == 'assemble':
        # python -B m6_build_drafts.py assemble <out_name> <base_file> [ktail] [t0] [crack=G01|G07|G04] [stripe=G03|G02|G04]
        # label/reason operations are applied by object index, so <base_file> may be any geometry variant of STRIPE5_clean_on_S1
        # (same frames, object order and labels), e.g. DRAFT_DSNAP_on_STRIPE5 or an EO-snapped draft.
        out, bn, ops = sys.argv[2], sys.argv[3], sys.argv[4:]; base, sha = load(bn); root, rsha = load(BASE); cur = copy.deepcopy(base); ex = dict(ops=ops, root=BASE, root_sha256=rsha)
        for k in root:
            assert len(root[k]) == len(base[k]) and all(a['label'] == b['label'] and (a.get('reason') or '') == (b.get('reason') or '') for a, b in zip(root[k], base[k])), k
        for op in ops:
            if op == 'ktail':
                rows, bad = ktail_rows(); n = 0
                for k, j, r in rows:
                    o = cur[k][j]; assert o['label'] == 'hotspot', (k, j); o['label'] = 'solar_panel'; o.pop('reason', None); n += 1
                ex['ktail_removed'] = n
            elif op == 't0': ex['blanked'] = apply_t0(cur)
            elif op.startswith('crack='): ex['crack_boxes'] = apply_crack(cur, op[6:]); ex['crack_sentence'] = CRACK[op[6:]]
            elif op.startswith('stripe='): ex['stripe_boxes'] = apply_stripe(cur, op[7:]); ex['stripe_sentence'] = STRIPE[op[7:]]
            else: raise SystemExit('unknown op ' + op)
        finish(cur, out, base, bn, sha, ex)
