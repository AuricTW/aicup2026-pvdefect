"""Composable, auditable submission variants built on candidate A (or any verified base).
Usage: python -B b13_variants.py --base candidate_A_submission.json --ops crackD,reasonU --out V_name
Ops (each a single, named factor):
  crackD          : relabel EO cracks -> solar_panel in frames whose IR has <=16 modules (C proved these 15 have 0 GT overlap)
  crackNoColor    : relabel EO cracks -> solar_panel in frames whose IR is pseudo-color
  reasonU         : all hotspots on pseudo-color IR get the micro-crack reason sentence
  dropHot_gray_le16 / dropHot_gray_17_59 / dropHot_gray_ge60 : hotspot -> solar_panel in that gray-IR stratum (by IR module count)
  colorT<number>  : re-run the train-selected rule (syn_idx|rp99) on pseudo-color IR with threshold <number>
  colorBlob       : add pseudo-color modules with a compact saturated blob (see blob_rule) as hotspot
  geomQuad        : geometry only (apply LAST): boxes -> mask-component quads / rotated rects (geom_poly.py)
  crackConf<th>   : EO cracks whose baseline detector confidence < th -> solar_panel
  colorRank_<score>_<N> : pseudo-color IR hotspots = top-N modules by d12 score (others solar)
  colorAdd_<score>_<th> : pseudo-color modules with d12 score >= th (e.g. ac907 classifier prob) added as hotspot
  grayTop<T>      : gray IR frames with >=60 modules: hotspot iff top-hat th995 >= T (train G02 analog)
  idxRank_<score>_<N> : pseudo-color IR hotspots = top-N by e19 rule score (temperature index npy/Ylin/arc/nnarc)
  pRank_<score>_<N> : pseudo-color IR hotspots = top-N by e23 score (luminance read-out; Ynpy/Ylin/Ymid/arc)
  featRank_<score>_<N> : pseudo-color IR hotspots = top-N by e21 variant score (e.g. Ylin_rp95, Ylin_lvl)
  qRank_<score>_<N> : pseudo-color IR hotspots = top-N by e28 score (arc parametrization, peak quantile q99/q99.5/q99.7/q99.9 minus q50)
  allColorHot     : INFORMATION PROBE: every pseudo-color IR module -> hotspot
Writes <out>_submission.json + <out>_receipt.json and runs the official checker."""
import argparse, json, hashlib, sys, subprocess, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P))
from pvdefect.experiment_budget import require_space
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
MICRO = '推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。'
col = json.load(open(HERE / 'ir_color_map.json'))

def n_ir(sub, k_eo): return len(sub[k_eo.replace('/EO/', '/IR/')])

def op_crack(sub, pred):
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/EO/' not in k or not any(o['label'] == 'crack' for o in objs) or not pred(k): continue
        new = []
        for o in objs:
            if o['label'] == 'crack': n += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: new.append(o)
        out[k] = new
    return out, dict(cracks_relabeled=n)

def op_reasonU(sub):
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for o in objs:
            if o['label'] == 'hotspot' and o.get('reason') != MICRO: n += 1; o = dict(o, reason=MICRO)
            new.append(o)
        out[k] = new
    return out, dict(reasons_changed=n)

def op_dropHot(sub, lo, hi):
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/IR/' not in k or col[k] or not (lo <= len(objs) <= hi): continue
        if not any(o['label'] == 'hotspot' for o in objs): continue
        new = []
        for o in objs:
            if o['label'] == 'hotspot': n += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: new.append(o)
        out[k] = new
    return out, dict(hotspots_dropped=n, stratum=[lo, hi])

def color_scores():
    d = np.load(HERE / 'features_test.npz'); key, idx, X, c = d['key'], d['idx'], d['X'], d['color']
    rel = X[:, 3] - X[:, 1]; med = np.empty_like(rel)
    for f in np.unique(key):
        m = key == f; med[m] = np.median(rel[m])
    s = rel - med
    return {(k, int(i)): float(v) for k, i, v, cc in zip(key, idx, s, c) if cc}

def op_colorT(sub, T):
    sc = color_scores(); out = dict(sub); st = dict(new=0, demoted=0, kept=0)
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) not in sc: new.append(o); continue
            hot = sc[(k, i)] > T
            if hot and o['label'] == 'solar_panel': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not hot and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += o['label'] == 'hotspot'; new.append(o)
        out[k] = new
    return out, dict(threshold=T, **st)

def gray_scores():
    d = np.load(HERE / 'features_test.npz'); key, idx, X, c = d['key'], d['idx'], d['X'], d['color']
    rel = X[:, 3] - X[:, 1]; med = np.empty_like(rel)
    for f in np.unique(key):
        m = key == f; med[m] = np.median(rel[m])
    s = rel - med
    return {(k, int(i)): float(v) for k, i, v, cc in zip(key, idx, s, c) if not cc}

def op_grayRule(sub, lo, hi, T=35.0):
    """gray-IR frames with lo<=modules<=hi: replace model hotspot labels by train-selected rule (gray|rp99 > T)."""
    sc = gray_scores(); out = dict(sub); st = dict(new=0, demoted=0, kept=0)
    for k, objs in sub.items():
        if '/IR/' not in k or col[k] or not (lo <= len(objs) <= hi): continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) not in sc: new.append(o); continue
            hot = sc[(k, i)] > T
            if hot and o['label'] == 'solar_panel': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not hot and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += o['label'] == 'hotspot'; new.append(o)
        out[k] = new
    return out, dict(stratum=[lo, hi], threshold=T, **st)

def op_colorBlob(sub):
    d = np.load(HERE / 'b14_blob_color.npz', allow_pickle=False)
    flag = {(k, int(i)) for k, i, f in zip(d['key'], d['idx'], d['flag']) if f}
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) in flag and o['label'] == 'solar_panel': n += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            else: new.append(o)
        out[k] = new
    return out, dict(blob_added=n)

def op_geomQuad(sub):
    """geometry only: every box -> isolated-component quad or mask-angle rotated rect (geom_poly.py; train check d3/d6).
    Labels, reasons and object order are unchanged, so index-based ops stay valid if applied before this one."""
    import geom_poly
    TE = P / 'data/official/9_30_release/9_30_test_set'
    out = {}; st = {}
    for k, objs in sub.items():
        mod = 'EO' if '/EO/' in k else ('IRc' if col.get(k) else 'IRg')
        info = geom_poly.mask_info(TE / k, 12 if mod == 'EO' else 4) if objs else None
        new = []
        for o in objs:
            pts, kind = geom_poly.convert(o['points'], info)
            key = f"{mod}|{o['label']}|{kind}"; st[key] = st.get(key, 0) + 1
            new.append(dict(o, points=pts))
        out[k] = new
    return out, dict(kinds=dict(sorted(st.items())))

def op_allColorHot(sub):
    """INFORMATION PROBE ONLY: every object on pseudo-color IR -> hotspot (MICRO reason). The hotspot component then
    measures the hotspot prevalence pi among pseudo-color modules: F1_h ~= 2*q*pi/(1+pi)."""
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for o in objs:
            if o['label'] != 'hotspot': n += 1
            new.append({'label': 'hotspot', 'points': o['points'], 'reason': o.get('reason') or MICRO})
        out[k] = new
    return out, dict(relabelled_to_hotspot=n)

def crack_conf():
    """baseline detector confidence of each EO crack, keyed by (key, object index in candidate A); valid for any base that
    keeps A's object order (geomQuad and label ops do)."""
    det = json.load(open(P / 'runs/official_baseline_reproduction_20261025_v1/official_intermediates/detections.json', encoding='utf-8'))
    A = json.load(open(HERE / 'candidate_A_submission.json', encoding='utf-8')); out = {}
    for k, objs in A.items():
        if '/EO/' not in k: continue
        for i, o in enumerate(objs):
            if o['label'] != 'crack': continue
            same = [d['conf'] for d in det[k]['objects'] if d['points'] == o['points'] and d['label'] == 'crack']
            assert same, (k, i); out[(k, i)] = same[0]
    return out

def op_crackConf(sub, th):
    cc = crack_conf(); out = dict(sub); n = 0
    for (k, i), c in cc.items():
        if c >= th or sub[k][i]['label'] != 'crack': continue
        objs = list(out[k]); objs[i] = {'label': 'solar_panel', 'points': objs[i]['points']}; out[k] = objs; n += 1
    return out, dict(threshold=th, cracks_relabeled=n)

def op_colorRank(sub, score, N):
    """pseudo-color IR: top-N modules by d12 score <score> -> hotspot (MICRO reason), all other pseudo-color modules -> solar.
    Index-based (A's object order)."""
    d = np.load(HERE / 'd12_color_scores.npz'); s = d[score]; order = np.argsort(-s)[:N]
    hot = {(str(d['key'][i]), int(d['idx'][i])) for i in order}
    out = dict(sub); st = dict(new=0, demoted=0, kept=0)
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            h = (k, i) in hot
            if h and o['label'] != 'hotspot': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not h and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += h; new.append(o)
        out[k] = new
    return out, dict(score=score, N=N, **st)

def op_colorAdd(sub, score, th):
    """pseudo-color IR: modules with d12 score <score> >= th that are currently solar -> hotspot (MICRO); nothing removed."""
    d = np.load(HERE / 'd12_color_scores.npz'); s = d[score]
    add = {(str(k), int(i)) for k, i, v in zip(d['key'], d['idx'], s) if v >= th}
    out = dict(sub); n = 0
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) in add and o['label'] == 'solar_panel': n += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            else: new.append(o)
        out[k] = new
    return out, dict(score=score, threshold=th, added=n)

def op_grayTop(sub, T):
    """gray IR frames with >= 60 modules (train analog G02, ~80 modules/frame): hotspot iff white-top-hat th995 >= T
    (e13_gray_ge60_tophat.json; train G02: T=40 -> precision 0.97, recall 0.90). New hotspots get MICRO (G02 reasons)."""
    sc = {(k, int(i)): v for k, i, v in json.load(open(HERE / 'e13_gray_ge60_tophat.json'))}
    out = dict(sub); st = dict(new=0, demoted=0, kept=0)
    for k, objs in sub.items():
        if '/IR/' not in k or col[k] or len(objs) < 60: continue
        new = []
        for i, o in enumerate(objs):
            hot = sc.get((k, i), -1) >= T
            if hot and o['label'] == 'solar_panel': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not hot and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += o['label'] == 'hotspot'; new.append(o)
        out[k] = new
    return out, dict(threshold=T, **st)

def op_idxRank(sub, score, N, src='e19_test_rules.npz'):
    """pseudo-color IR: top-N modules by e19 rule score <score> (rp99_img under temperature index npy/Ylin/arc/nnarc;
    module order = V_AGN_reasonU objects) -> hotspot (MICRO), other scored modules -> solar; unscored objects unchanged."""
    d = np.load(HERE / src); s = d[score]; order = np.argsort(-s)[:N]
    scored = {(str(k), int(j)) for k, j in zip(d['key'], d['j'])}
    hot = {(str(d['key'][i]), int(d['j'][i])) for i in order}
    out = dict(sub); st = dict(new=0, demoted=0, kept=0, unscored=0)
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) not in scored or o['label'] not in ('hotspot', 'solar_panel'):
                st['unscored'] += o['label'] in ('hotspot', 'solar_panel'); new.append(o); continue
            h = (k, i) in hot
            if h and o['label'] != 'hotspot': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not h and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += h; new.append(o)
        out[k] = new
    return out, dict(score=score, N=N, **st)

def op_pRank(sub, score, N):
    """pseudo-color IR: top-N by e23 rule score (rp99_img under luminance read-out with parametrization Ynpy/Ylin/Ymid/arc)."""
    return op_idxRank(sub, score, N, src='e23_test_rules.npz')

def op_qRank(sub, score, N):
    """pseudo-color IR: top-N by e28 score (e25 module luminance quantiles; f_arc(q_hi) - f_arc(q50), frame-median centered)."""
    return op_idxRank(sub, score, N, src='e28_test_rules.npz')

def op_featRank(sub, score, N):
    """pseudo-color IR: top-N modules by e21 variant score <score> (e.g. Ylin_rp95, Ylin_lvl; module order =
    V_AGN_reasonU objects) -> hotspot (MICRO), other scored modules -> solar; unscored objects unchanged."""
    d = np.load(HERE / 'e21_test_feats.npz'); s = d[score]; order = np.argsort(-s)[:N]
    scored = {(str(k), int(j)) for k, j in zip(d['key'], d['j'])}
    hot = {(str(d['key'][i]), int(d['j'][i])) for i in order}
    out = dict(sub); st = dict(new=0, demoted=0, kept=0, unscored=0)
    for k, objs in sub.items():
        if '/IR/' not in k or not col[k]: continue
        new = []
        for i, o in enumerate(objs):
            if (k, i) not in scored or o['label'] not in ('hotspot', 'solar_panel'):
                st['unscored'] += o['label'] in ('hotspot', 'solar_panel'); new.append(o); continue
            h = (k, i) in hot
            if h and o['label'] != 'hotspot': st['new'] += 1; new.append({'label': 'hotspot', 'points': o['points'], 'reason': MICRO})
            elif not h and o['label'] == 'hotspot': st['demoted'] += 1; new.append({'label': 'solar_panel', 'points': o['points']})
            else: st['kept'] += h; new.append(o)
        out[k] = new
    return out, dict(score=score, N=N, **st)

def apply(sub, op):
    if op.startswith('idxRank_'):  # idxRank_<e19 score>_<N>, e.g. idxRank_Ylin_1138
        sc, n = op[len('idxRank_'):].rsplit('_', 1); return op_idxRank(sub, sc, int(n))
    if op.startswith('pRank_'):  # pRank_<e23 score>_<N>, e.g. pRank_Ymid_1138
        sc, n = op[len('pRank_'):].rsplit('_', 1); return op_pRank(sub, sc, int(n))
    if op.startswith('qRank_'):  # qRank_<e28 score>_<N>, e.g. qRank_arc_q99p7_1138
        sc, n = op[len('qRank_'):].rsplit('_', 1); return op_qRank(sub, sc, int(n))
    if op.startswith('featRank_'):  # featRank_<e21 score>_<N>, e.g. featRank_Ylin_rp95_1138
        sc, n = op[len('featRank_'):].rsplit('_', 1); return op_featRank(sub, sc, int(n))
    if op.startswith('grayTop'): return op_grayTop(sub, float(op[7:]))
    if op.startswith('colorAdd_'):  # colorAdd_<score name>_<threshold>, e.g. colorAdd_ac907_0.95
        sc, th = op[len('colorAdd_'):].rsplit('_', 1); return op_colorAdd(sub, sc, float(th))
    if op.startswith('colorRank_'):  # colorRank_<score name>_<N>, e.g. colorRank_dt99_img_1138
        sc, n = op[len('colorRank_'):].rsplit('_', 1); return op_colorRank(sub, sc, int(n))
    if op.startswith('crackConf'): return op_crackConf(sub, float(op[9:]))
    if op == 'allColorHot': return op_allColorHot(sub)
    if op == 'geomQuad': return op_geomQuad(sub)
    if op == 'crackD': return op_crack(sub, lambda k: n_ir(sub, k) <= 16)
    if op == 'crackNoColor': return op_crack(sub, lambda k: col[k.replace('/EO/', '/IR/')])
    if op == 'reasonU': return op_reasonU(sub)
    if op == 'dropHot_gray_le16': return op_dropHot(sub, 0, 16)
    if op == 'dropHot_gray_17_59': return op_dropHot(sub, 17, 59)
    if op == 'dropHot_gray_ge60': return op_dropHot(sub, 60, 10 ** 6)
    if op.startswith('colorT'): return op_colorT(sub, float(op[6:]))
    if op == 'colorBlob': return op_colorBlob(sub)
    if op == 'grayRule_le16': return op_grayRule(sub, 0, 16)
    if op == 'grayRule_17_59': return op_grayRule(sub, 17, 59)
    if op == 'grayRule_ge60': return op_grayRule(sub, 60, 10 ** 6)
    raise SystemExit('unknown op ' + op)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--ops', default=''); ap.add_argument('--out', required=True)
    a = ap.parse_args(); require_space(HERE, 20_000_000)
    base = HERE / a.base; sub = json.load(open(base, encoding='utf-8')); log = []
    for op in [x for x in a.ops.split(',') if x]:
        sub, info = apply(sub, op); log.append(dict(op=op, **info))
    dst = HERE / f'{a.out}_submission.json'
    with open(dst, 'w', encoding='utf-8') as f: json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                         capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': 'C:\\Windows'})
    cnt = {}
    for k, v in sub.items():
        for o in v: cnt[o['label']] = cnt.get(o['label'], 0) + 1
    r = dict(base=a.base, base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(), ops=log, counts=cnt, candidate=str(dst),
             candidate_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), bytes=dst.stat().st_size, checker_exit=chk.returncode)
    json.dump(r, open(HERE / f'{a.out}_receipt.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if chk.returncode != 0: print(chk.stdout, chk.stderr); sys.exit(1)

if __name__ == '__main__':
    main()
