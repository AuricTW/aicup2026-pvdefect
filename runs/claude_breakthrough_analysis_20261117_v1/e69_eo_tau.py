"""11/25 P6: how low can the EO switch threshold go? TRAIN EO rows (e66): for tau in a grid, per frame use YOLO when the proxy
gain (vs PRBgeom) > tau; pooled class-agnostic module F1 approximated by summing per-frame F1 x n_gt (weights). Two views:
Yall (in-sample, optimistic for YOLO) and Yf0 on G01+G02 (held out of YOLO training; PRB likely in-sample, pessimistic).
TEST: frames that each tau would switch (by pair tag) and their proxy module-equivalents. Writes e69_eo_tau.json."""
import json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
rows = json.load(open(HERE / 'e66_eo_rows.json')); cal = json.load(open(HERE / 'e66_eo_calib.json')); c = np.array(cal['coef'])
sel = json.load(open(HERE / 'e67_eo_select.json'))['rows']; TAUS = [-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03, 0.0505]
gain = lambda r, m: float((np.r_[1, r[m]['d']] - np.r_[1, r['PRBgeom']['d']]) @ c)
rep = {'train': {}, 'test': {}}
for m, sub in (('Yall', rows), ('Yf0', [r for r in rows if r['g'] in ('G01', 'G02')])):
    w = np.array([r['ngt'] for r in sub]); base = np.array([r['PRBgeom']['f1'] for r in sub]); alt = np.array([r[m]['f1'] for r in sub]); g = np.array([gain(r, m) for r in sub])
    rep['train'][m] = {str(t): dict(switched=int((g > t).sum()), wF1=round(float((np.where(g > t, alt, base) * w).sum() / w.sum()), 4)) for t in TAUS}
    rep['train'][m]['base_PRBgeom'] = round(float((base * w).sum() / w.sum()), 4); rep['train'][m]['all_yolo'] = round(float((alt * w).sum() / w.sum()), 4)
    print(m, rep['train'][m])
for t in TAUS:
    d = {}
    for tg in ('pub', 'mixed', 'priv'):
        ks = [k for k, r in sel.items() if r['tag'] == tg and r['gain'] > t]
        d[tg] = dict(frames=len(ks), mod_equiv=round(float(sum(sel[k]['gain'] * sel[k]['n_cur'] for k in ks)), 1))
    rep['test'][str(t)] = d; print('test tau', t, d)
json.dump(rep, open(HERE / 'e69_eo_tau.json', 'w'), indent=1)
