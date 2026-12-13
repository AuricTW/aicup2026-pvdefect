"""11/21 U3 research, step 2: which module scorer best explains the 6 official pseudo-color hotspot results?
Bags (exact pseudo-color hotspot sets read from the uploaded files; gray-IR part identical, 151 boxes):
  #21 all 16364 modules 0.1096 | #22 CNN top-1138 0.1300 | #25 top-hat 0.2983 | #24 npy rule 0.34515 | #27 Ymid 0.42089 | #28 arc 0.44046
Observed matched pseudo mass per bag: TP_b = F1_b * (H + N_b) / 2 - TPg, for a grid of H (GT count) and TPg (gray matched mass).
For a scorer s: p_i = sigmoid(a + b * z_i), z_i = -log(rank_i / n) (rank under s); fit (a, b) by least squares on the 6 TP_b.
Lower residual = the scorer's ordering is more consistent with the official results. Also reports, for each candidate,
the swap count vs the arc bag and the fitted model's predicted hotspot F1 for its own top-1138 (in-model extrapolation, weak).
Reads e25_module_quantiles.npz (+ e19 npy) and the uploaded files; writes e26_bag_fit.json. No test labels exist; nothing is trained on test."""
import json, sys, numpy as np
from pathlib import Path
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e23_param_family import PARAM, Yu, ui

d = np.load(HERE / 'e25_module_quantiles.npz'); key, J, Q, FR, QS, TH = d['key'], d['j'], d['Q'].astype(float), d['FR'].astype(float), list(d['QS']), list(d['TH'])
n = len(key); K = 1138; NG = 151
BAGS = {'21_all': ('P1_noColor_allColorHot', 0.1096), '22_cnn': ('W_ncc70_cnn', 0.1300), '25_tophat': ('Y_tophat1138', 0.2983),
        '24_npy': ('V_AGN_reasonU', 0.34515), '27_Ymid': ('Z_Ymid1138p', 0.42089), '28_arc': ('Z_arc1138p', 0.44046)}
B = {}
for b, (f, _) in BAGS.items():
    s = json.load(open(HERE / f'{f}_submission.json', encoding='utf-8'))
    B[b] = np.array([s[str(k)][int(j)]['label'] == 'hotspot' for k, j in zip(key, J)])
F1 = np.array([v[1] for v in BAGS.values()]); NB = np.array([B[b].sum() + NG for b in B]); M = np.stack([B[b] for b in B])

def prm(name, t=None):
    lin, arc = PARAM['Ylin'][ui], PARAM['arc'][ui]
    f = {'Ylin': lin, 'Ymid': 0.5 * (lin + arc), 'arc': arc, 'Ynpy': PARAM['Ynpy'][ui]}.get(name)
    if f is None and name.startswith('t'): t = float(name[1:]); f = (1 - t) * lin + t * arc
    if f is None and name.startswith('arcp'): f = arc ** float(name[4:])
    return lambda Y: np.interp(Y, Yu, f)

def frame_center(v):
    out = v.copy()
    for k in np.unique(key):
        m = key == k; out[m] = v[m] - np.median(v[m])
    return out

def scorer(param, hi, lo=50):
    f = prm(param); return frame_center(f(Q[:, QS.index(hi)]) - f(Q[:, QS.index(lo)]))

def fit(s, H, TPg):
    TP = F1 * (H + NB) / 2 - TPg
    r = np.empty(n); r[np.argsort(-s, kind='stable')] = np.arange(1, n + 1); z = -np.log(r / n)
    def res(w): p = 1 / (1 + np.exp(-(w[0] + w[1] * z))); return (M @ p - TP) / np.sqrt(TP)
    o = least_squares(res, [-3.0, 0.5]); p = 1 / (1 + np.exp(-(o.x[0] + o.x[1] * z)))
    top = np.argsort(-s, kind='stable')[:K]; tp_own = p[top].sum()
    return float(np.sqrt(np.mean(o.fun ** 2))), o.x.tolist(), float(2 * (tp_own + TPg) / (H + K + NG)), (M @ p).round(1).tolist(), TP.round(1).tolist()

if __name__ == '__main__':
    C = {}
    for prmname in ['Ynpy', 'Ylin', 'Ymid', 'arc', 't1.25', 't1.5', 'arcp2']:
        for hi in [99, 99.5, 99.7, 99.9, 100]:
            C[f'{prmname}_q{hi}'] = scorer(prmname, hi)
    fa = prm('arc')
    C['arc_absq99'] = frame_center(fa(Q[:, QS.index(99)]))          # peak only, no module-median subtraction
    C['arc_q99_minus_q25'] = scorer('arc', 99, 25)
    C['arc_q99_minus_q75'] = scorer('arc', 99, 75)
    for t in [245, 248, 250]: C[f'frac_ge{t}'] = frame_center(FR[:, TH.index(t)] + 1e-6 * Q[:, QS.index(99)])
    C['npy_e19'] = np.load(HERE / 'e19_test_rules.npz')['npy']
    arcbag = B['28_arc']
    rep = {}
    grid = [(H, g) for H in (1000, 1150, 1300) for g in (0, 40)]
    for name, s in C.items():
        top = np.isin(np.arange(n), np.argsort(-s, kind='stable')[:K])
        rows = [fit(s, H, g) for H, g in grid]
        rep[name] = {'rms_mean': round(float(np.mean([r[0] for r in rows])), 3), 'rms_by_grid': [round(r[0], 3) for r in rows],
                     'swap_vs_arc': int((top & ~arcbag).sum()), 'pred_own_F1': round(float(np.mean([r[2] for r in rows])), 4),
                     'fit_H1150_g0': {'w': [round(x, 3) for x in rows[2][1]], 'pred_TP': rows[2][3], 'obs_TP': rows[2][4]}}
    order = sorted(rep, key=lambda k: rep[k]['rms_mean'])
    json.dump({'bags': list(BAGS), 'grid': grid, 'rep': {k: rep[k] for k in order}}, open(HERE / 'e26_bag_fit.json', 'w'), indent=1)
    for k in order: print(f"{k:22s} rms {rep[k]['rms_mean']:.3f}  swap_vs_arc {rep[k]['swap_vs_arc']:4d}  predF1 {rep[k]['pred_own_F1']:.4f}  {rep[k]['rms_by_grid']}")
    print('H1150 g0 obs TP', rep[order[0]]['fit_H1150_g0']['obs_TP'])
    for k in ['arc_q99', 'Ymid_q99', 'Ynpy_q99', order[0]]: print(k, 'pred TP', rep[k]['fit_H1150_g0']['pred_TP'])
