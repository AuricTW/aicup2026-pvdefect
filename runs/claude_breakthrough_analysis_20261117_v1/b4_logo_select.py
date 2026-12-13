"""Pre-registered selection of hotspot rule variant + threshold from TRAIN ONLY (leave-one-group-out).
Selection criterion (fixed before looking at any test output): maximize mean held-out F1 over G02,G03,G04 on the
syn_idx representation (proxy for pseudo-color test after LUT inversion); final threshold = pooled-F1 optimum on all train."""
import json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
d = np.load(HERE / 'features_train.npz')
G, Y, FID = d['group'], d['label'] == 'hotspot', d['fid']
# columns: q5 q50 q95 q99 q999 max mean std n
def img_median(x, fid):
    out = np.empty_like(x);
    for f in np.unique(fid):
        m = fid == f; out[m] = np.median(x[m])
    return out
def img_mad(x, fid):
    out = np.empty_like(x)
    for f in np.unique(fid):
        m = fid == f; out[m] = 1.4826 * np.median(np.abs(x[m] - np.median(x[m])))
    return out
def variants(X):
    p999 = X[:, 4] - X[:, 1]; pmax = X[:, 5] - X[:, 1]; spread = X[:, 2] - X[:, 0]
    v = {}
    v['rp999'] = p999 - img_median(p999, FID)
    v['rpmax'] = pmax - img_median(pmax, FID)
    v['rp999_over_spread'] = v['rp999'] / (img_median(spread, FID) + 1.0)
    v['z999'] = v['rp999'] / (img_mad(p999, FID) + 1.0)
    v['rp99'] = (X[:, 3] - X[:, 1]) - img_median(X[:, 3] - X[:, 1], FID)
    return v
def f1(score, y, t):
    p = score > t; tp = (p & y).sum(); return 2 * tp / max(p.sum() + y.sum(), 1)
def best_t(score, y):
    cand = np.unique(np.quantile(score, np.linspace(0.80, 0.9995, 400)))
    vals = [f1(score, y, t) for t in cand]; i = int(np.argmax(vals)); return float(cand[i]), float(vals[i])
NEG = ['G05', 'G06', 'G07', 'G08', 'G09', 'G10', 'G11', 'G12']
report = {}
for rep in ('gray', 'syn_idx', 'syn_luma'):
    for name, s in variants(d[rep]).items():
        held = {}
        for g in ('G01', 'G02', 'G03', 'G04'):
            tm = G != g; t, _ = best_t(s[tm], Y[tm])
            hm = G == g; held[g] = dict(T=round(t, 3), F1=round(f1(s[hm], Y[hm], t), 4), pred=int((s[hm] > t).sum()), gt=int(Y[hm].sum()))
        T, F = best_t(s, Y); negm = np.isin(G, NEG)
        report[f'{rep}|{name}'] = dict(held=held, mean_held_F1_G02_G04=round(float(np.mean([held[g]['F1'] for g in ('G02', 'G03', 'G04')])), 4),
                                      final_T=round(T, 4), pooled_F1=round(F, 4), neg_FP_at_final=int((s[negm] > T).sum()), neg_modules=int(negm.sum()))
for k, v in sorted(report.items(), key=lambda kv: -kv[1]['mean_held_F1_G02_G04']):
    print(f"{k:28} meanHeld={v['mean_held_F1_G02_G04']:.3f} pooled={v['pooled_F1']:.3f} T={v['final_T']:.3f} negFP={v['neg_FP_at_final']}/{v['neg_modules']}",
          ' '.join(f"{g}:{h['F1']:.2f}({h['pred']}/{h['gt']})" for g, h in v['held'].items()))
cands = {k: v for k, v in report.items() if k.startswith('syn_idx|')}
sel = max(cands, key=lambda k: (cands[k]['mean_held_F1_G02_G04'], report['gray|' + k.split('|')[1]]['mean_held_F1_G02_G04']))
json.dump(dict(selection_rule='max mean held F1 over G02,G03,G04 on syn_idx; tie -> gray', selected=sel, selected_report=report[sel],
               gray_counterpart=report['gray|' + sel.split('|')[1]], all=report), open(HERE / 'b4_selection.json', 'w'), indent=1)
print('SELECTED', sel, report[sel]['final_T'])
