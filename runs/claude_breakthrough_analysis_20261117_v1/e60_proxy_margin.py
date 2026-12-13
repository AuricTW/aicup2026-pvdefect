"""11/24 P3: bias/noise of the e59 label-free proxy on the PRB-vs-YOLO difference (TRAIN >= 60-module frames). For each frame:
err = (proxy_Y - proxy_PRB) - (F1_Y - F1_PRB). Also leave-one-group-out refit of the proxy coefficients (stability).
Then on TEST: per-frame proxy gain of Yall over the current #37 shapes; frames switched only if gain > margin = mean err +
2 SD (pre-registered here). Writes e60_proxy_margin.json."""
import json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e56_dense_geom_labelfree import diag
from e53_dense_geom import prb, poly, score_image, TR, P, GRP
TH = 0.4; f1 = lambda t: 2 * (t[0] / t[1]) * (t[2] / t[3]) / ((t[0] / t[1]) + (t[2] / t[3])) if t[0] > 0 and t[2] > 0 else 0.
Yt = json.load(open(HERE / 'e53_yolo_dense.json')); R = []
for s in open(HERE / 'e54_ge60_list.txt').read().split():
    L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); bx = prb(s, L['imageWidth'], L['imageHeight'])
    G = [p for p in (poly(x['points']) for x in L['shapes'] if x['label'] in ('solar_panel', 'hotspot')) if p is not None]; img = TR / 'image' / f'{s}.jpg'
    row = {'s': s, 'g': GRP[s]}
    for name, shapes in (('PRB', [[[b[0], b[1]], [b[2], b[3]]] for b in bx]), ('Yf0', [o[2] for o in Yt['f0'][s] if o[1] >= TH]), ('Yall', [o[2] for o in Yt['all'][s] if o[1] >= TH])):
        row[name] = (diag(img, shapes).tolist(), f1(score_image(G, [p for p in (poly(q) for q in shapes) if p is not None]))) if shapes else None
    R.append(row)
def fit(rows):
    X = [np.r_[1, r[m][0]] for r in rows for m in ('PRB', 'Yf0', 'Yall') if r[m]]; F = [r[m][1] for r in rows for m in ('PRB', 'Yf0', 'Yall') if r[m]]
    return np.linalg.lstsq(np.array(X), np.array(F), rcond=None)[0]
coef = fit(R); rep = {'coef': coef.round(3).tolist()}
for other in ('Yf0', 'Yall'):
    e = [(np.r_[1, r[other][0]] - np.r_[1, r['PRB'][0]]) @ coef - (r[other][1] - r['PRB'][1]) for r in R if r[other] and r['PRB']]
    rep[f'err_{other}'] = dict(mean=round(float(np.mean(e)), 4), sd=round(float(np.std(e)), 4), n=len(e))
lg = {}
for g in sorted({r['g'] for r in R}):
    c = fit([r for r in R if r['g'] != g]); e = [(np.r_[1, r['Yall'][0]] - np.r_[1, r['PRB'][0]]) @ c - (r['Yall'][1] - r['PRB'][1]) for r in R if r['g'] == g and r['Yall'] and r['PRB']]
    lg[g] = dict(coef=c.round(3).tolist(), err_mean=round(float(np.mean(e)), 4))
rep['logo'] = lg; print(json.dumps(rep, indent=1))
margin = rep['err_Yall']['mean'] + 2 * rep['err_Yall']['sd']; rep['margin'] = round(float(margin), 4)
t = json.load(open(HERE / 'e59_testdense_yolo_vs_prb.json'))['test']
gain = {k: (np.r_[1, r['Yall']] - np.r_[1, r['cur']]) @ coef for k, r in t.items()}
sw = sorted(k for k, v in gain.items() if v > margin); rep['test_switch'] = sw; rep['test_gain'] = {k: round(float(v), 4) for k, v in gain.items()}
print('margin', round(margin, 4), 'switch', len(sw), 'of', len(t), 'mean gain on switched', round(float(np.mean([gain[k] for k in sw])), 4) if sw else None,
      'ov of switched q', np.quantile([t[k]['ov_prb'] for k in sw], [0, .5, 1]).round(3).tolist() if sw else None)
json.dump(rep, open(HERE / 'e60_proxy_margin.json', 'w'), indent=1)
