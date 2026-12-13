# Public total-score change of each adopted step (official AIdea scores, docs/EXPERIMENT_LEDGER.md section 3),
# grouped by innovation for report section 3 (table 2). Score = 0.7 * mean(F1 hotspot, crack, solar) + 0.3 * F1_TEXT.
import json
T = {8: 0.6296479, 9: 0.6303311, 11: 0.6385837, 16: 0.6936661, 20: 0.7043822, 23: 0.7329894, 24: 0.744216104679619,
     27: 0.7625225, 28: 0.7671797, 29: 0.7702259, 31: 0.7709182, 32: 0.7755212, 33: 0.7767413, 39: 0.7768048,
     40: 0.7780032, 41: 0.7792664, 42: 0.7806460, 49: 0.8558630, 50: 0.8559154, 54: 0.8727610, 57: 0.8758885,
     60: 0.8775048, 62: 0.8777461, 65: 0.8799638481632637}
chain = [8, 9, 11, 16, 20, 23, 24, 27, 28, 29, 31, 32, 33, 39, 40, 41, 42, 49, 50, 54, 57, 60, 62, 65]
d = {b: T[b] - T[a] for a, b in zip(chain, chain[1:])}
text16 = 0.3 * (0.9626 - 0.8261)          # #16 TEXT part (reason change); rest is pseudo-colour hotspot selection
g = {
 'learned (mask geometry, DINOv2)': d[9] + d[11],
 'pseudo-colour ranking': (d[16] - text16) + d[27] + d[28] + d[29] + d[31] + d[32] + d[33] + d[42] + d[65],
 'marker boxes': d[54],
 'image-type rules': d[23] + d[49] + d[60],
 'geometry': d[20] + d[39] + d[40] + d[41] + d[50] + d[57] + d[62],
 'reason sentences': text16 + d[24],
}
tot = T[65] - T[8]
out = {'steps': {k: round(v, 7) for k, v in d.items()}, 'groups': {k: round(v, 4) for k, v in g.items()},
       'sum_groups': round(sum(g.values()), 7), 'total': round(tot, 7)}
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
