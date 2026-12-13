"""11/25 P11: ambiguity check of e90 IR shifts: NCC at the chosen shift vs the shift moved by +-1 module period (x and y).
Pairs whose period-shifted NCC is within 0.05 of the best are flagged ambiguous. Writes e94_ambig.json (list of [a,b])."""
import json, sys, numpy as np
from pathlib import Path
from multiprocessing import Pool
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from e90_ir_pairs import shift_ncc, lum, boxes
def job(o):
    a, b, dx, dy, v, mt = o
    if v < 0.8 or len(mt) < 5: return None
    Ba = boxes(a); w = np.median([np.ptp(p[:, 0]) for p in Ba]); h = np.median([np.ptp(p[:, 1]) for p in Ba]); A, B = lum(a), lum(b)
    alt = max(shift_ncc(A, B, dx + sx, dy + sy)[0] for sx, sy in ((w, 0), (-w, 0), (0, h), (0, -h)))
    return (a, b, v, round(alt, 3))
if __name__ == '__main__':
    with Pool(14) as P: R = [r for r in P.map(job, json.load(open(HERE / 'e90_pairs.json'))) if r]
    amb = [(a, b) for a, b, v, al in R if al > v - 0.05]
    gap = np.array([v - al for a, b, v, al in R])
    print('pairs', len(R), 'ambiguous', len(amb), 'gap pct', np.percentile(gap, [5, 25, 50]).round(3)); json.dump(amb, open(HERE / 'e94_ambig.json', 'w'))
