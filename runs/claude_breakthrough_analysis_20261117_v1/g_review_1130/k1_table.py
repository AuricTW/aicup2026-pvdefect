"""k1: per-module hotspot membership (e25 row order) for every officially scored file + official columns. Read-only on inputs."""
import json, glob, collections, numpy as np, re
from pathlib import Path
from shapely.geometry import Polygon, box
HERE = Path(__file__).resolve().parent; W = HERE.parent
z = np.load(W/'e25_module_quantiles.npz', allow_pickle=True); key, J = z['key'], z['j']; n = len(key)
u2b = json.load(open(W/'U2B_grayRm_crack4_submission.json', encoding='utf-8'))
def pg(pts):
    a = np.asarray(pts, float); g = box(*a.min(0), *a.max(0)) if len(a) == 2 else Polygon(a)
    return g if g.is_valid else g.buffer(0)
def iou(a, b):
    u = a.union(b).area; return a.intersection(b).area/u if u > 0 else 0.
pseudo = sorted(set(map(str, key)))
refg = {}
def rows_hot(d):
    out = np.zeros(n, bool); bad = 0
    cache = {}
    for i, (k, j) in enumerate(zip(key, J)):
        k = str(k); j = int(j); v = d[k]; o_old = u2b[k][j]
        if len(v) == len(u2b[k]) and v[j]['points'] == o_old['points']: out[i] = v[j]['label'] == 'hotspot'; continue
        if j < len(v) and v[j]['points'] == o_old['points']: out[i] = v[j]['label'] == 'hotspot'; continue
        if k not in cache: cache[k] = [pg(o['points']) for o in v]
        g = refg.setdefault((k, j), pg(o_old['points'])); s = [iou(g, q) for q in cache[k]]; jj = int(np.argmax(s))
        if s[jj] < 0.5: bad += 1; continue
        out[i] = v[jj]['label'] == 'hotspot'
    return out, bad
res = {}; M = {}
for f in sorted(glob.glob(str(W/'official_*.json'))):
    o = json.load(open(f, encoding='utf-8')); lf = o.get('local_file')
    name = Path(f).stem[9:]
    p = W.parents[1]/lf if lf else None
    if p is None or not p.exists():
        p = W/f'{name}_submission.json'
    if not p.exists(): print('missing', name, lf); continue
    d = json.load(open(p, encoding='utf-8'))
    h, bad = rows_hot(d)
    gray = collections.Counter()
    for k, v in d.items():
        if '/IR/' in k and k not in pseudo:
            gray['hot'] += sum(x['label'] == 'hotspot' for x in v); gray['crack'] += sum(x['label'] == 'crack' for x in v)
    pc = sum(x['label'] == 'hotspot' for k in pseudo for x in d[k])
    txt = json.dumps(o, ensure_ascii=False)
    def grab(pat):
        m = re.search(pat + r'"?\s*[:=]\s*([0-9.]+)', txt); return float(m.group(1)) if m else None
    res[name] = dict(no=o.get('ledger_no'), hot=grab('TIoU_hotspot'), crack=grab('TIoU_crack'), solar=grab('TIoU_solar_panel'), text=grab('F1_TEXT'),
                     pseudo_rows_hot=int(h.sum()), pseudo_hot_objs=pc, remap_bad=bad, gray_hot=gray['hot'], ir_gray_crack=gray['crack'])
    M[name] = h; print(name, res[name])
np.savez_compressed(HERE/'k1_bags.npz', names=np.array(list(M)), H=np.array([M[k] for k in M]))
json.dump(res, open(HERE/'k1_bags.json', 'w'), indent=1)
