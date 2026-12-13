"""Train-only module features for hotspot rule. Boxes = axis-aligned bbox of GT polygon (mimics detector boxes).
Representations: gray (original), syn_idx (gray->IronRed->JPEG q100->nearest-LUT index), syn_luma (->BT.601 luma).
Outputs features_train.npz. No test data touched."""
import pathlib as _pl; PROJECT_ROOT = _pl.Path(__file__).resolve().parents[2].as_posix()  # package root
import json, csv, io, sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
P = Path(PROJECT_ROOT + ''); HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
from pvdefect.experiment_budget import require_space, reserve_experiment
TR = P / 'data/official/9_16_train_set/train'
LUT = np.load(P / '_runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy').astype(np.uint8)
L32 = LUT.astype(np.int32)
groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(P / 'runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv', encoding='utf-8'))}
_cache = {}
def inv_lut(rgb):
    a = rgb.reshape(-1, 3).astype(np.int32); packed = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
    u, inv = np.unique(packed, return_inverse=True)
    miss = [x for x in u if x not in _cache]
    if miss:
        m = np.array(miss); c = np.column_stack([m >> 16, (m >> 8) & 255, m & 255])
        for s in range(0, len(c), 4096):
            nn = ((c[s:s + 4096, None, :] - L32[None]) ** 2).sum(2).argmin(1)
            _cache.update(zip(m[s:s + 4096].tolist(), nn.tolist()))
    return np.array([_cache[x] for x in u.tolist()], np.uint8)[inv].reshape(rgb.shape[:2])

def module_feats(val, fg, pts, shrink):
    pts = np.asarray(pts, float)
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts; pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    c = pts.mean(0); pts = c + (pts - c) * (1 - shrink)
    x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, val.shape[1]), min(y1, val.shape[0])
    if x1 - x0 < 3 or y1 - y0 < 3: return None
    m = Image.new('L', (x1 - x0, y1 - y0), 0); ImageDraw.Draw(m).polygon([tuple(p - [x0, y0]) for p in pts], fill=1)
    m = np.asarray(m).astype(bool) & fg[y0:y1, x0:x1]
    v = val[y0:y1, x0:x1][m].astype(np.float32)
    if len(v) < 12: return None
    q = np.percentile(v, [5, 50, 95, 99, 99.9, 100])
    return [q[0], q[1], q[2], q[3], q[4], q[5], v.mean(), v.std(), len(v)]

def bbox_pts(pts):
    a = np.asarray(pts, float); return [a.min(0).tolist(), a.max(0).tolist()]

def frame_rows(rep_vals, fg, shapes, shrink):
    out = []
    for s in shapes:
        f = module_feats(rep_vals, fg, bbox_pts(s['points']), shrink)
        out.append(f)
    return out

def main():
    require_space(HERE, 60_000_000)
    with reserve_experiment(HERE, 60_000_000):
        rows = {'gray': [], 'syn_idx': [], 'syn_luma': []}; meta = []
        for n, (fid, g) in enumerate(sorted(groups.items())):
            lab = json.load(open(TR / f'IR/label/{fid}.json', encoding='utf-8'))
            rgb = np.asarray(Image.open(TR / f'IR/image/{fid}.jpg').convert('RGB'))
            gray = rgb[..., 0]; fg = rgb.max(2) > 4
            col = LUT[gray]; col[~fg] = 0
            buf = io.BytesIO(); Image.fromarray(col).save(buf, 'JPEG', quality=100); buf.seek(0)
            syn = np.asarray(Image.open(buf).convert('RGB'))
            fg2 = syn.max(2) > 4
            reps = {'gray': (gray, fg), 'syn_idx': (inv_lut(syn), fg2), 'syn_luma': ((syn.astype(np.float32) @ [0.299, 0.587, 0.114]), fg2)}
            for s_i, s in enumerate(lab['shapes']):
                meta.append((fid, g, s['label'], s_i))
            for r, (val, f) in reps.items():
                rows[r].extend(frame_rows(val, f, lab['shapes'], 0.08))
            if n % 100 == 0: print(n, flush=True)
        keep = [i for i in range(len(meta)) if all(rows[r][i] is not None for r in rows)]
        np.savez_compressed(HERE / 'features_train.npz',
                            fid=np.array([meta[i][0] for i in keep]), group=np.array([meta[i][1] for i in keep]),
                            label=np.array([meta[i][2] for i in keep]),
                            **{r: np.array([rows[r][i] for i in keep], np.float32) for r in rows})
        print('saved', len(keep), 'of', len(meta))

if __name__ == '__main__':
    main()
