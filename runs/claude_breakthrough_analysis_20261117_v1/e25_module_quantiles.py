"""11/21 U3 research, step 1: per-module raw-luminance quantiles for all 16364 pseudo-color test modules.
Every parametrization in e23 is a monotone function of luminance Y, so its module quantiles are f(Y quantiles);
storing Y quantiles lets any parametrization / any rp-statistic be re-ranked without re-reading images.
Same module geometry as e23 (bbox of the V_AGN_reasonU points, 8% shrink, fg = max(RGB) > 4). Read-only on test images.
Writes e25_module_quantiles.npz: key, j, Q (n x len(QS)), FR (fraction of pixels with Y >= each threshold), px."""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
sys.path.insert(0, str(P)); sys.path.insert(0, str(HERE))
from pvdefect.experiment_budget import require_space
from b2_train_features import bbox_pts
TE = P / 'data/official/9_30_release/9_30_test_set'
W = np.array([0.299, 0.587, 0.114], np.float32)
QS = np.array([0, 1, 5, 10, 25, 50, 75, 90, 95, 97, 98, 99, 99.5, 99.7, 99.9, 100], float)
TH = np.array([180, 200, 215, 225, 235, 240, 245, 248, 250], float)

def pix(val, fg, pts, shrink=0.08):  # identical mask to b2_train_features.module_feats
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
    return v if len(v) >= 12 else None

if __name__ == '__main__':
    require_space(HERE, 10_000_000)
    d = np.load(HERE / 'e23_test_rules.npz'); key, J = d['key'], d['j']
    sub = json.load(open(HERE / 'V_AGN_reasonU_submission.json', encoding='utf-8'))
    Q = np.full((len(key), len(QS)), np.nan, np.float32); FR = np.full((len(key), len(TH)), np.nan, np.float32)
    px = np.zeros(len(key), np.int32)
    for k in np.unique(key):
        rgb = np.asarray(Image.open(TE / str(k)).convert('RGB')); fg = rgb.max(2) > 4; Y = rgb.astype(np.float32) @ W
        for i in np.where(key == k)[0]:
            v = pix(Y, fg, bbox_pts(sub[str(k)][int(J[i])]['points']))
            if v is None: continue
            Q[i] = np.percentile(v, QS); FR[i] = (v[:, None] >= TH[None]).mean(0); px[i] = len(v)
    np.savez_compressed(HERE / 'e25_module_quantiles.npz', key=key, j=J, QS=QS, TH=TH, Q=Q, FR=FR, px=px)
    print('modules', len(key), 'missing', int(np.isnan(Q[:, 0]).sum()))
