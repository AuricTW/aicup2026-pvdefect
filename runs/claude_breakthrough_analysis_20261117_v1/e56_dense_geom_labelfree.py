"""11/24 P2 sanity (no labels on test): label-free geometry diagnostics for box vs current (geomQuad) shapes in dense gray IR
frames. Per frame: black_in = black pixels (<= 4, outside every annotation by construction of the dataset) inside the shapes /
shape area; overlap = pixels covered by >= 2 shapes / covered pixels; uncovered = non-black pixels covered by no shape /
non-black pixels (only inside the convex hull of all shapes). TRAIN >= 60-module frames (PRB boxes, e54) calibrate the
direction against the true TIoU result; TEST = the 71 gray-dense frames of #36 (current) vs the e55 candidate."""
import json, sys, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import geom_poly
from e53_dense_geom import prb, TR, P
TE = P / 'data/official/9_30_release/9_30_test_set'
def diag(img, shapes):
    im = cv2.imread(str(img)); fg = im.max(2) > 4; H, W = fg.shape; cnt = np.zeros((H, W), np.uint8)
    for pts in shapes:
        m = np.zeros((H, W), np.uint8); a = np.asarray(pts, float)
        if len(a) == 2: a = np.array([[a[0, 0], a[0, 1]], [a[1, 0], a[0, 1]], [a[1, 0], a[1, 1]], [a[0, 0], a[1, 1]]])
        cv2.fillPoly(m, [np.round(a).astype(np.int32)], 1); cnt += m
    cov = cnt > 0; hull = np.zeros((H, W), np.uint8)
    allp = np.concatenate([np.asarray(s, float).reshape(-1, 2) for s in shapes]).astype(np.int32); cv2.fillPoly(hull, [cv2.convexHull(allp)], 1); hull = hull > 0
    return np.array([(cnt * ~fg).sum() / max(cnt.sum(), 1), (cnt >= 2).sum() / max(cov.sum(), 1), (fg & hull & ~cov).sum() / max((fg & hull).sum(), 1)])
def main():
    rep = {}
    tr = []
    for s in open(HERE / 'e54_ge60_list.txt').read().split():
        L = json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8')); bx = prb(s, L['imageWidth'], L['imageHeight'])
        if not bx: continue
        img = TR / 'image' / f'{s}.jpg'; info = geom_poly.mask_info(img, 4)
        B = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in bx]; C = [geom_poly.convert(p, info)[0] for p in B]
        tr.append(np.concatenate([diag(img, B), diag(img, C)]))
    tr = np.array(tr); rep['train_box'] = tr[:, :3].mean(0).round(4).tolist(); rep['train_geom'] = tr[:, 3:].mean(0).round(4).tolist()
    col = json.load(open(HERE / 'ir_color_map.json')); cur = json.load(open(HERE / 'Z_q995K850_g40gate2_submission.json', encoding='utf-8'))
    new = json.load(open(HERE / 'Z_q995K850_g40_denseNoRot_submission.json', encoding='utf-8')); te = []
    for k, objs in cur.items():
        if '/IR/' not in k or col[k] or len(objs) < 60: continue
        te.append(np.concatenate([diag(TE / k, [o['points'] for o in new[k]]), diag(TE / k, [o['points'] for o in objs])]))
    te = np.array(te); rep['test_candidate_box'] = te[:, :3].mean(0).round(4).tolist(); rep['test_current_geom'] = te[:, 3:].mean(0).round(4).tolist()
    rep['cols'] = ['black_in', 'overlap', 'uncovered']; print(json.dumps(rep, indent=1)); json.dump(rep, open(HERE / 'e56_dense_geom_labelfree.json', 'w'), indent=1)

if __name__ == '__main__': main()
