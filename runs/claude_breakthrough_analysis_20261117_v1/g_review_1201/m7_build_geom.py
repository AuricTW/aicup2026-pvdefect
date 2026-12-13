"""12/01 M7: geometry drafts (labels, reasons, object order and counts identical to the base; only polygons move).
  dense : gray IR frames with >= 60 modules (Private only): m5.dsnap = canonical f31.snap + frame guard (old overlap <= 0.08)
          + object anti-merge guard (overlap growth <= 0.05). All objects of the frame.
  denseY: same, restricted to the dense frames whose module polygons are YOLO IR_all quads (the 37-frame list of #38,
          Z_q995K850_g40_yoloDense37_receipt.json). m5 TRAIN validation: snap on YOLO quads +0.019 (out-of-sample f0) .. +0.032,
          94% of frames positive; on PRB raw boxes -0.003 and PRBgeom +0.001 -> PRB-geometry dense frames are NOT snapped.
  eo    : EO frames: canonical f31.snap (thr 8, frac 0.25, grow 0.25; f31 guard IoU >= 0.75, area ratio 0.85-1.3).
          All polygons act as seeds, but only solar_panel polygons are replaced (crack polygons stay as in the base).
Usage: python -B m7_build_geom.py <dense|denseY|eo> <base_file> <out_name> [workers=12]
Receipt: sha256, checker exit, label-free sanity (black-inside / uncovered / overlap before-after, fg thr 8) and a per-object diff
[frame, index, label, IoU(old,new), area ratio] for every moved polygon."""
import json, sys, hashlib, subprocess, collections, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = HERE.parent; P = W.parents[1]; sys.path.insert(0, str(W)); sys.path.insert(0, str(HERE))
KIT = P / 'runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012'
TE = P / 'data/official/9_30_release/9_30_test_set'

def quad(a):
    return [[a[0][0], a[0][1]], [a[1][0], a[0][1]], [a[1][0], a[1][1]], [a[0][0], a[1][1]]] if len(a) == 2 else a
def stats(img, polys):
    fg = img.max(2) > 8; cnt = np.zeros(fg.shape, np.int16)
    for a in polys:
        a = np.round(np.asarray(a, float)).astype(np.int32); x0, y0 = np.maximum(a.min(0), 0); x1, y1 = np.minimum(a.max(0), [fg.shape[1] - 1, fg.shape[0] - 1])
        if x1 < x0 or y1 < y0: continue
        loc = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); cv2.fillPoly(loc, [a - [x0, y0]], 1); cnt[y0:y1 + 1, x0:x1 + 1] += loc
    cov = cnt > 0
    return np.array([float((cnt * ~fg).sum()), float(cnt.sum()), float((fg & ~cov).sum()), float(fg.sum()), float((cnt >= 2).sum()), float(cov.sum())])

def work(args):
    mode, k, objs = args
    from f31_snap import snap, _poly
    img = cv2.imread(str(TE / k)); old = [quad(o['points']) for o in objs]; info = {}
    if mode in ('dense', 'denseY'):
        from m5_dense_snap import dsnap
        new, ch, info = dsnap(img, old)
    else:
        new, ch = snap(img, old)
        new = [n if o['label'] == 'solar_panel' else q for o, q, n in zip(objs, old, new)]
    diff = []
    for i, (o, q, n) in enumerate(zip(objs, old, new)):
        if n != q:
            a, b = _poly(q), _poly(n); diff.append([k, i, o['label'], round(a.intersection(b).area / a.union(b).area, 4), round(b.area / a.area, 4)])
    return k, new, diff, stats(img, old).tolist(), stats(img, new).tolist(), info

if __name__ == '__main__':
    import multiprocessing as mp
    mode, base_name, out = sys.argv[1:4]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    bp = (W / base_name) if (W / base_name).exists() else (HERE / base_name)
    cur = json.load(open(bp, encoding='utf-8')); base_sha = hashlib.sha256(bp.read_bytes()).hexdigest()
    cat = {c['s']: c for c in json.load(open(W / 'f1_catalog.json', encoding='utf-8'))}
    y37 = json.load(open(W / 'Z_q995K850_g40_yoloDense37_receipt.json', encoding='utf-8'))['frames']; y37 = set(eval(y37) if isinstance(y37, str) else y37)
    def sel(k):
        s = Path(k).stem
        if mode == 'eo': return '/EO/' in k
        if mode == 'denseY' and k not in y37: return False
        return '/IR/' in k and not cat[s].get('pseudo') and cat[s].get('nI', 0) >= 60
    jobs = [(mode, k, cur[k]) for k in sorted(cur) if sel(k) and cur[k]]
    agg0 = np.zeros(6); agg1 = np.zeros(6); alld = []; skipped = []; reverted = 0
    with mp.Pool(NW) as pool:
        for k, new, diff, s0, s1, info in pool.imap_unordered(work, jobs, chunksize=2):
            for o, q, n in zip(cur[k], [quad(o['points']) for o in cur[k]], new):
                if n != q: o['points'] = n
            alld += diff; agg0 += s0; agg1 += s1
            if info.get('skipped'): skipped.append([k, round(info['frame_overlap'], 4)])
            reverted += info.get('reverted', 0)
    dst = HERE / f'DRAFT_{out}_submission.json'; json.dump(cur, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, allow_nan=False)
    chk = subprocess.run([sys.executable, '-B', str(KIT / 'make_submission.py'), '--check', str(dst), '--test-images', str(KIT / 'test_images.csv')],
                         capture_output=True, text=True, encoding='utf-8', env={'PYTHONUTF8': '1', 'SYSTEMROOT': r'C:\Windows'})
    f = lambda a: dict(black_inside=round(a[0] / a[1], 5), uncovered=round(a[2] / a[3], 5), overlap=round(a[4] / a[5], 5))
    alld.sort(); iou = np.array([d[3] for d in alld]) if alld else np.array([1.])
    r = dict(name=out, mode=mode, base=base_name, base_sha256=base_sha, frames=len(jobs), objects=sum(len(j[2]) for j in jobs), moved=len(alld),
             moved_by_label=dict(collections.Counter(d[2] for d in alld)), iou_old_new=dict(p1=float(np.percentile(iou, 1)), p10=float(np.percentile(iou, 10)), p50=float(np.median(iou)), min=float(iou.min())),
             sanity_before=f(agg0), sanity_after=f(agg1), frames_skipped_by_guard=sorted(skipped), objects_reverted_by_guard=reverted,
             candidate=str(dst), sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), checker_exit=chk.returncode, per_object_diff=alld)
    json.dump(r, open(HERE / f'DRAFT_{out}_receipt.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(json.dumps({k: v for k, v in r.items() if k != 'per_object_diff'}, ensure_ascii=False, indent=1))
    if chk.returncode: print(chk.stdout[-800:], chk.stderr[-800:])
