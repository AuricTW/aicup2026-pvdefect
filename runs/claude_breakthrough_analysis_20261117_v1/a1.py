import pathlib as _pl; PROJECT_ROOT = _pl.Path(__file__).resolve().parents[2].as_posix()  # package root
import json, collections, numpy as np
from PIL import Image
root = PROJECT_ROOT + ''
subs = {
    'baseline': root + '/runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json',
    'ac907': root + '/runs/hotspot_calibration_submission_20261031_v1/submission.json',
}
test = root + '/data/official/9_30_release/9_30_test_set/'
keys = [l.strip() for l in open(root + '/runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012/test_images.csv', encoding='utf-8') if l.startswith('test/')]
colmap = {}
for k in keys:
    if '/IR/' in k:
        a = np.asarray(Image.open(test + k).convert('RGB')).astype(np.int16)
        colmap[k] = (np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) > 2
json.dump({k: bool(v) for k, v in colmap.items()}, open('C:/Users/User/AppData/Local/Temp/claude/a1f06ed55759e96f/92fc60ca-8b2c-4a8c-86e2-f36a7e7572f9/scratchpad/ir_color_map.json', 'w'))
print('color IR', sum(colmap.values()), 'gray IR', len(colmap) - sum(colmap.values()))
for name, path in subs.items():
    s = json.load(open(path, encoding='utf-8'))
    c = collections.Counter(); imgs = collections.Counter(); per = collections.defaultdict(list)
    for k, v in s.items():
        mod = 'IR' if '/IR/' in k else 'EO'
        t = ('color' if colmap.get(k) else 'gray') if mod == 'IR' else 'EO'
        for o in v:
            c[(t, o['label'])] += 1
        n_anom = sum(o['label'] in ('hotspot', 'crack') for o in v)
        imgs[(t, 'images')] += 1
        if n_anom:
            imgs[(t, 'img_with_anom')] += 1
        per[t].append(n_anom)
    print('==', name)
    for k in sorted(c): print('  ', k, c[k])
    for k in sorted(imgs): print('  ', k, imgs[k])
    for t, arr in per.items():
        arr = np.array(arr); print('   anom/img', t, 'max', arr.max(), 'q90', np.quantile(arr, .9), 'mean', arr.mean().round(3))
