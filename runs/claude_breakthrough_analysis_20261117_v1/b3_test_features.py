"""Unlabeled test IR module features using ac907 module boxes. Color images -> nearest Iron Red LUT index; gray -> raw value.
No labels; no model. Output features_test.npz."""
import json, sys, numpy as np
from pathlib import Path
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from b2_train_features import module_feats, inv_lut, P, require_space
TEST = P / 'data/official/9_30_release/9_30_test_set'
SUB = P / 'runs/hotspot_calibration_submission_20261031_v1/submission.json'
col = json.load(open(HERE / 'ir_color_map.json'))
require_space(HERE, 20_000_000)
sub = json.load(open(SUB, encoding='utf-8'))
keys, idxs, labs, feats, iscol = [], [], [], [], []
for k, objs in sub.items():
    if '/IR/' not in k: continue
    rgb = np.asarray(Image.open(TEST / k).convert('RGB'))
    fg = rgb.max(2) > 4
    val = inv_lut(rgb) if col[k] else rgb[..., 0]
    for i, o in enumerate(objs):
        pts = np.asarray(o['points'], float); bb = [pts.min(0).tolist(), pts.max(0).tolist()]
        f = module_feats(val, fg, bb, 0.08)
        if f is None: continue
        keys.append(k); idxs.append(i); labs.append(o['label']); feats.append(f); iscol.append(col[k])
np.savez_compressed(HERE / 'features_test.npz', key=np.array(keys), idx=np.array(idxs), label=np.array(labs), X=np.array(feats, np.float32), color=np.array(iscol))
print('modules', len(keys), 'color', int(np.sum(iscol)))
