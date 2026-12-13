"""11/23: invert the 200 test pseudo-color IR frames to gray 'temperature' images with the e18 palette (luminance read-out,
arc parametrization = best official result), so a gray-trained IR model (IR_all, includes G02 dense scenes) can be applied.
Background (max RGB <= 4) stays 0. Writes pseudo_gray/test/IR/image/<name>.jpg (quality 95). No labels."""
import json, sys, numpy as np, cv2
from pathlib import Path
HERE = Path(__file__).resolve().parent; TE = HERE.parents[1] / 'data/official/9_30_release/9_30_test_set'
sys.path.insert(0, str(HERE))
from e23_param_family import PARAM, Yu, ui
W = np.array([0.114, 0.587, 0.299], np.float32)  # BGR weights
col = json.load(open(HERE / 'ir_color_map.json')); out = HERE / 'pseudo_gray/test/IR/image'; out.mkdir(parents=True, exist_ok=True)
n = 0
for k, c in col.items():
    if not c: continue
    bgr = cv2.imread(str(TE / k)); fg = bgr.max(2) > 4
    g = np.interp(bgr.astype(np.float32) @ W, Yu, PARAM['arc'][ui]) * 255; g[~fg] = 0
    cv2.imwrite(str(out / Path(k).name), np.clip(g, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
print('converted', n)
