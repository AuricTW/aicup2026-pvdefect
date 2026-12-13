"""Extract the DJI Iron Red palette (256 x 3, uint8) from the dji_thermal_cli 1.7.0 wheel on PyPI.

The palette is third-party data (license AGPL-3.0-only AND (MIT OR Apache-2.0 WITH LLVM-exception)), so it is not
shipped with this package. Download the wheel yourself:
  https://files.pythonhosted.org/packages/9f/80/e0a06e1f7adf0b562d94362c0e6e18953b03f138d0c4d9157dc6f91c4458/dji_thermal_cli-1.7.0-py3-none-any.whl
  (SHA-256 3659e9c0748d96a744765db6f968764a6a6422f8b9dd53895ae14752b733162c)
then run, from the package root:
  python tools/fetch_dji_ironred.py path/to/dji_thermal_cli-1.7.0-py3-none-any.whl
It writes _runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy (SHA-256 122c9188...). The palette builds the
synthetic pseudo-colour training images and the first pseudo-colour rule; the rule chain loads it when it imports
b2_train_features.py, so it must be present before repro/run_chain.py is run."""
import hashlib, io, sys, zipfile
from pathlib import Path
import numpy as np

WHEEL_SHA = '3659e9c0748d96a744765db6f968764a6a6422f8b9dd53895ae14752b733162c'
NPY_SHA = '122c91887cf48dfe7c75568d773877ea64b0e63a651971d3ad151de08aad2660'
ROOT = Path(__file__).resolve().parents[1]
whl = Path(sys.argv[1])
assert hashlib.sha256(whl.read_bytes()).hexdigest() == WHEEL_SHA, 'unexpected wheel'
z = np.load(io.BytesIO(zipfile.ZipFile(whl).read('dji_thermal_cli/tsdk/data/dji_tsdk_v18.npz')))
out = ROOT / '_runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy'
out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, z['iirp_palette_rgb_3'])   # DJI Iron Red = IIRP native palette table 3
print(out, 'SHA-256 ok:', hashlib.sha256(out.read_bytes()).hexdigest() == NPY_SHA)
