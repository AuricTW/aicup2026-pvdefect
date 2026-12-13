"""Paths and auditable helpers; no changes to the official runtime."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = ROOT / 'runs/hotspot_group_holdout_20261025_v1'
GEOM = ROOT / 'runs/IR_mask_geometry_only_20261025_v1'
ENCODER = Path('D:/PVDino26_20261025_v1/encoder')
ENCODER_SHA = 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
VENV = 'D:/PVBase26_20261025_v1/.venv'
BASE = 'C:/Users/User/AppData/Local/Programs/Python/Python312/python.exe'
SCORER = str(ROOT / '.venv-c10-text-Windows-v1/Scripts/python.exe')
FOLDS = ['G04', 'G02', 'G03', 'G01']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name, data):
    path = HERE / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def commit():
    class M(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ['total', 'available', 'commit_total',
             'commit_available', 'virtual_total', 'virtual_available', 'extended']]
    m = M()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.commit_available


def check_bindings(protocol):
    for p, digest in protocol['source_bindings'].items():
        assert sha(p) == digest, p


def reference():
    result = {}
    for split in ['fit', 'inner', 'outer']:
        value = read(GEOM / (split + '_refined_predictions.json'))
        assert not set(result).intersection(value)
        result.update(value)
    assert len(result) == 1046
    return result
