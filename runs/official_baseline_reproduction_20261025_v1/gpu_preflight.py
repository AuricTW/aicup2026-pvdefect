"""Bounded local single-GPU integrity and real-forward smoke check; no training."""
import ctypes
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

R = Path(__file__).resolve().parent
APP = Path('D:/PVBase26_20261025_v1/app')
EXPECTED_GPU = 'GPU-5dacceef-1c74-d245-f3f5-1ef8d777f584'


class Mem(ctypes.Structure):
    _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
                ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
                ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                ('avail_extended', ctypes.c_ulonglong)]


class Power(ctypes.Structure):
    _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte), ('percent', ctypes.c_ubyte),
                ('reserved', ctypes.c_ubyte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]


def resources():
    m, p = Mem(), Power()
    m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return dict(available_RAM_bytes=m.avail_phys, available_commit_bytes=m.avail_page, mains=p.ac == 1)


def main():
    start = time.time()
    obs = resources()
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True).strip()
    rows = raw.splitlines()
    assert len(rows) == 1 and rows[0].split(',')[0].strip() == EXPECTED_GPU
    vals = [v.strip() for v in rows[0].split(',')]
    assert int(vals[3]) >= 6144 and int(vals[4]) <= 10, 'GPU busy or insufficient free VRAM'
    assert obs['mains'], 'Mains power required'
    assert obs['available_RAM_bytes'] >= 2*1024**3, 'Need 2 GiB available host RAM before imports'
    assert obs['available_commit_bytes'] >= 4*1024**3, 'Need 4 GiB free commit before imports'
    print('START bounded CPU-CUDA byte checks and official detector smoke', flush=True)
    import numpy as np
    import torch
    import torchvision
    import transformers
    assert torch.__version__ == '2.11.0+cu128'
    assert torchvision.__version__ == '0.26.0+cu128'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability(0) == (8, 9)
    transfers = []
    rng = np.random.default_rng(20261025)
    for j in range(8):
        a = rng.integers(0, 256, 16*1024*1024, dtype=np.uint8)
        expected = hashlib.sha256(a.tobytes()).hexdigest()
        t = torch.from_numpy(a)
        back = t.cuda().cpu().numpy()
        assert expected == hashlib.sha256(back.tobytes()).hexdigest(), 'CPU-CUDA byte mismatch'
        assert expected == hashlib.sha256(a.tobytes()).hexdigest(), 'CPU source changed'
        transfers.append(expected)
    v = torch.arange(65536, dtype=torch.int32)
    assert torch.equal(v*3+17, (v.cuda()*3+17).cpu())
    for typ in (torch.float32, torch.float16, torch.bfloat16):
        x = (torch.arange(4096, dtype=torch.float32) % 16).to(typ)
        assert torch.equal(x*1.25-0.5, (x.cuda()*1.25-0.5).cpu())
    del a, back, t, v, x
    torch.cuda.empty_cache()
    weights = APP/'prb/runs/train/pv/weights/best.pt'
    assert hashlib.file_digest(weights.open('rb'), 'sha256').hexdigest() == '5d714cefbd37fb8622945eb0833696a77713ee9d20e66cd533c51d22bcddd7b7'
    sys.path.insert(0, str(APP/'prb'))
    from models.experimental import attempt_load
    with torch.no_grad():
        model = attempt_load(str(weights), map_location=torch.device('cuda:0')).half().eval()
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        assert names == ['crack', 'hotspot', 'solar_panel']
        output = model(torch.zeros(1, 3, 1280, 1280, device='cuda', dtype=torch.float16))[0]
        assert bool(torch.isfinite(output).all())
        shape = list(output.shape)
    end = resources()
    assert end['available_RAM_bytes'] >= 768*1024**2, 'Host memory pressure during smoke'
    assert end['available_commit_bytes'] >= 2*1024**3, 'Commit pressure during smoke'
    result = dict(passed=True, at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  python=sys.version, platform=platform.platform(), GPU_query=raw,
                  torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__,
                  start_resources=obs, end_resources=end, transfer_block_bytes=16*1024*1024,
                  exact_transfer_checks=transfers, integer_and_exact_float_checks_passed=True,
                  detector_smoke_shape=shape, detector_finite=True,
                  peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                  elapsed_seconds=time.time()-start, full_hardware_health_clearance=False,
                  no_training=True, no_competition_predictions_saved=True)
    (R/'gpu_preflight.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('COMPLETE GPU preflight passed; finite official model forward', shape, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        (R/'gpu_preflight_failure.json').write_text(json.dumps(dict(error=repr(e), resources=resources()), indent=2), encoding='utf-8')
        raise
