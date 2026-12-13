"""Immediate, conditional test inference and audited export, without a scheduler."""
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = 'C:/Users/User/AppData/Local/Programs/Python/Python312/python.exe'
VENV = 'D:/PVBase26_20261025_v1/.venv'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def status(stage, **kw):
    record = dict(stage=stage, pid=os.getpid(),
        at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scheduler_used=False, no_automatic_upload=True, CPU_only=True, **kw)
    (HERE / 'delivery_status.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


def phase(target, args, name, venv=VENV):
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               __PYVENV_LAUNCHER__=str(venv) + '/Scripts/python.exe',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    code = (f'import sys,runpy;from pathlib import Path;'
            f'assert Path(sys.prefix).resolve()==Path({str(venv)!r}).resolve();'
            f'sys.path.insert(0,{str(HERE)!r});'
            f'sys.argv={[str(target), *args]!r};'
            f'runpy.run_path({str(target)!r},run_name="__main__")')
    with (HERE / (name + '.log')).open('wb') as log:
        child = subprocess.Popen([BASE, '-u', '-c', code], env=env, cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        status(name, child_pid=child.pid)
        rc = child.wait()
    assert rc == 0, f'{name} exit={rc}; see {name}.log'


def main():
    assert not (HERE / 'delivery_status.json').exists()
    for split in ['fit', 'inner', 'outer']:
        result = json.loads((HERE / (split + '_result.json')).read_text(encoding='utf-8'))
        assert result['gate_passed'], split
        assert result['protocol_sha256'] == '22a24312e8cb96cfdcbee8d028f97c7735d17cc47fc612f5c48a8d74f6656277'
    receipt = dict(at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        no_scheduler=True, test_ground_truth=False,
        bindings={str(path): sha(path) for path in
            [Path(__file__), HERE/'mask_geometry.py', HERE/'assemble_review.py', HERE/'formal_protocol.json']})
    (HERE / 'test_delivery_source_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    try:
        reference = ROOT / 'runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json'
        phase(HERE/'mask_geometry.py', ['--split', 'test', '--reference', str(reference)], 'test_inference')
        phase(HERE/'assemble_review.py', [], 'assembly_and_verification', ROOT/'.venv-c10-text-Windows-v1')
        verified = json.loads((HERE/'delivery/strict_verification.json').read_text(encoding='utf-8'))
        assert verified['all_passed']
        status('completed', candidate=verified['candidate'],
               candidate_sha256=verified['candidate_sha256'],
               modified_hotspots=verified['modified_IR_hotspot_instances'])
    except BaseException as exc:
        status('failed', exception=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    with (HERE/'delivery_driver.log').open('w', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            main()
