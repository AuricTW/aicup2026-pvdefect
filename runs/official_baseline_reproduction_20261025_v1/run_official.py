"""Run the unmodified official all pipeline, using its supplied weights and defaults."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R = Path(__file__).resolve().parent
APP = Path('D:/PVBase26_20261025_v1/app')
PY = APP.parent/'.venv/Scripts/python.exe'


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def write_status(value):
    (R/'pipeline_status.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    assert json.loads((R/'environment_status.json').read_text(encoding='utf-8-sig'))['state'] == 'complete'
    assert json.loads((R/'gpu_preflight.json').read_text(encoding='utf-8'))['passed']
    protocol = json.loads((R/'protocol.json').read_text(encoding='utf-8'))
    assert not (APP/'outputs').exists(), 'Fresh official outputs directory required'
    for row in protocol['official_archive_members']:
        assert sha(APP/row['path']) == row['sha256'], row['path']
    for row in json.loads((R/'verified_dataset_manifest.json').read_text(encoding='utf-8'))['files']:
        assert sha(APP/'data'/row['path']) == row['sha256'], row['path']
    command = [str(PY), '-u', 'pipeline.py', 'all', '--reason-model', 'weights/qwen_reason']
    assert command == protocol['command']
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
               CUDA_VISIBLE_DEVICES=protocol['GPU_UUID'], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1')
    status = dict(state='running', started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  command=command, cwd=str(APP), wrapper_PID=os.getpid())
    start = time.monotonic()
    with (R/'official_pipeline.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT)
        status['pipeline_PID'] = child.pid
        write_status(status)
        print('START official baseline pipeline PID', child.pid, '; log', R/'official_pipeline.log', flush=True)
        rc = child.wait()
    status.update(returncode=rc, elapsed_seconds=time.monotonic()-start,
                  ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(), state='complete' if rc == 0 else 'failed')
    write_status(status)
    if rc:
        print('FAILED official pipeline; inspect log before any retry', flush=True)
        return rc
    assert (APP/'outputs/submission.json').exists()
    assert not (APP/'outputs/qwen_reason').exists(), 'Unexpected training output'
    log_text = (R/'official_pipeline.log').read_text(encoding='utf-8')
    assert '不重訓，略過' in log_text, 'Supplied reason-model skip not confirmed'
    print('COMPLETE official baseline pipeline, seconds', round(status['elapsed_seconds'], 1), flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        (R/'pipeline_wrapper_failure.json').write_text(json.dumps({'error': repr(e)}, indent=2), encoding='utf-8')
        raise
