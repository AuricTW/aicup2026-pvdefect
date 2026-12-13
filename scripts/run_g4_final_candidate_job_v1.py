"""Single dispatch, actual stage exits, owned loader cleanup and no automatic retries."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

PROJECT = Path.cwd().resolve()
ROOT = PROJECT / 'runs/leaderboard_20261008_g4_irROI_eoControl_v1'


def frozen_sources():
    plan = json.loads((ROOT / 'job_plan.json').read_text())
    assert hashlib.sha256((ROOT / 'protocol.json').read_bytes()).hexdigest() == plan['protocol_sha256']
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    for relative, expected in protocol['frozen_inputs_sha256'].items():
        with (PROJECT / relative).open('rb') as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(4 * 1024 ** 2), b''):
                h.update(block)
        assert h.hexdigest() == expected, relative
    assert protocol['known_memory_faults_resolved'] is False and protocol['memory_health_clearance'] is False
    assert protocol['formal_training_allowed'] is True and len(plan['stages']) == 2
    return plan


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def cleanup_children(stage, failed):
    bits = stage['name'].split('_')
    if not stage['name'].endswith('_train'):
        return []
    modality = bits[0]
    fold = int(next(v for v in bits if v.startswith('fold'))[4:])
    arm = bits[1]
    out = ROOT / arm / modality / f'fold_{fold}'
    setup = out / 'actual_loader_and_AMP_setup.json'
    if not setup.exists():
        return []
    records = []
    for child in json.loads(setup.read_text())['owned_loader_children']:
        proc = Path('/proc') / str(child['pid'])
        observed = dict(child)
        if not proc.exists():
            observed['already_exited'] = True
            records.append(observed)
            continue
        stat = (proc / 'stat').read_text().split(') ', 1)[1].split()
        if stat[19] != child['start_ticks'] or stat[0] == 'Z':
            observed.update(already_exited=True, PID_reused=(stat[19] != child['start_ticks']), zombie=(stat[0] == 'Z'))
            records.append(observed)
            continue
        argv = [v.decode(errors='replace') for v in (proc / 'cmdline').read_bytes().split(b'\0') if v]
        uid = (proc / 'status').read_text().split('Uid:', 1)[1].split()[0]
        identity = stat[19] == child['start_ticks'] and uid == '1000' and argv == child['argv']
        assert identity, 'Own loader identity drift; never kill unknown process'
        # Only our explicitly recorded training children, not another GPU client.
        os.kill(child['pid'], signal.SIGTERM)
        observed.update(normal_SIGTERM_sent=True, failed_stage=failed)
        records.append(observed)
    if any(x.get('normal_SIGTERM_sent') for x in records):
        time.sleep(5)
    for x in records:
        proc = Path('/proc') / str(x['pid'])
        if proc.exists():
            stat = (proc / 'stat').read_text().split(') ', 1)[1].split()
            x['own_same_identity_still_alive'] = stat[19] == x['start_ticks'] and stat[0] != 'Z'
            assert not x['own_same_identity_still_alive'], 'Own loader did not terminate; no force escalation'
    save(out / 'owned_loader_cleanup_after_stage.json', records)
    return records


def run():
    assert not (ROOT / 'job_status.json').exists()
    os.nice(19)
    plan = frozen_sources()
    record = dict(state='running', pid=os.getpid(), started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        stages=[], known_memory_faults_resolved=False, memory_health_clearance=False,
        human_authorized_training=True, driver_OS_exit_independently_captured=None)
    start = time.monotonic()
    save(ROOT / 'job_status.json', record)
    (ROOT / 'logs').mkdir()
    for stage in plan['stages']:
        log = ROOT / 'logs' / (stage['name'] + '.log')
        record['current_stage'] = stage['name']
        begin = time.monotonic()
        with log.open('xb') as f:
            child = subprocess.Popen(stage['argv'], cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT,
                                     env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            record.update(current_worker_PID=child.pid, current_worker_argv=stage['argv'])
            save(ROOT / 'job_status.json', record)
            code = child.wait()
        result = dict(name=stage['name'], argv=stage['argv'], actual_exit=code,
                      seconds=time.monotonic() - begin, log=str(log.relative_to(ROOT)))
        record['stages'].append(result)
        try:
            result['owned_loader_cleanup'] = cleanup_children(stage, code != 0)
        except BaseException:
            import traceback
            result['cleanup_failure'] = traceback.format_exc()
            code = code or 3
        if code:
            record.update(state='failed_hold_no_retry', elapsed_seconds=time.monotonic()-start)
            save(ROOT / 'job_status.json', record)
            raise SystemExit(code)
        save(ROOT / 'job_status.json', record)
        print('STAGE COMPLETE', stage['name'], code, round(result['seconds'], 2), flush=True)
    record.update(state='complete_pending_independent_verification', elapsed_seconds=time.monotonic()-start,
                  completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), current_stage=None)
    save(ROOT / 'job_status.json', record)
    print('ALL TWO FINAL FULL TRAIN STAGES FINISHED; INDEPENDENT VERIFICATION PENDING', flush=True)


def launch():
    assert not (ROOT / 'launch.json').exists() and not (ROOT / 'job_status.json').exists()
    frozen_sources()
    script = Path(__file__).resolve()
    with (ROOT / 'driver.log').open('xb') as log:
        child = subprocess.Popen([str(PROJECT / '.venv-round7/bin/python'), '-B', '-u', str(script), 'run'],
            cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    with (ROOT / 'launch.json').open('x', encoding='utf8') as f:
        json.dump(dict(at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), driver_PID=child.pid,
            driver_argv=child.args, memory_health_clearance=False, known_memory_faults_resolved=False,
            human_authorized_training=True, scheduler_used=False), f, indent=2)
    print(json.dumps(dict(driver_PID=child.pid, scheduler_used=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'launch'])
    args = parser.parse_args()
    globals()[args.action]()
