"""Immediate20MB export lease; sequential GPU inference/reasons and CPU checks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
BASE='C:/Users/User/AppData/Local/Programs/Python/Python312/python.exe'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(HERE.parent/'hotspot_roi_adaptation_20261030_v1'))
from independent_runtime import acquire,release
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import reserve_experiment,attach_worker,require_space
def save(value):
    (HERE/'launch_receipt.json').write_text(json.dumps(value,indent=2),encoding='utf-8')

def main():
    assert not (HERE/'launch_receipt.json').exists()
    proof=json.loads((HERE.parent/'hotspot_calibration_checkpoint_recovery_20261031_v1/fullfit_verified.json').read_text(encoding='utf-8'))
    assert proof['passed']
    with reserve_experiment(HERE,20000000) as reservation:
        kernel=acquire(HERE);started=time.time();receipt=dict(launcher_pid=os.getpid(),reservation_id=reservation['id'],reserved_bytes=20000000,scheduler_used=False)
        try:
            env=os.environ.copy();venv=resolve_input('D:/PVBase26_20261025_v1/.venv')
            env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
                __PYVENV_LAUNCHER__=str(venv/'Scripts/python.exe'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                MPLCONFIGDIR=str(HERE/'matplotlib'),YOLO_CONFIG_DIR=str(HERE/'private_config'),YOLO_AUTOINSTALL='false',WANDB_MODE='disabled')
            for stage in ['infer','reason_export']:
                target=HERE/(stage+'.py')
                code=f'import sys,runpy;from pathlib import Path;assert Path(sys.prefix).resolve()==Path({str(venv)!r}).resolve();sys.path.insert(0,{str(HERE)!r});sys.argv=[{str(target)!r}];runpy.run_path({str(target)!r},run_name="__main__")'
                with (HERE/(stage+'.log')).open('xb') as log:
                    worker=subprocess.Popen([BASE,'-B','-u','-c',code],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                    attach_worker(reservation,worker.pid);receipt[stage+'_pid']=worker.pid;save(receipt)
                    receipt[stage+'_exit_code']=worker.wait();save(receipt)
                assert receipt[stage+'_exit_code']==0,'See '+stage+'.log'
            env.pop('__PYVENV_LAUNCHER__',None)
            with (HERE/'validation.log').open('xb') as log:
                worker=subprocess.Popen([str(PROJECT/'.venv-c10-text-Windows-v1/Scripts/python.exe'),'-B',str(HERE/'validate.py')],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                attach_worker(reservation,worker.pid);receipt['validation_pid']=worker.pid;save(receipt)
                receipt['validation_exit_code']=worker.wait()
            assert receipt['validation_exit_code']==0,'See validation.log'
            receipt['new_directory_bytes']=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())
            assert receipt['new_directory_bytes']<=20000000
            receipt['final_quota']=require_space(HERE,0,runtime=True);receipt['completed']=True
        except BaseException as error:
            receipt['failure']=dict(error=repr(error),traceback=traceback.format_exc());raise
        finally:
            receipt['elapsed_seconds']=time.time()-started;save(receipt);release(kernel,HERE)

if __name__=='__main__':main()
