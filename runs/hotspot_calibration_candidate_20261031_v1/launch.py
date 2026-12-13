"""Immediate conditional global-EO context fits;40 MB reservation, no scheduler."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
BASE='C:/Users/User/AppData/Local/Programs/Python/Python312/python.exe'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(HERE.parent/'hotspot_roi_adaptation_20261030_v1'))
from independent_runtime import acquire,release
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import reserve_experiment,attach_worker,require_space


def save(name,value):
    p=HERE/name;tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)


def main():
    assert not (HERE/'launch_receipt.json').exists()
    started=time.time()
    with reserve_experiment(HERE,40000000) as reservation:
        kernel=acquire(HERE)
        receipt=dict(launcher_pid=os.getpid(),scheduler_used=False,reserved_bytes=40000000,
            reservation_id=reservation['id'])
        try:
            env=os.environ.copy();venv=resolve_input('D:/PVBase26_20261025_v1/.venv')
            env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
                __PYVENV_LAUNCHER__=str(venv/'Scripts/python.exe'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                MPLCONFIGDIR=str(HERE/'matplotlib'),WANDB_MODE='disabled')
            target=HERE/'run.py'
            code=(f'import sys,runpy;from pathlib import Path;assert Path(sys.prefix).resolve()==Path({str(venv)!r}).resolve();'
                  f'sys.path.insert(0,{str(HERE)!r});sys.argv=[{str(target)!r}];runpy.run_path({str(target)!r},run_name="__main__")')
            with (HERE/'driver.log').open('xb') as log:
                worker=subprocess.Popen([BASE,'-u','-c',code],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                attach_worker(reservation,worker.pid);receipt['worker_pid']=worker.pid
                save('launch_receipt.json',receipt);receipt['training_exit_code']=worker.wait()
            save('launch_receipt.json',receipt)
            assert receipt['training_exit_code']==0,'See driver.log/failure.json'
            env.pop('__PYVENV_LAUNCHER__',None)
            with (HERE/'scoring.log').open('xb') as log:
                scorer=subprocess.Popen([str(PROJECT/'.venv-c10-text-Windows-v1/Scripts/python.exe'),str(HERE/'score.py')],
                    cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                attach_worker(reservation,scorer.pid);receipt['scorer_pid']=scorer.pid
                save('launch_receipt.json',receipt);receipt['scoring_exit_code']=scorer.wait()
            assert receipt['scoring_exit_code']==0,'See scoring.log'
            receipt['new_directory_bytes']=sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())
            assert receipt['new_directory_bytes']<=40000000,'Output exceeded reserved estimate'
            receipt['final_quota']=require_space(HERE,0,runtime=True)
            receipt['completed']=True
        except BaseException as exc:
            receipt['failure']=dict(error=repr(exc),traceback=traceback.format_exc());raise
        finally:
            receipt['elapsed_seconds']=time.time()-started;save('launch_receipt.json',receipt)
            release(kernel,HERE)


if __name__=='__main__':main()
