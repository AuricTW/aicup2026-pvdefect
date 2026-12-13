"""One running experiment, no scheduler; tolerate terminal/app disconnection."""
import ctypes
import datetime
import json
import os
from pathlib import Path

def acquire(here):
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.IsProcessInJob.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)]
    inside=ctypes.c_int()
    assert kernel.IsProcessInJob(kernel.GetCurrentProcess(),None,ctypes.byref(inside))
    flags=0
    if inside.value:
        buf=ctypes.create_string_buffer(144)
        returned=ctypes.c_ulong()
        assert kernel.QueryInformationJobObject(None,9,buf,144,ctypes.byref(returned))
        flags=ctypes.c_uint32.from_buffer(buf,16).value
    assert not flags&0x2000,'Refuse kill-on-close execution job'
    kernel.SetThreadExecutionState.argtypes=[ctypes.c_uint32]
    kernel.SetThreadExecutionState.restype=ctypes.c_uint32
    assert kernel.SetThreadExecutionState(0x80000001)
    Path(here,'independent_runtime.json').write_text(json.dumps(dict(pid=os.getpid(),
        job_limit_flags=flags,kill_on_job_close=False,temporary_awake_request=True,
        scheduler_used=False,at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2),encoding='utf-8')
    return kernel

def release(kernel,here):
    assert kernel.SetThreadExecutionState(0x80000000)
    Path(here,'power_request_released.json').write_text(json.dumps(dict(released=True,
        at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())),encoding='utf-8')
