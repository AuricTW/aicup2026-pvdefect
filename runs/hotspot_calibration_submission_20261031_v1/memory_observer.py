"""Event-only memory snapshots; no background monitor or process changes."""
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path

def capture(root,event):
    import psutil
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['physical_total','physical_available','commit_limit','commit_available','virtual_total','virtual_available','extended']]
    status=Status();status.length=ctypes.sizeof(status)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    processes=[];errors=[]
    for process in psutil.process_iter(['pid','name']):
        try:
            info=process.memory_info()
            processes.append(dict(pid=process.pid,name=process.info['name'],private_bytes=info.private,rss=info.rss))
        except (psutil.Error,OSError) as error:errors.append(dict(pid=process.pid,error=type(error).__name__))
    processes.sort(key=lambda p:p['private_bytes'],reverse=True)
    record=dict(at=datetime.now().astimezone().isoformat(),event=event,worker_pid=os.getpid(),
        windows_commit_limit=status.commit_limit,windows_commit_available=status.commit_available,
        physical_available=status.physical_available,worker_private_bytes=psutil.Process().memory_info().private,
        top_private_processes=processes[:20],access_errors=errors,
        no_other_process_modified=True)
    with (Path(root)/'memory_events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
