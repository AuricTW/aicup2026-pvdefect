"""Fail closed before creating large experiment outputs or new drive-root trees."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys

WORKSPACE=Path(__file__).resolve().parents[1]
POLICY=WORKSPACE/'configs/storage_policy.json'


def check(destination: str | Path, planned_bytes: int, runtime: bool=False) -> dict:
    policy=json.loads(POLICY.read_text(encoding='utf-8'))
    target=Path(destination).resolve()
    root=WORKSPACE.resolve()
    if planned_bytes < 0:
        raise ValueError('planned_bytes must be nonnegative')
    if not target.is_relative_to(root):
        raise ValueError(f'New outputs must stay inside the project: {target}')
    relative=target.relative_to(root)
    if not relative.parts or relative.parts[0] not in policy['new_outputs']:
        raise ValueError('Destination must be under runs/, artifacts/, or _runtime/')
    existing=target
    while not existing.exists():existing=existing.parent
    disk=shutil.disk_usage(existing)
    reserve=int((policy['runtime_minimum_free_gib'] if runtime else policy['minimum_free_after_planned_writes_gib'])*1024**3)
    required=reserve+planned_bytes
    return dict(allowed=disk.free>=required,destination=str(target),planned_bytes=planned_bytes,
        free_bytes=disk.free,reserve_bytes=reserve,required_free_bytes=required,
        missing_bytes=max(0,required-disk.free),runtime=runtime,policy=str(POLICY))


def require_space(destination: str | Path, planned_bytes: int, runtime: bool=False) -> dict:
    result=check(destination,planned_bytes,runtime)
    if not result['allowed']:
        raise RuntimeError('Storage budget refused new writes: '+json.dumps(result))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--destination',required=True)
    parser.add_argument('--planned-gib',type=float,required=True)
    parser.add_argument('--runtime',action='store_true')
    args=parser.parse_args()
    try:result=check(args.destination,int(args.planned_gib*1024**3),args.runtime)
    except ValueError as exc:
        print(json.dumps(dict(allowed=False,error=str(exc)),ensure_ascii=False));return 2
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['allowed'] else 2


if __name__=='__main__':sys.exit(main())
