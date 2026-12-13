"""Resolve historical absolute input locations without rewriting frozen evidence."""
import json
from pathlib import Path

WORKSPACE=Path(__file__).resolve().parents[1]


def resolve_input(path):
    value=Path(path)
    registry=WORKSPACE/'configs/runtime_paths.json'
    if not registry.exists():return value
    data=json.loads(registry.read_text(encoding='utf-8'))
    for old,new in sorted(data['legacy_roots'].items(),key=lambda x:-len(x[0])):
        prefix=Path(old)
        if value.is_relative_to(prefix):return Path(new)/value.relative_to(prefix)
    return value
