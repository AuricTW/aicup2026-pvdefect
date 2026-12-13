"""Prepare selected fresh fit; selection still waits for the ongoing control."""
import ast
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from pvdefect.experiment_budget import reserve_experiment
assert not (HERE/'protocol.json').exists()
with reserve_experiment(HERE,500000):
    source=HERE.parent/'hotspot_eo_global_context_20261031_v1'
    for name in ['eo_context.py','eo_features.py','canonical_cache.py','rotation.py','source_rehearsal.py','source_rotation.py','rehearsal.py']:
        (HERE/name).write_bytes((source/name).read_bytes())
    (HERE/'memory_observer.py').write_bytes((HERE.parent/'hotspot_eo_global_context_recovery_20261031_v1/memory_observer.py').read_bytes())
    (HERE/'launch.py').write_bytes((source/'launch.py').read_bytes())
    (HERE/'input_contract.py').write_bytes((HERE.parent/'hotspot_canonical_candidate_fullfit_20261031_v1/input_contract.py').read_bytes())
    for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
print('Fresh-fit sources prepared; no selection, training or test inference launched.')
