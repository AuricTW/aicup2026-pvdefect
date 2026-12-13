"""Prepare bounded streaming export; no model or test-image inference."""
import ast
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
sys.path.insert(0,str(PROJECT))
from pvdefect.experiment_budget import reserve_experiment
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
with reserve_experiment(HERE,1000000):
    assert not (HERE/'input_bindings.json').exists()
    fit=RUNS/'hotspot_calibration_candidate_20261031_v1'
    for name in ['eo_context.py','input_contract.py','pipeline_model.py','memory_observer.py']:
        (HERE/name).write_bytes((fit/name).read_bytes())
    base=RUNS/'official_baseline_reproduction_20261025_v1'
    originals={r['path']:r['sha256'] for r in read(base/'verified_dataset_manifest.json')['files'] if r['path'].startswith('test/')}
    gray={r['name']:r['sha256'] for r in read(base/'official_intermediates/converted_IR_images_manifest.json')}
    assert len(originals)==1392 and len(gray)==696
    record=dict(original_test_images=originals,official_gray_files=gray,
        original_manifest_sha256=sha(base/'verified_dataset_manifest.json'),
        official_gray_manifest_sha256=sha(base/'official_intermediates/converted_IR_images_manifest.json'),
        fixed_submission_sha256='f923f03a28f1c1bc1cbd75588a853a695c9c486f03a8ff685235969066a4e1fe',
        no_test_inference_performed=True,maximum_new_bytes=20000000,
        storage='Streaming patches across frame boundaries, RAM-only EO features, no duplicate whole detector output or pixel cache',
        retired_cache_deletion_blocked_cache_retained=True)
    (HERE/'input_bindings.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
print('20MB streaming export sources and existing dataset hashes prepared; no test predictions.')
