"""Verify retained selected fit, without inventing an in-sample performance score."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hotspot_roi_adaptation_20261030_v1'))
from common import read,sha
done=read(HERE/'completed.json');protocol=read(HERE/'protocol.json');selection=read(HERE/'selection.json')
assert done['completed'] and done['finite_weights'] and done['frozen_prefix_unchanged']
assert done['retained_tensors_deserialized_bit_exact'] and done['fresh_model_reloaded_full_state_bit_exact']
assert done['fresh_model_training_pixel_prediction_parity_bit_exact']
assert sha(HERE/'model_reload_fixture.npz')==done['parity_fixture_sha256']
assert sha(HERE/'fixture_pixel_hashes.json')==done['fixture_pixel_hashes_sha256']
assert done['strict_prior_acceptance_passed']==selection['selected']['strict_acceptance_passed']
assert sha(done['retained_delta_path'])==done['retained_delta_sha256']
assert all(sha(p)==s for p,s in protocol['source_bindings'].items())
result=dict(passed=True,retained_delta_sha256=done['retained_delta_sha256'],context_mode=done['context_mode'],
    prediction_reload_parity=True,source_bindings_unchanged=True,exploratory_delivery=True,
    strict_prior_acceptance_passed=done['strict_prior_acceptance_passed'],
    no_target_accuracy_or_test_prediction_claimed=True,protocol_sha256=sha(HERE/'protocol.json'))
(HERE/'fullfit_verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
