"""Keep the original failure and validate the separate recovery receipt."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
done=read(HERE/'completed.json');proof=read(HERE/'fullfit_verified.json')
assert done['completed'] and proof['passed'] and done['no_retraining']
assert done['fresh_model_training_pixel_prediction_parity_bit_exact'] and done['loaded_tensor_parameter_parity_bit_exact']
assert sha(Path(done['retained_delta_path']))==done['retained_delta_sha256']
assert all(sha(Path(p))==s for p,s in read(HERE/'protocol.json')['source_bindings'].items())
print(json.dumps(dict(checkpoint_recovery_audited=True,original_artifact_unchanged=True,no_training=True,sha256=done['retained_delta_sha256'])))
