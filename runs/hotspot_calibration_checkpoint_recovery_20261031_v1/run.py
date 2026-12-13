"""Verify the completed eight-epoch artifact without retraining or rewriting it."""
import ast
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
FIT=RUNS/'hotspot_calibration_candidate_20261031_v1';EXPORT=RUNS/'hotspot_calibration_submission_20261031_v1'
SOURCE=RUNS/'hotspot_roi_adaptation_20261030_v1'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(EXPORT))
sys.path.insert(0,str(HERE))
from pvdefect.runtime_paths import resolve_input
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(name,data):(HERE/name).write_text(json.dumps(data,indent=2),encoding='utf-8')

def main():
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel
    from checkpoint_io import load
    from pipeline_model import classifier,EO_features,StreamingPredictor
    from input_contract import original_crop,mask_functions
    from eo_context import hash_node,full_state_hash
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.__version__=='2.11.0+cu128' and '4060' in torch.cuda.get_device_name()
    assert dict(cv2=cv2.__version__,numpy=np.__version__,Pillow=Image.__version__)==read(FIT/'protocol.json')['required_image_runtime']
    assert not (HERE/'protocol.json').exists() and not (HERE/'completed.json').exists()
    original=read(FIT/'protocol.json');assert all(sha(p)==s for p,s in original['source_bindings'].items())
    observations=read(FIT/'fullfit_observations.json');assert len(observations)==8 and observations[-1]['epoch']==8
    assert all(math.isfinite(o['loss']) for o in observations)
    assert read(FIT/'launch_receipt.json')['training_exit_code']==1
    assert 'numpy._core.multiarray.scalar' in read(FIT/'failure.json')['error']
    path=FIT/'full_calibration_delta.pt'
    assert sha(path)=='99efa19cbf35e306cc47e6fe802e335e60dfee37c9f0178bdb892caf77c3c0d6'
    paths=[Path(__file__),HERE/'checkpoint_io.py',EXPORT/'pipeline_model.py',EXPORT/'eo_context.py',EXPORT/'input_contract.py',
        FIT/'protocol.json',FIT/'run.py',FIT/'failure.json',FIT/'launch_receipt.json',FIT/'fullfit_observations.json',
        FIT/'model_reload_fixture.npz',FIT/'fixture_pixel_hashes.json',FIT/'selection.json',path,
        SOURCE/'rows.json',SOURCE/'gpu_trial.py',RUNS/'hotspot_thermal_init_20261030_v1/run.py',
        RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz']
    save('protocol.json',dict(recovery='Only validate saved checkpoint with scoped NumPy string dtype support; original training failure and file retained',
        no_training=True,no_checkpoint_rewrite_or_copy=True,no_unrestricted_pickle=True,
        source_bindings={str(p):sha(p) for p in paths}))
    loaded=load(path,torch,np);started=time.time()
    encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    model,scope,checkpoint=classifier(RUNS,encoder,path,None,torch,np,Image,AutoModel)
    assert set(loaded['delta'])=={name for name,p in model.named_parameters() if p.requires_grad}
    for key,value in loaded['delta'].items():assert torch.equal(value,model.state_dict()[key].cpu()),key
    tree=ast.parse((SOURCE/'gpu_trial.py').read_text(encoding='utf-8'))
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='state_hash')
    namespace=dict(torch=torch,hashlib=hashlib);exec(compile(ast.fix_missing_locations(ast.Module(body=[hash_node(fn)],type_ignores=[])),str(__file__),'exec'),namespace)
    prefix=namespace['state_hash'](model,True)
    expected=read(RUNS/'hotspot_module_target_canonical_20261030_v1/G04_canonical_audit.json')['outside_factor_prefix_sha256']
    assert prefix==expected
    print('CHECKPOINT RESTRICTED LOAD PASS '+json.dumps(dict(epochs=8,tensors=len(loaded['delta']),frozen_prefix_unchanged=True)),flush=True)
    rows=read(SOURCE/'rows.json');metadata={r['key']:r for r in read(RUNS/'hotspot_group_holdout_20261025_v1/group_dataset_manifest.json')['records']}
    keys=sorted({r['key'] for r in rows});mapping={key:i for i,key in enumerate(keys)}
    features,EO_proof=EO_features(RUNS,encoder,keys,{k:r['image_sha256'] for k,r in metadata.items()},lambda k:resolve_input(metadata[k]['image']),torch,np,Image,AutoModel)
    assert EO_proof['features_sha256']=='14d20ffa13d4726da2757a8490947875de1a627ff979a30c45df4e56d142ba6a'
    assert np.array_equal(loaded['fit_EO_mean'].numpy(),features.mean(axis=0,dtype=np.float64).astype(np.float32))
    records={}
    with gzip.open(RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            record=json.loads(line);records[record['row_id']]=record
    fixture=np.load(FIT/'model_reload_fixture.npz');pixel_hashes=read(FIT/'fixture_pixel_hashes.json');functions=mask_functions()
    patches=[];image_ids=[]
    for index in fixture['indices']:
        row=rows[int(index)];record=records[int(index)];image_path=resolve_input(row['image']);assert sha(image_path)==row['image_sha256']
        with Image.open(image_path) as image:
            image=image.convert('L')
            if record['matched']:
                patch,transform=functions['rectify'](np.asarray(image).copy(),record['mask_points'],cv2,np,Image);assert transform==record['transform']
            else:patch=original_crop(image,row['points'],np,Image)
        assert hashlib.sha256(patch.tobytes()).hexdigest()==pixel_hashes[str(int(index))]
        patches.append(patch);image_ids.append(mapping[row['key']])
    predictor=StreamingPredictor(model,scope,checkpoint,features);probabilities=[]
    for start in range(0,len(patches),24):probabilities.extend(predictor.predict(np.stack(patches[start:start+24]),image_ids[start:start+24]).tolist())
    assert np.array_equal(np.asarray(probabilities,np.float32),fixture['probabilities'])
    assert sha(path)=='99efa19cbf35e306cc47e6fe802e335e60dfee37c9f0178bdb892caf77c3c0d6'
    assert all(sha(p)==s for p,s in read(HERE/'protocol.json')['source_bindings'].items())
    selection=read(FIT/'selection.json')['selected']
    report=dict(completed=True,context_mode=checkpoint['context_mode'],epochs=8,fit_groups=checkpoint['fit_groups'],
        original_trainer_failed_only_at_post_save_metadata_load=True,original_failure_preserved=True,no_retraining=True,
        retained_delta_path=str(path),retained_delta_sha256=sha(path),retained_delta_bytes=path.stat().st_size,
        loaded_tensor_parameter_parity_bit_exact=True,frozen_prefix_unchanged=True,outside_factor_prefix_sha256=prefix,
        final_full_state_sha256=full_state_hash(model),original_live_full_state_hash_not_persisted=True,
        fresh_model_training_pixel_prediction_parity_bit_exact=True,parity_fixture_indices=fixture['indices'].tolist(),
        parity_fixture_sha256=sha(FIT/'model_reload_fixture.npz'),fixture_pixel_hashes_sha256=sha(FIT/'fixture_pixel_hashes.json'),
        training_EO_feature_port_bit_exact=True,only_numpy_string_metadata_types_allowlisted=True,no_unrestricted_pickle=True,
        no_target_accuracy_measured=True,no_test_inference=True,no_submission_generated=True,
        strict_prior_acceptance_passed=selection['strict_acceptance_passed'],exploratory_delivery=True,
        source_bindings_unchanged=True,elapsed_seconds=time.time()-started)
    save('completed.json',report);save('fullfit_verified.json',dict(passed=True,retained_delta_sha256=sha(path),context_mode=checkpoint['context_mode'],
        source_bindings_unchanged=True,checkpoint_validation_recovered=True,prediction_reload_parity=True,original_failure_preserved=True))
    print('CHECKPOINT VERIFICATION RECOVERED '+json.dumps(dict(passed=True,fixture_rows=len(patches),retained_delta_sha256=sha(path))),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as error:save('failure.json',dict(error=repr(error),traceback=traceback.format_exc()));raise
