"""Fresh selected calibration fit for a transparently exploratory official test."""
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
SOURCE=RUNS/'hotspot_roi_adaptation_20261030_v1'
WARM=RUNS/'hotspot_thermal_init_20261030_v1'
CANONICAL=RUNS/'hotspot_module_target_canonical_20261030_v1'
INPUT_PROOF=RUNS/'hotspot_canonical_candidate_fullfit_20261031_v1/input_preflight/completed.json'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(SOURCE))
from common import read,sha,commit
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import require_space as check_space

def save(name,value):
    path=HERE/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(temp,path)

def require_space(destination,planned_bytes,runtime=False):
    assert commit()>750*1024**2,'Host commit hard floor'
    if commit()<4*1024**3:
        from memory_observer import capture
        capture(HERE,'pause_entry')
        while commit()<5*1024**3:
            assert commit()>750*1024**2,'Host commit hard floor during pause';time.sleep(30)
    return check_space(destination,planned_bytes,runtime)

def main():
    import cv2
    import numpy as np
    import psutil
    import torch
    from PIL import Image
    from transformers import AutoModel
    from eo_context import model_node,hash_node,optimizer_node,delta_node,full_state_hash,EOContext
    from memory_observer import capture
    assert not (HERE/'protocol.json').exists() and not (HERE/'full_calibration_delta.pt').exists()
    selection=read(HERE/'selection.json');chosen=selection['selected'];trial=Path(chosen['root'])
    assert selection['policy_sha256']==sha(HERE/'exploratory_delivery_plan.json')
    assert sha(trial/'result.json')==chosen['result_sha256'] and sha(trial/'independent_audit.json')==chosen['audit_sha256']
    quality=read(trial/'result.json');audit=read(trial/'independent_audit.json')
    assert audit['audit_passed'] and quality['all12_folds_completed'] and chosen['exploratory_eligible']
    assert all(v for k,v in quality['gates'].items() if k!='every_negative_capture_false_hotspots_not_increased')
    assert chosen['variant'] in ['actual','constant']
    input_proof=read(INPUT_PROOF)
    assert input_proof['passed']
    assert dict(cv2=cv2.__version__,numpy=np.__version__,Pillow=Image.__version__)==input_proof['required_inference_runtime']
    assert all(sha(p)==s for p,s in input_proof['source_bindings'].items())
    assert all(sha(p)==s for p,s in read(trial/'protocol.json')['source_bindings'].items())
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.__version__=='2.11.0+cu128' and torch.cuda.is_bf16_supported() and '4060' in torch.cuda.get_device_name()
    assert commit()>10*1024**3
    encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    paths=[Path(__file__),HERE/'launch.py',HERE/'score.py',HERE/'select.py',HERE/'selection.json',
        HERE/'exploratory_delivery_plan.json',INPUT_PROOF,trial/'protocol.json',trial/'result.json',trial/'independent_audit.json',
        SOURCE/'gpu_trial.py',SOURCE/'rows.json',SOURCE/'crops_uint8.npy',WARM/'run.py',WARM/'thermal_initializer.pt',
        WARM/'external_native_uint8.npy',WARM/'external_labels.npz',WARM/'external_capacity.json',
        CANONICAL/'G04_canonical_audit.json',CANONICAL/'G04_canonical_observations.json',
        RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz',
        RUNS/'hotspot_module_rectify_transfer_20261030_v1/RAM_cache_receipt.json',
        encoder/'model.safetensors',encoder/'config.json',PROJECT/'configs/project_quota.json',
        PROJECT/'configs/runtime_paths.json',PROJECT/'pvdefect/experiment_budget.py']
    paths += [HERE/name for name in ['eo_context.py','eo_features.py','canonical_cache.py','rehearsal.py','source_rehearsal.py','source_rotation.py','rotation.py','memory_observer.py']]
    protocol=dict(purpose='Fresh all12 fit for an exploratory official test; strict prior study qualification not rewritten',
        selected_context_mode=chosen['variant'],selected_trial=str(trial),strict_prior_acceptance_passed=chosen['strict_acceptance_passed'],
        prior_extra_negative_hotspots=chosen['new_negative_hotspots'],fixed_training=read(WARM/'protocol.json')['paired_target_fixed'],
        threshold=.95,epochs=8,draws_per_epoch=4096,source_rehearsal_weight=.25,fit_groups=[f'G{i:02}' for i in range(1,13)],
        target_sampler_seed=20261030,target_polarity_seed=20261031,target_rotation_seed=20261041,
        source_sampler_seed=20261042,source_polarity_seed=20261043,source_rotation_seed=20261045,
        source_initializer_only=True,no_target_checkpoint_resume=True,no_epoch_or_threshold_search=True,
        required_image_runtime=input_proof['required_inference_runtime'],
        retained_artifact='Last encoder block11,head,EO-context weights and fit EO mean; original frozen encoder reused',
        training_pixel_fixture_used_only_for_checkpoint_prediction_parity=True,no_target_in_sample_accuracy_measured=True,
        no_test_inference_in_this_fit=True,full_pipeline_blind_generalization_not_claimed=True,
        source_bindings={str(p):sha(p) for p in paths})
    save('protocol.json',protocol)
    tree=ast.parse((SOURCE/'gpu_trial.py').read_text(encoding='utf-8'))
    root=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    original_model=next(n for n in ast.walk(root) if isinstance(n,ast.ClassDef) and n.name=='Model')
    original_hash=next(n for n in ast.walk(root) if isinstance(n,ast.FunctionDef) and n.name=='state_hash')
    warm_root=next(n for n in ast.parse((WARM/'run.py').read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    helpers=[next(n for n in warm_root.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in ['build','optimizer','prepare_batch','train_epoch','predict','delta_of']]
    helpers=[optimizer_node(n) if n.name=='optimizer' else delta_node(n) if n.name=='delta_of' else n for n in helpers]
    scope=dict(np=np,torch=torch,AutoModel=AutoModel,ENCODER=encoder,hashlib=hashlib,random=random,Image=Image,
        HERE=HERE,require_space=require_space,mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None],std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model_node(original_model),hash_node(original_hash)]+helpers,type_ignores=[])),str(WARM/'run.py'),'exec'),scope)
    from rotation import install
    from source_rehearsal import SourceRotatedRehearsal
    from canonical_cache import build as build_cache
    from eo_features import build as build_EO_features
    bare=scope['prepare_batch'];rotator=install(scope)
    replay=SourceRotatedRehearsal(scope,bare,WARM)
    rows=read(SOURCE/'rows.json');EO_features,row_to_image=build_EO_features(scope,rows)
    assert read(HERE/'EO_feature_RAM_receipt.json')['feature_values_sha256']=='14d20ffa13d4726da2757a8490947875de1a627ff979a30c45df4e56d142ba6a'
    cache=build_cache(HERE)
    context=EOContext(scope,scope['prepare_batch'],EO_features,row_to_image)
    context.mode=chosen['variant'];context.fit_mean=EO_features[np.unique(row_to_image)].mean(axis=0,dtype=np.float64).astype(np.float32)
    scope['prepare_batch']=context.prepare
    y=np.asarray([r['target'] for r in rows],np.int64);groups=np.asarray([r['group'] for r in rows]);allowed=sorted(set(groups))
    assert allowed==protocol['fit_groups']
    pools={c:{g:np.flatnonzero((groups==g)&(y==c)) for g in allowed if np.any((groups==g)&(y==c))} for c in [0,1]}
    rng=np.random.default_rng(20261030);sequence=[]
    for epoch in range(8):
        ids=[]
        for _ in range(4096):
            label=int(rng.integers(2));names=sorted(pools[label]);g=names[int(rng.integers(len(names)))];pool=pools[label][g]
            ids.append(int(pool[int(rng.integers(len(pool)))]))
        sequence.append(np.asarray(ids,np.int64))
    save('fullfit_sampling.json',dict(sequence_sha256=hashlib.sha256(np.stack(sequence).tobytes()).hexdigest(),fit_groups=allowed,ignored_unmatched_rows=int((y<0).sum())))
    initializer=torch.load(WARM/'thermal_initializer.pt',map_location='cpu',weights_only=True)['delta']
    model=scope['build'](initializer);opt=scope['optimizer'](model);context.model=model
    state_hash=scope['state_hash'];initial=state_hash(model);prefix=state_hash(model,True)
    assert initial=='b4956171c8cf2d5918f323c4d37474d737034ae348d7b7ef44d76a88a89683e6'
    assert full_state_hash(model)=='1590ceb0222f7e9e88db79a37287e5bf932f6582df49d993b08408df3a338da1'
    capture(HERE,'fullfit_start');rotator.reset();replay.reset();aug=np.random.default_rng(20261031)
    controls=read(CANONICAL/'G04_canonical_observations.json');observations=[];flips=0;started=time.time()
    for epoch,ids in enumerate(sequence):
        assert (y[ids]>=0).all()
        loss,n,bits=replay.train_epoch(model,opt,cache,y,ids,aug,False);flips+=n
        obs=dict(epoch=epoch+1,loss=loss,inverted=n,polarity_bits_sha256=bits,source_rehearsal=replay.last_epoch,rotation_angles_sha256=rotator.digest.hexdigest(),elapsed_seconds=time.time()-started)
        assert bits==controls[epoch]['polarity_bits_sha256'] and obs['rotation_angles_sha256']==controls[epoch]['rotation_angles_sha256']
        for key in ['external_ids_sha256','external_draws','external_inverted','external_validation_rows_sampled']:
            assert obs['source_rehearsal'][key]==controls[epoch]['source_rehearsal'][key]
        observations.append(obs);save('fullfit_observations.json',observations);print('FULLFIT EPOCH '+json.dumps(obs),flush=True)
        if epoch==0:save('duration_estimate.json',dict(first_epoch_seconds=time.time()-started,remaining_seconds=(time.time()-started)*7+90))
    assert flips==16283 and replay.draws==32768 and rotator.draws==32768 and state_hash(model,True)==prefix
    save('source_retention.json',replay.capacity(model))
    # These training pixels verify serialization only; no labels or performance metric.
    with gzip.open(RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz','rt',encoding='utf-8') as stream:
        fallbacks=[item['row_id'] for item in map(json.loads,stream) if not item['matched']]
    fixture=np.asarray(sorted(set(np.concatenate([np.flatnonzero(groups==g)[:2] for g in allowed]).tolist()+fallbacks)),np.int64)
    before=scope['predict'](model,cache,fixture);full_before=full_state_hash(model)
    np.savez(HERE/'model_reload_fixture.npz',indices=fixture,probabilities=before)
    save('fixture_pixel_hashes.json',{str(int(i)):hashlib.sha256(cache[int(i)].tobytes()).hexdigest() for i in fixture})
    delta=scope['delta_of'](model);assert all(bool(torch.isfinite(v).all()) for v in delta.values())
    path=HERE/'full_calibration_delta.pt';require_space(HERE,30000000,True)
    torch.save(dict(delta=delta,fit_EO_mean=torch.from_numpy(context.fit_mean.copy()),context_mode=context.mode,epochs=8,fit_groups=allowed),path)
    loaded=torch.load(path,map_location='cpu',weights_only=True)
    assert set(loaded['delta'])==set(delta) and all(torch.equal(v,loaded['delta'][k]) for k,v in delta.items())
    reloaded=scope['build'](initializer);status=reloaded.load_state_dict(loaded['delta'],strict=False)
    assert not status.unexpected_keys and not any(k.startswith('head.') or k=='eo_context_weight' or 'encoder.layer.11.' in k for k in status.missing_keys)
    assert full_state_hash(reloaded)==full_before
    context.model=reloaded;after=scope['predict'](reloaded,cache,fixture)
    assert np.array_equal(before,after) and torch.equal(loaded['fit_EO_mean'],torch.from_numpy(context.fit_mean))
    assert all(sha(p)==s for p,s in protocol['source_bindings'].items())
    final=dict(completed=True,context_mode=context.mode,fit_groups=allowed,epochs=8,
        initial_shared_state_sha256=initial,final_full_state_sha256=full_before,outside_factor_prefix_sha256=prefix,
        frozen_prefix_unchanged=state_hash(reloaded,True)==prefix,finite_weights=all(bool(torch.isfinite(v).all()) for v in reloaded.parameters()),
        retained_delta_path=str(path),retained_delta_sha256=sha(path),retained_delta_bytes=path.stat().st_size,
        retained_tensors_deserialized_bit_exact=True,fresh_model_reloaded_full_state_bit_exact=True,
        fresh_model_training_pixel_prediction_parity_bit_exact=True,parity_fixture_indices=fixture.tolist(),
        parity_fixture_sha256=sha(HERE/'model_reload_fixture.npz'),fixture_pixel_hashes_sha256=sha(HERE/'fixture_pixel_hashes.json'),
        target_in_sample_accuracy_not_measured=True,no_test_inference=True,no_submission_generated=True,
        strict_prior_acceptance_passed=chosen['strict_acceptance_passed'],exploratory_delivery=True,
        source_bindings_unchanged=True,protocol_sha256=sha(HERE/'protocol.json'),elapsed_seconds=time.time()-started)
    assert final['finite_weights'] and final['frozen_prefix_unchanged'];save('completed.json',final)
    print('CALIBRATION FULLFIT COMPLETE '+json.dumps({k:final[k] for k in ['completed','context_mode','retained_delta_sha256','retained_delta_bytes']}),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
