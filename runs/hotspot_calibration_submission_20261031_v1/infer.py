"""Verified canonical streaming inference; no labels or manual test corrections."""
import copy
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
FIT=RUNS/'hotspot_calibration_candidate_20261031_v1'
CERT=RUNS/'hotspot_calibration_checkpoint_recovery_20261031_v1'
SOURCE=RUNS/'hotspot_roi_adaptation_20261030_v1'
BASELINE=RUNS/'IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json'
sys.path.insert(0,str(PROJECT))
from pvdefect.experiment_budget import require_space as disk_check
from pvdefect.runtime_paths import resolve_input
os.environ.update(YOLO_CONFIG_DIR=str(HERE/'private_config'),YOLO_AUTOINSTALL='false',MPLCONFIGDIR=str(HERE/'matplotlib'))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def commit():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','limit','free','virtual','virtual_free','extended']]
    value=S();value.length=ctypes.sizeof(value);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value));return value.free
def guard():
    assert commit()>750*1024**2,'Host commit hard floor'
    if commit()<4*1024**3:
        from memory_observer import capture
        capture(HERE,'inference_pause')
        while commit()<5*1024**3:
            assert commit()>750*1024**2;time.sleep(30)
    disk_check(HERE,2000000,runtime=True)

def main():
    import cv2
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    from transformers import AutoModel
    from pipeline_model import classifier,EO_features,StreamingPredictor
    from input_contract import original_crop,mask_functions
    from eo_context import full_state_hash
    assert not (HERE/'inference_protocol.json').exists()
    verified=read(CERT/'fullfit_verified.json');done=read(CERT/'completed.json')
    assert verified['passed'] and done['fresh_model_training_pixel_prediction_parity_bit_exact']
    assert sha(done['retained_delta_path'])==done['retained_delta_sha256']
    required=read(FIT/'protocol.json')['required_image_runtime']
    assert dict(cv2=cv2.__version__,numpy=np.__version__,Pillow=Image.__version__)==required
    assert torch.__version__=='2.11.0+cu128' and '4060' in torch.cuda.get_device_name()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    assert commit()>8*1024**3
    sys.path.insert(0,str(resolve_input('D:/PVGap26_20261025_v1/packages')))
    import ultralytics
    from ultralytics import YOLO,settings
    assert ultralytics.__version__=='8.3.221';settings.update({'sync':False})
    bindings=read(HERE/'input_bindings.json');assert sha(BASELINE)==bindings['fixed_submission_sha256']
    baseline=read(BASELINE);assert len(baseline)==1392 and sum(map(len,baseline.values()))==65186
    app=resolve_input('D:/PVBase26_20261025_v1/app');encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    paths=[Path(__file__),HERE/'mask_frontend.py',HERE/'pipeline_model.py',HERE/'eo_context.py',HERE/'input_contract.py',
        HERE/'input_bindings.json',HERE/'human_exploratory_authorization.json',HERE/'checkpoint_io.py',FIT/'protocol.json',CERT/'protocol.json',CERT/'completed.json',CERT/'fullfit_verified.json',
        FIT/'model_reload_fixture.npz',FIT/'fixture_pixel_hashes.json',Path(done['retained_delta_path']),BASELINE,
        SOURCE/'rows.json',SOURCE/'gpu_trial.py',RUNS/'hotspot_group_holdout_20261025_v1/group_dataset_manifest.json',
        RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz',
        RUNS/'IR_mask_geometry_only_20261025_v1/formal_protocol.json',RUNS/'IR_mask_geometry_only_20261025_v1/mask_geometry.py',
        RUNS/'hotspot_module_rectify_pilot_20261030_v1/extract.py',PROJECT/'scripts/rebuild_content_roi_core_v2.py',PROJECT/'pvdefect/geometry.py']
    protocol=dict(fit_mode=done['context_mode'],exploratory=True,strict_prior_acceptance_passed=done['strict_prior_acceptance_passed'],
        model_delta_sha256=done['retained_delta_sha256'],threshold=.95,
        image_runtime=required,torch=torch.__version__,torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,
        inference_batch_size=24,queues_across_frame_boundaries=True,
        pixel_and_EO_features_RAM_only=True,maximum_new_output_bytes=20000000,
        no_manual_test_labels_or_answers=True,old_EO_crack_and_hotspot_content_preserved=True,
        full_pipeline_blind_generalization_not_claimed=True,source_bindings={str(p):sha(p) for p in paths})
    save('inference_protocol.json',protocol)
    # Independent port check on training pixels; no accuracy metric or selection.
    model,scope,checkpoint=classifier(RUNS,encoder,Path(done['retained_delta_path']),done['final_full_state_sha256'],torch,np,Image,AutoModel)
    bare_prepare=scope['prepare_batch']
    rows=read(SOURCE/'rows.json');metadata={r['key']:r for r in read(RUNS/'hotspot_group_holdout_20261025_v1/group_dataset_manifest.json')['records']}
    training_keys=sorted({r['key'] for r in rows});training_lookup={key:i for i,key in enumerate(training_keys)}
    if checkpoint['context_mode']=='actual':
        train_features,eo_proof=EO_features(RUNS,encoder,training_keys,{k:v['image_sha256'] for k,v in metadata.items()},lambda k:resolve_input(metadata[k]['image']),torch,np,Image,AutoModel)
        assert eo_proof['features_sha256']=='14d20ffa13d4726da2757a8490947875de1a627ff979a30c45df4e56d142ba6a'
    else:train_features=np.zeros((1,1536),np.float32);eo_proof=dict(unused_constant_mode=True)
    fixture=np.load(FIT/'model_reload_fixture.npz');pixel_hashes=read(FIT/'fixture_pixel_hashes.json')
    records={}
    with gzip.open(RUNS/'hotspot_module_rectify_transfer_20261030_v1/module_transforms.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            item=json.loads(line);records[item['row_id']]=item
    functions=mask_functions();pixels=[];image_ids=[]
    for ri in fixture['indices']:
        row=rows[int(ri)];record=records[int(ri)];path=resolve_input(row['image']);assert sha(path)==row['image_sha256']
        with Image.open(path) as image:
            image=image.convert('L')
            if record['matched']:
                patch,transform=functions['rectify'](np.asarray(image).copy(),record['mask_points'],cv2,np,Image);assert transform==record['transform']
            else:patch=original_crop(image,row['points'],np,Image)
        assert hashlib.sha256(patch.tobytes()).hexdigest()==pixel_hashes[str(int(ri))]
        pixels.append(patch);image_ids.append(training_lookup[row['key']] if checkpoint['context_mode']=='actual' else 0)
    predictor=StreamingPredictor(model,scope,checkpoint,train_features);ported=[]
    for start in range(0,len(pixels),24):ported.extend(predictor.predict(np.stack(pixels[start:start+24]),image_ids[start:start+24]).tolist())
    assert np.array_equal(np.asarray(ported,np.float32),fixture['probabilities'])
    from mask_frontend import Frontend
    frontend=Frontend(PROJECT,cv2,np,torch,Image,YOLO)
    reference={}
    for split in ['fit','inner','outer']:reference.update(read(RUNS/f'IR_mask_geometry_only_20261025_v1/{split}_refined_predictions.json'))
    lookup={(row['key'],row['index']):i for i,row in enumerate(rows)};fresh_rows=0
    for name in ['train_0047.jpg','train_0121.jpg','train_0760.jpg']:
        key='train/IR/image/'+name;path=resolve_input(metadata[key]['image']);assert sha(path)==metadata[key]['image_sha256']
        patches,matching,notes=frontend.frame(path,reference[key]['objects'])
        for index,(patch,match) in enumerate(zip(patches,matching)):
            frozen=records[lookup[key,index]];assert match['matched']==frozen['matched']
            if match['matched']:assert match['mask_points']==frozen['mask_points'] and match['transform']==frozen['transform']
            fresh_rows+=1
    after_auxiliary=[]
    for start in range(0,len(pixels),24):after_auxiliary.extend(predictor.predict(np.stack(pixels[start:start+24]),image_ids[start:start+24]).tolist())
    assert np.array_equal(np.asarray(after_auxiliary,np.float32),fixture['probabilities'])
    save('preflight.json',dict(passed=True,fixture_prediction_parity_bit_exact=True,fixture_pixel_count=len(pixels),
        post_auxiliary_library_prediction_parity_bit_exact=True,fresh_mask_training_rows_reproduced=fresh_rows,generic_EO_feature_port=eo_proof,no_target_accuracy_metric=True,no_test_images_used=True))
    print('INFERENCE PORT PREFLIGHT PASS '+json.dumps(dict(fixture_pixels=len(pixels),fresh_mask_rows=fresh_rows)),flush=True)
    predictor.context.model=None;scope['prepare_batch']=bare_prepare
    del predictor,train_features,records,reference,pixels
    import gc
    gc.collect();torch.cuda.empty_cache()
    # Only after port checks, verify and infer the official unlabeled test inputs.
    keys=[k for k in baseline if '/IR/' in k];assert len(keys)==696
    for key,digest in bindings['original_test_images'].items():assert sha(app/'data'/key)==digest,key
    gray_root=app/'outputs/test_IR_gray'
    for name,digest in bindings['official_gray_files'].items():assert sha(gray_root/name)==digest,name
    if checkpoint['context_mode']=='actual':
        features,eo_test=EO_features(RUNS,encoder,keys,bindings['original_test_images'],lambda k:app/'data'/k,torch,np,Image,AutoModel)
    else:features=np.zeros((1,1536),np.float32);eo_test=dict(unused_constant_mode=True)
    save('test_EO_feature_receipt.json',eo_test)
    assert full_state_hash(model)==done['final_full_state_sha256']
    predictor=StreamingPredictor(model,scope,checkpoint,features)
    pending=[];changes=[];probabilities=[];frame_ids=[];object_ids=[];notes_all=[];started=time.time()
    def flush():
        if not pending:return
        array=np.stack([entry[3] for entry in pending]);ids=[entry[4] for entry in pending]
        values=predictor.predict(array,ids)
        for entry,value in zip(pending,values):
            key,index,fi,_,_,match=entry;probability=float(value)
            probabilities.append(probability);frame_ids.append(fi);object_ids.append(index)
            if baseline[key][index]['label']=='solar_panel' and probability>=.95:
                changes.append(dict(key=key,index=index,probability=probability,
                    points=copy.deepcopy(match['mask_points'] if match['matched'] else baseline[key][index]['points']),
                    matched_mask=match['matched']))
        pending.clear()
    for fi,key in enumerate(keys):
        guard();path=gray_root/Path(key).name
        patches,matching,notes=frontend.frame(path,baseline[key])
        notes_all.append(dict(key=key,**notes))
        for index,(patch,match) in enumerate(zip(patches,matching)):
            pending.append((key,index,fi,patch,fi if checkpoint['context_mode']=='actual' else 0,match))
            if len(pending)==24:flush()
        if fi==0 or (fi+1)%100==0:
            elapsed=time.time()-started;print('TEST STREAM '+json.dumps(dict(frames=fi+1,total=696,elapsed_seconds=elapsed,remaining_seconds=elapsed/(fi+1)*(695-fi))),flush=True)
    flush();assert len(probabilities)==27885
    assert full_state_hash(model)==done['final_full_state_sha256']
    payload=json.dumps(changes,ensure_ascii=False,separators=(',',':'))
    compressed=gzip.compress(payload.encode('utf-8'),compresslevel=6,mtime=0)
    assert len(compressed)<6000000,'Predicted-change artifact exceeds the reserved streaming export budget; no final file generated'
    guard();(HERE/'changes.json.gz').write_bytes(compressed)
    np.savez_compressed(HERE/'test_probabilities.npz',probabilities=np.asarray(probabilities,np.float32),frame_ids=np.asarray(frame_ids,np.int16),object_ids=np.asarray(object_ids,np.int16))
    save('test_frame_receipts.json',notes_all)
    assert all(sha(p)==s for p,s in protocol['source_bindings'].items())
    save('inference_completed.json',dict(completed=True,IR_frames=696,IR_objects=27885,new_hotspots=len(changes),
        changes_sha256=sha(HERE/'changes.json.gz'),changes_losslessly_gzip_compressed=True,probabilities_sha256=sha(HERE/'test_probabilities.npz'),
        input_images_all_SHA_verified=True,classifier_full_state_unchanged=True,no_test_labels_used=True,
        no_manual_changes=True,source_bindings_unchanged=True,elapsed_seconds=time.time()-started))
    print('TEST INFERENCE COMPLETE '+json.dumps(dict(new_hotspots=len(changes),IR_objects=27885)),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as error:
        save('inference_failure.json',dict(error=repr(error),traceback=traceback.format_exc()));raise
