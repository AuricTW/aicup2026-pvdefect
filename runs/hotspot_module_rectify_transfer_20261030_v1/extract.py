"""Full-capture no-fit source transfer with frozen raw/canonical/equal views."""
import ast
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
SOURCE=HERE.parent/'hotspot_roi_adaptation_20261030_v1';WARM=HERE.parent/'hotspot_thermal_init_20261030_v1'
GEOM=HERE.parent/'IR_mask_geometry_only_20261025_v1';PILOT=HERE.parent/'hotspot_module_rectify_pilot_20261030_v1'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(SOURCE))
from common import read,sha,MAIN,commit
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import require_space
os.environ.update(YOLO_CONFIG_DIR=str(HERE/'private_config'),YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')


def save(name,value):
    p=HERE/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)


def main():
    import numpy as np
    import torch
    import torchvision
    import cv2
    from PIL import Image
    from transformers import AutoModel
    assert torch.__version__=='2.11.0+cu128' and '4060' in torch.cuda.get_device_name() and commit()>10*1024**3
    torch.set_num_threads(2);cv2.setNumThreads(1);(HERE/'private_config').mkdir(exist_ok=True)
    sys.path.insert(0,str(resolve_input('D:/PVGap26_20261025_v1/packages')))
    import ultralytics
    from ultralytics import YOLO,settings
    settings.update({'sync':False})
    from scripts.rebuild_content_roi_core_v2 import content_box,points_to_original
    from pvdefect.geometry import points_for_export
    assert not (HERE/'protocol.json').exists()
    query=HERE.parent/'hotspot_latent_score_20261030_v1/query_frames.json'
    weights=PROJECT/'runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt'
    assert sha(weights)=='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f'
    frames=read(query);rows=read(SOURCE/'rows.json');lookup={(r['key'],r['index']):i for i,r in enumerate(rows)}
    assert len(frames)==1046 and len(rows)==26681 and len(lookup)==len(rows)
    original=np.load(SOURCE/'crops_uint8.npy',mmap_mode='r');canonical=np.empty_like(original);filled=np.zeros(len(rows),bool);matched=np.zeros(len(rows),bool)
    # Extract pure functions only: never import the legacy script with D-root side effects.
    gtree=ast.parse((GEOM/'mask_geometry.py').read_text(encoding='utf-8'));refine=next(n for n in gtree.body if isinstance(n,ast.FunctionDef) and n.name=='refine')
    ptree=ast.parse((PILOT/'extract.py').read_text(encoding='utf-8'));rectify=next(n for n in ptree.body if isinstance(n,ast.FunctionDef) and n.name=='rectify')
    params=read(GEOM/'formal_protocol.json')['parameters'];functions=dict(copy=copy,PARAMS=params)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[refine,rectify],type_ignores=[])),str(PILOT/'extract.py'),'exec'),functions)
    encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    paths=[Path(__file__),HERE/'prepare.py',HERE/'launch.py',HERE/'score.py',HERE/'preregistered_plan.json',query,
        SOURCE/'rows.json',SOURCE/'crops_uint8.npy',SOURCE/'common.py',SOURCE/'gpu_trial.py',WARM/'run.py',WARM/'protocol.json',WARM/'thermal_initializer.pt',WARM/'data_receipt.json',
        GEOM/'mask_geometry.py',GEOM/'formal_protocol.json',PILOT/'extract.py',PILOT/'completed.json',PILOT/'known_training_misses_raw_vs_upright.png',
        encoder/'model.safetensors',encoder/'config.json',weights,MAIN/'group_dataset_manifest.json',
        PROJECT/'scripts/rebuild_content_roi_core_v2.py',PROJECT/'pvdefect/geometry.py',PROJECT/'pvdefect/experiment_budget.py',PROJECT/'pvdefect/official_contract_v1.py']
    paths += [GEOM/f'{s}_refined_predictions.json' for s in ['fit','inner','outer']]
    paths += [HERE.parent/'hotspot_source_rotation_20261030_v1/result.json']
    plan=read(HERE/'preregistered_plan.json');plan.update(source_bindings={str(p):sha(p) for p in paths},
        model_versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,cv2=cv2.__version__))
    save('protocol.json',plan);started=time.time();segmenter=YOLO(str(weights));assert segmenter.model.model[-1].nc==2
    frame_seconds=[]
    with gzip.open(HERE/'module_transforms.jsonl.gz','wt',encoding='utf-8',compresslevel=6) as archive:
        for fi,frame in enumerate(frames):
            require_space(HERE,1000000,True);assert commit()>5*1024**3;t=time.time()
            path=resolve_input(frame['image']);assert sha(path)==frame['image_sha256']
            pixels=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR);assert pixels is not None
            cpu=torch.from_numpy(pixels.copy());assert torch.equal(cpu,cpu.to('cuda').cpu())
            crop=content_box(pixels);x0,y0,x1,y1=crop['box'];h,w=pixels.shape[:2]
            result=segmenter.predict(pixels[y0:y1,x0:x1].copy(),imgsz=960,batch=1,conf=.3,iou=.7,max_det=300,retina_masks=True,device=0,half=False,verbose=False,save=False)[0]
            pool=[]
            if result.masks is not None:
                for i,xy in enumerate(result.masks.xy):
                    try:points=points_for_export(points_to_original(xy,crop['box'],w,h),w,h)
                    except ValueError:continue
                    pool.append(dict(points=points,confidence=float(result.boxes.conf[i])))
            dummy=copy.deepcopy(frame['objects'])
            for obj in dummy:obj['label']='hotspot'
            _,_,associations=functions['refine'](dummy,pool);matches={a['pred_index']:a['auxiliary_index'] for a in associations}
            with Image.open(path) as image:gray=np.asarray(image.convert('L')).copy()
            for index,obj in enumerate(frame['objects']):
                row_id=lookup[frame['key'],index];assert not filled[row_id]
                record=dict(row_id=row_id,key=frame['key'],index=index,matched=index in matches)
                if index in matches:
                    mask=pool[matches[index]]['points'];canonical[row_id],transform=functions['rectify'](gray,mask,cv2,np,Image)
                    record.update(mask_points=mask,transform=transform);matched[row_id]=True
                else:canonical[row_id]=original[row_id]
                filled[row_id]=True;archive.write(json.dumps(record,separators=(',',':'))+'\n')
            torch.cuda.synchronize();frame_seconds.append(time.time()-t)
            if fi==7:
                estimate=float(np.mean(frame_seconds[2:]))*len(frames)*1.5+420;assert estimate<3600
                save('gpu_pilot.json',dict(passed=True,estimated_remaining_seconds=estimate,frame_seconds=frame_seconds,
                    raw_transfers_exact=8,no_model_training=True,maximum_RAM_canonical_bytes=canonical.nbytes))
                print('MODULE TRANSFER PILOT '+json.dumps(read(HERE/'gpu_pilot.json')),flush=True)
            if (fi+1)%100==0:print('MODULE CACHE '+json.dumps(dict(frames=fi+1,total=len(frames),matched=int(matched.sum()),elapsed_seconds=time.time()-started)),flush=True)
    assert filled.all()
    pilot=read(PILOT/'completed.json');montage=Image.open(PILOT/'known_training_misses_raw_vs_upright.png')
    for col,record in enumerate(pilot['known_training_cases']):
        expected=np.asarray(montage.crop((col*256+16,300,col*256+240,524)).convert('L'))
        assert np.array_equal(canonical[record['row_id']],expected),'Full canonical crop differs from the frozen pilot'
    save('RAM_cache_receipt.json',dict(rows=len(rows),bytes=canonical.nbytes,raw_pixels_sha256=hashlib.sha256(memoryview(canonical).cast('B')).hexdigest(),
        matched=int(matched.sum()),fallback=int((~matched).sum()),all_source_images_SHA_and_raw_transfers_verified=1046,
        known_pilot_crops_bit_exact=3,disk_crop_cache_written=False,transform_archive_sha256=sha(HERE/'module_transforms.jsonl.gz')))
    del segmenter,result;import gc;gc.collect();torch.cuda.empty_cache()
    source_tree=ast.parse((SOURCE/'gpu_trial.py').read_text(encoding='utf-8'));model_node=next(n for n in ast.walk(source_tree) if isinstance(n,ast.ClassDef) and n.name=='Model')
    helper_tree=ast.parse((WARM/'run.py').read_text(encoding='utf-8'));root=next(n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    helpers=[next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in ['build','prepare_batch','predict']]
    scope=dict(torch=torch,np=np,AutoModel=AutoModel,ENCODER=encoder,random=random,Image=Image,
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None],std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model_node]+helpers,type_ignores=[])),str(WARM/'run.py'),'exec'),scope)
    original_prepare=scope['prepare_batch']
    def checked_prepare(array,ids,rng=None,resize=False,parity=False):return original_prepare(array,ids,rng,resize,True)
    scope['prepare_batch']=checked_prepare
    model=scope['build'](torch.load(WARM/'thermal_initializer.pt',map_location='cpu',weights_only=True)['delta']);ids=np.arange(len(rows))
    p_raw=scope['predict'](model,original,ids);print('SOURCE RAW INFERENCE COMPLETE',flush=True)
    p_canonical=scope['predict'](model,canonical,ids);print('SOURCE CANONICAL INFERENCE COMPLETE',flush=True)
    p_mean=(p_raw.astype(np.float64)+p_canonical.astype(np.float64))/2
    np.savez(HERE/'oof.npz',indices=ids,raw=p_raw,canonical=p_canonical,equal_mean=p_mean,matched_mask=matched)
    for p,digest in plan['source_bindings'].items():assert sha(p)==digest,p
    save('completed.json',dict(completed=True,no_target_fits=True,no_new_training=True,no_test_inference=True,no_submission_generated=True,
        source_bindings_unchanged=True,all_DINO_inference_raw_transfers_checked=True,oof_sha256=sha(HERE/'oof.npz'),
        protocol_sha256=sha(HERE/'protocol.json'),elapsed_seconds=time.time()-started))
    print('MODULE TRANSFER COMPLETE '+json.dumps(read(HERE/'completed.json')),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
