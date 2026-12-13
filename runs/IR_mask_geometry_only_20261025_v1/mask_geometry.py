"""Frozen auxiliary masks, fixed proposal identity/classes/text; geometry only."""
import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=ROOT/'runs/hotspot_group_holdout_20261025_v1'
APP=Path('D:/PVBase26_20261025_v1/app')
WEIGHTS=ROOT/'runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt'
PARAMS=dict(min_iou=.25,min_polygon_area_ratio=.30,min_axis_ratio=.75,max_axis_ratio=1.25,max_normalized_center_shift=.15,
            auxiliary_conf=.30,auxiliary_nms_iou=.70,auxiliary_imgsz=960,max_det=300,shape_round_digits=1)
sys.path.insert(0,str(ROOT));sys.path.insert(0,'D:/PVGap26_20261025_v1/packages')
os.environ.update(CUDA_VISIBLE_DEVICES='-1',YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
private=Path('D:/PVMaskGeom26_20261025_v1/private_config')
(private/'Ultralytics').mkdir(parents=True,exist_ok=True)
os.environ['YOLO_CONFIG_DIR']=str(private)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(name,x):
    p=HERE/name;p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def commit():
    class M(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','commit_total','commit_available','virtual_total','virtual_available','extended']]
    m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.commit_available
def high_qos():
    k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
    k.SetProcessInformation.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_ulong]
    class S(ctypes.Structure):_fields_=[('version',ctypes.c_ulong),('control',ctypes.c_ulong),('state',ctypes.c_ulong)]
    s=S(1,1,0);assert k.SetProcessInformation(k.GetCurrentProcess(),4,ctypes.byref(s),ctypes.sizeof(s))

def refine(objects,pool):
    import numpy as np
    from pvdefect.official_contract_v1 import polygon
    primary=copy.deepcopy(objects);shape=copy.deepcopy(objects);choices=[]
    hot=[i for i,o in enumerate(objects) if o['label']=='hotspot']
    for i in hot:
        p=np.asarray(objects[i]['points'],float);lo=p.min(0);hi=p.max(0);size=hi-lo;center=(hi+lo)/2
        base=polygon(p)[0]
        for j,m in enumerate(pool):
            q=np.asarray(m['points'],float);ql=q.min(0);qh=q.max(0);qs=qh-ql
            if min(*size,*qs)<=0:continue
            ratios=qs/size;shift=float(np.linalg.norm(((ql+qh)/2-center)/size))
            if np.any(ratios<PARAMS['min_axis_ratio']) or np.any(ratios>PARAMS['max_axis_ratio']) or shift>PARAMS['max_normalized_center_shift']:continue
            poly=polygon(q)[0];inter=base.intersection(poly).area;union=base.union(poly).area;iou=inter/union if union else 0
            if iou<PARAMS['min_iou'] or poly.area/base.area<PARAMS['min_polygon_area_ratio']:continue
            choices.append((iou,i,j))
    used_p=set();used_m=set();audit=[]
    for iou,i,j in sorted(choices,key=lambda x:(-x[0],x[1],x[2])):
        if i in used_p or j in used_m:continue
        q=np.asarray(pool[j]['points'],float);b=np.asarray(objects[i]['points'],float)
        lo,hi=b.min(0),b.max(0);ql,qh=q.min(0),q.max(0)
        normalized=np.round((q-ql)/(qh-ql)*(hi-lo)+lo,PARAMS['shape_round_digits'])
        primary[i]['points']=pool[j]['points']
        _,status=polygon(normalized)
        if status=='unchanged' and len(np.unique(normalized,axis=0))>=3:
            shape[i]['points']=normalized.tolist()
            assert np.array_equal(normalized.min(0),lo) and np.array_equal(normalized.max(0),hi)
        used_p.add(i);used_m.add(j)
        audit.append(dict(pred_index=i,auxiliary_index=j,association_iou=float(iou),
            auxiliary_class_ignored=True,primary_geometry_changed=primary[i]['points']!=objects[i]['points'],
            diagnostic_shape_changed=shape[i]['points']!=objects[i]['points']))
    for before,a,b in zip(objects,primary,shape):
        if before['label']!='hotspot':assert before==a==b
        else:
            for value in [a,b]:assert {k:v for k,v in before.items() if k!='points'}=={k:v for k,v in value.items() if k!='points'}
    assert len(objects)==len(primary)==len(shape)
    return primary,shape,audit

def cohort(split,reference_path):
    import cv2,numpy as np,psutil,torch,ultralytics
    from ultralytics import YOLO
    from scripts.rebuild_content_roi_core_v2 import content_box,points_to_original
    from pvdefect.geometry import points_for_export
    from pvdefect.official_contract_v1 import frame,aggregate
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);high_qos()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    assert torch.__version__=='2.8.0+cpu' and not torch.cuda.is_available()
    assert ultralytics.__version__=='8.3.221'
    protocol=read(HERE/'formal_protocol.json')
    assert PARAMS==protocol['parameters']
    for p,s in protocol['source_bindings'].items():assert sha(p)==s,p
    assert sha(WEIGHTS)=='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f'
    if split=='outer':assert read(HERE/'inner_result.json')['gate_passed']
    if split=='test':assert read(HERE/'outer_result.json')['gate_passed']
    assert not (HERE/(split+'_refined_predictions.json')).exists()
    reference=read(reference_path)
    if split=='test':
        assert sha(reference_path)=='7abd049ad0d9a0295e025138e2c71a25431ebd889987f2b41fc80c92b4b8099a'
        reference={k:{'objects':v} for k,v in reference.items() if '/IR/' in k}
    metadata={r['key']:r for r in read(MAIN/'group_dataset_manifest.json')['records']}
    needed=sum(any(o['label']=='hotspot' for o in v['objects']) for v in reference.values())
    assert commit()>3*1024**3
    model=YOLO(str(WEIGHTS));assert model.model.model[-1].nc==2
    assert all(bool(torch.isfinite(p).all()) for p in model.model.parameters())
    output={};diagnostic={};pools={};audits=[];input_audit=[];before=[];after=[];shape_scores=[]
    start=time.time();done=0
    print('CPU MASK GEOMETRY START '+json.dumps(dict(split=split,images=len(reference),images_needing_auxiliary=needed)),flush=True)
    for key,value in reference.items():
        objects=value['objects'];pool=[];source_audit={}
        if any(o['label']=='hotspot' for o in objects):
            assert commit()>2*1024**3,'Stop auxiliary CPU job before primary host memory becomes scarce'
            if split=='test':
                path=APP/'data'/key;assert sha(path)==protocol['test_image_sha256'][key]
            else:
                path=Path(metadata[key]['image']);assert sha(path)==metadata[key]['image_sha256']
            pixels=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            h,w=pixels.shape[:2];spread=float((pixels.max(2).astype(np.int16)-pixels.min(2)).mean())
            if spread>2:
                gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY);gray=cv2.merge([gray,gray,gray])
                ok,buf=cv2.imencode('.jpg',gray,[cv2.IMWRITE_JPEG_QUALITY,100]);assert ok
                pixels=cv2.imdecode(buf,cv2.IMREAD_COLOR)
            crop=content_box(pixels);x0,y0,x1,y1=crop['box']
            result=model.predict(pixels[y0:y1,x0:x1].copy(),imgsz=960,batch=1,conf=.3,iou=.7,max_det=300,retina_masks=True,device='cpu',half=False,verbose=False)[0]
            assert torch.isfinite(result.boxes.data).all()
            rejected=0
            if result.masks is not None:
                assert torch.isfinite(result.masks.data).all() and len(result.masks.xy)==len(result.boxes)
                for i,xy in enumerate(result.masks.xy):
                    assert int(result.boxes.cls[i]) in [0,1]
                    try:points=points_for_export(points_to_original(xy,crop['box'],w,h),w,h)
                    except ValueError:rejected+=1;continue
                    pool.append(dict(points=points,confidence=float(result.boxes.conf[i])))
            else:assert not len(result.boxes)
            source_audit=dict(key=key,source_sha256=sha(path),gray_input_pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                fixed_BT601_JPEG100_applied=spread>2,crop=crop,rejected_invalid_auxiliary_masks=rejected)
            done+=1
            if done==1 or done%50==0:
                elapsed=time.time()-start
                progress=dict(split=split,completed=done,total=needed,elapsed_seconds=elapsed,
                    estimated_remaining_seconds=elapsed/done*(needed-done),available_commit_bytes=commit(),pid=os.getpid())
                save(split+'_progress.json',progress);print('CPU MASK GEOMETRY PROGRESS '+json.dumps(progress),flush=True)
        a,s,audit=refine(objects,pool)
        output[key]={'objects':a};diagnostic[key]={'objects':s};pools[key]=pool
        audits.extend(dict(key=key,**r) for r in audit)
        if source_audit:input_audit.append(source_audit)
        if split!='test':
            meta=metadata[key];assert sha(meta['label'])==meta['label_sha256']
            gt=[o for o in read(meta['label'])['shapes'] if o['label'] in ['crack','hotspot','solar_panel']]
            before.append(frame(objects,gt));after.append(frame(a,gt));shape_scores.append(frame(s,gt))
    save(split+'_refined_predictions.json',output);save(split+'_shape_predictions.json',diagnostic)
    save(split+'_aux_masks.json',pools);save(split+'_geometry_audit.json',audits);save(split+'_input_audit.json',input_audit)
    result=dict(split=split,reference_sha256=sha(reference_path),modified=sum(r['primary_geometry_changed'] for r in audits),
        diagnostic_shape_modified=sum(r['diagnostic_shape_changed'] for r in audits),objects_classes_confidences_and_text_unchanged=True,
        model_weights_unchanged=sha(WEIGHTS)==protocol['auxiliary_weights_sha256'],
        full_pipeline_group_independent=False,auxiliary_PV_exposure_not_excluded=True,
        elapsed_seconds=time.time()-start,protocol_sha256=sha(HERE/'formal_protocol.json'),test_candidate_generated=False)
    if split!='test':
        b,a,s=aggregate(before),aggregate(after),aggregate(shape_scores)
        gain=a['classes']['hotspot']['F1']-b['classes']['hotspot']['F1']
        pair_gain=a['classes']['hotspot']['hard_pairs_50']-b['classes']['hotspot']['hard_pairs_50']
        assert a['classes']['solar_panel']==b['classes']['solar_panel']
        result.update(control=b,primary=a,diagnostic_shape=s,hotspot_F1_gain=gain,IoU50_pair_gain=pair_gain)
        if split=='fit':passed=gain>=-.005
        else:passed=gain>=.01 and pair_gain>=0
        result['gate_passed']=passed
    save(split+'_result.json',result)
    print('CPU MASK GEOMETRY COMPLETE '+json.dumps({k:v for k,v in result.items() if k not in ['control','primary','diagnostic_shape']}),flush=True)

def freeze():
    assert not (HERE/'formal_protocol.json').exists()
    train=read(MAIN/'group_dataset_manifest.json')
    ledger=ROOT/'runs/baseline_gap_forensics_20261025_v1/per_image_agreement.json'
    references={split:str(MAIN/f'baseline_{split}_IR/predictions.json') for split in ['fit','inner']}
    sources=[Path(__file__),ROOT/'scripts/rebuild_content_roi_core_v2.py',ROOT/'pvdefect/geometry.py',
        ROOT/'pvdefect/official_contract_v1.py',MAIN/'group_dataset_manifest.json',ledger,APP/'tools/ir_gray.py',
        *[Path(p) for p in references.values()]]
    protocol=dict(question='Does a frozen auxiliary segmentation geometry improve fixed official hotspot instances?',
        parameters=PARAMS,primary='Replace matched IR hotspot geometry with frozen auxiliary mask; no other field changes',
        diagnostic_only='Same selected mask normalized to original proposal AABB; never selected as a fallback submission',
        preserved='EO, every class label, instance count/order, confidence, reason text and all non-hotspot geometry',
        auxiliary_weights=str(WEIGHTS),auxiliary_weights_sha256=sha(WEIGHTS),auxiliary_classes_ignored=True,
        auxiliary_PV_fitted=True,no_new_model_training=True,full_pipeline_group_independent=False,
        capture_exposure_caveat='Both supplied reference and historical auxiliary model have PV exposure; this is not a fresh whole-model capture holdout. Separate fresh sampling experiment remains unchanged.',
        image_input='Original grayscale train IR; exact official per-image BT.601 + JPEG quality100 for colored test IR; original gray copied',
        selection='One-to-one greedy max-IoU association using prediction geometry only; no GT selection or test annotations',
        gates=dict(fit_hotspot_drop_at_most=.005,inner_hotspot_gain_at_least=.01,outer_hotspot_gain_at_least=.01,
            inner_and_outer_IoU50_pairs_not_lower=True,solar_and_all_nonhotspot_content_strictly_identical=True),
        primary_masks_chosen_before_any_local_metric=True,no_parameter_search=True,
        failed_gate_stops_before_outer_or_test=True,official_score_claimed=False,no_automatic_upload=True,
        references=references,test_image_sha256={r['key']:r['image_sha256'] for r in read(ledger) if r['modality']=='IR'},
        outer_reference='CPU float32 unchanged official detector and decoder; primary and shape contrast on exactly the same reference predictions',
        no_external_service_or_image_upload=True,main_sampling_and_DINO_class_trials_not_combined=True,
        source_bindings={str(p):sha(p) for p in sources})
    assert protocol['auxiliary_weights_sha256']=='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f'
    save('formal_protocol.json',protocol)
    (HERE/'formal_protocol.sha256').write_text(sha(HERE/'formal_protocol.json')+'  formal_protocol.json\n')
    print('MASK GEOMETRY PROTOCOL FROZEN '+sha(HERE/'formal_protocol.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--split',choices=['fit','inner','outer','test']);p.add_argument('--reference')
    a=p.parse_args()
    if a.freeze:freeze()
    else:
        assert a.split
        if a.split=='inner':assert read(HERE/'fit_result.json')['gate_passed']
        path=a.reference or read(HERE/'formal_protocol.json')['references'][a.split]
        cohort(a.split,path)
