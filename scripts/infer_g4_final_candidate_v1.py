"""Frozen image-only test inference and unchanged train-only text retrieval.

No calibration, parameter search, manual test edits or external submission.
"""
import argparse, csv, importlib.util, json, os, time
from collections import Counter
from pathlib import Path
from scripts import rebuild_stable_content_roi_cv_v2 as cv
P=Path.cwd().resolve();R=P/'runs/leaderboard_20261008_g4_irROI_eoControl_v1'
DATA=P/'data/official/9_30_release/9_30_test_set'
BANK=P/'runs/round2_20260929/inference_bundle'
PREP=P/'runs/leaderboard_20261008_g4_preparation_v1'

def prerequisites():
    cv.ROOT=R
    p=cv.protocol();cv.preflight(p)
    reg=cv.read(PREP/'candidate_preregistration_v1.json')
    for q,s in reg['frozen_candidate_inputs_sha256'].items():assert cv.digest(P/q)==s,q
    job=cv.read(R/'job_status.json');assert len(job['stages'])==2 and all(x['actual_exit']==0 for x in job['stages'])
    assert cv.read(R/'Windows_final_training_independent_verification_v1.json')['all_checks_passed']
    return p,reg

def infer(mod):
    p,reg=prerequisites();out=R/'test_inference'/mod;assert not out.exists();out.mkdir(parents=True)
    private=out/'private_config/Ultralytics/settings.json';private.parent.mkdir(parents=True)
    private.write_bytes((R/'inputs/settings_seed_LF.json').read_bytes());os.environ['YOLO_CONFIG_DIR']=str(private.parent.parent)
    from PIL import Image
    import cv2,numpy as np,torch
    from ultralytics import YOLO
    from scripts.rebuild_content_roi_core_v2 import content_box,points_to_original
    from pvdefect.geometry import points_for_export
    torch.set_num_threads(8);cv2.setNumThreads(1)
    arm=p['candidate_arms'][mod];model_path=R/arm/mod/'fold_0/train/weights/last.pt'
    status=cv.read(R/arm/mod/'fold_0/training_status.json');assert cv.digest(model_path)==status['checkpoint_sha256']
    model=YOLO(str(model_path));assert model.model.model[-1].nc==2
    rows=[x for x in cv.read(P/reg['test_manifest']) if x['modality']==mod];assert len(rows)==696
    preds={};dimensions={};decisions=[];rejected=[];begin=time.monotonic();cfg=cv.read(P/'configs/round1.json')
    (out/'native_PNG').mkdir()
    for row in rows:
        key=row['filename'];src=DATA/key;assert cv.digest(src)==row['sha256']
        pixels=cv2.imread(str(src),cv2.IMREAD_COLOR);h,w=pixels.shape[:2];assert [w,h]==[row['width'],row['height']]
        crop=content_box(pixels) if arm=='roi' else dict(box=[0,0,w,h],original_size=[w,h],applied=False,reason='matched_native_full_image_PNG',native_pixels_added=False)
        x0,y0,x1,y1=crop['box'];native=pixels[y0:y1,x0:x1].copy();png=out/'native_PNG'/(src.stem+'.png')
        assert cv2.imwrite(str(png),native,[cv2.IMWRITE_PNG_COMPRESSION,3]);assert np.array_equal(cv2.imread(str(png)),native)
        result=model.predict(str(png),imgsz=cfg['modalities'][mod]['imgsz'],batch=1,conf=.01,iou=.7,max_det=300,retina_masks=True,verbose=False)[0]
        assert result.orig_shape==(y1-y0,x1-x0) and torch.isfinite(result.boxes.data).all().item()
        objects=[]
        if result.masks is not None:
            assert torch.isfinite(result.masks.data).all().item()
            assert len(result.masks.xy)==len(result.boxes)
            for i,xy in enumerate(result.masks.xy):
                cls=int(result.boxes.cls[i]);assert cls in [0,1];label=['solar_panel','hotspot' if mod=='IR' else 'crack'][cls]
                conf=float(result.boxes.conf[i])
                try:points=points_for_export(points_to_original(xy,crop['box'],w,h),w,h)
                except ValueError as e:
                    rejected.append(dict(key=key,index=i,confidence=conf,label=label,error=str(e)))
                    assert conf<p['submission_cuts'][mod][label], 'Invalid selected polygon; preserve rather than silently remove'
                    continue
                objects.append(dict(label=label,confidence=conf,points=points))
        else:assert not len(result.boxes),'Boxes without segmentation masks'
        preds[key]=objects;dimensions[key]=[w,h]
        decisions.append(dict(key=key,image_SHA=row['sha256'],PNG_SHA=cv.digest(png),native_pixel_SHA=__import__('hashlib').sha256(native.tobytes()).hexdigest(),native_shape=list(native.shape),**crop))
        if len(preds)==1 or len(preds)%100==0:print('FIXED TEST INFERENCE',mod,len(preds),round(time.monotonic()-begin,2),flush=True)
    helper=R/'resources/G2_loader_observation_v1.py';spec=importlib.util.spec_from_file_location('frozen_inference_observer',helper);ob=importlib.util.module_from_spec(spec);spec.loader.exec_module(ob)
    closure=ob.observe(out,p,'test_inference_completed');assert closure['all_native_mappings_match'] and closure['all_active_source_bindings_match']
    cv.dump(out/'predictions.json',dict(metadata=dict(modality=mod,arm=arm,weights_sha256=cv.digest(model_path),protocol_SHA=cv.digest(R/'protocol.json'),seconds=time.monotonic()-begin,fixed_policy=True,no_test_selection=True),predictions=preds,dimensions=dimensions))
    cv.dump(out/'native_image_only_decisions.json',decisions);cv.dump(out/'rejected_geometry.json',rejected)
    assert cv.read(private)==cv.read(R/'inputs/settings_seed_LF.json');prerequisites()

def extract():
    p,reg=prerequisites();bank=cv.read(BANK/'bundle.json');cfg=bank['config'];rows=[]
    for mod in ['EO','IR']:
        raw=cv.read(R/'test_inference'/mod/'predictions.json')
        for key,objects in raw['predictions'].items():
            for i,obj in enumerate(objects):
                if obj['label']!='solar_panel' and obj['confidence']>=p['submission_cuts'][mod][obj['label']]:rows.append(dict(key=key,index=i,points=obj['points'],modality=mod))
    out=R/'reasons';assert not out.exists();out.mkdir();cv.dump(out/'query.json',dict(rows=rows,config=cfg))
    import torch,numpy as np
    from functools import lru_cache
    from PIL import Image
    from torch.utils.data import DataLoader
    from transformers import AutoModel
    from scripts.extract_round2 import Crops
    class TestCrops(Crops):
        @lru_cache(maxsize=4)
        def image(self,key):
            with Image.open(DATA/key) as im:return im.convert('RGB')
    torch.set_num_threads(4);begin=time.monotonic()
    model=AutoModel.from_pretrained(cfg['encoder'],revision=cfg['encoder_revision'],local_files_only=True,use_safetensors=True).eval().cuda()
    width=model.config.hidden_size*2*len(cfg['crop_scales']);assert width==3072
    x=np.empty((len(rows),width),dtype=np.float16);pos=0
    loader=DataLoader(TestCrops(rows,cfg),batch_size=cfg['batch_size']//2,num_workers=cfg['workers'],pin_memory=True,shuffle=False)
    with torch.inference_mode():
        for batch in loader:
            n,v,c,h,w=batch.shape
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model(pixel_values=batch.reshape(n*v,c,h,w).cuda(non_blocking=True)).last_hidden_state
            cls=torch.nn.functional.normalize(y[:,0].float(),dim=-1);patch=torch.nn.functional.normalize(y[:,1:].float().mean(dim=1),dim=-1)
            z=torch.nn.functional.normalize(torch.cat([cls,patch],dim=1).reshape(n,-1),dim=-1)
            assert torch.isfinite(z).all().item();x[pos:pos+n]=z.cpu().numpy();pos+=n
    assert pos==len(rows) and np.isfinite(x).all()
    if pos:assert np.max(np.abs(np.linalg.norm(x.astype(np.float32),axis=1)-1))<.001
    np.save(out/'features.npy',x);cv.dump(out/'feature_manifest.json',dict(rows=pos,shape=list(x.shape),features_SHA=cv.digest(out/'features.npy'),query_SHA=cv.digest(out/'query.json'),seconds=time.monotonic()-begin,unchanged_train_selected_text_representation=True))
    print('FIXED TRAIN BANK TEXT QUERY FEATURES COMPLETE',pos,flush=True);prerequisites()

def export():
    p,reg=prerequisites();import numpy as np
    from scripts.text_round2 import diverse_neighbors
    from pvdefect.geometry import polygon_from_points
    from pvdefect.submission_io import compact_dump
    bank=cv.read(BANK/'bundle.json');features=np.load(BANK/'reason_features.npy').astype(np.float32)
    assert cv.digest(BANK/'reason_features.npy')==bank['reason_features_sha256']
    assert len(features)==len(bank['reason_bank'])==501
    # Verify every reason's exact annotation index against the frozen train whitelist.
    for item in bank['reason_bank']:
        mod,partition,kind,stem,index=item['id'].split(':');assert partition=='train' and kind=='gt' and stem in p['group_of_train_stem']
        ann=P/f'data/official/9_16_train_set/train/{mod}/label/{stem}.json';assert str(ann.relative_to(P)) in p['train_source_sha256']
        assert cv.digest(ann)==p['train_source_sha256'][str(ann.relative_to(P))]
        gt=cv.read(ann)['shapes'][int(index)];assert gt['label']==item['label'] and gt['reason']==item['reason']
    q=cv.read(R/'reasons/query.json');fm=cv.read(R/'reasons/feature_manifest.json');assert cv.digest(R/'reasons/features.npy')==fm['features_SHA']
    x=np.load(R/'reasons/features.npy').astype(np.float32);lookup={(r['key'],r['index']):i for i,r in enumerate(q['rows'])}
    with (P/reg['test_csv']).open(encoding='utf-8-sig') as f:keys=[r['filename'] for r in csv.DictReader(f)]
    submission={};trace=[];cuts=p['submission_cuts']
    for mod in ['EO','IR']:
        ids=[i for i,r in enumerate(bank['reason_bank']) if r['modality']==mod];bx=features[ids];br=[bank['reason_bank'][i] for i in ids]
        raw=cv.read(R/'test_inference'/mod/'predictions.json')
        for key,objects in raw['predictions'].items():
            selected=[];w,h=raw['dimensions'][key]
            for j,obj in enumerate(objects):
                if obj['confidence']<cuts[mod][obj['label']]:continue
                item=dict(label=obj['label'],points=obj['points']);polygon_from_points(item['points'],w,h)
                assert all(0<=xx<=w and 0<=yy<=h for xx,yy in item['points'])
                if item['label']!='solar_panel':
                    sim=bx@x[lookup[key,j]];near=diverse_neighbors(sim,br);method=bank['modalities'][mod]['reason_method']
                    if method=='T1_nearest':reason=br[near[0]]['reason']
                    else:
                        assert method=='T2_diverse5_vote';votes=Counter()
                        for i in near:votes[br[i]['reason']]+=float(np.exp(20*(sim[i]-sim[near[0]])))
                        reason=max(votes,key=votes.get)
                    assert isinstance(reason,str) and reason.strip() and len(reason)<=500;item['reason']=reason
                    trace.append(dict(key=key,raw_index=j,neighbor_ids=[br[i]['id'] for i in near],method=method,reason=reason))
                selected.append(item)
            submission[key]=selected
    assert set(submission)==set(keys) and len(keys)==1392
    final={key:submission[key] for key in keys};assert not (R/'submission.json').exists();compact_dump(R/'submission.json',final)
    checker=P/reg['official_checker'];assert cv.digest(checker)=='8c0083d6dac88a421689d7668df37f81138d157c13102c865a8d324707aea5a2'
    spec=importlib.util.spec_from_file_location('reviewed_official_checker',checker);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);errors=m.check(str(R/'submission.json'),keys);assert not errors,errors
    cv.dump(R/'reason_trace.json',trace);cv.dump(R/'candidate_review.json',dict(hypothesis=p['hypothesis'],candidate_research_only=True,complete_style_text_pipeline_qualified=False,dev_not_reopened=True,submission_SHA=cv.digest(R/'submission.json'),bytes=(R/'submission.json').stat().st_size,keys=1392,official_checker_errors=errors,objects_by_modality={mod:dict(Counter(o['label'] for k,v in final.items() if k.startswith('test/'+mod+'/') for o in v)) for mod in ['IR','EO']},reasons=len(trace),not_uploaded=True,quota_refresh_pending=True,official_score=None,known_memory_faults_resolved=False,memory_health_clearance=False))
    print('ONE DIAGNOSTIC CANDIDATE COMPLETE',cv.digest(R/'submission.json'),flush=True);prerequisites()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['infer','extract','export']);a.add_argument('--modality',choices=['IR','EO']);v=a.parse_args()
    infer(v.modality) if v.action=='infer' else globals()[v.action]()
