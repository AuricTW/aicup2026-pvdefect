"""No-fit feasibility: class-agnostic frozen masks -> upright module features."""
import ast
import copy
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
GEOM=HERE.parent/'IR_mask_geometry_only_20261025_v1'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(SOURCE))
from common import read,sha,commit
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import require_space
os.environ.update(YOLO_CONFIG_DIR=str(HERE/'private_config'),YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')


def save(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def rectify(gray,points,cv2,np,Image):
    q=np.asarray(points,np.float32);rect=cv2.minAreaRect(q);box=cv2.boxPoints(rect)
    center=box.mean(0);angle=np.arctan2(box[:,1]-center[1],box[:,0]-center[0]);box=box[np.argsort(angle)]
    w=float(np.linalg.norm(box[1]-box[0]));h=float(np.linalg.norm(box[2]-box[1]))
    if w>h:box=np.roll(box,-1,axis=0);w,h=h,w
    width,height=max(2,int(round(w))),max(2,int(round(h)))
    assert width<=gray.shape[1]*2 and height<=max(gray.shape)*2
    mask=np.zeros_like(gray,np.uint8);cv2.fillPoly(mask,[np.round(q).astype(np.int32)],1)
    pixels=np.where(mask,gray,124).astype(np.uint8)
    dest=np.asarray([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)
    transform=cv2.getPerspectiveTransform(box.astype(np.float32),dest)
    cut=cv2.warpPerspective(pixels,transform,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=124)
    assert cut.shape==(height,width) and height>=width
    image=Image.fromarray(cut);canvas=Image.new('L',(height,height),124);canvas.paste(image,((height-width)//2,0))
    result=np.asarray(canvas.resize((224,224),Image.Resampling.BICUBIC)).copy()
    return result,dict(source_quad=box.tolist(),rectified_width=width,rectified_height=height,matrix=transform.tolist())


def main():
    import numpy as np
    import torch
    import torchvision
    import cv2
    from PIL import Image,ImageDraw
    from transformers import AutoModel
    assert torch.__version__=='2.11.0+cu128' and '4060' in torch.cuda.get_device_name() and commit()>8*1024**3
    torch.set_num_threads(2);cv2.setNumThreads(1)
    (HERE/'private_config').mkdir(exist_ok=True)
    sys.path.insert(0,str(resolve_input('D:/PVGap26_20261025_v1/packages')))
    import ultralytics
    from ultralytics import YOLO,settings
    settings.update({'sync':False})
    from scripts.rebuild_content_roi_core_v2 import content_box,points_to_original
    from pvdefect.geometry import points_for_export
    weights=PROJECT/'runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt'
    assert sha(weights)=='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f'
    assert not (HERE/'protocol.json').exists()
    query_source=HERE.parent/'hotspot_latent_score_20261030_v1/query_frames.json'
    selected_names={'train_0047.jpg','train_0121.jpg','train_0760.jpg'}
    frames=[f for f in read(query_source) if Path(f['image']).name in selected_names];assert len(frames)==3
    rows=read(SOURCE/'rows.json');lookup={(r['key'],r['index']):i for i,r in enumerate(rows)}
    original=np.load(SOURCE/'crops_uint8.npy',mmap_mode='r')
    params=read(GEOM/'formal_protocol.json')['parameters']
    tree=ast.parse((GEOM/'mask_geometry.py').read_text(encoding='utf-8'));function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='refine')
    namespace=dict(copy=copy,PARAMS=params)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(GEOM/'mask_geometry.py'),'exec'),namespace)
    encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    paths=[Path(__file__),HERE/'prepare.py',HERE/'launch.py',HERE/'score.py',weights,query_source,GEOM/'mask_geometry.py',GEOM/'formal_protocol.json',
        SOURCE/'rows.json',SOURCE/'crops_uint8.npy',SOURCE/'gpu_trial.py',WARM/'run.py',WARM/'thermal_initializer.pt',encoder/'model.safetensors',encoder/'config.json',
        PROJECT/'scripts/rebuild_content_roi_core_v2.py',PROJECT/'pvdefect/geometry.py',PROJECT/'pvdefect/experiment_budget.py']
    protocol=dict(factor='Feature ROI package only: fixed proposal1.7 AABB -> class-agnostic predicted module mask, upright min-area-rectangle warp and gray124 padding',
        no_training=True,no_test_inference=True,no_submission_generated=True,not_a_generalization_score=True,
        pilot_selection='All proposals of three known labeled-training miss frames; no GT coordinates/labels are used in segmentation, association or rectification',
        mask_weights_sha256=sha(weights),mask_model='Existing user-trained YOLO11m segmentation, nc2; class scores ignored for geometric association',
        mask_parameters=params,association='Unchanged frozen geometry refine function with every proposal given the same dummy label; one-to-one, class-agnostic',
        output_proposal_geometry_labels_count_and_order_unchanged=True,
        transform='Mask outside module to124, minAreaRect only for input warp, orient long side vertical, bilinear warp, centered square124, PIL bicubic224',
        fallback='Unmatched proposals keep their original1.7 crop',binary_classifier='Same exact external-only thermal initializer, no official target fit',
        model_versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,cv2=cv2.__version__),
        generalization_limit='Underlying supplied detector and historical auxiliary segmentation training exposure is not excluded',
        source_bindings={str(p):sha(p) for p in paths})
    save('protocol.json',protocol);started=time.time();model=YOLO(str(weights));assert model.model.model[-1].nc==2
    all_raw=[];all_rectified=[];records=[];known=[]
    for fi,query in enumerate(frames):
        require_space(HERE,1000000,True);path=resolve_input(query['image']);assert sha(path)==query['image_sha256']
        pixels=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR);assert pixels is not None
        cpu=torch.from_numpy(pixels.copy());assert torch.equal(cpu,cpu.to('cuda').cpu())
        crop=content_box(pixels);x0,y0,x1,y1=crop['box'];h,w=pixels.shape[:2]
        result=model.predict(pixels[y0:y1,x0:x1].copy(),imgsz=960,batch=1,conf=.3,iou=.7,max_det=300,retina_masks=True,device=0,half=False,verbose=False,save=False)[0]
        pool=[]
        if result.masks is not None:
            for i,xy in enumerate(result.masks.xy):
                try:points=points_for_export(points_to_original(xy,crop['box'],w,h),w,h)
                except ValueError:continue
                pool.append(dict(points=points,confidence=float(result.boxes.conf[i])))
        dummy=copy.deepcopy(query['objects'])
        for obj in dummy:obj['label']='hotspot'
        _,_,association=namespace['refine'](dummy,pool);matches={r['pred_index']:r['auxiliary_index'] for r in association}
        with Image.open(path) as im:gray=np.asarray(im.convert('L')).copy()
        for index,obj in enumerate(query['objects']):
            row_id=lookup[query['key'],index];raw=np.asarray(original[row_id]).copy();rectified=raw;metadata=None
            if index in matches:rectified,metadata=rectify(gray,pool[matches[index]]['points'],cv2,np,Image)
            all_raw.append(raw);all_rectified.append(rectified);records.append(dict(key=query['key'],index=index,row_id=row_id,matched=index in matches,transform=metadata))
        print('RECTIFY PILOT FRAME '+json.dumps(dict(frames=fi+1,total=3,masks=len(pool),matched=len(matches),proposals=len(dummy),elapsed_seconds=time.time()-started)),flush=True)
    del model,result;torch.cuda.empty_cache()
    source_tree=ast.parse((SOURCE/'gpu_trial.py').read_text(encoding='utf-8'));model_node=next(n for n in ast.walk(source_tree) if isinstance(n,ast.ClassDef) and n.name=='Model')
    helper_tree=ast.parse((WARM/'run.py').read_text(encoding='utf-8'));root=next(n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    helpers=[next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in ['build','prepare_batch','predict']]
    scope=dict(torch=torch,np=np,AutoModel=AutoModel,ENCODER=encoder,random=random,Image=Image,
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None],std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model_node]+helpers,type_ignores=[])),str(WARM/'run.py'),'exec'),scope)
    initializer=torch.load(WARM/'thermal_initializer.pt',map_location='cpu',weights_only=True)['delta'];classifier=scope['build'](initializer)
    raw=np.stack(all_raw);canonical=np.stack(all_rectified);ids=np.arange(len(records))
    p0=scope['predict'](classifier,raw,ids);p1=scope['predict'](classifier,canonical,ids)
    for record,a,b in zip(records,p0,p1):record.update(raw_source_only_probability=float(a),canonical_source_only_probability=float(b))
    targets={('train_0047.jpg',4),('train_0121.jpg',5),('train_0760.jpg',8)}
    chosen=[i for i,r in enumerate(records) if (Path(r['key']).name,r['index']) in targets];assert len(chosen)==3
    montage=Image.new('RGB',(3*256,2*270),'#222222');draw=ImageDraw.Draw(montage)
    for col,i in enumerate(chosen):
        r=records[i];known.append(r)
        montage.paste(Image.fromarray(raw[i]).convert('RGB'),(col*256+16,30));montage.paste(Image.fromarray(canonical[i]).convert('RGB'),(col*256+16,300))
        draw.text((col*256+5,5),f"{Path(r['key']).stem} raw p={p0[i]:.4f}",fill='white')
        draw.text((col*256+5,275),f"upright p={p1[i]:.4f} match={r['matched']}",fill='white')
    montage.save(HERE/'known_training_misses_raw_vs_upright.png');save('records.json',records)
    for p,digest in protocol['source_bindings'].items():assert sha(p)==digest,p
    save('completed.json',dict(completed=True,no_training=True,no_test_inference=True,no_submission_generated=True,not_a_generalization_score=True,
        source_bindings_unchanged=True,proposals=len(records),matched=sum(r['matched'] for r in records),known_training_cases=known,
        protocol_sha256=sha(HERE/'protocol.json'),elapsed_seconds=time.time()-started))
    print('RECTIFY PILOT COMPLETE '+json.dumps(read(HERE/'completed.json')),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
