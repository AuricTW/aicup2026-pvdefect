"""Train-only matched full-image/ROI PNG data, exclusive fresh version.

Both arms use the same native JPEG decode and lossless PNG encoding. Only the
candidate applies the frozen image-only ROI policy; GT only audits coordinates.
No Torch/CUDA import, package/source edits, resizing or added native pixels.
"""
import hashlib,json,os,time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from scripts.rebuild_content_roi_core_v2 import POLICY,content_box,normalized_points_to_crop

P=Path.cwd().resolve()
B=P/'runs/rebuild_g2_panel_only_paired_cv_phash8_v4'
R=P/'runs/rebuild_g4_stable_content_roi_paired_cv_phash8_v1'

def read(q):return json.loads(Path(q).read_text())
def sha(q):
 h=hashlib.sha256()
 with Path(q).open('rb') as f:
  for v in iter(lambda:f.read(4194304),b''):h.update(v)
 return h.hexdigest()
def dump(q,v):
 with Path(q).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)

def main():
 assert not R.exists(),'Exclusive derived version; never retry into old partial output'
 p=read(B/'protocol.json');assert read(B/'verification.json')['all_checks_passed']
 assert len(p['group_of_train_stem'])==625
 os.nice(19);cv2.setNumThreads(1);R.mkdir();begin=time.monotonic();cpu0=time.process_time()
 rows=[];sources=[];images={};labels={};classes=Counter();boxes={a:{} for a in ['control','roi']}
 for mod in ['IR','EO']:
  for stem in sorted(p['group_of_train_stem']):
   key=f'train/{mod}/image/{stem}.jpg';src=P/'data/official/9_16_train_set'/key
   ann=P/f'data/official/9_16_train_set/train/{mod}/label/{stem}.json';old=B/f'derived/control/{mod}/labels/{stem}.txt'
   for q,h in [(src,p['train_source_sha256'][str(src.relative_to(P))]),(ann,p['train_source_sha256'][str(ann.relative_to(P))]),(old,p['derived_label_sha256'][str(old.relative_to(P))])]:
    assert sha(q)==h; sources.append({'path':str(q.relative_to(P)),'SHA':h})
   native=cv2.imread(str(src),cv2.IMREAD_COLOR);assert native is not None and native.dtype==np.uint8
   h,w=native.shape[:2];annotation=read(ann);assert [w,h]==[annotation['imageWidth'],annotation['imageHeight']]
   decisions={'control':dict(box=[0,0,w,h],original_size=[w,h],applied=False,reason='matched_native_full_image_PNG',native_pixels_added=False),'roi':content_box(native)}
   original_lines=[v for v in old.read_text().splitlines() if v.strip()]
   for arm,decision in decisions.items():
    x0,y0,x1,y1=decision['box'];pixels=native[y0:y1,x0:x1].copy();folder=R/f'derived/{arm}/{mod}'
    image=folder/'images'/f'{stem}.png';label=folder/'labels'/f'{stem}.txt'
    image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
    converted=[];point_count=0
    for line in original_lines:
     tok=line.split();cls=int(tok[0]);assert cls in [0,1]
     xy=np.asarray(tok[1:],dtype=np.float64).reshape(-1,2);point_count+=len(xy)
     transformed=normalized_points_to_crop(xy,w,h,decision['box'])
     converted.append(str(cls)+' '+' '.join(format(float(v),'.17g') for v in transformed.ravel()))
     classes[f'{arm}:{mod}:class{cls}']+=1
    assert cv2.imwrite(str(image),pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
    assert np.array_equal(cv2.imread(str(image),cv2.IMREAD_COLOR),pixels)
    if arm=='control':
     with label.open('xb') as f:f.write(old.read_bytes())
    else:
     with label.open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(converted)+'\n')
    imrel=str(image.relative_to(P));labrel=str(label.relative_to(P));images[imrel]=sha(image);labels[labrel]=sha(label)
    row=dict(arm=arm,modality=mod,stem=stem,key=key,group=p['group_of_train_stem'][stem],**decision,derived_image=imrel,derived_label=labrel,image_SHA=sha(src),label_source_SHA=sha(old),derived_image_SHA=images[imrel],derived_label_SHA=labels[labrel],decoded_BRG_uint8_SHA=hashlib.sha256(pixels.tobytes()).hexdigest(),decoded_shape=list(pixels.shape),native_decode_slice_matches=True,shape_count=len(original_lines),point_count=point_count)
    rows.append(row);boxes[arm][key]=row
   # Bound our CPU consumption while the independent GPU-value job runs.
   delay=(time.process_time()-cpu0)/.2-(time.monotonic()-begin)
   if delay>0:time.sleep(delay)
   if len(rows)%200==0:print('MATCHED_NATIVE_PAIR_REAL_FRAMES',len(rows),2500,'seconds',round(time.monotonic()-begin,2),flush=True)
 expected={'IR:class0':16703,'IR:class1':268,'EO:class0':19174,'EO:class1':233}
 assert classes==Counter({f'{a}:{k}':v for a in ['control','roi'] for k,v in expected.items()})
 assert len(rows)==2500 and len(images)==len(labels)==2500 and len(sources)==3750
 result=dict(complete=True,frames=2500,frames_per_arm=1250,original_source_checks=3750,all_native_decode_slice_matches=True,all_polygon_roundtrip_passed=True,GT_used_to_choose_crop=False,native_pixels_added=False,class_counts=dict(classes),crop_applied={mod:sum(v['applied'] for v in rows if v['arm']=='roi' and v['modality']==mod) for mod in ['IR','EO']},seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu0,cv2=cv2.__version__,numpy=np.__version__,builder_source_SHA=sha(__file__),policy_source_SHA=sha(P/'scripts/rebuild_content_roi_core_v2.py'),base_protocol_SHA=sha(B/'protocol.json'),crop_policy=POLICY,new_model_epochs=0,known_memory_faults_resolved=False,memory_health_clearance=False)
 dump(R/'roi_manifest.json',{'rows':rows,'summary':result});dump(R/'derived_sources.json',{'derived_image_sha256':images,'derived_label_sha256':labels,'source_checks':sources})
 dump(R/'roi_boxes_for_inference.json',{'boxes':boxes,'annotations_used_to_choose_boxes':False,'policy':POLICY})
 dump(R/'data_preparation_verification.json',result);print('MATCHED_NATIVE_PAIR_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
