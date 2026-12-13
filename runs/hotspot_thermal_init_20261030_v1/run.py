"""Thermal-domain initialization versus generic initialization, fresh paired fits."""
import ast
import collections
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import random
import sys
import time
import traceback
import urllib.request
import zipfile

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
SOURCE=HERE.parent/'hotspot_roi_adaptation_20261030_v1'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(SOURCE))
from common import read,sha,reference,MAIN
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import require_space
REVISION='88e2d1febbcefe401c17ec80b8973f36a02a1653'
BLOB='2697c73ef1aa58af4dc8aad35ca182ce2586861a'
POSITIVE={'Cell','Cell-Multi','Hot-Spot','Hot-Spot-Multi','Diode','Diode-Multi','Offline-Module'}
POS_GROUPS=['G01','G02','G03','G04']


def save(name,value):
    path=HERE/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(temp,path)


def fetch(name):
    p=HERE/name
    assert not p.exists()
    url=f'https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/{REVISION}/{name}'
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'PVDefectVLM-public-research'}),timeout=60) as response:
        body=response.read(32000000)
    assert len(body)<32000000
    p.write_bytes(body)
    return body,url


def prepare_data():
    import numpy as np
    from PIL import Image
    archive,url=fetch('2020-02-14_InfraredSolarModules.zip')
    assert len(archive)==15495990
    assert hashlib.sha1(b'blob '+str(len(archive)).encode()+b'\0'+archive).hexdigest()==BLOB
    license_text,license_url=fetch('LICENSE')
    assert b'MIT License' in license_text and b'Raptor Maps' in license_text
    z=zipfile.ZipFile(io.BytesIO(archive))
    assert sum(i.file_size for i in z.infolist())<160000000
    assert len(z.infolist())<50000
    for item in z.infolist():
        p=PurePosixPath(item.filename)
        assert not p.is_absolute() and '..' not in p.parts
    archive_names=set(z.namelist())
    meta_name=next(x for x in archive_names if PurePosixPath(x).name=='module_metadata.json')
    metadata=json.loads(z.read(meta_name));assert 19000<=len(metadata)<=21000
    prefix=str(PurePosixPath(meta_name).parent)
    prefix='' if prefix=='.' else prefix+'/'
    supplied=set()
    m=read(MAIN/'group_dataset_manifest.json')
    supplied.update(r['image_sha256'] for r in m['records'])
    app=resolve_input('D:/PVBase26_20261025_v1/app/data/test')
    for mod in ['EO','IR']:
        for p in (app/mod/'image').glob('*.jpg'):supplied.add(sha(p))
    decoded=[];labels=[];names=[];validation=[];details=[];conflict=collections.defaultdict(set)
    candidates=[];counts=collections.Counter();overlaps=0
    for key,entry in sorted(metadata.items(),key=lambda kv:str(kv[0])):
        cls=entry['anomaly_class'];counts[cls]+=1
        if cls not in POSITIVE and cls!='No-Anomaly':continue
        path=prefix+entry['image_filepath']
        assert path in archive_names,path
        body=z.read(path);digest=hashlib.sha256(body).hexdigest()
        if digest in supplied:overlaps+=1;continue
        label=int(cls in POSITIVE);conflict[digest].add(label)
        candidates.append((str(key),cls,body,digest,label))
    for key,cls,body,digest,label in candidates:
        if len(conflict[digest])>1:continue
        with Image.open(io.BytesIO(body)) as im:
            assert set(im.size)=={24,40},im.size
            im=im.convert('L');w,h=im.size;canvas=Image.new('L',(40,40),124)
            canvas.paste(im,((40-w)//2,(40-h)//2));decoded.append(np.asarray(canvas).copy())
        labels.append(label);names.append(cls);validation.append(int(digest[:8],16)%5==0)
        details.append(dict(source_id=key,source_class=cls,binary_label=label,image_sha256=digest,
                            internal_validation=validation[-1]))
    images=np.stack(decoded).astype(np.uint8);labels=np.asarray(labels,np.int64)
    np.save(HERE/'external_native_uint8.npy',images)
    np.savez(HERE/'external_labels.npz',labels=labels,classes=np.asarray(names),validation=np.asarray(validation,bool))
    save('external_rows.json',details)
    receipt=dict(source_url=url,revision=REVISION,archive_git_blob_sha1=BLOB,
        archive_sha256=sha(HERE/'2020-02-14_InfraredSolarModules.zip'),license='MIT',license_url=license_url,
        license_sha256=sha(HERE/'LICENSE'),source_count=len(metadata),source_class_counts=dict(counts),
        positive_source_classes=sorted(POSITIVE),negative_source_class='No-Anomaly',selected=len(images),
        selected_positive=int(labels.sum()),exact_official_image_overlaps_excluded=overlaps,
        conflicting_image_labels_excluded=sum(len(v)>1 for v in conflict.values()),
        native_cache_shape=list(images.shape),native_cache_sha256=sha(HERE/'external_native_uint8.npy'),
        split='20% by JPEG SHA256; identical images cannot cross internal split',
        split_is_capture_independent=False,parent_capture_overlap_with_competition_unknown=True,
        external_ontology_mapping_is_assumption=True,no_test_annotations_accessed=True,
        images_not_extracted_as_duplicate_files=True)
    save('data_receipt.json',receipt)
    return images,labels,np.asarray(names),np.asarray(validation,bool)


def main():
    import numpy as np
    import torch
    import psutil
    from PIL import Image
    from transformers import AutoModel
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.__version__=='2.11.0+cu128' and torch.cuda.is_bf16_supported()
    assert '4060' in torch.cuda.get_device_name()
    assert not (HERE/'protocol.json').exists()
    encoder=resolve_input('D:/PVDino26_20261025_v1/encoder')
    assert sha(encoder/'model.safetensors')=='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'
    protocol=dict(factor='Thermal-domain initialization of the same trainable final DINO block and binary head, versus generic DINO plus zero head',
        new_fresh_controls=True,no_old_PV_checkpoint_resume=True,
        paired_target_fixed=dict(epochs=8,draws_per_epoch=4096,batch=24,head_lr=.001,block_lr=.00001,
            weight_decay=.0001,optimizer='AdamW',model_eval_mode=True,precision='CUDA bfloat16',seed=1,
            sampler_seed=20261030,polarity_seed=20261031,polarity_probability=.5,prior_logit=0,workers=0),
        external_pretraining=dict(epochs=4,draws_per_epoch=16384,batch=24,seed=1,sampling_seed=20261032,
            polarity_seed=20261033,polarity_probability=.5,positive_source_classes=sorted(POSITIVE),negative='No-Anomaly',
            positive_subtype_sampling='uniform',binary_class_sampling='uniform',
            capacity_gate='final train BCE<.5 and internal held-out balanced accuracy>=.65; fixed final epoch only'),
        deployment='For both arms: preserve all baseline hotspots, promote a normal proposal at p>=.95; no geometry/count/order/confidence changes',
        no_threshold_search=True,target_positive_folds=POS_GROUPS,
        negative_block='G05-G12 held out jointly; fit only G01-G04; compare fresh generic/domain pair',
        all_captures_have_historical_research_exposure=True,full_pipeline_group_independent=False,
        underlying_fixed_detector_PV_exposure_not_excluded=True,
        gates=dict(two_positive_captures_gain_ge_01=True,positive_mean_gain_ge_01=True,
            every_positive_hotspot_drop_le_005=True,every_solar_drop_le_005=True,every_positive_pair_count_not_lower=True,
            every_negative_capture_false_hotspots_not_increased=True,positive_mean_gain_over_generic_ge_01=True),
        no_test_inference=True,no_submission_until_gates=True,max_new_bytes=400000000,
        source_bindings={str(p):sha(p) for p in [Path(__file__),HERE/'launch.py',HERE/'score.py',
            SOURCE/'gpu_trial.py',SOURCE/'rows.json',SOURCE/'crops_uint8.npy',
            encoder/'model.safetensors',encoder/'config.json',encoder/'README.md',
            PROJECT/'configs/runtime_paths.json',PROJECT/'configs/project_quota.json',
            PROJECT/'pvdefect/experiment_budget.py',PROJECT/'pvdefect/runtime_paths.py']})
    save('protocol.json',protocol)
    images,external_y,external_class,is_val=prepare_data()
    tree=ast.parse((SOURCE/'gpu_trial.py').read_text(encoding='utf-8'))
    main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    model_node=next(n for n in ast.walk(main_node) if isinstance(n,ast.ClassDef) and n.name=='Model')
    hash_node=next(n for n in ast.walk(main_node) if isinstance(n,ast.FunctionDef) and n.name=='state_hash')
    scope=dict(torch=torch,AutoModel=AutoModel,ENCODER=encoder,hashlib=hashlib)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model_node,hash_node],type_ignores=[])),str(SOURCE/'gpu_trial.py'),'exec'),scope)
    Model,state_hash=scope['Model'],scope['state_hash']
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

    def build(delta=None):
        random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.cuda.manual_seed_all(1)
        model=Model(True)
        if delta is not None:
            report=model.load_state_dict(delta,strict=False)
            assert not report.unexpected_keys and set(report.missing_keys)==set(model.state_dict())-set(delta)
        return model.to('cuda').eval()

    def optimizer(model):
        return torch.optim.AdamW([dict(params=model.head.parameters(),lr=.001),
            dict(params=model.encoder.encoder.layer[11].parameters(),lr=.00001)],weight_decay=.0001)

    def prepare_batch(array,ids,rng=None,resize=False,parity=False):
        if resize:
            selected=np.stack([np.asarray(Image.fromarray(array[int(i)]).resize((224,224),Image.Resampling.BICUBIC)).copy() for i in ids])
        else:selected=np.asarray(array[ids]).copy()
        cpu=torch.from_numpy(selected);dev=cpu.to('cuda')
        if parity:assert torch.equal(cpu,dev.cpu()),'CPU to CUDA raw image mismatch'
        bits=np.zeros(len(ids),bool) if rng is None else rng.random(len(ids))<.5
        if rng is not None:
            dev=torch.where(torch.from_numpy(bits).to('cuda')[:,None,None],255-dev,dev)
            if parity:
                expected=np.where(bits[:,None,None],255-selected,selected).astype(np.uint8)
                assert np.array_equal(dev.cpu().numpy(),expected),'CUDA polarity transform mismatch'
        x=(dev[:,None].expand(-1,3,-1,-1).float()/255-mean)/std
        return x,torch.zeros(len(ids),device='cuda'),bits

    def train_epoch(model,opt,array,y,ids,aug,resize):
        total=0.;inverted=0;digest=hashlib.sha256()
        for start in range(0,len(ids),24):
            require_space(HERE,8000000,runtime=True)
            ib=ids[start:start+24];x,p,bits=prepare_batch(array,ib,aug,resize,parity=start==0)
            inverted+=int(bits.sum());digest.update(bits.astype(np.uint8).tobytes())
            target=torch.from_numpy(y[ib]).float().to('cuda');opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x,p),target)
            assert torch.isfinite(loss)
            loss.backward();assert all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in model.parameters())
            opt.step();total+=float(loss.detach())*len(ib)
        return total/len(ids),inverted,digest.hexdigest()

    def predict(model,array,ids,resize=False):
        out=[]
        for start in range(0,len(ids),24):
            x,p,b=prepare_batch(array,ids[start:start+24],resize=resize)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                value=model(x,p).float().sigmoid().cpu().numpy()
            assert np.isfinite(value).all();out.extend(value.tolist())
        return np.asarray(out,np.float32)

    def delta_of(model):
        return {k:v.detach().cpu() for k,v in model.state_dict().items() if k.startswith('head.') or k.startswith('encoder.encoder.layer.11.')}

    start=time.time();model=build();prefix=state_hash(model,outside=True)
    assert prefix=='9b299a7607d96f55baa5d0d183831a9b151c7fedfd127d184d0bc76272e1ea83'
    generic_hash=state_hash(model)
    assert generic_hash=='751e3f66c68647281d5da71bf5c898a7d51f8aa89e24452c483066f52d8059fb'
    print('DATA AND MODEL READY '+json.dumps(dict(external_rows=len(images),device=torch.cuda.get_device_name(),
        torch=torch.__version__,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        generic_initial_sha256=generic_hash)),flush=True)
    opt=optimizer(model);rng=np.random.default_rng(20261032);aug=np.random.default_rng(20261033)
    pools={c:np.flatnonzero((external_class==c)&~is_val) for c in set(external_class)}
    subtype=sorted(POSITIVE);external_obs=[]
    for epoch in range(4):
        ids=[]
        for _ in range(16384):
            cls='No-Anomaly' if rng.integers(2)==0 else subtype[int(rng.integers(len(subtype)))]
            pool=pools[cls];assert len(pool);ids.append(int(pool[int(rng.integers(len(pool)))]))
        loss,inverted,bits=train_epoch(model,opt,images,external_y,np.asarray(ids,np.int64),aug,True)
        observation=dict(epoch=epoch+1,loss=loss,inverted=inverted,elapsed_seconds=time.time()-start)
        external_obs.append(observation);save('external_observations.json',external_obs);print('DOMAIN PRETRAIN '+json.dumps(observation),flush=True)
    p=predict(model,images,np.flatnonzero(is_val),True);truth=external_y[is_val]
    balanced=float(np.mean([np.mean((p[truth==c]>=.5)==c) for c in [0,1]]))
    passed=loss<.5 and balanced>=.65
    save('external_capacity.json',dict(passed=passed,loss=loss,internal_balanced_accuracy=balanced,
        internal_capture_independence_unknown=True,fixed_final_epoch=True,elapsed_seconds=time.time()-start))
    assert state_hash(model,outside=True)==prefix
    domain=delta_of(model)
    torch.save(dict(delta=domain,source_revision=REVISION,encoder_sha256=sha(encoder/'model.safetensors'),
        protocol_sha256=sha(HERE/'protocol.json'),epochs=4),HERE/'thermal_initializer.pt')
    del model,opt;torch.cuda.empty_cache()
    if not passed:
        save('stopped.json',dict(reason='external_capacity_gate_failed',no_target_fits=True,no_test_inference=True));return
    rows=read(SOURCE/'rows.json');cache=np.load(SOURCE/'crops_uint8.npy',mmap_mode='r')
    y=np.asarray([r['target'] for r in rows],np.int64);groups=np.asarray([r['group'] for r in rows])
    audits=[];target_start=time.time()
    for fold in ['G04','G02','G03','G01','GNEG']:
        valid=np.flatnonzero(~np.isin(groups,POS_GROUPS)) if fold=='GNEG' else np.flatnonzero(groups==fold)
        allowed=POS_GROUPS if fold=='GNEG' else [g for g in sorted(set(groups)) if g!=fold]
        pools={c:{g:np.flatnonzero((groups==g)&(y==c)) for g in allowed if np.any((groups==g)&(y==c))} for c in [0,1]}
        rng=np.random.default_rng(20261030);sequence=[]
        for epoch in range(8):
            ids=[]
            for _ in range(4096):
                c=int(rng.integers(2));eligible=sorted(pools[c]);g=eligible[int(rng.integers(len(eligible)))];pool=pools[c][g]
                ids.append(int(pool[int(rng.integers(len(pool)))]))
            sequence.append(np.asarray(ids,np.int64))
        sequence_sha=hashlib.sha256(np.stack(sequence).tobytes()).hexdigest();initials={}
        for arm in ['generic','thermal']:
            arm_start=time.time();model=build(domain if arm=='thermal' else None);opt=optimizer(model)
            initial=state_hash(model);assert state_hash(model,outside=True)==prefix
            if arm=='generic':assert initial==generic_hash
            initials[arm]=initial;aug=np.random.default_rng(20261031);observations=[];total_flip=0
            for epoch,ids in enumerate(sequence):
                assert set(groups[ids]).issubset(set(allowed)) and np.all(y[ids]>=0)
                loss,nflip,bits=train_epoch(model,opt,cache,y,ids,aug,False);total_flip+=nflip
                obs=dict(epoch=epoch+1,loss=loss,inverted=nflip,elapsed_seconds=time.time()-arm_start)
                observations.append(obs);save(f'{fold}_{arm}_observations.json',observations)
                print('TARGET EPOCH '+json.dumps(dict(fold=fold,arm=arm,**obs)),flush=True)
            assert total_flip==16283 and state_hash(model,outside=True)==prefix
            probability=predict(model,cache,valid)
            np.savez(HERE/f'{fold}_{arm}_oof.npz',indices=valid,probabilities=probability)
            path=HERE/f'{fold}_{arm}_delta.pt'
            torch.save(dict(delta=delta_of(model),fold=fold,arm=arm,epochs=8,source_initializer='thermal_initializer.pt' if arm=='thermal' else 'public DINO + zero head'),path)
            audit=dict(fold=fold,arm=arm,epochs=8,initial_state_sha256=initial,outside_factor_prefix_sha256=prefix,
                outside_factor_final_unchanged=True,sequence_sha256=sequence_sha,inverted=total_flip,
                fit_groups=allowed,evaluation_groups=sorted(set(groups[valid])),
                checkpoint_sha256=sha(path),oof_sha256=sha(HERE/f'{fold}_{arm}_oof.npz'),
                finite_weights=all(bool(torch.isfinite(v).all()) for v in model.parameters()),
                elapsed_seconds=time.time()-arm_start)
            assert not set(audit['fit_groups']).intersection(audit['evaluation_groups'])
            assert audit['finite_weights']
            audits.append(audit);save(f'{fold}_{arm}_audit.json',audit)
            del model,opt;torch.cuda.empty_cache()
        assert initials['generic']!=initials['thermal']
    for p,digest in protocol['source_bindings'].items():assert sha(p)==digest,p
    save('completed.json',dict(completed=True,arms=audits,target_elapsed_seconds=time.time()-target_start,
        total_elapsed_seconds=time.time()-start,source_bindings_unchanged=True,no_test_inference=True,
        no_submission_generated=True,protocol_sha256=sha(HERE/'protocol.json')))


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
