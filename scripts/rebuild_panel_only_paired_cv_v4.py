"""Fresh paired train-group CV, authorized with unresolved historical memory faults.

No historical model is resumed. The human authorization replaces only the
old requirement to declare prior memory faults resolved; model/data/CV gates stay.
"""
import argparse,copy,csv,datetime,hashlib,importlib.util,json,math,os,shutil,subprocess,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from scripts.guarded_training_execution_v2 import make_trainer
PROJECT=Path.cwd().resolve()
ROOT=PROJECT/'runs/rebuild_g2_panel_only_paired_cv_phash8_v4'
OLD=PROJECT/'runs/rebuild_g2_panel_only_paired_cv_phash8_v2'
DIAG=PROJECT/'runs/vm_post_memory_G2_bounded_original_AMP_sequence_20261006_v1'
APPROVAL=PROJECT/'runs/vm_training_resumption_preparation_20261006_v2'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p,save_as=None):
    h=hashlib.sha256()
    out=None if save_as is None else Path(save_as).open('xb')
    try:
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(4*1024**2),b''):
                h.update(b)
                if out is not None:out.write(b)
    finally:
        if out is not None:out.close()
    return h.hexdigest()
def direct_digest(p,save_as=None):
    import mmap
    fd=os.open(p,os.O_RDONLY|os.O_DIRECT);buf=mmap.mmap(-1,4*1024**2);h=hashlib.sha256();offset=0
    out=None if save_as is None else Path(save_as).open('xb')
    try:
        while True:
            view=memoryview(buf)
            try:
                count=os.preadv(fd,[view],offset)
                if count:
                    h.update(view[:count])
                    if out is not None:out.write(view[:count])
            finally:view.release()
            if not count:break
            offset+=count
            if count<4*1024**2:break
    finally:
        if out is not None:out.close()
        buf.close();os.close(fd)
    assert offset==Path(p).stat().st_size
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n');q.replace(p)
def authorization_checks(a,w,ps):
    return {'human_conditional_authorization':a.get('training_authorized_conditionally') is True,
        'allow_unresolved_history':a.get('allow_prior_unresolved_memory_history') is True,
        'do_not_fabricate_health':a.get('known_memory_faults_resolved') is False and a.get('memory_health_clearance') is False,
        'complete_independent_raw_sequence':w.get('complete_four_bounded_original_sequences_verified') is True and w.get('genuine_calls')==12 and len(w.get('workers',[]))==4 and bool(w.get('checks')) and all(w['checks'].values()),
        'independent_SHA':ps.get('all_SHA_size_pass') is True and bool(ps.get('checks')) and all(x['matches'] for x in ps['checks'])}
def preflight(p):
    assert all(authorization_checks(read(ROOT/'inputs/human_training_authorization.json'),read(ROOT/'inputs/sequence_Windows_verified.json'),read(ROOT/'inputs/sequence_PowerShell_SHA.json')).values())
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id'] and os.getuid()==1000
    mem=dict((k,int(v.split()[0])) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines()))
    assert mem['MemTotal']==49324288 and os.cpu_count()==16
    assert os.environ.get('RANK','-1')=='-1' and os.environ.get('LOCAL_RANK','-1')=='-1' and os.environ.get('WORLD_SIZE','1')=='1'
    assert mem['MemAvailable']>=40*1024**2 and mem['SwapTotal']-mem['SwapFree']<=1024
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version,memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
    assert [x.strip() for x in gpu[:3]]==[p['GPU_UUID'],'595.91.07','24564'] and int(gpu[3])>=22*1024
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not clients,clients
    return {'boot_id':p['boot_id'],'MemAvailable_KiB':mem['MemAvailable'],'gpu_fields':gpu,'compute_clients':clients,'known_memory_faults_resolved':False,'memory_health_clearance':False,'training_authorized_by_human':True}
def freeze():
    assert not ROOT.exists()
    ready=read(APPROVAL/'ready_to_freeze_v1.json');a=read(APPROVAL/'human_training_authorization_v1.json')
    W=APPROVAL/'sequence_Windows_verified.json';PS=APPROVAL/'sequence_PowerShell_SHA.json'
    assert ready['complete_current_sequence_independently_verified'] and all(authorization_checks(a,read(W),read(PS)).values())
    old=read(OLD/'protocol.json')
    for field in ['frozen_inputs_sha256','train_source_sha256','derived_label_sha256','derived_image_sha256','original_derived_label_sha256']:
        for q,s in old[field].items():assert digest(PROJECT/q)==s,q
    ROOT.mkdir();(ROOT/'resources').mkdir();(ROOT/'inputs').mkdir()
    copies=[(APPROVAL/'human_training_authorization_v1.json','inputs/human_training_authorization.json'),(W,'inputs/sequence_Windows_verified.json'),(PS,'inputs/sequence_PowerShell_SHA.json'),(DIAG/'inputs/native_inventory.json','inputs/native_inventory.json'),(DIAG/'inputs/all_visible_distribution_RECORDs_v1.json','inputs/all_visible_distribution_RECORDs_v1.json'),(DIAG/'inputs/settings_seed_LF.json','inputs/settings_seed_LF.json'),(DIAG/'G2_loader_observation_v1.py','resources/G2_loader_observation_v1.py'),(DIAG/'resources/yolo11n.pt','resources/yolo11n.pt')]
    for src,dest in copies:shutil.copyfile(src,ROOT/dest);assert digest(src)==digest(ROOT/dest)
    init=ROOT/'resources/yolo11m-seg.pt';source=PROJECT/old['detector']['initial_checkpoint'];shutil.copyfile(source,init)
    assert digest(init)=='eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf'
    assert direct_digest(init)==digest(init)
    p=copy.deepcopy(old);newlabels={};newimages={};counts={}
    for mod in ['IR','EO']:
        count=Counter()
        for stem in sorted(old['group_of_train_stem']):
            original=PROJECT/f'data/derived/grouped_v1/{mod}/images/{stem}.jpg';official=PROJECT/f'data/official/9_16_train_set/train/{mod}/image/{stem}.jpg'
            assert not original.is_symlink() and digest(original)==digest(official)
            label=PROJECT/f'data/derived/grouped_v1/{mod}/labels/{stem}.txt';assert digest(label)==old['original_derived_label_sha256'][str(label.relative_to(PROJECT))]
            lines=[line for line in label.read_text().splitlines() if line.strip()]
            for line in lines:count[line.split()[0]]+=1
            for arm in ['control','panel_only']:
                image=ROOT/'derived'/arm/mod/'images'/f'{stem}.jpg';image.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,image);assert digest(image)==digest(official);newimages[str(image.relative_to(PROJECT))]=digest(image)
                target=ROOT/'derived'/arm/mod/'labels'/f'{stem}.txt';target.parent.mkdir(parents=True,exist_ok=True)
                if arm=='control':shutil.copyfile(label,target)
                else:target.write_text(''.join('0 '+' '.join(line.split()[1:])+'\n' for line in lines),encoding='utf8',newline='\n')
                assert [x.split()[1:] for x in target.read_text().splitlines() if x.strip()]==[x.split()[1:] for x in lines]
                newlabels[str(target.relative_to(PROJECT))]=digest(target)
        counts[mod]=dict(count)
    DP=read(DIAG/'job_plan.json')
    p.update(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),purpose='Fresh paired G2 CV after independent execution verification and explicit human authorization to retain unresolved historical memory faults',derived_label_sha256=newlabels,derived_image_sha256=newimages,original_annotation_counts=counts,boot_id=DP['boot_id'],GPU_UUID=DP['GPU_identity_fields'][0],visible_site_roots=DP['visible_site_roots'],guest_root=str(ROOT),known_memory_faults_resolved=False,memory_health_clearance=False,formal_training_allowed=True,training_authorization='Direct human consent after complete Windows verification; not root-cause repair or legacy gate reclassification',old_fault_models_preserved_and_not_resumed=True)
    p['detector'].update(initial_checkpoint=str(init.relative_to(PROJECT)),initial_checkpoint_sha256=digest(init))
    p['frozen_inputs_sha256'].update({str(q.relative_to(PROJECT)):digest(q) for q in [Path(__file__).resolve(),PROJECT/'scripts/guarded_training_execution_v2.py',PROJECT/'scripts/run_verified_g2_job_v2.py',OLD/'protocol.json',APPROVAL/'ready_to_freeze_v1.json']+[ROOT/d for _,d in copies]+[init]})
    dump(ROOT/'protocol.json',p)
    stages=[]
    for mod in ['IR','EO']:
        for fold in range(3):
            for arm in ['control','panel_only']:
                for action in ['train','infer']:stages.append({'name':f'{mod}_{arm}_fold{fold}_{action}','argv':['.venv-round7/bin/python','-B','-X',f'pycache_prefix={ROOT}/runtime_bytecode/{mod}_{arm}_{fold}_{action}','-u','-m','scripts.rebuild_panel_only_paired_cv_v4',action,'--modality',mod,'--fold',str(fold),'--arm',arm]})
    for action in ['evaluate','verify']:stages.append({'name':f'paired_panel_geometry_{action}','argv':['.venv-round7/bin/python','-B','-u','-m','scripts.rebuild_panel_only_paired_cv_v4',action]})
    assert len(stages)==26
    dump(ROOT/'job_plan.json',{'stages':stages,'protocol_sha256':digest(ROOT/'protocol.json'),'known_memory_faults_resolved':False,'memory_health_clearance':False,'human_authorized_training':True})
    print('FRESH PAIRED G2v3 FROZEN',digest(ROOT/'protocol.json'),flush=True)
def protocol():
    p=read(ROOT/'protocol.json')
    assert p['known_memory_faults_resolved'] is False and p['memory_health_clearance'] is False and p['formal_training_allowed'] is True
    for field in ['frozen_inputs_sha256','train_source_sha256','derived_label_sha256','derived_image_sha256','original_derived_label_sha256']:
        for q,s in p[field].items():assert digest(PROJECT/q)==s,q
    return p

def train(mod,f,arm):
    p=protocol();pf=preflight(p);a=p['folds'][f];out=ROOT/arm/mod/f'fold_{f}';assert not out.exists();out.mkdir(parents=True)
    cfg=read(PROJECT/'configs/round1.json');init=PROJECT/p['detector']['initial_checkpoint'];assert digest(init)==p['detector']['initial_checkpoint_sha256']
    paths=[str(ROOT/'derived'/arm/mod/'images'/f'{s}.jpg') for s in a['fit_stems']];fit=out/'fit.txt';fit.write_text('\n'.join(paths)+'\n',encoding='utf8')
    assert set(Path(v).stem for v in paths)==set(a['fit_stems']) and not set(a['fit_groups']).intersection(a['heldout_groups'])
    dump(out/'dataset.yaml',{'path':str(PROJECT),'train':str(fit),'val':str(fit),'names':{0:'panel'} if arm=='panel_only' else {0:'solar_panel',1:'hotspot' if mod=='IR' else 'crack'}})
    private=out/'private_config';settings=private/'Ultralytics/settings.json';settings.parent.mkdir(parents=True);settings.write_bytes((ROOT/'inputs/settings_seed_LF.json').read_bytes())
    os.environ['YOLO_CONFIG_DIR']=str(private);os.environ['WANDB_MODE']='disabled'
    assert os.environ.get('PYTHONDONTWRITEBYTECODE')=='1'
    assert not Path(__import__('sys').pycache_prefix).exists()
    # Original AMP checker uses yolo11n.pt in cwd. Bind the verified asset without network fallback.
    os.chdir(ROOT/'resources')
    import torch,ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(8);start=time.monotonic();nc=1 if arm=='panel_only' else 2
    dump(out/'training_manifest.json',{'pid':os.getpid(),'modality':mod,'fold':f,'arm':arm,'protocol_sha256':digest(ROOT/'protocol.json'),'fit_list_sha256':digest(fit),'initial_checkpoint_sha256':digest(init),'fit_groups':a['fit_groups'],'heldout_groups':a['heldout_groups'],'torch':torch.__version__,'ultralytics':ultralytics.__version__,'gpu':torch.cuda.get_device_name(0),'supervision_classes':nc,'preflight':pf,'known_memory_faults_resolved':False,'memory_health_clearance':False,'human_authorized_training':True})
    helper=ROOT/'resources/G2_loader_observation_v1.py';spec=importlib.util.spec_from_file_location('frozen_loader_observer',helper);observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)
    def progress(t):
        assert t.model.model[-1].nc==nc
        mem=dict((k,int(v.split()[0])) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines()))
        assert mem['MemAvailable']>=8*1024**2 and mem['SwapTotal']-mem['SwapFree']<=1024
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
        assert json.loads(settings.read_text())==read(ROOT/'inputs/settings_seed_LF.json')
        if t.epoch==0:
            setup=read(out/'actual_loader_and_AMP_setup.json');assert setup['fit_stems']==sorted(a['fit_stems'])
            closure=observer.observe(out,p,'epoch1');assert closure['all_native_mappings_match'] and closure['all_active_source_bindings_match']
        dump(out/'training_status.json',{'state':'training','epoch':t.epoch+1,'planned_epochs':120,'elapsed_seconds':time.monotonic()-start,'pid':os.getpid(),'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_attempts':t.original_attempts,'genuine_calls':t.actual_genuine_calls,'original_AMP_skips':t.original_skips,'MemAvailable_KiB':mem['MemAvailable'],'known_memory_faults_resolved':False,'memory_health_clearance':False})
    model=YOLO(str(init));model.add_callback('on_fit_epoch_end',progress)
    kwargs={**cfg['common'],**cfg['modalities'][mod],'seed':cfg['seed'],'epochs':120,'patience':0,'device':0,'val':False,'project':str(out),'name':'train','exist_ok':False,'data':str(out/'dataset.yaml'),'save_period':-1,'plots':False}
    try:
        model.train(trainer=make_trainer(out,nc,cfg['modalities'][mod]['imgsz'],a['fit_stems']),**kwargs)
        last=out/'train/weights/last.pt';assert last.is_file()
        with (out/'train/results.csv').open() as fp:results=list(csv.DictReader(fp))
        assert len(results)==120 and [int(v['epoch']) for v in results]==list(range(1,121))
        assert all(math.isfinite(float(v[k])) for v in results for k in v if '_loss' in k)
        with zipfile.ZipFile(last) as archive:assert archive.testzip() is None
        before=last.stat();bhash=digest(last,out/'checkpoint_buffered_capture.pt');dhash=direct_digest(last,out/'checkpoint_direct_capture.pt');after=last.stat()
        stable=(before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
        dump(out/'checkpoint_byte_audit.json',{'bytes':after.st_size,'buffered_SHA':bhash,'direct_SHA':dhash,'stable_inode_size_mtime':stable,'match':bhash==dhash,'CRC_all_members_passed':True})
        assert stable and bhash==dhash,'Preserve checkpoint buffered/direct divergence'
        closure=observer.observe(out,p,'completed');assert closure['all_native_mappings_match'] and closure['all_active_source_bindings_match']
        dump(out/'training_status.json',{'state':'complete','epochs':120,'seconds':time.monotonic()-start,'selected_checkpoint':'last.pt','checkpoint_sha256':digest(last),'checkpoint_CRC_all_members_passed':True,'outer_or_dev_not_used_for_selection':True,'supervision_classes':nc,'known_memory_faults_resolved':False,'memory_health_clearance':False,'human_authorized_training':True})
    except BaseException:
        import traceback
        dump(out/'training_status.json',{'state':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-start,'known_memory_faults_resolved':False,'memory_health_clearance':False});raise
    finally:os.chdir(PROJECT)
    protocol()

def infer(mod,f,arm):
    initial_protocol=protocol();preflight(initial_protocol)
    from PIL import Image
    from pvdefect.geometry import points_for_export
    import torch
    from ultralytics import YOLO
    p=protocol();a=p['folds'][f];out=ROOT/arm/mod/f'fold_{f}';assert read(out/'training_status.json')['state']=='complete';assert not (out/'predictions.json').exists()
    torch.set_num_threads(8);model=YOLO(str(out/'train/weights/last.pt'));assert model.model.model[-1].nc==(1 if arm=='panel_only' else 2)
    cfg=read('configs/round1.json');predictions={};dims={};rejected=[];start=time.monotonic()
    for stem in a['heldout_stems']:
        key=f'train/{mod}/image/{stem}.jpg';image=Path('data/official/9_16_train_set')/key
        with Image.open(image) as im:w,h=im.size
        result=model.predict(str(image),imgsz=cfg['modalities'][mod]['imgsz'],batch=1,conf=.01,iou=.7,max_det=300,retina_masks=True,verbose=False)[0];objects=[]
        assert torch.isfinite(result.boxes.data).all().item()
        if result.masks is not None and result.masks.data.dtype.is_floating_point:
            for mask in result.masks.data:assert torch.isfinite(mask).all().item()
        if result.masks is not None:
            for i,points in enumerate(result.masks.xy):
                assert int(result.boxes.cls[i]) in ([0] if arm=='panel_only' else [0,1])
                try:objects.append({'label':'solar_panel' if arm=='panel_only' else ['solar_panel','hotspot' if mod=='IR' else 'crack'][int(result.boxes.cls[i])],'detector_superclass':arm,'confidence':float(result.boxes.conf[i]),'points':points_for_export(points,w,h)})
                except ValueError as e:rejected.append({'key':key,'index':i,'error':str(e)})
        predictions[key]=objects;dims[key]=[w,h]
        if len(predictions)%50==0:dump(out/'inference_progress.json',{'completed':len(predictions),'total':len(a['heldout_stems']),'seconds':time.monotonic()-start});print('PANEL OOF INFER',mod,f,len(predictions),flush=True)
    dump(out/'predictions.json',{'metadata':{'modality':mod,'fold':f,'arm':arm,'weights_sha256':digest(out/'train/weights/last.pt'),'protocol_sha256':digest(ROOT/'protocol.json'),
        'seconds':time.monotonic()-start,'warning':'Generic panel geometry, not an anomaly classifier or submission'},'dimensions':dims,'predictions':predictions});dump(out/'rejected_geometry.json',rejected)

def pooled(records,t):
    keys=[f'{v}_{t}' for v in ['tp','fp','fn']];tp,fp,fn=(sum(r[k] for r in records) for k in keys)
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}

def evaluate():
    import numpy as np
    from scripts.calibrate_pipeline_oof import matrix
    from scripts.rebuild_phash8_geometry_audit import matches
    from pvdefect.geometry import polygon_from_points
    p=protocol();assert not (ROOT/'geometry_results.json').exists();summary={};allrecords=[]
    for mod,anomaly in [('IR','hotspot'),('EO','crack')]:
        records={a:[] for a in ['control','panel_only']};cut=p['geometry_policy']['common_confidence_by_modality'][mod]
        for f,a in enumerate(p['folds']):
            raw={arm:read(ROOT/arm/mod/f'fold_{f}'/'predictions.json')['predictions'] for arm in ['control','panel_only']}
            assert set(raw['control'])==set(raw['panel_only'])=={f'train/{mod}/image/{s}.jpg' for s in a['heldout_stems']}
            for key in sorted(raw['control']):
                ann=read(f'data/official/9_16_train_set/train/{mod}/label/{Path(key).stem}.json');gg=[polygon_from_points(v['points'],ann['imageWidth'],ann['imageHeight'])[0] for v in ann['shapes']];group=p['group_of_train_stem'][Path(key).stem]
                for arm in records:
                    objects=[v for v in raw[arm][key] if v['confidence']>=cut];ious=matrix([polygon_from_points(v['points'])[0] for v in objects],gg);r={'arm':arm,'modality':mod,'key':key,'group':group,'fold':f,'GT_anomaly':sum(v['label']==anomaly for v in ann['shapes'])}
                    for t in [.5,.75,.9]:
                        pairs=matches(ious,t);r.update({f'tp_{t}':len(pairs),f'fp_{t}':len(objects)-len(pairs),f'fn_{t}':len(gg)-len(pairs),f'anomaly_covered_{t}':sum(ann['shapes'][j]['label']==anomaly for _,j in pairs)})
                    records[arm].append(r);allrecords.append(r)
        bygroup={arm:{g:{k:sum(v[k] for v in vv if v['group']==g) for k in ['GT_anomaly']+[f'{s}_{t}' for t in [.5,.75,.9] for s in ['tp','fp','fn','anomaly_covered']]} for g in sorted({v['group'] for v in vv})} for arm,vv in records.items()}
        metric={arm:{str(t):pooled(vv,t) for t in [.5,.75,.9]} for arm,vv in records.items()};folds={arm:[{str(t):pooled([v for v in vv if v['fold']==f],t) for t in [.5,.75,.9]} for f in range(3)] for arm,vv in records.items()}
        groups=sorted(bygroup['control']);rng=np.random.default_rng(20261001);diff=[]
        for _ in range(10000):
            ix=rng.integers(len(groups),size=len(groups));diff.append(pooled([bygroup['panel_only'][groups[i]] for i in ix],.75)['f1']-pooled([bygroup['control'][groups[i]] for i in ix],.75)['f1'])
        lower,upper=np.quantile(diff,[.025,.975]);b=metric['control'];c=metric['panel_only']
        checks={'mean_F1_gain':np.mean([c[str(t)]['f1'] for t in [.5,.75]])>=np.mean([b[str(t)]['f1'] for t in [.5,.75]])+.03,
            'worst_fold_noninferior':all(cc['0.75']['f1']>=bb['0.75']['f1']-.02 for bb,cc in zip(folds['control'],folds['panel_only'])),
            'precision_noninferior':c['0.75']['precision']>=b['0.75']['precision']-.01,'anomaly_geometry_recall_noninferior':sum(v['anomaly_covered_0.75'] for v in records['panel_only'])>=sum(v['anomaly_covered_0.75'] for v in records['control']),
            'paired_group_CI_nonnegative':lower>=0}
        summary[mod]={'metrics':metric,'folds':folds,'by_group':bygroup,'group_bootstrap_F1_gain_075_CI':[float(lower),float(upper)],'geometry_acceptance_checks':{k:bool(v) for k,v in checks.items()},'geometry_qualified':all(checks.values()),
            'warning':'Panel-only geometry diagnosis, not a full anomaly classifier, official TIoU/TEXT or submission qualification.'}
    dump(ROOT/'geometry_results.json',summary);dump(ROOT/'geometry_per_image.json',allrecords);print('PANEL ONLY GEOMETRY EVALUATED',json.dumps({m:{'qualified':v['geometry_qualified'],'metrics':v['metrics']} for m,v in summary.items()}),flush=True)

def verify():
    p=protocol();records=[]
    for arm in ['control','panel_only']:
        for mod in ['IR','EO']:
            seen=set()
            for f,a in enumerate(p['folds']):
                out=ROOT/arm/mod/f'fold_{f}';s=read(out/'training_status.json');assert s['state']=='complete' and s['epochs']==120 and s['supervision_classes']==(1 if arm=='panel_only' else 2);assert digest(out/'train/weights/last.pt')==s['checkpoint_sha256']
                manifest=read(out/'training_manifest.json');assert manifest['initial_checkpoint_sha256']==p['detector']['initial_checkpoint_sha256']
                with (out/'train/results.csv').open() as fp:rows=list(csv.DictReader(fp))
                assert len(rows)==120 and [int(v['epoch']) for v in rows]==list(range(1,121));assert all(math.isfinite(float(v[k])) for v in rows for k in v if '_loss' in k)
                pred=read(out/'predictions.json');assert pred['metadata']['weights_sha256']==s['checkpoint_sha256'];keys={Path(k).stem for k in pred['predictions']};assert keys==set(a['heldout_stems']) and not seen.intersection(keys);seen.update(keys)
                records.append({'modality':mod,'fold':f,'arm':arm,'epochs':120,'heldout_images':len(keys),'weights_sha256':s['checkpoint_sha256'],'training_seconds':s['seconds']})
            assert seen==set(p['group_of_train_stem'])
    assert len(records)==12 and (ROOT/'geometry_results.json').exists();dump(ROOT/'verification.json',{'all_checks_passed':True,'records':records,'new_dev_test_lockbox_evaluated':False,'complete_classifier_evaluated':False});print('PAIRED PANEL TWELVE FITS VERIFIED',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','train','infer','evaluate','verify']);ap.add_argument('--modality',choices=['IR','EO']);ap.add_argument('--fold',type=int);ap.add_argument('--arm',choices=['control','panel_only']);a=ap.parse_args()
    if a.action in ['train','infer']:globals()[a.action](a.modality,a.fold,a.arm)
    else:globals()[a.action]()
