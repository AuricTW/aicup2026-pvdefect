"""Fresh paired train-group CV, authorized with unresolved historical memory faults.

No historical model is resumed. The human authorization replaces only the
old requirement to declare prior memory faults resolved; model/data/CV gates stay.
"""
import argparse,copy,csv,datetime,hashlib,importlib.util,json,math,os,shutil,subprocess,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from scripts.guarded_stable_training_execution_v1 import make_trainer,FiniteGenuineCallsBoundReached
PROJECT=Path.cwd().resolve()
ROOT=PROJECT/'runs/rebuild_g4_stable_content_roi_paired_cv_phash8_v1'
REFERENCE=PROJECT/'runs/rebuild_g2_panel_only_paired_cv_phash8_v4'
BASE=ROOT
PREP=PROJECT/'runs/rebuild_g4_stable_content_roi_preparation_20261007_v1'
from scripts.rebuild_content_roi_core_v2 import points_to_original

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

def preflight(p):
    assert p['known_memory_faults_resolved'] is False and p['memory_health_clearance'] is False
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id'] and os.getuid()==1000
    mem=dict((k,int(v.split()[0])) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines()))
    assert mem['MemTotal']==p['guest_MemTotal_KiB'] and os.cpu_count()==16
    assert os.environ.get('RANK','-1')=='-1' and os.environ.get('LOCAL_RANK','-1')=='-1' and os.environ.get('WORLD_SIZE','1')=='1'
    assert mem['MemAvailable']>=40*1024**2 and mem['SwapTotal']-mem['SwapFree']<=1024
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version,memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
    assert [x.strip() for x in gpu[:3]]==[p['GPU_UUID'],'595.91.07','24564'] and int(gpu[3])>=22*1024
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();assert not clients,clients
    for service in ['gdm','nvidia-persistenced']:assert subprocess.check_output(['systemctl','is-active',service],text=True).strip()=='active'
    assert all(x in Path('/proc/modules').read_text().split() for x in ['nvidia','nvidia_uvm','nvidia_modeset','nvidia_drm'])
    return {'boot_id':p['boot_id'],'MemTotal_KiB':mem['MemTotal'],'MemAvailable_KiB':mem['MemAvailable'],'gpu_fields':gpu,'compute_clients':clients,'known_memory_faults_resolved':False,'memory_health_clearance':False,'training_authorized_by_human':True}

def protocol(diagnostic=False):
    p=read(ROOT/('bounded_smoke_protocol.json' if diagnostic else 'protocol.json'))
    assert p['known_memory_faults_resolved'] is False and p['memory_health_clearance'] is False
    assert p['formal_training_allowed'] is (not diagnostic)
    for field in ['frozen_inputs_sha256','train_source_sha256','derived_label_sha256','derived_image_sha256','original_derived_label_sha256']:
        for q,s in p[field].items():assert digest(PROJECT/q)==s,q
    return p

def prepare():
    assert not (ROOT/'bounded_smoke_protocol.json').exists()
    p=read(REFERENCE/'protocol.json');data=read(ROOT/'data_preparation_verification.json');sources=read(ROOT/'derived_sources.json')
    local=read(PREP/'Windows_independent_paired_data_verification_v1.json')
    assert local['all_independent_checks_passed'] and local['frames']==2500
    assert data['complete'] and data['frames']==2500 and data['all_native_decode_slice_matches'] and data['all_polygon_roundtrip_passed'] and data['GT_used_to_choose_crop'] is False
    assert data['policy_source_SHA']==digest(PROJECT/'scripts/rebuild_content_roi_core_v2.py')
    proof_names=['independent_memory16_proof_v1.json','independent_memory32_proof_v1.json','independent_byte_proof_v1.json','independent_GPU_proof_v1.json']
    proofs=[read(PREP/n) for n in proof_names];boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert all(v['independent_checks_passed'] and v['boot_id']==boot for v in proofs)
    assert read(PREP/'independent_CIoU_GPU_fixture_proof_v2.json')['all_checks_passed']
    for row in sources['source_checks']:assert digest(PROJECT/row['path'])==row['SHA']
    for field in ['derived_image_sha256','derived_label_sha256']:
        for name,sha in sources[field].items():assert digest(PROJECT/name)==sha
    for name,sha in p['train_source_sha256'].items():assert digest(PROJECT/name)==sha
    (ROOT/'resources').mkdir();(ROOT/'inputs').mkdir()
    for name in ['human_training_authorization.json','native_inventory.json','all_visible_distribution_RECORDs_v1.json','settings_seed_LF.json']:
        shutil.copyfile(REFERENCE/'inputs'/name,ROOT/'inputs'/name)
    assert read(ROOT/'inputs/human_training_authorization.json')['allow_prior_unresolved_memory_history'] is True
    for name in ['G2_loader_observation_v1.py','yolo11n.pt','yolo11m-seg.pt']:shutil.copyfile(REFERENCE/'resources'/name,ROOT/'resources'/name)
    assert digest(ROOT/'resources/yolo11m-seg.pt')=='eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf'
    assert direct_digest(ROOT/'resources/yolo11m-seg.pt')==digest(ROOT/'resources/yolo11m-seg.pt')
    mem=dict((k,int(v.split()[0])) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines()))
    p.update(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),purpose='Fresh paired fullPNG control and image-only ROI, common FP32 bbox geometry and original AMP',guest_root=str(ROOT),boot_id=boot,guest_MemTotal_KiB=mem['MemTotal'],main_factor='image-only native content ROI; common lossless PNG encoding and FP32 bbox regression interface in both new arms',baseline_root=str(ROOT),historical_reference_root=str(REFERENCE),baseline_controls=[],derived_label_sha256=sources['derived_label_sha256'],derived_image_sha256=sources['derived_image_sha256'],native_ROI_data_summary=data,known_memory_faults_resolved=False,memory_health_clearance=False,formal_training_allowed=False,full_pipeline_dev_authorized=False)
    p['detector'].update(initial_checkpoint=str((ROOT/'resources/yolo11m-seg.pt').relative_to(PROJECT)),paired_supervision_classes={'control':2,'roi':2})
    p['geometry_policy']['candidate_and_reference']='Two NEW common-FP32 bbox models, original2class/config/init; fullPNG control vs ROI PNG. Historical FP16/G2 weights are not the paired reference.'
    bound=[Path(__file__).resolve(),PROJECT/'scripts/rebuild_content_roi_core_v2.py',PROJECT/'scripts/prepare_stable_content_roi_pair_v1.py',PROJECT/'scripts/guarded_training_execution_v2.py',PROJECT/'scripts/guarded_stable_training_execution_v1.py',PROJECT/'scripts/stable_bbox_regression_fp32_v1.py',PROJECT/'scripts/run_stable_content_roi_job_v2.py',PROJECT/'scripts/rebuild_phash8_geometry_audit.py',PROJECT/'scripts/calibrate_pipeline_oof.py',PROJECT/'pvdefect/geometry.py',PROJECT/'configs/round1.json',REFERENCE/'protocol.json',ROOT/'roi_manifest.json',ROOT/'derived_sources.json',ROOT/'data_preparation_verification.json',ROOT/'roi_boxes_for_inference.json',PREP/'Windows_independent_paired_data_verification_v1.json',PREP/'independent_CIoU_GPU_fixture_proof_v2.json']
    bound+=list((ROOT/'inputs').glob('*'))+list((ROOT/'resources').glob('*'))+[PREP/n for n in proof_names]
    p['frozen_inputs_sha256']={str(q.relative_to(PROJECT)):digest(q) for q in bound}
    dump(ROOT/'bounded_smoke_protocol.json',p);preflight(p);print('G4 BOUNDED_SMOKE_PREPARED_NOT_FORMAL_TRAINING',flush=True)

def freeze():
    assert not (ROOT/'protocol.json').exists();p=protocol(diagnostic=True)
    smoke=read(PREP/'Windows_independent_bounded_smoke_verification_v1.json');assert smoke['all_checks_passed'] and smoke['genuine_calls']==12 and smoke['combinations']==4
    for mod in ['IR','EO']:
        for arm in ['control','roi']:
            out=ROOT/'bounded_smoke'/arm/mod;s=read(out/'bounded_smoke_result.json');assert s['complete'] and s['genuine_calls']==3 and s['original_attempts']<=20 and s['full_epochs']==0
    p.update(formal_training_allowed=True,bounded_smoke_independently_verified=True,fixed_last_epochs=120)
    p['frozen_inputs_sha256'][str((PREP/'Windows_independent_bounded_smoke_verification_v1.json').relative_to(PROJECT))]=digest(PREP/'Windows_independent_bounded_smoke_verification_v1.json')
    dump(ROOT/'protocol.json',p);stages=[]
    for mod in ['IR','EO']:
        for arm in ['control','roi']:
            for f in range(3):
                for action in ['train','infer']:
                    stages.append({'name':f'{mod}_{arm}_fold{f}_{action}','argv':['.venv-round7/bin/python','-B','-X',f'pycache_prefix={ROOT}/runtime_bytecode/{mod}_{arm}_{f}_{action}','-u','-m','scripts.rebuild_stable_content_roi_cv_v2',action,'--modality',mod,'--fold',str(f),'--arm',arm]})
    for action in ['evaluate','verify']:stages.append({'name':f'stable_content_roi_geometry_{action}','argv':['.venv-round7/bin/python','-B','-u','-m','scripts.rebuild_stable_content_roi_cv_v2',action]})
    assert len(stages)==26
    dump(ROOT/'job_plan.json',{'stages':stages,'protocol_sha256':digest(ROOT/'protocol.json'),'known_memory_faults_resolved':False,'memory_health_clearance':False,'human_authorized_training':True,'model_training_epochs':1440,'old_model_resume':False,'both_arms_fresh_common_FP32_bbox':True,'single_modeling_factor':'content_ROI','no_automatic_dev_or_submission':True})
    print('G4 TWELVE_FRESH_FITS_FROZEN',digest(ROOT/'protocol.json'),flush=True)

def verify():
    p=protocol();records=[]
    for mod in ['IR','EO']:
        for arm in ['control','roi']:
            seen=set()
            for f,a in enumerate(p['folds']):
                out=ROOT/arm/mod/f'fold_{f}';status=read(out/'training_status.json');pred=read(out/'predictions.json')
                assert status['state']=='complete' and status['epochs']==120 and status['selected_checkpoint']=='last.pt'
                assert digest(out/'train/weights/last.pt')==status['checkpoint_sha256']==pred['metadata']['weights_sha256']
                expected={f'train/{mod}/image/{s}.jpg' for s in a['heldout_stems']}
                assert set(pred['predictions'])==expected and not seen.intersection(expected);seen.update(expected)
                assert pred['metadata']['original_global_coordinates'] is True
                forwards=[json.loads(v) for v in (out/'all_forward_losses.jsonl').read_text().splitlines()]
                batches=read(out/'actual_loader_and_AMP_setup.json')['loader_batches'];assert len(forwards)==120*batches and all(v['all_finite'] for v in forwards)
                assert all(v['bbox_precision']['last_geometry_dtypes']==['torch.float32','torch.float32'] for v in forwards)
                records.append({'modality':mod,'fold':f,'arm':arm,'epochs':120,'heldout_images':len(expected),'weights_SHA':status['checkpoint_sha256'],'training_seconds':status['seconds'],'finite_forward_batches':len(forwards)})
            assert len(seen)==625
    assert len(records)==12 and read(ROOT/'class_proxy_results.json')['complete_pipeline_evaluated'] is False
    dump(ROOT/'verification.json',{'all_checks_passed':True,'records':records,'new_dev_test_lockbox_evaluated':False,'complete_style_text_pipeline_evaluated':False,'known_memory_faults_resolved':False,'memory_health_clearance':False})
    print('G4 TWELVE_FULL_FITS_1440EPOCHS_VERIFIED_INDEPENDENT_VERIFICATION_PENDING',flush=True)


def train(mod,f,arm,diagnostic=False):
    p=protocol(diagnostic=diagnostic);pf=preflight(p);a=p['folds'][f];out=(ROOT/'bounded_smoke'/arm/mod if diagnostic else ROOT/arm/mod/f'fold_{f}');assert not out.exists();out.mkdir(parents=True)
    cfg=read(PROJECT/'configs/round1.json');init=PROJECT/p['detector']['initial_checkpoint'];assert digest(init)==p['detector']['initial_checkpoint_sha256']
    paths=[str(ROOT/'derived'/arm/mod/'images'/f'{s}.png') for s in a['fit_stems']];fit=out/'fit.txt';fit.write_text('\n'.join(paths)+'\n',encoding='utf8')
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
    torch.set_num_threads(8);start=time.monotonic();nc=2
    from scripts.stable_bbox_regression_fp32_v1 import install
    precision=install()
    dump(out/'training_manifest.json',{'pid':os.getpid(),'modality':mod,'fold':f,'arm':arm,'protocol_sha256':digest(ROOT/('bounded_smoke_protocol.json' if diagnostic else 'protocol.json')),'fit_list_sha256':digest(fit),'initial_checkpoint_sha256':digest(init),'fit_groups':a['fit_groups'],'heldout_groups':a['heldout_groups'],'torch':torch.__version__,'ultralytics':ultralytics.__version__,'gpu':torch.cuda.get_device_name(0),'supervision_classes':nc,'preflight':pf,'known_memory_faults_resolved':False,'memory_health_clearance':False,'human_authorized_training':True,'bounded_diagnostic_only':diagnostic})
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
    if diagnostic:kwargs['save']=False
    try:
        model.train(trainer=make_trainer(out,nc,cfg['modalities'][mod]['imgsz'],a['fit_stems'],precision,diagnostic_genuine_bound=3 if diagnostic else None),**kwargs)
        assert not diagnostic,'Unexpected full train return from bounded smoke'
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
    except FiniteGenuineCallsBoundReached:
        assert diagnostic and model.trainer.actual_genuine_calls==3 and model.trainer.original_attempts<=20
        closure=observer.observe(out,p,'bounded_complete');assert closure['all_native_mappings_match'] and closure['all_active_source_bindings_match']
        dump(out/'bounded_smoke_result.json',{'complete':True,'genuine_calls':3,'original_attempts':model.trainer.original_attempts,'original_AMP_skips':model.trainer.original_skips,'full_epochs':0,'modality':mod,'arm':arm,'precision':precision,'seconds':time.monotonic()-start,'new_model_selection_allowed':False,'legacy_hardware_health':False})
        print('THREE_FINITE_GENUINE_CALLS_COMPLETE',mod,arm,model.trainer.original_attempts,flush=True)
    except BaseException:
        import traceback
        dump(out/'training_status.json',{'state':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-start,'known_memory_faults_resolved':False,'memory_health_clearance':False});raise
    finally:os.chdir(PROJECT)
    protocol(diagnostic=diagnostic)

def infer(mod,f,arm):
    initial_protocol=protocol();preflight(initial_protocol)
    out=ROOT/arm/mod/f'fold_{f}'
    private=out/'private_inference_config/Ultralytics/settings.json';private.parent.mkdir(parents=True)
    private.write_bytes((ROOT/'inputs/settings_seed_LF.json').read_bytes());os.environ['YOLO_CONFIG_DIR']=str(private.parent.parent);os.environ['WANDB_MODE']='disabled'
    assert os.environ.get('PYTHONDONTWRITEBYTECODE')=='1' and not Path(__import__('sys').pycache_prefix).exists()
    from PIL import Image
    from pvdefect.geometry import points_for_export
    import torch
    from ultralytics import YOLO
    p=protocol();boxes=read(ROOT/'roi_boxes_for_inference.json')['boxes'][arm];a=p['folds'][f];out=ROOT/arm/mod/f'fold_{f}';assert read(out/'training_status.json')['state']=='complete';assert not (out/'predictions.json').exists()
    torch.set_num_threads(8);model=YOLO(str(out/'train/weights/last.pt'));assert model.model.model[-1].nc==(1 if arm=='panel_only' else 2)
    helper=ROOT/'resources/G2_loader_observation_v1.py';spec=importlib.util.spec_from_file_location('frozen_inference_loader_observer',helper);observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)
    cfg=read('configs/round1.json');predictions={};dims={};rejected=[];start=time.monotonic()
    for stem in a['heldout_stems']:
        key=f'train/{mod}/image/{stem}.jpg';image=Path('data/official/9_16_train_set')/key
        with Image.open(image) as im:w,h=im.size
        crop=boxes[key];crop_image=PROJECT/crop['derived_image'];assert crop['original_size']==[w,h]
        result=model.predict(str(crop_image),imgsz=cfg['modalities'][mod]['imgsz'],batch=1,conf=.01,iou=.7,max_det=300,retina_masks=True,verbose=False)[0];objects=[]
        assert tuple(result.orig_shape)==(crop['box'][3]-crop['box'][1],crop['box'][2]-crop['box'][0]), 'ROI native shape/global mapping mismatch'
        assert torch.isfinite(result.boxes.data).all().item()
        if result.masks is not None and result.masks.data.dtype.is_floating_point:
            for mask in result.masks.data:assert torch.isfinite(mask).all().item()
        if result.masks is not None:
            for i,points in enumerate(result.masks.xy):
                assert int(result.boxes.cls[i]) in ([0] if arm=='panel_only' else [0,1])
                try:objects.append({'label':'solar_panel' if arm=='panel_only' else ['solar_panel','hotspot' if mod=='IR' else 'crack'][int(result.boxes.cls[i])],'detector_superclass':arm,'confidence':float(result.boxes.conf[i]),'points':points_for_export(points_to_original(points,crop['box'],w,h),w,h)})
                except ValueError as e:rejected.append({'key':key,'index':i,'error':str(e)})
        predictions[key]=objects;dims[key]=[w,h]
        if len(predictions)%50==0:dump(out/'inference_progress.json',{'completed':len(predictions),'total':len(a['heldout_stems']),'seconds':time.monotonic()-start});print('PANEL OOF INFER',mod,f,len(predictions),flush=True)
    closure=observer.observe(out,p,'inference_completed');assert closure['all_native_mappings_match'] and closure['all_active_source_bindings_match']
    assert read(private)==read(ROOT/'inputs/settings_seed_LF.json')
    dump(out/'predictions.json',{'metadata':{'modality':mod,'fold':f,'arm':arm,'weights_sha256':digest(out/'train/weights/last.pt'),'protocol_sha256':digest(ROOT/'protocol.json'),
        'seconds':time.monotonic()-start,'original_global_coordinates':True,'image_only_boxes_SHA':digest(ROOT/'roi_boxes_for_inference.json'),'warning':'Content ROI geometry/direct labels; no complete classifier/style/text submission qualification'},'dimensions':dims,'predictions':predictions});dump(out/'rejected_geometry.json',rejected)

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
        records={a:[] for a in ['control','roi']};cut=p['geometry_policy']['common_confidence_by_modality'][mod]
        for f,a in enumerate(p['folds']):
            raw={arm:read((BASE if arm=='control' else ROOT)/arm/mod/f'fold_{f}'/'predictions.json')['predictions'] for arm in ['control','roi']}
            assert set(raw['control'])==set(raw['roi'])=={f'train/{mod}/image/{s}.jpg' for s in a['heldout_stems']}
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
            ix=rng.integers(len(groups),size=len(groups));diff.append(pooled([bygroup['roi'][groups[i]] for i in ix],.75)['f1']-pooled([bygroup['control'][groups[i]] for i in ix],.75)['f1'])
        lower,upper=np.quantile(diff,[.025,.975]);b=metric['control'];c=metric['roi']
        checks={'mean_F1_gain':np.mean([c[str(t)]['f1'] for t in [.5,.75]])>=np.mean([b[str(t)]['f1'] for t in [.5,.75]])+.03,
            'worst_fold_noninferior':all(cc['0.75']['f1']>=bb['0.75']['f1']-.02 for bb,cc in zip(folds['control'],folds['roi'])),
            'precision_noninferior':c['0.75']['precision']>=b['0.75']['precision']-.01,'anomaly_geometry_recall_noninferior':sum(v['anomaly_covered_0.75'] for v in records['roi'])>=sum(v['anomaly_covered_0.75'] for v in records['control']),
            'paired_group_CI_nonnegative':lower>=0}
        summary[mod]={'metrics':metric,'folds':folds,'by_group':bygroup,'group_bootstrap_F1_gain_075_CI':[float(lower),float(upper)],'geometry_acceptance_checks':{k:bool(v) for k,v in checks.items()},'geometry_qualified':all(checks.values()),
            'warning':'Native content ROI geometry diagnosis, not a full anomaly classifier, official TIoU/TEXT or submission qualification.'}
    classification_proxy();dump(ROOT/'geometry_results.json',summary);dump(ROOT/'geometry_per_image.json',allrecords);print('CONTENT ROI GEOMETRY EVALUATED',json.dumps({m:{'qualified':v['geometry_qualified'],'metrics':v['metrics']} for m,v in summary.items()}),flush=True)


def classification_proxy():
    import numpy as np
    from scripts.calibrate_pipeline_oof import matrix
    from scripts.rebuild_phash8_geometry_audit import matches
    from pvdefect.geometry import polygon_from_points
    p=protocol();records=[];summary={}
    for mod,anomaly in [('IR','hotspot'),('EO','crack')]:
        labels=['solar_panel',anomaly];cut=p['geometry_policy']['common_confidence_by_modality'][mod]
        for f,a in enumerate(p['folds']):
            raw={arm:read((BASE if arm=='control' else ROOT)/arm/mod/f'fold_{f}'/'predictions.json')['predictions'] for arm in ['control','roi']}
            for key in sorted(raw['control']):
                ann=read(PROJECT/f'data/official/9_16_train_set/train/{mod}/label/{Path(key).stem}.json');group=p['group_of_train_stem'][Path(key).stem]
                for arm in ['control','roi']:
                    objects=[o for o in raw[arm][key] if o['confidence']>=cut]
                    for label in labels:
                        pred=[polygon_from_points(o['points'])[0] for o in objects if o['label']==label];gt=[polygon_from_points(s['points'],ann['imageWidth'],ann['imageHeight'])[0] for s in ann['shapes'] if s['label']==label];v=matrix(pred,gt)
                        row={'modality':mod,'fold':f,'arm':arm,'key':key,'group':group,'label':label,'GT':len(gt)}
                        for t in [.5,.75,.9]:
                            n=len(matches(v,t));row.update({f'tp_{t}':n,f'fp_{t}':len(pred)-n,f'fn_{t}':len(gt)-n})
                        records.append(row)
        vv=[r for r in records if r['modality']==mod];bygroup={};metric={}
        for arm in ['control','roi']:
            aa=[r for r in vv if r['arm']==arm];metric[arm]={label:{str(t):pooled([r for r in aa if r['label']==label],t) for t in [.5,.75,.9]} for label in labels}
            bygroup[arm]={g:{label:{str(t):pooled([r for r in aa if r['group']==g and r['label']==label],t) for t in [.5,.75,.9]} for label in labels} for g in sorted({r['group'] for r in aa})}
        summary[mod]={'class_metrics':metric,'by_group':bygroup,'warning':'Direct2class detector at original common cut; classifier/style/text/R1 full pipeline gate not evaluated. Not official TIoU.'}
    dump(ROOT/'class_proxy_results.json',{'results':summary,'complete_pipeline_evaluated':False,'train_pipeline_gates_passed':False,'dev_allowed':False,'official_score_available':False});dump(ROOT/'class_proxy_per_image.json',records)
    print('G4 DIRECT CLASS PROXY DIAGNOSIS COMPLETE; NO TEXT OR FULL PIPELINE CLAIM',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','smoke','freeze','train','infer','evaluate','verify']);ap.add_argument('--modality',choices=['IR','EO']);ap.add_argument('--fold',type=int);ap.add_argument('--arm',choices=['control','roi']);a=ap.parse_args()
    if a.action=='smoke':train(a.modality,0,a.arm,diagnostic=True)
    elif a.action in ['train','infer']:globals()[a.action](a.modality,a.fold,a.arm)
    else:globals()[a.action]()
