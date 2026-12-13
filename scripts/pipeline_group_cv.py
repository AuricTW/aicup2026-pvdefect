"""Independent train-group detector CV and one-factor panel-routing experiments.

All folds train from COCO weights for 120 fixed epochs and export last.pt.
Outer heldout images are never passed to the Ultralytics training/val loader.
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from scripts.prepare_experiment import MOD_CLASSES, dump, digest

ROOT = Path('runs/round7_20260930_complete_pipeline_cv_v3')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def active_protocol_path():
    amended=ROOT/'protocol_implementation_fix_v1.json'
    return amended if amended.exists() else ROOT/'protocol.json'


def protocol():
    p = read(active_protocol_path())
    for name, sha in p['frozen_inputs_sha256'].items():
        assert digest(name) == sha, name
    return p


def photographic_gray(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('L'),dtype=np.float32)/255.


def folder(mod, fold):
    return ROOT/mod/f'fold_{fold}'


def freeze():
    assert not (ROOT/'protocol.json').exists()
    split = read('artifacts/split_grouped_v1.json')
    train = set(split['partitions']['train'])
    group_of = {s: g for g, ss in split['groups'].items() for s in ss}
    m = read('runs/round5_20260930_ir_late_fusion/train_manifest.json')
    folds = m['outer_folds']
    fold_of = {g: f for f, entry in enumerate(folds) for g in entry['heldout_groups']}
    # Annotation-free train groups were absent from ROI folds. Assign only those
    # groups by a fixed hash, before any model fitting, without image inspection.
    for s in sorted(train):
        g = group_of[s]
        if g not in fold_of:
            fold_of[g] = int(hashlib.sha256(('20260930:'+g).encode()).hexdigest(), 16) % 3
    assignments = []
    for f in range(3):
        held = sorted(s for s in train if fold_of[group_of[s]] == f)
        fit = sorted(train-set(held))
        fit_groups = sorted({group_of[s] for s in fit})
        held_groups = sorted({group_of[s] for s in held})
        assert not set(fit_groups)&set(held_groups)
        assert set(fit)|set(held) == train
        assignments.append({'fold': f, 'fit_stems': fit, 'heldout_stems': held,
                            'fit_groups': fit_groups, 'heldout_groups': held_groups})
    assert sorted(s for a in assignments for s in a['heldout_stems']) == sorted(train)
    inputs = ['configs/round1.json', 'configs/round5.json',
              'artifacts/split_grouped_v1.json',
              'runs/round2_20260929/roi_manifest.json',
              'runs/round2_20260929/features.npy',
              'runs/round3_20260930_ir_recall/features/train_roi224_context17.npy',
              'runs/round4_20260930_ir_thermal/features/train_thermal.npy',
              'runs/round4_20260930_ir_thermal/protocol.json',
              'runs/round5_20260930_ir_late_fusion/train_manifest.json',
              'runs/round5_20260930_ir_late_fusion/nested_cv.json',
              'runs/round5_20260930_ir_late_fusion/selection.json',
              'runs/round1_20260929_geometry_v2/IR/proxy_report.json',
              'runs/round1_20260929_geometry_v2/EO/proxy_report.json',
              'scripts/pipeline_group_cv.py', 'pvdefect/panel_routing.py',
              'pvdefect/roi.py', 'pvdefect/thermal.py', 'pvdefect/geometry.py',
              'pvdefect/round5.py', 'pvdefect/round4.py', 'pvdefect/round3.py',
              'scripts/extract_round2.py', 'scripts/run_experiment_job.py',
              'pvdefect/proxy.py', 'tests/test_panel_routing.py',
              'scripts/runtime_integrity_probe.py',
              'runs/round7_runtime_repair/integrity_probe.json']
    p = {'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'data_boundary': 'train-only grouped CV. Original dev conditional once. Consumed lockbox and official test excluded.',
         'folds': assignments, 'group_of_train_stem': {s:group_of[s] for s in sorted(train)},
         'detector': {'epochs':120, 'patience':0, 'checkpoint':'last.pt',
                      'validation':'fit images only; val=False; final fit validation not used for selection',
                      'initial_checkpoint':'checkpoints/yolo11m-seg.pt',
                      'initial_checkpoint_sha256':'679f733bbbd850149dd663950e17b9161aebe7b040c28856a0744a2d2392972d'},
         'arms': {'IR': {'id':'round7_IR_all_panel_routing', 'main_factor':'R5 classifier applied to eligible normal as well as anomaly proposals',
                         'heads':'unchanged R5 C100 semantic OR C10 thermal; per-fold inner train calibration reused',
                         'baseline':'same OOF detector and R5 anomaly-only verification'},
                  'EO': {'id':'round8_EO_all_panel_routing', 'main_factor':'apply fixed EO DINO C10 classifier to eligible panel proposals',
                         'heads':'fixed historical C10, threshold .5; refit on outer fit GT only',
                         'baseline':'same OOF detector, frozen R1 confidence selection'}},
         'inference': {'confidence':.01, 'iou':.7, 'max_det':300, 'anomaly_floor':.1},
         'cv_acceptance': {'mean_macro_f1_delta_50_75_at_least':.03,
                           'anomaly_precision_75_at_least':.7,
                           'anomaly_recall_75_drop_at_most':0,
                           'normal_f1_75_drop_at_most':.005,
                           'every_fold_macro_f1_75_drop_at_most':.02,
                           'paired_group_macro_f1_75_ci95_lower_at_least':0},
         'dev_acceptance': {'anomaly_fn_at_most':{'IR':1,'EO':0},
                            'anomaly_fp_below':{'IR':8,'EO':2},
                            'normal_f1_75_drop_at_most':.001,
                            'paired_group_anomaly_f1_75_ci95_lower_at_least':0,
                            'positive_group_recall_drop_at_most':0},
         'warning': 'Development protocol is historically selection-biased; image groups are heuristic. EO 193/233 cracks lie in one train group. Local polygon F1 is not official TIoU.',
         'runtime_recovery': 'Both previous startups failed before epoch 1. Original bytecode and Torch CPU/CUDA library RECORD hashes failed. Independent .venv-round7 has freshly downloaded official Torch 2.8.0+cu128 and Torchvision 0.23.0+cu128, verified RECORD and actual CUDA ops, independent bytecode cache. Original environments and failed v1/v2 sources/logs preserved. No claim that past predictions were corrupt.',
         'frozen_inputs_sha256': {name:digest(name) for name in inputs}}
    dump(ROOT/'protocol.json', p)
    stages = []
    for mod in ['IR','EO']:
        for f in range(3):
            for action in ['train','infer','features']:
                py = '.venv-round7/bin/python'
                stages.append({'name':f'{mod}_fold_{f}_{action}', 'argv':[py,'-m','scripts.pipeline_group_cv',action,'--modality',mod,'--fold',str(f)]})
        stages.append({'name':f'{mod}_evaluate', 'argv':['.venv-round7/bin/python','-m','scripts.pipeline_group_cv','evaluate','--modality',mod]})
    dump(ROOT/'job_plan.json', {'stages':stages, 'protocol_sha256':digest(ROOT/'protocol.json')})
    print('FROZEN', digest(ROOT/'protocol.json'), [(len(a['fit_stems']),len(a['heldout_stems'])) for a in assignments], flush=True)


def train(mod, f):
    p=protocol(); a=p['folds'][f]; out=folder(mod,f)
    assert not (out/'training_status.json').exists()
    cfg=read('configs/round1.json'); init=Path(p['detector']['initial_checkpoint'])
    assert digest(init)==p['detector']['initial_checkpoint_sha256']
    fit_paths=[str((Path('data/derived/grouped_v1')/mod/'images'/(s+'.jpg')).resolve()) for s in a['fit_stems']]
    assert all(Path(s).is_file() for s in fit_paths)
    out.mkdir(parents=True,exist_ok=True)
    fit_list=out/'fit.txt'; fit_list.write_text('\n'.join(fit_paths)+'\n',encoding='utf8')
    dump(out/'dataset.yaml', {'path':str(Path('.').resolve()), 'train':str(fit_list.resolve()),
                            'val':str(fit_list.resolve()), 'names':dict(enumerate(MOD_CLASSES[mod]))})
    os.environ.setdefault('YOLO_CONFIG_DIR',str(Path('.yolo_config').resolve()))
    os.environ.setdefault('WANDB_MODE','disabled')
    import torch,ultralytics
    from ultralytics import YOLO,settings
    assert torch.cuda.is_available()
    settings.update({'sync':False,'wandb':False,'clearml':False,'comet':False,'mlflow':False,'neptune':False})
    torch.set_num_threads(8)
    start=time.monotonic()
    dump(out/'training_manifest.json', {'pid':os.getpid(), 'modality':mod,'fold':f,
        'protocol_sha256':digest(active_protocol_path()), 'fit_list_sha256':digest(fit_list),
        'initial_checkpoint_sha256':digest(init), 'fit_groups':a['fit_groups'],
        'heldout_groups':a['heldout_groups'], 'torch':torch.__version__,
        'ultralytics':ultralytics.__version__, 'gpu':torch.cuda.get_device_name(0)})
    model=YOLO(str(init))
    def progress(t):
        dump(out/'training_status.json', {'state':'training','epoch':t.epoch+1,'planned_epochs':120,
             'elapsed_seconds':time.monotonic()-start,'pid':os.getpid(),
             'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    model.add_callback('on_fit_epoch_end',progress)
    try:
        model.train(**{**cfg['common'],**cfg['modalities'][mod], 'seed':cfg['seed'],
                       'epochs':120,'patience':0,'device':0,'val':False,
                       'project':str(out.resolve()),'name':'train','exist_ok':False,
                       'data':str((out/'dataset.yaml').resolve()),'save_period':-1,'plots':False})
        last=out/'train/weights/last.pt'
        assert last.is_file()
        import csv
        with (out/'train/results.csv').open() as fp: results=list(csv.DictReader(fp))
        assert len(results)==120, len(results)
        dump(out/'training_status.json', {'state':'complete','epochs':120,'seconds':time.monotonic()-start,
             'selected_checkpoint':'last.pt','checkpoint_sha256':digest(last),
             'validation_not_used_for_selection':True})
    except BaseException:
        import traceback
        dump(out/'training_status.json', {'state':'failed','traceback':traceback.format_exc(),'seconds':time.monotonic()-start})
        raise


def infer(mod, f):
    p=protocol();a=p['folds'][f];out=folder(mod,f)
    assert not (out/'predictions.json').exists()
    assert read(out/'training_status.json')['state']=='complete'
    import torch
    from ultralytics import YOLO
    from PIL import Image
    from pvdefect.geometry import points_for_export
    assert torch.cuda.is_available();torch.set_num_threads(8)
    model=YOLO(str(out/'train/weights/last.pt'))
    cfg=read('configs/round1.json');predictions={};dims={};rejected=[];start=time.monotonic()
    for s in a['heldout_stems']:
        key=f'train/{mod}/image/{s}.jpg';image=Path('data/official/9_16_train_set')/key
        with Image.open(image) as im:w,h=im.size
        result=model.predict(str(image),imgsz=cfg['modalities'][mod]['imgsz'],batch=1,conf=.01,iou=.7,max_det=300,retina_masks=True,verbose=False)[0]
        ps=[]
        if result.masks is not None:
            for i,points in enumerate(result.masks.xy):
                try:
                    poly=points_for_export(points,w,h)
                    ps.append({'label':MOD_CLASSES[mod][int(result.boxes.cls[i])],
                               'confidence':float(result.boxes.conf[i]),'points':poly})
                except ValueError as e:rejected.append({'key':key,'index':i,'error':str(e)})
        predictions[key]=ps;dims[key]=[w,h]
        if len(predictions)%50==0:
            dump(out/'inference_progress.json', {'completed':len(predictions),'total':len(a['heldout_stems']),'seconds':time.monotonic()-start})
            print(mod,f,'OOF INFER',len(predictions),flush=True)
    dump(out/'predictions.json', {'metadata':{'modality':mod,'fold':f,'weights_sha256':digest(out/'train/weights/last.pt'),
         'protocol_sha256':digest(active_protocol_path()),'seconds':time.monotonic()-start}, 'dimensions':dims,'predictions':predictions})
    dump(out/'rejected_geometry.json',rejected)


def features(mod, f):
    p=protocol();out=folder(mod,f);raw=read(out/'predictions.json')
    assert not (out/'features.npy').exists()
    report=read(f'runs/round1_20260929_geometry_v2/{mod}/proxy_report.json')
    nt=report['classes']['solar_panel']['selected']['confidence']
    rows=[{'source':'pred','key':key,'index':i,'points':q['points'],'modality':mod}
          for key,ps in raw['predictions'].items() for i,q in enumerate(ps)
          if (q['label']=='solar_panel' and q['confidence']>=nt) or
             (q['label']==MOD_CLASSES[mod][1] and q['confidence']>=.1)]
    config=read('runs/round2_20260929/roi_manifest.json')['config']
    dump(out/'query.json',{'rows':rows,'raw_sha256':digest(out/'predictions.json'),'config':config})
    from scripts.extract_round2 import Crops
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModel
    assert torch.cuda.is_available();torch.set_num_threads(4)
    model=AutoModel.from_pretrained(config['encoder'],revision=config['encoder_revision'],use_safetensors=True,local_files_only=True).eval().cuda()
    feats=np.lib.format.open_memmap(out/'features.partial.npy',mode='w+',dtype='float16',shape=(len(rows),3072))
    loader=DataLoader(Crops(rows,config),batch_size=config['batch_size']//2,num_workers=config['workers'],pin_memory=True,shuffle=False)
    start=time.monotonic();pos=0
    with torch.inference_mode():
        for batch in loader:
            n,v,c,h,w=batch.shape
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=model(pixel_values=batch.reshape(n*v,c,h,w).cuda(non_blocking=True)).last_hidden_state
            cls=torch.nn.functional.normalize(y[:,0].float(),dim=-1)
            patch=torch.nn.functional.normalize(y[:,1:].float().mean(dim=1),dim=-1)
            z=torch.nn.functional.normalize(torch.cat([cls,patch],dim=1).reshape(n,-1),dim=-1)
            feats[pos:pos+n]=z.cpu().numpy();pos+=n
            if pos%1024==0 or pos==len(rows):
                dump(out/'feature_progress.json',{'completed':pos,'total':len(rows),'seconds':time.monotonic()-start})
                print(mod,f,'OOF FEATURES',pos,len(rows),flush=True)
    assert pos==len(rows);feats.flush();del feats
    (out/'features.partial.npy').replace(out/'features.npy')
    if mod=='IR':
        from PIL import Image
        from pvdefect.thermal import features as thermal_features
        policy=read('runs/round4_20260930_ir_thermal/protocol.json')['config']['feature_policy']
        thermal=[];last_key=None
        for r in rows:
            if r['key']!=last_key:
                gray=photographic_gray(Path('data/official/9_16_train_set')/r['key'])
                last_key=r['key']
            values,names=thermal_features(gray,r['points'],policy);thermal.append(values)
        np.save(out/'thermal.npy',np.asarray(thermal,dtype=np.float32))
    dump(out/'feature_manifest.json',{'query_sha256':digest(out/'query.json'),'features_sha256':digest(out/'features.npy'),
                                     'thermal_sha256':digest(out/'thermal.npy') if mod=='IR' else None,
                                     'rows':pos,'seconds':time.monotonic()-start})


def bootstrap(groups, base, candidate, seed=20260930, repetitions=2000):
    from pvdefect.proxy import summarize
    labels=list(base)
    unique=sorted(set(groups.values()))
    counts=np.zeros((2,len(labels),len(unique),3),dtype=int);gi={g:i for i,g in enumerate(unique)}
    for vi,results in enumerate([base,candidate]):
        for li,label in enumerate(labels):
            for r in results[label]:counts[vi,li,gi[groups[r['key']]]]+=np.array([r['tp'],r['fp'],r['fn']])
    rng=np.random.default_rng(seed);delta=[]
    for _ in range(repetitions):
        idx=rng.integers(len(unique),size=len(unique));totals=counts[:,:,idx,:].sum(axis=2)
        scores=[[summarize(*c)['f1'] for c in variant] for variant in totals]
        delta.append(float(np.mean(scores[1])-np.mean(scores[0])))
    return {'repetitions':repetitions,'unit':'heuristic scene group','seed':seed,
            'lower':float(np.quantile(delta,.025)),'upper':float(np.quantile(delta,.975))}


def evaluate(mod):
    p=protocol();out=ROOT/mod;assert not (out/'cv_results.json').exists()
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    from pvdefect.round5 import fit_heads,probabilities,decision
    from pvdefect.panel_routing import route,detector_baseline
    from pvdefect.geometry import polygon_from_points,polygon_iou
    from pvdefect.proxy import prepare_pairs,score_records
    import joblib
    m=read('runs/round2_20260929/roi_manifest.json');train_rows=[r for r in m['rows'] if r['partition']=='train' and r['modality']==mod]
    if mod=='IR':
        train_rows=read('runs/round5_20260930_ir_late_fusion/train_manifest.json')['rows']
        x=np.load('runs/round3_20260930_ir_recall/features/train_roi224_context17.npy',mmap_mode='r')
        thermal=np.load('runs/round4_20260930_ir_thermal/features/train_thermal.npy')
    else:
        ids=[i for i,r in enumerate(m['rows']) if r['partition']=='train' and r['modality']==mod]
        x=np.asarray(np.load('runs/round2_20260929/features.npy',mmap_mode='r')[ids],dtype=np.float32)
    y=np.array([r['label']==MOD_CLASSES[mod][1] for r in train_rows],dtype=int)
    groups=np.array([r['group'] for r in train_rows])
    thresholds={label:entry['selected']['confidence'] for label,entry in read(f'runs/round1_20260929_geometry_v2/{mod}/proxy_report.json')['classes'].items()}
    all_variants={'detector_baseline':{},'routing_baseline':{},'all_panel_candidate':{}};targets={};fold_keys=[];all_edits=[];all_raw={}
    for f,a in enumerate(p['folds']):
        run=folder(mod,f);raw=read(run/'predictions.json');rows=read(run/'query.json')['rows']
        fm=read(run/'feature_manifest.json')
        assert fm['query_sha256']==digest(run/'query.json') and fm['features_sha256']==digest(run/'features.npy')
        fit=np.flatnonzero(np.isin(groups,a['fit_groups']))
        assert not set(groups[fit])&set(a['heldout_groups'])
        q=np.load(run/'features.npy').astype(np.float32)
        with threadpool_limits(limits=4):
            if mod=='IR':
                head=fit_heads(np.asarray(x[fit],dtype=np.float32),thermal[fit],y[fit],read('configs/round5.json'))
                cal=read('runs/round5_20260930_ir_late_fusion/nested_cv.json')['folds'][f]['selected']
                assert fm['thermal_sha256']==digest(run/'thermal.npy')
                probability=probabilities(head,q,np.load(run/'thermal.npy'));accept=decision(probability,cal)
            else:
                head=LogisticRegression(C=10,class_weight='balanced',max_iter=1200,solver='lbfgs',random_state=20260929).fit(x[fit],y[fit])
                assert head.n_iter_[0]<1200
                probability=head.predict_proba(q)[:,1];accept=probability>=.5;cal={'threshold':.5,'C':10}
        joblib.dump(head,run/'roi_head.joblib');np.savez(run/'roi_probabilities.npz',probabilities=probability,decisions=accept)
        d={(r['key'],r['index']):bool(v) for r,v in zip(rows,accept)}
        base=detector_baseline(raw['predictions'],thresholds)
        router, _=route(raw['predictions'],MOD_CLASSES[mod][1],thresholds['solar_panel'],thresholds[MOD_CLASSES[mod][1]],d)
        candidate,edits=route(raw['predictions'],MOD_CLASSES[mod][1],thresholds['solar_panel'],thresholds[MOD_CLASSES[mod][1]],d,True)
        variants={'detector_baseline':base,'routing_baseline':router if mod=='IR' else base,'all_panel_candidate':candidate}
        for name,pr in variants.items():
            assert not set(all_variants[name])&set(pr)
            all_variants[name].update(pr)
        all_raw.update(raw['predictions'])
        all_edits.extend(edits);fold_keys.append(set(raw['predictions']))
        dump(run/'routing_manifest.json',{'calibration':cal,'fit_gt_rois':len(fit),'fit_positive':int(y[fit].sum()),
             'fit_groups':sorted(set(groups[fit])),'outer_heldout_groups':a['heldout_groups'],'head_sha256':digest(run/'roi_head.joblib')})
        for key in raw['predictions']:
            ann=read(Path('data/official/9_16_train_set/train')/mod/'label'/(Path(key).stem+'.json'))
            targets[key]=[{'label':sh['label'],'points':list(polygon_from_points(sh['points'],ann['imageWidth'],ann['imageHeight'])[0].exterior.coords)[:-1]} for sh in ann['shapes']]
        print(mod,'OOF CLASSIFIER FIT',f,'fit positive',int(y[fit].sum()),flush=True)
    key_groups={k:p['group_of_train_stem'][Path(k).stem] for k in targets}
    summaries={};per_image={};fold_results={};pair_cache={}
    for name,pr in all_variants.items():
        normalized=copy.deepcopy(pr)
        for objects in normalized.values():
            for obj in objects:obj['confidence']=1.
        summaries[name]={};per_image[name]={};fold_results[name]=[];pair_cache[name]={}
        for label in MOD_CLASSES[mod]:
            records=prepare_pairs(normalized,targets,label);pair_cache[name][label]=records
            summaries[name][label]={str(t):score_records(records,0,t) for t in [.5,.75,.9]}
            per_image[name][label]=[{**score_records([r],0,.75),'key':r['key'],'group':key_groups[r['key']]} for r in records]
        for keys in fold_keys:
            fold_results[name].append({label:{str(t):score_records([r for r in pair_cache[name][label] if r['key'] in keys],0,t) for t in [.5,.75,.9]} for label in MOD_CLASSES[mod]})
        dump(out/f'{name}_oof_predictions.json',{'metadata':{'modality':mod,'train_oof_only':True},'predictions':pr})
        print(mod,name,'PIPELINE METRICS',json.dumps(summaries[name]),flush=True)
    b=summaries['routing_baseline'];c=summaries['all_panel_candidate'];anomaly=MOD_CLASSES[mod][1]
    mean=lambda result,t:np.mean([result[label][t]['f1'] for label in MOD_CLASSES[mod]])
    gain=float(np.mean([mean(c,t)-mean(b,t) for t in ['0.5','0.75']]))
    ci=bootstrap(key_groups,per_image['routing_baseline'],per_image['all_panel_candidate'])
    checks={'mean_macro_f1_gain':gain>=.03,
            'anomaly_precision_75':c[anomaly]['0.75']['precision']>=.7,
            'anomaly_recall_noninferior':c[anomaly]['0.75']['recall']>=b[anomaly]['0.75']['recall']-1e-12,
            'normal_f1_noninferior':c['solar_panel']['0.75']['f1']>=b['solar_panel']['0.75']['f1']-.005,
            'every_fold_noninferior':all(mean(cc,'0.75')>=mean(bb,'0.75')-.02 for bb,cc in zip(fold_results['routing_baseline'],fold_results['all_panel_candidate'])),
            'group_bootstrap_lower':ci['lower']>=0}
    by_group={}
    for name,results in per_image.items():
        from collections import defaultdict
        from pvdefect.proxy import summarize
        by_group[name]={}
        for label,records in results.items():
            counts=defaultdict(lambda:np.zeros(3,dtype=int))
            for r in records:counts[r['group']]+=np.array([r['tp'],r['fp'],r['fn']])
            by_group[name][label]={g:summarize(*values) for g,values in sorted(counts.items())}
    # Every anomaly GT receives coverage diagnostics; these are train heldout
    # errors, not a hand edited list or an official-test label estimate.
    errors=[];coverage=[]
    candidate=all_variants['all_panel_candidate']
    for key,gt in targets.items():
        for j,target in enumerate(gt):
            if target['label']!=anomaly:continue
            geom=polygon_from_points(target['points'])[0]
            best={name:max((polygon_iou(geom,polygon_from_points(q['points'])[0]) for q in pr[key] if q['label']==anomaly),default=0) for name,pr in all_variants.items()}
            eligible=[q for q in all_raw[key] if (q['label']=='solar_panel' and q['confidence']>=thresholds['solar_panel']) or (q['label']==anomaly and q['confidence']>=.1)]
            coverage_row={'key':key,'gt_index':j,'group':key_groups[key],
                          'best_any_raw_polygon_iou':max((polygon_iou(geom,polygon_from_points(q['points'])[0]) for q in all_raw[key]),default=0),
                          'best_eligible_polygon_iou':max((polygon_iou(geom,polygon_from_points(q['points'])[0]) for q in eligible),default=0),
                          'best_anomaly_eligible_polygon_iou':max((polygon_iou(geom,polygon_from_points(q['points'])[0]) for q in eligible if q['label']==anomaly),default=0),
                          'best_anomaly_iou':best}
            coverage.append(coverage_row)
            if best['all_panel_candidate']<.75:
                errors.append({'type':'uncovered_gt_at_iou75',**coverage_row})
    from scipy.optimize import linear_sum_assignment
    for record in pair_cache['all_panel_candidate'][anomaly]:
        mat=record['ious'];matched=set()
        if mat.size:
            reward=(mat>=.75)*(min(mat.shape)+1)+mat
            rr,cc=linear_sum_assignment(-reward)
            matched={int(r) for r,cidx in zip(rr,cc) if mat[r,cidx]>=.75}
        objects=[q for q in candidate[record['key']] if q['label']==anomaly]
        for i,q in enumerate(objects):
            if i not in matched:
                errors.append({'type':'false_positive_at_iou75','key':record['key'],
                    'group':key_groups[record['key']],'anomaly_index':i,
                    'best_anomaly_gt_iou':float(mat[i].max()) if mat.shape[1] else 0,
                    'confidence':q['confidence'],'points':q['points']})
    dump(out/'coverage.json',{'warning':'Maximum individual overlap is a diagnostic coverage bound, not one-to-one matched TP or official TIoU. Train OOF only.',
         'anomaly_gt_count':len(coverage),
         'summary':{name:{str(t):sum(r[name]>=t for r in coverage) for t in [.5,.75,.9]} for name in ['best_any_raw_polygon_iou','best_eligible_polygon_iou','best_anomaly_eligible_polygon_iou']},
         'rows':coverage})
    dump(out/'errors.json',errors);dump(out/'per_image.json',per_image);dump(out/'by_group.json',by_group);dump(out/'edits.json',all_edits)
    dump(out/'cv_results.json',{'warning':p['warning'],'protocol_sha256':digest(active_protocol_path()),
         'modality':mod,'train_images':len(targets),'metrics':summaries,'folds':fold_results,
         'macro_f1_gain_50_75':gain,'bootstrap_macro_f1_75_delta':ci,'acceptance_checks':checks,
         'cv_qualified':all(checks.values()),'dev_evaluated':False,
         'dev_policy':'If all checks pass, evaluate one fixed original-dev candidate in a subsequent recorded stage. Otherwise dev skipped.',
         'anomaly_error_count_at_75':len(errors)})
    print(mod,'PIPELINE CV COMPLETE qualified',all(checks.values()),json.dumps(checks),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','train','infer','features','evaluate'])
    ap.add_argument('--modality',choices=['IR','EO']);ap.add_argument('--fold',type=int,choices=[0,1,2]);args=ap.parse_args()
    if args.action=='freeze':freeze()
    elif args.action=='evaluate':evaluate(args.modality)
    else:globals()[args.action](args.modality,args.fold)


if __name__=='__main__':main()
