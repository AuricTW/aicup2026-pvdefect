"""Conditional train-OOF polygon calibration; original heads/routing unchanged.

This reuses OOF predictions for method selection, so its selected CV score and
bootstrap are development estimates, not unbiased unseen-data claims.
"""
import argparse
import datetime
import json
from pathlib import Path
import numpy as np
from scripts.prepare_experiment import dump,digest,MOD_CLASSES
from scripts.pipeline_group_cv import ROOT as BACKEND, read,bootstrap

ROOT=Path('runs/round9_20260930_pipeline_calibration')


def protocol_path():
    amended=ROOT/'protocol_implementation_fix_v1.json'
    return amended if amended.exists() else ROOT/'protocol.json'


def freeze():
    assert not (ROOT/'protocol.json').exists()
    config=read('configs/round5.json')
    p={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'main_factor':'Threshold calibration objective only, against fixed all-panel routing. Heads, features, detector outputs and polygons unchanged.',
       'conditional_trigger':'Execute for a modality only if preregistered R7/R8 all-panel CV does not qualify; otherwise skip. No official submission by this script.',
       'data_boundary':'Train whole-group detector/classifier OOF only; no dev, test or consumed lockbox reads.',
       'semantic_thresholds':config['semantic_thresholds'], 'thermal_thresholds':config['thermal_thresholds'],
       'EO_thresholds':read('runs/round2_20260929/roi_manifest.json')['config']['classifier_thresholds'],
       'selection':'Among feasible candidates: highest mean class macro F1 at IoU .5 and .75, then minimum fold macro F1 at .75, then earlier grid order. One fixed candidate per modality.',
       'feasibility':{'anomaly_precision_75_min':.7,'anomaly_recall_75_min_reference_anomaly_only':True,
                       'normal_f1_75_max_drop_from_reference':.005,
                       'each_fold_macro_f1_75_max_drop_from_reference':.02,
                       'mean_macro_f1_gain_50_75_over_reference_min':.03,
                       'mean_macro_f1_gain_50_75_over_all_panel_default_min':.01},
       'post_selection_gate':'Paired group bootstrap macro F1@.75 lower bound >=0 against anomaly-only reference. No second choice if selected candidate fails.',
       'dev_acceptance':'Same fixed original-dev acceptance as backend protocol; one conditional validation only. No dev threshold sweep.',
       'warning':'Pooled train OOF is used for threshold selection. Report selection CV bias and conditional bootstrap explicitly; these are not a new unseen test score.',
       'source_sha256':digest('scripts/calibrate_pipeline_oof.py'),
       'frozen_inputs_sha256':{name:digest(name) for name in ['configs/round5.json','runs/round2_20260929/roi_manifest.json',
          str(BACKEND/'protocol_implementation_fix_v1.json'),'pvdefect/panel_routing.py','pvdefect/geometry.py','pvdefect/proxy.py']}}
    dump(ROOT/'protocol.json',p);print('CALIBRATION PROTOCOL FROZEN',digest(ROOT/'protocol.json'),flush=True)


def matrix(a,b):
    import shapely
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    aa=np.asarray(a,dtype=object)[:,None];bb=np.asarray(b,dtype=object)[None,:]
    intersect=shapely.area(shapely.intersection(aa,bb))
    return intersect/(shapely.area(aa)+shapely.area(bb)-intersect)


def routed_ids(item,positive):
    accepted=[];restored=[]
    for i in item['order']:
        if positive[i]:
            if accepted and item['conflicts'][i,accepted].any():continue
            accepted.append(i)
        elif item['labels'][i]==1 and item['confidences'][i]>=item['anomaly_threshold']:restored.append(i)
    normals=[i for i in np.flatnonzero(item['labels']==0)
             if not accepted or not item['conflicts'][i,accepted].any()]
    for i in restored:
        if not normals+accepted or not item['conflicts'][i,normals+accepted].any():normals.append(i)
    return np.asarray(normals,dtype=int),np.asarray(accepted,dtype=int)


def cache(mod):
    from pvdefect.geometry import polygon_from_points
    p=read(BACKEND/'protocol_implementation_fix_v1.json');items=[];binding={}
    anomaly=MOD_CLASSES[mod][1]
    thresholds={label:v['selected']['confidence'] for label,v in read(f'runs/round1_20260929_geometry_v2/{mod}/proxy_report.json')['classes'].items()}
    for f in range(3):
        folder=BACKEND/mod/f'fold_{f}'
        raw=read(folder/'predictions.json');q=read(folder/'query.json');probs=np.load(folder/'roi_probabilities.npz')['probabilities']
        assert len(q['rows'])==len(probs)
        query={}
        for r,prob in zip(q['rows'],probs):query.setdefault(r['key'],[]).append((r,prob))
        for key,raw_objects in raw['predictions'].items():
            qr=query.get(key,[]);rows=[r for r,prob in qr];prob=np.asarray([prob for r,prob in qr])
            objects=[raw_objects[r['index']] for r in rows]
            polygons=[polygon_from_points(obj['points'])[0] for obj in objects]
            a=read(Path('data/official/9_16_train_set/train')/mod/'label'/(Path(key).stem+'.json'))
            gt=[polygon_from_points(sh['points'],a['imageWidth'],a['imageHeight'])[0] for sh in a['shapes']]
            gt_labels=np.array([sh['label']==anomaly for sh in a['shapes']],dtype=int)
            items.append({'key':key,'group':p['group_of_train_stem'][Path(key).stem],'fold':f,
                'objects':objects,'rows':rows,'probabilities':prob,'labels':np.array([obj['label']==anomaly for obj in objects],dtype=int),
                'confidences':np.array([obj['confidence'] for obj in objects]),
                'anomaly_threshold':thresholds[anomaly],'order':sorted(range(len(objects)),key=lambda i:(-objects[i]['confidence'],rows[i]['index'])),
                'conflicts':matrix(polygons,polygons)>.5,'ious':matrix(polygons,gt),'gt_labels':gt_labels})
        for name in ['predictions.json','query.json','roi_probabilities.npz','roi_head.joblib']:
            binding[str(folder/name)]=digest(folder/name)
    assert len(items)==625
    return items,binding


def stats(items,selections,mod):
    from pvdefect.proxy import match_count,summarize
    counts={label:{str(t):np.zeros(3,dtype=int) for t in [.5,.75,.9]} for label in MOD_CLASSES[mod]}
    folds=[{label:{str(t):np.zeros(3,dtype=int) for t in [.5,.75,.9]} for label in MOD_CLASSES[mod]} for _ in range(3)]
    per_image={label:[] for label in MOD_CLASSES[mod]}
    for item,selected in zip(items,selections):
        for index,label in enumerate(MOD_CLASSES[mod]):
            ids=selected[index];ious=item['ious'][ids][:,item['gt_labels']==index]
            for t in [.5,.75,.9]:
                tp=match_count(ious,t);values=np.array([tp,len(ids)-tp,ious.shape[1]-tp])
                counts[label][str(t)]+=values;folds[item['fold']][label][str(t)]+=values
                if t==.75:per_image[label].append({**summarize(*(int(v) for v in values)),'key':item['key'],'group':item['group']})
    return ({label:{t:summarize(*(int(v) for v in n)) for t,n in values.items()} for label,values in counts.items()},
            [{label:{t:summarize(*(int(v) for v in n)) for t,n in values.items()} for label,values in fold.items()} for fold in folds],per_image)


def macro(metrics,t):return float(np.mean([v[t]['f1'] for v in metrics.values()]))
def mean_macro(metrics):return (macro(metrics,'0.5')+macro(metrics,'0.75'))/2


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','calibrate']);ap.add_argument('--modality',choices=['EO','IR']);args=ap.parse_args()
    if args.action=='freeze':freeze();return
    mod=args.modality;p=read(protocol_path());assert digest('scripts/calibrate_pipeline_oof.py')==p['source_sha256']
    for name,sha in p['frozen_inputs_sha256'].items():assert digest(name)==sha,name
    out=ROOT/mod;assert not out.exists()
    original=read(BACKEND/mod/'cv_results.json')
    if original['cv_qualified']:
        dump(out/'skipped.json',{'reason':'Original fixed all-panel arm already qualified; do not run conditional calibration family','backend_cv_sha256':digest(BACKEND/mod/'cv_results.json')});return
    items,binding=cache(mod);print(mod,'TRAIN OOF GEOMETRY CACHE COMPLETE',len(items),flush=True)
    base=original['metrics']['routing_baseline'];default=original['metrics']['all_panel_candidate'];anomaly=MOD_CLASSES[mod][1]
    reference_images=read(BACKEND/mod/'per_image.json')['routing_baseline'];keys={item['key']:item['group'] for item in items}
    gt_anomalies=sum(int((item['gt_labels']==1).sum()) for item in items)
    grid=([{'semantic_threshold':s,'thermal_threshold':t,'threshold':.5} for s in p['semantic_thresholds'] for t in p['thermal_thresholds']] if mod=='IR' else [{'threshold':t,'C':10} for t in p['EO_thresholds']])
    table=[];best=None
    for index,cal in enumerate(grid):
        selections=[]
        for item in items:
            q=item['probabilities']
            if not len(q):positive=np.zeros(0,dtype=bool)
            elif mod=='IR':positive=(q[:,0]>=cal['semantic_threshold'])|(q[:,1]>=cal['thermal_threshold'])
            else:positive=q>=cal['threshold']
            selections.append(routed_ids(item,positive))
        predicted=sum(len(s[1]) for s in selections)
        if predicted and gt_anomalies/predicted<.7:
            table.append({'index':index,'calibration':cal,'qualified':False,'skip':'precision upper bound below .7','predicted_anomalies':predicted});continue
        result,folds,images=stats(items,selections,mod)
        gates={'anomaly_precision':result[anomaly]['0.75']['precision']>=.7,
               'anomaly_recall_vs_reference':result[anomaly]['0.75']['recall']>=base[anomaly]['0.75']['recall']-1e-12,
               'normal_f1_vs_reference':result['solar_panel']['0.75']['f1']>=base['solar_panel']['0.75']['f1']-.005,
               'every_fold_vs_reference':all(macro(ff,'0.75')>=macro(bb,'0.75')-.02 for ff,bb in zip(folds,original['folds']['routing_baseline'])),
               'macro_gain_vs_reference':mean_macro(result)>=mean_macro(base)+.03,
               'macro_gain_vs_default':mean_macro(result)>=mean_macro(default)+.01}
        entry={'index':index,'calibration':cal,'metrics':result,'folds':folds,'checks':gates,'qualified':all(gates.values())};table.append(entry)
        if entry['qualified']:
            rank=(mean_macro(result),min(macro(f,'0.75') for f in folds),-index)
            if best is None or rank>best[0]:best=rank,entry,selections,images
    dump(out/'calibration_table.json',table)
    if best is None:
        dump(out/'selection.json',{'qualified':False,'reason':'No preregistered train-OOF candidate feasible','dev_skipped':True,
            'backend_cv_sha256':digest(BACKEND/mod/'cv_results.json'),'protocol_sha256':digest(protocol_path()),'bindings':binding,'warning':p['warning']})
        print(mod,'OOF CALIBRATION: NO FEASIBLE CANDIDATE',flush=True);return
    _,selected,selections,images=best;ci=bootstrap(keys,reference_images,images)
    qualifies=ci['lower']>=0
    predictions={item['key']:[{**item['objects'][i],'label':MOD_CLASSES[mod][label]} for label,ids in enumerate(choice) for i in ids] for item,choice in zip(items,selections)}
    dump(out/'candidate_oof_predictions.json',{'metadata':{'train_only':True,'modality':mod,'calibration':selected['calibration']},'predictions':predictions})
    dump(out/'per_image.json',images)
    dump(out/'selection.json',{'qualified':qualifies,'selected':selected,'bootstrap_vs_reference':ci,'dev_evaluated':False,
        'backend_cv_sha256':digest(BACKEND/mod/'cv_results.json'),'protocol_sha256':digest(protocol_path()),
        'bindings':binding,'warning':p['warning'],'selection_uses_same_train_oof_reported_metrics':True})
    print(mod,'OOF CALIBRATION COMPLETE',json.dumps(selected),'qualified',qualifies,flush=True)


if __name__=='__main__':main()
