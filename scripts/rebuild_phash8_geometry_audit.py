"""Train-only geometric sanity, proposal ceilings, and R1 routing diagnostics.

All quantities are explicit polygon research proxies, never official TIoU.
No confidence changes, calibration, model selection, or test reads occur here.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scripts.prepare_experiment import dump,digest
from scripts.calibrate_pipeline_oof import matrix
from pvdefect.geometry import polygon_from_points

BACKEND=Path('runs/rebuild_g1_detector_cv_phash8_v1')
OUT=Path('runs/rebuild_g0_phash8_geometry_audit_v1')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def matches(ious,threshold):
    if not ious.size:return []
    rr,cc=linear_sum_assignment(-((ious>=threshold)*(min(ious.shape)+1)+ious))
    return [(int(a),int(b)) for a,b in zip(rr,cc) if ious[a,b]>=threshold]

def main():
    assert not OUT.exists();assert read(BACKEND/'verification.json')['all_checks_passed']
    p=read(BACKEND/'protocol.json');inputs=[str(BACKEND/'protocol.json'),str(BACKEND/'verification.json'),
          'scripts/rebuild_phash8_geometry_audit.py','scripts/calibrate_pipeline_oof.py','pvdefect/geometry.py']
    summary={};errors=[];image_records=[]
    for mod,anomaly in [('EO','crack'),('IR','hotspot')]:
        sums=Counter();bygroup=defaultdict(Counter);seen=set()
        report=Path(f'runs/round1_20260929_geometry_v2/{mod}/proxy_report.json');inputs.append(str(report))
        thresholds={label:read(report)['classes'][label]['selected']['confidence'] for label in ('solar_panel',anomaly)}
        for f,assignment in enumerate(p['folds']):
            folder=BACKEND/mod/f'fold_{f}';query=folder/'query.json';prediction=folder/'predictions.json';inputs += [str(query),str(prediction)]
            qr=defaultdict(list)
            for v in read(query)['rows']:qr[v['key']].append(v)
            raw=read(prediction)['predictions']
            for key in sorted(raw):
                stem=Path(key).stem;assert stem not in seen and stem in assignment['heldout_stems'];seen.add(stem)
                labelpath=f'data/official/9_16_train_set/train/{mod}/label/{stem}.json'
                assert digest(labelpath)==p['train_source_sha256'][labelpath]
                ann=read(labelpath);gt=ann['shapes']
                gg=[polygon_from_points(v['points'],ann['imageWidth'],ann['imageHeight'])[0] for v in gt]
                assert np.allclose(np.diag(matrix(gg,gg)),1,atol=1e-6),(key,'GT geometry self mismatch')
                gtlabel=np.array([v['label'] for v in gt]);group=p['group_of_train_stem'][stem]
                rows=qr[key];objects=[raw[key][r['index']] for r in rows]
                polys=[polygon_from_points(v['points'])[0] for v in objects];ious=matrix(polys,gg)
                keep=[i for i,o in enumerate(objects) if o['confidence']>=thresholds[o['label']]]
                predlabel=np.array([o['label'] for o in objects]);v=Counter({'GT_panels':len(gt),'GT_anomalies':int((gtlabel==anomaly).sum()),
                                                                         'query_proposals':len(rows),'routed_proposals':len(keep)})
                for t in [.5,.75,.9]:
                    paired=matches(ious,t);paired_gt={j for _,j in paired}
                    v[f'geometric_one_to_one_covered_{t}']=len(paired)
                    v[f'anomaly_geometric_one_to_one_covered_{t}']=int(sum(gtlabel[j]==anomaly for j in paired_gt))
                    for label in ('solar_panel',anomaly):
                        pi=[i for i in keep if predlabel[i]==label];gi=np.flatnonzero(gtlabel==label)
                        n=len(matches(ious[pi][:,gi],t))
                        v[f'R1_{label}_TP_{t}']=n;v[f'R1_{label}_FP_{t}']=len(pi)-n;v[f'R1_{label}_FN_{t}']=len(gi)-n
                for i,j in matches(ious,.75):v[f'geometric_class_{gtlabel[j]}_as_{predlabel[i]}']+=1
                for j in np.flatnonzero(gtlabel==anomaly):
                    best=int(np.argmax(ious[:,j])) if len(rows) else None;best_iou=float(ious[best,j]) if best is not None else 0
                    eligible=[i for i in keep if objects[i]['label']==anomaly];covered=any(ious[i,j]>=.75 for i in eligible)
                    if not covered:
                        errors.append({'modality':mod,'key':key,'fold':f,'group':group,'GT_index':int(j),
                                       'best_query_iou':best_iou,'best_query_index':None if best is None else rows[best]['index'],
                                       'best_original_label':None if best is None else objects[best]['label'],
                                       'best_confidence':None if best is None else objects[best]['confidence'],
                                       'diagnosis':'proposal_geometry_below_075' if best_iou<.75 else 'geometry_available_but_class_or_route_not_covering',
                                       'warning':'Best-overlap coverage diagnostic, not exact one-to-one R1 FN count.'})
                sums.update(v);bygroup[group].update(v);image_records.append({'modality':mod,'key':key,'fold':f,'group':group,'counts':dict(v)})
        assert seen==set(p['group_of_train_stem'])
        summary[mod]={'counts':dict(sums),'R1_confidence_controls':thresholds,'by_group':{g:dict(v) for g,v in bygroup.items()},
                      'GT_self_geometry_all_passed':True,'train_images':len(seen)}
    OUT.mkdir();dump(OUT/'protocol.json',{'input_sha256':{f:digest(f) for f in inputs},'source_protocol_sha256':digest(BACKEND/'protocol.json'),
                                        'train_source_sha256':p['train_source_sha256'],
                                        'purpose':'Source-train diagnosis only; all confidence rules fixed historically. Query candidate filtering disclosed, one-to-one geometric recall ceiling not official TIoU.'})
    dump(OUT/'summary.json',summary);dump(OUT/'routing_coverage_failures.json',errors);dump(OUT/'per_image.json',image_records)
    print('G0 geometry audit complete',json.dumps({m:{'GT_panels':v['counts']['GT_panels'],'GT_anomalies':v['counts']['GT_anomalies'],
          'anomaly_geometry_075':v['counts']['anomaly_geometric_one_to_one_covered_0.75'],
          'R1_anomaly_TP_FP_FN_075':[v['counts'][f'R1_{an}_'+k+'_0.75'] for k in ('TP','FP','FN')]} for m,an in [('EO','crack'),('IR','hotspot')] for v in [summary[m]]}),flush=True)

if __name__=='__main__':main()
