"""Fixed .95 additive rule on paired out-of-capture predictions, all 12 captures."""
import copy
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
SOURCE=HERE.parent/'hotspot_roi_adaptation_20261030_v1'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(SOURCE))
from common import read,sha,reference,MAIN
from pvdefect.runtime_paths import resolve_input


def save(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    import numpy as np
    from pvdefect.official_contract_v1 import frame,aggregate
    assert not (HERE/'result.json').exists()
    protocol=read(HERE/'protocol.json')
    for p,digest in protocol['source_bindings'].items():assert sha(p)==digest,p
    if (HERE/'stopped.json').exists():
        assert not read(HERE/'external_capacity.json')['passed']
        save('result.json',dict(promotion_passed=False,stopped=read(HERE/'stopped.json'),
            capacity=read(HERE/'external_capacity.json'),no_test_inference=True,no_submission_generated=True))
        print('External capacity gate failed; no competition-target fits or candidate.',flush=True);return
    completed=read(HERE/'completed.json');assert completed['completed']
    assert read(HERE/'external_capacity.json')['passed']
    rows=read(SOURCE/'rows.json');metadata={r['key']:r for r in read(MAIN/'group_dataset_manifest.json')['records']}
    lookup={arm:{} for arm in ['generic','thermal']};audits={}
    for fold in ['G04','G02','G03','G01','GNEG']:
        pair=[]
        for arm in lookup:
            audit=read(HERE/f'{fold}_{arm}_audit.json');pair.append(audit)
            assert audit['epochs']==8 and audit['finite_weights'] and audit['outside_factor_final_unchanged']
            assert not set(audit['fit_groups']).intersection(audit['evaluation_groups'])
            assert audit['inverted']==16283
            path=HERE/f'{fold}_{arm}_oof.npz';assert sha(path)==audit['oof_sha256']
            assert sha(HERE/f'{fold}_{arm}_delta.pt')==audit['checkpoint_sha256']
            data=np.load(path);indices=data['indices'];probs=data['probabilities']
            expected=np.flatnonzero([r['group'] not in ['G01','G02','G03','G04'] if fold=='GNEG' else r['group']==fold for r in rows])
            assert np.array_equal(indices,expected) and len(indices)==len(probs)
            assert np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
            for i,p in zip(indices,probs):
                row=rows[int(i)];key=(row['key'],row['index']);assert key not in lookup[arm]
                lookup[arm][key]=float(p)
            audits[f'{fold}_{arm}']=audit
        assert pair[0]['sequence_sha256']==pair[1]['sequence_sha256']
        assert pair[0]['initial_state_sha256']!=pair[1]['initial_state_sha256']
        assert pair[0]['outside_factor_prefix_sha256']==pair[1]['outside_factor_prefix_sha256']
    assert all(len(v)==len(rows) for v in lookup.values())
    frames={};changes=[]
    for key,value in reference().items():
        info=metadata[key];g=info['group'];original=value['objects']
        label=resolve_input(info['label']);assert sha(label)==info['label_sha256']
        gt=[o for o in read(label)['shapes'] if o['label'] in ['hotspot','solar_panel']]
        group=frames.setdefault(g,{a:[] for a in ['reference','generic','thermal']})
        group['reference'].append(frame(original,gt))
        for arm in lookup:
            out=copy.deepcopy(original)
            for i,o in enumerate(out):
                p=lookup[arm][key,i]
                if o['label']=='solar_panel' and p>=.95:
                    o['label']='hotspot';changes.append(dict(arm=arm,group=g,key=key,index=i,p=p))
                assert {k:v for k,v in o.items() if k!='label'}=={k:v for k,v in original[i].items() if k!='label'}
                if original[i]['label']=='hotspot':assert o==original[i]
            group[arm].append(frame(out,gt))
    results={}
    for g,values in sorted(frames.items()):
        metrics={a:aggregate(v) for a,v in values.items()};r=metrics['reference'];t=metrics['thermal'];c=metrics['generic']
        results[g]=dict(**metrics,hotspot_gain=t['classes']['hotspot']['F1']-r['classes']['hotspot']['F1'],
            gain_over_generic=t['classes']['hotspot']['F1']-c['classes']['hotspot']['F1'],
            solar_gain=t['classes']['solar_panel']['F1']-r['classes']['solar_panel']['F1'],
            pair_gain=t['classes']['hotspot']['hard_pairs_50']-r['classes']['hotspot']['hard_pairs_50'],
            hotspot_count_delta=t['classes']['hotspot']['pred_count']-r['classes']['hotspot']['pred_count'])
    positives=[v for g,v in results.items() if g in ['G01','G02','G03','G04']]
    negatives=[v for g,v in results.items() if g not in ['G01','G02','G03','G04']]
    assert len(positives)==4 and len(negatives)==8
    gates=dict(two_positive_captures_gain_ge_01=sum(v['hotspot_gain']>=.01 for v in positives)>=2,
        positive_mean_gain_ge_01=float(np.mean([v['hotspot_gain'] for v in positives]))>=.01,
        every_positive_hotspot_drop_le_005=all(v['hotspot_gain']>=-.005 for v in positives),
        every_solar_drop_le_005=all(v['solar_gain']>=-.005 for v in results.values()),
        every_positive_pair_count_not_lower=all(v['pair_gain']>=0 for v in positives),
        every_negative_capture_false_hotspots_not_increased=all(v['hotspot_count_delta']<=0 for v in negatives),
        positive_mean_gain_over_generic_ge_01=float(np.mean([v['gain_over_generic'] for v in positives]))>=.01)
    save('result.json',dict(results=results,gates=gates,promotion_passed=all(gates.values()),
        full_pipeline_group_independent=False,target_component_fit_groups_disjoint=True,
        external_parent_capture_overlap_unknown=True,external_capacity=read(HERE/'external_capacity.json'),
        no_test_inference=True,no_submission_generated=True,source_bindings_unchanged=True,
        protocol_sha256=sha(HERE/'protocol.json')))
    save('class_changes.json',changes)
    lines=['Thermal initialization paired experiment; local reconstructed metric; fixed geometry and additive .95 rule.']
    for g,v in results.items():
        lines.append(f"{g}: hot {v['reference']['classes']['hotspot']['F1']:.8f} -> {v['thermal']['classes']['hotspot']['F1']:.8f}; gain {v['hotspot_gain']:+.8f}; vs generic {v['gain_over_generic']:+.8f}; solar {v['solar_gain']:+.8f}; pairs {v['pair_gain']:+d}; new hot {v['hotspot_count_delta']:+d}")
    lines.append('Gates: '+str(gates));text='\n'.join(lines)+'\n'
    (HERE/'result.txt').write_text(text,encoding='utf-8');print(text,flush=True)


if __name__=='__main__':main()
