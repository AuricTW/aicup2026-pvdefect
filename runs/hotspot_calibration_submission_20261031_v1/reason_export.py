"""Official Qwen snap reasons only for newly promoted machine predictions."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
sys.path.insert(0,str(PROJECT))
from pvdefect.runtime_paths import resolve_input
from pvdefect.experiment_budget import require_space
def read(p):
    p=Path(p)
    return json.loads(gzip.decompress(p.read_bytes()).decode('utf-8') if p.suffix=='.gz' else p.read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    assert read(HERE/'inference_completed.json')['completed']
    assert not (HERE/'submission.json').exists() and not (HERE/'reason_protocol.json').exists()
    assert sha(HERE/'changes.json.gz')==read(HERE/'inference_completed.json')['changes_sha256']
    app=resolve_input('D:/PVBase26_20261025_v1/app')
    sys.path.insert(0,str(app/'reason'))
    import common as official_common
    assert Path(official_common.__file__).resolve()==(app/'reason/common.py').resolve()
    import reasoner
    baseline_path=RUNS/'IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json'
    assert sha(baseline_path)=='f923f03a28f1c1bc1cbd75588a853a695c9c486f03a8ff685235969066a4e1fe'
    baseline=read(baseline_path);submission=copy.deepcopy(baseline);changes=read(HERE/'changes.json.gz')
    assert changes,'No changed predictions; do not offer a duplicate baseline as a new candidate'
    used=set()
    for change in changes:
        key,index=change['key'],change['index'];assert (key,index) not in used;used.add((key,index))
        assert '/IR/' in key and baseline[key][index]['label']=='solar_panel' and change['probability']>=.95
        submission[key][index]['label']='hotspot';submission[key][index]['points']=change['points']
    metadata=read(RUNS/'official_baseline_reproduction_20261025_v1/official_intermediates/detections.json')
    objects={key:[dict(obj,box=official_common.bbox(obj['points'])) for obj in entries] for key,entries in submission.items()}
    jobs=[]
    for change in changes:
        key,index=change['key'],change['index'];paired=official_common.paired_key(key)
        width,height=metadata[key]['width'],metadata[key]['height']
        pw,ph=(metadata[paired]['width'],metadata[paired]['height']) if paired in metadata else (None,None)
        prompt=official_common.describe(objects[key][index],objects[key],width,height,official_common.mod_of(key),objects.get(paired),pw,ph)
        jobs.append((key,index,prompt))
    candidates_path=app/'outputs/sft_data/candidates.json'
    candidates={key:[text for text,_ in values] for key,values in read(candidates_path).items()}
    weights=app/'weights/qwen_reason'
    paths=[Path(__file__),app/'reason/common.py',app/'reason/reasoner.py',candidates_path,HERE/'changes.json.gz',baseline_path]
    paths += sorted(p for p in weights.rglob('*') if p.is_file())
    protocol=dict(model='Official supplied SFT Qwen2.5-0.5B',model_directory=str(weights),mode='snap',
        decoding='Greedy,do_sample=False,max_new_tokens80; supplied generation config',batch_size=8,
        new_machine_hotspots_only=True,all_old_reasons_copied_literal=True,no_manual_test_answers=True,
        no_external_service=True,source_bindings={str(p):sha(p) for p in paths})
    (HERE/'reason_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    started=time.time();tokenizer,model=reasoner.load(str(weights));outputs=[];generation_started=time.time()
    for start in range(0,len(jobs),8):
        chunk=jobs[start:start+8]
        outputs.extend(reasoner.predict(tokenizer,model,[job[2] for job in chunk],['hotspot']*len(chunk),candidates,mode='snap',bs=8))
        if start==0:
            elapsed=time.time()-generation_started
            print('NEW REASONS START '+json.dumps(dict(jobs=len(jobs),first_batch=len(chunk),model_load_seconds=generation_started-started,first_generation_batch_seconds=elapsed,remaining_seconds=elapsed/len(chunk)*(len(jobs)-len(chunk)))),flush=True)
    assert len(outputs)==len(jobs)
    receipts=[]
    for (key,index,prompt),reason in zip(jobs,outputs):
        reason=reason or candidates['hotspot'][0]
        assert reason in candidates['hotspot'] and 0<len(reason)<=500
        submission[key][index]['reason']=reason
        receipts.append(dict(key=key,index=index,prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),reason=reason))
    assert all(sha(p)==s for p,s in protocol['source_bindings'].items())
    payload=json.dumps(submission,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    receipt_payload=json.dumps(receipts,ensure_ascii=False,indent=2).encode('utf-8')
    require_space(HERE,len(payload)+len(receipt_payload),runtime=True)
    assert len(payload)+len(receipt_payload)+10000+sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())<20000000,'Reserved export output exceeded'
    (HERE/'submission.json').write_bytes(payload)
    (HERE/'new_reason_receipts.json').write_bytes(receipt_payload)
    (HERE/'reason_completed.json').write_text(json.dumps(dict(completed=True,new_reasons=len(receipts),
        candidate_sha256=sha(HERE/'submission.json'),source_bindings_unchanged=True,elapsed_seconds=time.time()-started),indent=2),encoding='utf-8')
    print(json.dumps(dict(completed=True,new_reasons=len(receipts),candidate_sha256=sha(HERE/'submission.json'))),flush=True)

if __name__=='__main__':main()
