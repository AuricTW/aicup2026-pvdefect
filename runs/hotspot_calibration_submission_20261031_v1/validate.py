"""Official format checker plus exact fixed-field identity against f923."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
sys.path.insert(0,str(PROJECT))
from pvdefect.runtime_paths import resolve_input
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
baseline_path=RUNS/'IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json'
candidate=HERE/'submission.json';baseline=read(baseline_path);result=read(candidate)
assert sha(baseline_path)=='f923f03a28f1c1bc1cbd75588a853a695c9c486f03a8ff685235969066a4e1fe'
assert sha(candidate)!=sha(baseline_path) and not candidate.read_bytes().startswith(b'\xef\xbb\xbf')
assert list(result)==list(baseline) and len(result)==1392
changes=json.loads(gzip.decompress((HERE/'changes.json.gz').read_bytes()).decode('utf-8'));wanted={(d['key'],d['index']):d for d in changes};seen=set();counts=collections.Counter();protected=0
for key,old in baseline.items():
    new=result[key];assert len(new)==len(old)
    for index,(a,b) in enumerate(zip(old,new)):
        counts[(key.split('/')[1],b['label'])]+=1
        if (key,index) in wanted:
            change=wanted[key,index];assert a['label']=='solar_panel' and b['label']=='hotspot' and '/IR/' in key
            assert b['points']==change['points'] and b.get('reason')
            assert {k:v for k,v in a.items() if k not in ['label','points','reason']}=={k:v for k,v in b.items() if k not in ['label','points','reason']}
            seen.add((key,index))
        else:assert a==b;protected+=1
assert seen==set(wanted) and sum(counts.values())==65186
app=resolve_input('D:/PVBase26_20261025_v1/app');checker=app/'data/make_submission.py';csv=app/'data/test_images.csv'
assert sha(checker)=='bc0aac69d017b2deedfd139257f63cef78c76336150b7b87c22063f4e5ea39ea'
assert sha(csv)=='c8d0e64818e8afdc36b2f19c485c76b6d99bc262720a351790690d0dffb07001'
command=[sys.executable,str(checker),'--check',str(candidate),'--test-images',str(csv)]
check=subprocess.run(command,cwd=PROJECT,text=True,encoding='utf-8',capture_output=True)
(HERE/'official_checker.log').write_text(check.stdout+'\n'+check.stderr,encoding='utf-8')
assert check.returncode==0,'Official checker rejected candidate; see official_checker.log'
report=dict(passed=True,official_checker_exit_code=check.returncode,official_checker_sha256=sha(checker),
    submission_sha256=sha(candidate),submission_bytes=candidate.stat().st_size,image_records=1392,object_count=65186,
    changed_IR_solar_to_hotspot=len(changes),all_other_objects_literal_equal=protected,
    EO_and_old_hotspot_and_crack_literal_equal=True,instance_counts_and_order_unchanged=True,
    counts={mod+'_'+lab:n for (mod,lab),n in sorted(counts.items())},no_manual_test_labels_or_answers=True,
    exploratory=True,official_score_pending=True,format_check_not_proof_of_accuracy=True)
(HERE/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(HERE/'SHA256SUMS.txt').write_text(sha(candidate)+'  submission.json\n',encoding='ascii')
print(json.dumps(report,indent=2),flush=True)
