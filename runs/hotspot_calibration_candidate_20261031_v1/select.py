"""Select a reviewable exploratory candidate; do not rewrite strict study gates."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from pvdefect.experiment_budget import reserve_experiment
TRIALS=[('actual','hotspot_eo_global_context_recovery_20261031_v1'),
        ('constant','hotspot_eo_constant_context_20261031_v1')]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def register():
    assert not (HERE/'exploratory_delivery_plan.json').exists()
    plan=dict(registered_at=datetime.now().astimezone().isoformat(),
        purpose='Official diagnostic test of a positive component-level all12 pooled result, not a declaration that low official hotspot F1 is solved',
        authorization='User explicitly permits autonomous experiments and worthwhile uploadable tests after cross-capture improvement evidence',
        decision_origin='Exploratory engineering judgment after observing actual-EO all12 F1 .90471253 versus .90016367 and six extra negative-capture false positives; not a preregistered confirmatory scientific claim',
        selection='Wait for constant-context trial complete or preregistered pilot futility; among independently audited all12 trials satisfying all original gates except zero additional negative false positives, prefer any strict-passing model, then highest pooled Hot F1; tie prefer constant context',
        strict_study_acceptance_flags_and_failed_gates_remain_unchanged=True,
        zero_extra_negative_false_positive_gate_not_relabelled_passed=True,
        exploratory_submission_eligibility_distinct_from_strict_research_qualification=True,
        no_threshold_epoch_or_test_answer_selection=True,threshold=.95,
        fresh_all12_fit_from_original_source_initializer_required=True,
        final_checkpoint_requires_tensor_and_prediction_reload_parity=True,
        official_grader_check_SHA_and_fixed_field_comparison_required=True,
        limits=['All captures have research exposure.',
                'Only new fitted classifier components exclude held-out captures; fixed proposal providers may have training exposure.',
                'Metric is a local reconstruction, not the organizer hidden evaluator.',
                'Extra false positives and unknown text scores can negate gains on the official test.',
                'One sampler seed and four positive captures do not establish statistical or unseen-site robustness.'],
        no_manual_test_labels_or_answers=True,no_paid_API=True,no_scheduler=True)
    with reserve_experiment(HERE,500000):
        (HERE/'exploratory_delivery_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print('Exploratory delivery policy registered; original strict failure flags remain unchanged; no training or test inference.')

def select():
    assert not (HERE/'selection.json').exists()
    const=HERE.parent/TRIALS[1][1]
    assert read(const/'launch_receipt.json')['completed']
    choices=[];records=[]
    for variant,name in TRIALS:
        root=HERE.parent/name;result=read(root/'result.json')
        record=dict(variant=variant,root=str(root),result_sha256=sha(root/'result.json'),
                    all12_completed=result['all12_folds_completed'],strict_acceptance_passed=result['promotion_passed'])
        if not result['all12_folds_completed']:
            assert result['pilot_failed'];record['excluded']='Preregistered pilot futility; no all12 inference'
        else:
            audit=read(root/'independent_audit.json');assert audit['audit_passed']
            assert audit['result_sha256']==record['result_sha256']
            gates=result['gates'];eligible=all(value for key,value in gates.items() if key!='every_negative_capture_false_hotspots_not_increased')
            record.update(audit_sha256=sha(root/'independent_audit.json'),gates=gates,
                exploratory_eligible=eligible,pooled_Hot_F1=result['pooled']['eo_context']['classes']['hotspot']['F1'],
                fixed_reference_Hot_F1=result['pooled']['reference']['classes']['hotspot']['F1'],
                new_negative_hotspots=sum(result['results'][f'G{i:02}']['gains']['hotspot_count_delta'] for i in range(5,13)))
            if eligible:choices.append(record)
        records.append(record)
    assert choices,'No sufficiently supported candidate; do not generate a test file'
    winner=max(choices,key=lambda v:(v['strict_acceptance_passed'],v['pooled_Hot_F1'],v['variant']=='constant'))
    outcome=dict(selected=winner,compared=records,selected_at=datetime.now().astimezone().isoformat(),
        exploratory_delivery=True,strict_gate_failures_not_overridden=True,
        policy_sha256=sha(HERE/'exploratory_delivery_plan.json'),selection_source_sha256=sha(__file__))
    with reserve_experiment(HERE,500000):
        (HERE/'selection.json').write_text(json.dumps(outcome,indent=2),encoding='utf-8')
    print(json.dumps(outcome,indent=2))

if __name__=='__main__':
    if sys.argv[1:] == ['--register']:register()
    else:select()
