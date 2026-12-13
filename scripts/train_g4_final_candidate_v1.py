"""Two fixed-last full-train fits for one preregistered diagnostic submission.

Reuse the verified G4 numerical trainer, not any historical fitted weights.
All 625 permitted train frames per modality; no dev, lockbox or test in fitting.
"""
import argparse, copy, json, os, shutil
from pathlib import Path
from scripts import rebuild_stable_content_roi_cv_v2 as cv

P = Path.cwd().resolve()
CV = P / 'runs/rebuild_g4_stable_content_roi_paired_cv_phash8_v1'
R = P / 'runs/leaderboard_20261008_g4_irROI_eoControl_v1'
PREP = P / 'runs/leaderboard_20261008_g4_preparation_v1'

def prepare():
    assert not R.exists(), 'Independent final version; no overwrite or retry'
    old = cv.read(CV/'protocol.json')
    assert cv.read(CV/'verification.json')['all_checks_passed']
    independent = cv.read(CV/'Windows_independent_training_verification_v1.json')
    assert independent['complete_training_execution_independently_verified']
    cv.preflight(old)
    assert shutil.disk_usage(CV).free > 8*1024**3
    R.mkdir()
    for folder in ['inputs','resources']:
        shutil.copytree(CV/folder, R/folder)
    p = copy.deepcopy(old)
    stems = sorted(p['group_of_train_stem'])
    assert len(stems)==625
    for arm,mod in [('roi','IR'),('control','EO')]:
        for kind in ['images','labels']:
            dest=R/'derived'/arm/mod/kind;dest.mkdir(parents=True)
            ext='.png' if kind=='images' else '.txt'
            for stem in stems:
                src=CV/'derived'/arm/mod/kind/(stem+ext)
                expected=old['derived_image_sha256' if kind=='images' else 'derived_label_sha256'][str(src.relative_to(P))]
                assert cv.digest(src)==expected
                shutil.copyfile(src,dest/src.name)
                assert cv.digest(dest/src.name)==expected
    p['folds']=[dict(fit_stems=stems,fit_groups=sorted(set(p['group_of_train_stem'].values())),heldout_stems=[],heldout_groups=[])]
    p['detector']['initial_checkpoint']=str((R/'resources/yolo11m-seg.pt').relative_to(P))
    p.update(purpose='One diagnostic final candidate: fresh IR ROI + EO control, fixed120 last; unchanged train-bank text retrieval',
        guest_root=str(R),final_full_train_frames_per_modality=625,dev_evaluated=False,
        full_pipeline_dev_authorized=False,not_promoted_as_complete_pipeline=True,
        hypothesis='Train-only G4 IR ROI and retained EO control direct classes improve official anomaly localization relative to the last .1879221 submission; unchanged train-bank text retrieval may obtain valid anomaly matches.',
        candidate_arms={'IR':'roi','EO':'control'},submission_cuts={'IR':{'solar_panel':.3,'hotspot':.3},'EO':{'solar_panel':.7,'crack':.7}},
        confidence_source='Frozen G4 common-cut train-group CV, no test calibration',
        test_in_model_selection=False,known_memory_faults_resolved=False,memory_health_clearance=False)
    p['frozen_inputs_sha256'].update({str(q.relative_to(P)):cv.digest(q) for q in [Path(__file__).resolve(),P/'scripts/run_g4_final_candidate_job_v1.py',P/'scripts/infer_g4_final_candidate_v1.py',CV/'Windows_independent_training_verification_v1.json',PREP/'candidate_preregistration_v1.json']})
    for folder in ['inputs','resources']:
        p['frozen_inputs_sha256'].update({str(q.relative_to(P)):cv.digest(q) for q in (R/folder).iterdir() if q.is_file()})
    for kind,field in [('images','derived_image_sha256'),('labels','derived_label_sha256')]:
        for arm,mod in [('roi','IR'),('control','EO')]:
            p[field].update({str(q.relative_to(P)):cv.digest(q) for q in sorted((R/'derived'/arm/mod/kind).iterdir())})
    cv.dump(R/'protocol.json',p)
    stages=[dict(name=f'{mod}_{arm}_fold0_train',argv=['.venv-round7/bin/python','-B','-X',f'pycache_prefix={R}/runtime_bytecode/{mod}','-u','-m','scripts.train_g4_final_candidate_v1','train','--modality',mod]) for mod,arm in [('IR','roi'),('EO','control')]]
    cv.dump(R/'job_plan.json',dict(stages=stages,protocol_sha256=cv.digest(R/'protocol.json'),known_memory_faults_resolved=False,memory_health_clearance=False,human_authorized_training=True,full_train_fits=2,total_fixed_epochs=240,selection='fixed last.pt',no_dev_test_lockbox_fit=True,no_automatic_submission=True))
    print('TWO FINAL FULL625 TRAIN FITS FROZEN',cv.digest(R/'protocol.json'),flush=True)

def train(mod):
    cv.ROOT=R;cv.BASE=R;cv.PREP=PREP
    cv.train(mod,0,cv.read(R/'protocol.json')['candidate_arms'][mod])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['prepare','train']);a.add_argument('--modality',choices=['IR','EO']);v=a.parse_args()
    prepare() if v.action=='prepare' else train(v.modality)
