"""Seal existing verified artifacts and provenance; no inference or upload."""
import datetime
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
D=HERE/'delivery'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    v=read(D/'strict_verification.json')
    assert v['all_passed'] and sha(v['candidate'])==v['candidate_sha256']=='f923f03a28f1c1bc1cbd75588a853a695c9c486f03a8ff685235969066a4e1fe'
    for row in read(D/'artifact_manifest.json')['files']:
        assert sha(D/row['name'])==row['sha256']
    checker=ROOT/'data/official/9_30_release/9_30_test_set/make_submission.py'
    assert sha(checker)=='8c0083d6dac88a421689d7668df37f81138d157c13102c865a8d324707aea5a2'
    log=(D/'official_CLI_checker.txt').read_text(encoding='utf-8')
    assert '格式正確' in log and '65186' in log and '提醒' not in log
    protocol=read(HERE/'formal_protocol.json')
    assert sha(HERE/'formal_protocol.json')==v['protocol_sha256']
    for p,h in protocol['source_bindings'].items():assert sha(p)==h
    receipt=read(HERE/'test_delivery_source_receipt.json')
    for p,h in receipt['bindings'].items():assert sha(p)==h
    sys.path.insert(0,'D:/PVGap26_20261025_v1/packages')
    versions={name:importlib.metadata.version(name) for name in ['torch','torchvision','ultralytics','numpy','opencv-python','shapely']}
    assert versions['torch']=='2.8.0+cpu' and versions['ultralytics']=='8.3.221'
    save(D/'model_sources_and_usage.json',dict(
        baseline=dict(name='Official PRB-FPN/YOLOv7 detector plus official Qwen2.5-0.5B reason baseline',
            source='https://www.aicup.tw/ai-cup-2026-competition',
            archive='aicup_tutorial code.zip',archive_sha256='22db24b7c5d74d97c9a8dce6b518bda32eabce7e6cb1035f08d12c66e26b8202',
            detector_sha256='5d714cefbd37fb8622945eb0833696a77713ee9d20e66cd533c51d22bcddd7b7',
            submitted_file_sha256=v['frozen_reference_sha256'],recomputed_for_test_candidate=False),
        auxiliary=dict(name='Historical PV-fitted YOLO11m-seg, IR ROI fold_0 last.pt',
            weights=protocol['auxiliary_weights'],weights_sha256=protocol['auxiliary_weights_sha256'],
            frozen=True,new_training=False,usage='Class-agnostic masks associated only with fixed baseline IR hotspot instances',
            all_auxiliary_class_outputs_ignored=True,PV_capture_exposure_not_excluded=True,
            historical_training_host_not_globally_health_certified=True),
        runtime=dict(device='CPU float32',versions=versions,private_packages='D:/PVGap26_20261025_v1/packages'),
        commercial_service_used=False,API_key_used=False,images_uploaded_to_model_service=False,
        manual_test_annotation_or_answer_editing=False,main_sampling_and_DINO_experiments_combined=False))
    save(D/'official_CLI_checker_receipt.json',dict(
        observed_exit_code=0,at_local=datetime.datetime.now().astimezone().isoformat(),
        checker=str(checker),checker_sha256=sha(checker),
        test_list_sha256=sha(checker.with_name('test_images.csv')),
        candidate_sha256=sha(v['candidate']),output_log_sha256=sha(D/'official_CLI_checker.txt'),
        command=['.venv-c10-text-Windows-v1/Scripts/python.exe',str(checker),'--check',v['candidate'],
                 '--test-images',str(checker.with_name('test_images.csv'))]))
    save(D/'final_manifest.json',dict(at_local=datetime.datetime.now().astimezone().isoformat(),
        passed=True,candidate_sha256=v['candidate_sha256'],seal_script_sha256=sha(__file__),
        files=[dict(name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.iterdir()) if p.is_file() and p.name!='final_manifest.json'],
        research_diagnostics=dict(path=str(HERE/'localization_diagnostics.json'),sha256=sha(HERE/'localization_diagnostics.json')),
        no_scheduler=True,no_automatic_upload=True))
    print(json.dumps(dict(sealed=True,candidate_sha256=v['candidate_sha256'],versions=versions)))

if __name__=='__main__':main()
