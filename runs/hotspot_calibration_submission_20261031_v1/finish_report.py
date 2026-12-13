"""Generate delivery evidence only after the whole export and checker pass."""
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];RUNS=HERE.parent
sys.path.insert(0,str(PROJECT))
from pvdefect.experiment_budget import reserve_experiment,require_space
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(HERE/'launch_receipt.json')['completed']
validation=read(HERE/'validation.json');assert validation['passed'] and validation['submission_sha256']==sha(HERE/'submission.json')
fit=RUNS/'hotspot_calibration_candidate_20261031_v1';selected=read(fit/'selection.json')['selected'];trial=Path(selected['root'])
cert=RUNS/'hotspot_calibration_checkpoint_recovery_20261031_v1'
result=read(trial/'result.json');assert result['all12_folds_completed']
external=read(RUNS/'hotspot_thermal_init_20261030_v1/data_receipt.json')
with reserve_experiment(HERE,200000):
    provenance=dict(
        fixed_reference=dict(path=str(RUNS/'IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json'),sha256='f923f03a28f1c1bc1cbd75588a853a695c9c486f03a8ff685235969066a4e1fe'),
        selected_trial=selected,strict_original_gate_failures_preserved=True,exploratory_not_confirmatory=True,
        classifier=dict(base='facebook/dinov2-base',source='https://huggingface.co/facebook/dinov2-base',license='Apache-2.0',
            encoder_file_sha256='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841',
            fit_delta=read(cert/'completed.json')['retained_delta_sha256'],context_mode=selected['variant'],
            usage='Frozen first11 blocks, trained last block11+binary head+1536 context weights; unchanged source initializer; canonical IR pixels; actual global EO or constant fit EO mean as selected'),
        external_data=dict(name='RaptorMaps/InfraredSolarModules',source=external['source_url'],revision=external['revision'],
            license=external['license'],license_url=external['license_url'],license_sha256=external['license_sha256'],
            images_selected=external['selected'],usage='Source-only binary thermal pretraining and fixed .25 source BCE rehearsal; no new test annotations',
            external_parent_capture_overlap_unknown=True,internal_hash_validation_not_capture_independent=True),
        mask_provider=dict(weights_sha256='f3699002efdf9f5a0d5a03104d8c8fbe83d15b9e1be34944d9f085fbcf61735f',
            upstream='Ultralytics8.3.221 YOLO11m segmentation',license='AGPL-3.0',
            license_source='https://github.com/ultralytics/ultralytics/blob/v8.3.221/LICENSE',
            usage='Fixed geometry only, class scores ignored, one-to-one association; no retraining',
            legacy_train_val_same_fit_list=True,legacy_memory_health_clearance_not_established=True),
        reason_model=dict(supplied_model='Official supplied SFT Qwen2.5-0.5B checkpoint',
            training_code_default_parent='Qwen/Qwen2.5-0.5B-Instruct',
            parent_source='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',parent_license='Apache-2.0',
            exact_supplied_weights_identified_by='reason_protocol.json source_bindings',
            usage='Only newly promoted machine hotspots; greedy80 tokens, batch8, snap to official training candidate bank; all old reasons copied',
            commercial_service_used=False),
        format_checker=dict(source='Official provided app/data/make_submission.py',sha256=validation['official_checker_sha256'],exit_code=0),
        no_schedules=True,no_manual_test_labels_or_answers=True,no_paid_API=True,
        limits=['All groups are research-exposed; fixed detector and mask providers have PV exposure.',
                'These are component holdouts and a local metric reconstruction, not an independent complete official evaluator.',
                'Extra false positives, domain shift, region pairing and unknown text scoring may negate official gains.',
                'No claim that low official hotspot F1 is solved before an official test.'],
        storage=require_space(HERE,0,runtime=True),
        blocked_cache_retirement=read(RUNS/'storage_feature_cache_retirement_20261031_v1/blocked.json'))
    provenance['checkpoint_metadata_recovery']=read(cert/'completed.json')
    (HERE/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=[str(HERE/'submission.json'),f"SHA-256: {validation['submission_sha256']}",
        f"官方格式檢查通過；1392張、65186物件；自動新增熱點{validation['changed_IR_solar_to_hotspot']}個。",
        f"本機12組元件留出Hot F1：{selected['fixed_reference_Hot_F1']:.8f} → {selected['pooled_Hot_F1']:.8f}。",
        f"選用{selected['variant']}情境；新增負例誤報{selected['new_negative_hotspots']}；原嚴格門檻通過={selected['strict_acceptance_passed']}。",
        '這是探索性官方測試候選；正式分數待上傳，不能宣稱低分問題已攻克。',
        'EO、既有hotspot與crack及其reason均與f923逐物件相同；新熱點由模型自動產生並用官方Qwen生成reason。',
        '全部拍攝群已有研究曝光，固定檢測器及遮罩的訓練曝光未排除，本機指標不等同完整盲測。',
        f"專案保守計費容量{provenance['storage']['project']['charged_bytes']/1e9:.3f}GB／75GB；沒有新排程或付費API。",
        '95.6MB舊特徵快取刪除被自動審查拒絕（blocked by policy），檔案保留，改以串流匯出控制空間。']
    (HERE/'DELIVERY_zhTW.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(path=str(HERE/'submission.json'),sha256=validation['submission_sha256'],charged_project_bytes=provenance['storage']['project']['charged_bytes'])))
