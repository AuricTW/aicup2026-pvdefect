"""Export only a pre-gated, frozen geometry contrast; never upload anything."""
import collections
import contextlib
import copy
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / 'runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json'
BASE_SHA = '7abd049ad0d9a0295e025138e2c71a25431ebd889987f2b41fc80c92b4b8099a'
PROTOCOL_SHA = '22a24312e8cb96cfdcbee8d028f97c7735d17cc47fc612f5c48a8d74f6656277'
CHECKER = ROOT / 'data/official/9_30_release/9_30_test_set/make_submission.py'
CHECKER_SHA = '8c0083d6dac88a421689d7668df37f81138d157c13102c865a8d324707aea5a2'
TEST_LIST = CHECKER.with_name('test_images.csv')
EXPECTED_COUNTS = dict(solar_panel=64523, hotspot=611, crack=52)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reject_constant(value):
    raise ValueError('Non-finite JSON constant: ' + value)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        assert key not in result, ('Duplicate JSON field', key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      parse_constant=reject_constant, object_pairs_hook=unique_pairs)


def strict(value):
    # Preserves field order and int/float spelling, unlike Python's 1 == 1.0.
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(strict(value).encode('utf-8')).hexdigest()


def official_dump(path, value):
    # Original official infer_submission.py serialization, shared by both arms.
    with Path(path).open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def main():
    from PIL import Image
    from shapely.geometry import Polygon

    assert sha(BASELINE) == BASE_SHA
    protocol_path = HERE / 'formal_protocol.json'
    assert sha(protocol_path) == PROTOCOL_SHA
    protocol = read(protocol_path)
    for path, expected in protocol['source_bindings'].items():
        assert sha(path) == expected, path
    assert sha(protocol['auxiliary_weights']) == protocol['auxiliary_weights_sha256']
    assert sha(CHECKER) == CHECKER_SHA
    local_results = {}
    for split in ['fit', 'inner', 'outer']:
        result = read(HERE / (split + '_result.json'))
        assert result['gate_passed'] and result['protocol_sha256'] == PROTOCOL_SHA
        assert result['objects_classes_confidences_and_text_unchanged']
        assert result['model_weights_unchanged']
        assert result['control']['classes']['solar_panel'] == result['primary']['classes']['solar_panel']
        local_results[split] = dict(
            control_hotspot=result['control']['classes']['hotspot']['F1'],
            primary_hotspot=result['primary']['classes']['hotspot']['F1'],
            diagnostic_shape_hotspot=result['diagnostic_shape']['classes']['hotspot']['F1'],
            gain=result['hotspot_F1_gain'], IoU50_pair_gain=result['IoU50_pair_gain'],
            modified=result['modified'], gate_passed=True,
            result_sha256=sha(HERE / (split + '_result.json')))

    result = read(HERE / 'test_result.json')
    assert result['reference_sha256'] == BASE_SHA
    assert result['protocol_sha256'] == PROTOCOL_SHA and result['model_weights_unchanged']
    assert result['objects_classes_confidences_and_text_unchanged']
    baseline = read(BASELINE)
    refined = read(HERE / 'test_refined_predictions.json')
    with TEST_LIST.open(encoding='utf-8', newline='') as stream:
        test_ids = [row['filename'] for row in csv.DictReader(stream)]
    assert len(test_ids) == len(set(test_ids)) == 1392
    assert set(baseline) == set(test_ids)
    assert set(refined) == {key for key in baseline if '/IR/' in key}
    treatment = copy.deepcopy(baseline)
    changed = []
    reasons_before, reasons_after, nonhot_before, nonhot_after = [], [], [], []
    counts_before, counts_after = collections.Counter(), collections.Counter()
    fixed_identity_before, fixed_identity_after = [], []
    sizes = {}
    params = protocol['parameters']

    for key, original in baseline.items():
        if '/IR/' in key:
            updates = refined[key]['objects']
            assert len(updates) == len(original)
            for index, (before, update) in enumerate(zip(original, updates)):
                if before['label'] == 'hotspot':
                    assert strict({k: v for k, v in before.items() if k != 'points'}) == strict(
                        {k: v for k, v in update.items() if k != 'points'})
                    treatment[key][index]['points'] = copy.deepcopy(update['points'])
                else:
                    assert strict(before) == strict(update)
        assert len(treatment[key]) == len(original)
        for index, (before, after) in enumerate(zip(original, treatment[key])):
            counts_before[before['label']] += 1
            counts_after[after['label']] += 1
            fixed_identity_before.append([key, index, {k: v for k, v in before.items() if k != 'points'}])
            fixed_identity_after.append([key, index, {k: v for k, v in after.items() if k != 'points'}])
            if before['label'] in ['hotspot', 'crack']:
                assert isinstance(before.get('reason'), str) and before['reason'].strip()
                reasons_before.append([key, index, before['reason']])
                reasons_after.append([key, index, after['reason']])
            if '/IR/' not in key or before['label'] != 'hotspot':
                assert strict(before) == strict(after)
                nonhot_before.append([key, index, before])
                nonhot_after.append([key, index, after])
            elif strict(before['points']) != strict(after['points']):
                assert list(before) == list(after)
                points = after['points']
                assert 3 <= len(points) <= 100
                assert all(len(p) == 2 and all(type(v) in [int, float] and math.isfinite(v) for v in p) for p in points)
                oldpoly, newpoly = Polygon(before['points']), Polygon(points)
                assert oldpoly.is_valid and oldpoly.area > 0
                assert newpoly.is_valid and newpoly.area > 0
                if key not in sizes:
                    with Image.open(Path('D:/PVBase26_20261025_v1/app/data') / key) as image:
                        sizes[key] = image.size
                width, height = sizes[key]
                assert all(0 <= x <= width and 0 <= y <= height for x, y in points)
                ol, ot, or_, ob = oldpoly.bounds
                nl, nt, nr, nb = newpoly.bounds
                ow, oh, nw, nh = or_ - ol, ob - ot, nr - nl, nb - nt
                ratios = [nw / ow, nh / oh]
                shift = math.hypot(((nl + nr) - (ol + or_)) / (2 * ow),
                                   ((nt + nb) - (ot + ob)) / (2 * oh))
                iou = oldpoly.intersection(newpoly).area / oldpoly.union(newpoly).area
                area_ratio = newpoly.area / oldpoly.area
                assert min(ratios) >= params['min_axis_ratio'] and max(ratios) <= params['max_axis_ratio']
                assert shift <= params['max_normalized_center_shift']
                assert iou >= params['min_iou'] and area_ratio >= params['min_polygon_area_ratio']
                changed.append(dict(key=key, index=index, old_points=before['points'],
                    new_points=points, original_to_refined_iou=iou, area_ratio=area_ratio,
                    axis_ratios=ratios, normalized_center_shift=shift))

    assert counts_before == counts_after == collections.Counter(EXPECTED_COUNTS)
    assert strict(reasons_before) == strict(reasons_after) and len(reasons_before) == 663
    assert strict(nonhot_before) == strict(nonhot_after)
    assert strict(fixed_identity_before) == strict(fixed_identity_after)
    assert list(baseline) == list(treatment)
    assert 0 < len(changed) == result['modified']
    audit_ids = {(row['key'], row['pred_index']) for row in read(HERE / 'test_geometry_audit.json')
                 if row['primary_geometry_changed']}
    assert audit_ids == {(row['key'], row['index']) for row in changed}
    inputs = read(HERE / 'test_input_audit.json')
    needed = {key for key, objects in baseline.items() if '/IR/' in key and any(o['label'] == 'hotspot' for o in objects)}
    assert {row['key'] for row in inputs} == needed and len(inputs) == len(needed)
    for row in inputs:
        path = Path('D:/PVBase26_20261025_v1/app/data') / row['key']
        assert sha(path) == row['source_sha256'] == protocol['test_image_sha256'][row['key']]

    delivery = HERE / 'delivery'
    delivery.mkdir(exist_ok=False)
    control = delivery / 'control_official_baseline.json'
    candidate = delivery / 'submission_IR_hotspot_geometry_only.json'
    official_dump(control, baseline)
    assert sha(control) == BASE_SHA, 'Control must reproduce the submitted baseline byte-for-byte'
    official_dump(candidate, treatment)
    assert strict(read(control)) == strict(baseline)
    assert strict(read(candidate)) == strict(treatment)

    spec = importlib.util.spec_from_file_location('frozen_official_checker', CHECKER)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker_results = {}
    for path in [control, candidate]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            errors = checker.check(str(path), test_ids)
        (delivery / (path.stem + '_format_check.txt')).write_text(output.getvalue(), encoding='utf-8')
        assert not errors, errors
        checker_results[path.name] = dict(passed=True, errors=errors, checker_sha256=sha(CHECKER))

    verification = dict(all_passed=True, at_local=datetime.datetime.now().astimezone().isoformat(),
        candidate=str(candidate), candidate_sha256=sha(candidate), candidate_bytes=candidate.stat().st_size,
        control_sha256=sha(control), frozen_reference_sha256=BASE_SHA,
        byte_identical_control=True, shared_official_serializer=True,
        image_count=len(treatment), object_counts=dict(counts_after),
        modified_IR_hotspot_instances=len(changed), modified_images=len({r['key'] for r in changed}),
        all_other_content_types_and_order_unchanged=True,
        anomaly_reason_count=len(reasons_after), reasons_sha256=fingerprint(reasons_after),
        nonhotspot_and_EO_content_sha256=fingerprint(nonhot_after),
        fixed_identity_sha256=fingerprint(fixed_identity_after),
        all_changed_polygons_valid_finite_in_bounds=True,
        auxiliary_input_images=len(inputs), auxiliary_color_conversions=sum(r['fixed_BT601_JPEG100_applied'] for r in inputs),
        official_checker=checker_results, local_reconstruction=local_results,
        full_pipeline_group_independent=False, auxiliary_PV_exposure_not_excluded=True,
        test_ground_truth_used=False, new_training=False, no_automatic_upload=True,
        main_sampling_trial_and_DINO_trial_not_combined=True,
        protocol_sha256=PROTOCOL_SHA, assembler_sha256=sha(__file__),
        test_predictions_sha256=sha(HERE / 'test_refined_predictions.json'),
        test_result_sha256=sha(HERE / 'test_result.json'))
    save(delivery / 'strict_verification.json', verification)
    save(delivery / 'changed_hotspot_geometry.json', changed)
    (delivery / 'SHA256SUMS.txt').write_text(
        ''.join(f'{sha(path)}  {path.name}\n' for path in [control, candidate]), encoding='ascii')
    lines = [
        'IR hotspot 幾何單因素候選；尚未上傳，也沒有官方新分數。',
        '可上傳：' + str(candidate), 'SHA-256：' + sha(candidate),
        f'大小 {candidate.stat().st_size:,} bytes；1,392 張；solar_panel 64,523、hotspot 611、crack 52。',
        f'只更換 {len(changed)} 個 IR hotspot 的 points（{verification["modified_images"]} 張影像）。',
        '物件數與順序、所有類別與文字、全部 EO 及非 hotspot 座標嚴格相同；沒有新增或刪除物件。',
        '同一官方序列化程式產生兩組；control 檔與已提交官方 baseline 全檔 SHA 完全一致。',
        '兩組均通過未修改的官方格式檢查器；候選新多邊形皆有效、有限且在影像內。', '',
        '有標註資料的本機重建對照（非官方分數）：']
    for split, item in local_results.items():
        lines.append(f'{split}: hotspot {item["control_hotspot"]:.8f} -> {item["primary_hotspot"]:.8f}; gain {item["gain"]:+.8f}; IoU>=0.5 配對增減 {item["IoU50_pair_gain"]:+d}；預先門檻通過。')
    lines += ['', '本次能回答：',
        '在固定官方 baseline 物件、類別及描述下，凍結輔助遮罩是否改善官方 hotspot 區域配對與 TIoU？',
        '文字原樣保留；若 F1_TEXT 改變，可檢查幾何配對帶來的連動，不能當成文字生成能力改變。', '',
        '限制與風險：',
        '兩套偵測權重均有歷史 PV 擬合暴露，輔助模型的場景暴露無法排除；G03/G04 結果不是完整管線的未見場景成績。',
        'fit/inner 使用先前 GPU 參考預測，outer 為固定 CPU float32 參考；各組內均固定完全相同的參考物件，但不可把不同組絕對分數當作環境等價證明。',
        '輔助權重來自先前可靠性有疑慮的主機，CPU 有限值與功能重現通過不等於歷史訓練硬體已被全面認證。',
        '測試集部分偽彩色 IR 依官方公式轉換；資料分布和輔助模型仍可能泛化失敗。',
        '保留原 AABB 的診斷組不作為候選；主候選允許邊界與位置改變，沒有進行額外參數搜尋。',
        '沒有刪改 solar_panel；新幾何可能改變 hotspot 與既有面板重疊，這屬於固定實例的幾何對照。',
        '官方隱藏文字參考及評分細節未知；新分數低不能單憑此判定格式有誤。',
        'crack 與 solar_panel 輸入嚴格相同，若官方分項變動，仍須核對跨類配對規則、服務端版本或資料變更。',
        '本機推論，沒有使用商業服務、API key、額外付費設備或人工測試答案。',
        '長時間 fresh capture-group sampling 與 DINO 分類實驗繼續獨立進行，未混入本候選。']
    (delivery / 'review_zhTW.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save(delivery / 'artifact_manifest.json', dict(files=[dict(name=p.name, bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(delivery.iterdir()) if p.is_file()], no_automatic_upload=True))
    print(json.dumps(dict(passed=True, candidate=str(candidate), sha256=sha(candidate),
        changed_hotspots=len(changed), local_outer_gain=local_results['outer']['gain'])))


if __name__ == '__main__':
    main()
