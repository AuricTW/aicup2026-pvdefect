"""Freeze predictions; compare the official JSON dump with the existing lossless exporter.

Never calls a detector, reason model, NMS, geometry repair, or rounding function.
"""
import ast
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

R = Path(__file__).resolve().parent
P = R.parents[1]
APP = Path('D:/PVBase26_20261025_v1/app')
EXPECTED = '7a45f309436cfbe2e3b53760ad799d85a866217afd14efe3809a6f664ab5096e'


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def fingerprints(sub):
    return dict(
        complete_ordered_json=canonical(sub),
        image_order=canonical(list(sub)),
        geometry=canonical([[k, [o['points'] for o in v]] for k, v in sub.items()]),
        classes=canonical([[k, [o['label'] for o in v]] for k, v in sub.items()]),
        reasons=canonical([[k, [[('reason' in o), o.get('reason')] for o in v]] for k, v in sub.items()]),
    )


def check(p, csv_path):
    cp = subprocess.run([sys.executable, '-I', '-X', 'utf8', str(APP/'data/make_submission.py'),
                         '--check', str(p), '--test-images', str(csv_path)],
                        capture_output=True, text=True, encoding='utf-8')
    (R/'exporter_comparison'/f'{p.stem}_checker.log').write_text(cp.stdout+cp.stderr, encoding='utf-8')
    assert cp.returncode == 0, (p, cp.stdout, cp.stderr)
    assert '警告' not in cp.stdout
    return cp.returncode


def compare(name, source, compact_dump, csv_path):
    value = load(source)
    original_sha = sha(source)
    official = R/'exporter_comparison'/f'{name}_official_dump.json'
    existing = R/'exporter_comparison'/f'{name}_existing_compact.json'
    # Exact serialization call found in the frozen official infer_submission.py.
    with official.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False)
    compact_dump(existing, value)
    expected = fingerprints(value)
    for out in (official, existing):
        got = load(out)
        assert got == value
        assert list(got) == list(value)
        assert fingerprints(got) == expected
        for k in value:
            assert len(got[k]) == len(value[k])
            for a, b in zip(got[k], value[k]):
                assert list(a) == list(b), 'Object field order changed'
        check(out, csv_path)
    assert sha(source) == original_sha
    result = dict(name=name, frozen_input=str(source), frozen_input_sha256=original_sha,
                  keys=len(value), objects=sum(map(len, value.values())), fingerprints=expected,
                  exact_semantic_and_order_equality=True, official_and_existing_checker_passed=True,
                  official_dump_sha256=sha(official), existing_compact_sha256=sha(existing),
                  official_dump_bytes=official.stat().st_size, existing_compact_bytes=existing.stat().st_size,
                  byte_identical=sha(official) == sha(existing),
                  no_model_calls=True, no_coordinate_or_label_or_reason_changes=True)
    print('PASS fixed-content exporters:', name, result['keys'], 'images', result['objects'], 'objects', flush=True)
    return result


def main():
    assert json.loads((R/'pipeline_status.json').read_text(encoding='utf-8'))['state'] == 'complete'
    protocol = load(R/'protocol.json')
    exporter = P/'pvdefect/submission_io.py'
    assert sha(exporter) == protocol['existing_exporter_sha256']
    outdir = R/'exporter_comparison'
    outdir.mkdir(exist_ok=False)
    shutil.copyfile(exporter, outdir/'frozen_existing_submission_io.py')
    spec = importlib.util.spec_from_file_location('frozen_existing_submission_io', outdir/'frozen_existing_submission_io.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    official_source = APP/'reason/infer_submission.py'
    tree = ast.parse(official_source.read_text(encoding='utf-8'))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'json.dump']
    assert len(calls) == 1
    assert ast.unparse(calls[0]) == 'json.dump(sub, f, ensure_ascii=False)'
    source = APP/'outputs/submission.json'
    supplied = R/'official_baseline_submission.json'
    assert not supplied.exists()
    shutil.copyfile(source, supplied)
    assert sha(source) == sha(supplied)
    check(supplied, APP/'data/test_images.csv')
    # First verify the same serialization paths on archived training-validation predictions.
    fixture = P/'artifacts/analysis_round1_geometry_v2/validation_submission.json'
    assert sha(fixture) == 'fd7fb12a536f72766f536d2f1efbd260c4913a0fd3226e1ee3c6d2b63f01f51f'
    fixture_csv = outdir/'TRAIN_VALIDATION_ONLY_images.csv'
    with fixture_csv.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['filename'])
        w.writerows([[k] for k in load(fixture)])
    rows = [compare('TRAIN_VALIDATION_ONLY', fixture, module.compact_dump, fixture_csv),
            compare('official_baseline_TEST_frozen', supplied, module.compact_dump, APP/'data/test_images.csv')]
    # With identical dump settings, parsing and re-dumping must reproduce our official file bytes.
    assert rows[1]['official_dump_sha256'] == sha(supplied)
    sub = load(supplied)
    counts = collections.Counter(o['label'] for v in sub.values() for o in v)
    anomalies = [o for v in sub.values() for o in v if o['label'] in ('hotspot', 'crack')]
    assert all(isinstance(o.get('reason'), str) and o['reason'].strip() for o in anomalies)
    result = dict(primary_upload_candidate=str(supplied), candidate_sha256=sha(supplied),
                  official_published_sha256=EXPECTED, matches_published_sha256=sha(supplied) == EXPECTED,
                  images=len(sub), objects=sum(counts.values()), class_counts=dict(counts),
                  nonempty_anomaly_reasons=len(anomalies), format_checker_passed=True,
                  official_serializer_source_sha256=sha(official_source),
                  existing_exporter_source_sha256=sha(exporter), comparisons=rows,
                  official_score_not_measured=True, no_upload=True, no_training=True)
    (R/'candidate_and_exporter_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (R/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(R).as_posix()}' for p in
                                 [supplied, outdir/'official_baseline_TEST_frozen_existing_compact.json'])+'\n', encoding='utf-8')
    print('COMPLETE upload candidate', sha(supplied), 'published exact match', result['matches_published_sha256'], flush=True)


if __name__ == '__main__':
    main()
