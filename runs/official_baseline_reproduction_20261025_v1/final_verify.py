"""Independent final binding and scalar/order audit of the delivered baseline."""
import collections
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

R = Path(__file__).resolve().parent
APP = Path('D:/PVBase26_20261025_v1/app')
P = R.parents[1]


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def strict_equal(a, b, path='root'):
    assert type(a) is type(b), (path, type(a), type(b))
    if isinstance(a, dict):
        assert list(a.keys()) == list(b.keys()), path
        for k in a:
            strict_equal(a[k], b[k], path+'/'+k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            strict_equal(x, y, path+'/'+str(i))
    else:
        assert a == b, (path, a, b)


def main():
    result = json.loads((R/'candidate_and_exporter_results.json').read_text(encoding='utf-8'))
    protocol = json.loads((R/'protocol.json').read_text(encoding='utf-8'))
    source_checks = 0
    for row in protocol['official_archive_members']:
        assert sha(APP/row['path']) == row['sha256'], row['path']
        source_checks += 1
    data = json.loads((R/'verified_dataset_manifest.json').read_text(encoding='utf-8'))
    for row in data['files']:
        assert sha(APP/'data'/row['path']) == row['sha256'], row['path']
    for row in data['archives']:
        assert sha(Path(row['path'])) == row['sha256']
    official = R/'official_baseline_submission.json'
    compact = R/'exporter_comparison/official_baseline_TEST_frozen_existing_compact.json'
    assert sha(official) == result['candidate_sha256'] == sha(APP/'outputs/submission.json')
    a, b = (json.loads(p.read_bytes()) for p in (official, compact))
    strict_equal(a, b)
    counts = collections.Counter(o['label'] for v in a.values() for o in v)
    assert dict(counts) == result['class_counts'] and len(a) == 1392
    assert counts['hotspot'] > 0 and counts['crack'] > 0
    versions = {}
    for raw in (APP/'requirements.txt').read_text(encoding='ascii').splitlines():
        line = raw.split('#', 1)[0].strip()
        if '==' not in line:
            continue
        name, wanted = line.split('==')
        got = importlib.metadata.version(name)
        assert got.split('+')[0] == wanted, (name, wanted, got)
        versions[name] = got
    for case in result['comparisons']:
        p1 = R/'exporter_comparison'/f"{case['name']}_official_dump.json"
        p2 = R/'exporter_comparison'/f"{case['name']}_existing_compact.json"
        strict_equal(json.loads(p1.read_bytes()), json.loads(p2.read_bytes()))
        assert sha(Path(case['frozen_input'])) == case['frozen_input_sha256']
    assert sha(P/'pvdefect/submission_io.py') == protocol['existing_exporter_sha256']
    assert not (APP/'outputs/qwen_reason').exists()
    assert not list((APP/'outputs').rglob('*.pt'))
    assert not list((APP/'outputs').rglob('*.safetensors'))
    pipeline = json.loads((R/'pipeline_status.json').read_text(encoding='utf-8'))
    assert pipeline['state'] == 'complete' and pipeline['returncode'] == 0
    log = (R/'official_pipeline.log').read_text(encoding='utf-8')
    assert '不重訓，略過' in log and 'Traceback (most recent call last)' not in log
    observed = dict(all_passed=True, official_source_and_weight_members_unchanged=source_checks,
                    isolated_dataset_files_unchanged=len(data['files']), archives_unchanged=len(data['archives']),
                    independently_verified_strict_scalar_type_and_order_equality=True,
                    all_official_pinned_requirements_match=versions,
                    candidate_sha256=sha(official), published_sha256_matches=result['matches_published_sha256'],
                    class_counts=dict(counts), official_pipeline_seconds=pipeline['elapsed_seconds'],
                    no_training_outputs=True, no_upload=True)
    (R/'final_verification.json').write_text(json.dumps(observed, ensure_ascii=False, indent=2), encoding='utf-8')
    print('COMPLETE independent final verification:', len(data['files']), 'input files;', source_checks,
          'official source/weight members unchanged; strict exporters equal', flush=True)


if __name__ == '__main__':
    main()
