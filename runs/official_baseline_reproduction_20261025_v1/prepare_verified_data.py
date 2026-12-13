"""Create isolated inputs directly from the original release archives; no labels for test."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import time

P = Path(__file__).resolve().parents[2]
R = Path(__file__).resolve().parent
APP = Path('D:/PVBase26_20261025_v1/app')


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def main():
    import zipfile
    start = time.time()
    rows, archives = [], []
    print('START original dataset ZIP CRC validation and isolated extraction', flush=True)
    for name, split in [('9_16_train_set.zip', 'train'), ('9_30_test_set.zip', 'test')]:
        p = P/'data/raw'/name
        archives.append(dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)))
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                n = Path(i.filename)
                if i.is_dir() or split not in n.parts:
                    continue
                parts = n.parts[n.parts.index(split):]
                assert len(parts) == 4 and parts[1] in ('EO', 'IR')
                assert parts[2] in (('image', 'label') if split == 'train' else ('image',))
                assert '..' not in parts and not n.is_absolute()
                data = z.read(i)  # zipfile verifies member CRC on complete read
                out = APP/'data'/Path(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open('xb') as f:
                    f.write(data)
                rows.append(dict(path='/'.join(parts), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), crc_verified=True))
    counts = collections.Counter('/'.join(r['path'].split('/')[:3]) for r in rows)
    assert counts == {'train/EO/image': 1046, 'train/EO/label': 1046,
                      'train/IR/image': 1046, 'train/IR/label': 1046,
                      'test/EO/image': 696, 'test/IR/image': 696}, counts
    kit = P/'runs/official_baseline_review_20261025_v1/evaluation_kit/author-kit_1012'
    for name in ('make_submission.py', 'test_images.csv', 'sample_submission.json'):
        dest = APP/'data'/name
        assert not dest.exists()
        shutil.copyfile(kit/name, dest)
        assert sha(kit/name) == sha(dest)
    result = dict(archives=archives, files=rows, counts=dict(counts), elapsed_seconds=time.time()-start)
    (R/'verified_dataset_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('COMPLETE verified datasets', dict(counts), 'seconds', round(time.time()-start, 1), flush=True)


if __name__ == '__main__':
    main()
