"""Reconstruct the frozen canonical input package in RAM, without fitting masks."""
import ast
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time

def build(destination):
    import cv2
    import numpy as np
    from PIL import Image
    from common import read,sha
    from pvdefect.runtime_paths import resolve_input
    here=Path(destination);runs=here.parent;source=runs/'hotspot_roi_adaptation_20261030_v1';frozen=runs/'hotspot_module_rectify_transfer_20261030_v1'
    start=time.time();receipt=read(frozen/'RAM_cache_receipt.json')
    assert sha(frozen/'module_transforms.jsonl.gz')==receipt['transform_archive_sha256']
    tree=ast.parse((runs/'hotspot_module_rectify_pilot_20261030_v1/extract.py').read_text(encoding='utf-8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rectify');scope={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(__file__),'exec'),scope)
    rows=read(source/'rows.json');original=np.load(source/'crops_uint8.npy',mmap_mode='r')
    cache=np.empty(original.shape,dtype=np.uint8);by_key=defaultdict(list);filled=np.zeros(len(rows),bool)
    with gzip.open(frozen/'module_transforms.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            record=json.loads(line);by_key[record['key']].append(record)
    assert len(by_key)==1046
    for key,records in by_key.items():
        path=resolve_input(rows[records[0]['row_id']]['image']);assert sha(path)==rows[records[0]['row_id']]['image_sha256']
        with Image.open(path) as image:gray=np.asarray(image.convert('L')).copy()
        for record in records:
            index=record['row_id'];row=rows[index]
            assert row['key']==key and row['index']==record['index'] and not filled[index]
            if record['matched']:
                cache[index],transform=scope['rectify'](gray,record['mask_points'],cv2,np,Image)
                assert transform==record['transform']
            else:cache[index]=original[index]
            filled[index]=True
    assert filled.all()
    digest=hashlib.sha256(memoryview(cache).cast('B')).hexdigest();assert digest==receipt['raw_pixels_sha256']
    proof=dict(rows=len(rows),frames=1046,matched=receipt['matched'],fallback=receipt['fallback'],
        raw_pixels_sha256=digest,independent_reconstruction_bit_exact=True,disk_pixel_cache_written=False,
        canonical_bytes_RAM_only=int(cache.nbytes),training_labels_not_used_for_crop_construction=True,
        transform_archive_sha256=sha(frozen/'module_transforms.jsonl.gz'),elapsed_seconds=time.time()-start)
    (here/'canonical_RAM_receipt.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print('CANONICAL RAM CACHE '+json.dumps(proof),flush=True)
    return cache
