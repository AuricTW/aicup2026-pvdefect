"""Frozen generic DINO global RGB features; no labels or ROI correspondence."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import time


def build(scope,rows):
    torch,np=scope['torch'],scope['np'];HERE=scope['HERE'];RUNS=HERE.parent
    from common import read,sha,MAIN
    from pvdefect.runtime_paths import resolve_input
    from eo_context import full_state_hash
    from PIL import Image
    manifest={r['key']:r for r in read(MAIN/'group_dataset_manifest.json')['records']}
    keys=sorted({r['key'] for r in rows});assert len(keys)==1046
    indices={key:i for i,key in enumerate(keys)};row_to_image=np.asarray([indices[r['key']] for r in rows],np.int64)
    tree=ast.parse((RUNS/'hotspot_roi_adaptation_20261030_v1/gpu_trial.py').read_text(encoding='utf-8'))
    original=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='Model');node=copy.deepcopy(original);node.name='GenericEOModel'
    namespace=dict(torch=torch,AutoModel=scope['AutoModel'],ENCODER=scope['ENCODER'])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(__file__),'exec'),namespace)
    torch.manual_seed(1);model=namespace['GenericEOModel'](False).to('cuda').eval();before=full_state_hash(model)
    features=np.empty((len(keys),1536),np.float32);pixel_digest=hashlib.sha256();image_hashes=[];captured=[];started=time.time()
    def hook(module,args):captured.append(args[0].detach().float().cpu().numpy().copy())
    handle=model.head.register_forward_pre_hook(hook)
    try:
        for start in range(0,len(keys),24):
            batch=[]
            for key in keys[start:start+24]:
                eo_key=key.replace('/IR/','/EO/');meta=manifest[eo_key]
                assert eo_key.startswith('train/EO/image/')
                path=resolve_input(meta['image']);digest=sha(path);assert digest==meta['image_sha256']
                with Image.open(path) as image:
                    image=image.convert('RGB');w,h=image.size;side=max(w,h);canvas=Image.new('RGB',(side,side),(124,124,124))
                    canvas.paste(image,((side-w)//2,(side-h)//2));pixels=np.asarray(canvas.resize((224,224),Image.Resampling.BICUBIC)).copy()
                pixel_digest.update(pixels.tobytes());batch.append(pixels);image_hashes.append([eo_key,digest])
            array=np.stack(batch);cpu=torch.from_numpy(array);dev=cpu.to('cuda');assert torch.equal(cpu,dev.cpu())
            x=(dev.permute(0,3,1,2).float()/255-scope['mean'])/scope['std']
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):model(x,torch.zeros(len(batch),device='cuda'))
            assert len(captured)==1;value=captured.pop();assert value.shape==(len(batch),1536) and np.isfinite(value).all()
            features[start:start+len(batch)]=value
            if start==0:print('FROZEN EO FEATURES START '+json.dumps(dict(frames=len(keys),first_batch_seconds=time.time()-started)),flush=True)
    finally:handle.remove()
    assert full_state_hash(model)==before and np.allclose(np.linalg.norm(features,axis=1),1.,atol=1e-4)
    del model;torch.cuda.empty_cache();features.setflags(write=False);row_to_image.setflags(write=False)
    receipt=dict(frames=len(keys),dimension=1536,features_RAM_only_bytes=int(features.nbytes),row_index_RAM_only_bytes=int(row_to_image.nbytes),
        generic_encoder_model='facebook/dinov2-base, frozen original pretrained weights; no thermal initializer and no target fitting',
        encoder_weights_sha256=sha(scope['ENCODER']/'model.safetensors'),generic_full_state_sha256=before,all_generic_weights_unchanged=True,
        input='Full same-stem companion EO RGB image; centered square gray124 padding, PIL bicubic224, ImageNet mean/std; no spatial ROI registration',
        context_role='Global scene condition shared by IR proposals in that image, not a claim of physical module correspondence',
        source_images_all_SHA_verified=len(keys),all_raw_CPU_to_CUDA_batches_bit_exact=True,no_GT_labels_used=True,
        raw_EO_pixels_sha256=pixel_digest.hexdigest(),feature_values_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        row_index_sha256=hashlib.sha256(row_to_image.tobytes()).hexdigest(),no_disk_pixel_or_feature_cache=True,
        elapsed_seconds=time.time()-started)
    (HERE/'EO_feature_RAM_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    (HERE/'EO_image_bindings.json').write_text(json.dumps(image_hashes,indent=2),encoding='utf-8')
    print('FROZEN EO FEATURES COMPLETE '+json.dumps({k:receipt[k] for k in ['frames','features_RAM_only_bytes','feature_values_sha256','elapsed_seconds']}),flush=True)
    return features,row_to_image
