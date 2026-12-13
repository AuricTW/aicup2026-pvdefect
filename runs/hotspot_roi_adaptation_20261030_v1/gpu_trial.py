"""One immediate paired GPU trial, bounded host memory, no scheduler."""
import collections
import copy
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path
from common import *

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')


def memory_guard():
    value = commit()
    assert value > 750*1024**2, 'Hard host commit floor'
    if value < 4*1024**3:
        save('memory_pause.json', dict(at=time.time(), free_commit=value))
        print('RESOURCE PAUSE', value, flush=True)
        while commit() < 5*1024**3:
            assert commit() > 750*1024**2, 'Hard host commit floor during pause'
            time.sleep(30)


def main():
    import numpy as np
    import torch
    import psutil
    from PIL import Image
    from transformers import AutoModel
    from independent_runtime import acquire, release
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.__version__ == '2.11.0+cu128'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert '4060' in torch.cuda.get_device_name()
    assert commit() > 10*1024**3
    protocol = read(HERE/'protocol.json')
    check_bindings(protocol)
    assert not (HERE/'gpu_completed.json').exists()
    kernel = acquire(HERE)
    started = time.time()
    try:
        rows = read(HERE/'rows.json')
        cfg = protocol['training']
        n, size = len(rows), protocol['crop']['size']
        cache_path = HERE/'crops_uint8.npy'
        assert not cache_path.exists(), 'Fresh trial required'
        cache = np.lib.format.open_memmap(cache_path, mode='w+', dtype=np.uint8, shape=(n,size,size))
        @lru_cache(maxsize=2)
        def load(path, digest):
            assert sha(path) == digest
            with Image.open(path) as im:
                return im.convert('L')
        t = time.time()
        for i, r in enumerate(rows):
            if i % 1024 == 0:
                memory_guard()
            im = load(r['image'], r['image_sha256'])
            p = np.asarray(r['points'],float)
            lo, hi = p.min(0), p.max(0)
            center, extent = (lo+hi)/2, np.maximum(hi-lo,1)*1.7
            x0, y0 = np.maximum(0, np.floor(center-extent/2)).astype(int)
            x1, y1 = np.minimum(im.size, np.ceil(center+extent/2)).astype(int)
            crop = im.crop((int(x0),int(y0),int(x1),int(y1)))
            w,h = crop.size
            assert w > 0 and h > 0
            canvas = Image.new('L',(max(w,h),max(w,h)),124)
            canvas.paste(crop,((max(w,h)-w)//2,(max(w,h)-h)//2))
            cache[i] = np.asarray(canvas.resize((size,size),Image.Resampling.BICUBIC))
        cache.flush()
        del cache
        load.cache_clear()
        cache = np.load(cache_path,mmap_mode='r')
        save('cache_receipt.json',dict(rows=n,shape=list(cache.shape),dtype=str(cache.dtype),
             sha256=sha(cache_path),elapsed_seconds=time.time()-t,lossless_uint8=True))
        prior=np.asarray([r['prior_logit'] for r in rows],np.float32)
        targets=np.asarray([r['target'] for r in rows],np.int64)
        groups=np.asarray([r['group'] for r in rows])
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

        class Model(torch.nn.Module):
            def __init__(self, adapt):
                super().__init__()
                self.encoder=AutoModel.from_pretrained(str(ENCODER),local_files_only=True,
                            use_safetensors=True,attn_implementation='sdpa').float()
                assert len(self.encoder.encoder.layer)==12
                self.encoder.requires_grad_(False)
                if adapt:
                    self.encoder.encoder.layer[11].requires_grad_(True)
                self.head=torch.nn.Linear(1536,1)
                torch.nn.init.zeros_(self.head.weight)
                torch.nn.init.zeros_(self.head.bias)
                self.eval()
            def forward(self, x, p):
                z=self.encoder(pixel_values=x).last_hidden_state.float()
                cls=torch.nn.functional.normalize(z[:,0],dim=-1)
                patch=torch.nn.functional.normalize(z[:,1:].mean(1),dim=-1)
                features=torch.nn.functional.normalize(torch.cat([cls,patch],1),dim=-1)
                return self.head(features).flatten().float()+p

        def batch(ids, parity=False):
            cpu=torch.from_numpy(np.asarray(cache[ids]).copy())
            dev=cpu.to('cuda')
            if parity:
                assert torch.equal(cpu,dev.cpu()), 'CPU to CUDA raw image mismatch'
            x=dev[:,None].expand(-1,3,-1,-1).float()/255
            return (x-mean)/std,torch.from_numpy(prior[ids]).to('cuda')

        def build(adapt):
            random.seed(1)
            np.random.seed(1)
            torch.manual_seed(1)
            torch.cuda.manual_seed_all(1)
            return Model(adapt).to('cuda').eval()

        def optimizer(model):
            return torch.optim.AdamW([
                dict(params=model.head.parameters(),lr=.001),
                dict(params=model.encoder.encoder.layer[11].parameters(),lr=.00001)],weight_decay=.0001)

        def state_hash(model, outside=False):
            h=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()):
                if outside and (k.startswith('head.') or k.startswith('encoder.encoder.layer.11.')):
                    continue
                a=v.detach().cpu().contiguous()
                h.update(k.encode()); h.update(str(a.dtype).encode());h.update(str(list(a.shape)).encode())
                h.update(a.numpy().tobytes())
            return h.hexdigest()

        # Pilot is discarded, and every formal arm reloads original pretrained weights.
        model=build(True)
        opt=optimizer(model)
        pilot_ids=np.flatnonzero((groups!='G04')&(targets>=0))[:cfg['batch_size']]
        x,p=batch(pilot_ids,parity=True)
        timings=[]
        for step in range(4):
            torch.cuda.synchronize();t=time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x,p)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(targets[pilot_ids]).float().to('cuda'))
            assert torch.isfinite(loss)
            loss.backward()
            assert all(q.grad is None or torch.isfinite(q.grad).all() for q in model.parameters())
            opt.step()
            torch.cuda.synchronize();timings.append(time.time()-t)
        t=time.time()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            assert torch.isfinite(model(x,p)).all()
        torch.cuda.synchronize();infer_seconds=time.time()-t
        estimated=(sum(timings[1:])/3*math.ceil(cfg['draws_per_epoch']/cfg['batch_size'])*cfg['epochs']*8
                   +infer_seconds*math.ceil(n/cfg['batch_size'])*8)
        receipt=dict(passed=estimated<=6*3600,training_batch_seconds=timings,inference_batch_seconds=infer_seconds,
            conservative_all_eight_arms_seconds=estimated,peak_cuda_allocated=torch.cuda.max_memory_allocated(),
            free_commit=commit(),raw_transfer_exact=True,finite_loss_and_gradients=True,device=torch.cuda.get_device_name(),
            torch=torch.__version__,pilot_discarded=True,cache_rows=n)
        save('gpu_pilot.json',receipt)
        print('GPU PILOT '+json.dumps(receipt),flush=True)
        assert receipt['passed'],'Predeclared resource duration gate'
        del loss,logits,model,opt,x,p
        gc.collect();torch.cuda.empty_cache()
        outcomes=[]
        for fold in FOLDS:
            valid_ids=np.flatnonzero(groups==fold)
            pools={c:{g:np.flatnonzero((groups==g)&(targets==c)) for g in sorted(set(groups)) if g!=fold and np.any((groups==g)&(targets==c))} for c in [0,1]}
            rng=np.random.default_rng(20261030)
            sequence=[]
            for epoch in range(cfg['epochs']):
                draws=[]
                for _ in range(cfg['draws_per_epoch']):
                    c=int(rng.integers(2));eligible=sorted(pools[c]);g=eligible[int(rng.integers(len(eligible)))]
                    values=pools[c][g];draws.append(int(values[int(rng.integers(len(values)))]))
                sequence.append(np.asarray(draws,np.int64))
            assert all(np.all(groups[a]!=fold) and np.all(targets[a]>=0) for a in sequence)
            sequence_sha=hashlib.sha256(np.stack(sequence).tobytes()).hexdigest()
            fold_rows=[]
            for arm,adapt in [('frozen',False),('adapted',True)]:
                name=fold+'_'+arm
                assert not (HERE/(name+'_checkpoint.pt')).exists()
                memory_guard()
                model=build(adapt);opt=optimizer(model)
                initial_hash=state_hash(model)
                prefix_hash=state_hash(model,outside=True)
                if fold_rows:
                    assert initial_hash==fold_rows[0]['initial_state_sha256']
                    assert prefix_hash==fold_rows[0]['outside_factor_initial_sha256']
                x,p=batch(valid_ids[:24],parity=True)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    initial=model(x,p).float().cpu().numpy()
                assert np.allclose(initial,prior[valid_ids[:24]],atol=0,rtol=0)
                del x,p,initial
                observations=[];arm_start=time.time()
                torch.cuda.reset_peak_memory_stats()
                for epoch,ids in enumerate(sequence):
                    total=0.;count=0
                    for start in range(0,len(ids),cfg['batch_size']):
                        memory_guard()
                        ib=ids[start:start+cfg['batch_size']]
                        x,p=batch(ib,parity=start==0)
                        y=torch.from_numpy(targets[ib]).float().to('cuda')
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            logits=model(x,p)
                            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
                        assert torch.isfinite(loss),'Nonfinite training loss'
                        loss.backward()
                        assert all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in model.parameters())
                        opt.step()
                        total+=float(loss)*len(ib);count+=len(ib)
                    row=dict(epoch=epoch+1,loss=total/count,draws=count,elapsed_seconds=time.time()-arm_start,
                        free_commit=commit(),peak_cuda_allocated=torch.cuda.max_memory_allocated(),raw_transfer_exact=True)
                    observations.append(row)
                    save(name+'_observations.json',observations)
                    save('progress.json',dict(stage='training',fold=fold,arm=arm,**row))
                    print('EPOCH '+json.dumps(dict(fold=fold,arm=arm,**row)),flush=True)
                assert state_hash(model,outside=True)==prefix_hash,'Frozen encoder prefix mutated'
                assert all(bool(torch.isfinite(q).all()) for q in model.parameters())
                delta={k:v.detach().cpu() for k,v in model.state_dict().items() if k.startswith('head.') or k.startswith('encoder.encoder.layer.11.')}
                path=HERE/(name+'_checkpoint.pt')
                torch.save(dict(delta=delta,encoder_sha256=ENCODER_SHA,fold=fold,arm=arm,epochs=8,
                    protocol_sha256=sha(HERE/'protocol.json')),path)
                probs=np.empty(len(valid_ids),np.float32)
                for start in range(0,len(valid_ids),cfg['batch_size']):
                    memory_guard()
                    ib=valid_ids[start:start+cfg['batch_size']]
                    x,p=batch(ib)
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        pp=model(x,p).float().sigmoid().cpu().numpy()
                    assert np.isfinite(pp).all()
                    probs[start:start+len(ib)]=pp
                np.savez(HERE/(name+'_oof.npz'),indices=valid_ids,probabilities=probs)
                result=dict(fold=fold,arm=arm,checkpoint_sha256=sha(path),epochs_completed=len(observations),
                    initial_state_sha256=initial_hash,outside_factor_initial_sha256=prefix_hash,
                    outside_factor_final_unchanged=True,sequence_sha256=sequence_sha,
                    fit_groups=sorted(set(groups[np.concatenate(sequence)])),held_out_group_not_fitted=True,
                    trainable_parameters=sum(q.numel() for q in model.parameters() if q.requires_grad),
                    elapsed_seconds=time.time()-arm_start,peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                    oof_sha256=sha(HERE/(name+'_oof.npz')),finite_weights=True,
                    final_epoch_only=True,raw_transfer_checks_passed=8,baseline_labels_exact_at_initialization=True)
                save(name+'_audit.json',result);outcomes.append(result);fold_rows.append(result)
                print('ARM COMPLETE '+json.dumps(result),flush=True)
                del model,opt,x,p,y,loss,logits,delta
                gc.collect();torch.cuda.empty_cache()
        check_bindings(protocol)
        save('gpu_completed.json',dict(completed=True,arms=outcomes,source_bindings_unchanged=True,
            elapsed_seconds=time.time()-started,protocol_sha256=sha(HERE/'protocol.json'),scheduler_used=False,
            no_test_inference=True,no_submission_generated=True))
        print('GPU TRIAL COMPLETE',flush=True)
        env=os.environ.copy();env.pop('__PYVENV_LAUNCHER__',None)
        with (HERE/'scoring.log').open('xb') as log:
            result=subprocess.run([SCORER,str(HERE/'score.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode==0,'See scoring.log'
    finally:
        release(kernel,HERE)


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        save('failure.json',dict(exception=repr(exc),traceback=traceback.format_exc(),pid=os.getpid()))
        raise
