"""One fixed auxiliary BCE term; target sampler/augmentation are untouched."""
import hashlib
import json
from pathlib import Path


class Rehearsal:
    def __init__(self,scope,bare_prepare,source):
        self.scope=scope;self.base=bare_prepare;self.np=scope['np'];self.torch=scope['torch'];source=Path(source)
        self.images=self.np.load(source/'external_native_uint8.npy',mmap_mode='r')
        labels=self.np.load(source/'external_labels.npz')
        self.labels=labels['labels'];self.classes=labels['classes'];self.validation=labels['validation']
        self.pools={str(c):self.np.flatnonzero((self.classes==c)&~self.validation) for c in set(self.classes)}
        self.positive=sorted(set(self.classes[self.labels==1]));assert len(self.positive)==7
        self.source_capacity=json.loads((source/'external_capacity.json').read_text(encoding='utf-8'))['internal_balanced_accuracy']
        self.reset()
    def reset(self):
        self.rng=self.np.random.default_rng(20261042);self.augmentation=self.np.random.default_rng(20261043)
        self.draws=0;self.digest=hashlib.sha256();self.last_epoch={}
    def select(self,n):
        out=[]
        for _ in range(n):
            name='No-Anomaly' if self.rng.integers(2)==0 else self.positive[int(self.rng.integers(len(self.positive)))]
            pool=self.pools[name];assert len(pool);out.append(int(pool[int(self.rng.integers(len(pool)))]))
        ids=self.np.asarray(out,self.np.int64);assert not self.validation[ids].any()
        self.draws+=n;self.digest.update(ids.tobytes());return ids
    def train_epoch(self,model,opt,array,y,ids,aug,resize):
        torch,np=self.torch,self.np;total=0.;external_total=0.;inverted=0;external_inverted=0;digest=hashlib.sha256()
        for start in range(0,len(ids),24):
            self.scope['require_space'](self.scope['HERE'],8000000,runtime=True)
            ib=ids[start:start+24]
            x,p,bits=self.scope['prepare_batch'](array,ib,aug,resize,parity=start==0)
            external_ids=self.select(len(ib))
            xe,pe,ext_bits=self.base(self.images,external_ids,self.augmentation,True,parity=start==0)
            target=torch.from_numpy(y[ib]).float().to('cuda')
            source_target=torch.from_numpy(self.labels[external_ids]).float().to('cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                target_loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x,p),target)
                external_loss=torch.nn.functional.binary_cross_entropy_with_logits(model(xe,pe),source_target)
                loss=target_loss+.25*external_loss
            assert torch.isfinite(loss) and torch.isfinite(target_loss) and torch.isfinite(external_loss)
            loss.backward();assert all(v.grad is None or bool(torch.isfinite(v.grad).all()) for v in model.parameters())
            opt.step();total+=float(target_loss.detach())*len(ib);external_total+=float(external_loss.detach())*len(ib)
            inverted+=int(bits.sum());external_inverted+=int(ext_bits.sum());digest.update(bits.astype(np.uint8).tobytes())
        self.last_epoch=dict(target_loss=total/len(ids),external_loss=external_total/len(ids),external_weight=.25,
            target_loss_weight=1.,external_draws=len(ids),external_inverted=external_inverted,
            cumulative_external_draws=self.draws,external_ids_sha256=self.digest.hexdigest(),
            external_validation_rows_sampled=0)
        return total/len(ids),inverted,digest.hexdigest()
    def capacity(self,model):
        np=self.np;ids=np.flatnonzero(self.validation);truth=self.labels[ids]
        probability=self.scope['predict'](model,self.images,ids,True)
        balanced=float(np.mean([np.mean((probability[truth==c]>=.5)==c) for c in [0,1]]))
        types=self.classes[ids];out={}
        for c in sorted(set(types)):
            p=probability[types==c];target=int(c!='No-Anomaly')
            out[str(c)]=dict(count=len(p),accuracy05=float(np.mean((p>=.5)==target)))
        return dict(balanced_accuracy=balanced,initial_source_balanced_accuracy=self.source_capacity,
            balanced_accuracy_drop=self.source_capacity-balanced,classes=out,
            capture_independence_unknown=True,used_for_early_stopping=False)
