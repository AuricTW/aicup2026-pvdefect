"""Original optimizer observer plus each-batch finite forward and raw failure.

The common FP32 bbox interface is installed by the caller. Forward observers
delegate original model loss once, observe detached values only, and return the
original tensors unchanged. Original AMP skip/backoff remains valid.
"""
import hashlib,json,math
from pathlib import Path
from scripts.guarded_training_execution_v2 import make_trainer as original_guard

class FiniteGenuineCallsBoundReached(Exception):pass

def make_trainer(out,nc,size,stems,precision_observation,diagnostic_genuine_bound=None):
 import torch
 base=original_guard(out,nc,size,stems)
 out=Path(out)
 def finite(x):return bool(torch.isfinite(x.detach()).all().item())
 def cpu(v):
  if isinstance(v,torch.Tensor):return v.detach().cpu().contiguous()
  if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
  if isinstance(v,(tuple,list)):return type(v)(cpu(x) for x in v)
  return v
 class StableForwardGuard(base):
  def _setup_train(self):
   super()._setup_train();self.forward_batches=0;self.batch_in_epoch=0;self.previous_epoch=-1
   self.bbox_inputs=None;self.bbox_outputs=None;self.current_batch=None;self.current_loss=None
   original_loss=self.model.loss;original_init=self.model.init_criterion
   def observe_bbox(module,args,value):
    self.bbox_inputs=cpu(args) if not all(finite(x) for x in value) else tuple(x.detach() if isinstance(x,torch.Tensor) else x for x in args)
    self.bbox_outputs=tuple(x.detach() for x in value)
   def observe_init():
    result=original_init();result.bbox_loss.register_forward_hook(observe_bbox);return result
   def observe_loss(batch,preds=None):
    self.bbox_inputs=self.bbox_outputs=None
    value=original_loss(batch,preds=preds);self.current_loss=tuple(x.detach() for x in value)
    if not all(finite(x) for x in value):
     self.capture('nonfinite_forward_before_backward',batch)
     raise FloatingPointError('Nonfinite forward preserved before current backward or update')
    row={'forward':self.forward_batches,'epoch':self.epoch+1,'batch_in_epoch':self.batch_in_epoch,'image_shape':list(batch['img'].shape),'loss':value[0].detach().cpu().tolist(),'loss_items':value[1].detach().cpu().tolist(),'all_finite':True,'AMP_enabled':bool(self.amp),'scale':float(self.scaler.get_scale()),'bbox_precision':dict(precision_observation)}
    with (out/'all_forward_losses.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    if self.forward_batches==1:print('FIRST_REAL_STABLE_FORWARD',json.dumps(row),flush=True)
    return value
   self.model.init_criterion=observe_init;self.model.loss=observe_loss
   def start(t):
    if t.previous_epoch!=t.epoch:t.previous_epoch=t.epoch;t.batch_in_epoch=0
    t.batch_in_epoch+=1;t.forward_batches+=1
   def end(t):
    if not finite(t.tloss):t.capture('nonfinite_running_loss',t.current_batch);raise FloatingPointError('Nonfinite running loss preserved')
   self.add_callback('on_train_batch_start',start);self.add_callback('on_train_batch_end',end)
  def preprocess_batch(self,batch):
   value=super().preprocess_batch(batch);self.current_batch=value;return value
  def capture(self,reason,batch):
   q=out/'first_forward_failure_raw.pt'
   if q.exists():return
   torch.cuda.synchronize()
   payload={'reason':reason,'epoch':self.epoch+1,'batch_in_epoch':self.batch_in_epoch,'forward':self.forward_batches,'batch':cpu(batch),'loss':cpu(self.current_loss),'bbox_inputs':cpu(self.bbox_inputs),'bbox_outputs':cpu(self.bbox_outputs),'running_loss':cpu(self.tloss),'gradients':{n:cpu(v.grad) for n,v in self.model.named_parameters() if v.grad is not None},'model':cpu(self.model.state_dict()),'EMA':cpu(self.ema.ema.state_dict()),'optimizer':cpu(self.optimizer.state_dict()),'scaler':self.scaler.state_dict(),'CPU_rng':torch.get_rng_state(),'CUDA_rng':torch.cuda.get_rng_state_all(),'bbox_precision':dict(precision_observation)}
   torch.save(payload,q)
   (out/'first_forward_failure_manifest.json').write_text(json.dumps({'reason':reason,'epoch':self.epoch+1,'batch_in_epoch':self.batch_in_epoch,'raw_SHA':hashlib.sha256(q.read_bytes()).hexdigest(),'history_unresolved':True},indent=2))
  def optimizer_step(self):
   super().optimizer_step()
   assert precision_observation['CIoU_calls']>0 and precision_observation['last_geometry_dtypes']==['torch.float32','torch.float32']
   if diagnostic_genuine_bound is not None:
    assert self.original_attempts<=20
    if self.actual_genuine_calls==diagnostic_genuine_bound:
     raise FiniteGenuineCallsBoundReached('Exactly3 genuine finite updates; original120-epoch schedule, diagnostic only')
    if self.original_attempts==20:raise RuntimeError('Fixed20 original attempts exhausted before3 genuine calls; no extension')
 return StableForwardGuard
