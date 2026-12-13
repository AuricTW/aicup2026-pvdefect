"""Process-local FP32 CIoU geometry interface, original formula and AMP preserved.

Only the bbox_iou reference used by Ultralytics regression loss is wrapped.
The original task assigner and installed package files are untouched. No clamp,
replacement loss, epsilon/weight/GradScaler change or extra numeric call.
"""
def install():
 import torch
 import ultralytics.utils.loss as losses
 if getattr(losses.bbox_iou,'_project_fp32_regression',False):
  raise ValueError('Already installed; one interface wrapper only')
 original=losses.bbox_iou
 observations={'calls':0,'CIoU_calls':0,'last_input_dtypes':None,'last_geometry_dtypes':None}
 def stable(box1,box2,*args,**kwargs):
  observations['calls']+=1
  if not kwargs.get('CIoU',False):return original(box1,box2,*args,**kwargs)
  observations['CIoU_calls']+=1;observations['last_input_dtypes']=[str(box1.dtype),str(box2.dtype)]
  with torch.autocast(device_type=box1.device.type,enabled=False):
   a,b=box1.float(),box2.float();observations['last_geometry_dtypes']=[str(a.dtype),str(b.dtype)]
   return original(a,b,*args,**kwargs)
 stable._project_fp32_regression=True
 stable._original_function=original
 losses.bbox_iou=stable
 return observations
