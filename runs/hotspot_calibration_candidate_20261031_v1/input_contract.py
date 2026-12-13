"""Pure frozen crop helpers for the future test worker; no legacy imports."""
import ast
import copy
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent


def original_crop(image,points,np,Image):
    p=np.asarray(points,float);lo,hi=p.min(0),p.max(0)
    center,extent=(lo+hi)/2,np.maximum(hi-lo,1)*1.7
    x0,y0=np.maximum(0,np.floor(center-extent/2)).astype(int)
    x1,y1=np.minimum(image.size,np.ceil(center+extent/2)).astype(int)
    crop=image.crop((int(x0),int(y0),int(x1),int(y1)));w,h=crop.size
    assert min(w,h)>0
    canvas=Image.new('L',(max(w,h),max(w,h)),124)
    canvas.paste(crop,((max(w,h)-w)//2,(max(w,h)-h)//2))
    return np.asarray(canvas.resize((224,224),Image.Resampling.BICUBIC)).copy()


def mask_functions():
    geom=RUNS/'IR_mask_geometry_only_20261025_v1'
    pilot=RUNS/'hotspot_module_rectify_pilot_20261030_v1'
    first=ast.parse((geom/'mask_geometry.py').read_text(encoding='utf-8'))
    second=ast.parse((pilot/'extract.py').read_text(encoding='utf-8'))
    refine=next(n for n in first.body if isinstance(n,ast.FunctionDef) and n.name=='refine')
    rectify=next(n for n in second.body if isinstance(n,ast.FunctionDef) and n.name=='rectify')
    scope=dict(copy=copy,PARAMS=json.loads((geom/'formal_protocol.json').read_text(encoding='utf-8'))['parameters'])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[refine,rectify],type_ignores=[])),str(pilot/'extract.py'),'exec'),scope)
    return scope
