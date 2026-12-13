"""Inference port of the exact trained model and batched pixel preparation."""
import ast
import copy
import hashlib
from pathlib import Path

def source_model_node(runs):
    tree=ast.parse((runs/'hotspot_roi_adaptation_20261030_v1/gpu_trial.py').read_text(encoding='utf-8'))
    root=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    return next(n for n in ast.walk(root) if isinstance(n,ast.ClassDef) and n.name=='Model')

def classifier(runs,encoder,checkpoint,expected_state,torch,np,Image,AutoModel):
    from eo_context import model_node,full_state_hash
    tree=ast.parse((runs/'hotspot_thermal_init_20261030_v1/run.py').read_text(encoding='utf-8'))
    root=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    helpers=[next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in ['prepare_batch','predict']]
    scope=dict(torch=torch,np=np,Image=Image,AutoModel=AutoModel,ENCODER=encoder,
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None],std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[model_node(source_model_node(runs))]+helpers,type_ignores=[])),str(__file__),'exec'),scope)
    torch.manual_seed(1);model=scope['Model'](True).to('cuda').eval()
    from checkpoint_io import load
    loaded=load(checkpoint,torch,np)
    status=model.load_state_dict(loaded['delta'],strict=False)
    assert not status.unexpected_keys
    if expected_state is not None:assert full_state_hash(model)==expected_state
    assert loaded['context_mode'] in ['actual','constant']
    return model,scope,loaded

def EO_features(runs,encoder,keys,image_bindings,resolve_image,torch,np,Image,AutoModel):
    from eo_context import full_state_hash
    node=copy.deepcopy(source_model_node(runs));node.name='GenericEOModel'
    namespace=dict(torch=torch,AutoModel=AutoModel,ENCODER=encoder)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(__file__),'exec'),namespace)
    torch.manual_seed(1);model=namespace['GenericEOModel'](False).to('cuda').eval()
    before=full_state_hash(model)
    assert before=='751e3f66c68647281d5da71bf5c898a7d51f8aa89e24452c483066f52d8059fb'
    captured=[]
    def hook(module,args):captured.append(args[0].detach().float().cpu().numpy().copy())
    handle=model.head.register_forward_pre_hook(hook)
    features=np.empty((len(keys),1536),np.float32);digest=hashlib.sha256();verified=[]
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    try:
        for start in range(0,len(keys),24):
            batch=[]
            for ir_key in keys[start:start+24]:
                key=ir_key.replace('/IR/','/EO/');path=resolve_image(key)
                with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                assert actual==image_bindings[key]
                with Image.open(path) as image:
                    image=image.convert('RGB');w,h=image.size;side=max(w,h)
                    canvas=Image.new('RGB',(side,side),(124,124,124));canvas.paste(image,((side-w)//2,(side-h)//2))
                    pixels=np.asarray(canvas.resize((224,224),Image.Resampling.BICUBIC)).copy()
                batch.append(pixels);digest.update(pixels.tobytes());verified.append([key,actual])
            cpu=torch.from_numpy(np.stack(batch));dev=cpu.to('cuda');assert torch.equal(cpu,dev.cpu())
            x=(dev.permute(0,3,1,2).float()/255-mean)/std
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):model(x,torch.zeros(len(batch),device='cuda'))
            assert len(captured)==1
            value=captured.pop();assert value.shape==(len(batch),1536) and np.isfinite(value).all()
            features[start:start+len(batch)]=value
    finally:handle.remove()
    assert full_state_hash(model)==before and np.allclose(np.linalg.norm(features,axis=1),1.,atol=1e-4)
    del model;torch.cuda.empty_cache();features.setflags(write=False)
    return features,dict(images_verified=verified,raw_pixels_sha256=digest.hexdigest(),
        features_sha256=hashlib.sha256(features.tobytes()).hexdigest(),generic_model_unchanged=True,batch_size=24)

class StreamingPredictor:
    """Caller queues across frame boundaries so all batches except the last are24."""
    def __init__(self,model,scope,checkpoint,features):
        from eo_context import EOContext
        self.scope=scope;self.model=model;self.np=scope['np']
        bare=scope['prepare_batch']
        def checked(array,ids,rng=None,resize=False,parity=False):
            return bare(array,ids,rng,resize,True)
        self.context=EOContext(scope,checked,features,self.np.empty(0,self.np.int64))
        self.context.model=model;self.context.mode=checkpoint['context_mode']
        self.context.fit_mean=checkpoint['fit_EO_mean'].numpy()
        scope['prepare_batch']=self.context.prepare
    def predict(self,pixels,image_ids):
        assert 0<len(pixels)<=24 and pixels.dtype==self.np.uint8 and pixels.shape[1:]==(224,224)
        self.context.row_to_image=self.np.asarray(image_ids,self.np.int64)
        return self.scope['predict'](self.model,pixels,self.np.arange(len(pixels),dtype=self.np.int64))
