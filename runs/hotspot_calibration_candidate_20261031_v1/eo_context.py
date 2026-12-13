"""Zero-initialized linear global-EO condition on the unchanged IR classifier."""
import ast
import copy
import hashlib


def model_node(original):
    node=copy.deepcopy(original);init=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    init.body.extend(ast.parse('self.eo_context_weight=torch.nn.Parameter(torch.zeros(1536))').body)
    return ast.fix_missing_locations(node)


def hash_node(original):
    node=copy.deepcopy(original);loop=next(n for n in ast.walk(node) if isinstance(n,ast.For))
    loop.body.insert(0,ast.parse("if k=='eo_context_weight':continue").body[0]);return ast.fix_missing_locations(node)


def optimizer_node(original):
    node=copy.deepcopy(original);count=0
    for call in ast.walk(node):
        if isinstance(call,ast.Call) and ast.unparse(call)=='model.head.parameters()':
            call._replacement=ast.parse('list(model.head.parameters())+[model.eo_context_weight]',mode='eval').body;count+=1
    class Replace(ast.NodeTransformer):
        def visit_Call(self,item):
            if hasattr(item,'_replacement'):return item._replacement
            return self.generic_visit(item)
    assert count==1;return ast.fix_missing_locations(Replace().visit(node))


def delta_node(original):
    node=copy.deepcopy(original);comp=next(n for n in ast.walk(node) if isinstance(n,ast.DictComp));condition=comp.generators[0].ifs[0]
    assert isinstance(condition,ast.BoolOp) and isinstance(condition.op,ast.Or)
    condition.values.append(ast.parse("k=='eo_context_weight'",mode='eval').body);return ast.fix_missing_locations(node)


def full_state_hash(model):
    digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        value=value.detach().cpu().contiguous();digest.update(key.encode());digest.update(str(value.dtype).encode());digest.update(str(list(value.shape)).encode());digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class EOContext:
    def __init__(self,scope,original,features,row_to_image):
        self.scope=scope;self.original=original;self.features=features;self.row_to_image=row_to_image;self.model=None;self.metadata_transfers=0;self.mode='actual';self.fit_mean=None
    def prepare(self,array,ids,rng=None,resize=False,parity=False):
        x,p,bits=self.original(array,ids,rng,resize,parity)
        if resize:return x,p,bits
        if self.mode=='zero':return x,p,bits
        torch,np=self.scope['torch'],self.scope['np'];assert self.model is not None
        assert self.mode in ['actual','constant']
        selected=np.ascontiguousarray(self.features[self.row_to_image[ids]] if self.mode=='actual' else np.repeat(self.fit_mean[None,:],len(ids),axis=0),dtype=np.float32)
        cpu=torch.from_numpy(selected);dev=cpu.to('cuda');assert torch.equal(cpu,dev.cpu())
        if rng is None:
            with torch.inference_mode():correction=dev@self.model.eo_context_weight
        else:correction=dev@self.model.eo_context_weight
        assert bool(torch.isfinite(correction).all());self.metadata_transfers+=len(ids)
        return x,p+correction,bits
