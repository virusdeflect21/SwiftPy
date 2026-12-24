"""Small PyTorch-style modules for SwiftPy CPU and CUDA tensors."""
from array import array
import math
import operator
import random
from .tensor import Tensor, _shape, _buf, _kern, _ptr, _ck, cross_entropy, _device, _copy_storage, _same_device

class Parameter(Tensor):
    """Owned, trainable leaf; construction copies data, so aliases cannot mutate it."""
    def __init__(self,data,shape=None,*,device=None):super().__init__(data,shape,requires_grad=True,device=device)

class Module:
    def __call__(self,*args,**kwargs): return self.forward(*args,**kwargs)
    def forward(self,*args,**kwargs): raise NotImplementedError
    def named_parameters(self):
        seen=set()
        def walk(obj,prefix):
            if id(obj) in seen:return
            seen.add(id(obj))
            if isinstance(obj,Parameter):yield prefix,obj
            elif isinstance(obj,Module):
                for name,child in vars(obj).items():yield from walk(child,prefix+'.'+name if prefix else name)
            elif isinstance(obj,(list,tuple,dict)):
                seq=obj.items() if isinstance(obj,dict) else enumerate(obj)
                for name,child in seq:yield from walk(child,prefix+'.'+str(name) if prefix else str(name))
        yield from walk(self,'')
    def parameters(self):
        for _,p in self.named_parameters(): yield p
    def zero_grad(self):
        for p in self.parameters():p.zero_grad()

    def to(self,device):
        """Move parameters and existing gradients in place; create the optimizer after moving."""
        device=_device(device)
        ready=[]
        for p in self.parameters():
            if p.device!=device:
                g=None if p.grad is None else Tensor(p.grad,device=device)
                ready.append((p,_copy_storage(p._data,device),g))
        for p,buf,g in ready:
            p._version[0]+=1
            # Old views keep their old storage. Invalidate pre-transfer graphs,
            # then separate versions so unrelated future edits do not interfere.
            p._version=[p._version[0]]
            p._data=buf;p.grad=g
        return self

    def state_dict(self):
        """Return detached, owned copies; mutating the model never changes this snapshot."""
        return {name: Tensor(p) for name,p in self.named_parameters()}

    def load_state_dict(self,state):
        """Strict key/shape matching. Validate and copy all tensors before assignment."""
        params = dict(self.named_parameters())
        if set(state) != set(params):
            raise ValueError("state must contain exactly the module's named parameters")
        ready = []
        for name,p in params.items():
            v=state[name]
            if not isinstance(v,Tensor) or v.shape!=p.shape:
                raise ValueError(f"invalid tensor shape for {name!r}")
            ready.append((p,_copy_storage(v._data,p.device)))
        for p,values in ready:
            # Preserve detached/reshape storage aliases while incrementing version.
            if p.device=="cpu": p._data[:] = values
            else: p._data.copy_from(values)
            p._version[0] += 1

def linear(x,weight,bias=None):
    """2-D minibatches, torch-style weight layout [out_features,in_features]."""
    if not isinstance(x,Tensor) or not isinstance(weight,Tensor) or x.ndim!=2 or weight.ndim!=2 or x.shape[1]!=weight.shape[1]:
        raise ValueError("expected x=[N,I], weight=[O,I]")
    b,i=x.shape;o=weight.shape[0]
    if bias is not None and (not isinstance(bias,Tensor) or bias.shape!=(o,)):raise ValueError("expected bias=[O]")
    _same_device(x,weight)
    if bias is not None:_same_device(x,bias)
    n=math.prod(_shape((b,o)));out=_buf(n,device=x.device);k=_kern(x.device)
    _ck(k.sp_gemm(0,1,b,o,i,1,_ptr(x._data),_ptr(weight._data),0,_ptr(out)))
    def back(g):
        gx=gw=None
        if x.requires_grad:
            gx=_buf(x.numel(),device=x.device);_ck(k.sp_gemm(0,0,b,i,o,1,_ptr(g),_ptr(weight._data),0,_ptr(gx)))
        if weight.requires_grad:
            gw=_buf(weight.numel(),device=x.device);_ck(k.sp_gemm(1,0,o,i,b,1,_ptr(g),_ptr(x._data),0,_ptr(gw)))
        return gx,gw
    y=Tensor._from(out,(b,o),(x,weight),back)
    return y+bias if bias is not None else y

class Linear(Module):
    def __init__(self,in_features,out_features,bias=True,*,rng=None,device="cpu"):
        i,o=operator.index(in_features),operator.index(out_features);_shape((o,i))
        rng=random if rng is None else rng
        bound=1/math.sqrt(i)
        def init(n):return array('f',(rng.uniform(-bound,bound) for _ in range(n)))
        self.weight=Parameter(init(o*i),(o,i),device=device);self.bias=Parameter(init(o),device=device) if bias else None
    def forward(self,x):return linear(x,self.weight,self.bias)

class Sequential(Module):
    def __init__(self,*modules):
        if any(not isinstance(m,Module) for m in modules):raise TypeError("expected Module children")
        self.layers=tuple(modules)
    def forward(self,x):
        for m in self.layers:x=m(x)
        return x

class ReLU(Module):
    def forward(self,x):return x.relu()
class Tanh(Module):
    def forward(self,x):return x.tanh()
class Sigmoid(Module):
    def forward(self,x):return x.sigmoid()
class CrossEntropyLoss(Module):
    def forward(self,logits,targets):return cross_entropy(logits,targets)
