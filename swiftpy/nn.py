"""Small PyTorch-style modules for SwiftPy CPU tensors."""
from array import array
import math
import operator
import random
from .tensor import Tensor, _shape, _buf, _kern, _ptr, _ck, cross_entropy

class Parameter(Tensor):
    """Owned, trainable leaf; construction copies data, so aliases cannot mutate it."""
    def __init__(self,data,shape=None):super().__init__(data,shape,requires_grad=True)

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
            ready.append((p,array('f',v._data)))
        for p,values in ready:
            # Preserve detached/reshape storage aliases while incrementing version.
            p._data[:] = values
            p._version[0] += 1

def linear(x,weight,bias=None):
    """2-D minibatches, torch-style weight layout [out_features,in_features]."""
    if not isinstance(x,Tensor) or not isinstance(weight,Tensor) or x.ndim!=2 or weight.ndim!=2 or x.shape[1]!=weight.shape[1]:
        raise ValueError("expected x=[N,I], weight=[O,I]")
    b,i=x.shape;o=weight.shape[0]
    if bias is not None and (not isinstance(bias,Tensor) or bias.shape!=(o,)):raise ValueError("expected bias=[O]")
    n=math.prod(_shape((b,o)));out=_buf(n);k=_kern()
    _ck(k.sp_gemm(0,1,b,o,i,1,_ptr(x._data),_ptr(weight._data),0,_ptr(out)))
    def back(g):
        gx=gw=None
        if x.requires_grad:
            gx=_buf(x.numel());_ck(k.sp_gemm(0,0,b,i,o,1,_ptr(g),_ptr(weight._data),0,_ptr(gx)))
        if weight.requires_grad:
            gw=_buf(weight.numel());_ck(k.sp_gemm(1,0,o,i,b,1,_ptr(g),_ptr(x._data),0,_ptr(gw)))
        return gx,gw
    y=Tensor._from(out,(b,o),(x,weight),back)
    return y+bias if bias is not None else y

class Linear(Module):
    def __init__(self,in_features,out_features,bias=True,*,rng=None):
        i,o=operator.index(in_features),operator.index(out_features);_shape((o,i))
        rng=random if rng is None else rng
        bound=1/math.sqrt(i)
        def init(n):return array('f',(rng.uniform(-bound,bound) for _ in range(n)))
        self.weight=Parameter(init(o*i),(o,i));self.bias=Parameter(init(o)) if bias else None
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
