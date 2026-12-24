"""Fused, FP32 CPU optimizers for generic Tensor parameters."""
import ctypes as C
from functools import lru_cache
import math
from ._loader import core
from .tensor import Tensor,_buf,_kern,_ck,_ptr

@lru_cache(maxsize=1)
def _check_grad():
    # A native linear pass avoids boxing every float in large model gradients.
    fn=core()['sp_tensor_check_grad']
    fn.argtypes=[C.c_size_t,C.POINTER(C.c_float),C.c_int]
    fn.restype=C.c_int
    return fn

class _Optimizer:
    def _init(self,params,lr,decay):
        self.params=tuple(params); self.lr=float(lr); self.weight_decay=float(decay)
        if not (math.isfinite(self.lr) and self.lr>=0 and math.isfinite(self.weight_decay) and self.weight_decay>=0):
            raise ValueError("lr and weight_decay must be finite and nonnegative")
        if not self.params:raise ValueError("empty optimizer")
        seen=set()
        for p in self.params:
            if not isinstance(p,Tensor) or not p.requires_grad or p._parents or p._freed:
                raise ValueError("optimizers take trainable leaf tensors only")
            if id(p._data) in seen:raise ValueError("duplicate parameter storage")
            seen.add(id(p._data))
    def zero_grad(self):
        for p in self.params:p.zero_grad()
    def _with_grad(self,*,square=False):
        out=[]
        storage={id(p._data) for p in self.params}
        check=_check_grad()
        for p in self.params:
            g=p.grad
            if g is None:continue
            if not isinstance(g,Tensor) or p.shape!=g.shape or id(g._data) in storage:
                raise ValueError("invalid parameter gradient or gradient aliases optimizer parameters")
            status=check(g.numel(),_ptr(g._data),int(square))
            if status==1:
                raise ValueError("gradient contains nonfinite values or would overflow its FP32 square")
            _ck(status)
            out.append((p,g))
        return out

class SGD(_Optimizer):
    """SGD without momentum, with optional L2 weight decay."""
    def __init__(self,params,lr=0.01,weight_decay=0.):self._init(params,lr,weight_decay)
    def step(self):
        k=_kern()
        for p,g in self._with_grad():
            _ck(k.sp_sgd(p.numel(),_ptr(p._data),_ptr(g._data),self.lr,self.weight_decay,1.))
            p._version[0]+=1

class AdamW(_Optimizer):
    """Bias-corrected Adam with decoupled weight decay; absent gradients skip steps."""
    def __init__(self,params,lr=0.001,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01):
        self._init(params,lr,weight_decay);self.beta1,self.beta2=map(float,betas);self.eps=float(eps)
        if not (0<=self.beta1<1 and 0<=self.beta2<1 and math.isfinite(self.eps) and self.eps>0):
            raise ValueError("invalid AdamW betas or epsilon")
        self.state={}
    def step(self):
        k=_kern()
        for p,g in self._with_grad(square=True):
            if p not in self.state:self.state[p]=[0,_buf(p.numel()),_buf(p.numel())]
            s=self.state[p];step=s[0]+1
            _ck(k.sp_adamw(p.numel(),_ptr(p._data),_ptr(g._data),_ptr(s[1]),_ptr(s[2]),self.lr,
                           self.beta1,self.beta2,self.eps,self.weight_decay,step,1.))
            s[0]=step;p._version[0]+=1
