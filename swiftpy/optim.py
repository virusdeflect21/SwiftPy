"""Fused, FP32 CPU and CUDA optimizers for generic Tensor parameters."""
from array import array
import ctypes as C
from functools import lru_cache
import math
from ._loader import core
from .tensor import Tensor,_buf,_kern,_ck,_ptr

@lru_cache(maxsize=None)
def _check_grad(device):
    # A native linear pass avoids boxing every float in large model gradients.
    if device=='cpu':fn=core()['sp_tensor_check_grad']
    else:
        from . import _cuda
        fn=_cuda.library()['spcuda_tensor_check_grad']
    fn.argtypes=[C.c_size_t,C.POINTER(C.c_float),C.c_int]
    fn.restype=C.c_int
    if device=='cpu':return fn
    def gpu(n,p,square):
        _cuda.set_device(device)
        return fn(n,p,square)
    return gpu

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
        for p in self.params:
            g=p.grad
            if g is None:continue
            if not isinstance(g,Tensor) or p.shape!=g.shape or p.device!=g.device or id(g._data) in storage:
                raise ValueError("invalid parameter gradient or gradient aliases optimizer parameters")
            status=_check_grad(p.device)(g.numel(),_ptr(g._data),int(square))
            if status==1:
                raise ValueError("gradient contains nonfinite values or would overflow its FP32 square")
            _ck(status)
            out.append((p,g))
        return out

def _buffer_key(buf, device, n):
    """Guard the public optimizer state before exposing native writable pointers."""
    if device=='cpu':
        if type(buf) is not array or buf.typecode!='f' or buf.itemsize!=4 or len(buf)!=n:
            raise ValueError("expected a contiguous float32 moment of parameter length")
        addr=buf.buffer_info()[0]
    else:
        from ._cuda import DeviceBuffer,CUDAError
        if type(buf) is not DeviceBuffer or buf.device!=device or len(buf)!=n:
            raise ValueError("expected a CUDA float32 moment of parameter length and device")
        try:addr=buf.ptr
        except CUDAError as exc:raise ValueError("optimizer storage is closed") from exc
    if not addr:raise ValueError("optimizer storage is not allocated")
    # Include device because different CUDA devices may have local address spaces.
    return device,addr

class SGD(_Optimizer):
    """SGD without momentum, with optional L2 weight decay."""
    def __init__(self,params,lr=0.01,weight_decay=0.):self._init(params,lr,weight_decay)
    def step(self):
        for p,g in self._with_grad():
            k=_kern(p.device)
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
        active=self._with_grad(square=True)
        # Every initialized state is checked before writing any parameter or moment.
        # Even inactive parameters/moments reserve storage so active writes cannot
        # corrupt them via a state entry alias.
        if type(self.state) is not dict or not set(self.state)<=set(self.params):
            raise ValueError("invalid AdamW state; expected a dictionary keyed by optimizer parameters")
        buffers=set()
        for p in self.params:
            key=_buffer_key(p._data,p.device,p.numel())
            if key in buffers:raise ValueError("duplicate parameter storage")
            buffers.add(key)
        params=buffers.copy()
        for p,g in active:
            key=_buffer_key(g._data,p.device,p.numel())
            if key in params:raise ValueError("gradient aliases parameter storage")
            buffers.add(key)
        for p in self.params:
            if p not in self.state:continue
            st=self.state[p]
            if type(st) is not list or len(st)!=3 or type(st[0]) is not int or not 0<=st[0]<2**64-1:
                raise ValueError("invalid AdamW state or step counter")
            for buf in st[1:]:
                key=_buffer_key(buf,p.device,p.numel())
                if key in buffers:raise ValueError("AdamW moment aliases parameter, gradient or another moment")
                buffers.add(key)
        for p,g in active:
            k=_kern(p.device)
            if p not in self.state:self.state[p]=[0,_buf(p.numel(),device=p.device),_buf(p.numel(),device=p.device)]
            s=self.state[p];step=s[0]+1
            _ck(k.sp_adamw(p.numel(),_ptr(p._data),_ptr(g._data),_ptr(s[1]),_ptr(s[2]),self.lr,
                           self.beta1,self.beta2,self.eps,self.weight_decay,step,1.))
            s[0]=step;p._version[0]+=1
