"""Eager, contiguous, CPU and optional CUDA float32 tensors. No NumPy or third-party Python code."""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as C
import math
import operator
import sys
from types import SimpleNamespace
from functools import lru_cache
from ._loader import core

_F = C.POINTER(C.c_float)
_Z = C.POINTER(C.c_size_t)
_s, _i, _f = C.c_size_t, C.c_int, C.c_float
_grad_on = ContextVar("swiftpy_grad_enabled", default=True)
_SPECS = {
    'sp_tensor_bin': [_i,_i,_Z,_Z,_Z,_s,_F,_F,_F],
    'sp_tensor_bgrad': [_i,_i,_Z,_Z,_Z,_s,_F,_F,_F,_F,_F],
    'sp_tensor_unary': [_i,_s,_F,_F], 'sp_tensor_ugrad': [_i,_s,_F,_F,_F,_F],
    'sp_tensor_axpy': [_s,_F,_F], 'sp_tensor_trans': [_s,_s,_F,_F],
    'sp_tensor_reduce': [_s,_s,_s,_F,_F,_f,_i], 'sp_tensor_ce': [_s,_s,_F,_Z,_F,_F],
    'sp_gemm': [_i,_i,_s,_s,_s,_f,_F,_F,_f,_F],
    'sp_sgd': [_s,_F,_F,_f,_f,_f],
    'sp_adamw': [_s,_F,_F,_F,_F,_f,_f,_f,_f,_f,C.c_uint64,_f],
}

def _device(d):
    if d == 'cpu':
        return d
    from . import _cuda
    return _cuda.normalize_device(d)

def _storage_device(buf):
    return 'cpu' if isinstance(buf, array) else buf.device

@lru_cache(maxsize=None)
def _kern(device='cpu'):
    """Bind this device to every launch (CUDA device selection is thread-local)."""
    if device == 'cpu':
        lib=core()
    else:
        from . import _cuda
        lib=_cuda.library()
    bindings={}
    for name,sig in _SPECS.items():
        fn=lib[name if device=='cpu' else name.replace('sp_', 'spcuda_', 1)]
        fn.argtypes,fn.restype=sig,_i
        if device=='cpu':
            bindings[name]=fn
        else:
            def launch(*args,_fn=fn):
                _cuda.set_device(device)
                return _fn(*args)
            bindings[name]=launch
    return SimpleNamespace(**bindings)

def _ck(status):
    if status:
        raise RuntimeError(f"SwiftPy native operation failed (status {status})")

def _buf(n, fill=0., device='cpu'):
    if device == 'cpu':
        return array('f',[fill])*n
    from ._cuda import DeviceBuffer
    buf=DeviceBuffer(n,device)
    if fill!=0.:buf.fill(fill)  # DeviceBuffer allocations are already zeroed.
    return buf

def _copy_storage(buf, device):
    src=_storage_device(buf)
    if device==src:
        return array('f',buf) if device=='cpu' else buf.clone()
    if device=='cpu':
        return buf.download()
    if src!='cpu':
        raise ValueError("between CUDA devices transfer via .to('cpu') explicitly")
    from ._cuda import DeviceBuffer
    out=DeviceBuffer(len(buf),device)
    out.upload(buf)
    return out

def _ptr(buf):
    if not isinstance(buf,array):
        return C.cast(C.c_void_p(buf.ptr),_F)
    return (_f * len(buf)).from_buffer(buf)

def _same_device(x,y):
    if x.device != y.device:
        raise ValueError(f"tensor devices differ: {x.device} and {y.device}; use .to(device)")

def _shape(s):
    if isinstance(s,int): s=(s,)
    s=tuple(operator.index(v) for v in s)
    if len(s)>16 or any(v<=0 for v in s):
        raise ValueError("expected <=16 positive dimensions (or () for scalar)")
    if math.prod(s)>sys.maxsize//4:
        raise OverflowError("float32 tensor is too large")
    return s

def _z(values):
    return (_s * max(1,len(values)))(*values)

def _flat(obj):
    if isinstance(obj,Tensor):
        if obj.device!="cpu": raise ValueError("nested CUDA tensors require an explicit CPU transfer")
        return obj.shape,array('f',obj._data)
    if isinstance(obj,array):
        if not len(obj): raise ValueError("empty dimensions not supported")
        return (len(obj),),array('f',obj)
    if isinstance(obj,(tuple,list)):
        if not obj: raise ValueError("empty dimensions not supported")
        if not isinstance(obj[0],(list,tuple,array,Tensor)):
            return (len(obj),),array('f',obj)
        first, out=_flat(obj[0])
        for row in obj[1:]:
            shape,data=_flat(row)
            if shape!=first: raise ValueError("ragged tensor")
            out.extend(data)
        return (len(obj),)+first,out
    return (),array('f',[float(obj)])

def _bc(s,t):
    r=max(len(s),len(t)); a=(1,)*(r-len(s))+s; b=(1,)*(r-len(t))+t
    if any(i!=j and i!=1 and j!=1 for i,j in zip(a,b)):
        raise ValueError(f"cannot broadcast {s} and {t}")
    d=tuple(max(i,j) for i,j in zip(a,b))
    _shape(d)
    def strides(x):
        p=1; out=[]
        for i in reversed(x):
            out.append(0 if i==1 else p); p*=i
        return _z(list(reversed(out)))
    return d,_z(d),strides(a),strides(b)

@contextmanager
def no_grad():
    token=_grad_on.set(False)
    try: yield
    finally: _grad_on.reset(token)

class Tensor:
    """Dense FP32 array and optional differentiation graph. Scalar shape is ()."""
    def __init__(self,data,shape=None,*,requires_grad=False,device=None):
        # Copy construction is detached; .to() is the differentiable transfer.
        if isinstance(data,Tensor):
            device=data.device if device is None else _device(device)
            s=_shape(data.shape if shape is None else shape)
            if math.prod(s)!=data.numel(): raise ValueError("data size does not match shape")
            v=_copy_storage(data._data,device)
        else:
            device=_device('cpu' if device is None else device)
            s,v=_flat(data); s=_shape(s if shape is None else shape)
            if math.prod(s)!=len(v): raise ValueError("data size does not match shape")
            if device!='cpu':v=_copy_storage(v,device)
        self._init(v,s,bool(requires_grad))

    @property
    def device(self): return _storage_device(self._data)

    def to(self,device):
        device=_device(device)
        if self.device==device:return self
        source=self.device
        return self._from(_copy_storage(self._data,device),self.shape,(self,),
                          lambda g:(_copy_storage(g,source),))

    def cpu(self): return self.to('cpu')

    def _init(self,v,s,req,version=None):
        self._data,self._shape,self._requires=v,s,req
        self._version=[0] if version is None else version
        self._parents=(); self._versions=(); self._vjp=None; self._freed=False; self.grad=None

    @staticmethod
    def _from(v,s,parents=(),back=None,version=None,leaf_grad=False):
        obj=object.__new__(Tensor)
        req=bool(parents and _grad_on.get() and any(x.requires_grad for x in parents))
        obj._init(v,s,req or leaf_grad,version)
        if req:
            obj._parents=parents; obj._versions=tuple(x._version[0] for x in parents); obj._vjp=back
        return obj

    @property
    def shape(self): return self._shape
    @property
    def requires_grad(self): return self._requires
    @property
    def ndim(self): return len(self._shape)
    def numel(self): return len(self._data)
    def item(self):
        if self.numel()!=1: raise ValueError("item() requires exactly one element")
        return self._data[0] if self.device=="cpu" else self._data.download()[0]
    def tolist(self):
        data=self._data if self.device=="cpu" else self._data.download()
        def unpack(s,off):
            if not s:return data[off]
            if len(s)==1:return data[off:off+s[0]].tolist()
            p=math.prod(s[1:])
            return [unpack(s[1:],off+i*p) for i in range(s[0])]
        return unpack(self.shape,0)
    def __repr__(self):
        if self.device!='cpu':
            return f"Tensor(shape={self.shape}, device={self.device!r}, requires_grad={self.requires_grad})"
        sample=self._data[:8].tolist()
        return f"Tensor(shape={self.shape}, data={sample}{'…' if self.numel()>8 else ''}, requires_grad={self.requires_grad})"
    def detach(self): return self._from(self._data,self.shape,version=self._version)
    def zero_grad(self): self.grad=None
    def reshape(self,*shape):
        if len(shape)==1 and isinstance(shape[0],(tuple,list)):shape=tuple(shape[0])
        shape=tuple(map(operator.index, shape))
        if shape.count(-1)==1 and all(d>0 or d==-1 for d in shape):
            p=math.prod(x for x in shape if x!=-1)
            if self.numel()%p: raise ValueError("cannot infer view dimension")
            shape=tuple(self.numel()//p if x==-1 else x for x in shape)
        shape=_shape(shape)
        if math.prod(shape)!=self.numel(): raise ValueError("cannot reshape unequal sizes")
        return self._from(self._data,shape,(self,),lambda g:(g,),self._version)
    view=reshape

    def _binary(self,other,op):
        y=other if isinstance(other,Tensor) else Tensor(other,device=self.device)
        _same_device(self,y)
        d,dims,a,b=_bc(self.shape,y.shape);n=math.prod(d);out=_buf(n,device=self.device);k=_kern(self.device)
        _ck(k.sp_tensor_bin(op,len(d),dims,a,b,n,_ptr(self._data),_ptr(y._data),_ptr(out)))
        def back(g):
            gx=_buf(self.numel(),device=self.device) if self.requires_grad else None
            gy=_buf(y.numel(),device=self.device) if y.requires_grad else None
            _ck(k.sp_tensor_bgrad(op,len(d),dims,a,b,n,_ptr(self._data),_ptr(y._data),_ptr(g),
                                  _ptr(gx) if gx is not None else None,_ptr(gy) if gy is not None else None))
            return gx,gy
        return self._from(out,d,(self,y),back)
    def __add__(self,y):return self._binary(y,0)
    __radd__=__add__
    def __sub__(self,y):return self._binary(y,1)
    def __rsub__(self,x):return Tensor(x,device=self.device)._binary(self,1)
    def __mul__(self,y):return self._binary(y,2)
    __rmul__=__mul__
    def __truediv__(self,y):return self._binary(y,3)
    def __rtruediv__(self,x):return Tensor(x,device=self.device)._binary(self,3)

    def _unary(self,op):
        k=_kern(self.device);n=self.numel();out=_buf(n,device=self.device)
        _ck(k.sp_tensor_unary(op,n,_ptr(self._data),_ptr(out)))
        def back(g):
            gx=_buf(n,device=self.device);_ck(k.sp_tensor_ugrad(op,n,_ptr(self._data),_ptr(out),_ptr(g),_ptr(gx)));return (gx,)
        return self._from(out,self.shape,(self,),back)
    def tanh(self):return self._unary(0)
    def sigmoid(self):return self._unary(1)
    def relu(self):return self._unary(2)
    def exp(self):return self._unary(3)
    def log(self):return self._unary(4)
    def __neg__(self):return self._unary(5)

    def _reduce(self,axis,keepdim,average):
        s=self.shape
        if axis is None:
            o,a,i=1,self.numel(),1;d=(1,)*self.ndim if keepdim else ()
        else:
            axis=operator.index(axis)
            if axis<0:axis+=self.ndim
            if not 0<=axis<self.ndim:raise IndexError("reduction axis out of bounds")
            o,a,i=math.prod(s[:axis]),s[axis],math.prod(s[axis+1:])
            d=s[:axis]+((1,) if keepdim else ())+s[axis+1:]
        k=_kern(self.device);out=_buf(o*i,device=self.device);scale=1/a if average else 1
        _ck(k.sp_tensor_reduce(o,a,i,_ptr(self._data),_ptr(out),scale,0))
        def back(g):
            gx=_buf(self.numel(),device=self.device);_ck(k.sp_tensor_reduce(o,a,i,_ptr(g),_ptr(gx),scale,1));return (gx,)
        return self._from(out,d,(self,),back)
    def sum(self,dim=None,keepdim=False):return self._reduce(dim,keepdim,False)
    def mean(self,dim=None,keepdim=False):return self._reduce(dim,keepdim,True)

    def matmul(self,y):
        if not isinstance(y,Tensor) or self.ndim!=2 or y.ndim!=2 or self.shape[1]!=y.shape[0]:
            raise ValueError("matmul expects compatible 2-D tensors")
        _same_device(self,y)
        m,h=self.shape;n=y.shape[1];out=_buf(math.prod(_shape((m,n))),device=self.device);k=_kern(self.device)
        _ck(k.sp_gemm(0,0,m,n,h,1,_ptr(self._data),_ptr(y._data),0,_ptr(out)))
        def back(g):
            gx=gy=None
            if self.requires_grad:
                gx=_buf(m*h,device=self.device);_ck(k.sp_gemm(0,1,m,h,n,1,_ptr(g),_ptr(y._data),0,_ptr(gx)))
            if y.requires_grad:
                gy=_buf(h*n,device=self.device);_ck(k.sp_gemm(1,0,h,n,m,1,_ptr(self._data),_ptr(g),0,_ptr(gy)))
            return gx,gy
        return self._from(out,(m,n),(self,y),back)
    __matmul__=matmul

    def transpose(self):
        if self.ndim!=2:raise ValueError("transpose supports 2-D tensors only")
        m,n=self.shape;k=_kern(self.device);out=_buf(m*n,device=self.device);_ck(k.sp_tensor_trans(m,n,_ptr(self._data),_ptr(out)))
        def back(g):
            gx=_buf(m*n,device=self.device);_ck(k.sp_tensor_trans(n,m,_ptr(g),_ptr(gx)));return (gx,)
        return self._from(out,(n,m),(self,),back)
    T=property(transpose)

    def backward(self,gradient=None,*,retain_graph=False):
        if not self.requires_grad: raise ValueError("tensor does not require gradients")
        if gradient is None:
            if self.numel()!=1: raise ValueError("non-scalar outputs require an explicit gradient")
            initial=_buf(1,1.,self.device)
        else:
            gradient=gradient if isinstance(gradient,Tensor) else Tensor(gradient,device=self.device)
            _same_device(self,gradient)
            if gradient.shape!=self.shape: raise ValueError("gradient shape must equal output shape")
            initial=_copy_storage(gradient._data,self.device)
        # Iterative DAG order; all versions checked before changing any leaf.
        seen=set(); topo=[]; stack=[(self,False)]
        while stack:
            t,done=stack.pop()
            if done:topo.append(t);continue
            if t in seen:continue
            seen.add(t)
            if t._freed:raise RuntimeError("graph was freed; use retain_graph=True on the first backward")
            if any(p._version[0]!=v for p,v in zip(t._parents,t._versions)):
                raise RuntimeError("a tensor changed after forward; recompute the graph")
            stack.append((t,True))
            for p in t._parents:
                if p.requires_grad:stack.append((p,False))
        grads={self:initial}
        for t in reversed(topo):
            g=grads.pop(t)
            if t._vjp is None:
                if t.grad is None:t.grad=self._from(g,t.shape)
                else:
                    if not isinstance(t.grad,Tensor) or t.grad.shape!=t.shape or t.grad.device!=t.device:raise ValueError("invalid leaf gradient")
                    _ck(_kern(t.device).sp_tensor_axpy(t.numel(),_ptr(g),_ptr(t.grad._data)))
                continue
            for p,pg in zip(t._parents,t._vjp(g)):
                if pg is None:continue
                if p in grads:_ck(_kern(p.device).sp_tensor_axpy(p.numel(),_ptr(pg),_ptr(grads[p])))
                else:grads[p]=pg
            if not retain_graph:
                t._freed=True;t._parents=();t._versions=();t._vjp=None

def tensor(data,*,requires_grad=False,shape=None,device=None):
    return Tensor(data,shape=shape,requires_grad=requires_grad,device=device)

def zeros(shape,*,requires_grad=False,device="cpu"):
    shape=_shape(shape);return Tensor._from(_buf(math.prod(shape),device=_device(device)),shape,leaf_grad=requires_grad)

def ones(shape,*,requires_grad=False,device="cpu"):
    shape=_shape(shape);return Tensor._from(_buf(math.prod(shape),1,_device(device)),shape,leaf_grad=requires_grad)

def cross_entropy(logits,targets):
    """Mean stable categorical cross-entropy, logits [classes] or [N,classes]."""
    if not isinstance(logits,Tensor) or logits.ndim not in (1,2): raise ValueError("expected logits [N,C] or [C]")
    if isinstance(targets,int):targets=[targets]
    ts=[operator.index(v) for v in targets]
    c=logits.shape[-1];n=logits.numel()//c
    if len(ts)!=n or any(v<0 or v>=c for v in ts):raise ValueError("invalid class labels")
    target=_z(ts);k=_kern(logits.device);out=_buf(1,device=logits.device);dx=_buf(logits.numel(),device=logits.device) if (logits.requires_grad and _grad_on.get()) else None
    _ck(k.sp_tensor_ce(n,c,_ptr(logits._data),target,_ptr(dx) if dx is not None else None,_ptr(out)))
    def back(g):
        if logits.device=='cpu' and g[0]==1.:return (array('f',dx),)
        with no_grad():
            return ((Tensor._from(dx,logits.shape)*Tensor._from(g,()))._data,)
    return Tensor._from(out,(),(logits,),back)
