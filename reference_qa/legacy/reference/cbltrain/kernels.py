"""CPU training kernels for a diagonal affine memory. No GPU dependency.

states[:,t] = a[:,t]*states[:,t-1] + u[:,t].
Contiguous float32/64 fast path. The recurrence is bounded when 0<=a<=1
and u=(1-a)*bounded_value; we never divide by products or clip gradients.
'scan' uses parallel associative composition, 'reference' a simple time loop,
'native' an optional serial-time C loop vectorized across independent lanes.
Rebuild explicitly with python -m cbltrain.build_kernels on Linux/macOS.
"""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sysconfig
import numpy as np

def native_path():
    return Path(__file__).resolve().parents[1] / ".build" / ("cbl_scan" + (sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"))

@lru_cache(maxsize=1)
def _lib():
    f=native_path()
    if not f.is_file():
        raise FileNotFoundError(f"Optional CPU kernel not built: {f.name}; use python -m cbltrain.build_kernels")
    lib=ct.CDLL(str(f))
    for suffix in ("32","64"):
        for prefix,n in (("forward",4),("reverse",7)):
            fn=getattr(lib,prefix+suffix)
            fn.argtypes=[ct.c_size_t]*3+[ct.c_void_p]*n
            fn.restype=None
    return lib

def native_available():
    try:
        _lib()
        return True
    except (OSError, AttributeError):
        return False

def resolve_backend(backend, t):
    if backend=="auto":
        return "native" if native_available() else ("scan" if t>=128 else "reference")
    if backend not in ("scan","reference","native"):
        raise ValueError("backend must be auto, reference, scan, or native")
    return backend

def _inputs(a, v, s0):
    a=np.asarray(a); v=np.asarray(v)
    if a.shape!=v.shape or a.ndim!=3: raise ValueError("expected equal [B,T,M] shapes")
    if a.dtype not in (np.float32,np.float64) or a.dtype!=v.dtype: raise TypeError("a,v must share float32 or float64 dtype")
    batch,_,m=a.shape
    s0=np.zeros((batch,m),a.dtype) if s0 is None else np.asarray(s0)
    if s0.shape!=(batch,m): raise ValueError("invalid s0 shape")
    if s0.dtype!=a.dtype: raise TypeError("s0 and a must share dtype")
    return a,v,s0

def _ref(a,u,s0):
    y=np.empty_like(u); prev=s0
    for t in range(a.shape[1]):
        np.multiply(a[:,t],prev,out=y[:,t])
        y[:,t]+=u[:,t]
        prev=y[:,t]
    return y

def _summary(A,U,s0):
    """Inclusive Brent-Kung prefix of affine chunk summaries; O(num_chunks)."""
    A=A.copy(); U=U.copy()
    n=A.shape[1]; k=1
    def combine(dst,src,step):
        xs=slice(dst,None,step); ys=slice(src,n-k,step)
        U[:,xs]+=A[:,xs]*U[:,ys]
        A[:,xs]*=A[:,ys]
    while k<n:
        if 2*k-1<n: combine(2*k-1,k-1,2*k)
        k*=2
    k//=4
    while k>=1:
        if 3*k-1<n: combine(3*k-1,2*k-1,2*k)
        k//=2
    U+=A*s0[:,None,:]
    return U

def _scan(a,u,s0,K):
    # Independent fixed-length time chunks with a parallel prefix of summaries.
    B,T,M=a.shape
    if K<1: raise ValueError("chunk_size must be positive")
    n=T//K; L=n*K
    if n<2: return _ref(a,u,s0)
    x=a[:,:L].reshape(B,n,K,M); v=u[:,:L].reshape(B,n,K,M)
    # prefix_p multiplies a chunk's carry-in; y is its zero-initialized scan.
    y=np.empty((B,T,M),dtype=a.dtype)
    z=y[:,:L].reshape(B,n,K,M)
    p=np.empty_like(x,order="C")
    z[:,:,0]=v[:,:,0]; p[:,:,0]=x[:,:,0]
    for i in range(1,K):
        np.multiply(x[:,:,i],z[:,:,i-1],out=z[:,:,i]); z[:,:,i]+=v[:,:,i]
        np.multiply(x[:,:,i],p[:,:,i-1],out=p[:,:,i])
    ends=_summary(p[:,:,-1],z[:,:,-1],s0)
    # Reuse p as scratch, avoiding an additional [B,T,M] temporary.
    p[:,0]*=s0[:,None,:]
    p[:,1:]*=ends[:,:-1,None,:]
    z+=p
    prev=y[:,L-1]
    for i in range(L,T):
        np.multiply(a[:,i],prev,out=y[:,i]); y[:,i]+=u[:,i]; prev=y[:,i]
    return y

def affine_scan(a,u,s0=None,backend="auto",chunk_size=32):
    a,u,s0=_inputs(a,u,s0)
    mode=resolve_backend(backend,a.shape[1])
    if mode=="scan": return _scan(a,u,s0,chunk_size)
    if mode=="reference": return _ref(a,u,s0)
    a,u,s0=map(np.ascontiguousarray,(a,u,s0))
    y=np.empty_like(u)
    fn=getattr(_lib(),"forward"+str(a.dtype.itemsize*8))
    fn(*a.shape,*(x.ctypes.data for x in (a,u,s0,y)))
    return y

def affine_scan_backward(a,states,s0,upstream,backend="auto",chunk_size=32):
    a,states,s0=_inputs(a,states,s0); g=np.asarray(upstream)
    if g.shape!=a.shape or g.dtype!=a.dtype: raise ValueError("invalid upstream shape/dtype")
    B,T,M=a.shape; mode=resolve_backend(backend,T)
    da=np.empty(a.shape,dtype=a.dtype); ds0=np.zeros((B,M),a.dtype)
    if mode=="native":
        a,states,s0,g=map(np.ascontiguousarray,(a,states,s0,g)); du=np.empty_like(da)
        fn=getattr(_lib(),"reverse"+str(a.dtype.itemsize*8))
        fn(B,T,M,*(x.ctypes.data for x in (a,states,s0,g,da,du,ds0)))
    elif mode=="scan":
        # Adjoint recurrence: du[t] = g[t] + a[t+1]*du[t+1].
        rev=np.empty_like(da)
        if T: rev[:,0]=0; rev[:,1:]=a[:,:0:-1]
        du=_scan(rev,g[:,::-1],ds0,chunk_size)[:,::-1]
        if T:
            np.multiply(du[:,0],s0,out=da[:,0])
            np.multiply(du[:,1:],states[:,:-1],out=da[:,1:])
            np.multiply(du[:,0],a[:,0],out=ds0)
    else:
        du=np.empty_like(da)
        for i in range(T-1,-1,-1):
            np.add(g[:,i],ds0,out=du[:,i])
            np.multiply(du[:,i],states[:,i-1] if i else s0,out=da[:,i])
            np.multiply(du[:,i],a[:,i],out=ds0)
    return da,du,ds0

def causal_byte_blocks(x,width,previous=None):
    """Read-only [batch,time,width] raw-byte windows (oldest first).

    Exactly width-1 bytes copied per sequence when supplying warm history.
    One contiguous staging allocation holds that history and current inputs;
    np.shares_memory windows alias each other (no B*T*width copy). At sequence
    start the caller must mask absent bytes; 0 is a real byte, not a sentinel.
    Without full history, the second return is the count of absent bytes for
    each time position; all valid samples (including 0) remain unaltered.
    """
    x=np.asarray(x)
    if x.ndim!=2 or x.dtype!=np.uint8 or width<1: raise ValueError("expected uint8 [B,T] and width>=1")
    B,T=x.shape
    if previous is not None:
        p=np.asarray(previous)
        if p.ndim!=2 or p.shape[0]!=B or p.dtype!=np.uint8: raise ValueError("invalid history")
    else: p=x[:,:0]
    n=min(width-1,p.shape[1]); missing=width-1-n
    z=np.zeros((B,T+width-1),np.uint8)
    if n: z[:,missing:width-1]=p[:,-n:]
    z[:,width-1:]=x
    if T==0:
        out=np.empty((B,0,width),np.uint8); out.flags.writeable=False
    else: out=np.lib.stride_tricks.sliding_window_view(z,width,axis=1)
    return out,np.maximum(missing-np.arange(T),0)

def scatter_add_rows(out,ids,grad,backend="auto"):
    """out[ids[i]] += grad[i], in place with repeated indices respected.

    For native use nonoverlapping row slices with unit feature stride. The
    wrapper rejects malformed inputs, copying overlapping reads when needed.
    """
    out=np.asarray(out); ids=np.asarray(ids); grad=np.asarray(grad)
    if out.ndim!=2 or grad.shape!=(*ids.shape,out.shape[1]): raise ValueError("invalid out, ids, gradient shape")
    if out.dtype not in (np.float32,np.float64) or out.dtype!=grad.dtype or not out.flags.writeable: raise TypeError("expected writable floating destination and matching gradient dtype")
    if ids.dtype.kind not in "ui": raise TypeError("ids must be integers")
    if ids.size and (ids.min()<0 or ids.max()>=out.shape[0]): raise IndexError("scatter index out of range")
    if np.may_share_memory(grad,out): grad=grad.copy()
    if np.may_share_memory(ids,out): ids=ids.copy()
    D=out.shape[1]
    if not D or not ids.size: return out
    if backend not in ("auto","reference","scan","native"): raise ValueError("unknown scatter backend")
    native=(backend=="native" or (backend=="auto" and native_available()))
    if native and (out.strides[1]!=out.itemsize or out.strides[0]%out.itemsize or out.strides[0]<D*out.itemsize):
        if backend=="native": raise ValueError("native needs nonoverlapping row-major slices")
        native=False
    if native:
        ids=np.ascontiguousarray(ids,dtype=np.intp)
        grad=np.ascontiguousarray(grad)
        fn=getattr(_lib(),"scat"+str(out.dtype.itemsize*8))
        fn.argtypes=[ct.c_size_t]*3+[ct.c_void_p]*3; fn.restype=None
        fn(ids.size,D,out.strides[0]//out.itemsize,*(x.ctypes.data for x in (ids,grad,out)))
    else:
        # Bincount aggregates into float64 then casts once per destination;
        # a numerically equivalent, but not generally bit-for-bit, fallback.
        ids=ids.reshape(-1).astype(np.intp,copy=False); grad=grad.reshape(-1,D)
        for k in range(D):
            out[:,k]+=np.bincount(ids,weights=grad[:,k],minlength=out.shape[0]).astype(out.dtype,copy=False)
    return out
