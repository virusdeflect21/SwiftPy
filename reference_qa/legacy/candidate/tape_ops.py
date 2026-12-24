"""Native bounded soft read and independently written NumPy oracle."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
@lru_cache(maxsize=1)
def lib():
    so=ct.CDLL(str(Path(__file__).resolve().with_name('tape.so')))
    for n,fp in [('32',ct.c_float),('64',ct.c_double)]:
        for f,args in [('target',[ct.c_void_p]*6+[fp]+[ct.c_void_p]*2),('distribution',[ct.c_void_p]*5+[fp]+[ct.c_void_p]),('reverse',[ct.c_void_p]*5+[fp]+[ct.c_void_p]*7)]:
            op=getattr(so,f+n);op.restype=None;op.argtypes=[ct.c_size_t]*4+args
    return so
def native_available():
    try:lib();return True
    except OSError:return False
def is_native(backend):return backend=='native' or backend=='auto' and native_available()
def make(key,q,raw,ids,rb):
    B,T,K=key.shape;A=len(ids);L=len(rb)
    key,q,raw,ids,rb=map(np.ascontiguousarray,(key,q,raw,ids,rb))
    if raw.shape!=(B,T) or q.shape!=(A,K) or ids.dtype!=np.int64 or raw.dtype!=np.uint8 or q.dtype!=key.dtype or rb.dtype!=key.dtype:raise ValueError('bad tape inputs')
    if not (L and T and A and np.min(ids)>=0 and np.max(ids)<B*T):raise ValueError('invalid active positions')
    return T,K,L,A,key,q,raw,ids,rb
def ptr(*xs):return tuple(x.ctypes.data for x in xs)
def ref_prob(T,key,q,ids,rb,scale):
    A=len(ids);L=len(rb);lag=np.arange(L);valid=lag[None,:]<=ids[:,None]%T;j=np.maximum(0,ids[:,None]-lag);key=key.reshape(-1,key.shape[-1]);sel=key[j,:]
    logits=scale*np.einsum('alk,ak->al',sel,q)+rb;logits=np.where(valid,logits,-np.inf);logits-=logits.max(1,keepdims=True)
    att=np.exp(logits);att/=att.sum(1,keepdims=True);return att,j,valid
def target(key,q,raw,ids,gold,rb,scale,backend):
    T,K,L,A,key,q,raw,ids,rb=make(key,q,raw,ids,rb);gold=np.ascontiguousarray(gold)
    if gold.shape!=(A,) or gold.dtype!=np.uint8:raise ValueError('bad target')
    if is_native(backend):
        att=np.empty((A,L),key.dtype);py=np.empty(A,key.dtype);getattr(lib(),'target'+str(key.dtype.itemsize*8))(T,K,L,A,*ptr(key,q,raw,ids,gold,rb),scale,*ptr(att,py));return att,py
    att,j,valid=ref_prob(T,key,q,ids,rb,scale);return att,(att*(raw.ravel()[j]==gold[:,None])*valid).sum(1)
def distrib(key,q,raw,ids,rb,scale,backend):
    T,K,L,A,key,q,raw,ids,rb=make(key,q,raw,ids,rb);out=np.zeros((A,256),key.dtype)
    if is_native(backend):
        getattr(lib(),'distribution'+str(key.dtype.itemsize*8))(T,K,L,A,*ptr(key,q,raw,ids,rb),scale,*ptr(out))
    else:
        att,j,valid=ref_prob(T,key,q,ids,rb,scale);np.add.at(out,(np.arange(A)[:,None],raw.ravel()[j]),att*valid)
    return out
def backward(key,q,raw,ids,gold,rb,scale,att,py,resp,backend):
    T,K,L,A,key,q,raw,ids,rb=make(key,q,raw,ids,rb);gold,att,py,resp=map(np.ascontiguousarray,(gold,att,py,resp));assert att.shape==(A,L) and gold.shape==py.shape==resp.shape==(A,)
    dk=np.zeros_like(key);dq=np.zeros_like(q);dr=np.zeros_like(rb);ds=np.zeros(1,key.dtype)
    if is_native(backend):
        getattr(lib(),'reverse'+str(key.dtype.itemsize*8))(T,K,L,A,*ptr(key,q,raw,ids,gold),scale,*ptr(att,py,resp,dk,dq,dr,ds))
    else:
        idx=ids[:,None]-np.arange(L)[None,:];ok=np.arange(L)[None,:]<=ids[:,None]%T;j=np.maximum(0,idx)
        chosen=(raw.ravel()[j]==gold[:,None])&ok
        corr=np.divide(att,py[:,None],out=np.zeros_like(att),where=py[:,None]>0)*chosen
        dp=resp[:,None]*(att-corr)*ok
        valid_q=key.reshape(-1,K)[j]
        dr[:]=dp.sum(0);ds[0]=np.sum(dp*np.einsum('alk,ak->al',valid_q,q));dq[:]=scale*np.einsum('al,alk->ak',dp,valid_q);np.add.at(dk.reshape(-1,K),j,scale*dp[...,None]*q[:,None,:])
    return dk,dq,dr,ds
