"""Native sparse target likelihood/adjoint and independent NumPy dense channel oracle."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import numpy as np
from tape_ops import make,ptr,ref_prob
@lru_cache(maxsize=1)
def lib():
    sol=ct.CDLL(str(Path(__file__).resolve().with_name('remap.so')))
    for n,fp in [('32',ct.c_float),('64',ct.c_double)]:
        f=getattr(sol,'remap_target'+n);f.restype=None;f.argtypes=[ct.c_size_t]*4+[ct.c_void_p]*6+[fp]+[ct.c_void_p]*3
        f=getattr(sol,'remap_reverse'+n);f.restype=None;f.argtypes=[ct.c_size_t]*4+[ct.c_void_p]*5+[fp]+[ct.c_void_p]*9
        f=getattr(sol,'remap_channel'+n);f.restype=None;f.argtypes=[ct.c_size_t]+[ct.c_void_p]*3
    return sol
def has_native():
    try:lib();return True
    except OSError:return False
def use_native(backend):return backend=='native' or (backend=='auto' and has_native())
def stages(cp,g):
    p=cp
    prev=[]
    for i in range(8):
        W=1<<i;z=p.reshape(-1,256//(2*W),2,W);u=g[:,i,None,None];v=g[:,8+i,None,None];a=z[:,:,0];b=z[:,:,1]
        prev.append(p);p=np.stack(((1-u)*a+v*b,u*a+(1-v)*b),axis=2).reshape(-1,256)
    return p,prev
def channel(cp,g,backend):
    cp,g=map(np.ascontiguousarray,(cp,g));assert cp.ndim==2 and cp.shape[1]==256 and g.shape==(len(cp),16) and cp.dtype==g.dtype
    if use_native(backend):
        out=np.empty_like(cp);getattr(lib(),'remap_channel'+str(cp.dtype.itemsize*8))(len(cp),*ptr(cp,g,out));return out
    return stages(cp,g)[0]
def stage_backward(up,gate,prev):
    dg=np.empty_like(gate);d=up
    for i in reversed(range(8)):
        W=1<<i;z=prev[i].reshape(-1,256//(2*W),2,W);dd=d.reshape(z.shape);a,b=z[:,:,0],z[:,:,1];da,db=dd[:,:,0],dd[:,:,1];u=gate[:,i,None,None];v=gate[:,8+i,None,None]
        dg[:,i]=((db-da)*a).sum((1,2));dg[:,8+i]=((da-db)*b).sum((1,2))
        d=np.stack(((1-u)*da+u*db,v*da+(1-v)*db),axis=2).reshape(-1,256)
    return d,dg
def cp_from_att(T,raw,ids,att):
    lag=np.arange(att.shape[1]);j=np.maximum(0,ids[:,None]-lag);valid=lag[None,:]<=ids[:,None]%T;v=raw.ravel()[j]
    cp=np.zeros((len(ids),256),att.dtype);np.add.at(cp,(np.arange(len(ids))[:,None],v),att*valid)
    return cp,j,v,valid
def target(key,q,raw,ids,gold,rb,scale,gate,backend):
    T,K,L,A,key,q,raw,ids,rb=make(key,q,raw,ids,rb);gold,gate=map(np.ascontiguousarray,(gold,gate));assert gold.shape==(A,) and gold.dtype==np.uint8 and gate.shape==(A,16) and gate.dtype==key.dtype
    if use_native(backend):
        att=np.empty((A,L),key.dtype);py=np.empty(A,key.dtype)
        getattr(lib(),'remap_target'+str(key.dtype.itemsize*8))(T,K,L,A,*ptr(key,q,raw,ids,gold,rb),scale,*ptr(gate,att,py));return att,py
    att,j,valid=ref_prob(T,key,q,ids,rb,scale);cp,*_=cp_from_att(T,raw,ids,att);return att,stages(cp,gate)[0][np.arange(A),gold]
def backward(key,q,raw,ids,gold,rb,scale,gate,att,py,resp,backend):
    T,K,L,A,key,q,raw,ids,rb=make(key,q,raw,ids,rb);gold,gate,att,py,resp=map(np.ascontiguousarray,(gold,gate,att,py,resp))
    dk=np.zeros_like(key);dq=np.zeros_like(q);dr=np.zeros_like(rb);ds=np.zeros(1,key.dtype);dg=np.zeros_like(gate)
    if use_native(backend):
        getattr(lib(),'remap_reverse'+str(key.dtype.itemsize*8))(T,K,L,A,*ptr(key,q,raw,ids,gold),scale,*ptr(gate,att,py,resp,dk,dq,dr,ds,dg));return dk,dq,dr,ds,dg
    cp,j,v,valid=cp_from_att(T,raw,ids,att);out,prev=stages(cp,gate);up=np.zeros_like(out)
    up[np.arange(A),gold]=np.divide(-resp,py,out=np.zeros_like(resp),where=py>0)
    dc,dg=stage_backward(up,gate,prev);da=dc[np.arange(A)[:,None],v]
    dscore=att*(da-(da*att).sum(-1,keepdims=True))*valid
    keys=key.reshape(-1,K)[j];dr[:]=dscore.sum(0);ds[0]=np.sum(dscore*np.einsum('alk,ak->al',keys,q));dq[:]=scale*np.einsum('al,alk->ak',dscore,keys);np.add.at(dk.reshape(-1,K),j,scale*dscore[...,None]*q[:,None,:])
    return dk,dq,dr,ds,dg
