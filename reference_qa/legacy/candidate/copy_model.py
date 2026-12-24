"""Relay with a learned bounded byte-level pointer-generator (capacity 256).

The fixed tape stores observed raw bytes; keys are learned from *preceding*
causal recurrent features, queries from current features. Unlike a Transformer
stack, there is no history-position self-attention block feeding the recurrent
layers. The bounded read that produces next-byte copy probabilities is itself
attention-like. The architecture is an adaptation, not a new pointer primitive.
"""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'reference'),str(ROOT)]
from relay_original import Relay,turn,flat,prod,sig,affine_scan_backward,scatter_add_rows
from tape_ops import target,distrib,backward
def norm(x):
    t=np.tanh(x);n=np.sqrt(np.sum(t*t,axis=-1,keepdims=True)+1e-3);return t/n,(t,n)
def normgrad(g,z,c):
    t,n=c;return (g-z*np.sum(g*z,axis=-1,keepdims=True))*(1-t*t)/n
def logsoftmax(x):
    z=x-x.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))
def mixture(z,cp,gate):
    lp=logsoftmax(z)
    with np.errstate(divide='ignore'): lc=np.log(cp)
    return np.logaddexp(lp-np.logaddexp(0,gate)[...,None],lc-np.logaddexp(0,-gate)[...,None])
class Copy(Relay):
    disposable_grads=True
    identity='Vortex-Copy-1/Relay2+bounded256x16-byte-pointer'
    def __init__(self,seed=24,d=64,h=237,key_dim=16,capacity=256,dtype=np.float32,backend='auto'):
        super().__init__(seed,d,h,dtype,backend)
        self.K=key_dim;self.L=capacity;r=np.random.default_rng(seed+765);p=self.params
        p['keyW']=(r.normal(size=(d,key_dim))*1.1/np.sqrt(d)).astype(dtype)
        p['queryW']=(p['keyW']+r.normal(size=(d,key_dim))*.12/np.sqrt(d)).astype(dtype)
        p['keyb']=np.zeros(key_dim,dtype);p['queryb']=np.zeros(key_dim,dtype)
        p['mixW']=(r.normal(size=(d,1))*.25/np.sqrt(d)).astype(dtype);p['mixb']=np.array([-1.4],dtype=dtype)
        p['lag']=np.zeros(capacity,dtype);p['temperature']=np.zeros(1,dtype)
        self.nparams=sum(v.size for v in p.values())
    def scale(self):return float(1+19*sig(self.params['temperature'])[0])
    def features(self,x,state=None,previous=None):
        z,s,cache=super()._body(x,super().stream_init(x.shape[0]) if state is None else state)
        if previous is None:previous=np.zeros((x.shape[0],self.d),self.dtype)
        before=np.concatenate((previous[:,None,:],z[:,:-1]),axis=1)
        key,kc=norm(before@self.params['keyW']+self.params['keyb'])
        return z,s,cache,before,key,kc
    def queries(self,z):return norm(z@self.params['queryW']+self.params['queryb'])
    def forward(self,x):
        p=self.params;z,_,_,_,key,_=self.features(x);q,qc=self.queries(flat(z));gate=(flat(z)@p['mixW']+p['mixb']).reshape(-1)
        copy=distrib(key,q,x,np.arange(x.size,dtype=np.int64),p['lag'],self.scale(),self.backend)
        return mixture(self._head(flat(z))[0],copy,gate).reshape(*x.shape,256)
    logits=forward
    def stream_init(self,batch=1):
        if batch!=1:raise ValueError('use forward for batched inputs')
        return (super().stream_init(batch),np.zeros((batch,self.d),self.dtype),np.empty((batch,0,self.K),self.dtype),np.empty((batch,0),np.uint8))
    def forward_chunk(self,state,raw,last_only=False):
        raw=np.asarray(raw,dtype=np.uint8)[None,:];base,prev,oldkeys,oldbytes=state;p=self.params
        z,base,_,_,newkeys,_=self.features(raw,base,prev)
        key=np.concatenate((oldkeys,newkeys),axis=1);tape=np.concatenate((oldbytes,raw),axis=1)
        start=key.shape[1]-raw.shape[1];qz=flat(z)
        if last_only:ids=np.array([key.shape[1]-1],np.int64);qz=qz[-1:]
        else:ids=np.arange(start,key.shape[1],dtype=np.int64)
        q,_=self.queries(qz);gate=(qz@p['mixW']+p['mixb']).reshape(-1)
        c=distrib(key,q,tape,ids,p['lag'],self.scale(),self.backend);y=mixture(self._head(qz)[0],c,gate)
        ns=(base,z[:,-1].copy(),key[:,-self.L:].copy(),tape[:,-self.L:].copy())
        return (y[0] if last_only else y),ns
    def loss_and_grads(self,x,y,mask=None):
        p=self.params;z,_,(local,stages),before,key,kc=self.features(x)
        ids=np.flatnonzero(mask.reshape(-1)).astype(np.int64,copy=False) if mask is not None else np.arange(x.size,dtype=np.int64)
        zz=flat(z)[ids];targets=y.reshape(-1)[ids];A=len(ids);ii=np.arange(A)
        q,qc=self.queries(zz);scale=self.scale();gate=(zz@p['mixW']+p['mixb']).reshape(-1)
        att,py=target(key,q,x,ids,targets,p['lag'],scale,self.backend)
        logits,hh,yh=self._head(zz);lp=logsoftmax(logits)
        # Log-space mixture even when copy mass is zero; no probability clipping.
        with np.errstate(divide='ignore'):lcp=np.log(py)
        a=lp[ii,targets].astype(np.float64)-np.logaddexp(0,gate.astype(np.float64))
        b=lcp.astype(np.float64)-np.logaddexp(0,-gate.astype(np.float64))
        total=np.logaddexp(a,b);loss=float(-total.mean())
        rg=(np.exp(a-total)/A).astype(z.dtype);rc=(np.exp(b-total)/A).astype(z.dtype)
        dlog=np.exp(lp);dlog[ii,targets]-=1;dlog*=rg[:,None]
        dg=(sig(gate)/A-rc).astype(z.dtype)
        g={'W':yh.T@dlog,'b':dlog.sum(0)};dy=dlog@p['W'].T;g['P']=hh.T@dy
        dh=(dy@p['P'].T)*(hh>0);g['F']=zz.T@dh;g['fb']=dh.sum(0)
        dk,dq,dr,ds=backward(key,q,x,ids,targets,p['lag'],scale,att,py,rc,self.backend)
        dqraw=normgrad(dq,q,qc);dkraw=normgrad(dk,key,kc)
        g['queryW']=zz.T@dqraw;g['queryb']=dqraw.sum(0);g['keyW']=prod(before,dkraw);g['keyb']=flat(dkraw).sum(0)
        g['mixW']=zz.T@dg[:,None];g['mixb']=np.array([dg.sum()],self.dtype);g['lag']=dr
        st=sig(p['temperature']);g['temperature']=ds*19*st*(1-st)
        dz=np.zeros_like(z);flat(dz)[ids]=dy+dh@p['F'].T+dqraw@p['queryW'].T+dg[:,None]@p['mixW'].T
        dz[:,:-1]+=(dkraw@p['keyW'].T)[:,1:]
        for i in (1,0):
            inp,w,r,vv,a,s,rs,initial=stages[i]
            g[f'O{i}']=prod(rs,dz);drs=dz@p[f'O{i}'].T
            da,du,_=affine_scan_backward(a,s,initial,drs*r,backend=self.backend)
            dgate=np.concatenate(((du*vv-da)*w*(1-w),drs*s*r*(1-r),du*w*(1-vv*vv)),axis=-1)
            g[f'G{i}']=prod(inp,dgate);g[f'B{i}']=flat(dgate).sum(0)
            dz=dz+dgate@p[f'G{i}'].T
        x,m,l,u,v,J,z=local;dt=dz*(1-z*z);g['m1']=flat(dt*m).sum(0);g['m2']=flat(dt*l).sum(0);df=dt-turn(dt,-1);g['flux']=flat(df*J).sum(0);dd=df*p['flux']*(1-J*J)
        du=dd*turn(v)-turn(dd*v,-1);dv=turn(dd*u,-1)-dd*turn(u);de=dt+dv
        de[:,:-1]+=(dt*p['m1']+du)[:,1:];de[:,:-2]+=(dt*p['m2']-du-dv)[:,2:]
        g['E']=np.zeros_like(p['E']);scatter_add_rows(g['E'],x,de,self.backend)
        return loss,g
def model():return Copy()
