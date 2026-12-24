"""Vortex Channel: Copy's fixed observed-byte tape with learned generic binary remap.

Each of eight coordinates has two learned conditional transitions, 0→1 and 1→0.
The stochastic channel transforms *only the copy distribution* before mixing
with the ordinary generator. No handcrafted capitalization, letter mapping,
keyword parser, or task-dependent branch outside the model.
"""
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT/'reference'),str(ROOT)]
from copy_model import Copy,turn,flat,prod,sig,affine_scan_backward,scatter_add_rows,normgrad,logsoftmax,mixture
from tape_ops import distrib
from remap_ops import target,backward,channel
EPS=1e-4
class Channel(Copy):
    identity='Vortex-Channel-1/Relay2+copy256x16+learned-bit-channel'
    def __init__(self,seed=24,d=64,h=229,key_dim=16,capacity=256,dtype=np.float32,backend='auto'):
        super().__init__(seed,d,h,key_dim,capacity,dtype,backend)
        r=np.random.default_rng(seed+1801);p=self.params
        p['channelW']=(r.normal(size=(d,16))*.08/np.sqrt(d)).astype(dtype)
        p['channelb']=np.full(16,-3.,dtype=dtype)
        self.nparams=sum(v.size for v in p.values())
    def transform(self,z):
        p=self.params;s=sig(z@p['channelW']+p['channelb']);return EPS+(1-2*EPS)*s,s
    def forward(self,x):
        p=self.params;z,_,_,_,key,_=self.features(x);f=flat(z);q,_=self.queries(f);gate=(f@p['mixW']+p['mixb']).reshape(-1);trans,_=self.transform(f)
        cp=distrib(key,q,x,np.arange(x.size,dtype=np.int64),p['lag'],self.scale(),self.backend)
        return mixture(self._head(f)[0],channel(cp,trans,self.backend),gate).reshape(*x.shape,256)
    logits=forward
    def forward_chunk(self,state,raw,last_only=False):
        raw=np.asarray(raw,dtype=np.uint8)[None,:];base,prev,oldkeys,oldbytes=state;p=self.params
        z,base,_,_,newkeys,_=self.features(raw,base,prev)
        key=np.concatenate((oldkeys,newkeys),axis=1);tape=np.concatenate((oldbytes,raw),axis=1)
        start=key.shape[1]-raw.shape[1];f=flat(z)
        if last_only:ids=np.array([key.shape[1]-1],np.int64);f=f[-1:]
        else:ids=np.arange(start,key.shape[1],dtype=np.int64)
        q,_=self.queries(f);gate=(f@p['mixW']+p['mixb']).reshape(-1);g,_=self.transform(f)
        cp=distrib(key,q,tape,ids,p['lag'],self.scale(),self.backend)
        y=mixture(self._head(f)[0],channel(cp,g,self.backend),gate)
        ns=(base,z[:,-1].copy(),key[:,-self.L:].copy(),tape[:,-self.L:].copy())
        return (y[0] if last_only else y),ns
    def loss_and_grads(self,x,y,mask=None):
        p=self.params;z,_,(local,stages),before,key,kc=self.features(x)
        ids=np.flatnonzero(mask.reshape(-1)).astype(np.int64,copy=False) if mask is not None else np.arange(x.size,dtype=np.int64)
        zz=flat(z)[ids];targets=y.reshape(-1)[ids];A=len(ids);ii=np.arange(A)
        q,qc=self.queries(zz);scale=self.scale();gate=(zz@p['mixW']+p['mixb']).reshape(-1);trans,ts=self.transform(zz)
        att,py=target(key,q,x,ids,targets,p['lag'],scale,trans,self.backend)
        logits,hh,yh=self._head(zz);lp=logsoftmax(logits)
        with np.errstate(divide='ignore'):lcp=np.log(py)
        a=lp[ii,targets].astype(np.float64)-np.logaddexp(0,gate.astype(np.float64))
        b=lcp.astype(np.float64)-np.logaddexp(0,-gate.astype(np.float64));total=np.logaddexp(a,b);loss=float(-total.mean())
        rg=(np.exp(a-total)/A).astype(z.dtype);rc=(np.exp(b-total)/A).astype(z.dtype)
        dlog=np.exp(lp);dlog[ii,targets]-=1;dlog*=rg[:,None];dg=(sig(gate)/A-rc).astype(z.dtype)
        g={'W':yh.T@dlog,'b':dlog.sum(0)};dy=dlog@p['W'].T;g['P']=hh.T@dy
        dh=(dy@p['P'].T)*(hh>0);g['F']=zz.T@dh;g['fb']=dh.sum(0)
        dk,dq,dr,ds,dtrans=backward(key,q,x,ids,targets,p['lag'],scale,trans,att,py,rc,self.backend)
        dt=dtrans*(1-2*EPS)*ts*(1-ts);g['channelW']=zz.T@dt;g['channelb']=dt.sum(0)
        dqraw=normgrad(dq,q,qc);dkraw=normgrad(dk,key,kc)
        g['queryW']=zz.T@dqraw;g['queryb']=dqraw.sum(0);g['keyW']=prod(before,dkraw);g['keyb']=flat(dkraw).sum(0)
        g['mixW']=zz.T@dg[:,None];g['mixb']=np.array([dg.sum()],self.dtype);g['lag']=dr
        st=sig(p['temperature']);g['temperature']=ds*19*st*(1-st)
        dz=np.zeros_like(z);flat(dz)[ids]=dy+dh@p['F'].T+dqraw@p['queryW'].T+dg[:,None]@p['mixW'].T+dt@p['channelW'].T
        dz[:,:-1]+=(dkraw@p['keyW'].T)[:,1:]
        for i in (1,0):
            inp,w,r,vv,a,s,rs,initial=stages[i]
            g[f'O{i}']=prod(rs,dz);drs=dz@p[f'O{i}'].T
            da,du,_=affine_scan_backward(a,s,initial,drs*r,backend=self.backend)
            dgate=np.concatenate(((du*vv-da)*w*(1-w),drs*s*r*(1-r),du*w*(1-vv*vv)),axis=-1)
            g[f'G{i}']=prod(inp,dgate);g[f'B{i}']=flat(dgate).sum(0);dz=dz+dgate@p[f'G{i}'].T
        x,m,l,u,v,J,z=local;dt=dz*(1-z*z);g['m1']=flat(dt*m).sum(0);g['m2']=flat(dt*l).sum(0);df=dt-turn(dt,-1);g['flux']=flat(df*J).sum(0);dd=df*p['flux']*(1-J*J)
        du=dd*turn(v)-turn(dd*v,-1);dv=turn(dd*u,-1)-dd*turn(u);de=dt+dv
        de[:,:-1]+=(dt*p['m1']+du)[:,1:];de[:,:-2]+=(dt*p['m2']-du-dv)[:,2:]
        g['E']=np.zeros_like(p['E']);scatter_add_rows(g['E'],x,de,self.backend);return loss,g
def model():return Channel()
