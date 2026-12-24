"""Vortex Relay: two adaptive-timescale state relays after a 3-byte oriented motif.
Each relay's decisions depend on the state summarized by the previous relay. No
attention or past byte lookup. The only explicit history is two embeddings.
"""
from pathlib import Path
import sys
import numpy as np
try:
    from cbltrain.kernels import affine_scan, affine_scan_backward, scatter_add_rows
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cbl-chat-dec24'))
    from cbltrain.kernels import affine_scan, affine_scan_backward, scatter_add_rows

def turn(x,sgn=1):return np.roll(x,sgn,axis=-1)
def flat(x):return x.reshape(-1,x.shape[-1])
def prod(a,b):return flat(a).T@flat(b)
def sig(x):return .5*(1+np.tanh(.5*x))
class Relay:
    disposable_grads=True
    identity='Vortex-Relay-R2/byte3-area-stack2-ff'
    def __init__(self,seed=24,d=64,h=255,dtype=np.float32,backend='auto'):
        self.d=d;self.h=h;self.backend=backend;self.dtype=dtype
        r=np.random.default_rng(seed);self.params=p={}
        def rand(sh,scale):return (r.normal(size=sh)*scale).astype(dtype)
        p['E']=rand((256,d),.32)
        for key,val in [('m1',.56),('m2',.34),('flux',.25)]:p[key]=np.full(d,val,dtype=dtype)
        for i in range(2):
            p[f'G{i}']=rand((d,3*d),.85/np.sqrt(d))
            p[f'B{i}']=np.zeros(3*d,dtype)
            # Fast and slow learned lanes in each sweep. The upper sweep spans longer events.
            tau=np.geomspace(1.25 if i==0 else 2,24 if i==0 else 96,d)
            w=1-np.exp(-1/tau);p[f'B{i}'][:d]=np.log(w/(1-w))
            p[f'O{i}']=rand((d,d),1.3/np.sqrt(d))
        p['F']=rand((d,h),1.2/np.sqrt(d));p['fb']=np.zeros(h,dtype)
        p['P']=rand((h,d),.80/np.sqrt(h))
        p['W']=rand((d,256),1/np.sqrt(d));p['b']=np.zeros(256,dtype)
        self.nparams=sum(v.size for v in p.values())
    def stream_init(self,batch=1):
        d=self.d
        return (np.zeros((batch,2,d),self.dtype),np.zeros((batch,d),self.dtype),np.zeros((batch,d),self.dtype))
    def _body(self,x,state=None):
        p=self.params;B,T=x.shape
        hist,s0,s1=self.stream_init(B) if state is None else state
        e=p['E'][x];ep=np.concatenate((hist,e),axis=1)
        m=ep[:,1:1+T];l=ep[:,:T]
        u=m-l;v=e-l;J=np.tanh(u*turn(v)-turn(u)*v)
        f=J*p['flux'];z=np.tanh(e+m*p['m1']+l*p['m2']+f-turn(f))
        c0=(x,m,l,u,v,J,z)
        cs=[];states=[]
        for i,initial in enumerate((s0,s1)):
            raw=z@p[f'G{i}']+p[f'B{i}']
            wg,rg,vg=np.split(raw,3,axis=-1);w=sig(wg);r=sig(rg);vv=np.tanh(vg)
            a=1-w;s=affine_scan(a,w*vv,initial,backend=self.backend)
            rs=r*s
            cs.append((z,w,r,vv,a,s,rs,initial))
            z=z+rs@p[f'O{i}']
            states.append(s[:,-1].copy())
        return z,(ep[:,-2:].copy(),*states),(c0,cs)
    def _head(self,z):
        p=self.params;hh=np.maximum(0,z@p['F']+p['fb']);y=z+hh@p['P']
        return y@p['W']+p['b'],hh,y
    def forward(self,x):return self._head(self._body(x)[0])[0]
    def logits(self,x):return self.forward(x)
    def _table(self):return None
    def forward_chunk(self,state,raw,last_only=False):
        z,state,_=self._body(np.asarray(raw,dtype=np.uint8)[None,:],state)
        return (self._head(z[0,-1] if last_only else z[0])[0],state)
    def step(self,state,b):return self.forward_chunk(state,np.array([b],np.uint8),True)
    def generate_bytes(self,raw_prefix,limit=72):
        s=self.stream_init();z,s=self.forward_chunk(s,np.frombuffer(raw_prefix,np.uint8),True);o=bytearray()
        for j in range(limit):
            b=int(np.argmax(z))
            if b==10:return bytes(o),True
            o.append(b);z,s=self.step(s,b)
        return bytes(o),False
    def loss_and_grads(self,x,y,mask=None):
        p=self.params;z,_,(c0,cs)=self._body(x);zflat=flat(z)
        ids=np.flatnonzero(mask.reshape(-1)) if mask is not None else np.arange(x.size)
        zz=zflat[ids];zzout,hh,yh=self._head(zz);ii=np.arange(len(ids))
        targets=y.reshape(-1)[ids]
        zzout-=zzout.max(1,keepdims=True);ok=zzout[ii,targets].copy()
        np.exp(zzout,out=zzout);D=zzout.sum(1,keepdims=True)
        loss=float((np.log(D[:,0])-ok).mean(dtype=np.float64))
        zzout/=D;zzout[ii,targets]-=1;zzout/=len(ids)
        g={'W':yh.T@zzout,'b':zzout.sum(0)}
        dy=zzout@p['W'].T;g['P']=hh.T@dy
        dh=(dy@p['P'].T)*(hh>0);g['F']=zz.T@dh;g['fb']=dh.sum(0)
        dz=np.zeros_like(z);flat(dz)[ids]=dy+dh@p['F'].T
        for i in (1,0):
            inp,w,r,vv,a,s,rs,initial=cs[i]
            g[f'O{i}']=prod(rs,dz);drs=dz@p[f'O{i}'].T
            da,du,_=affine_scan_backward(a,s,initial,drs*r,backend=self.backend)
            dgate=np.concatenate(((du*vv-da)*w*(1-w),drs*s*r*(1-r),du*w*(1-vv*vv)),axis=-1)
            g[f'G{i}']=prod(inp,dgate);g[f'B{i}']=flat(dgate).sum(0)
            dz=dz+dgate@p[f'G{i}'].T
        x,m,l,u,v,J,z=c0;dt=dz*(1-z*z)
        g['m1']=flat(dt*m).sum(0);g['m2']=flat(dt*l).sum(0)
        df=dt-turn(dt,-1);g['flux']=flat(df*J).sum(0)
        dd=df*p['flux']*(1-J*J)
        du=dd*turn(v)-turn(dd*v,-1)
        dv=turn(dd*u,-1)-dd*turn(u)
        de=dt+dv
        de[:,:-1]+=(dt*p['m1']+du)[:,1:]
        de[:,:-2]+=(dt*p['m2']-du-dv)[:,2:]
        g['E']=np.zeros_like(p['E']);scatter_add_rows(g['E'],x,de,self.backend)
        return loss,g
def model():return Relay()
