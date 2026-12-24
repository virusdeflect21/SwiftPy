"""Swift Channel CPU/optional CUDA training and streaming with native FP32 storage."""
import ctypes as C
from array import array
import functools, math, random, threading
from ._loader import core, infer
from ._weights import *
from . import _cuda
from types import SimpleNamespace

def ptr(a):return a.buffer_info()[0]
def zero(n):return array('f',[0])*n

def _zero_storage(n,device):
    if device=='cpu': return zero(n)
    return _cuda.DeviceBuffer(n,device)

def _to_storage(a,device):
    if device=='cpu':return array('f',a)
    b=_cuda.DeviceBuffer(len(a),device);b.upload(a);return b

def _download(a):
    return a.download() if isinstance(a,_cuda.DeviceBuffer) else array('f',a)

def _raw(x):
    try:
        mv=memoryview(x)
        if mv.itemsize!=1 or not mv.c_contiguous:raise ValueError('expected C-contiguous one-byte buffer')
        return x if type(x) is bytes else mv.tobytes()
    except TypeError:raise TypeError('expected bytes or a contiguous one-byte buffer') from None
@functools.lru_cache(None)
def _ops():
    l=core();v=C.c_void_p;i=C.c_int;z=C.c_size_t;f=C.c_float
    l.sp_model_train.argtypes=[i]*6+[v]*5+[C.POINTER(C.c_double)];l.sp_model_train.restype=i
    l.sp_adamw.argtypes=[z,v,v,v,v,f,f,f,f,f,C.c_uint64,f];l.sp_adamw.restype=i
    l.sp_sumsq.argtypes=[z,v];l.sp_sumsq.restype=C.c_double
    return l
@functools.lru_cache(None)
def _cuda_bindings(device):
    """Resolve only on explicit CUDA use. Each call selects the owning device."""
    lib=_cuda.activate(device)
    i=C.c_int;v=C.c_void_p;z=C.c_size_t;f=C.c_float;di=C.POINTER(i);dz=C.POINTER(z);dd=C.POINTER(C.c_double)
    specs={
        'spcuda_model_train':([i]*6+[v]*5+[dd],i),
        'spcuda_adamw':([z,v,v,v,v,f,f,f,f,f,C.c_uint64,f],i),
        'spcuda_sumsq':([z,v,dd],i),
        'spcuda_model_state_create':([i,i,C.POINTER(v)],i),
        'spcuda_model_state_free':([v],i),
        'spcuda_model_stream':([i,i,v,v,v,z,v,i],i),
        'spcuda_model_generate':([i,i,v,v,z,v,z,i,dz,di],i),
    }
    bindings={}
    for name,(args,restype) in specs.items():
        fn=lib[name];fn.argtypes=args;fn.restype=restype;bindings[name]=fn
    return SimpleNamespace(**bindings)

def _gpu_ops(device):
    # Resolve functions once; do not leave another GPU selected for execution.
    l=_cuda_bindings(device);_cuda.activate(device);return l

def _model_check(rc,operation):
    if rc:
        details={1:'invalid geometry, device or arguments',2:'no scored targets',3:'workspace limit or CUDA allocation failed',4:'cuBLAS initialization or matrix operation failed',5:'nonfinite loss or invalid output',6:'CUDA runtime operation failed'}
        raise _cuda.CUDAError(f'Swift CUDA {operation} failed ({rc}): {details.get(rc,"native model error")}')

def _uopt(m,lr,beta1,beta2,eps,decay,clip):
    if not isinstance(m,Swift):raise TypeError('expected Swift model')
    if any(type(v) not in (float,int) or not math.isfinite(v) for v in (lr,beta1,beta2,eps,decay,clip)):raise ValueError('invalid optimizer settings')
    if not (0<lr and 0<=beta1<1 and 0<=beta2<1 and 0<eps and 0<=decay and lr*decay<=1 and clip>=0):raise ValueError('invalid optimizer settings')
class AdamW:
    """Persistent device-local FP32 optimizer. Decoupled decay applies to all weights."""
    def __init__(self,model,lr=.001,beta1=.9,beta2=.999,eps=1e-8,decay=0.,clip=1.):
        _uopt(model,lr,beta1,beta2,eps,decay,clip);self.model=model;self.lr=lr;self.beta1=beta1;self.beta2=beta2;self.eps=eps;self.decay=decay;self.clip=clip
        self.m=_zero_storage(model.nparams,model.device); self.v=_zero_storage(model.nparams,model.device); self.steps=0
    def config(self):return {k:getattr(self,k) for k in ('lr','beta1','beta2','eps','decay','clip')}
    def _checked_storage(self,g=None):
        m=self.model;n=m.nparams;gpu=m.device!='cpu'
        blocks=(m._p,self.m,self.v) if g is None else (m._p,self.m,self.v,g)
        if gpu:
            if any(not isinstance(b,_cuda.DeviceBuffer) or b.device!=m.device or len(b)!=n for b in blocks):
                raise ValueError('optimizer weights, moments and gradient must be matching FP32 buffers on the model CUDA device')
            addresses=[b.ptr for b in blocks]
        else:
            if any(not isinstance(b,array) or b.typecode!='f' or b.itemsize!=4 or len(b)!=n for b in blocks):
                raise ValueError('optimizer weights, moments and gradient must be matching FP32 arrays')
            addresses=[ptr(b) for b in blocks]
        if not all(addresses) or len(set(addresses))!=len(addresses):raise ValueError('optimizer storage must not alias')
        if type(self.steps) is not int or not 0<=self.steps<2**63:raise ValueError('invalid optimizer step count')
    def step(self,g):
        if g is None:raise ValueError('gradient required')
        m=self.model;gpu=m.device!='cpu';n=m.nparams;self._checked_storage(g)
        if self.steps==2**63-1:raise ValueError('optimizer step limit reached')
        _uopt(m,**self.config())
        if gpu:
            l=_gpu_ops(m.device);ss_out=C.c_double();_cuda.check(l.spcuda_sumsq(n,g.ptr,C.byref(ss_out)));ss=ss_out.value
        else:
            l=_ops();ss=l.sp_sumsq(n,ptr(g))
        if not math.isfinite(ss):raise FloatingPointError('nonfinite gradient')
        gs=min(1.,self.clip/(math.sqrt(ss)+1e-12)) if self.clip else 1.
        if math.sqrt(ss)*gs>math.sqrt(3.4028234663852886e38):raise FloatingPointError('squared FP32 moment would overflow; enable gradient clipping')
        if gpu:
            _cuda.check(l.spcuda_adamw(n,m._p.ptr,g.ptr,self.m.ptr,self.v.ptr,self.lr,self.beta1,self.beta2,self.eps,self.decay,self.steps+1,gs))
            _cuda.synchronize(m.device)
        elif l.sp_adamw(n,ptr(m._p),ptr(g),ptr(self.m),ptr(self.v),self.lr,self.beta1,self.beta2,self.eps,self.decay,self.steps+1,gs):raise ValueError('optimizer rejected arguments')
        self.steps+=1;m._version+=1
class Swift:
    """Existing learned FP32 Channel architecture, not a Transformer.
    Swift() initializes a deterministic fresh model (stdlib RNG, not NumPy PCG64).
    Use load_npz to compare exactly the same reference tensors.
    """
    def __init__(self,d=64,h=229,k=16,capacity=256,seed=24,*,device='cpu'):
        self._setup(d,h,k,capacity,device);r=random.Random(seed);rk=random.Random(seed+765);rc=random.Random(seed+1801)
        here={}
        def gauss(name,s,rng=r):return array('f',(rng.gauss(0,s) for _ in range(math.prod(self.shapes[name]))))
        for key,shape in self.shapes.items():
            n=math.prod(shape)
            if key in ('m1','m2','flux','mixb','channelb'):a=array('f',[dict(m1=.56,m2=.34,flux=.25,mixb=-1.4,channelb=-3.)[key]])*n
            elif key in ('B0','B1'):
                a=zero(n);lo,hi=(1.25,24) if key=='B0' else (2,96)
                for i in range(d):
                    tau=lo*(hi/lo)**(i/max(1,d-1));v=-math.expm1(-1/tau);a[i]=math.log(v/(1-v))
            elif key=='queryW':
                delta=gauss(key,.12/math.sqrt(d),rk);a=array('f',(x+y for x,y in zip(here['keyW'],delta)))
            elif key in ('E','G0','G1','O0','O1','F','P','W','keyW','mixW','channelW'):
                scale={'E':.32,'G0':.85/math.sqrt(d),'G1':.85/math.sqrt(d),'O0':1.3/math.sqrt(d),'O1':1.3/math.sqrt(d),'F':1.2/math.sqrt(d),'P':.8/math.sqrt(h),'W':1/math.sqrt(d),'keyW':1.1/math.sqrt(d),'mixW':.25/math.sqrt(d),'channelW':.08/math.sqrt(d)}[key]
                a=gauss(key,scale,rk if key in ('keyW','mixW') else rc if key=='channelW' else r)
            else:a=zero(n)
            here[key]=a;self._p.extend(a)
        if self.device!='cpu':self._p=_to_storage(self._p,self.device)
    @property
    def device(self): return self._device
    def _setup(self,d,h,k,cap,device='cpu'):
        validate_geometry(d,h,k,cap);self._device=_cuda.normalize_device(device)
        if self.device!='cpu':_cuda.activate(self.device)
        self.d=d;self.h=h;self.k=k;self.capacity=cap;self._version=0
        self.shapes=shapes(d,h,k,cap);self.nparams=sum(math.prod(x) for x in self.shapes.values());self._p=array('f')
    @classmethod
    def _blank(cls,d,h,k,cap,device='cpu'):
        o=cls.__new__(cls);o._setup(d,h,k,cap,device);return o
    @classmethod
    def load_npz(cls,path,*,d=64,h=229,k=16,capacity=256,device='cpu'):
        o=cls._blank(d,h,k,capacity,device);o._p=_to_storage(read_npz(path,o.shapes),o.device);return o
    def to(self,device):
        """Explicit independent weight copy; move optimizer by save/restore, not model.to()."""
        o=self._blank(self.d,self.h,self.k,self.capacity,device)
        o._p=self._p.clone() if o.device==self.device and self.device!='cpu' else _to_storage(_download(self._p),o.device)
        return o
    def weights_to_host(self):
        """Independent flat host FP32 copy, including explicit device-to-host transfer for CUDA."""
        return _download(self._p)
    def parameters(self):
        """CPU-only writable zero-copy per-tensor views; end streams before manual edits."""
        if self.device!='cpu':raise ValueError('writable views require CPU; call weights_to_host() for a snapshot or to("cpu") for an independent CPU model')
        views={};i=0
        for name,shape in self.shapes.items():
            n=math.prod(shape);views[name]=memoryview(self._p)[i:i+n];i+=n
        return views
    def save(self,path,optimizer=None):
        if optimizer is not None and (not isinstance(optimizer,AdamW) or optimizer.model is not self):raise ValueError('wrong optimizer')
        if optimizer is not None:optimizer._checked_storage();_uopt(self,**optimizer.config())
        meta=None if optimizer is None else dict(steps=optimizer.steps,**optimizer.config())
        write_ck(path,{'geometry':[self.d,self.h,self.k,self.capacity],'optimizer':meta},[_download(self._p)]+([_download(optimizer.m),_download(optimizer.v)] if optimizer is not None else []))
    @classmethod
    def restore(cls,path,*,device='cpu'):
        """Return (model, optimizer or None) from SwiftPy's own data-only versioned format."""
        hdr,blocks=read_ck(path);o=cls._blank(*hdr['geometry'],device=device);o._p=_to_storage(blocks[0],o.device);opt=None
        if len(blocks)==3:
            v=hdr['optimizer'].copy();steps=v.pop('steps')
            if type(steps) is not int or not 0<=steps<2**63 or min(blocks[2])<0:raise ValueError('invalid optimizer state')
            opt=AdamW(o,**v);opt.m,opt.v=(_to_storage(a,o.device) for a in blocks[1:]);opt.steps=steps
        return o,opt
    def loss_and_grads(self,x,y,mask=None,*,batch=1):
        x=_raw(x);y=_raw(y)
        if type(batch) is not int or not 1<=batch<=256 or not x or len(x)!=len(y) or len(x)%batch:raise ValueError('x/y lengths must match [B,T] with 1..256 rows')
        T=len(x)//batch
        if T>65536 or len(x)*(self.d*30+self.h*2+self.capacity*2+512)*4>384*1024**2:raise ValueError('batch exceeds safe workspace limit')
        mask=b'\1'*len(x) if mask is None else _raw(mask)
        if len(mask)!=len(x) or not mask.count(1) or mask.count(0)+mask.count(1)!=len(mask):raise ValueError('mask must contain only 0/1 with at least one target')
        grad=_zero_storage(self.nparams,self.device);loss=C.c_double()
        if self.device=='cpu':
            rc=_ops().sp_model_train(self.d,self.h,self.k,self.capacity,batch,T,ptr(self._p),x,y,mask,ptr(grad),C.byref(loss))
            if rc:raise RuntimeError(f'native training error {rc}')
        else:
            l=_gpu_ops(self.device)
            _model_check(l.spcuda_model_train(self.d,self.h,self.k,self.capacity,batch,T,self._p.ptr,x,y,mask,grad.ptr,C.byref(loss)),'training')
        if not math.isfinite(loss.value):raise FloatingPointError('nonfinite loss')
        return loss.value,grad
    def train_step(self,x,y,mask,optimizer,*,batch=1):
        if not isinstance(optimizer,AdamW) or optimizer.model is not self:raise ValueError('optimizer must belong to this Swift model')
        loss,g=self.loss_and_grads(x,y,mask,batch=batch);optimizer.step(g);return loss
    def stream(self):return Stream(self)
    def forward(self,raw):
        with self.stream() as stream:return stream.push(raw,all=True)
    def generate_bytes(self,raw,limit=72,*,stop=10):
        raw=_raw(raw)
        if not raw or len(raw)>2**24 or type(limit)is not int or not 0<=limit<=65536 or type(stop)is not int or not -1<=stop<=255:raise ValueError('invalid generation request')
        out=C.create_string_buffer(max(limit,1));written=C.c_size_t()
        if self.device=='cpu':
            rc=infer(self.d,self.h).sp_generate(ptr(self._p),raw,len(raw),out,limit,stop,C.byref(written))
            if rc<0:raise RuntimeError('native generation failed')
            stopped=bool(rc)
        else:
            flag=C.c_int();l=_gpu_ops(self.device)
            _model_check(l.spcuda_model_generate(self.d,self.h,self._p.ptr,raw,len(raw),out,limit,stop,C.byref(written),C.byref(flag)),'generation')
            stopped=bool(flag.value)
        if written.value>limit:raise RuntimeError('native generation returned invalid length')
        return out.raw[:written.value],stopped
    def chat(self,prompt,limit=72):
        if not isinstance(prompt,str):raise TypeError('expected str')
        return self.generate_bytes(b'U:'+prompt.encode('utf-8')+b'\nA:',limit)[0].decode('utf-8','replace')
class Stream:
    def __init__(self,model):
        self.model=model;self.version=model._version;self.state=None;self.native=None;self._closed=False;self._lock=threading.RLock()
        if model.device=='cpu':
            self.native=infer(model.d,model.h);self.state=C.create_string_buffer(self.native.sp_state_size())
        else:
            self.native=_gpu_ops(model.device);state=C.c_void_p()
            _model_check(self.native.spcuda_model_state_create(model.d,model.h,C.byref(state)),'stream allocation')
            self.state=state
    def close(self):
        with self._lock:
            if self._closed:return
            if self.state is not None and self.model.device!='cpu':
                _cuda.activate(self.model.device);_cuda.check(self.native.spcuda_model_state_free(self.state))
            self.state=None;self._closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
    def push(self,raw,*,all=False):
        with self._lock:return self._push(raw,all)
    def _push(self,raw,all):
        if self._closed:raise ValueError('stream is closed')
        if self.model._version!=self.version:raise ValueError('weights changed: create a fresh stream')
        raw=_raw(raw)
        if not raw or len(raw)>(65536 if all else 2**24):raise ValueError('invalid stream size')
        out=zero(256*(len(raw) if all else 1))
        m=self.model
        if m.device=='cpu':
            if self.native.sp_stream(ptr(m._p),self.state,raw,len(raw),ptr(out),int(all)):raise RuntimeError('native stream failed')
        else:
            _cuda.activate(m.device)
            _model_check(self.native.spcuda_model_stream(m.d,m.h,m._p.ptr,self.state,raw,len(raw),ptr(out),int(all)),'streaming')
        return out
