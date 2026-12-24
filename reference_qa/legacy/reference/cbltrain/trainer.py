"""NumPy CPU reference trainer. A byte is one target and all reported losses use nats.

The data source is either stateless apart from the explicitly passed Generator or
has JSON-serializable get_state()/set_state(). loss_and_grads must be deterministic
and return a mean over valid targets, without mutating model/data/global RNG state.
Training checkpoints are local, versioned uncompressed NPZ (never pickle)."""
from __future__ import annotations

import copy
import io
import json
import math
import os
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 4                  # examples per microbatch, not effective batch
    seq_len: int = 32                    # raw input bytes per example
    accum_steps: int = 1
    seed: int = 1                        # controls data sampling, not model initialization
    optimizer: str = "adamw"             # adamw or vanilla sgd (decoupled weight decay)
    lr: float = 1e-3
    weight_decay: float = 0.0            # applies to all parameters
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    clip_norm: float = 1.0               # 0 to disable global L2 clipping
    schedule: str = "constant"           # constant or cosine
    warmup_steps: int = 0
    decay_steps: int = 1000              # post-warmup; cosine stays at floor thereafter
    min_lr_ratio: float = 0.1
    device: str = "cpu"
    precision: str = "native"            # only native float32/64 NumPy; NO fake AMP

    def __post_init__(self):
        for name, lower in (("batch_size",1),("seq_len",1),("accum_steps",1),("seed",0),
                            ("warmup_steps",0),("decay_steps",1)):
            v = getattr(self, name)
            if type(v) is not int or v < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        for name in ("lr","weight_decay","beta1","beta2","eps","clip_norm","min_lr_ratio"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number")
        if self.optimizer not in {"adamw","sgd"} or self.schedule not in {"constant","cosine"}:
            raise ValueError("unsupported optimizer or schedule")
        if not (self.lr > 0 and self.eps > 0 and self.weight_decay >= 0 and self.clip_norm >= 0
                and 0 <= self.beta1 < 1 and 0 <= self.beta2 < 1 and 0 <= self.min_lr_ratio <= 1):
            raise ValueError("invalid optimizer hyperparameters")
        if self.lr * self.weight_decay > 1:
            raise ValueError("lr*weight_decay must not exceed 1")
        if self.device != "cpu" or self.precision != "native":
            raise ValueError("only native float32/float64 NumPy CPU training is implemented; no AMP/DDP")

    def lr_at(self, step: int) -> float:
        """One-based optimizer step. First post-warmup step sees full learning rate."""
        if step < 1:
            raise ValueError("step starts at 1")
        if step <= self.warmup_steps:
            return self.lr * (step / self.warmup_steps)
        if self.schedule == "constant":
            return self.lr
        q = min(1.0, (step-self.warmup_steps-1)/self.decay_steps)
        return self.lr * (self.min_lr_ratio + (1-self.min_lr_ratio)*(1+math.cos(math.pi*q))/2)


def _json(v):
    return json.dumps(v, sort_keys=True, separators=(",",":"), allow_nan=False)


def _batch(batch, expected=None):
    if not isinstance(batch, (tuple,list)) or len(batch) not in (2,3):
        raise ValueError("source must provide (x,y) or (x,y,mask)")
    x,y = (np.asarray(a) for a in batch[:2])
    if x.dtype != np.uint8 or y.dtype != np.uint8 or x.ndim != 2 or x.shape != y.shape or not x.size:
        raise ValueError("x,y must be nonempty uint8 arrays of equal shape (B,T)")
    if expected is not None and x.shape != expected:
        raise ValueError(f"unexpected batch shape {x.shape}, expected {expected}")
    mask = None if len(batch)==2 or batch[2] is None else np.asarray(batch[2])
    if mask is not None:
        if mask.shape!=x.shape or mask.dtype != bool:
            raise ValueError("mask must be boolean with shape (B,T)")
        n = int(mask.sum())
    else:
        n = x.size
    return x,y,mask,n


class Trainer:
    def __init__(self, model, source, config: TrainConfig | None = None):
        self.model, self.source, self.config = model, source, config or TrainConfig()
        p = model.params
        if not isinstance(p,dict) or not p or any(not isinstance(k,str) or not k for k in p):
            raise ValueError("model.params must be a nonempty dictionary with string keys")
        for k,v in p.items():
            if not isinstance(v,np.ndarray) or v.dtype not in (np.float32,np.float64) or not v.size or not v.flags.writeable or not np.isfinite(v).all():
                raise ValueError(f"invalid trainable parameter {k}")
        if not isinstance(getattr(source,"identity", None),str) or not source.identity:
            raise ValueError("source.identity must identify the data and split")
        if not callable(getattr(source,"batch",None)):
            raise ValueError("source.batch(rng, batch_size, seq_len) is required")
        if callable(getattr(source,"get_state",None)) != callable(getattr(source,"set_state",None)):
            raise ValueError("stateful data sources need both get_state and set_state")
        self.params = p
        self.rng = np.random.Generator(np.random.PCG64(self.config.seed))
        self.step = self.bytes_seen = self.batches_consumed = 0
        self.m = {k:np.zeros_like(v) for k,v in p.items()} if self.config.optimizer=="adamw" else {}
        self.v = {k:np.zeros_like(v) for k,v in p.items()} if self.config.optimizer=="adamw" else {}

    def _source_state(self):
        return copy.deepcopy(self.source.get_state()) if callable(getattr(self.source,"get_state",None)) else None

    def _restore_source(self, value):
        if callable(getattr(self.source,"set_state",None)):
            self.source.set_state(copy.deepcopy(value))
        elif value is not None:
            raise ValueError("checkpoint expects a stateful source")

    def train_step(self):
        """Run one optimizer step. Accumulation weights means by valid-target count."""
        t0=time.perf_counter()
        c=self.config
        original_rng=copy.deepcopy(self.rng.bit_generator.state)
        original_cursor=self._source_state()
        sums={}
        seen=0
        total_loss=0.
        try:
            for _ in range(c.accum_steps):
                b=self.source.batch(self.rng,c.batch_size,c.seq_len)
                x,y,mask,n=_batch(b,(c.batch_size,c.seq_len))
                if n==0:
                    continue
                loss,g=self.model.loss_and_grads(x,y,mask)
                if not np.isfinite(loss) or not isinstance(g,dict) or g.keys()!=self.params.keys():
                    raise ValueError("nonfinite loss or incomplete gradients")
                for k,p in self.params.items():
                    d=g[k]
                    if not isinstance(d,np.ndarray) or d.shape!=p.shape or d.dtype!=p.dtype:
                        raise ValueError(f"wrong gradient shape or dtype: {k}")
                    if k not in sums:
                        # Native models may return fresh, exclusively owned gradients:
                        # steal their buffers instead of allocating another complete model.
                        sums[k]=d if getattr(self.model,"disposable_grads",False) else d.copy()
                        if c.accum_steps!=1:
                            sums[k]*=n
                    else:
                        if getattr(self.model,"disposable_grads",False):
                            d*=n
                            sums[k]+=d
                        else:
                            sums[k]+=d*n
                seen+=n
                total_loss+=float(loss)*n
                del g, d, b, x, y, mask  # drop previous microbatch before its successor is built
            if seen==0:
                raise ValueError("no valid targets in effective batch")
            if c.accum_steps!=1:
                for d in sums.values():
                    d/=seen
            # Float64 accumulation without materializing a float64 gradient array.
            sqnorm=sum(float(np.einsum('i,i->',d.ravel(),d.ravel(),dtype=np.float64)) for d in sums.values())
            norm=math.sqrt(sqnorm)
            if not math.isfinite(norm) or not math.isfinite(total_loss):
                raise ValueError("nonfinite gradients/loss; step rejected")
            scale=min(1.,c.clip_norm/norm) if c.clip_norm and norm else 1.
            # A finite huge gradient can still overflow a squared FP32 Adam moment.
            if c.optimizer=="adamw":
                for d in sums.values():
                    if norm*scale > math.sqrt(np.finfo(d.dtype).max):
                        raise ValueError("Adam second moment would risk overflow; lower clip_norm")
        except Exception:
            self.rng.bit_generator.state=original_rng
            self._restore_source(original_cursor)
            raise
        step=self.step+1
        lr=c.lr_at(step)
        for k,p in self.params.items():
            d=sums[k]
            if scale<1:
                d*=scale
            if c.weight_decay:
                p*=1-lr*c.weight_decay
            if c.optimizer=='sgd':
                p-=lr*d
            else:
                m,v=self.m[k],self.v[k]
                m*=c.beta1
                m+=(1-c.beta1)*d
                v*=c.beta2
                np.square(d,out=d)
                d*=1-c.beta2
                v+=d
                # Reuse private gradient buffer for denominator and update.
                np.sqrt(v,out=d)
                d/=math.sqrt(1-c.beta2**step)
                d+=c.eps
                np.divide(m,d,out=d)
                d*=lr/(1-c.beta1**step)
                p-=d
        self.step=step
        self.batches_consumed+=c.accum_steps
        self.bytes_seen+=seen
        elapsed=time.perf_counter()-t0
        loss=total_loss/seen
        return dict(step=step,loss=loss,bpb=loss/math.log(2.),lr=lr,grad_norm=norm,
                    clip_scale=scale,bytes=seen,bytes_seen=self.bytes_seen,
                    batches_consumed=self.batches_consumed,elapsed_s=elapsed,bytes_per_s=seen/elapsed)

    def evaluate_fixed(self, batches):
        """Score without consuming training RNG/cursor or computing gradients."""
        count=0
        total=0.
        for batch in batches:
            x,y,mask,n=_batch(batch)
            if not n:
                continue
            a=np.asarray(self.model.forward(x))
            if a.shape!=(*y.shape,256):
                raise ValueError("expected (B,T,256) logits")
            # Bounded temporary row blocks, not a second full logits tensor.
            flat=a.reshape(-1,256)
            targets=y.ravel()
            for i in range(0,len(flat),2048):
                z=flat[i:i+2048]
                labels=targets[i:i+len(z)]
                if mask is not None:
                    valid=mask.ravel()[i:i+len(z)]
                    z,labels=z[valid],labels[valid]
                if len(z):
                    z=z-z.max(axis=1,keepdims=True)
                    nll=np.log(np.exp(z).sum(axis=1))-z[np.arange(len(z)),labels]
                    total+=float(nll.sum(dtype=np.float64))
            count+=n
        if count==0 or not math.isfinite(total):
            raise ValueError("no scored targets or nonfinite evaluation loss")
        loss=total/count
        return dict(loss=loss,bpb=loss/math.log(2.),bytes=count)

    def _spec(self):
        cls=type(self.model)
        return dict(class_name=f"{cls.__module__}.{cls.__qualname__}",
                    identity=getattr(self.model,"identity",None),source=self.source.identity,
                    config=asdict(self.config),names=sorted(self.params))

    def _members(self):
        return {f"{tag}{i}":dic[k] for tag,dic in (("p",self.params),("m",self.m),("v",self.v))
                for i,k in enumerate(sorted(self.params)) if k in dic}

    def save(self, path):
        """Write losslessly to a new local temp file, fsync, then replace atomically."""
        dst=Path(path)
        dst.parent.mkdir(parents=True,exist_ok=True)
        state=dict(format=1,spec=self._spec(),step=self.step,bytes_seen=self.bytes_seen,
                   batches_consumed=self.batches_consumed,rng=self.rng.bit_generator.state,
                   source_state=self._source_state())
        meta=_json(state).encode("utf8")
        if len(meta)>1_000_000:
            raise ValueError("source state metadata too large")
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(mode="wb",prefix=f".{dst.name}.",dir=dst.parent,delete=False) as fp:
                tmp=fp.name
                np.savez(fp,meta=np.frombuffer(meta,dtype=np.uint8),**self._members())
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp,dst)
            tmp=None
        finally:
            if tmp is not None and os.path.exists(tmp):
                os.unlink(tmp)
        return dst

    def load(self,path):
        """Validate format, CRC, file bounds, shapes, dtypes, identity and RNG before commit."""
        members=self._members()
        arrays={}
        try:
            with zipfile.ZipFile(path) as z:
                names=z.namelist()
                required={k+".npy" for k in ("meta",*members)}
                if len(names)!=len(required) or set(names)!=required:
                    raise ValueError("checkpoint members differ")
                for name in names:
                    k=name[:-4]; ent=z.getinfo(name)
                    cap=1_000_000 if k=="meta" else members[k].nbytes
                    if ent.compress_type!=zipfile.ZIP_STORED or not (0<ent.file_size<=cap+1024):
                        raise ValueError("checkpoint member size/compression invalid")
                    # Bounded bytes + header parsed before NumPy allocation (not accepting
                    # malicious shape claims, object arrays or large compressed payloads).
                    f=io.BytesIO(z.read(ent))
                    if np.lib.format.read_magic(f)!=(1,0):
                        raise ValueError("unsupported array header")
                    shape,fortran,dt=np.lib.format.read_array_header_1_0(f,max_header_size=1024)
                    if k=="meta":
                        if len(shape)!=1 or dt!=np.uint8 or not 0<shape[0]<=cap:
                            raise ValueError("invalid metadata envelope")
                    elif shape!=members[k].shape or dt!=members[k].dtype:
                        raise ValueError("checkpoint tensor shape/dtype mismatch")
                    if ent.file_size-f.tell()!=math.prod(shape)*dt.itemsize:
                        raise ValueError("checkpoint payload length mismatch")
                    # Immutable raw bytes are retained only during staged validation.
                    arr=np.frombuffer(f.getbuffer(),dtype=dt,offset=f.tell()).reshape(shape,order="F" if fortran else "C")
                    if k=="meta":
                        state=json.loads(arr.tobytes().decode("utf8"))
                    else:
                        if not np.isfinite(arr).all() or k.startswith("v") and np.any(arr<0):
                            raise ValueError("nonfinite parameters/moments or negative second moment")
                        arrays[k]=arr
            if state.get("format")!=1 or _json(state["spec"])!=_json(self._spec()):
                raise ValueError("checkpoint model, data or configuration mismatch")
            step,n,bc=(state[k] for k in ("step","bytes_seen","batches_consumed"))
            expected_max=bc*self.config.batch_size*self.config.seq_len
            if any(type(x) is not int or x<0 for x in (step,n,bc)) or bc!=step*self.config.accum_steps or not step<=n<=expected_max:
                raise ValueError("invalid checkpoint cursor")
            rng=np.random.Generator(np.random.PCG64())
            rng.bit_generator.state=state["rng"]
            before=self._source_state()
            try:
                self._restore_source(state["source_state"])
            except Exception:
                self._restore_source(before)
                raise
        except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError,EOFError,zipfile.BadZipFile) as e:
            raise ValueError(f"invalid checkpoint: {e}") from e
        for k,target in members.items():
            np.copyto(target,arrays[k])
        self.rng=rng
        self.step,self.bytes_seen,self.batches_consumed=step,n,bc
        return self.step
