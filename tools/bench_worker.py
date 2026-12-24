"""One isolated warmed process: no compilation or disk access inside measurements."""
import sys,os,statistics,time,resource,json,gc
from _common import *
backend,size,which=sys.argv[1:4];B,T=map(int,sys.argv[4:6]);d,h=DIMS[size]
x,y,mask=batch_bytes(B,T)
if backend=='swiftpy':
    from swiftpy import Swift,AdamW
    m,_=Swift.restore(path(size))
    if which=='train':
        opt=AdamW(m,lr=.00015)
        def run():return m.train_step(x,y,mask,opt,batch=B)
    elif which=='decode':
        def run():return m.generate_bytes(b'U:What is your name?\nA:',limit=32,stop=-1)[0]
    else:
        def run():return m.stream().push(x[:T])[:5].tobytes()
else:
    import numpy as np
    m=load_ref(size)
    xx=np.frombuffer(x,'u1').reshape(B,T);yy=np.frombuffer(y,'u1').reshape(B,T);mk=np.frombuffer(mask,'?').reshape(B,T)
    if which=='train':
        from cbltrain.trainer import Trainer,TrainConfig
        class Source:
            identity='fixed-shared-bench'
            def batch(self,*a):return xx,yy,mk
        tr=Trainer(m,Source(),TrainConfig(batch_size=B,seq_len=T,lr=.00015))
        def run():return tr.train_step()['loss']
    elif which=='decode':
        def run():
            z,s=m.forward_chunk(m.stream_init(),np.frombuffer(b'U:What is your name?\nA:','u1'),True);out=bytearray()
            for _ in range(32):
                n=int(np.argmax(z));out.append(n);z,s=m.step(s,n)
            return bytes(out)
    else:
        def run():return m.forward_chunk(m.stream_init(),xx[0],True)[0][:5].tobytes()
gc.collect();times=[];nc=8
for j in range(3+nc):
    st=time.perf_counter_ns();out=run();et=time.perf_counter_ns()
    if j>=3:times.append((et-st)/1e6)
rss={a.split(':')[0]:int(a.split()[1]) for a in open('/proc/self/status') if a.startswith(('VmRSS:','VmHWM:'))}
print(json.dumps({'rss_kib_after':rss['VmRSS'],'vmhwm_kib_after':rss['VmHWM'],'backend':backend,'size':size,'case':which,'batch':B,'time_bytes':T,'targets':sum(mask),'ms':times,'median_ms':statistics.median(times),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'last':out.hex() if isinstance(out,bytes) else out,'numpy_loaded': 'numpy' in sys.modules}))
