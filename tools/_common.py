import sys,os,random
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
DIMS={'99k':(64,229),'1m':(240,835)}
def fixture(size):
    from swiftpy import Swift
    d,h=DIMS[size]
    return Swift(d=d,h=h,seed=367)

def path(size):
    return Path(os.environ['SWIFTPY_BENCH_FIXTURES'])/('swift-'+size+'.spw')

def load_ref(size, flat=None):
    import numpy as np
    import struct,json
    # Each process loads exactly the same weights without loading the new model.
    d,h=DIMS[size]
    root=base/'reference_qa'/'legacy';sys.path[:0]=[str(root/'candidate'),str(root/'reference'),str(root)]
    from remap_model import Channel
    m=Channel(d=d,h=h,backend='native')
    if flat is None:
        with path(size).open('rb') as fh:
            assert fh.read(8)==b'SWIFTPY1';n=struct.unpack('<I',fh.read(4))[0];hdr=json.loads(fh.read(n));assert hdr['optimizer'] is None;flat=np.fromfile(fh,np.dtype('<f4'))
    else:flat=np.frombuffer(flat,dtype='f4')
    ix=0
    for v in m.params.values():
        n=v.size;v[:]=flat[ix:ix+n].reshape(v.shape);ix+=n
    assert ix==len(flat)
    return m
def batch_bytes(B,T):
    # Deterministic fixture with repeated values and changing target/mask positions.
    r=random.Random(6771);x=bytearray(r.randrange(256) for _ in range(B*T))
    y=bytearray(r.randrange(256) for _ in x);mask=bytearray(len(x))
    for row in range(B):
        for t in range(T):
            i=row*T+t
            if t%7==1:x[i]=65+row%10
            if t%5==0:y[i]=x[row*T+max(0,t-4)]
            if t%5==0 or t==T-1:mask[i]=1
    return bytes(x),bytes(y),bytes(mask)
