"""Strict, data-only model exchange; no NumPy, pickle, or executable checkpoint fields."""
import ast, io, math, struct, sys, zipfile, json, os, tempfile
from pathlib import Path
from array import array
from contextlib import contextmanager

def shapes(d,h,k,c):
    return dict([('E',(256,d)),('m1',(d,)),('m2',(d,)),('flux',(d,))]+[(n,s) for i in range(2) for n,s in [(f'G{i}',(d,3*d)),(f'B{i}',(3*d,)),(f'O{i}',(d,d))]]+[('F',(d,h)),('fb',(h,)),('P',(h,d)),('W',(d,256)),('b',(256,)),('keyW',(d,k)),('queryW',(d,k)),('keyb',(k,)),('queryb',(k,)),('mixW',(d,1)),('mixb',(1,)),('lag',(c,)),('temperature',(1,)),('channelW',(d,16)),('channelb',(16,))])

def floats(raw):
    a=array('f');a.frombytes(raw)
    if a.itemsize!=4: raise RuntimeError('SwiftPy requires IEEE FP32')
    if sys.byteorder!='little':a.byteswap()
    if not all(map(math.isfinite,a)):raise ValueError('non-finite parameter')
    return a

def little(a):
    if sys.byteorder=='little':return a.tobytes()
    b=a[:];b.byteswap();return b.tobytes()

def read_npz(path,sh):
    with zipfile.ZipFile(path) as z:
        if len(z.infolist())>128 or len({v.filename for v in z.infolist()})!=len(z.infolist()):raise ValueError('ambiguous parameter archive')
        pre='p/' if 'p/E.npy' in z.namelist() else ''; out=array('f')
        for name,shape in sh.items():
            entry=z.getinfo(pre+name+'.npy'); n=4*math.prod(shape)
            if not n+10<=entry.file_size<=n+4108:raise ValueError('invalid tensor length for '+name)
            with z.open(entry) as f:
                if f.read(6)!=b'\x93NUMPY':raise ValueError('invalid .npy magic')
                version=f.read(2)
                if version not in (b'\1\0',b'\2\0',b'\3\0'):raise ValueError('invalid .npy version')
                hs=int.from_bytes(f.read(2 if version==b'\1\0' else 4),'little')
                if not 0<hs<=4096:raise ValueError('invalid header size')
                hdr=ast.literal_eval(f.read(hs).decode('ascii'))
                if hdr!={'descr':'<f4','fortran_order':False,'shape':shape}:raise ValueError('incorrect tensor type/shape for '+name)
                raw=f.read(n+1)
                if len(raw)!=n:raise ValueError('incorrect tensor payload')
                out.extend(floats(raw))
        return out

@contextmanager
def atomic(path):
    p=Path(path)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.'+p.name+'.',delete=False) as f:
        name=f.name
        try:
            yield f; f.flush();os.fsync(f.fileno());f.close();os.replace(name,p)
        finally:
            if os.path.exists(name):os.unlink(name)
MAGIC=b'SWIFTPY1'
def write_ck(path,header,blocks):
    h=json.dumps(header,allow_nan=False,separators=(',',':')).encode()
    with atomic(path) as f:
        f.write(MAGIC+struct.pack('<I',len(h))+h)
        for a in blocks:f.write(little(a))
def read_ck(path):
    with open(path,'rb') as f:
        if f.read(8)!=MAGIC:raise ValueError('not a SwiftPy checkpoint')
        n=struct.unpack('<I',f.read(4))[0]
        if not 0<n<=8192:raise ValueError('invalid metadata size')
        h=json.loads(f.read(n));d,hid,k,c=h['geometry'];validate_geometry(d,hid,k,c)
        count=sum(math.prod(s) for s in shapes(d,hid,k,c).values())
        with_adam=h.get('optimizer') is not None
        size=4*count
        if os.fstat(f.fileno()).st_size-f.tell()!=size*(3 if with_adam else 1):raise ValueError('wrong checkpoint length')
        return h,[floats(f.read(size)) for _ in range(3 if with_adam else 1)]
def validate_geometry(d,h,k,c):
    if any(type(x) is not int for x in (d,h,k,c)) or (d,h,k,c) not in ((64,229,16,256),(240,835,16,256)):
        raise ValueError('supported Swift Channel geometries: (64,229,16,256), (240,835,16,256)')
