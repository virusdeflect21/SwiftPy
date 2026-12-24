"""Actual public API: synthetic checkpoint import, train, resume, streaming, and guards."""
import unittest,tempfile,sys,math,contextlib,struct,zipfile
from pathlib import Path
from array import array
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from swiftpy import Swift,AdamW
BASE=Path(__file__).resolve().parents[1]
class EndToEnd(unittest.TestCase):
 def test_restore_train_and_stream(self):
  for sz in ('99k','1m'):
   d,h={'99k':(64,229),'1m':(240,835)}[sz];m=Swift(d=d,h=h,seed=367);opt=AdamW(m,lr=.00015)
   x=b'aaBBccdd';y=b'aBBccddx';mask=b'\1\0\1\1'*2
   s=m.stream();first=s.push(x[:3],all=True);second=s.push(x[3:],all=True);self.assertEqual(first+second,m.forward(x))
   out,done=m.generate_bytes(b'U:hello\nA:',20);self.assertIsInstance(out,bytes); self.assertIsInstance(done,bool)
   loss=m.train_step(x,y,mask,opt,batch=2);self.assertTrue(math.isfinite(loss))
   with self.assertRaises(ValueError):s.push(b'a')
   with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'checkpoint.swf';m.save(f,opt);n,no=Swift.restore(f)
    self.assertEqual(no.steps,1);self.assertEqual(m._p,n._p)
    self.assertEqual(m.train_step(y,x,mask,opt,batch=2),n.train_step(y,x,mask,no,batch=2))
    self.assertEqual(m._p,n._p);self.assertEqual(opt.m,no.m);self.assertEqual(opt.v,no.v)
    with open(f,'ab') as ff:ff.write(b'!')
    with self.assertRaises(ValueError):Swift.restore(f)
 def test_guards(self):
  m=Swift(seed=367)
  for x,y,mask,b in [(b'',b'',None,1),(b'ak',b'a',None,1),(b'abc',b'def',b'\x02\0\0',1),(b'ab',b'ab',b'\0\0',1),(b'ab',b'ab',None,3)]:
   with self.assertRaises(ValueError):m.loss_and_grads(x,y,mask,batch=b)
  with self.assertRaises(ValueError):m.generate_bytes(b'')
  with self.assertRaises(ValueError):m.generate_bytes(b'x',-1)
  with self.assertRaises(ValueError):Swift(d=1024,h=1000000)
  o=AdamW(m,clip=0);g=array('f',[0])*m.nparams;g[1]=1e30;before=m._p[:]
  with self.assertRaises(FloatingPointError):o.step(g)
  self.assertEqual(m._p,before);self.assertEqual(o.steps,0)
 def test_data_only_npz_import(self):
  from swiftpy._weights import little
  m=Swift(seed=118)
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'generated.npz'
   with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name,view in m.parameters().items():
     hdr=repr(dict(descr='<f4',fortran_order=False,shape=m.shapes[name])).encode('ascii')
     hdr+=b' '*((-(10+len(hdr)+1))%16)+b'\n'
     z.writestr('p/'+name+'.npy', b'\x93NUMPY\x01\x00'+struct.pack('<H',len(hdr))+hdr+little(array('f',view)))
   n=Swift.load_npz(f);self.assertEqual(n._p,m._p);self.assertEqual(n.forward(b'abc'),m.forward(b'abc'))
 def test_random_training(self):
  a=Swift(seed=45);b=Swift(seed=45);self.assertEqual(a._p,b._p)
  rows=[b'U:hi\nA:hello\n',b'U:yo\nA:hello\n'];x=b''.join(r[:-1] for r in rows);y=b''.join(r[1:] for r in rows);mask=b''.join(b'\0'*6+b'\1'*6 for _ in rows)
  o=AdamW(a,lr=.004);losses=[a.train_step(x,y,mask,o,batch=2) for _ in range(15)]
  self.assertLess(losses[-1],losses[0]/2)
 def test_large_chunk(self):
  for size in ('99k','1m'):
   d,h={'99k':(64,229),'1m':(240,835)}[size];m=Swift(d=d,h=h,seed=367);s=m.stream();b=bytes(range(245))+b'Hello'*8
   # Oracle: all positions through one-byte hot path. Exercise wrap+continuation.
   s1=m.stream();r1=s1.push(b,all=True);got=s.push(b)
   self.assertLess(max(abs(x-y) for x,y in zip(r1[-256:],got)),5e-4)
   extra=bytes(range(73));r1=s1.push(extra,all=True);got=s.push(extra)
   self.assertLess(max(abs(x-y) for x,y in zip(r1[-256:],got)),5e-4)
if __name__=='__main__':
 unittest.main()
