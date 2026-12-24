"""Validate ring-wrap, chunk boundaries and continuing prefills against byte-by-byte readout."""
import sys,random
from pathlib import Path
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base))
from swiftpy import Swift
for size in ('99k','1m'):
 d,h={'99k':(64,229),'1m':(240,835)}[size];m=Swift(d=d,h=h,seed=367);r=random.Random(9281);a,b=m.stream(),m.stream();mx=0
 for n in (1,31,256,513,257,201):
  x=bytes(r.randrange(256) for _ in range(n));ref=a.push(x,all=True)[-256:];fast=b.push(x)
  err=max(abs(v-w) for v,w in zip(ref,fast));mx=max(mx,err);assert err<.0005,(size,n,mx)
 print(size,'passed continuing/wrapped long-prefix parity, max absolute log-prob error:',mx)
