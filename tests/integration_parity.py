"""Development-only: real SwiftPy training/checkpoint/inference against prior optimized FP32 implementation."""
import sys,json,math
from pathlib import Path
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'tools'));from _common import *
import numpy as np
from swiftpy import Swift,AdamW
def verify(size):
 m=fixture(size);n=load_ref(size,m._p)
 from cbltrain.trainer import Trainer,TrainConfig
 x,y,mask=batch_bytes(2,32)
 class Source:
  identity='test-fixture'
  def batch(self,*args):return X,Y,M
 X=np.frombuffer(x,'u1').reshape(2,32);Y=np.frombuffer(y,'u1').reshape(2,32);M=np.frombuffer(mask,'?').reshape(2,32)
 a=AdamW(m,lr=.00015);b=Trainer(n,Source(),TrainConfig(batch_size=2,seq_len=32,lr=.00015))
 maxloss=maxgrad=maxp=0.;out=[]
 for prompt in ('hello','9+10','how are you','Please name yourself.','What is the color of snow?','a'*300):
  bb=b'U:'+prompt.encode()+b'\nA:';r1=m.generate_bytes(bb,32);r2=n.generate_bytes(bb,32)
  assert r1==r2,(r1,r2);out.append({'prompt':prompt if len(prompt)<120 else '[300 a characters]','answer':r1[0].decode(errors='replace')})
 _,gg=m.loss_and_grads(x,y,mask,batch=2);_,ng=n.loss_and_grads(X,Y,M);maxgrad=float(abs(np.frombuffer(gg,'f4')-np.concatenate([ng[k].ravel() for k in n.params])).max())
 for cycle in range(4):
  l=m.train_step(x,y,mask,a,batch=2);nr=b.train_step();maxloss=max(maxloss,abs(l-nr['loss']))
 maxp=float(abs(np.frombuffer(m._p,'f4')-np.concatenate([p.ravel() for p in n.params.values()])).max())
 assert maxgrad<1e-4 and maxloss<3e-4 and maxp<2e-4,(size,maxgrad,maxloss,maxp)
 return dict(size=size,nparams=m.nparams,four_adam_steps_abs_loss_error=maxloss,all_parameter_max_abs_error=maxp,all_gradient_max_abs_error=maxgrad,identical_greedy=out)
print(json.dumps([verify(k) for k in ('99k','1m')],indent=2))
