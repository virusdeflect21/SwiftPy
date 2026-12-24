"""Optional comparison using only generated fixture data and the included reference implementation."""
import argparse,ctypes as C,json,sys
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--lib',type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[1]
 src=root/'reference_qa'/'legacy';sys.path[:0]=[str(src/'candidate'),str(src/'reference'),str(src)];from remap_model import Channel as SwiftChannel
 so=C.CDLL(str(a.lib.resolve()));fun=so.sp_model_train
 fun.argtypes=[C.c_int]*6+[C.c_void_p]*6;fun.restype=C.c_int
 ptr=lambda a:C.c_void_p(a.ctypes.data)
 data=[]
 def case(d,h,k,cap,B,T,pos):
  model=SwiftChannel(seed=228,d=d,h=h,key_dim=k,capacity=cap,dtype=np.float32,backend='native')
  weights=np.concatenate([v.reshape(-1) for v in model.params.values()])
  rg=np.random.default_rng(229);x=rg.integers(0,256,(B,T),dtype=np.uint8);y=rg.integers(0,256,(B,T),dtype=np.uint8)
  # Ensure repeated bytes, nontrivial pointer responsibilities and distinct sequences.
  x[:,::3]=65;y[:,1::3]=97;y[:,::4]=65
  mask=np.zeros_like(x);mask.reshape(-1)[np.asarray(pos,dtype=int)]=1
  result=np.empty_like(weights);loss=np.empty(1,dtype=np.float64)
  args=(d,h,k,cap,B,T,ptr(weights),ptr(x),ptr(y),ptr(mask),ptr(result),ptr(loss))
  assert not fun(*args),'native training rejected valid input'
  ref,gg=model.loss_and_grads(x,y,mask)
  gr=np.concatenate([gg[n].reshape(-1) for n in model.params])
  diff=np.abs(result-gr); norm2=float(np.linalg.norm(diff)/(np.linalg.norm(gr)+1e-12))
  ix=0; worst={}; 
  for n,v in model.params.items():
   worst[n]=float(diff[ix:ix+v.size].max());ix+=v.size
  assert np.all(np.isfinite(result)) and abs(float(loss[0])-ref)<.0001 and np.allclose(result,gr,rtol=2e-3,atol=1e-4), (ref,loss,worst,norm2)
  item=dict(shape=[d,h,k,cap,B,T],scored=len(pos),parameters=len(gr),abs_loss_error=abs(float(loss[0])-ref),max_abs_grad_error=float(diff.max()),global_relative_l2_grad_error=norm2)
  # Optimizer step on copied identical parameters, then reevaluate both next losses.
  for n,v in model.params.items():v-=np.float32(.001)*gg[n]
  weights-=np.float32(.001)*result
  assert not fun(*args)
  post,_=model.loss_and_grads(x,y,mask)
  assert abs(float(loss[0])-post)<.0001
  item['post_sgd_abs_loss_error']=abs(float(loss[0])-post)
  data.append(item)
 case(5,7,3,4,2,8,[0,1,3,5,7,8,11,15]);case(1,2,1,1,1,1,[0]);case(64,229,16,256,2,16,[3,9,15,19,25,31]);case(240,835,16,256,1,17,[4,10,16])
 print(json.dumps({'reference':'original Channel FP32 loss and every weight gradient, matched SGD update','cases':data},indent=2))
if __name__=='__main__':main()
