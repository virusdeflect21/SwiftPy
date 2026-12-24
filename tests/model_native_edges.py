"""CPU backend checks independent of both NumPy and legacy model code."""
from array import array
import ctypes as C
import math,random,sys
from pathlib import Path

def main(lib):
 so=C.CDLL(str(Path(lib).resolve()));fn=so.sp_model_train
 fn.argtypes=[C.c_int]*6+[C.c_void_p]*6;fn.restype=C.c_int
 d,h,k,L,B,T=7,12,3,4,2,10
 sizes=[256*d,d,d,d,3*d*d,3*d,d*d,3*d*d,3*d,d*d,d*h,h,h*d,d*256,256,d*k,d*k,k,k,d,1,L,1,d*16,16]
 r=random.Random(7722)
 w=array('f',[r.uniform(-.3,.3) for _ in range(sum(sizes))])
 x=bytearray([97,98,65,97,99,121,50,51,1,5]*2)
 y=bytearray([65,97,97,98,97,23,4,2,60,5]*2)
 mask=bytearray([0,1,0,1,1,1,0,0,0,0]*2)
 def invoke(w,x,y,mask):
  oo=array('f',[0])*len(w);loss=C.c_double();ptr=lambda a: a.buffer_info()[0]
  bp=lambda b: C.addressof((C.c_ubyte*len(b)).from_buffer(b))
  rc=fn(d,h,k,L,B,T,ptr(w),bp(x),bp(y),bp(mask),ptr(oo),C.byref(loss))
  return rc,loss.value,oo
 code,loss,grad=invoke(w,x,y,mask);assert not code and math.isfinite(loss) and all(map(math.isfinite,grad))
 # The last four bytes of each segment are strictly beyond every scored position.
 xx=x.copy();yy=y.copy()
 for i in range(B*T):
  if i%T>=6:xx[i]^=255
  if not mask[i]:yy[i]^=255
 code,ll,gg=invoke(w,xx,yy,mask)
 assert code==0 and ll==loss and gg==grad,'future inputs/unscored targets changed training objective'
 code,*_=invoke(w,x,y,bytearray(B*T));assert code!=0
 invalid=mask.copy();invalid[0]=2;assert invoke(w,x,y,invalid)[0]!=0
 # Central finite differences at most sensitive position of each of the 25 tensors.
 # The checked low-rank dimensions deliberately differ from both distributed checkpoints.
 off=0;max_abs=0;nontrivial=0
 for n in sizes:
  ii=max(range(off,off+n),key=lambda j:abs(grad[j]));off+=n;old=w[ii];eps=.0008
  w[ii]=old+eps;hi=invoke(w,x,y,mask)[1];wp=w[ii]
  w[ii]=old-eps;lo=invoke(w,x,y,mask)[1];wm=w[ii]
  w[ii]=old;gfd=(hi-lo)/(wp-wm);err=abs(gfd-grad[ii]);max_abs=max(max_abs,err)
  nontrivial+=abs(grad[ii])>.0001
  assert err < .00035+.008*abs(grad[ii]),(ii,grad[ii],gfd)
 w=array('f',(pi-.01*gi for pi,gi in zip(w,grad)));code,new,_=invoke(w,x,y,mask)
 assert not code and new<loss
 print('PASS exact future/mask invariance, invalid mask rejection, all 25 tensor finite differences, SGD descent.')
 print('Sensitive coordinates above 1e-4:',nontrivial,'max finite-difference abs error:',max_abs,'loss',loss,'->',new)
if __name__=='__main__':main(sys.argv[1])
