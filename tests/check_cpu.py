#!/usr/bin/env python3
"""Dependency-free CPU ABI check. Usage: python tests/check_cpu.py path/to/library.so"""
import ctypes as C, itertools, math, random, sys
lib=C.CDLL(sys.argv[1]);f=C.c_float;p=C.POINTER(f);n=C.c_size_t;i=C.c_int
lib.sp_gemm.argtypes=[i,i,n,n,n,f,p,p,f,p];lib.sp_sgd.argtypes=[n,p,p,f,f,f]
lib.sp_adamw.argtypes=[n,p,p,p,p,f,f,f,f,f,C.c_uint64,f]
lib.sp_sumsq.argtypes=[n,p];lib.sp_sumsq.restype=C.c_double
lib.sp_backend.restype=C.c_char_p
def arr(xs):
    xs=list(xs)
    return (f*len(xs))(*xs)
def test():
    rng=random.Random(248);maxerr=0;cases=0
    for (m,h,k),ta,tb,be in itertools.product([(1,9,5),(8,1,9),(4,7,1),(7,19,23),(6,16,32),(13,17,133),(4,137,15),(9,145,251)],(0,1),(0,1),(0.,-.25,1.)):
        av=arr(rng.uniform(-.75,.75) for _ in range(m*k));bv=arr(rng.uniform(-.5,.5) for _ in range(k*h))
        c=arr(rng.uniform(-1.,1.) for _ in range(m*h));base=list(c)
        if be==0: c=arr([float("nan")]*(m*h))
        al=1. if cases%2 else -.75
        assert lib.sp_gemm(ta,tb,m,h,k,al,av,bv,be,c)==0
        for r in range(m):
            for j in range(h):
                ref=be*base[r*h+j]+al*sum(av[u*m+r if ta else r*k+u]*bv[j*k+u if tb else u*h+j] for u in range(k))
                e=abs(c[r*h+j]-ref);assert e<2e-5,(e,(m,h,k),ta,tb);maxerr=max(maxerr,e)
        cases+=1
    size=27;p0=arr(rng.uniform(-2,2) for _ in range(size));g=arr(rng.uniform(-1,1) for _ in range(size));mom=arr([0]*size);var=arr([0]*size);wo=list(p0);mm=[0.]*size;vv=[0.]*size
    lr=.002;wd=.01;scale=.78;b1=f(.9).value;b2=f(.999).value
    for t in range(1,8):
        assert lib.sp_adamw(size,p0,g,mom,var,lr,b1,b2,1e-8,wd,t,scale)==0
        for j in range(size):
            d=scale*g[j];mm[j]=b1*mm[j]+(1-b1)*d;vv[j]=b2*vv[j]+(1-b2)*d*d
            wo[j]=(1-lr*wd)*wo[j]-lr*(mm[j]/(1-b1**t))/(math.sqrt(vv[j]/(1-b2**t))+1e-8)
    assert max(abs(x-y) for x,y in zip(p0,wo))<8e-7
    assert max(abs(x-y) for x,y in zip(mom,mm))<1e-6
    assert max(abs(x-y) for x,y in zip(var,vv))<1e-7
    assert abs(lib.sp_sumsq(size,g)-sum(float(x)*x for x in g))<1e-12
    before=list(p0);assert lib.sp_sgd(size,p0,g,lr,wd,scale)==0
    assert all(abs(x-((1-lr*wd)*w-lr*d*scale))<2e-7 for x,w,d in zip(p0,before,g))
    assert lib.sp_gemm(2,0,1,1,1,1,p0,g,0,var)==1
    assert lib.sp_gemm(0,0,1,1,1,1,p0,g,0,p0)==4
    assert lib.sp_gemm(0,0,n(-1).value,2,1,1,p0,g,0,var)==2
    assert lib.sp_gemm(0,0,1,1,1,1,None,g,0,var)==3
    assert lib.sp_gemm(0,0,0,1,1,1,None,None,0,None)==0
    assert lib.sp_gemm(0,0,1,4,0,1,None,None,0,var)==0 and list(var)[:4]==[0]*4
    assert lib.sp_gemm(0,0,1,4,2,0,None,None,1,var)==0
    assert lib.sp_sgd(2,p0,p0,1,0,1)==4
    assert lib.sp_sgd(2,p0,g,float('nan'),0,1)==1
    assert lib.sp_adamw(4,p0,g,mom,var,1,.9,.999,1e-8,0,0,1)==1
    assert lib.sp_adamw(4,p0,g,mom,mom,1,.9,.999,1e-8,0,1,1)==4
    assert math.isnan(lib.sp_sumsq(1,None)) and lib.sp_sumsq(0,None)==0.
    print('PASS',lib.sp_backend().decode(),cases,'GEMMs; max abs err',maxerr,'; 7 AdamW steps, SGD, sumsq, invalid dim/alias/null/empty checks')
if __name__=='__main__':test()
