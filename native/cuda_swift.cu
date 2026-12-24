// Swift Channel CUDA backend. Matrices follow the original SwiftPy FP32
// checkpoint order. Only masks/indices, input bytes and requested results cross
// the device boundary. Recurrent state, tape, activations and BPTT stay on GPU.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "cuda_status.h"
#include <atomic>
#include <stdint.h>
#include <stddef.h>
#include <cmath>
#include <memory>
#include <new>

#if defined(_WIN32)
#define SWIFT_API extern "C" __declspec(dllexport)
#else
#define SWIFT_API extern "C" __attribute__((visibility("default")))
#endif

namespace swift_channel {
enum {E,M1,M2,FL,G0,B0,O0,G1,B1,O1,F,FB,P,W,WB,KW,QW,KB,QB,MW,MB,LG,TP,CW,CB,NP};
struct Layout { size_t off[NP],count; };
static bool geometry(int d,int h){return (d==64&&h==229)||(d==240&&h==835);}
static Layout layout(int d,int h){
  const int n[NP]={256*d,d,d,d,3*d*d,3*d,d*d,3*d*d,3*d,d*d,d*h,h,h*d,d*256,256,d*16,d*16,16,16,d,1,256,1,d*16,16};
  Layout z={};for(int i=0;i<NP;++i){z.off[i]=z.count;z.count+=n[i];}return z;
}
template<class T> struct Buffer {
  T* p=nullptr;
  Buffer()=default; Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
  bool alloc(size_t n){return n&&n<=SIZE_MAX/sizeof(T)&&spcuda_alloc(n*sizeof(T),(void**)&p)==0;}
  ~Buffer(){if(p)(void)spcuda_free(p);}
};
static std::atomic<size_t> live_blas{0};
struct Blas {
  cublasHandle_t h=nullptr;
  bool init(){if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS){h=nullptr;return false;}
    ++live_blas;return cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH)==CUBLAS_STATUS_SUCCESS;}
  ~Blas(){if(h&&cublasDestroy(h)==CUBLAS_STATUS_SUCCESS)--live_blas;}
  // C[m,n] = op(A)[m,k] op(B)[k,n] with row-major checkpoint layout.
  bool mm(bool ta,bool tb,int m,int n,int k,const float*a,const float*b,float beta,float*c){
    const float one=1.f;
    return cublasSgemm(h,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,
      n,m,k,&one,b,tb?k:n,a,ta?m:k,&beta,c,n)==CUBLAS_STATUS_SUCCESS;
  }
};
__device__ inline float sig(float x){return .5f*(1.f+tanhf(.5f*x));}
__device__ inline double spplus(double x){return fmax(x,0.)+log1p(exp(-fabs(x)));}
__device__ inline int tid(){return blockIdx.x*blockDim.x+threadIdx.x;}
static inline int grid(size_t n){return (int)((n+127)/128);}
__device__ inline float motif(const float*e,const float*m,const float*l,int j,int d){
  const int a=j?j-1:d-1;float mj=m?m[j]:0.f,ma=m?m[a]:0.f,lj=l?l[j]:0.f,la=l?l[a]:0.f;
  return tanhf((mj-lj)*(e[a]-la)-(ma-la)*(e[j]-lj));
}
__global__ void prep(int N,int T,int d,const uint8_t*x,const float*emb,const float*m1,
 const float*m2,const float*fl,float*z0,float*J){
 int i=tid();if(i>=N*d)return;int r=i/d,j=i%d,t=r%T,a=j?j-1:d-1;
 const float *e=emb+d*x[r],*m=t?emb+d*x[r-1]:nullptr,*l=t>1?emb+d*x[r-2]:nullptr;
 float jj=motif(e,m,l,j,d); J[i]=jj;
 z0[i]=tanhf(e[j]+(m?m[j]*m1[j]:0.f)+(l?l[j]*m2[j]:0.f)+jj*fl[j]-motif(e,m,l,a,d)*fl[a]);
}
// Each lane owns a feature and sequence. The time axis must be causal.
__global__ void sweep(int B,int T,int d,float*raw,const float*bias,float*s,float*rs){
 int p=tid();if(p>=B*d)return;int b=p/d,j=p%d;float prev=0;
 for(int t=0;t<T;t++){int i=b*T+t,ix=i*d+j;float*r=raw+3*i*d+j;
   float w=sig(r[0]+bias[j]),rd=sig(r[d]+bias[d+j]),v=tanhf(r[2*d]+bias[2*d+j]);r[0]=w;r[d]=rd;r[2*d]=v;
   prev=(1-w)*prev+w*v;s[ix]=prev;rs[ix]=rd*prev;}
}
__global__ void reverse_sweep(int B,int T,int d,float*raw,const float*s,const float*drs){
 int p=tid();if(p>=B*d)return;int b=p/d,j=p%d;float carry=0;
 for(int t=T-1;t>=0;--t){int i=b*T+t,ix=i*d+j;float*r=raw+3*i*d+j;
   float w=r[0],rd=r[d],v=r[2*d],dss=carry+drs[ix]*rd;carry=dss*(1-w);
   r[0]=dss*(v-(t?s[ix-d]:0.f))*w*(1-w);r[d]=drs[ix]*s[ix]*rd*(1-rd);r[2*d]=dss*w*(1-v*v);}
}
__global__ void prior_rows(int N,int T,int d,const float*inp,float*prior){int i=tid();if(i<N*d)prior[i]=(i/d)%T?inp[i-d]:0.f;}
__global__ void gather_rows(int A,int d,const int*ids,const float*inp,float*out){int i=tid();if(i<A*d)out[i]=inp[ids[i/d]*d+i%d];}
__global__ void norm(int n,float*v,const float*bias,float*ns){
 int i=tid();if(i>=n)return;float*r=v+16*i,sum=.001f;for(int j=0;j<16;j++){r[j]=tanhf(r[j]+bias[j]);sum+=r[j]*r[j];}
 float nn=sqrtf(sum);ns[i]=nn;for(int j=0;j<16;j++)r[j]/=nn;
}
__global__ void norm_back(int n,float*g,const float*v,const float*ns){
 int i=tid();if(i>=n)return;float*gg=g+16*i;const float*vv=v+16*i;float nn=ns[i],dot=0;
 for(int j=0;j<16;j++)dot+=vv[j]*gg[j];for(int j=0;j<16;j++){float x=vv[j]*nn;gg[j]=(gg[j]-vv[j]*dot)*(1-x*x)/nn;}
}
__global__ void prepare_gates(int A,float*gate,const float*gb,float*tr,const float*cb){
 int i=tid();if(i<A)gate[i]+=gb[0];if(i<A*16)tr[i]=.0001f+.9998f*sig(tr[i]+cb[i%16]);
}
__global__ void relu(int n,int h,float*v,const float*b){int i=tid();if(i<n)v[i]=fmaxf(0,v[i]+b[i%h]);}
__global__ void relu_back(int n,float*g,const float*h){int i=tid();if(i<n)g[i]*=(h[i]>0);}
__global__ void bias_sum(int A,int d,const float*v,float*out){int j=tid();if(j<d){float x=0;for(int a=0;a<A;a++)x+=v[a*d+j];out[j]=x;}}

__device__ inline float trans_prob(uint8_t src,uint8_t dst,const float*tr){
 float p=1.f;
 #pragma unroll
 for(int b=0;b<8;b++){int s=(src>>b)&1,y=(dst>>b)&1;float f=tr[b+8*s];p*=(s^y)?f:1.f-f;}
 return p;
}
__device__ inline float dot16(const float*a,const float*b){float v=0;
 #pragma unroll
 for(int j=0;j<16;j++)v+=a[j]*b[j];return v;
}
// A block handles one supervised position. The current byte is the newest tape
// entry; its key came from the previous recurrent state, never the next byte.
__global__ void tape(int T,int L,const int*ids,const uint8_t*x,const uint8_t*y,
 const float*key,const float*q,const float*tr,const float*lag,const float*temp,float*att,float*py){
 int a=blockIdx.x,j=threadIdx.x,i=ids[a],n=min(i%T+1,L);
 __shared__ float scratch[256];__shared__ double sum[256];
 float z=-INFINITY;
 if(j<n)z=(1.f+19.f*sig(*temp))*dot16(q+16*a,key+16*(i-j))+lag[j];scratch[j]=z;__syncthreads();
 for(int h=128;h;h>>=1){if(j<h)scratch[j]=fmaxf(scratch[j],scratch[j+h]);__syncthreads();}
 float mx=scratch[0];__syncthreads();float ex=j<n?expf(z-mx):0.f;scratch[j]=ex;__syncthreads();
 for(int h=128;h;h>>=1){if(j<h)scratch[j]+=scratch[j+h];__syncthreads();}
 float w=ex/scratch[0];if(j<L)att[a*L+j]=w;
 sum[j]=j<n?(double)w*trans_prob(x[i-j],y[i],tr+16*a):0.;__syncthreads();
 for(int h=128;h;h>>=1){if(j<h)sum[j]+=sum[j+h];__syncthreads();}if(!j)py[a]=(float)sum[0];
}
__global__ void loss_rows(int A,const int*ids,const uint8_t*y,float*logits,const float*bias,
 const float*gate,const float*py,float*rc,float*dg,double*rowloss){
 int a=blockIdx.x,j=threadIdx.x;__shared__ float red[256];__shared__ double den[256]; __shared__ double den0;__shared__ float rg;
 float z=logits[256*a+j]+bias[j];red[j]=z;__syncthreads();for(int h=128;h;h>>=1){if(j<h)red[j]=fmaxf(red[j],red[j+h]);__syncthreads();}
 float mx=red[0];float ex=expf(z-mx);den[j]=ex;__syncthreads();for(int h=128;h;h>>=1){if(j<h)den[j]+=den[j+h];__syncthreads();}
 if(!j){int target=y[ids[a]];double sel=(double)(logits[256*a+target]+bias[target])-(double)mx;
   double la=sel-log(den[0])-spplus(gate[a]),lb=log((double)py[a])-spplus(-gate[a]),m=fmax(la,lb);
   double mix=m+log(exp(la-m)+exp(lb-m));rg=(float)(exp(la-mix)/A);rc[a]=(float)(exp(lb-mix)/A);dg[a]=sig(gate[a])/A-rc[a];
   rowloss[a]=-mix;den0=den[0];}
 __syncthreads();logits[256*a+j]=rg*((float)(ex/den0)-(j==y[ids[a]]));
}
__global__ void final_loss(int A,double*x){if(tid()==0){double v=0;for(int i=0;i<A;i++)v+=x[i];x[0]=v/A;}}
// Probability product derivatives via p/f, stable since each factor >= 1e-4.
// Shared per-lag terms are reused by the query and the 16 transition adjoints.
__global__ void tape_back(int T,int L,const int*ids,const uint8_t*x,const uint8_t*y,const float*key,
 const float*q,const float*tr,const float*temp,const float*att,const float*py,const float*rc,
 float*dk,float*dq,float*dlag,float*dtemp,float*dt){
 int a=blockIdx.x,j=threadIdx.x,i=ids[a],n=min(i%T+1,L);float tt=sig(*temp),scale=1+19*tt;
 __shared__ float gp[256],gs[256];__shared__ double dc[256];
 if(j<n && rc[a]>0 && py[a]>0){int pos=i-j;float v=att[a*L+j],c=trans_prob(x[pos],y[i],tr+a*16);
   double weighted=(double)rc[a]*v/py[a];dc[j]=-weighted*c;gp[j]=(float)((double)rc[a]*v-weighted*c);
   atomicAdd(dlag+j,gp[j]);gs[j]=gp[j]*dot16(q+a*16,key+pos*16);
   for(int k=0;k<16;k++)atomicAdd(dk+pos*16+k,gp[j]*scale*q[a*16+k]);
 }else{gp[j]=gs[j]=0;dc[j]=0;}
 __syncthreads();
 if(j<16){
   float v=0;double adj=0;int b=j%8,s=j/8,target=(y[i]>>b)&1;
   float f=tr[a*16+j],factor=(target^s)?f:1.f-f,sign=(target^s)?1.f:-1.f;
   for(int a0=0;a0<n;a0++){v+=gp[a0]*scale*key[(i-a0)*16+j];if(((x[i-a0]>>b)&1)==s)adj+=dc[a0];}
   dq[a*16+j]=v;float u=(f-.0001f)/.9998f;dt[a*16+j]=(float)(adj*sign/factor)*.9998f*u*(1-u);
 }
 for(int h=128;h;h>>=1){if(j<h)gs[j]+=gs[j+h];__syncthreads();}
 if(!j)atomicAdd(dtemp,gs[0]*19.f*tt*(1-tt));
}
__global__ void scatter_rows(int A,int d,const int*ids,const float*yh,const float*dg,const float*mw,float*dz){
 int i=tid();if(i<A*d){int a=i/d,j=i%d;dz[ids[a]*d+j]=yh[i]+dg[a]*mw[j];}
}
__global__ void shift_add(int N,int T,int d,const float*aux,float*dz){int i=tid();if(i<N*d && i/d%T)dz[i-d]+=aux[i];}
__global__ void motif_upstream(int n,const float*z,float*dz){int i=tid();if(i<n)dz[i]*=1-z[i]*z[i];}
__global__ void motif_back(int N,int T,int d,const uint8_t*x,const float*emb,const float*m1,const float*m2,
 const float*fl,const float*J,const float*dz,float*ge,float*gf,float*gm1,float*gm2){
 int i=tid();if(i>=N*d)return;int r=i/d,t=r%T,j=i%d,p=j?j-1:d-1,n=(j+1)%d,n2=(j+2)%d;
 const float *e=emb+d*x[r],*m=t?emb+d*x[r-1]:nullptr,*l=t>1?emb+d*x[r-2]:nullptr,*jr=J+r*d,*dv=dz+r*d;
 float df=dv[j]-dv[n],dd=df*fl[j]*(1-jr[j]*jr[j]),ddn=(dv[n]-dv[n2])*fl[n]*(1-jr[n]*jr[n]);
 atomicAdd(gf+j,df*jr[j]);if(m)atomicAdd(gm1+j,dv[j]*m[j]);if(l)atomicAdd(gm2+j,dv[j]*l[j]);
 float gu=dd*(e[p]-(l?l[p]:0.f))-ddn*(e[n]-(l?l[n]:0.f));
 float gv=ddn*((m?m[n]:0.f)-(l?l[n]:0.f))-dd*((m?m[p]:0.f)-(l?l[p]:0.f));
 atomicAdd(ge+d*x[r]+j,dv[j]+gv);
 if(t)atomicAdd(ge+d*x[r-1]+j,dv[j]*m1[j]+gu);
 if(t>1)atomicAdd(ge+d*x[r-2]+j,dv[j]*m2[j]-gu-gv);
}
} // namespace swift_channel

SWIFT_API int spcuda_model_live_blas_handles(size_t*out){
 if(!out)return 1;*out=swift_channel::live_blas.load();return 0;
}

SWIFT_API int spcuda_model_train(int d,int h,int k,int cap,int B,int T,const float*weights,
 const uint8_t*x,const uint8_t*y,const uint8_t*mask,float*grad,double*loss){
 using namespace swift_channel;
 if(!geometry(d,h)||k!=16||cap!=256||B<1||B>256||T<1||T>65536||B>65536/T||!weights||!grad||weights==grad||!x||!y||!mask||!loss)return 1;
 int N=B*T,A=0,L=T<cap?T:cap;
 for(int i=0;i<N;i++){if(mask[i]>1)return 1;A+=mask[i];}if(!A)return 2;
 int nd=N*d;
 size_t total=18ull*nd+2ull*N*k+N+(size_t)A*(2*d+2*h+2*k+32+256+5+L);
 if(total>134217728u)return 3;
 std::unique_ptr<int[]> host_ids(new(std::nothrow) int[A]);if(!host_ids)return 3;
 for(int i=0,j=0;i<N;i++)if(mask[i])host_ids[j++]=i;
 Buffer<float> arena;Buffer<uint8_t> xy;Buffer<int> ids;Buffer<double> rowloss;
 if(!arena.alloc(total)||!xy.alloc(2*N)||!ids.alloc(A)||!rowloss.alloc(A))return 3;
 Blas blas;if(!blas.init())return 4;
 Layout lo=layout(d,h);const float*v[NP];float*g[NP];for(int j=0;j<NP;j++){v[j]=weights+lo.off[j];g[j]=grad+lo.off[j];}
 #define CUDA_TRY(call) do{if((call)!=cudaSuccess)return 6;}while(0)
 #define MM(ta,tb,m,n,kk,a,b,beta,c) do{if(!blas.mm(ta,tb,m,n,kk,a,b,beta,c))return 4;}while(0)
 #define CP(dst,src,n) CUDA_TRY(cudaMemcpyAsync((dst),(src),(size_t)(n)*sizeof(float),cudaMemcpyDeviceToDevice))
 CUDA_TRY(cudaMemcpy(xy.p,x,N,cudaMemcpyHostToDevice));CUDA_TRY(cudaMemcpy(xy.p+N,y,N,cudaMemcpyHostToDevice));
 CUDA_TRY(cudaMemcpy(ids.p,host_ids.get(),sizeof(int)*A,cudaMemcpyHostToDevice));
 CUDA_TRY(cudaMemset(grad,0,lo.count*sizeof(float)));
 size_t it=0;auto buf=[&](size_t n){auto p=arena.p+it;it+=n;return p;};
 struct Stage{float*raw,*s,*rs,*z;}stage[2];float*z0=buf(nd),*J=buf(nd);
 for(auto &s:stage){s.raw=buf(3ull*nd);s.s=buf(nd);s.rs=buf(nd);s.z=buf(nd);}
 float *prior=buf(nd),*dz=buf(nd),*drs=buf(nd),*aux=buf(nd),*key=buf(N*k),*dk=buf(N*k),*kn=buf(N),
  *zz=buf(A*d),*yh=buf(A*d),*hh=buf(A*h),*dh=buf(A*h),*q=buf(A*k),*dq=buf(A*k),*trans=buf(A*16),
  *dt=buf(A*16),*logits=buf(A*256),*qn=buf(A),*gate=buf(A),*py=buf(A),*rc=buf(A),*dg=buf(A),*att=buf(A*L);
 if(it!=total)return 1;
 CUDA_TRY(cudaMemset(dz,0,nd*sizeof(float)));CUDA_TRY(cudaMemset(dk,0,N*k*sizeof(float)));
 prep<<<grid(nd),128>>>(N,T,d,xy.p,v[E],v[M1],v[M2],v[FL],z0,J);
 const float*inp=z0;
 for(int i=0;i<2;i++){auto&s=stage[i];int gi=i?G1:G0;
  MM(0,0,N,3*d,d,inp,v[gi],0,s.raw);
  sweep<<<grid(B*d),128>>>(B,T,d,s.raw,v[gi+1],s.s,s.rs);CP(s.z,inp,nd);MM(0,0,N,d,d,s.rs,v[gi+2],1,s.z);inp=s.z;
 }
 prior_rows<<<grid(nd),128>>>(N,T,d,inp,prior);MM(0,0,N,k,d,prior,v[KW],0,key);norm<<<grid(N),128>>>(N,key,v[KB],kn);
 gather_rows<<<grid(A*d),128>>>(A,d,ids.p,inp,zz);MM(0,0,A,k,d,zz,v[QW],0,q);norm<<<grid(A),128>>>(A,q,v[QB],qn);
 MM(0,0,A,1,d,zz,v[MW],0,gate);MM(0,0,A,16,d,zz,v[CW],0,trans);
 prepare_gates<<<grid(A*16),128>>>(A,gate,v[MB],trans,v[CB]);
 tape<<<A,256>>>(T,L,ids.p,xy.p,xy.p+N,key,q,trans,v[LG],v[TP],att,py);
 MM(0,0,A,h,d,zz,v[F],0,hh);relu<<<grid(A*h),128>>>(A*h,h,hh,v[FB]);
 CP(yh,zz,A*d);MM(0,0,A,d,h,hh,v[P],1,yh);MM(0,0,A,256,d,yh,v[W],0,logits);
 loss_rows<<<A,256>>>(A,ids.p,xy.p+N,logits,v[WB],gate,py,rc,dg,rowloss.p);
 final_loss<<<1,1>>>(A,rowloss.p);double result;
 CUDA_TRY(cudaMemcpy(&result,rowloss.p,sizeof(result),cudaMemcpyDeviceToHost));if(!std::isfinite(result))return 5;
 MM(1,0,d,256,A,yh,logits,0,g[W]);bias_sum<<<grid(256),128>>>(A,256,logits,g[WB]);
 MM(0,1,A,d,256,logits,v[W],0,yh);MM(1,0,h,d,A,hh,yh,0,g[P]);MM(0,1,A,h,d,yh,v[P],0,dh);relu_back<<<grid(A*h),128>>>(A*h,dh,hh);
 MM(1,0,d,h,A,zz,dh,0,g[F]);bias_sum<<<grid(h),128>>>(A,h,dh,g[FB]);
 tape_back<<<A,256>>>(T,L,ids.p,xy.p,xy.p+N,key,q,trans,v[TP],att,py,rc,dk,dq,g[LG],g[TP],dt);
 norm_back<<<grid(N),128>>>(N,dk,key,kn);norm_back<<<grid(A),128>>>(A,dq,q,qn);
 MM(1,0,d,k,N,prior,dk,0,g[KW]);bias_sum<<<1,128>>>(N,k,dk,g[KB]);
 MM(1,0,d,k,A,zz,dq,0,g[QW]);bias_sum<<<1,128>>>(A,k,dq,g[QB]);
 MM(1,0,d,16,A,zz,dt,0,g[CW]);bias_sum<<<1,128>>>(A,16,dt,g[CB]);
 MM(1,0,d,1,A,zz,dg,0,g[MW]);bias_sum<<<1,128>>>(A,1,dg,g[MB]);
 MM(0,1,A,d,h,dh,v[F],1,yh);MM(0,1,A,d,k,dq,v[QW],1,yh);MM(0,1,A,d,16,dt,v[CW],1,yh);
 scatter_rows<<<grid(A*d),128>>>(A,d,ids.p,yh,dg,v[MW],dz);MM(0,1,N,d,k,dk,v[KW],0,aux);shift_add<<<grid(nd),128>>>(N,T,d,aux,dz);
 for(int i=1;i>=0;i--){auto&s=stage[i];int gi=i?G1:G0;const float*zi=i?stage[0].z:z0;
  MM(1,0,d,d,N,s.rs,dz,0,g[gi+2]);MM(0,1,N,d,d,dz,v[gi+2],0,drs);
  reverse_sweep<<<grid(B*d),128>>>(B,T,d,s.raw,s.s,drs);MM(1,0,d,3*d,N,zi,s.raw,0,g[gi]);bias_sum<<<grid(3*d),128>>>(N,3*d,s.raw,g[gi+1]);MM(0,1,N,d,3*d,s.raw,v[gi],1,dz);
 }
 motif_upstream<<<grid(nd),128>>>(nd,z0,dz);motif_back<<<grid(nd),128>>>(N,T,d,xy.p,v[E],v[M1],v[M2],v[FL],J,dz,g[E],g[FL],g[M1],g[M2]);
 CUDA_TRY(cudaGetLastError());CUDA_TRY(cudaStreamSynchronize(0));*loss=result;return 0;
 #undef MM
 #undef CP
}

#include "cuda_swift_infer.cuh"
