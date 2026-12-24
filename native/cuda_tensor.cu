// Dense FP32 CUDA implementation of the generic SwiftPy tensor ABI.
// Device pointers stay in the current device's default stream. Broadcast
// descriptors and CE label arrays are host metadata, and are never elements.
#include "cuda_status.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <cstring>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int nt=256;
constexpr size_t max_elems=PTRDIFF_MAX/sizeof(float);
constexpr int invalid=-1;
inline int status(cudaError_t e){return e==cudaSuccess?0:-1000-static_cast<int>(e);}
inline int launched(){return status(cudaGetLastError());}
inline bool valid(size_t n){return n>0&&n<=max_elems;}
inline bool shape2(size_t x,size_t y){return x&&y&&x<=max_elems/y;}
inline unsigned blocks(size_t n){
    size_t b=1+(n-1)/nt;return static_cast<unsigned>(b<65535?b:65535);
}
#define EACH(i,n) for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<(n); i+=size_t(blockDim.x)*gridDim.x)

struct Bcast {int r; size_t d[16], a[16], b[16], na, nb;};
bool describe(Bcast &s,int r,size_t n,const size_t*d,const size_t*a,const size_t*b){
    if(!d||!a||!b||r<0||r>16||!valid(n))return false;
    size_t p=1,na=1,nb=1;s.r=r;
    for(int j=r-1;j>=0;--j){
        if(!d[j]||d[j]>n/p || (a[j]&&a[j]!=na)||(b[j]&&b[j]!=nb))return false;
        s.d[j]=d[j];s.a[j]=a[j];s.b[j]=b[j];p*=d[j];
        if(a[j])na*=d[j];if(b[j])nb*=d[j];
    }
    s.na=na;s.nb=nb;return p==n;
}
__device__ inline void indices(const Bcast &s,size_t i,size_t &a,size_t &b){
    a=b=0;
    for(int j=s.r-1;j>=0;--j){const size_t c=i%s.d[j];i/=s.d[j];a+=c*s.a[j];b+=c*s.b[j];}
}
__global__ void binary_k(int op,Bcast s,size_t n,const float*x,const float*y,float*z){
    EACH(i,n){size_t ia,ib;indices(s,i,ia,ib);float v=x[ia],w=y[ib];z[i]=op==0?v+w:op==1?v-w:op==2?v*w:v/w;}
}
// A thread owns one source-gradient element, avoiding nondeterministic
// atomic additions. Enumerate only its broadcast replicas in row-major order.
__device__ float grad_part(int op,const Bcast &s,bool left,size_t i,size_t j,const float*x,const float*y,const float*g){
    size_t branch=j,out_at=0,other_at=0,step=1;
    for(int d=s.r-1;d>=0;--d){
        const size_t stride=left?s.a[d]:s.b[d];size_t c;
        if(stride)c=(i/stride)%s.d[d];
        else {c=branch%s.d[d];branch/=s.d[d];}
        other_at+=c*(left?s.b[d]:s.a[d]);out_at+=c*step;step*=s.d[d];
    }
    const float u=g[out_at];
    if(left){const float w=y[other_at];return op<2?u:op==2?u*w:u/w;}
    const float v=x[other_at],w=y[i];return op==0?u:op==1?-u:op==2?u*v:-u*(v/w)/w;
}
__global__ void bgrad_k(int op,Bcast s,size_t n,bool left,const float*x,const float*y,const float*g,float*out){
    const size_t count=left?s.na:s.nb,reps=n/count;
    if(reps<64){
        EACH(i,count){float sum=0;for(size_t j=0;j<reps;j++)sum+=grad_part(op,s,left,i,j,x,y,g);out[i]=sum;}
    } else {
        __shared__ float partial[nt];
        for(size_t i=blockIdx.x;i<count;i+=gridDim.x){
            float sum=0;for(size_t j=threadIdx.x;j<reps;j+=nt)sum+=grad_part(op,s,left,i,j,x,y,g);
            partial[threadIdx.x]=sum;__syncthreads();
            for(int h=nt/2;h;h/=2){if(threadIdx.x<h)partial[threadIdx.x]+=partial[threadIdx.x+h];__syncthreads();}
            if(!threadIdx.x)out[i]=partial[0];__syncthreads();
        }
    }
}
__global__ void unary_k(int op,size_t n,const float*x,float*out){
    EACH(i,n){float v=x[i];switch(op){
    case 0:out[i]=tanhf(v);break;
    case 1:{float e=expf(-fabsf(v));out[i]=v>=0?1.f/(1.f+e):e/(1.f+e);break;}
    case 2:out[i]=isnan(v)?v:fmaxf(0.f,v);break;case 3:out[i]=expf(v);break;
    case 4:out[i]=logf(v);break;default:out[i]=-v;}}
}
__global__ void ugrad_k(int op,size_t n,const float*x,const float*y,const float*g,float*out){
    EACH(i,n){float v=x[i],w=y[i];out[i]=g[i]*(op==0?1.f-w*w:op==1?w*(1.f-w):op==2?(isnan(v)?v:float(v>0)):op==3?w:op==4?1.f/v:-1.f);}
}
__global__ void axpy_k(size_t n,const float*g,float*p){EACH(i,n)p[i]+=g[i];}
__global__ void trans_k(size_t m,size_t n,const float*x,float*y){EACH(i,m*n)y[(i%n)*m+i/n]=x[i];}
__global__ void reduce_k(size_t o,size_t a,size_t in,const float*x,float*y,float scale,bool backward){
    if(backward){EACH(j,o*a*in)y[j]=x[(j/(a*in))*in+j%in]*scale;}
    else if(a<64){EACH(j,o*in){size_t base=(j/in)*a*in+j%in;double s=0;for(size_t t=0;t<a;t++)s+=x[base+t*in];y[j]=float(s*scale);}}
    else{
        __shared__ double partial[nt];
        for(size_t j=blockIdx.x;j<o*in;j+=gridDim.x){
            size_t base=(j/in)*a*in+j%in;double s=0;
            for(size_t t=threadIdx.x;t<a;t+=nt)s+=x[base+t*in];
            partial[threadIdx.x]=s;__syncthreads();
            for(int h=nt/2;h;h/=2){if(threadIdx.x<h)partial[threadIdx.x]+=partial[threadIdx.x+h];__syncthreads();}
            if(!threadIdx.x)y[j]=float(partial[0]*scale);__syncthreads();
        }
    }
}

constexpr int tile=16;
__global__ void gemm_k(bool ta,bool tb,size_t m,size_t n,size_t k,float alpha,const float *a,const float *b,float beta,float*c){
    __shared__ float x[tile][tile],y[tile][tile];
    const int tx=threadIdx.x,ty=threadIdx.y;
    const size_t tn=(n+tile-1)/tile,tm=(m+tile-1)/tile;
    for(size_t id=blockIdx.x;id<tm*tn;id+=gridDim.x){
        size_t row=(id/tn)*tile+ty,col=(id%tn)*tile+tx;float sum=0.f;
        for(size_t t=0;t<k;t+=tile){
            size_t ax=t+tx,by=t+ty;
            x[ty][tx]=(row<m&&ax<k)?(ta?a[ax*m+row]:a[row*k+ax]):0.f;
            y[ty][tx]=(by<k&&col<n)?(tb?b[col*k+by]:b[by*n+col]):0.f;
            __syncthreads();
            #pragma unroll
            for(int d=0;d<tile;d++)sum=fmaf(x[ty][d],y[d][tx],sum);
            __syncthreads();
        }
        if(row<m&&col<n)c[row*n+col]=alpha*sum+(beta?beta*c[row*n+col]:0.f);
    }
}

template<typename T> struct Temp{
    T *p=nullptr;
    Temp()=default;
    Temp(const Temp&)=delete;
    Temp& operator=(const Temp&)=delete;
    int alloc(size_t n){
        if(!n||n>SIZE_MAX/sizeof(T))return invalid;
        void* address=nullptr;int rc=spcuda_alloc(n*sizeof(T),&address);
        if(rc)return -1000-rc;
        p=static_cast<T*>(address);return 0;
    }
    ~Temp(){if(p)spcuda_free(p);}
};
__global__ void ce_rows(size_t rows,size_t cols,const float*x,const size_t*t,float*dx,double*loss){
    __shared__ double shared[nt];
    for(size_t row=blockIdx.x;row<rows;row+=gridDim.x){
        const float *p=x+row*cols;
        double hi=-INFINITY;
        for(size_t j=threadIdx.x;j<cols;j+=blockDim.x)hi=fmax(hi,double(p[j]));
        shared[threadIdx.x]=hi;__syncthreads();
        for(int h=nt/2;h;h/=2){if(threadIdx.x<h) shared[threadIdx.x]=fmax(shared[threadIdx.x],shared[threadIdx.x+h]);__syncthreads();}
        hi=shared[0];__syncthreads();
        double s=0;
        for(size_t j=threadIdx.x;j<cols;j+=blockDim.x)s+=exp(double(p[j])-hi);
        shared[threadIdx.x]=s;__syncthreads();
        for(int h=nt/2;h;h/=2){if(threadIdx.x<h)shared[threadIdx.x]+=shared[threadIdx.x+h];__syncthreads();}
        s=shared[0];
        if(threadIdx.x==0)loss[row]=log(s)+(hi-double(p[t[row]]));
        if(dx)for(size_t j=threadIdx.x;j<cols;j+=blockDim.x)dx[row*cols+j]=float((exp(double(p[j])-hi)/s-double(j==t[row]))/double(rows));
        __syncthreads();
    }
}
__global__ void ce_mean(const double*x,size_t n,float*out){
    __shared__ double s[nt];double v=0;for(size_t i=threadIdx.x;i<n;i+=nt)v+=x[i];s[threadIdx.x]=v;__syncthreads();
    for(int h=nt/2;h;h/=2){if(threadIdx.x<h)s[threadIdx.x]+=s[threadIdx.x+h];__syncthreads();}
    if(!threadIdx.x)*out=float(s[0]/double(n));
}
__global__ void check_k(size_t n,const float*p,bool sq,int*flag){
    EACH(i,n){float x=p[i];if(!isfinite(x)||(sq&&fabsf(x)>1.8446742974197924e19f)){atomicExch(flag,1);return;}}
}
__global__ void norm_k(size_t n,const float*p,double*out){
    __shared__ double s[nt];double z=0;EACH(i,n){double d=p[i];z+=d*d;}
    s[threadIdx.x]=z;__syncthreads();
    for(int h=nt/2;h;h/=2){if(threadIdx.x<h)s[threadIdx.x]+=s[threadIdx.x+h];__syncthreads();}
    if(!threadIdx.x)out[blockIdx.x]=s[0];
}
__global__ void norm_finish(size_t n,const double*p,double*out){
    __shared__ double s[nt];double z=0;for(size_t i=threadIdx.x;i<n;i+=nt)z+=p[i];
    s[threadIdx.x]=z;__syncthreads();
    for(int h=nt/2;h;h/=2){if(threadIdx.x<h)s[threadIdx.x]+=s[threadIdx.x+h];__syncthreads();}
    if(!threadIdx.x)*out=s[0];
}
__global__ void sgd_k(size_t n,float*p,const float*g,float lr,float keep,float scale){
    EACH(i,n)p[i]=keep*p[i]-lr*(scale*g[i]);
}
__global__ void adam_k(size_t n,float*p,const float*g,float*m,float*v,float b1,float b2,float eps,float keep,float cm,float cv,float scale){
    EACH(i,n){float d=scale*g[i],mi=b1*m[i]+(1-b1)*d,vi=b2*v[i]+(1-b2)*(d*d);
        m[i]=mi;v[i]=vi;p[i]=keep*p[i]-cm*(mi/(sqrtf(vi)/cv+eps));}
}
}  // namespace

API int spcuda_tensor_bin(int op,int r,const size_t*d,const size_t*a,const size_t*b,size_t n,const float*x,const float*y,float*z){
    Bcast s={};if(op<0||op>3||!describe(s,r,n,d,a,b)||!x||!y||!z)return invalid;
    binary_k<<<blocks(n),nt>>>(op,s,n,x,y,z);return launched();
}
API int spcuda_tensor_bgrad(int op,int r,const size_t*d,const size_t*a,const size_t*b,size_t n,const float*x,const float*y,const float*g,float*gx,float*gy){
    Bcast s={};if(op<0||op>3||!describe(s,r,n,d,a,b)||!x||!y||!g||(!gx&&!gy))return invalid;
    if(gx){unsigned nb=n/s.na<64?blocks(s.na):unsigned(s.na<65535?s.na:65535);bgrad_k<<<nb,nt>>>(op,s,n,true,x,y,g,gx);int e=launched();if(e)return e;}
    if(gy){unsigned nb=n/s.nb<64?blocks(s.nb):unsigned(s.nb<65535?s.nb:65535);bgrad_k<<<nb,nt>>>(op,s,n,false,x,y,g,gy);return launched();}return 0;
}
API int spcuda_tensor_unary(int op,size_t n,const float*x,float*y){
    if(!valid(n)||op<0||op>5||!x||!y)return invalid;
    unary_k<<<blocks(n),nt>>>(op,n,x,y);return launched();
}
API int spcuda_tensor_ugrad(int op,size_t n,const float*x,const float*y,const float*g,float*z){
    if(!valid(n)||op<0||op>5||!x||!y||!g||!z)return invalid;
    ugrad_k<<<blocks(n),nt>>>(op,n,x,y,g,z);return launched();
}
API int spcuda_tensor_axpy(size_t n,const float*g,float*p){
    if(!valid(n)||!g||!p)return invalid;
    axpy_k<<<blocks(n),nt>>>(n,g,p);return launched();
}
API int spcuda_tensor_trans(size_t m,size_t n,const float*x,float*y){
    if(!shape2(m,n)||!x||!y||x==y)return invalid;
    trans_k<<<blocks(m*n),nt>>>(m,n,x,y);return launched();
}
API int spcuda_tensor_reduce(size_t o,size_t a,size_t in,const float*x,float*z,float scale,int grad){
    if(!shape2(o,a)||!shape2(o*a,in)||!x||!z||!std::isfinite(scale)||(grad!=0&&grad!=1))return invalid;
    unsigned nb=grad?blocks(o*a*in):(a<64?blocks(o*in):unsigned(o*in<65535?o*in:65535));
    reduce_k<<<nb,nt>>>(o,a,in,x,z,scale,grad);return launched();
}
API int spcuda_gemm(int ta,int tb,size_t m,size_t n,size_t k,float alpha,const float*a,const float*b,float beta,float*c){
    if((ta!=0&&ta!=1)||(tb!=0&&tb!=1)||!shape2(m,n)||!shape2(m,k)||!shape2(k,n)
       ||!std::isfinite(alpha)||!std::isfinite(beta)||!a||!b||!c||a==c||b==c)return invalid;
    size_t tiles=((n+tile-1)/tile)*((m+tile-1)/tile);
    gemm_k<<<(unsigned)(tiles<65535?tiles:65535),dim3(tile,tile)>>>(ta,tb,m,n,k,alpha,a,b,beta,c);return launched();
}
API int spcuda_tensor_ce(size_t rows,size_t cols,const float*x,const size_t*t,float*dx,float*out){
    if(!shape2(rows,cols)||!x||!t||!out)return invalid;
    for(size_t i=0;i<rows;i++)if(t[i]>=cols)return invalid;
    Temp<size_t> targets;Temp<double> loss;int e=targets.alloc(rows);if(e)return e;
    if((e=loss.alloc(rows)))return e;
    if((e=status(cudaMemcpy(targets.p,t,rows*sizeof(size_t),cudaMemcpyHostToDevice))))return e;
    ce_rows<<<(unsigned)(rows<65535?rows:65535),nt>>>(rows,cols,x,targets.p,dx,loss.p);
    if((e=launched()))return e;
    ce_mean<<<1,nt>>>(loss.p,rows,out);return launched();
}
API int spcuda_tensor_check_grad(size_t n,const float*p,int square){
    if(!valid(n)||!p||(square!=0&&square!=1))return invalid;
    Temp<int> flag;int e=flag.alloc(1), value=0;if(e)return e;
    if((e=status(cudaMemset(flag.p,0,sizeof(int)))))return e;
    check_k<<<blocks(n),nt>>>(n,p,square,flag.p);if((e=launched()))return e;
    if((e=status(cudaMemcpy(&value,flag.p,sizeof(int),cudaMemcpyDeviceToHost))))return e;return value;
}
API int spcuda_sumsq(size_t n,const float*p,double*result){
    if(!valid(n)||!p||!result)return invalid;
    unsigned b=blocks(n);Temp<double> tmp;int e=tmp.alloc(size_t(b)+1);if(e)return e;
    norm_k<<<b,nt>>>(n,p,tmp.p);if((e=launched()))return e;
    norm_finish<<<1,nt>>>(b,tmp.p,tmp.p+b);if((e=launched()))return e;
    return status(cudaMemcpy(result,tmp.p+b,sizeof(double),cudaMemcpyDeviceToHost));
}
API int spcuda_sgd(size_t n,float*p,const float*g,float lr,float decay,float scale){
    if(!valid(n)||!p||!g||p==g||!std::isfinite(lr)||!std::isfinite(decay)||!std::isfinite(scale)||lr<0||decay<0||scale<0)return invalid;
    sgd_k<<<blocks(n),nt>>>(n,p,g,lr,1.f-lr*decay,scale);return launched();
}
API int spcuda_adamw(size_t n,float*p,const float*g,float*m,float*v,float lr,float b1,float b2,float eps,float decay,uint64_t step,float scale){
    if(!valid(n)||!p||!g||!m||!v||p==g||p==m||p==v||g==m||g==v||m==v||!step||
        !std::isfinite(lr)||lr<0||!std::isfinite(b1)||b1<0||b1>=1||!std::isfinite(b2)||b2<0||b2>=1||
        !std::isfinite(eps)||eps<=0||!std::isfinite(decay)||decay<0||!std::isfinite(scale)||scale<0)return invalid;
    const float cm=float(lr/(1.-std::pow(double(b1),double(step)))),cv=float(std::sqrt(1.-std::pow(double(b2),double(step))));
    adam_k<<<blocks(n),nt>>>(n,p,g,m,v,b1,b2,eps,1.f-lr*decay,cm,cv,scale);return launched();
}
