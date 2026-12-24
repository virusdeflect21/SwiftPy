// Stateful CUDA inference. One cooperative block owns one causal stream. Dense
// projections run across output channels, not on the host. Kernel invocations
// are split into short chunks for interactive devices (including Windows TDR).
namespace swift_channel {
constexpr int MAX_D=240,MAX_H=835,CAP=256,VOC=256;
struct DState {
 float rec[2][MAX_D],z[MAX_D],keys[CAP][16];
 uint8_t bytes[CAP];int pos,count;
};
struct HState {DState*p;int d,h,device;};
struct Scratch {
 float z[MAX_D],rs[MAX_D],g[3*MAX_D],hidden[MAX_H],vec[MAX_D],key[16],query[16],tr[16],gen[VOC],copy[VOC],tape[CAP],tmp[VOC];
 float kn,qn,den,mx,mix;int byte;
};
__device__ inline float projection(const float*x,const float*w,int n,int m,int j,float bias){
 float a=bias;for(int i=0;i<n;i++)a+=x[i]*w[i*m+j];return a;
}
__device__ void infer_consume(int d,const Layout &lo,const float*w,DState*s,Scratch&v,unsigned char byte){
 const int a=threadIdx.x;const int pos=s->pos,cnt=s->count;const float*emb=w+lo.off[E],*e=emb+d*byte,
  *m=cnt?emb+d*s->bytes[(pos+255)&255]:nullptr,*l=cnt>1?emb+d*s->bytes[(pos+254)&255]:nullptr;
 if(a<16)v.key[a]=tanhf(projection(s->z,w+lo.off[KW],d,16,a,w[lo.off[KB]+a]));
 if(a<d){int j=a?a-1:d-1;const float*f=w+lo.off[FL];v.z[a]=tanhf(e[a]+(m?m[a]*w[lo.off[M1]+a]:0.f)+(l?l[a]*w[lo.off[M2]+a]:0.f)+motif(e,m,l,a,d)*f[a]-motif(e,m,l,j,d)*f[j]);}
 __syncthreads();
 if(!a){float den=.001f;for(int i=0;i<16;i++)den+=v.key[i]*v.key[i];v.kn=sqrtf(den);}
 __syncthreads();
 if(a<16)s->keys[pos][a]=v.key[a]/v.kn;
 if(!a){s->bytes[pos]=byte;s->count=min(256,cnt+1);s->pos=(pos+1)&255;}
 for(int st=0;st<2;st++){
  int gi=st?G1:G0;
  for(int j=a;j<3*d;j+=blockDim.x){float x=projection(v.z,w+lo.off[gi],d,3*d,j,w[lo.off[gi+1]+j]);v.g[j]=j<2*d?sig(x):tanhf(x);}
  __syncthreads();
  if(a<d){float c=v.g[a],r=v.g[a+d],newval=(1.f-c)*s->rec[st][a]+c*v.g[a+2*d];s->rec[st][a]=newval;v.rs[a]=r*newval;}
  __syncthreads();
  if(a<d)v.z[a]=projection(v.rs,w+lo.off[gi+2],d,d,a,v.z[a]);
  __syncthreads();
 }
 if(a<d)s->z[a]=v.z[a];
 __syncthreads();
}
__device__ void read_scores(int d,int h,const Layout &lo,const float*w,const DState*s,Scratch&v){
 int a=threadIdx.x;const float*z=s->z;
 for(int j=a;j<h;j+=blockDim.x)v.hidden[j]=fmaxf(projection(z,w+lo.off[F],d,h,j,w[lo.off[FB]+j]),0.f);
 if(a<16){v.query[a]=tanhf(projection(z,w+lo.off[QW],d,16,a,w[lo.off[QB]+a]));v.tr[a]=.0001f+.9998f*sig(projection(z,w+lo.off[CW],d,16,a,w[lo.off[CB]+a]));}
 if(!a)v.mix=projection(z,w+lo.off[MW],d,1,0,w[lo.off[MB]]);
 __syncthreads();
 if(a<d)v.vec[a]=projection(v.hidden,w+lo.off[P],h,d,a,z[a]);
 if(!a){float n=.001f;for(int i=0;i<16;i++)n+=v.query[i]*v.query[i];v.qn=sqrtf(n);}
 __syncthreads();
 if(a<16)v.query[a]/=v.qn;v.copy[a]=0.f;
 int cnt=s->count,pos=(s->pos-1-a)&255;__syncthreads();
 v.gen[a]=projection(v.vec,w+lo.off[W],d,256,a,w[lo.off[WB]+a]);
 float t=a<cnt?(1.f+19.f*sig(w[lo.off[TP]]))*dot16(s->keys[pos],v.query)+w[lo.off[LG]+a]:-INFINITY;
 v.tmp[a]=t;__syncthreads();for(int j=128;j;j>>=1){if(a<j)v.tmp[a]=fmaxf(v.tmp[a],v.tmp[a+j]);__syncthreads();}
 float ex=a<cnt?expf(t-v.tmp[0]):0.f;__syncthreads();v.tmp[a]=ex;__syncthreads();
 for(int j=128;j;j>>=1){if(a<j)v.tmp[a]+=v.tmp[a+j];__syncthreads();}
 v.tape[a]=ex/v.tmp[0];__syncthreads();
 // One lane per output byte: deterministic summation, including repeated bytes.
 float sum=0;for(int j=0;j<cnt;j++)if(s->bytes[(s->pos-1-j)&255]==a)sum+=v.tape[j];v.copy[a]=sum;
 __syncthreads();
 for(int bit=0;bit<8;bit++){
  int off=1<<bit;
  if(!(a&off)){float x0=v.copy[a],x1=v.copy[a|off],u=v.tr[bit],flip=v.tr[8+bit];
    v.copy[a]=(1.f-u)*x0+flip*x1;v.copy[a|off]=u*x0+(1.f-flip)*x1;}
  __syncthreads();
 }
 v.tmp[a]=v.gen[a];__syncthreads();for(int j=128;j;j>>=1){if(a<j)v.tmp[a]=fmaxf(v.tmp[a],v.tmp[a+j]);__syncthreads();}
 float gcenter=v.gen[a]-v.tmp[0];__syncthreads();v.tmp[a]=expf(gcenter);__syncthreads();
 for(int j=128;j;j>>=1){if(a<j)v.tmp[a]+=v.tmp[a+j];__syncthreads();}
 double fg=(double)gcenter-log((double)v.tmp[0])-spplus(v.mix),fc=log((double)v.copy[a])-spplus(-v.mix);
 double mx=fmax(fg,fc);v.gen[a]=(float)(mx+log(exp(fg-mx)+exp(fc-mx)));__syncthreads();
}
__global__ void stream_chunk(int d,int h,Layout lo,const float*w,DState*s,const uint8_t*x,
 int n,int mode,float*scores){
 __shared__ Scratch v;
 for(int j=0;j<n;j++){
  infer_consume(d,lo,w,s,v,x[j]);
  if(mode==1||(mode==2&&j+1==n)){read_scores(d,h,lo,w,s,v);scores[(mode==1?j:0)*256+threadIdx.x]=v.gen[threadIdx.x];__syncthreads();}
 }
}
struct GenCount{int written,stopped;};
__global__ void generate_chunk(int d,int h,Layout lo,const float*w,DState*s,uint8_t*out,int n,int stop,GenCount*counter){
 __shared__ Scratch v;
 for(int j=0;j<n;j++){
  read_scores(d,h,lo,w,s,v);
  if(!threadIdx.x){int arg=0;for(int i=1;i<256;i++)if(v.gen[i]>v.gen[arg])arg=i;
   v.byte=arg;if(arg==stop)counter->stopped=1;else out[counter->written++]=(uint8_t)arg;}
  __syncthreads();if(v.byte==stop)return;infer_consume(d,lo,w,s,v,(uint8_t)v.byte);
 }
}
static int chunks(int d,int h,Layout lo,const float*w,DState*state,const uint8_t*x,size_t n,float*out,int all){
 constexpr int step=16;Buffer<uint8_t> raw;Buffer<float> scores;
 if(!raw.alloc(step)||(out&&!scores.alloc((all?step:1)*256)))return 3;
 for(size_t i=0;i<n;){int len=(int)((n-i)<step?n-i:step);
  CUDA_TRY(cudaMemcpy(raw.p,x+i,len,cudaMemcpyHostToDevice));
  int mode=all?1:((out&&i+len==n)?2:0);
  stream_chunk<<<1,256>>>(d,h,lo,w,state,raw.p,len,mode,scores.p);CUDA_TRY(cudaGetLastError());
  if(mode)CUDA_TRY(cudaMemcpy(out+(all?i*256:0),scores.p,(mode==1?len:1)*256*sizeof(float),cudaMemcpyDeviceToHost));
  i+=len;
 }
 CUDA_TRY(cudaStreamSynchronize(0));return 0;
}
} // namespace swift_channel

SWIFT_API int spcuda_model_state_create(int d,int h,void**out){
 using namespace swift_channel;if(!out||!geometry(d,h))return 1;*out=nullptr;int dev;CUDA_TRY(cudaGetDevice(&dev));
 std::unique_ptr<HState> s(new(std::nothrow) HState{nullptr,d,h,dev});if(!s)return 3;
 Buffer<DState> b;if(!b.alloc(1))return 3;CUDA_TRY(cudaMemset(b.p,0,sizeof(DState)));s->p=b.p;b.p=nullptr;*out=s.release();return 0;
}
// On a free failure the opaque state remains owned by the caller for retry.
SWIFT_API int spcuda_model_state_free(void*p){
 using namespace swift_channel;HState*s=(HState*)p;if(!s)return 0;
 int dev=-1;CUDA_TRY(cudaGetDevice(&dev));bool switched=(dev!=s->device);
 if(switched)CUDA_TRY(cudaSetDevice(s->device));
 int rc=spcuda_free(s->p);
 if(switched)(void)cudaSetDevice(dev);
 if(rc)return rc;delete s;return 0;
}
SWIFT_API int spcuda_model_stream(int d,int h,const float*w,void*p,const uint8_t*x,size_t n,float*out,int all){
 using namespace swift_channel;HState*s=(HState*)p;
 if(!w||!s||!x||!n||!out||(all!=0&&all!=1)||!geometry(d,h)||s->d!=d||s->h!=h||n>(all?65536u:(1u<<24)))return 1;
 int dev=-1;CUDA_TRY(cudaGetDevice(&dev));if(s->device!=dev)return 1;
 Buffer<DState> tmp;if(!tmp.alloc(1))return 3;CUDA_TRY(cudaMemcpy(tmp.p,s->p,sizeof(DState),cudaMemcpyDeviceToDevice));
 int rc=chunks(d,h,layout(d,h),w,tmp.p,x,n,out,all);if(rc)return rc;
 DState*old=s->p;s->p=tmp.p;tmp.p=old;return 0;
}
SWIFT_API int spcuda_model_generate(int d,int h,const float*w,const uint8_t*x,size_t n,uint8_t*out,
 size_t limit,int stop,size_t*written,int*stopped){
 using namespace swift_channel;
 if(!w||!x||!n||!out||!written||!stopped||!geometry(d,h)||n>(1u<<24)||limit>65536||stop< -1||stop>255)return 1;
 *written=0;*stopped=0;if(!limit)return 0;
 Layout lo=layout(d,h);Buffer<DState> state;Buffer<uint8_t> gen;Buffer<GenCount> counter;
 if(!state.alloc(1)||!gen.alloc(limit)||!counter.alloc(1))return 3;
 CUDA_TRY(cudaMemset(state.p,0,sizeof(DState)));CUDA_TRY(cudaMemset(counter.p,0,sizeof(GenCount)));
 int rc=chunks(d,h,lo,w,state.p,x,n,nullptr,0);if(rc)return rc;
 GenCount c{};for(size_t i=0;i<limit;){int len=(int)((limit-i)<16?limit-i:16);
  generate_chunk<<<1,256>>>(d,h,lo,w,state.p,gen.p,len,stop,counter.p);CUDA_TRY(cudaGetLastError());
  CUDA_TRY(cudaMemcpy(&c,counter.p,sizeof(c),cudaMemcpyDeviceToHost));if(c.stopped)break;i+=len;
 }
 if(c.written<0||(size_t)c.written>limit)return 5;
 CUDA_TRY(cudaMemcpy(out,gen.p,c.written,cudaMemcpyDeviceToHost));*written=(size_t)c.written;*stopped=c.stopped;return 0;
}
