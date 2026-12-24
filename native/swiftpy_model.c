/* Swift Channel: full FP32 forward and reverse pass for masked next-byte NLL.
 * Contiguous B,T row-major raw bytes and mask; each sequence starts from zero.
 * The output loss and gradients are averaged over the nonzero mask entries.
 * Parameter layout follows the original Swift (Relay -> Copy -> Channel) model.
 * All math runs in this C engine; BLAS, when present, is only used for GEMM.
 */
#include "swiftpy_cpu.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "swiftpy_remap.inc"
#include "infer_math.h" /* system libmvec optional, standard C fallback */

enum { E,M1,M2,FL,G0,B0,O0,G1,B1,O1,F,FB,P,W,WB,KW,QW,KB,QB,MW,MB,LG,TP,CW,CB,NP };
#define MAX_WORK_FLOATS ((size_t)134217728) /* 512 MiB per call */
static float sigm(float z) {return .5f*(1.f+tanhf(.5f*z));}
static double softplus(double z) {return fmax(z,0.)+log1p(exp(-fabs(z)));}
static void addbias(float *v,const float *bias,size_t n,size_t c) {
    for(size_t i=0;i<n;i++) for(size_t j=0;j<c;j++)v[i*c+j]+=bias[j];
}
static void sumbias(float *out,const float *v,size_t n,size_t c) {
    for(size_t i=0;i<n;i++)for(size_t j=0;j<c;j++)out[j]+=v[i*c+j];
}
static void normalize(float *v,float *norm,const float *bias,size_t n,size_t c) {
    for(size_t i=0;i<n;i++){float *row=v+i*c;float s=.001f;
        for(size_t j=0;j<c;j++)row[j]+=bias[j];tanh_arr((int)c,row,row);
        for(size_t j=0;j<c;j++)s+=row[j]*row[j];
        s=sqrtf(s);norm[i]=s;for(size_t j=0;j<c;j++)row[j]/=s;
    }
}
static void normback(float *g,const float *v,const float *norm,size_t n,size_t c) {
    for(size_t i=0;i<n;i++){float *row=g+i*c;const float *z=v+i*c;float dot=0,nn=norm[i];
        for(size_t j=0;j<c;j++)dot+=z[j]*row[j];
        for(size_t j=0;j<c;j++){float t=z[j]*nn;row[j]=(row[j]-z[j]*dot)*(1.f-t*t)/nn;}
    }
}
size_t sp_model_param_count(int di,int hi,int ki,int li) {
    if(di<1||hi<1||ki<1||li<1||di>1024||hi>4096||ki>128||li>65536)return 0;
    size_t d=di,h=hi,k=ki,L=li;
    return 256*d+3*d+2*(3*d*d+3*d+d*d)+2*d*h+h+d*256+256+2*d*k+2*k+d+1+L+1+d*16+16;
}
typedef struct {float *raw,*s,*rs,*z;} Stage;
int sp_model_train(int di,int hi,int ki,int li,int bi,int ti,const float *weights,
 const unsigned char *x,const unsigned char *y,const unsigned char *mask,float *grad,double *loss) {
    size_t count=sp_model_param_count(di,hi,ki,li);
    if(!count||bi<1||ti<1||!weights||!x||!y||!mask||!grad||!loss||weights==grad)return 1;
    const size_t d=di,h=hi,k=ki,cap=li,B=bi,T=ti;
    if(T>65536||B>65536/T)return 1;
    const size_t N=B*T,L=T<cap?T:cap, nd=N*d;
    size_t A=0;for(size_t i=0;i<N;i++){if(mask[i]>1)return 1;A+=mask[i];}
    if(!A)return 2;
    /* Params are caller-owned; offsets are exact, not serialized pointers. */
    size_t shape[NP]={256*d,d,d,d,3*d*d,3*d,d*d,3*d*d,3*d,d*d,d*h,h,h*d,d*256,256,d*k,d*k,k,k,d,1,cap,1,d*16,16};
    const float *v[NP];float *g[NP];size_t off=0;
    for(int i=0;i<NP;i++){v[i]=weights+off;g[i]=grad+off;off+=shape[i];}
    if(off!=count)return 1;
    int ret=0;
    int64_t *ids=NULL;unsigned char *gold=NULL;float *arena=NULL;
    size_t it=0;Stage st[2];
    /* Single bounded zeroed allocation for all forward caches and reverse scratch.
       Counts are kept in uint64_t to remain well-defined on 32-bit builds too. */
    uint64_t total=18ull*nd+2ull*N*k+N+ (uint64_t)A*(2*d+2*h+2*k+2*16+256+5+L)+2ull*d+d;
    if(total>MAX_WORK_FLOATS)return 3;
    arena=(float*)calloc((size_t)total,sizeof(float));ids=(int64_t*)malloc(A*sizeof(int64_t));gold=(unsigned char*)malloc(A);
    if(!arena||!ids||!gold){ret=3;goto done;}
    memset(grad,0,count*sizeof(float));
    size_t ap=0;for(size_t i=0;i<N;i++)if(mask[i]){ids[ap]=(int64_t)i;gold[ap++]=y[i];}
    #define BUF(n) (it+=(n),arena+it-(n))
    float *z0=BUF(nd),*J=BUF(nd);
    for(int s=0;s<2;s++){st[s].raw=BUF(3*nd);st[s].s=BUF(nd);st[s].rs=BUF(nd);st[s].z=BUF(nd);}
    float *prior=BUF(nd),*dz=BUF(nd),*drs=BUF(nd),*aux=BUF(nd),
      *key=BUF(N*k),*dk=BUF(N*k),*kn=BUF(N),*zz=BUF(A*d),*yh=BUF(A*d),
      *hh=BUF(A*h),*dh=BUF(A*h),*q=BUF(A*k),*dq=BUF(A*k),*trans=BUF(16*A),*dt=BUF(16*A),
      *logits=BUF(A*256),*qn=BUF(A),*gate=BUF(A),*py=BUF(A),*rc=BUF(A),*dg=BUF(A),
      *att=BUF(A*L),*zero=BUF(d),*dd=BUF(d),*carry=BUF(d);
    if(it!=(size_t)total){ret=1;goto done;}
    #undef BUF
    #define GEM(ta,tb,m,n,kk,a,b,beta,c) do{if(sp_gemm(ta,tb,m,n,kk,1.f,a,b,beta,c)){ret=4;goto done;}}while(0)
    #define ROW(A,i) ((A)+(i)*d)
    /* Three-byte oriented motif, circular shift along features only. */
    for(size_t i=0;i<N;i++){
        const size_t t=i%T;
        const float *e=ROW(v[E],x[i]),*m=t?ROW(v[E],x[i-1]):zero,*l=t>1?ROW(v[E],x[i-2]):zero;
        float *jr=ROW(J,i),*z=ROW(z0,i);
        for(size_t j=0;j<d;j++){size_t a=j?j-1:d-1;jr[j]=(m[j]-l[j])*(e[a]-l[a])-(m[a]-l[a])*(e[j]-l[j]);}tanh_arr((int)d,jr,jr);
        for(size_t j=0;j<d;j++){size_t a=j?j-1:d-1;z[j]=e[j]+m[j]*v[M1][j]+l[j]*v[M2][j]+jr[j]*v[FL][j]-jr[a]*v[FL][a];}tanh_arr((int)d,z,z);
    }
    const float *inp=z0;
    for(int s=0;s<2;s++) {
        int gi=s?G1:G0;Stage c=st[s];GEM(0,0,N,3*d,d,inp,v[gi],0,c.raw);
        const float *bb=v[gi+1];
        for(size_t i=0;i<N;i++){
            float *raw=c.raw+3*d*i,*ss=ROW(c.s,i),*rs=ROW(c.rs,i);const float *prev=i%T?ss-d:zero;
            for(size_t j=0;j<2*d;j++)raw[j]=.5f*(raw[j]+bb[j]);for(size_t j=2*d;j<3*d;j++)raw[j]+=bb[j];tanh_arr((int)(3*d),raw,raw);
            for(size_t j=0;j<d;j++){float w=.5f*(1.f+raw[j]),r=.5f*(1.f+raw[d+j]),val=raw[2*d+j];raw[j]=w;raw[d+j]=r;raw[2*d+j]=val;ss[j]=(1-w)*prev[j]+w*val;rs[j]=r*ss[j];}
        }
        memcpy(c.z,inp,nd*sizeof(float));GEM(0,0,N,d,d,c.rs,v[gi+2],1,c.z);inp=c.z;
    }
    for(size_t b=0;b<B;b++)if(T>1)memcpy(ROW(prior,b*T+1),ROW(inp,b*T),(T-1)*d*sizeof(float));
    GEM(0,0,N,k,d,prior,v[KW],0,key);normalize(key,kn,v[KB],N,k);
    for(size_t i=0;i<A;i++)memcpy(ROW(zz,i),ROW(inp,(size_t)ids[i]),d*sizeof(float));
    GEM(0,0,A,k,d,zz,v[QW],0,q);normalize(q,qn,v[QB],A,k);
    GEM(0,0,A,1,d,zz,v[MW],0,gate);GEM(0,0,A,16,d,zz,v[CW],0,trans);
    for(size_t i=0;i<A;i++){gate[i]+=v[MB][0];for(size_t j=0;j<16;j++)trans[16*i+j]=.0001f+.9998f*sigm(trans[16*i+j]+v[CB][j]);}
    float temp=sigm(v[TP][0]),scale=1.f+19.f*temp;
    remap_target32(T,k,L,A,key,q,x,ids,gold,v[LG],scale,trans,att,py);
    GEM(0,0,A,h,d,zz,v[F],0,hh);
    for(size_t i=0;i<A;i++)for(size_t j=0;j<h;j++)hh[i*h+j]=fmaxf(hh[i*h+j]+v[FB][j],0);
    memcpy(yh,zz,A*d*sizeof(float));GEM(0,0,A,d,h,hh,v[P],1,yh);
    GEM(0,0,A,256,d,yh,v[W],0,logits);addbias(logits,v[WB],A,256);
    double lsum=0;float invA=1.f/(float)A;
    for(size_t i=0;i<A;i++){
        float *lr=logits+256*i,ma=lr[0];for(int j=1;j<256;j++)ma=fmaxf(lr[j],ma);
        double sel=(double)lr[gold[i]]-(double)ma,den=0;
        for(int j=0;j<256;j++)lr[j]-=ma;exp_arr(256,lr,lr);for(int j=0;j<256;j++)den+=lr[j];
        double la=sel-log(den)-softplus(gate[i]),lb=log((double)py[i])-softplus(-gate[i]);
        double mx=fmax(la,lb),mix=mx+log(exp(la-mx)+exp(lb-mx));
        if(!isfinite(mix)){ret=5;goto done;}
        float rg=(float)(exp(la-mix)/A);rc[i]=(float)(exp(lb-mix)/A);dg[i]=sigm(gate[i])*invA-rc[i];lsum-=mix;
        for(int j=0;j<256;j++)lr[j]=rg*((float)(lr[j]/den)-(j==gold[i]));
    }
    *loss=lsum/A;
    /* Sparse rows for LM head and predictor, full rows for all tape keys. */
    GEM(1,0,d,256,A,yh,logits,0,g[W]);sumbias(g[WB],logits,A,256);
    GEM(0,1,A,d,256,logits,v[W],0,yh);GEM(1,0,h,d,A,hh,yh,0,g[P]);GEM(0,1,A,h,d,yh,v[P],0,dh);
    for(size_t i=0;i<A*h;i++)dh[i]*=(hh[i]>0);
    GEM(1,0,d,h,A,zz,dh,0,g[F]);sumbias(g[FB],dh,A,h);
    float ds=0;
    remap_reverse32(T,k,L,A,key,q,x,ids,gold,scale,trans,att,py,rc,dk,dq,g[LG],&ds,dt);
    for(size_t i=0;i<16*A;i++){float u=(trans[i]-.0001f)/.9998f;dt[i]*=.9998f*u*(1.f-u);}
    g[TP][0]=ds*19.f*temp*(1.f-temp);normback(dk,key,kn,N,k);normback(dq,q,qn,A,k);
    GEM(1,0,d,k,N,prior,dk,0,g[KW]);sumbias(g[KB],dk,N,k);
    GEM(1,0,d,k,A,zz,dq,0,g[QW]);sumbias(g[QB],dq,A,k);
    GEM(1,0,d,16,A,zz,dt,0,g[CW]);sumbias(g[CB],dt,A,16);
    GEM(1,0,d,1,A,zz,dg,0,g[MW]);for(size_t i=0;i<A;i++)g[MB][0]+=dg[i];
    GEM(0,1,A,d,h,dh,v[F],1,yh);GEM(0,1,A,d,k,dq,v[QW],1,yh);GEM(0,1,A,d,16,dt,v[CW],1,yh);
    for(size_t i=0;i<A;i++){float *out=ROW(dz,(size_t)ids[i]);for(size_t j=0;j<d;j++)out[j]=yh[i*d+j]+dg[i]*v[MW][j];}
    GEM(0,1,N,d,k,dk,v[KW],0,aux);
    for(size_t i=0;i<N;i++)if(i%T){for(size_t j=0;j<d;j++)dz[(i-1)*d+j]+=aux[i*d+j];}
    for(int s=1;s>=0;s--){
        int gi=s?G1:G0;Stage c=st[s];const float *zi=s?st[0].z:z0;
        GEM(1,0,d,d,N,c.rs,dz,0,g[gi+2]);GEM(0,1,N,d,d,dz,v[gi+2],0,drs);
        for(size_t b=0;b<B;b++){
            memset(carry,0,sizeof(float)*d);for(size_t rt=T;rt>0;rt--){size_t t=rt-1,i=b*T+t;
                float *r=c.raw+i*d*3,*ss=ROW(c.s,i),*dsr=ROW(drs,i);const float *ps=t?ss-d:zero;
                for(size_t j=0;j<d;j++){float w=r[j],rd=r[d+j],val=r[2*d+j],dsj=carry[j]+dsr[j]*rd;
                    r[j]=dsj*(val-ps[j])*w*(1.f-w);r[d+j]=dsr[j]*ss[j]*rd*(1.f-rd);
                    r[2*d+j]=dsj*w*(1.f-val*val);carry[j]=dsj*(1.f-w);}
            }
        }
        GEM(1,0,d,3*d,N,zi,c.raw,0,g[gi]);sumbias(g[gi+1],c.raw,N,3*d);
        GEM(0,1,N,d,3*d,c.raw,v[gi],1,dz);
    }
    /* Adjoint of the circular feature shift and two temporal embedding shifts. */
    for(size_t i=0;i<N;i++){
        size_t t=i%T;const float *e=ROW(v[E],x[i]),*m=t?ROW(v[E],x[i-1]):zero,*l=t>1?ROW(v[E],x[i-2]):zero,*jr=ROW(J,i);
        float *dv=ROW(dz,i),*ge=ROW(g[E],x[i]);const float *z=ROW(z0,i);
        for(size_t j=0;j<d;j++)dv[j]*=1.f-z[j]*z[j];
        for(size_t j=0;j<d;j++){size_t next=j+1==d?0:j+1;float df=dv[j]-dv[next];dd[j]=df*v[FL][j]*(1.f-jr[j]*jr[j]);g[FL][j]+=df*jr[j];g[M1][j]+=dv[j]*m[j];g[M2][j]+=dv[j]*l[j];}
        for(size_t j=0;j<d;j++){size_t prev=j?j-1:d-1,next=j+1==d?0:j+1;
            float gu=dd[j]*(e[prev]-l[prev])-dd[next]*(e[next]-l[next]),gv=dd[next]*(m[next]-l[next])-dd[j]*(m[prev]-l[prev]);
            ge[j]+=dv[j]+gv;
            if(t)g[E][(size_t)x[i-1]*d+j]+=dv[j]*v[M1][j]+gu;
            if(t>1)g[E][(size_t)x[i-2]*d+j]+=dv[j]*v[M2][j]-gu-gv;
        }
    }
    #undef GEM
    #undef ROW
done:
    free(arena);free(ids);free(gold);return ret;
}
