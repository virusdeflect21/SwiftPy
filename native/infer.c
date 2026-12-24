/* Adapted from Swift 1M verified FP32 C inference. No mutable global model. */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdlib.h>
#include "infer_math.h"
#define CHANNEL
#define COPY
#if !defined(SP_D) || !defined(SP_H) || !defined(SP_N)
#error geometry required
#endif
enum {D=SP_D,H=SP_H,V=256,N=SP_N,K=16,CAP=256};
typedef struct {float E[V][D],m1[D],m2[D],flux[D];struct{float G[D][3*D],B[3*D],O[D][D];} sweep[2];float F[D][H],fb[H],P[H][D],W[D][V],b[V];
#ifdef COPY
   float keyW[D][K],queryW[D][K],keyb[K],queryb[K],mixW[D],mixb[1],lag[CAP],temperature[1];
#if defined(CHANNEL)
   float channelW[D][16],channelb[16];
#endif
#endif
}Weights;
typedef struct{float last[2][D],s[2][D];
#ifdef COPY
  float prior[D],key[K][CAP];uint8_t bytes[CAP];uint32_t pos,count;
#endif
}State;
_Static_assert(sizeof(Weights)==N*sizeof(float),"float model geometry");
static float sig(float x){return .5f*(1+tanhf(.5f*x));}
static void addmm(int n,int m,const float*restrict x,const float*restrict a,float*restrict y){
 for(int i=0;i<n;i++){float b=x[i];const float*restrict r=a+(size_t)i*m;for(int j=0;j<m;j++)y[j]+=b*r[j];}
}
#ifdef COPY
static void norm(float*x){tanh_arr(K,x,x);float v=.001f;for(int i=0;i<K;i++){v+=x[i]*x[i];}v=sqrtf(v);for(int i=0;i<K;i++)x[i]/=v;}
#endif
static void consume(const Weights *wp, State*s,unsigned char byte,float*z){
#ifdef COPY
 float kk[K];memcpy(kk,wp->keyb,sizeof wp->keyb);addmm(D,K,s->prior,&wp->keyW[0][0],kk);norm(kk);for(int k=0;k<K;k++)s->key[k][s->pos]=kk[k];s->bytes[s->pos]=byte;s->pos=(s->pos+1)&(CAP-1);if(s->count<CAP)s->count++;
#endif
 const float*e=wp->E[byte],*l=s->last[0],*m=s->last[1];float J[D];
 for(int i=0;i<D;i++){int j=i?i-1:D-1;J[i]=(m[i]-l[i])*(e[j]-l[j])-(m[j]-l[j])*(e[i]-l[i]);}
 tanh_arr(D,J,J);for(int i=0;i<D;i++)J[i]*=wp->flux[i];
 for(int i=0;i<D;i++){int j=i?i-1:D-1;z[i]=e[i]+m[i]*wp->m1[i]+l[i]*wp->m2[i]+J[i]-J[j];}tanh_arr(D,z,z);
 memcpy(s->last[0],s->last[1],D*sizeof(float));memcpy(s->last[1],e,D*sizeof(float));
 for(int j=0;j<2;j++){float g[3*D],rs[D];memcpy(g,wp->sweep[j].B,sizeof g);addmm(D,3*D,z,&wp->sweep[j].G[0][0],g);
 for(int i=0;i<2*D;i++)g[i]*=.5f; tanh_arr(3*D,g,g);
 for(int i=0;i<D;i++){float a=.5f*(1+g[i]),r=.5f*(1+g[D+i]),v=g[2*D+i];s->s[j][i]=(1-a)*s->s[j][i]+a*v;rs[i]=r*s->s[j][i];}
 addmm(D,D,rs,&wp->sweep[j].O[0][0],z);}
#ifdef COPY
 memcpy(s->prior,z,D*sizeof(float));
#endif
}
#ifdef COPY
static float softplus(float x){return fmaxf(x,0)+log1pf(expf(-fabsf(x)));}
static float logadd(float a,float b){float mx=fmaxf(a,b);return mx+log1pf(expf(-fabsf(a-b)));}
#endif
static int readout(const Weights *wp, const State*s,const float*z,float*o,int want_greedy){
 float h[H],y[D];memcpy(h,wp->fb,sizeof h);addmm(D,H,z,&wp->F[0][0],h);for(int i=0;i<H;i++)if(h[i]<0)h[i]=0;memcpy(y,z,sizeof y);addmm(H,D,h,&wp->P[0][0],y);memcpy(o,wp->b,V*sizeof(float));addmm(D,V,y,&wp->W[0][0],o);
#ifdef COPY
 float q[K],scores[CAP],cpy[V]={0},mx=-INFINITY,den=0,sc=1+19*sig(wp->temperature[0]),g=wp->mixb[0];memcpy(q,wp->queryb,sizeof q);addmm(D,K,z,&wp->queryW[0][0],q);norm(q);
 // Physical-slot dot products with serial inner-K accumulations across SIMD lanes.
 unsigned len=s->count;float dots[CAP]={0};
 for(int k=0;k<K;k++){float qk=q[k];for(unsigned j=0;j<len;j++)dots[j]+=s->key[k][j]*qk;}
 for(unsigned a=0;a<len;a++){unsigned j=(s->pos-1-a)&(CAP-1);float t=dots[j]*sc+wp->lag[a];scores[a]=t;mx=fmaxf(mx,t);}
 for(unsigned a=0;a<len;a++)scores[a]-=mx;
 exp_arr(len,scores,scores);
 for(unsigned a=0;a<len;a++)den+=scores[a];
 for(unsigned a=0;a<len;a++){unsigned j=(s->pos-1-a)&(CAP-1);cpy[s->bytes[j]]+=scores[a]/den;}
#if defined(CHANNEL)
 // Eight generic binary-coordinate transitions with learned context gates.
 float cg[16];memcpy(cg,wp->channelb,sizeof cg);addmm(D,16,z,&wp->channelW[0][0],cg);
 for(int i=0;i<16;i++)cg[i]*=.5f;tanh_arr(16,cg,cg);
 for(int i=0;i<16;i++)cg[i]=.0001f+.9998f*.5f*(1+cg[i]);
 for(int i=0;i<8;i++){int W=1<<i;float u=cg[i],v=cg[8+i];for(int j=0;j<V;j+=2*W)for(int k=0;k<W;k++){float x=cpy[j+k],y=cpy[j+k+W];cpy[j+k]=(1-u)*x+v*y;cpy[j+k+W]=u*x+(1-v)*y;}}
#endif

 for(int i=0;i<D;i++)g+=z[i]*wp->mixW[i];
 mx=o[0];for(int i=1;i<V;i++)if(o[i]>mx)mx=o[i];
 float ge[V];for(int i=0;i<V;i++)ge[i]=o[i]-mx;exp_arr(V,ge,ge);
 den=0;for(int i=0;i<V;i++)den+=ge[i];
 float logden=logf(den),lg=-softplus(-g),ln=-softplus(g);
 if(want_greedy){
   // Argmax of the SAME generator/copy mixture in probability space.
   // If the top values are close, apply the original log readout below (tie order).
   float wg=expf(ln)/den,wc=expf(lg),best=-1.0f,second=-1.0f;int arg=0;
   for(int i=0;i<V;i++){float p=wg*ge[i]+wc*cpy[i];if(p>best){second=best;best=p;arg=i;}else if(p>second)second=p;}
   if(best-second>best*1e-4f)return arg;
 }
 for(int i=0;i<V;i++){float x=o[i]-mx-logden+ln;o[i]=cpy[i]>0?logadd(x,logf(cpy[i])+lg):x;}
#else
 (void)s;
#endif
 int bi=0; if(want_greedy)for(int i=1;i<V;i++)if(o[i]>o[bi])bi=i;return bi;
}

#include "sp_prefill.inc"

size_t sp_state_size(void){return sizeof(State);}
int sp_stream(const float*weights, State*s,const uint8_t*x,size_t n,float*out,int all){
 if(!weights||!s||!x||!out||!n)return -1;
 const Weights *wp=(const Weights*)weights; float z[D];
 if(!all && n>=32 && !sp_prefill_body(wp,s,x,n,z)){readout(wp,s,z,out,0);return 0;}
 for(size_t i=0;i<n;i++){consume(wp,s,x[i],z);if(all || i+1==n)readout(wp,s,z,all?out+i*V:out,0);}
 return 0;
}
int sp_generate(const float*weights,const uint8_t*x,size_t n,uint8_t*out,size_t limit,int stop,size_t*written){
 if(!weights||!x||!n||!out||!written)return -1;
 State s={0}; const Weights *wp=(const Weights*)weights;float z[D],o[V];*written=0;
 if(n<32 || sp_prefill_body(wp,&s,x,n,z))for(size_t i=0;i<n;i++)consume(wp,&s,x[i],z);
 for(size_t i=0;i<limit;i++){int b=readout(wp,&s,z,o,1);if(b==stop)return 1;out[(*written)++]=(uint8_t)b;consume(wp,&s,(uint8_t)b,z);}
 return 0;
}
