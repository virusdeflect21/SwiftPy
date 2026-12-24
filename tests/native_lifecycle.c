/* Standalone ASan/UBSan/LSan lifecycle test for the verified CPU baseline.
 * Uses only deterministic generated parameters/data; no Python runtime or model files. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include "swiftpy_cpu.h"
size_t sp_model_param_count(int,int,int,int);
int sp_model_train(int,int,int,int,int,int,const float*,const unsigned char*,const unsigned char*,const unsigned char*,float*,double*);
size_t sp_state_size(void);
int sp_stream(const float*,void*,const uint8_t*,size_t,float*,int);
int sp_generate(const float*,const uint8_t*,size_t,uint8_t*,size_t,int,size_t*);
int sp_tensor_ce(size_t,size_t,const float*,const size_t*,float*,float*);
/* Linker wrappers account for every explicit allocation in the compiled
 * CPU kernels. ASan independently checks use-after-free/double-free/bounds. */
static size_t live_allocations=0;
static int fail_after=0;
void *__real_malloc(size_t);
void *__real_calloc(size_t,size_t);
void __real_free(void*);
static int injected(void){return fail_after>0 && --fail_after==0;}
void *__wrap_malloc(size_t n){if(injected())return NULL;void*p=__real_malloc(n);if(p)live_allocations++;return p;}
void *__wrap_calloc(size_t n,size_t sz){if(injected())return NULL;void*p=__real_calloc(n,sz);if(p)live_allocations++;return p;}
void __wrap_free(void*p){if(p){assert(live_allocations>0);live_allocations--;}__real_free(p);}
static void cycle(int d,int h,int repeats){
 const size_t n=sp_model_param_count(d,h,16,256);assert(n>0);
 uint8_t x[8]={65,66,65,67,68,69,68,70},y[8]={66,65,67,71,69,68,70,72},mask[8]={0,1,1,0,0,1,0,1};
 uint8_t bad[8]={0,0,0,0,0,0,0,0};
 for(int it=0;it<repeats;it++){
  float *p=malloc(n*sizeof(float)),*g=calloc(n,sizeof(float)),*m=calloc(n,sizeof(float)),*v=calloc(n,sizeof(float));
  assert(p&&g&&m&&v);size_t baseline=live_allocations;
  for(size_t i=0;i<n;i++)p[i]=((int)((i*997u+it*61u)%103u)-51)*0.0004f;
  for(int step=1;step<=3;step++){
   double loss=0;assert(!sp_model_train(d,h,16,256,2,4,p,x,y,mask,g,&loss));assert(isfinite(loss));
   double norm=sp_sumsq(n,g);assert(isfinite(norm));assert(!sp_adamw(n,p,g,m,v,.00015f,.9f,.999f,1e-8f,0.,step,1.f));assert(live_allocations==baseline);
  }
  double ignored=0;assert(sp_model_train(d,h,16,256,2,4,p,x,y,bad,g,&ignored)!=0);
  bad[0]=2;assert(sp_model_train(d,h,16,256,2,4,p,x,y,bad,g,&ignored)!=0);bad[0]=0;
  assert(sp_model_train(d,h,16,256,0,4,p,x,y,mask,g,&ignored)!=0);
  for(int fail=1;fail<=3;fail++){
   fail_after=fail;assert(sp_model_train(d,h,16,256,2,4,p,x,y,mask,g,&ignored)==3);fail_after=0;assert(live_allocations==baseline);
  }
  if(d==64){
   void *s=calloc(1,sp_state_size());float *o=malloc(256*4*sizeof(float));uint8_t bytes[3];size_t written=0;assert(s&&o);
   assert(!sp_stream(p,s,x,4,o,1));for(int j=0;j<4*256;j++)assert(isfinite(o[j]));
   assert(!sp_stream(p,s,y+4,4,o,0));assert(sp_generate(p,x,4,bytes,3,-1,&written)==0&&written==3);
   uint8_t prefix[40];for(int j=0;j<40;j++)prefix[j]=(uint8_t)(j+12);
   size_t state_baseline=live_allocations;fail_after=1;assert(!sp_stream(p,s,prefix,40,o,0));fail_after=0;assert(live_allocations==state_baseline);
   free(o);free(s);
  }
  float logits[6]={-2,3,1,2,7,4},dl[6],loss;size_t targets[2]={1,2};assert(!sp_tensor_ce(2,3,logits,targets,dl,&loss)&&isfinite(loss));
  free(v);free(m);free(g);free(p);assert(live_allocations==0);
 }
}
int main(void){cycle(64,229,18);cycle(240,835,7);puts("PASS repeated native CPU lifecycle plus exact allocation and injected failure accounting");return 0;}
