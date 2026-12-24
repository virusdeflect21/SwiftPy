/* Bounded byte-tape content read. No future positions; no answer-specific branches
   except the usual target likelihood in the backward/forward training path.
   Keys, queries, mixture, lag preference are all learned by the host model. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#define IMPL(TY,S,EXP) \
static size_t probs##S(size_t T,size_t K,size_t L,size_t idx,const TY *key,const TY*q,const TY*rb,TY scale, TY*out){ \
 size_t t=idx%T,n=t+1<L?t+1:L; TY mx=-(TY)INFINITY,tot=0;for(size_t lag=0;lag<n;lag++){const TY*k=key+(idx-lag)*K;TY d=0;for(size_t i=0;i<K;i++)d+=q[i]*k[i];TY z=scale*d+rb[lag];out[lag]=z;if(z>mx)mx=z;} \
 for(size_t lag=0;lag<n;lag++){out[lag]=EXP(out[lag]-mx);tot+=out[lag];} \
 for(size_t lag=0;lag<n;lag++)out[lag]/=tot;for(size_t lag=n;lag<L;lag++)out[lag]=0; return n;} \
void target##S(size_t T,size_t K,size_t L,size_t A,const TY*key,const TY*queries,const uint8_t*bytes,const int64_t*idx,const uint8_t*gold,const TY*rb,TY scale,TY*att,TY*py){ \
 for(size_t a=0;a<A;a++){size_t n=probs##S(T,K,L,(size_t)idx[a],key,queries+a*K,rb,scale,att+a*L);TY p=0;for(size_t lag=0;lag<n;lag++)if(bytes[idx[a]-lag]==gold[a])p+=att[a*L+lag];py[a]=p;}} \
void distribution##S(size_t T,size_t K,size_t L,size_t A,const TY*key,const TY*queries,const uint8_t*bytes,const int64_t*idx,const TY*rb,TY scale,TY*dist){ \
 TY w[L];for(size_t a=0;a<A;a++){size_t n=probs##S(T,K,L,(size_t)idx[a],key,queries+a*K,rb,scale,w);TY*row=dist+a*256;memset(row,0,256*sizeof(TY));for(size_t lag=0;lag<n;lag++)row[bytes[idx[a]-lag]]+=w[lag];}} \
void reverse##S(size_t T,size_t K,size_t L,size_t A,const TY*key,const TY*queries,const uint8_t*bytes,const int64_t*idx,const uint8_t*gold,TY scale,const TY*att,const TY*py,const TY*resp,TY*dkey,TY*dquery,TY*drb,TY*dscale){ \
 TY ds=0;for(size_t a=0;a<A;a++){size_t t=(size_t)idx[a]%T,n=t+1<L?t+1:L;TY*dq=dquery+a*K;const TY*q=queries+a*K;TY rc=resp[a];if(!(rc>0&&py[a]>0))continue; \
 for(size_t lag=0;lag<n;lag++){size_t j=(size_t)idx[a]-lag;TY v=att[a*L+lag];TY gp=rc*v;if(bytes[j]==gold[a])gp-=rc*(v/py[a]);const TY*k=key+j*K;TY*dk=dkey+j*K;TY dot=0;for(size_t i=0;i<K;i++){dot+=q[i]*k[i];dq[i]+=gp*scale*k[i];dk[i]+=gp*scale*q[i];}ds+=gp*dot;drb[lag]+=gp;}}dscale[0]=ds;} 
IMPL(float,32,expf)
IMPL(double,64,exp)
