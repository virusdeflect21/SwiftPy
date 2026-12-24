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
 for(size_t lag=0;lag<n;lag++)out[lag]/=tot;for(size_t lag=n;lag<L;lag++)out[lag]=0; return n;}

IMPL(float,32,expf)
#undef IMPL
