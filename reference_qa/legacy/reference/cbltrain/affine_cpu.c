/* Independent lane diagonal affine forward/adjoint. No fast-math, no OpenMP.
 * Pairwise-disjoint writable inputs/outputs enforced by the Python wrapper.
 * First work unit of forward: 2 scalar FLOPs per state lane. Reverse: 3.
 */
#include <stddef.h>
#define DEF(TYPE,SFX) \
void forward##SFX(size_t B,size_t T,size_t M,const TYPE *restrict a, \
  const TYPE *restrict u,const TYPE *restrict s0,TYPE *restrict y){ \
  for(size_t b=0;b<B;b++) for(size_t t=0;t<T;t++){ \
    size_t o=(b*T+t)*M;const TYPE *s=t?y+o-M:s0+b*M; \
    for(size_t m=0;m<M;m++) y[o+m]=a[o+m]*s[m]+u[o+m]; \
  } \
} \
void reverse##SFX(size_t B,size_t T,size_t M,const TYPE *restrict a, \
  const TYPE *restrict y,const TYPE *restrict s0,const TYPE *restrict g, \
  TYPE *restrict da,TYPE *restrict du,TYPE *restrict ds){ \
  for(size_t b=0;b<B;b++){ TYPE *r=ds+b*M; \
    for(size_t m=0;m<M;m++) r[m]=0; \
    for(size_t t=T;t-->0;){ size_t o=(b*T+t)*M;const TYPE *s=t?y+o-M:s0+b*M; \
      for(size_t m=0;m<M;m++){TYPE v=g[o+m]+r[m];du[o+m]=v;da[o+m]=s[m]*v;r[m]=a[o+m]*v;} \
    } \
  } \
}
DEF(float,32)
DEF(double,64)
#include <stdint.h>
#define SCATTER(TYPE,SFX) \
void scat##SFX(size_t n,size_t d,size_t stride,const intptr_t *restrict ids, \
    const TYPE *restrict g, TYPE *restrict out) { \
    for(size_t j=0;j<n;j++){ TYPE *dst=out+(size_t)ids[j]*stride; \
        for(size_t k=0;k<d;k++) dst[k]+=g[j*d+k]; \
    } \
}
SCATTER(float,32)
SCATTER(double,64)
