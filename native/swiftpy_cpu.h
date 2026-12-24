#ifndef SWIFTPY_CPU_H
#define SWIFTPY_CPU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI v1, all buffers native-endian contiguous FP32; caller owns storage. */
enum { SP_OK=0, SP_EINVAL=1, SP_ERANGE=2, SP_ENULL=3, SP_EALIAS=4 };
int sp_abi(void);
const char *sp_backend(void);
int sp_gemm(int trans_a,int trans_b,size_t m,size_t n,size_t k,float alpha,
            const float *a,const float *b,float beta,float *out);
double sp_sumsq(size_t n,const float *x);
int sp_sgd(size_t n,float *p,const float *g,float lr,float decay,float grad_scale);
int sp_adamw(size_t n,float *p,const float *g,float *m,float *v,float lr,
             float beta1,float beta2,float eps,float decay,uint64_t step,float grad_scale);
#ifdef __cplusplus
}
#endif
#endif
