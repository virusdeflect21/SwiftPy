/* Linux/glibc libmvec optional; baseline x86-64/scalar C is the fallback.
 * We call platform vector expf/tanhf (without -ffast-math or approximate tables).
 * -ffp-contract=off preserves dot/GEMV accumulation order in optimized source. */
#ifndef VORTEX_MATH_OPS_H
#define VORTEX_MATH_OPS_H
#if defined(MVEC)
#if defined(__AVX2__)
typedef float Pack __attribute__((vector_size(32)));
#define WIDTH 8
#define VEXP _ZGVdN8v_expf
#define VTANH _ZGVdN8v_tanhf
#else
typedef float Pack __attribute__((vector_size(16)));
#define WIDTH 4
#define VEXP _ZGVbN4v_expf
#define VTANH _ZGVbN4v_tanhf
#endif
extern Pack VEXP(Pack);
extern Pack VTANH(Pack);
#define MAKE_OP(NAME,LIBC,VL) static inline void NAME(int n,const float*x,float*y){int i=0;for(;i+WIDTH<=n;i+=WIDTH){Pack v;memcpy(&v,x+i,sizeof v);v=VL(v);memcpy(y+i,&v,sizeof v);}for(;i<n;i++)y[i]=LIBC(x[i]);}
#else
#define MAKE_OP(NAME,LIBC,VL) static inline void NAME(int n,const float*x,float*y){for(int i=0;i<n;i++)y[i]=LIBC(x[i]);}
#endif
MAKE_OP(exp_arr,expf,VEXP)
MAKE_OP(tanh_arr,tanhf,VTANH)
#endif
