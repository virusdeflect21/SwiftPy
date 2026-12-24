/* SwiftPy CPU ABI v1. Single-threaded normal path; no allocator or worker pool.
   Optional system CBLAS is chosen at build time. Never loads Python or NumPy. */
#include "swiftpy_cpu.h"
#include <math.h>
#include <limits.h>
#include <string.h>
#include <stddef.h>
#if defined(SP_CBLAS)
#include <cblas.h>
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(SP_PORTABLE) && !defined(SP_CBLAS)
#define SP_X86 1
#include <immintrin.h>
#endif

#define KC 128
#define NC 128
#define MR 6
#define NR 16
#define MN(a,b) ((a)<(b)?(a):(b))
static int valid_n(size_t n) {return n<=((size_t)PTRDIFF_MAX)/sizeof(float);}
static int shape2(size_t a,size_t b) {return b==0 || a<=((size_t)PTRDIFF_MAX/sizeof(float))/b;}
static int overlap(const float *a,size_t na,const float *b,size_t nb) {
    if(!na||!nb) return 0;
    const uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=y?y-x<na*sizeof(float):x-y<nb*sizeof(float);
}
int sp_abi(void){return 1;}
static int mode(void) {
#ifdef SP_X86
    if(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) return 2;
    if(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return 1;
#endif
    return 0;
}
const char *sp_backend(void){
#ifdef SP_CBLAS
    return "CBLAS (external)";
#else
    return mode()==2?"SwiftPy packed GEMM AVX512/FMA":mode()?"SwiftPy packed GEMM AVX2/FMA":"SwiftPy packed GEMM portable";
#endif
}
static void smallmm(int ta,int tb,size_t m,size_t n,size_t k,float alpha,const float*a,const float*b,float beta,float*c){
    /* Unpacked path for scalar outputs, skinny vectors, and short batches. */
    for(size_t i=0;i<m;i++){
        float *o=c+i*n;
        if(beta==0) memset(o,0,n*sizeof(float)); else if(beta!=1) for(size_t j=0;j<n;j++)o[j]*=beta;
        if(tb || n==1) {
            for(size_t j=0;j<n;j++){
                float v=0;const float *bj=tb?b+j*k:b+j;
                for(size_t p=0;p<k;p++)v+=(ta?a[p*m+i]:a[i*k+p])*(tb?bj[p]:bj[p*n]);
                o[j]+=alpha*v;
            }
        } else {
            for(size_t p=0;p<k;p++){
                float v=alpha*(ta?a[p*m+i]:a[i*k+p]);const float *bp=b+p*n;
                for(size_t j=0;j<n;j++)o[j]+=v*bp[j];
            }
        }
    }
}
static void tile_plain(size_t kk,const float*restrict a,const float*restrict b,float*restrict c,size_t ld,size_t rows,size_t cols,float beta) {
    float z[MR][NR]={0};
    for(size_t p=0;p<kk;p++)
        for(size_t i=0;i<rows;i++)
            for(size_t j=0;j<cols;j++)z[i][j]+=a[p*MR+i]*b[p*NR+j];
    for(size_t i=0;i<rows;i++)
        for(size_t j=0;j<cols;j++)c[i*ld+j]=beta==0?z[i][j]:(z[i][j]+beta*c[i*ld+j]);
}
#ifdef SP_X86
__attribute__((target("avx2,fma"))) static void tile_avx2(size_t K,const float *restrict a,const float *restrict b,float*restrict c,size_t ld,size_t rows,size_t cols,float beta){
    __m256 c00=_mm256_setzero_ps(), c01=c00,c10=c00,c11=c00,c20=c00,c21=c00,c30=c00,c31=c00,c40=c00,c41=c00,c50=c00,c51=c00;
    for(size_t p=0;p<K;p++){
        const __m256 b0=_mm256_loadu_ps(b),b1=_mm256_loadu_ps(b+8);
#define DO(I) {__m256 av=_mm256_broadcast_ss(a+I);c##I##0=_mm256_fmadd_ps(av,b0,c##I##0);c##I##1=_mm256_fmadd_ps(av,b1,c##I##1);}
        DO(0);DO(1);DO(2);DO(3);DO(4);DO(5);
#undef DO
        a+=MR;b+=NR;
    }
    __m256 cv[MR][2]={{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51}};
    if(cols==NR){
        for(size_t i=0;i<rows;i++){
            float *o=c+ld*i;__m256 lo=cv[i][0],hi=cv[i][1];
            if(beta==1){lo=_mm256_add_ps(lo,_mm256_loadu_ps(o));hi=_mm256_add_ps(hi,_mm256_loadu_ps(o+8));}
            else if(beta!=0){__m256 bs=_mm256_set1_ps(beta);lo=_mm256_fmadd_ps(bs,_mm256_loadu_ps(o),lo);hi=_mm256_fmadd_ps(bs,_mm256_loadu_ps(o+8),hi);}
            _mm256_storeu_ps(o,lo);_mm256_storeu_ps(o+8,hi);
        }
    } else {
        float tmp[NR];
        for(size_t i=0;i<rows;i++){
            _mm256_storeu_ps(tmp,cv[i][0]);_mm256_storeu_ps(tmp+8,cv[i][1]);
            for(size_t j=0;j<cols;j++)c[i*ld+j]=beta==0?tmp[j]:(tmp[j]+beta*c[i*ld+j]);
        }
    }
}
__attribute__((target("avx512f,fma"))) static void tile_avx512(size_t K,const float *restrict a,const float *restrict b,float*restrict c,size_t ld,size_t rows,size_t cols,float beta){
    __m512 c00=_mm512_setzero_ps(),c01=c00,c10=c00,c11=c00,c20=c00,c21=c00,c30=c00,c31=c00,c40=c00,c41=c00,c50=c00,c51=c00;
    for(size_t p=0;p<K;p++){
        const __m512 b0=_mm512_loadu_ps(b),b1=_mm512_loadu_ps(b+16);
#define DO(I) {__m512 av=_mm512_set1_ps(a[I]); c##I##0=_mm512_fmadd_ps(av,b0,c##I##0); c##I##1=_mm512_fmadd_ps(av,b1,c##I##1);}
        DO(0);DO(1);DO(2);DO(3);DO(4);DO(5);
#undef DO
        a+=MR;b+=32;
    }
    __m512 cv[MR][2]={{c00,c01},{c10,c11},{c20,c21},{c30,c31},{c40,c41},{c50,c51}};
    const __m512 vb=_mm512_set1_ps(beta);
    if(cols==32){
        for(size_t i=0;i<rows;i++){
            float *o=c+ld*i;__m512 lo=cv[i][0],hi=cv[i][1];
            if(beta==1){lo=_mm512_add_ps(lo,_mm512_loadu_ps(o));hi=_mm512_add_ps(hi,_mm512_loadu_ps(o+16));}
            else if(beta!=0){lo=_mm512_fmadd_ps(vb,_mm512_loadu_ps(o),lo);hi=_mm512_fmadd_ps(vb,_mm512_loadu_ps(o+16),hi);}
            _mm512_storeu_ps(o,lo);_mm512_storeu_ps(o+16,hi);
        }
    } else {
        for(size_t i=0;i<rows;i++){
            float *o=c+ld*i;
            __mmask16 lm=cols>=16?0xffff:(1u<<cols)-1u;__m512 lo=cv[i][0];
            if(beta!=0)lo=_mm512_fmadd_ps(vb,_mm512_maskz_loadu_ps(lm,o),lo);
            _mm512_mask_storeu_ps(o,lm,lo);
            if(cols>16){__mmask16 hm=(1u<<(cols-16))-1u;__m512 hi=cv[i][1];
                if(beta!=0)hi=_mm512_fmadd_ps(vb,_mm512_maskz_loadu_ps(hm,o+16),hi);
                _mm512_mask_storeu_ps(o+16,hm,hi);}
        }
    }
}
#endif
#define MRD 8
#define NRD 48
#ifdef SP_X86
__attribute__((target("avx512f,fma"))) static void directnn(int ta,size_t m,size_t n,size_t k,float alpha,const float*a,const float*b,float beta,float*c) {
 const size_t kd=240;for(size_t pc=0;pc<k;pc+=kd){size_t len=MN(kd,k-pc);float be=pc?1:beta;
 for(size_t j=0;j<n;j+=48){size_t cols=MN((size_t)48,n-j); __mmask16 masks[3];for(int v=0;v<3;v++)masks[v]=cols>=16u*v+16?0xffff:cols<=16u*v?0:(1u<<(cols-16u*v))-1;
 for(size_t i=0;i<m;i+=8){size_t rows=MN((size_t)8,m-i);
__m512 z0_0=_mm512_setzero_ps(),z0_1=_mm512_setzero_ps(),z0_2=_mm512_setzero_ps(),z1_0=_mm512_setzero_ps(),z1_1=_mm512_setzero_ps(),z1_2=_mm512_setzero_ps(),z2_0=_mm512_setzero_ps(),z2_1=_mm512_setzero_ps(),z2_2=_mm512_setzero_ps(),z3_0=_mm512_setzero_ps(),z3_1=_mm512_setzero_ps(),z3_2=_mm512_setzero_ps(),z4_0=_mm512_setzero_ps(),z4_1=_mm512_setzero_ps(),z4_2=_mm512_setzero_ps(),z5_0=_mm512_setzero_ps(),z5_1=_mm512_setzero_ps(),z5_2=_mm512_setzero_ps(),z6_0=_mm512_setzero_ps(),z6_1=_mm512_setzero_ps(),z6_2=_mm512_setzero_ps(),z7_0=_mm512_setzero_ps(),z7_1=_mm512_setzero_ps(),z7_2=_mm512_setzero_ps();
size_t ss=ta?m:1;
const float*a0=ta?a+pc*m+i+MN(rows-1,0u):a+(i+MN(rows-1,0u))*k+pc;const float*a1=ta?a+pc*m+i+MN(rows-1,1u):a+(i+MN(rows-1,1u))*k+pc;const float*a2=ta?a+pc*m+i+MN(rows-1,2u):a+(i+MN(rows-1,2u))*k+pc;const float*a3=ta?a+pc*m+i+MN(rows-1,3u):a+(i+MN(rows-1,3u))*k+pc;const float*a4=ta?a+pc*m+i+MN(rows-1,4u):a+(i+MN(rows-1,4u))*k+pc;const float*a5=ta?a+pc*m+i+MN(rows-1,5u):a+(i+MN(rows-1,5u))*k+pc;const float*a6=ta?a+pc*m+i+MN(rows-1,6u):a+(i+MN(rows-1,6u))*k+pc;const float*a7=ta?a+pc*m+i+MN(rows-1,7u):a+(i+MN(rows-1,7u))*k+pc;const float *br=b+pc*n+j;for(size_t pp=0;pp<len;pp++){
__m512 b0=masks[0]?_mm512_maskz_loadu_ps(masks[0],br+0):_mm512_setzero_ps();
__m512 b1=masks[1]?_mm512_maskz_loadu_ps(masks[1],br+16):_mm512_setzero_ps();
__m512 b2=masks[2]?_mm512_maskz_loadu_ps(masks[2],br+32):_mm512_setzero_ps();
{__m512 aa=_mm512_set1_ps(*a0);z0_0=_mm512_fmadd_ps(aa,b0,z0_0);z0_1=_mm512_fmadd_ps(aa,b1,z0_1);z0_2=_mm512_fmadd_ps(aa,b2,z0_2);if(pp+1<len)a0+=ss;}
{__m512 aa=_mm512_set1_ps(*a1);z1_0=_mm512_fmadd_ps(aa,b0,z1_0);z1_1=_mm512_fmadd_ps(aa,b1,z1_1);z1_2=_mm512_fmadd_ps(aa,b2,z1_2);if(pp+1<len)a1+=ss;}
{__m512 aa=_mm512_set1_ps(*a2);z2_0=_mm512_fmadd_ps(aa,b0,z2_0);z2_1=_mm512_fmadd_ps(aa,b1,z2_1);z2_2=_mm512_fmadd_ps(aa,b2,z2_2);if(pp+1<len)a2+=ss;}
{__m512 aa=_mm512_set1_ps(*a3);z3_0=_mm512_fmadd_ps(aa,b0,z3_0);z3_1=_mm512_fmadd_ps(aa,b1,z3_1);z3_2=_mm512_fmadd_ps(aa,b2,z3_2);if(pp+1<len)a3+=ss;}
{__m512 aa=_mm512_set1_ps(*a4);z4_0=_mm512_fmadd_ps(aa,b0,z4_0);z4_1=_mm512_fmadd_ps(aa,b1,z4_1);z4_2=_mm512_fmadd_ps(aa,b2,z4_2);if(pp+1<len)a4+=ss;}
{__m512 aa=_mm512_set1_ps(*a5);z5_0=_mm512_fmadd_ps(aa,b0,z5_0);z5_1=_mm512_fmadd_ps(aa,b1,z5_1);z5_2=_mm512_fmadd_ps(aa,b2,z5_2);if(pp+1<len)a5+=ss;}
{__m512 aa=_mm512_set1_ps(*a6);z6_0=_mm512_fmadd_ps(aa,b0,z6_0);z6_1=_mm512_fmadd_ps(aa,b1,z6_1);z6_2=_mm512_fmadd_ps(aa,b2,z6_2);if(pp+1<len)a6+=ss;}
{__m512 aa=_mm512_set1_ps(*a7);z7_0=_mm512_fmadd_ps(aa,b0,z7_0);z7_1=_mm512_fmadd_ps(aa,b1,z7_1);z7_2=_mm512_fmadd_ps(aa,b2,z7_2);if(pp+1<len)a7+=ss;}
if(pp+1<len)br+=n;}
if(rows>0){if(masks[0]){float *dst=c+(i+0)*n+j+0;if(alpha!=1)z0_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z0_0);if(be!=0)z0_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z0_0);_mm512_mask_storeu_ps(dst,masks[0],z0_0);}if(masks[1]){float *dst=c+(i+0)*n+j+16;if(alpha!=1)z0_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z0_1);if(be!=0)z0_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z0_1);_mm512_mask_storeu_ps(dst,masks[1],z0_1);}if(masks[2]){float *dst=c+(i+0)*n+j+32;if(alpha!=1)z0_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z0_2);if(be!=0)z0_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z0_2);_mm512_mask_storeu_ps(dst,masks[2],z0_2);}}
if(rows>1){if(masks[0]){float *dst=c+(i+1)*n+j+0;if(alpha!=1)z1_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z1_0);if(be!=0)z1_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z1_0);_mm512_mask_storeu_ps(dst,masks[0],z1_0);}if(masks[1]){float *dst=c+(i+1)*n+j+16;if(alpha!=1)z1_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z1_1);if(be!=0)z1_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z1_1);_mm512_mask_storeu_ps(dst,masks[1],z1_1);}if(masks[2]){float *dst=c+(i+1)*n+j+32;if(alpha!=1)z1_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z1_2);if(be!=0)z1_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z1_2);_mm512_mask_storeu_ps(dst,masks[2],z1_2);}}
if(rows>2){if(masks[0]){float *dst=c+(i+2)*n+j+0;if(alpha!=1)z2_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z2_0);if(be!=0)z2_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z2_0);_mm512_mask_storeu_ps(dst,masks[0],z2_0);}if(masks[1]){float *dst=c+(i+2)*n+j+16;if(alpha!=1)z2_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z2_1);if(be!=0)z2_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z2_1);_mm512_mask_storeu_ps(dst,masks[1],z2_1);}if(masks[2]){float *dst=c+(i+2)*n+j+32;if(alpha!=1)z2_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z2_2);if(be!=0)z2_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z2_2);_mm512_mask_storeu_ps(dst,masks[2],z2_2);}}
if(rows>3){if(masks[0]){float *dst=c+(i+3)*n+j+0;if(alpha!=1)z3_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z3_0);if(be!=0)z3_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z3_0);_mm512_mask_storeu_ps(dst,masks[0],z3_0);}if(masks[1]){float *dst=c+(i+3)*n+j+16;if(alpha!=1)z3_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z3_1);if(be!=0)z3_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z3_1);_mm512_mask_storeu_ps(dst,masks[1],z3_1);}if(masks[2]){float *dst=c+(i+3)*n+j+32;if(alpha!=1)z3_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z3_2);if(be!=0)z3_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z3_2);_mm512_mask_storeu_ps(dst,masks[2],z3_2);}}
if(rows>4){if(masks[0]){float *dst=c+(i+4)*n+j+0;if(alpha!=1)z4_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z4_0);if(be!=0)z4_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z4_0);_mm512_mask_storeu_ps(dst,masks[0],z4_0);}if(masks[1]){float *dst=c+(i+4)*n+j+16;if(alpha!=1)z4_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z4_1);if(be!=0)z4_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z4_1);_mm512_mask_storeu_ps(dst,masks[1],z4_1);}if(masks[2]){float *dst=c+(i+4)*n+j+32;if(alpha!=1)z4_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z4_2);if(be!=0)z4_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z4_2);_mm512_mask_storeu_ps(dst,masks[2],z4_2);}}
if(rows>5){if(masks[0]){float *dst=c+(i+5)*n+j+0;if(alpha!=1)z5_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z5_0);if(be!=0)z5_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z5_0);_mm512_mask_storeu_ps(dst,masks[0],z5_0);}if(masks[1]){float *dst=c+(i+5)*n+j+16;if(alpha!=1)z5_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z5_1);if(be!=0)z5_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z5_1);_mm512_mask_storeu_ps(dst,masks[1],z5_1);}if(masks[2]){float *dst=c+(i+5)*n+j+32;if(alpha!=1)z5_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z5_2);if(be!=0)z5_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z5_2);_mm512_mask_storeu_ps(dst,masks[2],z5_2);}}
if(rows>6){if(masks[0]){float *dst=c+(i+6)*n+j+0;if(alpha!=1)z6_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z6_0);if(be!=0)z6_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z6_0);_mm512_mask_storeu_ps(dst,masks[0],z6_0);}if(masks[1]){float *dst=c+(i+6)*n+j+16;if(alpha!=1)z6_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z6_1);if(be!=0)z6_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z6_1);_mm512_mask_storeu_ps(dst,masks[1],z6_1);}if(masks[2]){float *dst=c+(i+6)*n+j+32;if(alpha!=1)z6_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z6_2);if(be!=0)z6_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z6_2);_mm512_mask_storeu_ps(dst,masks[2],z6_2);}}
if(rows>7){if(masks[0]){float *dst=c+(i+7)*n+j+0;if(alpha!=1)z7_0=_mm512_mul_ps(_mm512_set1_ps(alpha),z7_0);if(be!=0)z7_0=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[0],dst),z7_0);_mm512_mask_storeu_ps(dst,masks[0],z7_0);}if(masks[1]){float *dst=c+(i+7)*n+j+16;if(alpha!=1)z7_1=_mm512_mul_ps(_mm512_set1_ps(alpha),z7_1);if(be!=0)z7_1=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[1],dst),z7_1);_mm512_mask_storeu_ps(dst,masks[1],z7_1);}if(masks[2]){float *dst=c+(i+7)*n+j+32;if(alpha!=1)z7_2=_mm512_mul_ps(_mm512_set1_ps(alpha),z7_2);if(be!=0)z7_2=_mm512_fmadd_ps(_mm512_set1_ps(be),_mm512_maskz_loadu_ps(masks[2],dst),z7_2);_mm512_mask_storeu_ps(dst,masks[2],z7_2);}}
}}}}
#endif
static void packedmm(int ta,int tb,size_t m,size_t n,size_t k,float alpha,const float*a,const float*b,float beta,float*c){
    _Alignas(64) float bp[KC*NC],ap[KC*MR];const int avx=mode();const size_t nr=avx==2 && n>=128 && k>=128 ? 32 : NR;
    for(size_t jc=0;jc<n;jc+=NC){const size_t nc=MN((size_t)NC,n-jc);
        for(size_t pc=0;pc<k;pc+=KC){const size_t kc=MN((size_t)KC,k-pc);float be=pc?1:beta;
            for(size_t j=0;j<nc;j+=nr){
                size_t w=MN((size_t)nr,nc-j);float *dst=bp+j*kc;
                for(size_t p=0;p<kc;p++,dst+=nr){
                    if(!tb&&alpha==1&&w==nr) memcpy(dst,b+(pc+p)*n+jc+j,nr*sizeof(float));
                    else for(size_t x=0;x<w;x++) dst[x]=alpha*(tb?b[(jc+j+x)*k+pc+p]:b[(pc+p)*n+jc+j+x]);
                    for(size_t x=w;x<nr;x++) dst[x]=0;
                }
            }
            for(size_t i=0;i<m;i+=MR){
                size_t rows=MN((size_t)MR,m-i);
                for(size_t p=0;p<kc;p++){
                    size_t r=0;for(;r<rows;r++)ap[p*MR+r]=ta?a[(pc+p)*m+i+r]:a[(i+r)*k+pc+p];
                    for(;r<MR;r++)ap[p*MR+r]=0;
                }
                for(size_t j=0;j<nc;j+=nr){
                    size_t cols=MN((size_t)nr,nc-j);float *o=c+i*n+jc+j;
#ifdef SP_X86
                    if(nr==32) tile_avx512(kc,ap,bp+j*kc,o,n,rows,cols,be); else if(avx) tile_avx2(kc,ap,bp+j*kc,o,n,rows,cols,be); else
#endif
                    tile_plain(kc,ap,bp+j*kc,o,n,rows,cols,be);
                }
            }
        }
    }
}
int sp_gemm(int ta,int tb,size_t m,size_t n,size_t k,float alpha,const float *a,const float *b,float beta,float *c){
    if((ta!=0&&ta!=1)||(tb!=0&&tb!=1)||!isfinite(alpha)||!isfinite(beta))return SP_EINVAL;
    if(!shape2(m,n)||!shape2(m,k)||!shape2(k,n))return SP_ERANGE;
    if(!m||!n) return SP_OK;
    if(!c)return SP_ENULL;
    if(!k || alpha==0) {if(beta==0)memset(c,0,m*n*sizeof(float));else if(beta!=1)for(size_t j=0;j<m*n;j++)c[j]*=beta;return 0;}
    if(!a||!b)return SP_ENULL;
    if(overlap(a,m*k,c,m*n)||overlap(b,k*n,c,m*n))return SP_EALIAS;
#ifdef SP_CBLAS
    if(m<=INT_MAX&&n<=INT_MAX&&k<=INT_MAX){
        cblas_sgemm(CblasRowMajor,ta?CblasTrans:CblasNoTrans,tb?CblasTrans:CblasNoTrans,
          (int)m,(int)n,(int)k,alpha,a,(int)(ta?m:k),b,(int)(tb?k:n),beta,c,(int)n);
        return SP_OK;
    }
#endif
#ifdef SP_X86
    if(mode()==2 && !tb && m>=MRD && n>=128 && k>=128) directnn(ta,m,n,k,alpha,a,b,beta,c); else
#endif
    if(m<3||n<5||k<5||(m<=12&&k<=24&&n<=48))smallmm(ta,tb,m,n,k,alpha,a,b,beta,c);
    else packedmm(ta,tb,m,n,k,alpha,a,b,beta,c);
    return SP_OK;
}
double sp_sumsq(size_t n,const float*x){
    if(!valid_n(n)||(!x&&n))return NAN;
    double s[4]={0};size_t i=0;
    for(;i+3<n;i+=4)for(size_t j=0;j<4;j++)s[j]+=(double)x[i+j]*x[i+j];
    double z=(s[0]+s[1])+(s[2]+s[3]);for(;i<n;i++)z+=(double)x[i]*x[i];return z;
}
int sp_sgd(size_t n,float*p,const float*g,float lr,float decay,float scale){
    if(!isfinite(lr)||!isfinite(decay)||!isfinite(scale)||lr<0||decay<0||scale<0)return SP_EINVAL;
    if(!valid_n(n))return SP_ERANGE;
    if(!n)return 0;
    if(!p||!g)return SP_ENULL;
    if(overlap(p,n,g,n))return SP_EALIAS;
    const float keep=1-lr*decay;
    for(size_t i=0;i<n;i++)p[i]=keep*p[i]-lr*(scale*g[i]);
    return 0;
}
#ifdef SP_X86
__attribute__((target("avx2,fma"))) static size_t adam8(size_t n,float *restrict p,const float *restrict g,
 float *restrict m,float *restrict v,float b1,float b2,float eps,float cm,float cv,float keep,float scale) {
    const __m256 b1v=_mm256_set1_ps(b1), b2v=_mm256_set1_ps(b2);
    const __m256 om1=_mm256_set1_ps(1-b1),om2=_mm256_set1_ps(1-b2);
    const __m256 sc=_mm256_set1_ps(scale),cvv=_mm256_set1_ps(cv),ep=_mm256_set1_ps(eps);
    const __m256 cmv=_mm256_set1_ps(cm),kp=_mm256_set1_ps(keep);
    size_t j=0;
    for(;j+8<=n;j+=8){
        __m256 d=_mm256_mul_ps(sc,_mm256_loadu_ps(g+j)),ms=_mm256_loadu_ps(m+j),vs=_mm256_loadu_ps(v+j);
        ms=_mm256_add_ps(_mm256_mul_ps(ms,b1v),_mm256_mul_ps(om1,d));
        vs=_mm256_add_ps(_mm256_mul_ps(vs,b2v),_mm256_mul_ps(om2,_mm256_mul_ps(d,d)));
        __m256 den=_mm256_add_ps(_mm256_div_ps(_mm256_sqrt_ps(vs),cvv),ep);
        __m256 np=_mm256_sub_ps(_mm256_mul_ps(kp,_mm256_loadu_ps(p+j)),_mm256_mul_ps(cmv,_mm256_div_ps(ms,den)));
        _mm256_storeu_ps(m+j,ms);_mm256_storeu_ps(v+j,vs);_mm256_storeu_ps(p+j,np);
    }
    return j;
}
#endif
int sp_adamw(size_t n,float*p,const float*g,float*m,float*v,float lr,float b1,float b2,float eps,float decay,uint64_t step,float scale){
    if(!isfinite(lr)||!isfinite(b1)||!isfinite(b2)||!isfinite(eps)||!isfinite(decay)||!isfinite(scale)
       ||lr<0||b1<0||b1>=1||b2<0||b2>=1||eps<=0||decay<0||scale<0||step==0)return SP_EINVAL;
    if(!valid_n(n))return SP_ERANGE;
    if(!n)return 0;
    if(!p||!m||!v||!g)return SP_ENULL;
    if(overlap(p,n,g,n)||overlap(m,n,g,n)||overlap(v,n,g,n)||overlap(p,n,m,n)||overlap(p,n,v,n)||overlap(m,n,v,n))return SP_EALIAS;
    const float cm=(float)(lr/(1.-pow((double)b1,(double)step)));
    const float cv=(float)sqrt(1.-pow((double)b2,(double)step));
    const float keep=1-lr*decay;
    size_t i=0;
#ifdef SP_X86
    if(mode())i=adam8(n,p,g,m,v,b1,b2,eps,cm,cv,keep,scale);
#endif
    for(;i<n;i++){
        const float d=scale*g[i], mi=b1*m[i]+(1-b1)*d,vi=b2*v[i]+(1-b2)*(d*d);
        m[i]=mi;v[i]=vi;p[i]=keep*p[i]-cm*(mi/(sqrtf(vi)/cv+eps));
    }
    return 0;
}
