/* CPU float32 operations for the SwiftPy eager Tensor API.
 * The binding owns contiguous buffers; descriptors are right-aligned strides
 * (zero on broadcast axes). Non-empty dimensions, no arbitrary user pointers. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#define SP_MAX_RANK 16
static int check_desc(int rank,const size_t *dims,size_t n) {
    if(rank<0||rank>SP_MAX_RANK||!dims||n==0)return -1;
    size_t p=1;for(int j=0;j<rank;++j){if(!dims[j]||p>SIZE_MAX/dims[j])return -1;p*=dims[j];}
    return p==n?0:-1;
}
static void advance(int r,const size_t *d,const size_t *a,const size_t *b,size_t *ix,size_t *ia,size_t *ib){
    for(int i=r-1;i>=0;i--){if(++ix[i]<d[i]){*ia+=a[i];*ib+=b[i];return;}
        ix[i]=0; *ia-=a[i]*(d[i]-1); *ib-=b[i]*(d[i]-1);}
}
static float bop(int op,float a,float b){switch(op){case 0:return a+b;case 1:return a-b;case 2:return a*b;default:return a/b;}}
int sp_tensor_bin(int op,int r,const size_t*d,const size_t*a,const size_t*b,
                  size_t n,const float*x,const float*y,float*z) {
    if(op<0||op>3||check_desc(r,d,n)||!a||!b||!x||!y||!z)return -1;
    size_t ix[SP_MAX_RANK]={0},ia=0,ib=0,step=1;int ac=1,bc=1,az=1,bz=1;
    for(int j=r-1;j>=0;j--){if(d[j]>1){ac&=(a[j]==step);bc&=(b[j]==step);az&=(a[j]==0);bz&=(b[j]==0);}step*=d[j];}
    if(ac&&bc){for(size_t i=0;i<n;i++)z[i]=bop(op,x[i],y[i]);}
    else if(ac&&bz){float f=*y;for(size_t i=0;i<n;i++)z[i]=bop(op,x[i],f);}
    else if(az&&bc){float f=*x;for(size_t i=0;i<n;i++)z[i]=bop(op,f,y[i]);}
    else for(size_t i=0;i<n;i++){z[i]=bop(op,x[ia],y[ib]);advance(r,d,a,b,ix,&ia,&ib);}
    return 0;
}
int sp_tensor_bgrad(int op,int r,const size_t*d,const size_t*a,const size_t*b,
                    size_t n,const float*x,const float*y,const float*g,float*gx,float*gy) {
    if(op<0||op>3||check_desc(r,d,n)||!a||!b||!x||!y||!g||(!gx&&!gy))return -1;
    size_t ix[SP_MAX_RANK]={0},ia=0,ib=0;
    for(size_t i=0;i<n;i++){float u=g[i],v=x[ia],w=y[ib];
        if(gx) gx[ia]+=op<2?u:op==2?u*w:u/w;
        if(gy) gy[ib]+=op==0?u:op==1?-u:op==2?u*v:-u*(v/w)/w;
        advance(r,d,a,b,ix,&ia,&ib);}
    return 0;
}
static float unary(int op,float x){switch(op){case 0:return tanhf(x);case 1:{float e=expf(-fabsf(x));return x>=0?1.f/(1.f+e):e/(1.f+e);}
  case 2:return isnan(x)?x:(x>0?x:0);case 3:return expf(x);case 4:return logf(x);default:return -x;}}
int sp_tensor_unary(int op,size_t n,const float*x,float*out){
    if(op<0||op>5||!x||!out)return -1;
    for(size_t i=0;i<n;i++)out[i]=unary(op,x[i]);return 0;
}
int sp_tensor_ugrad(int op,size_t n,const float*x,const float*y,const float*g,float*out){
    if(op<0||op>5||!x||!y||!g||!out)return -1;
    for(size_t i=0;i<n;i++){
        float f=op==0?1.f-y[i]*y[i]:op==1?y[i]*(1.f-y[i]):op==2?(isnan(x[i])?x[i]:(x[i]>0)):op==3?y[i]:op==4?1.f/x[i]:-1;
        out[i]=g[i]*f;}return 0;
}
int sp_tensor_axpy(size_t n,const float*g,float*p){if(!g||!p)return -1;for(size_t i=0;i<n;i++)p[i]+=g[i];return 0;}
int sp_tensor_trans(size_t m,size_t n,const float *x,float*y){if(!m||!n||m>SIZE_MAX/n||!x||!y)return -1;
    for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++)y[j*m+i]=x[i*n+j];return 0;}
/* reduce one contiguous dimension: [outer, axis, inner] -> [outer, inner]. */
int sp_tensor_reduce(size_t o,size_t a,size_t in,const float*x,float*z,float scale,int grad){
    if(!o||!a||!in||o>SIZE_MAX/a||o*a>SIZE_MAX/in||!x||!z)return -1;
    for(size_t i=0;i<o;i++)for(size_t j=0;j<in;j++){
        if(grad){float v=x[i*in+j]*scale;for(size_t k=0;k<a;k++)z[(i*a+k)*in+j]=v;}
        else{double s=0;for(size_t k=0;k<a;k++)s+=x[(i*a+k)*in+j];z[i*in+j]=(float)(s*scale);}
    }return 0;
}
int sp_tensor_ce(size_t rows,size_t cols,const float *x,const size_t *target,float *dx,float*out){
    if(!rows||!cols||rows>SIZE_MAX/cols||!x||!target||!out)return -1;
    double loss=0;
    for(size_t i=0;i<rows;i++){if(target[i]>=cols)return -2;
        const float *p=x+i*cols;float top=p[0];for(size_t j=1;j<cols;j++)top=fmaxf(top,p[j]);
        double s=0;for(size_t j=0;j<cols;j++)s+=exp((double)p[j]-top);
        loss+=log(s)+((double)top-p[target[i]]);
        if(dx){for(size_t j=0;j<cols;j++)dx[i*cols+j]=(float)((exp((double)p[j]-top)/s-(j==target[i]))/rows);}
    }out[0]=(float)(loss/rows);return 0;
}

/* Validate every gradient before any optimizer parameter/moment mutation.
 * 0x1.fffffep+63f is the largest float strictly below 2^64, the largest
 * representable FP32 magnitude whose square remains finite in FP32. */
int sp_tensor_check_grad(size_t n,const float *g,int square){
    if(!g||n>PTRDIFF_MAX/sizeof(float)||(square!=0&&square!=1))return -1;
    for(size_t i=0;i<n;i++){
        float v=g[i];
        if(!isfinite(v)||(square&&fabsf(v)>0x1.fffffep+63f))return 1;
    }
    return 0;
}
