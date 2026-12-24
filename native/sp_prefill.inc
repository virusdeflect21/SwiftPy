#ifndef SWIFTPY_PREFILL_INC
#define SWIFTPY_PREFILL_INC
/* Layer-major batched recurrent prefill. Local State commit gives a safe
 * unchanged-state fallback on allocation/kernel failure. Recurrent order and
 * preceding-context tape keys are unchanged; only dense linear algebra is
 * grouped across timesteps. Readout remains the exact ordinary readout. */
#include "swiftpy_cpu.h"
static int sp_prefill_body(const Weights *wp,State *s,const uint8_t*x,size_t n,float *z){
    if(!n || n>65536) return 1;
    const size_t block=n<512?n:512, nd=block*D;
    float *buf=(float*)malloc((5*nd+block*K)*sizeof(float));
    if(!buf)return 1;
    float *features=buf,*g=features+nd,*rs=g+3*nd,*keys=rs+nd;
    State q=*s;float J[D],prior[D],firstkey[K];int rc=1;
    for(size_t start=0;start<n;start+=block){
        size_t b=n-start<block?n-start:block;
        memcpy(prior,q.prior,sizeof prior);
        /* Local motif with correct two input embeddings across chunks. */
        for(size_t i=0;i<b;i++){
            const float *e=wp->E[x[start+i]],*l=q.last[0],*m=q.last[1];
            float *f=features+i*D;
            for(int j=0;j<D;j++){int a=j?j-1:D-1;J[j]=(m[j]-l[j])*(e[a]-l[a])-(m[a]-l[a])*(e[j]-l[j]);}
            tanh_arr(D,J,J);for(int j=0;j<D;j++)J[j]*=wp->flux[j];
            for(int j=0;j<D;j++){int a=j?j-1:D-1;f[j]=e[j]+m[j]*wp->m1[j]+l[j]*wp->m2[j]+J[j]-J[a];}
            tanh_arr(D,f,f);
            memcpy(q.last[0],q.last[1],D*sizeof(float));memcpy(q.last[1],e,D*sizeof(float));
        }
        for(int st=0;st<2;st++){
            if(sp_gemm(0,0,b,3*D,D,1.f,features,&wp->sweep[st].G[0][0],0.f,g))goto done;
            for(size_t i=0;i<b;i++){
                float *r=g+i*3*D;
                for(int j=0;j<2*D;j++)r[j]=.5f*(r[j]+wp->sweep[st].B[j]);
                for(int j=2*D;j<3*D;j++)r[j]+=wp->sweep[st].B[j];
            }
            tanh_arr((int)(b*3*D),g,g);
            float *state=q.s[st];
            for(size_t i=0;i<b;i++){
                const float *r=g+i*3*D;float *o=rs+i*D;
                for(int j=0;j<D;j++){float a=.5f*(1+r[j]),rr=.5f*(1+r[D+j]),v=r[2*D+j];state[j]=(1-a)*state[j]+a*v;o[j]=state[j]*rr;}
            }
            if(sp_gemm(0,0,b,D,D,1.f,rs,&wp->sweep[st].O[0][0],1.f,features))goto done;
        }
        /* Earlier overwritten entries need no key projection. Advance ring for
           all bytes, compute key projections only for retained tail. */
        size_t skip=b>CAP?b-CAP:0;
        size_t first=skip?skip:1;
        if(skip==0){memcpy(firstkey,wp->keyb,sizeof firstkey);addmm(D,K,prior,&wp->keyW[0][0],firstkey);norm(firstkey);
            for(int j=0;j<K;j++)q.key[j][q.pos]=firstkey[j];q.bytes[q.pos]=x[start];q.pos=(q.pos+1)&(CAP-1);if(q.count<CAP)q.count++;
        } else{q.pos=(q.pos+skip)&(CAP-1);q.count=(uint32_t)((size_t)q.count+skip>CAP?CAP:(size_t)q.count+skip);}
        if(b>first){
            if(sp_gemm(0,0,b-first,K,D,1.f,features+(first-1)*D,&wp->keyW[0][0],0.f,keys))goto done;
            for(size_t i=first;i<b;i++){
                float *key=keys+(i-first)*K;
                for(int j=0;j<K;j++)key[j]+=wp->keyb[j];
                norm(key);for(int j=0;j<K;j++)q.key[j][q.pos]=key[j];q.bytes[q.pos]=x[start+i];q.pos=(q.pos+1)&(CAP-1);if(q.count<CAP)q.count++;
            }
        }
        memcpy(q.prior,features+(b-1)*D,D*sizeof(float));
    }
    *s=q;memcpy(z,q.prior,D*sizeof(float));rc=0;
done:free(buf);return rc;
}

#endif
