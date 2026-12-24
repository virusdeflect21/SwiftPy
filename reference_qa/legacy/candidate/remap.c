/* Generic independent binary-coordinate stochastic channel, composed with the
 * bounded learned copy pointer. Every bit uses the same learned transition rule;
 * no special byte, letter, case category, or answer mapping.
 */
#include "tape.c"
#define REMAP(TY,S) \
static void coeff##S(const TY*g,uint8_t gold,TY*tree,TY*f0,TY*f1){tree[0]=1;for(int i=0;i<8;i++){int W=1<<i,in=W-1,out=2*W-1;int bit=(gold>>i)&1;f0[i]=bit?g[i]:((TY)1-g[i]);f1[i]=bit?((TY)1-g[8+i]):g[8+i];for(int j=0;j<W;j++){tree[out+j]=f0[i]*tree[in+j];tree[out+W+j]=f1[i]*tree[in+j];}}} \
void remap_target##S(size_t T,size_t K,size_t L,size_t A,const TY*key,const TY*queries,const uint8_t*bytes,const int64_t*idx,const uint8_t*gold,const TY*rb,TY scale,const TY*gate,TY*att,TY*py){ \
 for(size_t a=0;a<A;a++){size_t n=probs##S(T,K,L,(size_t)idx[a],key,queries+a*K,rb,scale,att+a*L);TY tree[511],f0[8],f1[8];coeff##S(gate+16*a,gold[a],tree,f0,f1);const TY*c=tree+255;double v=0;for(size_t lag=0;lag<n;lag++)v+=(double)att[a*L+lag]*c[bytes[idx[a]-lag]];py[a]=(TY)v;}} \
void remap_reverse##S(size_t T,size_t K,size_t L,size_t A,const TY*key,const TY*queries,const uint8_t*bytes,const int64_t*idx,const uint8_t*gold,TY scale,const TY*gate,const TY*att,const TY*py,const TY*resp,TY*dkey,TY*dquery,TY*drb,TY*dscale,TY*dg){ \
 TY ds=0;for(size_t a=0;a<A;a++){size_t t=(size_t)idx[a]%T,n=t+1<L?t+1:L;TY*dq=dquery+a*K;const TY*q=queries+a*K;TY rc=resp[a];if(!(rc>0&&py[a]>0))continue; \
 TY tree[511],f0[8],f1[8];coeff##S(gate+a*16,gold[a],tree,f0,f1);const TY*c=tree+255;double dcoeff[256]={0};double norm=(double)rc/(double)py[a]; \
 for(size_t lag=0;lag<n;lag++){size_t j=(size_t)idx[a]-lag;TY v=att[a*L+lag];uint8_t byte=bytes[j];double dv=norm*(double)v;dcoeff[byte]-=dv;TY gp=(TY)((double)rc*v-dv*c[byte]);const TY*k=key+j*K;TY*dk=dkey+j*K;TY dot=0;for(size_t i=0;i<K;i++){dot+=q[i]*k[i];dq[i]+=gp*scale*k[i];dk[i]+=gp*scale*q[i];}ds+=gp*dot;drb[lag]+=gp;} \
 for(int i=7;i>=0;i--){int W=1<<i,in=W-1;double a0=0,a1=0;for(int j=0;j<W;j++){double d0=dcoeff[j],d1=dcoeff[W+j];a0+=d0*tree[in+j];a1+=d1*tree[in+j];dcoeff[j]=d0*f0[i]+d1*f1[i];}int bit=(gold[a]>>i)&1;dg[a*16+i]=(TY)(bit?a0:-a0);dg[a*16+8+i]=(TY)(bit?-a1:a1);} \
 }dscale[0]=ds;} \
void remap_channel##S(size_t A,const TY*copy,const TY*gate,TY*out){for(size_t a=0;a<A;a++){TY*p=out+a*256;memcpy(p,copy+a*256,256*sizeof(TY));const TY*g=gate+a*16;for(int i=0;i<8;i++){int W=1<<i;TY u=g[i],v=g[8+i];for(int j=0;j<256;j+=2*W)for(int k=0;k<W;k++){TY a0=p[j+k],a1=p[j+k+W];p[j+k]=((TY)1-u)*a0+v*a1;p[j+k+W]=u*a0+((TY)1-v)*a1;}}}}
REMAP(float,32)
REMAP(double,64)
