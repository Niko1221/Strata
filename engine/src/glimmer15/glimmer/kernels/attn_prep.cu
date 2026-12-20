#include "attn_prep.cuh"

namespace glimmer::target {
// One group per warp invocation. No reciprocal approximation or FMA
// across the two rounding boundaries of the fractional offset.
__device__ void pack(KV32 &dst,float x) {
    float lo=x,hi=x;
    for(int d=16;d;d>>=1) {
        lo=fminf(lo,__shfl_xor_sync(~0u,lo,d));
        hi=fmaxf(hi,__shfl_xor_sync(~0u,hi,d));
    }
    half s=__float2half_rn(fmaxf((hi>lo?hi-lo:fabsf(hi))*(1.f/15),0x1p-24f));
    half o=__float2half_rn(__fdiv_rn(lo,float(s)));
    int a=min(15,max(0,__float2int_rn(__fdiv_rn(x,float(s))-float(o))));
    int b=__shfl_xor_sync(~0u,a,1);
    int l=threadIdx.x%32;
    if(!(l&1)) dst.bits[l/2]=a|(b<<4);
    if(!l) {dst.scale=s; dst.offset=o;}
}
// Four independent heads per CTA. Fold D=128 in the original 64,32,...,1 order
// and rotate paired halves from registers without a CTA barrier.
template<bool Global>
__global__ void prep(Cache c,B *q,const B *k,const B *v){
    int r=blockIdx.y,l=threadIdx.x%32,warp=threadIdx.x/32;
    int h=4*blockIdx.x+warp;
    if(c.error&&*c.error)return;
    int t=*c.pos+r;
    // Each global KV warp packs exactly one group. Share the four
    // squares per lane, preserving the 64,32,... reduction order.
    if constexpr(Global){
        if(blockIdx.x>=c.heads/4){
            int i=blockIdx.x-c.heads/4;
            int src=(r*c.kv()+i)*128+threadIdx.x;
            __shared__ float squares[128];
            float x=float(k[src]);
            squares[threadIdx.x]=x*x;
            __syncthreads();
            float z=(squares[l]+squares[l+64])+(squares[l+32]+squares[l+96]);
            #pragma unroll
            for(int d=16;d;d>>=1)z+=__shfl_xor_sync(~0u,z,d);
            int dst=c.index(t,i)*4+warp;
            pack(((KV32*)c.k)[dst],float(B(x*(1.f/sqrtf(z*(1.f/128)+1e-5f)))));
            pack(((KV32*)c.v)[dst],float(v[src]));
            return;
        }
    }
    if(h>=c.heads+c.kv())return;
    bool query=Global||h<c.heads;
    int idx=(r*c.kv()+h-c.heads)*128+l;
    int qi=(r*c.heads+h)*128+l;
    float a[4],sq[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(query?q[qi+32*j]:k[idx+32*j]);
        sq[j]=__fmul_rn(a[j],a[j]);
    }
    float z=(sq[0]+sq[2])+(sq[1]+sq[3]);
    #pragma unroll
    for(int d=16;d;d>>=1)z+=__shfl_xor_sync(~0u,z,d);
    float inv=1.f/sqrtf(z*(1.f/128)+1e-5f);
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=float(B(a[j]*inv));
        if(query)a[j]=float(B(a[j]*3.87f));
    }
    if constexpr(!Global){
        #pragma unroll
        for(int j=0;j<2;j++){
            float angle=t*(1.f/powf(500000.f,(l+j*32)/64.f));
            float sn,cs; sincosf(angle,&sn,&cs);
            float x=a[j],y=a[j+2];
            a[j]=__fmul_rn(x,cs)-__fmul_rn(y,sn);
            a[j+2]=__fmul_rn(y,cs)+__fmul_rn(x,sn);
        }
    }
    if(query){
        #pragma unroll
        for(int j=0;j<4;j++)q[qi+32*j]=B(a[j]);
    }else{
        int dst=c.index(t,h-c.heads);
        #pragma unroll
        for(int j=0;j<4;j++){
            ((B*)c.k)[dst*128+l+32*j]=B(a[j]);
            ((B*)c.v)[dst*128+l+32*j]=v[idx+32*j];
        }
    }
}
void prepare(Cache c,int rows,B *q,const B *k,const B *v,cudaStream_t stream){
    dim3 grid(c.heads/4+(c.global?c.kv():1),rows);
    if(c.global)prep<true><<<grid,128,0,stream>>>(c,q,k,v);
    else prep<false><<<grid,128,0,stream>>>(c,q,k,v);
}
}
