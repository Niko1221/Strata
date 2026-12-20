#pragma once
#include "attn_prep.cuh"
namespace glimmer::target {
template<bool Max>
__device__ inline float reduce(float x) {
    __shared__ float tmp[32];
    int i=threadIdx.x;
    for(int d=16;d;d>>=1) {
        float b=__shfl_xor_sync(~0u,x,d);
        x=Max?fmaxf(x,b):x+b;
    }
    if(i%32==0) tmp[i/32]=x;
    __syncthreads();
    x=i%32<blockDim.x/32?tmp[i%32]:0;
    __syncthreads();
    for(int d=16;d;d>>=1) {
        float b=__shfl_xor_sync(~0u,x,d);
        x=Max?fmaxf(x,b):x+b;
    }
    return x;
}
// Each warp owns congruent 32-element slices. Combine partials in SMEM
// before a single store per 256 columns, including TP half-groups.
template<int N>
__device__ inline void emit(B (&x)[N],int width,B *out,Quant z,bool external=false) {
    int i=threadIdx.x,r=blockIdx.x;
    float a=0;
    #pragma unroll
    for(int j=0;j<N;j++) {
        int col=j*blockDim.x+i;
        if(col<width) {
            if(out) out[r*width+col]=x[j];
            a=fmaxf(a,fabsf(float(x[j])));
        }
    }
    if(!z.a && !z.amax) return;
    if(external) a=z.amax[r];
    else {
        a=reduce<true>(a);
        if(!i && z.amax) z.amax[r]=a;
    }
    if(!z.a) return;
    half s=__float2half_rn(fmaxf(a*(1.f/127),0x1p-24f));
    if(!i) z.scale[r]=s;
    __shared__ int sums[80];
    int groups=(width+z.phase+255)/256;
    if(i<groups) sums[i]=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<N;j++) {
        int col=j*blockDim.x+i;
        if(col<width) {
            int q=min(127,max(-127,__float2int_rn(__fdiv_rn(float(x[j]),float(s)))));
            z.a[r*width+col]=q;
            int part=__reduce_add_sync(~0u,q);
            if(i%32==0) atomicAdd(sums+(col+z.phase)/256,part);
        }
    }
    __syncthreads();
    if(i<groups) z.sum[r*groups+i]=sums[i];
}
}
