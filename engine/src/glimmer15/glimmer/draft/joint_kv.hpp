#pragma once
#include "glimmer/kernels/linear.cuh"

namespace glimmer::draft {
// A warp owns eight output columns. Decode one K32 record and reuse its
// two BF16 B fragments for the context and noise A fragments. Accumulate
// K128 partials and eight increasing splits in the turbo16 order.
using U=unsigned;
__device__ __forceinline__ U kv_pair(U x,float scale,float offset){
    float a=(float(x&15)+offset)*scale,b=(float((x>>4)&15)+offset)*scale;
    U val;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(val):"f"(b),"f"(a));
    return val;
}
__device__ __forceinline__ void kv_mma(float* v,uint2 a,uint2 b,U p,U q){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        :"r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(p),"r"(q));
}
__global__ void joint_product(linear::Weight k,linear::Weight v,const B* ctx,
                              const B* noise,float* partial,int width){
    int t=threadIdx.x,l=t%32,r=l/4,col=l%4,tile=blockIdx.x*4+t/32;
    auto w=blockIdx.z?v:k;
    int first=blockIdx.y*26/8,last=(blockIdx.y+1)*26/8;
    float acc[2][4]={};
    for(int g=first;g<last;g++){
        auto p=w.meta[(tile*26+g)*8+r];
        float scale=__half2float(__ushort_as_half(p.scale));
        float offset=__half2float(__ushort_as_half(p.offset));
        #pragma unroll 1
        for(int part=0;part<2;part++){
            float frag[2][4]={};
            #pragma unroll
            for(int i=0;i<4;i++){
                int j=g*256+part*128+i*32;
                U code=((const U*)(w.codes+tile*(H/2)*8+j*4))[l];
                #pragma unroll
                for(int h=0;h<2;h++){
                    U a=kv_pair(code>>(16*h),scale,offset);
                    U b=kv_pair(code>>(16*h+8),scale,offset);
                    #pragma unroll
                    for(int u=0;u<2;u++){
                        auto x=(const uint2*)((u?noise:ctx)+r*H+j+h*16+4*col);
                        kv_mma(frag[u],x[0],x[2*H],a,b);
                    }
                }
            }
            #pragma unroll
            for(int u=0;u<2;u++)
                #pragma unroll
                for(int j=0;j<4;j++)acc[u][j]+=frag[u][j];
        }
    }
    #pragma unroll
    for(int u=0;u<2;u++)
        #pragma unroll
        for(int j=0;j<4;j++){
            int row=r+8*(j/2),n=tile*8+2*col+j%2;
            partial[(((blockIdx.z*2+u)*8+blockIdx.y)*M+row)*width+n]=acc[u][j];
        }
}
__global__ void joint_finish(const float* x,B* k,B* v,B* ck,B* cv,int size){
    int i=blockIdx.x*256+threadIdx.x;
    int j=blockIdx.y;
    float a=0;
    #pragma unroll
    for(int u=0;u<8;u++)a+=x[(j*8+u)*size+i];
    (j==0?ck:j==1?k:j==2?cv:v)[i]=B(a);
}
}
