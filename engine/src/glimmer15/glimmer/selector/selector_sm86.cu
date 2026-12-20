#include "glimmer/draft/dflash_engine.hpp"
namespace glimmer::draft {
__device__ float warp_sum(float x){
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
// One warp per scalar. BF16 operands, fixed FP32 tree then one BF16 rounding.
__global__ void projection(const B* x,const B* w,B* y,int n){
    int lane=threadIdx.x%32,j=blockIdx.x*8+threadIdx.x/32;
    float v=0;
    for(int k=lane;k<H;k+=32)v+=float(x[blockIdx.y*H+k])*float(w[j*H+k]);
    v=warp_sum(v);
    if(!lane)y[blockIdx.y*n+j]=B(v);
}
void project(const B* x,const B* w,B* y,int rows,int n,cudaStream_t stream){
    projection<<<dim3(n/8,rows),256,0,stream>>>(x,w,y,n);
}
__global__ void pairs(Selector w,const State* s,const Candidate* c,const B* gate,float* scores){
    int row=blockIdx.y,j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int pred=row?c[(row-1)*16+j/16].id:s->anchor;
    Candidate succ=c[row*16+j%16];
    float v=0;
    for(int k=lane;k<256;k+=32){
        B a=B(float(w.predecessor[pred*256+k])*float(gate[row*256+k]));
        v+=float(a)*float(w.successor[succ.id*256+k]);
    }
    v=warp_sum(v);
    if(!lane)scores[row*256+j]=succ.score+float(B(v));
}
__global__ void choose(const State* s,const Candidate* c,const float* scores,int* ids){
    int last=0;
    ids[0]=s->anchor;
    for(int r=0;r<15;r++){
        int best=0;
        auto a=scores+256*r+16*last;
        for(int i=1;i<16;i++)if(a[i]>a[best]||(a[i]==a[best]&&c[i].id<c[best].id))best=i;
        ids[r+1]=c[best].id;
        last=best;
        c+=16;
    }
}
void select(const Selector& w,const State* s,const Candidate* c,const B* h,B* gate,float* scores,int* ids,cudaStream_t stream){
    project(h,w.projection,gate,15,256,stream);
    pairs<<<dim3(32,15),256,0,stream>>>(w,s,c,gate,scores);
    choose<<<1,1,0,stream>>>(s,c,scores,ids);
}
}
