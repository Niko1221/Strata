#pragma once
#include "attn_tile.cuh"
namespace glimmer::target {
// Short M16 buckets have only 2-3 populated 256-key partitions.
// One warp per 16-key slab for QK, then one per D8 output for PV.
// A prefix max lets slabs construct probabilities independently with
// the same rounding boundaries as sequential flash<...,G,false>.
struct SlabTile {
    alignas(16) B kv[256][136];
    Word weights[16][8][32];
    float mx[16][16],old[16][16],sum[16][16];
};
template<bool Global>
__global__ __launch_bounds__(512) void parallel_slab(Cache c,const B* q,Partial* p){
    extern __shared__ __align__(16) char slab_buffer[];
    SlabTile& s=*(SlabTile*)slab_buffer;
    int warp=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4,h=blockIdx.y;
    int pos=*c.pos;
    int start=(Global?0:max(0,pos-2047)/256*256)+blockIdx.x*256;
    int end=min(start+256,pos+16),base=start+warp*16;
    p+=h*gridDim.x+blockIdx.x;
    if(start>=end||(c.error&&*c.error)){
        if(threadIdx.x<16)p[threadIdx.x*c.heads*gridDim.x].mass=0;
        return;
    }
    auto tile=&s.kv[16*warp];
    uint4 v[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        int tok=j*2+l/16,d=l%16*8;
        int idx=c.index(min(base+tok,end-1),h/16)*128+d;
        uint4 key;
        if constexpr(Global){
            key=dequant(((KV32*)c.k)[idx/32],(d%32)/8);
            v[j]=dequant(((KV32*)c.v)[idx/32],(d%32)/8);
        }else{
            key=((uint4*)c.k)[idx/8];
            v[j]=((uint4*)c.v)[idx/8];
        }
        *(uint4*)&tile[tok][d]=key;
    }
    __syncwarp();
    float z[2][4]={};
    #pragma unroll
    for(int j=0;j<8;j++){
        int col=16*j+t*2;
        auto a=(const Word*)(q+(r*c.heads+h)*128+col);
        auto b=a+8*c.heads*64;
        #pragma unroll
        for(int k=0;k<2;k++){
            auto w=(const Word*)&tile[r+k*8][col];
            mm(z[k],a[0],b[0],a[4],b[4],w[0],w[4]);
        }
    }
    __syncwarp();
    #pragma unroll
    for(int j=0;j<8;j++)*(uint4*)&tile[j*2+l/16][l%16*8]=v[j];
    #pragma unroll
    for(int m=0;m<2;m++){
        int row=r+8*m;
        float mx=-CUDART_INF_F;
        #pragma unroll
        for(int j=0;j<4;j++){
            int at=base+(j/2)*8+2*t+j%2;
            auto& u=z[j/2][2*m+j%2];
            u=at<=pos+row&&(Global||pos+row-at<2048)?u*0.08838834764831845f:-CUDART_INF_F;
            mx=fmaxf(mx,u);
        }
        mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
        mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
        if(!t)s.mx[warp][row]=mx;
    }
    __syncthreads();
    float peak[2];
    #pragma unroll
    for(int m=0;m<2;m++){
        int row=r+8*m;
        float prev=-CUDART_INF_F;
        #pragma unroll
        for(int i=0;i<16;i++){
            if(i<warp)prev=fmaxf(prev,s.mx[i][row]);
        }
        float mx=fmaxf(prev,s.mx[warp][row]);
        bool active=mx!=-CUDART_INF_F;
        float den=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            auto& u=z[j/2][2*m+j%2];
            u=active?expf(u-mx):0.f;den+=u;
        }
        den+=__shfl_xor_sync(~0u,den,1);
        den+=__shfl_xor_sync(~0u,den,2);
        if(!t){
            s.old[warp][row]=active?expf(prev-mx):0;
            s.sum[warp][row]=den;
        }
        peak[m]=mx;
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        float a=z[j/2][j%2*2],b=z[j/2][j%2*2+1];
        s.weights[warp][j][l]=pair(a,b);
        s.weights[warp][4+j][l]=pair(a-float(B(a)),b-float(B(b)));
    }
    __syncthreads();
    float acc[4]={},mass[2]={};
    #pragma unroll
    for(int j=0;j<16;j++){
        Word x,y,addr=__cvta_generic_to_shared(&s.kv[16*j+l%16][8*warp]);
        asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            :"=r"(x),"=r"(y):"r"(addr));
        #pragma unroll
        for(int m=0;m<2;m++){
            float a=s.old[j][r+8*m];
            mass[m]=mass[m]*a+s.sum[j][r+8*m];
            acc[2*m]*=a;acc[2*m+1]*=a;
        }
        #pragma unroll
        for(int k=0;k<8;k+=4){
            auto w=&s.weights[j][k];
            mm(acc,w[0][l],w[1][l],w[2][l],w[3][l],x,y);
        }
    }
    #pragma unroll
    for(int m=0;m<2;m++){
        Partial& d=p[(r+8*m)*c.heads*gridDim.x];
        if(warp==15&&!t){d.peak=peak[m];d.mass=mass[m];}
        d.y[8*warp+2*t]=acc[2*m];d.y[8*warp+2*t+1]=acc[2*m+1];
    }
}
}
