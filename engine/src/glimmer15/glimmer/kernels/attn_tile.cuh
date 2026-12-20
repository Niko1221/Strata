#pragma once
#include "attn_prep.cuh"
#include <math_constants.h>
namespace glimmer::target {
// M16 flash attention. G heads share a dequantized K/V slab. A warp
// keeps all 16 query rows and their 128 outputs in registers. Split each
// probability into a rounded BF16 high part and the BF16 residual.
using Word=unsigned;
__device__ __forceinline__ Word pair(float a,float b){
    Word q;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(q):"f"(b),"f"(a));return q;
}
__device__ __forceinline__ void mm(float* o,Word a,Word b,Word c,Word d,Word x,Word y){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3])
        :"r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}
// One load for eight consecutive nibbles, retaining FP32 offset + scale
// arithmetic before the BF16 conversion (fractional asymmetric offsets).
__device__ __forceinline__ uint4 dequant(const KV32& a,int part){
    Word v=reinterpret_cast<const Word*>(a.bits)[part];
    float off=float(a.offset),scale=float(a.scale);
    uint4 out;
    #pragma unroll
    for(int i=0;i<4;i++){
        float x=float((v>>(8*i))&15),y=float((v>>(8*i+4))&15);
        reinterpret_cast<Word*>(&out)[i]=pair((x+off)*scale,(y+off)*scale);
    }
    return out;
}
// Stage the next local tile while consuming the previous one. Even
// the tail uses full 16-byte shared writes, with invalid records zeroed.
template<int G>
__device__ __forceinline__ void stage_local(Cache c,int h,int token,int end,B (*k)[136],B (*v)[136]){
    #pragma unroll
    for(int i=threadIdx.x;i<256;i+=G*32){
        int t=token+i/16,d=(i%16)*8;
        int offset=c.index(t,h/16)*128+d;
        int bytes=t<end?16:0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
            ::"r"(unsigned(__cvta_generic_to_shared(&k[i/16][d]))),"l"((B*)c.k+offset),"r"(bytes):"memory");
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
            ::"r"(unsigned(__cvta_generic_to_shared(&v[i/16][d]))),"l"((B*)c.v+offset),"r"(bytes):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
template<bool Global,int G,bool Serial,bool Draft=false>
__global__ __launch_bounds__(Serial?32:G*32) void flash(Cache c,int rows,int chunk,const B* q,Partial* p,
        const B* nk=nullptr,const B* nv=nullptr){
    constexpr bool pipe=!Global&&!Serial&&!Draft&&G<16;
    constexpr int stages=pipe?2:1;
    __shared__ __align__(16) B keys[stages][16][136],vals[stages][16][136];
    int lane=threadIdx.x%32,rr=lane/4,t=lane%4;
    int h=blockIdx.y*G+threadIdx.x/32,pos=*c.pos+blockIdx.z*16;
    rows=min(rows-int(blockIdx.z)*16,16);
    q+=blockIdx.z*16*c.heads*128;
    p+=size_t(blockIdx.z)*16*c.heads*gridDim.x;
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+blockIdx.x*chunk;
    int end=min(pos+rows,start+chunk);
    if(end<=start||(c.error&&*c.error)){
        if(lane<(Serial?G:rows)){
            auto& dst=p[(Serial?h+lane:lane*c.heads+h)*gridDim.x+blockIdx.x];
            dst.mass=0;
        }
        return;
    }
    if constexpr(pipe)stage_local<G>(c,h,start,end,keys[0],vals[0]);
    float acc[16][4]={};
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F},mass[2]={};
    int ar=Serial?rr:(rr<rows?rr*c.heads:0);
    int br=Serial?((rr+8)%G):(rr+8<rows?(rr+8)*c.heads:0);
    Word qa[8][4];
    #pragma unroll
    for(int i=0;i<8;i++){
        if constexpr(G==16&&!Serial)continue;
        auto a=(const Word*)(q+(ar+h)*128+16*i+2*t);
        auto b=(const Word*)(q+(br+h)*128+16*i+2*t);
        qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
    }
    #pragma unroll 1
    for(int base=start;base<end;base+=16){
        int bank=((base-start)/16)%stages;
        auto K=keys[bank],V=vals[bank];
        if constexpr(pipe){
            asm volatile("cp.async.wait_group 0;":::"memory");
            __syncthreads();
            if(base+16<end)stage_local<G>(c,h,base+16,end,keys[1-bank],vals[1-bank]);
        }else{
            __syncthreads();
            #pragma unroll
            for(int l=0;l<256;l+=(Serial?32:32*G)){
                int u=l+threadIdx.x;
                if(u<256){
                    int i=u/16,col=(u%16)*8;
                    int off=c.index(base+i,h/16)*128+col;
                    uint4 k={},v={};
                    if(base+i<end){
                        if constexpr(Draft){
                            int at=base+i;
                            int d=((at<pos?(at%2048)*8:(at-pos)*(c.heads/4))+h/4)*128+col;
                            k=((const uint4*)(at<pos?c.k:nk))[d/8];
                            v=((const uint4*)(at<pos?c.v:nv))[d/8];
                        }else if constexpr(Global){
                            k=dequant(((KV32*)c.k)[off/32],(col%32)/8);
                            v=dequant(((KV32*)c.v)[off/32],(col%32)/8);
                        }else{
                            k=((uint4*)c.k)[off/8];v=((uint4*)c.v)[off/8];
                        }
                    }
                    *(uint4*)&K[i][col]=k;*(uint4*)&V[i][col]=v;
                }
            }
            __syncthreads();
        }
        float z[2][4]={};
        #pragma unroll
        for(int i=0;i<8;++i){
            int col=16*i+2*t;
            if constexpr(G==16&&!Serial){
                // Bound register usage to 128/thread at 512 threads/CTA.
                auto a=(const volatile Word*)(q+(ar+h)*128+col);
                auto b=(const volatile Word*)(q+(br+h)*128+col);
                qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
            }
            #pragma unroll
            for(int j=0;j<2;++j){
                auto w=(const Word*)&K[rr+j*8][col];
                mm(z[j],qa[i][0],qa[i][1],qa[i][2],qa[i][3],w[0],w[4]);
            }
        }
        float old[2];
        #pragma unroll
        for(int m=0;m<2;++m){
            int row=Serial?0:rr+8*m;float mx=peak[m];
            #pragma unroll
            for(int j=0;j<4;++j){
                int at=base+(j/2)*8+2*t+j%2;
                auto& u=z[j/2][2*m+j%2];
                u=at<end&&(Draft||at<=pos+row)&&(Global||pos+row-at<2048)?u*0.08838834764831845f:-CUDART_INF_F;
                mx=fmaxf(mx,u);
            }
            mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
            mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
            bool active=mx!=-CUDART_INF_F;
            old[m]=active?expf(peak[m]-mx):0.f;
            float den=0;
            #pragma unroll
            for(int j=0;j<4;++j){
                auto& u=z[j/2][2*m+j%2];
                u=active?expf(u-mx):0.f;den+=u;
            }
            den+=__shfl_xor_sync(~0u,den,1);
            den+=__shfl_xor_sync(~0u,den,2);
            mass[m]=mass[m]*old[m]+den;peak[m]=mx;
        }
        Word hi[4],lo[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            float a=z[j/2][j%2*2],b=z[j/2][j%2*2+1];
            hi[j]=pair(a,b);lo[j]=pair(a-float(B(a)),b-float(B(b)));
        }
        #pragma unroll
        for(int j=0;j<16;++j){
            Word x,y,addr=__cvta_generic_to_shared(&V[lane%16][8*j]);
            asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                :"=r"(x),"=r"(y):"r"(addr));
            #pragma unroll
            for(int i=0;i<4;++i)acc[j][i]*=old[i/2];
            mm(acc[j],hi[0],hi[1],hi[2],hi[3],x,y);
            mm(acc[j],lo[0],lo[1],lo[2],lo[3],x,y);
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m){
        int row=rr+8*m;
        if(row>=(Serial?G:rows))continue;
        auto& dst=p[(Serial?h+row:row*c.heads+h)*gridDim.x+blockIdx.x];
        if(!t){dst.peak=peak[m];dst.mass=mass[m];}
        #pragma unroll
        for(int j=0;j<16;++j){
            dst.y[j*8+2*t]=acc[j][m*2];dst.y[j*8+2*t+1]=acc[j][m*2+1];
        }
    }
}

}
