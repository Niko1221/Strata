#include <math_constants.h>
#include "glimmer/kernels/norm_internal.cuh"
#include "glimmer/target/target_engine.hpp"

namespace glimmer::target {
namespace {
// Preserve the M16 online max and two-part BF16 probabilities, including
// the original split boundaries. Trim the first split to the earliest
// 16-key tile that intersects a live SWA row. Skip all future tiles.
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
__global__ void expand(Cache c,int rows,uint4* k,uint4* v){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if((c.error&&*c.error)||i>=(*c.pos+rows)*c.kv()*16)return;
    k[i]=dequant(((KV32*)c.k)[i/4],i%4);
    v[i]=dequant(((KV32*)c.v)[i/4],i%4);
}
__device__ __forceinline__ void cp(B* dst,const B* src,int count){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::
       "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src),"r"(count):"memory");
}
template<bool Global,int G>
__global__ __launch_bounds__(G*32) void flash(Cache c,int rows,int chunk,const B* q,Partial* p){
    __shared__ __align__(16) B keys[2][16][136],values[2][16][136];
    int lane=threadIdx.x%32,rr=lane/4,t=lane%4;
    int h=blockIdx.y*G+threadIdx.x/32,pos=*c.pos+blockIdx.z*16;
    rows=min(rows-int(blockIdx.z)*16,16);
    q+=blockIdx.z*16*c.heads*128;
    p+=size_t(blockIdx.z)*16*c.heads*gridDim.x;
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+blockIdx.x*chunk;
    int end=min(pos+rows,start+chunk);
    int first=Global?start:max(start,(max(0,pos-2047)/16)*16);
    if(end<=first||(c.error&&*c.error)){
        if(lane<(rows)){
            auto& dst=p[(lane*c.heads+h)*gridDim.x+blockIdx.x];
            dst.mass=0;
        }
        return;
    }
    float acc[16][4]={};
    float peak[2]={-CUDART_INF_F,-CUDART_INF_F},mass[2]={};
    int ar=rr*c.heads;
    int br=(rr+8)*c.heads;
    Word qa[8][4];
    #pragma unroll
    for(int i=0;i<8;i++){
        auto a=(const Word*)(q+(ar+h)*128+16*i+2*t);
        auto b=(const Word*)(q+(br+h)*128+16*i+2*t);
        qa[i][0]=a[0];qa[i][1]=b[0];qa[i][2]=a[4];qa[i][3]=b[4];
    }
    auto fetch=[&](int base,int stage){
        #pragma unroll
        for(int u=threadIdx.x;u<256;u+=32*G){
            int i=u/16,col=u%16*8;
            int t=base+i;
            int off=c.index(t<end?t:0,h/16)*128+col;
            cp(&keys[stage][i][col],(const B*)c.k+off,t<end?16:0);
            cp(&values[stage][i][col],(const B*)c.v+off,t<end?16:0);
        }
    };
    fetch(first,0);
    asm volatile("cp.async.commit_group;":::"memory");
    #pragma unroll 1
    for(int base=first,stage=0;base<end;base+=16,stage^=1){
        if(base+16<end)fetch(base+16,stage^1);
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
        __syncthreads();
        auto& K=keys[stage];auto& V=values[stage];
        float z[2][4]={};
        #pragma unroll
        for(int i=0;i<8;++i){
            int col=16*i+2*t;
            #pragma unroll
            for(int j=0;j<2;++j){
                auto w=(const Word*)&K[rr+j*8][col];
                mm(z[j],qa[i][0],qa[i][1],qa[i][2],qa[i][3],w[0],w[4]);
            }
        }
        float old[2];
        #pragma unroll
        for(int m=0;m<2;++m){
            int row=rr+8*m;float mx=peak[m];
            #pragma unroll
            for(int j=0;j<4;++j){
                int at=base+(j/2)*8+2*t+j%2;
                auto& u=z[j/2][2*m+j%2];
                u=at<end&&at<=pos+row&&(Global||pos+row-at<2048)?u*0.08838834764831845f:-CUDART_INF_F;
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
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<2;++m){
        int row=rr+8*m;
        if(row>=(rows))continue;
        auto& dst=p[(row*c.heads+h)*gridDim.x+blockIdx.x];
        if(!t){dst.peak=peak[m];dst.mass=mass[m];}
        #pragma unroll
        for(int j=0;j<16;++j){
            dst.y[j*8+2*t]=acc[j][m*2];dst.y[j*8+2*t+1]=acc[j][m*2+1];
        }
    }
}

// Parallel prefix of maxima, followed by the original ordered FP32
// recurrence. All 128 columns share one pair of factors per split.
__global__ void combine(int n,const Partial* p,const B* gate,B* out){
    __shared__ float prev[4],a[1024],w[1024],den[1024];
    int d=threadIdx.x,idx=blockIdx.x*128+d;
    p+=blockIdx.x*n;
    float last=-CUDART_INF_F;
    for(int k=0;k<n;k+=128){
        int i=k+d;
        float mass=i<n?p[i].mass:0;
        float peak=mass?p[i].peak:-CUDART_INF_F,top=fmaxf(last,peak);
        #pragma unroll
        for(int j=1;j<32;j*=2){
            float x=__shfl_up_sync(~0u,top,j);
            if(d%32>=j)top=fmaxf(x,top);
        }
        if(d%32==31)prev[d/32]=top;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j++){
            if(d/32>j)top=fmaxf(top,prev[j]);
        }
        float old=__shfl_up_sync(~0u,top,1);
        if(!(d%32)){
            old=last;
            for(int j=0;j<d/32;j++)old=fmaxf(old,prev[j]);
        }
        last=fmaxf(fmaxf(prev[0],prev[1]),fmaxf(prev[2],prev[3]));
        a[i]=mass?expf(old-top):1.f;
        w[i]=mass?expf(peak-top):0.f;
        den[i]=mass;
        __syncthreads();
    }
    float y=0,mass=0;
    #pragma unroll 8
    for(int i=0;i<n;i++){
        float v=den[i]?p[i].y[d]:0.f;
        y=y*a[i]+v*w[i];
        mass=mass*a[i]+den[i]*w[i];
    }
    B sig=B(1.f/(1.f+expf(-float(gate[idx]))));
    out[idx]=B(float(B(y/mass))*float(sig));
}
template<int N>
__global__ void post(B* out,Quant z){
    B v[N];
    #pragma unroll
    for(int i=0;i<N;i++)v[i]=out[(blockIdx.x*N+i)*512+threadIdx.x];
    emit(v,N*512,nullptr,z);
}

__global__ void offset(int *dst,const int *src,int skip){*dst=*src+skip;}
} // namespace

void prefill_attention(Cache c,int m,int chunk,Workspace& w,Quant z,cudaStream_t st){
    if(!w.cursor)throw std::invalid_argument("wide prefill cursor");
    // The 2176-position ring must hold both the preceding 2047 keys and
    // the new rows until attention finishes. Global KV is not circular.
    int stride=c.global?m:128,n=splits(c,chunk);
    auto pos=c.pos;
    for(int i=0;i<m;i+=stride){
        auto q=w.q+i*c.heads*128;
        if(i){
            offset<<<1,1,0,st>>>(w.cursor,pos,i);
            c.pos=w.cursor;
        }
        prepare(c,stride,q,w.k+i*c.kv()*128,w.v+i*c.kv()*128,st);
        int off=i*c.heads*128;
        if(n>1024||(c.global&&!w.decoded_k)||std::getenv("GLIMMER_STRICT_FP32")){
            for(int j=0;j<stride;j+=128){
                offset<<<1,1,0,st>>>(w.cursor,pos,i+j);
                auto sub=c;sub.pos=w.cursor;
                attention(sub,128,chunk,q+j*c.heads*128,w.gate+off+j*c.heads*128,
                          w.x+off+j*c.heads*128,w.partial,{},st);
            }
        }else{
            dim3 grid(n,c.heads/4,stride/16);
            if(c.global){
                expand<<<(c.bucket*c.kv()*16+255)/256,256,0,st>>>(c,stride,(uint4*)w.decoded_k,(uint4*)w.decoded_v);
                auto view=c;
                view.k=w.decoded_k;view.v=w.decoded_v;
                flash<true,4><<<grid,128,0,st>>>(view,stride,chunk,q,w.partial);
            }else flash<false,4><<<grid,128,0,st>>>(c,stride,chunk,q,w.partial);
            combine<<<stride*c.heads,128,0,st>>>(n,w.partial,w.gate+off,w.x+off);
        }
    }
    if(z.a||z.amax){
        if(c.heads==32)post<8><<<m,512,0,st>>>(w.x,z);
        else if(c.heads==16)post<4><<<m,512,0,st>>>(w.x,z);
        else post<2><<<m,512,0,st>>>(w.x,z);
    }
}
} // namespace glimmer::target
