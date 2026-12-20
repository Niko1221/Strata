#include "attn_parallel.cuh"
#include <math_constants.h>
#include <cstdlib>
#include "norm_internal.cuh"
#include <stdexcept>
namespace glimmer::target {
// One CTA per (KV head, split). Each warp owns one Q head across all
// query rows. Stage 8 keys and values once for the whole GQA group.
// Keep numerator in registers, distribute (max,mass) across lanes.
template<int M,bool Global>
__global__ void partial(Cache c,int rows,int chunk,const B *q,Partial *p) {
    extern __shared__ unsigned short buffer[];
    B *keys=(B*)buffer,*values=keys+8*128,*queries=values+8*128;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, group=blockIdx.y;
    int h=group*16+warp, pos=*c.pos;
    int start=(Global?0:max(0,pos-2047))+blockIdx.x*chunk;
    int end=min(start+chunk,pos+rows);
    float y[M][4]={};
    float peak=-CUDART_INF_F,mass=0;
    if((!c.error || !*c.error) && start<end) {
        for(int r=0;r<rows;r++) {
            #pragma unroll
            for(int j=0;j<4;j++) {
                int d=lane+32*j;
                queries[(r*16+warp)*128+d]=q[(r*c.heads+h)*128+d];
            }
        }
        for(int t=start;t<end;t+=8) {
            __syncthreads();
            for(int i=threadIdx.x;i<8*128;i+=blockDim.x) {
                int token=t+i/128,d=i%128;
                if(token<end) {
                    int slot=c.index(token,group);
                    if(Global) {
                        int b=slot*4+d/32;
                        keys[i]=((KV32*)c.k)[b].get(d%32);
                        values[i]=((KV32*)c.v)[b].get(d%32);
                    } else {
                        keys[i]=((B*)c.k)[slot*128+d];
                        values[i]=((B*)c.v)[slot*128+d];
                    }
                }
            }
            __syncthreads();
            #pragma unroll 1
            for(int u=0;u<min(8,end-t);u++) {
                float k[4],v[4];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    k[j]=float(keys[u*128+lane+j*32]);
                    v[j]=float(values[u*128+lane+j*32]);
                }
                #pragma unroll
                for(int r=0;r<M;r++) {
                    if(r<rows && t+u<=pos+r && (Global || pos+r-t-u<2048)) {
                        float dot=0;
                        #pragma unroll
                        for(int j=0;j<4;j++)
                            dot+=k[j]*float(queries[(r*16+warp)*128+lane+j*32]);
                        for(int d=16;d;d>>=1) dot+=__shfl_xor_sync(~0u,dot,d);
                        dot*=0.08838834764831845f;
                        float old=__shfl_sync(~0u,peak,r);
                        float top=fmaxf(old,dot);
                        float a=expf(old-top),b=expf(dot-top);
                        if(lane==r) {peak=top;mass=mass*a+b;}
                        #pragma unroll
                        for(int j=0;j<4;j++) y[r][j]=y[r][j]*a+v[j]*b;
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<M;r++) if(r<rows) {
        auto &dst=p[(r*c.heads+h)*gridDim.x+blockIdx.x];
        if(lane==r) {dst.peak=peak;dst.mass=mass;}
        #pragma unroll
        for(int j=0;j<4;j++) dst.y[lane+32*j]=y[r][j];
    }
}
// One block per row. Increasing split order, no FP atomics. Each
// 128-thread subgroup merges a full head, then all heads share one scale.
template<int N>
__global__ void merge(int n,const Partial *p,const B *gate,B *out,Quant z) {
    B x[N];
    int width=N*512,base=blockIdx.x*width+threadIdx.x;
    #pragma unroll
    for(int j=0;j<N;j++) {
        int idx=base+512*j;
        auto s=p+(idx/128)*n;
        float peak=-CUDART_INF_F,y=0,mass=0;
        for(int b=0;b<n;b++) {
            if(s[b].mass==0) continue;
            float top=fmaxf(peak,s[b].peak);
            float a=expf(peak-top),w=expf(s[b].peak-top);
            mass=mass*a+s[b].mass*w;
            y=y*a+s[b].y[idx%128]*w;
            peak=top;
        }
        B sig=B(1.f/(1.f+expf(-float(gate[idx]))));
        x[j]=B(float(B(y/mass))*float(sig));
    }
    emit(x,width,out,z);
}
// Different queries of the same GQA group are parallel. Split boundaries
// are functions of the absolute query index, independent of shadow batch size.
template<bool Global>
__global__ void query_warp(Cache c,int chunk,const B* q,Partial* p){
    int lane=threadIdx.x%32,h=blockIdx.y*4+threadIdx.x/32,r=blockIdx.z;
    int pos=*c.pos+r;
    int start=(Global?0:max(0,pos-2047))+blockIdx.x*chunk;
    int end=min(pos+1,start+chunk);
    auto& dst=p[(r*c.heads+h)*gridDim.x+blockIdx.x];
    if(start>=end||(c.error&&*c.error)){if(!lane)dst.mass=0;return;}
    float a[4],v[4]={};
    #pragma unroll
    for(int j=0;j<4;++j)a[j]=float(q[(r*c.heads+h)*128+lane+32*j]);
    float peak=-CUDART_INF_F,mass=0;
    #pragma unroll 4
    for(int i=start;i<end;++i){
        int slot=c.index(i,h/16);
        float z=0,y[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            int off=slot*128+j*32+lane;
            float k;
            if constexpr(Global){
                k=float(((KV32*)c.k)[off/32].get(lane));
                y[j]=float(((KV32*)c.v)[off/32].get(lane));
            }else{
                k=float(((B*)c.k)[off]);y[j]=float(((B*)c.v)[off]);
            }
            z+=a[j]*k;
        }
        #pragma unroll
        for(int d=16;d;d>>=1)z+=__shfl_xor_sync(0xffffffff,z,d);
        z*=0.08838834764831845f;
        float top=fmaxf(peak,z),old=expf(peak-top),add=expf(z-top);
        mass=mass*old+add;peak=top;
        #pragma unroll
        for(int j=0;j<4;++j)v[j]=v[j]*old+y[j]*add;
    }
    if(!lane){dst.peak=peak;dst.mass=mass;}
    #pragma unroll
    for(int j=0;j<4;++j)dst.y[lane+j*32]=v[j];
}

// Slow control: scalar FP32 QK, normalized FP32 probabilities and FP32
// weighted sum. The first part uses a full buffer so the KV ring is never
// read outside the live prefix. No tensor-core rounding of probabilities.
template<bool Global>
__global__ void ordered_attention(Cache c,int chunk,const B* query,Partial* p){
    int r=blockIdx.z,h=blockIdx.y,d=threadIdx.x,pos=*c.pos+r;
    int first=(Global?0:max(0,pos-2047))+blockIdx.x*chunk;
    int n=min(pos+1-first,chunk);
    auto& dst=p[(r*c.heads+h)*gridDim.x+blockIdx.x];
    if(n<=0||(c.error&&*c.error)){if(!d)dst.mass=0;return;}
    __shared__ float a[1024],q[128],mass,peak;
    q[d]=float(query[(r*c.heads+h)*128+d]);
    __syncthreads();
    for(int j=d;j<n;j+=128){
        int off=c.index(first+j,h/16)*128;
        float v=0;
        for(int k=0;k<128;k++){
            float key=Global?float(((KV32*)c.k)[(off+k)/32].get(k%32)):float(((B*)c.k)[off+k]);
            v=__fmaf_rn(q[k],key,v);
        }
        a[j]=v*0.08838834764831845f;
    }
    __syncthreads();
    if(!d){
        float best=-CUDART_INF_F;
        for(int j=0;j<n;j++)best=fmaxf(best,a[j]);
        peak=best;
    }
    __syncthreads();
    for(int j=d;j<n;j+=128)a[j]=float(exp(double(a[j]-peak)));
    __syncthreads();
    if(!d){
        float totals[8]={};
        for(int j=0;j<n;j++)totals[j%8]+=a[j];
        for(int step=4;step;step/=2)
            for(int j=0;j<step;j++)totals[j]+=totals[j+step];
        float den=totals[0];
        mass=den;dst.mass=1;dst.peak=peak+logf(den);
    }
    __syncthreads();
    float inv=1.f/mass,y=0;
    for(int j=0;j<n;j++){
        int off=c.index(first+j,h/16)*128+d;
        float val=Global?float(((KV32*)c.v)[off/32].get(d%32)):float(((B*)c.v)[off]);
        y=__fmaf_rn(a[j]*inv,val,y);
    }
    dst.y[d]=y;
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
        y=__fmaf_rn(y,a[i],__fmul_rn(v,w[i]));
        mass=__fmaf_rn(mass,a[i],__fmul_rn(den[i],w[i]));
    }
    B sig=B(1.f/(1.f+expf(-float(gate[idx]))));
    out[idx]=B(float(B(y/mass))*float(sig));
}
// One warp per head, one CTA per row. Share all split coefficients
// within the warp and quantize gated BF16 columns before writing back.
template<int Heads>
__global__ __launch_bounds__(Heads*32) void fused_gate(int n,const Partial* p,const B* gate,B* out,Quant z){
    int lane=threadIdx.x%32,head=threadIdx.x/32;
    int h=blockIdx.x*Heads+head;
    p+=h*n;
    float d=lane<n?p[lane].mass:0;
    float peak=d?p[lane].peak:-CUDART_INF_F,top=peak;
    #pragma unroll
    for(int j=1;j<32;j*=2){
        float x=__shfl_up_sync(~0u,top,j);
        if(lane>=j)top=fmaxf(x,top);
    }
    float last=__shfl_up_sync(~0u,top,1);
    float a=lane&&d?expf(last-top):float(!d),w=d?expf(peak-top):0.f;
    float mass=0,y[4]={};
    #pragma unroll 4
    for(int i=0;i<n;i++){
        float u=__shfl_sync(~0u,a,i),v=__shfl_sync(~0u,w,i),m=__shfl_sync(~0u,d,i);
        // Match combine (M1). With implicit contraction nvcc chooses
        // opposite FMA operands for mass and the fourth output channel.
        mass=__fmaf_rn(mass,u,__fmul_rn(m,v));
        #pragma unroll
        for(int j=0;j<4;j++)y[j]=__fmaf_rn(y[j],u,__fmul_rn(m?p[i].y[lane+32*j]:0.f,v));
    }
    B x[4];float mx=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int idx=h*128+lane+32*j;
        x[j]=B(float(B(y[j]/mass))*float(B(1.f/(1.f+expf(-float(gate[idx]))))));
        if(out)out[idx]=x[j];
        mx=fmaxf(mx,fabsf(float(x[j])));
    }
    mx=reduce<true>(mx);
    if(!threadIdx.x&&z.amax)z.amax[blockIdx.x]=mx;
    if(!z.a)return;
    half scale=__float2half_rn(fmaxf(mx*(1.f/127),0x1p-24f));
    if(!threadIdx.x)z.scale[blockIdx.x]=scale;
    int sum=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int val=min(127,max(-127,__float2int_rn(__fdiv_rn(float(x[j]),float(scale)))));
        z.a[h*128+32*j+lane]=val;
        sum+=val;
    }
    __shared__ int sums[Heads];
    sum=__reduce_add_sync(~0u,sum);
    if(!lane)sums[head]=sum;
    __syncthreads();
    if(!lane&&!(head&1))z.sum[h/2]=sums[head]+sums[head+1];
}
template<int N>
__global__ void post(B* out,Quant z){
    B v[N];
    #pragma unroll
    for(int i=0;i<N;i++)v[i]=out[(blockIdx.x*N+i)*512+threadIdx.x];
    emit(v,N*512,nullptr,z);
}
template<int G,bool S>
void launch(Cache c,int m,int chunk,const B *q,Partial *p,cudaStream_t stream){
    dim3 grid(splits(c,chunk),c.heads/G,(m+15)/16);
    if(c.global)flash<true,G,S><<<grid,S?32:G*32,0,stream>>>(c,m,chunk,q,p);
    else flash<false,G,S><<<grid,S?32:G*32,0,stream>>>(c,m,chunk,q,p);
}
constexpr int smem=(16*16+16)*128*2;
void init_attention() {
    for(auto f:{parallel_slab<true>,parallel_slab<false>}){
        auto e=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(SlabTile));
        if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
    }
    for(auto f:{partial<16,true>,partial<16,false>}) {
        auto e=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
}
template<int M,bool G>
void run(Cache c,int m,int chunk,const B *q,Partial *p,cudaStream_t stream) {
    partial<M,G><<<dim3(splits(c,chunk),c.kv()),c.heads==8?256:512,
                    (16*M+16)*128*2,stream>>>(c,m,chunk,q,p);
}
void attention(Cache c,int m,int chunk,const B *q,const B *gate,B *out,
               Partial *p,Quant z,cudaStream_t stream) {
    if(m<1 || m>128 || (chunk!=128 && chunk!=256 && chunk!=512 && chunk!=1024)
       || (c.heads!=8 && c.heads!=16 && c.heads!=32))
        throw std::invalid_argument("attention geometry");
    static const bool grouped=std::getenv("GLIMMER_LEGACY_ATTENTION")!=nullptr;
    static const bool plain=std::getenv("GLIMMER_WARP_ATTENTION")!=nullptr;
    // More independent CTAs beat the extra KV reuse on SM86 at H=32.
    // Keep the wide tiles selectable for TP and occupancy experiments.
    static const int override_gqa=getenv("GLIMMER_GQA")?atoi(getenv("GLIMMER_GQA")):0;
    const int pack=override_gqa?override_gqa:(c.global?4:2);
    static const bool ordered=std::getenv("GLIMMER_STRICT_FP32")!=nullptr;
    // One resident 87 KiB CTA per SM. Once there are more than 82
    // populated tiles, GQA sharing wins back throughput.
    static const int slab=getenv("GLIMMER_SLAB")?atoi(getenv("GLIMMER_SLAB")):-1;
    const bool few=splits(c,chunk)*c.heads<=82;
    if((slab>=0?slab:few)&&!ordered&&!override_gqa&&!grouped&&!plain&&m==16&&chunk==256){
        dim3 grid(splits(c,chunk),c.heads);
        (c.global?parallel_slab<true>:parallel_slab<false>)
            <<<grid,512,sizeof(SlabTile),stream>>>(c,q,p);
    }else if(ordered){
        dim3 grid(splits(c,chunk),c.heads,m);
        if(c.global)ordered_attention<true><<<grid,128,0,stream>>>(c,chunk,q,p);
        else ordered_attention<false><<<grid,128,0,stream>>>(c,chunk,q,p);
    }else if(m>16||(!grouped&&!plain)){
        if(m==1){
            if(c.heads==8)launch<8,true>(c,m,chunk,q,p,stream);
            else launch<16,true>(c,m,chunk,q,p,stream);
        }else if(pack==16&&c.heads>=16)launch<16,false>(c,m,chunk,q,p,stream);
        else if(pack==2)launch<2,false>(c,m,chunk,q,p,stream);
        else if(pack==4)launch<4,false>(c,m,chunk,q,p,stream);
        else launch<8,false>(c,m,chunk,q,p,stream);
    }else if(!grouped){
        dim3 grid(splits(c,chunk),c.heads/4,m);
        if(c.global)query_warp<true><<<grid,128,0,stream>>>(c,chunk,q,p);
        else query_warp<false><<<grid,128,0,stream>>>(c,chunk,q,p);
    }else if(m==1) (c.global?run<1,true>:run<1,false>)(c,m,chunk,q,p,stream);
    else (c.global?run<16,true>:run<16,false>)(c,m,chunk,q,p,stream);
    int n=splits(c,chunk);
    if((z.amax||z.a)&&!z.phase&&n<=32&&m>=8){
        if(c.heads==32)fused_gate<32><<<m,1024,0,stream>>>(n,p,gate,out,z);
        else if(c.heads==16)fused_gate<16><<<m,512,0,stream>>>(n,p,gate,out,z);
        else fused_gate<8><<<m,256,0,stream>>>(n,p,gate,out,z);
    }else if(out&&n<=1024){
        combine<<<m*c.heads,128,0,stream>>>(n,p,gate,out);
        if(z.a||z.amax){
            if(c.heads==32)post<8><<<m,512,0,stream>>>(out,z);
            else if(c.heads==16)post<4><<<m,512,0,stream>>>(out,z);
            else post<2><<<m,512,0,stream>>>(out,z);
        }
    }else if(c.heads==32) merge<8><<<m,512,0,stream>>>(n,p,gate,out,z);
    else if(c.heads==16) merge<4><<<m,512,0,stream>>>(n,p,gate,out,z);
    else merge<2><<<m,512,0,stream>>>(n,p,gate,out,z);
}
}
