#include "target_engine.hpp"
#include <stdexcept>
#include "glimmer/kernels/norm_internal.cuh"
namespace glimmer::target {
void prefill_attention(Cache,int,int,Workspace&,Quant,cudaStream_t);
__global__ void start(State *s,int m,int cap) {
    if(s->error || s->pending || s->pos<0 || s->pos>cap-m) {
        s->error=1;
        return;
    }
    s->pending=m;
    s->accepted=0;
}
__global__ void advance(State *s,int k,const int *ptr,bool discard) {
    if(ptr) k=*ptr;
    if(s->error || !s->pending || (!discard && (k<0 || k>=s->pending))) {
        s->error=2;
        return;
    }
    s->accepted=discard?0:k+1;
    s->pos+=s->accepted;
    s->pending=0;
}
void begin(State *s,int m,int cap,cudaStream_t stream) {
    if(m<1 || (m>16&&m!=64&&m!=128&&m!=256&&m!=512) || cap<m || cap>1048576) throw std::invalid_argument("shadow geometry");
    start<<<1,1,0,stream>>>(s,m,cap);
}
void finish(State *s,int k,const int *ptr,bool discard,cudaStream_t stream) {
    advance<<<1,1,0,stream>>>(s,k,ptr,discard);
}
Engine::Engine(Config cfg,Workspace buffers,Linear &l):c(cfg),w(buffers),linear(l) {
    if((c.heads!=8 && c.heads!=16 && c.heads!=32) ||
       (c.phase!=0 && c.phase!=128) || c.ffn<256 || c.ffn>19968 || c.ffn%128 ||
       (c.chunk!=256 && c.chunk!=512 && c.chunk!=1024) ||
       !w.z.amax || !w.z.sum || !w.z.a || !w.z.scale)
        throw std::invalid_argument("target configuration");
    init_attention();
}
// SUM and the residual update are complete on every rank. Replace the
// following RMSNorm and its quantized input locally, before copying taps.
__global__ void project_row(B* res,const float* direction,float scale,
                            const B* gain,B* out,Quant z,bool final) {
    constexpr int n=hidden/512;
    B x[n];
    float v[n],dot=0;
    int t=threadIdx.x;
    B* row=res+blockIdx.x*hidden;
    #pragma unroll
    for(int j=0;j<n;j++){
        int k=t+j*512;
        x[j]=row[k];
        v[j]=direction[k];
        dot=fmaf(float(x[j]),v[j],dot);
    }
    float factor=scale*reduce<false>(dot);
    float sum=0;
    #pragma unroll
    for(int j=0;j<n;j++){
        x[j]=B(fmaf(-factor,v[j],float(x[j])));
        row[t+j*512]=x[j];
        sum+=float(x[j])*float(x[j]);
    }
    float inv=1.f/sqrtf(reduce<false>(sum)/hidden+1e-5f);
    #pragma unroll
    for(int j=0;j<n;j++){
        float g=float(B(float(gain[t+j*512])+(final?0.f:1.f)));
        x[j]=B(float(x[j])*inv*g);
    }
    emit(x,hidden,out,z);
}
void Engine::shadow(int m,cudaStream_t s) {
    begin(w.state,m,c.bucket,s);
    w.z.phase=0;
    Quant none{};
    const bool no_row=c.no_row_quant&&!(c.wide_a8&&m>128);
    auto normalize=[&](Op op,const B* post,const B* pre,bool last){
        auto q=c.no_quant?none:w.z;
        if(!linear.sum_norm(op,m,w,post,pre,q,last,s))
            norm(m,w.res,w.branch,post,pre,w.x,q,last,s);
    };
    norm(m,w.res,nullptr,nullptr,c.layers[0].input,w.x,c.no_quant?none:w.z,false,s);
    for(int i=0;i<52;i++) {
        auto a=c.layers[i];
        Cache kv{w.keys[i],w.values[i],&w.state->pos,c.bucket,c.heads,i%4==3,&w.state->error};
        linear.project(Op::qkvg,i,m,hidden,w,s);
        linear.mark("attn");
        bool tp=c.heads<32;
        Quant local{};
        local.amax=w.z.amax;
        Quant z=no_row?none:(tp?local:w.z);
        if(m>128)prefill_attention(kv,m,c.chunk,w,z,s);
        else{
            prepare(kv,m,w.q,w.k,w.v,s);
            attention(kv,m,c.chunk,w.q,w.gate,w.x,w.partial,z,s);
        }
        linear.mark("verify");
        if(tp&&!no_row) {
            linear.maximum(Op::o,m,w.z.amax,s);
            quantize(m,c.heads*128,w.x,w.z,s);
        }
        linear.project(Op::o,i,m,c.heads*128,w,s);
        normalize(Op::o,a.post_attn,a.pre_ffn,false);
        linear.project(Op::gate_up,i,m,hidden,w,s);
        w.z.phase=c.phase;
        tp=c.ffn<19968;
        bool fused=c.fused&&m>=3;
        if(fused){
            std::swap(w.x,w.g);
            if(!no_row)quantize_local(m,c.ffn,w.x,tp?local:w.z,s);
        }else swiglu(m,c.ffn,w.g,w.up,w.x,no_row?none:(tp?local:w.z),s);
        if(tp&&!no_row) {
            linear.maximum(Op::down,m,w.z.amax,s);
            quantize(m,c.ffn,w.x,w.z,s);
        }
        linear.project(Op::down,i,m,c.ffn,w,s);
        if(fused)std::swap(w.x,w.g);
        w.z.phase=0;
        bool last=i==51;
        const B* gain=last?c.final:c.layers[i+1].input;
        normalize(Op::down,a.post_ffn,gain,last);
        // Layer zero has no vector. direction.1 follows block index 1.
        if(c.directions && i>=c.first && i<=c.last)
            project_row<<<m,512,0,s>>>(w.res,c.directions+(i-1)*hidden,c.scale,
                                       gain,w.x,c.no_quant?none:w.z,last);
        if(i%12==1) {
            auto e=cudaMemcpyAsync(w.taps+(i/12)*(m>16?m:16)*hidden,w.res,m*hidden*sizeof(B),
                                   cudaMemcpyDeviceToDevice,s);
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
    }
    linear.project(Op::head,52,m,hidden,w,s);
}
void Engine::commit(const int *k,cudaStream_t s) {finish(w.state,0,k,false,s);}
void Engine::commit(int k,cudaStream_t s) {finish(w.state,k,nullptr,false,s);}
void Engine::rollback(cudaStream_t s) {finish(w.state,0,nullptr,true,s);}
}
