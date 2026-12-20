#pragma once
#include <stdexcept>
#include "glimmer/kernels/attn_prep.cuh"

namespace glimmer::target {
constexpr int hidden=6656;
struct Gains { const B *input,*post_attn,*pre_ffn,*post_ffn; };
struct Config {
    int heads,ffn,phase,bucket,chunk; // local heads, local I, K0%256, capacity, split
    Gains layers[52];
    const B *final;
    const float* directions=nullptr;
    float scale=1;
    int first=1,last=51;
    bool no_row_quant=false,no_quant=false,fused=false,wide_a8=false;
};
// State starts zeroed, or pos set to valid committed prefix length. Sticky
// error invalidates outputs until reset. Never interleave streams per state.
struct State {
    int pos, pending, accepted, error;
};
// Allocate max(16, prefill width) rows for all arrays, including each tap.
struct Workspace {
    State *state;
    B *decoded_k=nullptr,*decoded_v=nullptr; // one-layer global KV staging
    int *cursor=nullptr; // committed position + local 128-row slice in wide prefill
    void *keys[52],*values[52]; // per-layer Cache storage
    B *res,*branch; // [16,H]
    B *x; // [16,max(H,ffn)]
    B *q,*gate,*k,*v; // q,gate [16,heads*128], k,v [16,kv()*128]
    B *g,*up; // [16,ffn]
    B *taps; // [5,16,H], committed prefix of accepted rows valid until next shadow
    Quant z; // max width as for x, 16 FP32 maxima and FP16 scales
    Partial *partial; // 16*heads*max(splits(local),splits(global))
};
enum class Op { qkvg,o,gate_up,down,head };
// Adapter enqueues only. Input x,z are compact [rows,width]. Write BF16 Q,K,V,
// gate or g,up; O/down must finish TP SUM before writing BF16 branch.
// head consumes final x,z and owns its local logits and softcap.
// MAX must update all row maxima in-place (attention or FFN communicator).
struct Linear {
    virtual void mark(const char*) {}
    virtual ~Linear()=default;
    virtual void project(Op,int layer,int rows,int width,Workspace&,cudaStream_t)=0;
    // True when the adapter consumed the partial FP32 row and performed
    // both the TP sum and the normalization directly into res and x.
    virtual bool sum_norm(Op,int,Workspace&,const B*,const B*,Quant,bool,cudaStream_t){return false;}
    virtual void maximum(Op,int rows,float*,cudaStream_t)=0;
};
class Engine {
    Config c;
    Workspace w;
    Linear &linear;
public:
    Engine(Config,Workspace,Linear&); // initialize outside capture
    // Caller supplies normalized embeddings in res. One shadow at a time.
    void shadow(int rows,cudaStream_t);
    // k = accepted guesses, plus one implicit anchor. Device k for graph replay.
    void commit(const int *k,cudaStream_t);
    void commit(int k,cudaStream_t);
    void rollback(cudaStream_t);
    // Fully accept successive chunks of normalized embeddings. consume runs
    // after commit on the same stream and must consume taps before reuse.
    template<class Consumer>
    void prefill(const B *emb,int count,Consumer consume,cudaStream_t stream) {
        for(int r=0;r<count;r+=16) {
            int n=count-r<16?count-r:16;
            auto e=cudaMemcpyAsync(w.res,emb+size_t(r)*hidden,n*hidden*sizeof(B),
                                   cudaMemcpyDeviceToDevice,stream);
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
            shadow(n,stream);
            commit(n-1,stream);
            consume(r,n,w.taps,stream);
        }
    }
};
// Also exposed for callers driving individual layers. bucket >= rows.
// A failed begin poisons the state. Cache writes must not use invalid positions.
void begin(State*,int rows,int bucket,cudaStream_t);
void finish(State*,int k,const int *device_k,bool rollback,cudaStream_t);
}
