#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "glimmer/runtime/graph.cuh"

namespace glimmer::draft {
using B=__nv_bfloat16;
constexpr int H=6656,I=19968,W=2048,Q=4096,K=1024,M=16;
constexpr int tap_layers[5]={1,13,25,37,49};
struct Candidate {float score;int id;};
struct State {
    int anchor,pos,committed_count,remaining,stopped,commit_k;
};
struct RoundOutput {
    int count,emitted_ids[M],stop_flag,pos,reserved;
};
static_assert(sizeof(RoundOutput)==80 && sizeof(Candidate)==8);
struct Selector {
    const B *projection,*predecessor,*successor;
};
struct Conv { const B *projection,*base; };
struct Layer {
    // Opaque handles to Block B W4A16 objects, W[N,K].
    const void *q,*k,*v,*o,*gate,*up,*down;
    const B *input_norm,*post_attn_norm,*q_norm,*k_norm;
    Conv attention,mlp;
};
struct Model {
    const void *fc;
    const B *hidden_norm,*norm;
    Layer layers[5];
    Selector selector;
    int parts=1;
};
struct Cache {B key[W*K],value[W*K];};
struct Scratch {
    B taps[M*5*H],ctx[M*H],x[M*H],norm[M*H],prepared[M*H],branch[M*H],delta[M*1664];
    B q[M*Q],k[M*K],v[M*K],attention[M*Q],gate[M*I],up[M*I],projected[15*256];
    Candidate candidates[15*16];
    float lattice[15*16*16];
    int ids[M],target[M];
};
// Callbacks enqueue on the supplied stream, with stable device addresses.
// embed returns raw shared embeddings (no target tok_norm). head uses scale 1, no softcap,
// skips row 0 and merges global top-16. verify writes shadow KV and [5,16,H]
// post-residual taps. publish only promotes state.committed_count rows from
// pos-committed_count; the bonus has not been evaluated. No host reads.
struct Ops {
    void* user;
    cudaError_t (*linear)(void*,const void*,const B*,B*,int m,int n,int k,cudaStream_t);
    cudaError_t (*embed)(void*,const int*,B*,cudaStream_t);
    cudaError_t (*head)(void*,const B*,Candidate*,cudaStream_t);
    cudaError_t (*verify)(void*,const State*,const int*,int*,B*,cudaStream_t);
    cudaError_t (*publish)(void*,const State*,cudaStream_t);
    cudaError_t (*conv_projection)(const B*,const B*,B*,int,int,cudaStream_t)=nullptr;
    // Fused QKV when context and noise are separate, or gate/up with
    // the two BF16 roundings used by the drafter.
    cudaError_t (*project_pair)(void*,const Layer&,Scratch*,bool qkv,cudaStream_t)=nullptr;
};
void project(const B*,const B*,B*,int,int,cudaStream_t);
void convolve(const B*,const B*,const B*,B*,int,cudaStream_t);
void select(const Selector&,const State*,const Candidate*,const B*,B*,float*,int*,cudaStream_t);
void commit(State*,const int*,const int*,RoundOutput*,cudaStream_t);
void attention(const State*,const Cache*,const B*,const B*,const B*,B*,cudaStream_t,int heads=32);
// taps may alias verify output. Populate the last W committed positions before
// decode (append successive chunks <=16 with state.pos at their end).
cudaError_t prefix(const Model&,const Ops&,State*,const B*,Cache*,int,B*,B*,B*,B*,B*,cudaStream_t);
cudaError_t append(const Model&,const Ops&,State*,const B*,Cache*,Scratch*,cudaStream_t);
cudaError_t draft16(const Model&,const Ops&,State*,Cache*,Scratch*,cudaStream_t);
class Round {
    Graph graph;
public:
    cudaError_t capture(const Model&,const Ops&,State*,B* taps,Cache*,Scratch*,RoundOutput*,RoundOutput* pinned_or_null,cudaStream_t);
    cudaError_t replay(cudaStream_t stream){return graph.replay(stream);}
};
}
