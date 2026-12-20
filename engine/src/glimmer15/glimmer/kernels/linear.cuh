#pragma once
#include "glimmer/weights/layout.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace glimmer::linear {
using bf = __nv_bfloat16;
struct Weight {
    Layout l;
    const uint8_t *codes;
    const Params *meta;
};
// All matrices are contiguous, row-major, device resident. Quantize a K-shard
// with the same global row scale as every other shard (pass fixed_scale).
// sums is [M,ceil((phase+K)/256)]. qdq optionally receives BF16(a*scale).
struct A8 {
    int8_t *a;
    half *scale;
    int *sums;
};
cudaError_t quantize(const bf *x,int m,int k,int phase,A8 a,bf *qdq=nullptr,
                     const half *fixed_scale=nullptr,cudaStream_t stream=nullptr);

enum class Head { none, draft16, greedy };
struct Hit { float score; int id; };
struct Job {
    Weight w[4]{};           // e.g. {Q,K,V,gate} or {gate,up}, shared K/phase
    int count=1, m=16;       // 1..16, 64 or 128. Heads require M=3..16.
    const bf *x=nullptr;     // W4A16 inputs, optionally quantized then dequantized
    A8 a{};                  // a.a != nullptr selects W4A8 instead of W4A16
    float *out=nullptr;      // FP32 [M,sum(N_i)], optional full logits for head
    bf *rounded=nullptr;     // optional BF16 linear output, same shape
    bool swiglu=false;       // count=2, N0=N1, output width N0. BF16 silu(gate)*up
    bool single_silu=false;  // Glimmer target: round only after the product
    bf *direct[4]{};         // optional separate row-major outputs for QKV or QKVG
    int split=1;             // 1..16. Ordered integer terms unless compact.
    bool compact=false;       // one FP32 term per partition, altered summation order
    // Reference TP tree. Evaluate identical K quarters on 1, 2 and 4 ranks.
    // Integer O/down only, split = 4 / local TP size. half_sums [M,4].
    bool quarters=false;
    int *half_sums=nullptr;
    int subgroup=8;          // GEMV 8/16/32. Generic M64/128 A8: 3/2/4 stages.
    int tile=0;              // 0 = auto (N16 narrow decode). 8/16/32/64 override.
                             // M64/128: 32 = single warp, otherwise N64.
    Head head=Head::none;    // fused, count=1, M>=3, tile=0/64, split=1
    int base_id=0;           // first global token ID on this rank
    int q_split=0;           // optional draft Q split <= split (M16 A16, count=3, tile=0/64)
    Hit *top=nullptr;        // [M,16] draft or [M,1] target, ties prefer smaller ID
};
// Workspace in bytes. Allocate with cudaMalloc and keep alive through stream
// completion. No allocation/synchronization/capture-hostile work in launch().
size_t workspace(const Job&);
cudaError_t launch(const Job&,void *scratch,size_t bytes,cudaStream_t stream=nullptr);
// Optional cooperative M16 target path, gate/up [19968,6656], split=1.
// Inputs and outputs must be disjoint. Supply 16*(19968/128) device floats
// for peaks. Does not materialize a BF16 output. Requires 156 resident CTAs.
cudaError_t swiglu_a8(const Job&,A8 dst,float *peaks,cudaStream_t stream=nullptr);
// Dense BF16 projection [16,K] * [N,K]^T for the ten DFlash conv projections.
cudaError_t conv_projection(const bf *x,const bf *w,bf *y,int n=1664,int k=6656,
                            cudaStream_t stream=nullptr);
cudaError_t conv_prefill(const bf *x,const bf *w,bf *y,int m,int n=1664,int k=6656,
                         cudaStream_t stream=nullptr);
} // namespace glimmer::linear
