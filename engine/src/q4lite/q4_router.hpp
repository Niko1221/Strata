// src/q4lite/q4_router.hpp - see q4_router.cu
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

bool router_fused_ok(int E, int D, int top_k, int N);
// STRATA_HALO_Q4: allows batched decode N = 1..256 (caller must allocate >= N zeroed uint32 counters in ctr)
bool router_fused_ok_halo(int E, int D, int top_k, int N);
// N = 1..4 tokens (ctr: N zeroed uint32): logits[E] = gate[E][D] . x, sg = sgw . x, idx / w = softmax -> top_k (lowest index on ties) -> renormalise when norm_topk.  ctr: one zeroed uint32, self-resetting.
void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s);
// out_a = A . x, out_b = B . x for two fp32 [rows_each, D] matrices (one token).
void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s);

}  // namespace strata::q4lite::gpu
