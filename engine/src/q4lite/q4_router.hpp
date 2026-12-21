// src/q4lite/q4_router.hpp - see q4_router.cu
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::gpu {

bool router_fused_ok(int E, int D, int top_k, int N);
// STRATA_HALO_Q4: allows batched decode N = 1..256 (caller must allocate >= N zeroed uint32 counters in ctr)
bool router_fused_ok_halo(int E, int D, int top_k, int N);
// N = 1..16 tokens (ctr: N zeroed uint32): logits[E] = gate[E][D] . x, sg = sgw . x, idx / w = softmax -> top_k (lowest index on ties) -> renormalise when norm_topk.  ctr: one zeroed uint32, self-resetting.
void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s);
// Native BF16 gate[E][D] multi-token (NT <= 4) tiled router
void router_fused_bf16(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s);
// out = W (BF16 [rows, D]) . x [N, D]
void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s);
// out_a = A . x, out_b = B . x for two BF16 [rows_each, D] matrices.
void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s);
// out_a = A . x, out_b = B . x for two fp32 [rows_each, D] matrices (one token).
void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s);
// STRATA_R9700_Q4 (gfx1201, fast mode): BF16 WMMA GEMM for FP32 weights [rows, D] x [N, D] (router e.gate & GDN W.a/W.b).
bool gemv_f32_r9700(const float* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s);

}  // namespace strata::q4lite::gpu
