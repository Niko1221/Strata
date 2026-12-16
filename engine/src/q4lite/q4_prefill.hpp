// src/q4lite/q4_prefill.hpp - the dense trunk projections of prefill batches (N >= dense_tc_min_n tokens) on the tensor cores; the kernels live in q4_moe.cu (they share the expert tile body).
//
// dense_gemm(m, x, N, out, out_stride, s): out[t * out_stride + r] = W_row(r) . x[t] for an S_K matrix (codes 4, 5, 6, 8; K % 256 == 0) and float activations x [N][K].  The weights are decoded to exact fp16
// integers, the activations are split into fp16 terms (mode 0: hi + lo, 1: three terms, 4: hi only) with a power-of-two scale per 64 values, the tensor cores accumulate in fp32, every 64-group sum is scaled
// by its group scale in fp32 (Ling's gemm_sk_tc arithmetic).  Matrices with very few rows (the hyper-connection inject, 4 rows) use a plain fp32 kernel on the packed copy.  Long-K matrices with few blocks are
// split along K (fixed-order sum).  Returns false when the matrix or the device cannot be handled (the caller uses the scalar GEMV).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

extern int g_dense_tc_min_n;   // 0 = off; batches with at least this many tokens use dense_gemm
extern int g_dense_tc_mode;    // activation split: 0 / 1 / 4 (see above)
extern int g_pf_i8_moe;        // STRATA_Q4_PF_I8: routed experts of prefill batches on the int8 tensor cores (CUDA sm_80+): 0 = off (fp16 tensor cores), 1 = one int8 activation slice, 2 = two slices
extern int g_pf_i8_dense;      // the same for the dense projections (dense_gemm)
extern int g_moe_unified_override;   // -1 = follow env (STRATA_Q4_MOE_UNIFIED), 0 = force off, 1 = force on (parity tests)

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4: dense_gemm reusing the activation split already in stream s's workspace (same x, N, K as the immediately preceding dense_gemm call)
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4: fused FWHT-128 + INT8 activation split + dense_gemm (eliminates intermediate rotated float buffer)
bool dense_gemm_fwht(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4 (fast form): fused FP16->FWHT-128->INT8 activation split + dense_gemm (consumes GDN y16 directly)
bool dense_gemm_fwht_h16(const uint8_t* W, int code, int rows, int K, const uint16_t* y16, int N, float* out, int out_stride, cudaStream_t s);
// out[i] = silu(g[i]) * u[i] (the shared expert's SwiGLU after two dense_gemm calls)
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s);
// Phase 2 PR 2.4: Fused [12352, 2048] GDN input GEMM (qkv + z + a + b in 1 launch, STRATA_Q4_GDN_FUSE_IN=1)
bool dense_gemm_gdn_in_fused(const uint8_t* w_qkv, int code_qkv, int rows_qkv,
                             const uint8_t* w_z,   int code_z,   int rows_z,
                             const float*   w_a,   const float* w_b, int hv,
                             int K, const float* xr, const float* x_f32, int N,
                             float* out_qkv, float* out_z, float* out_a, float* out_b,
                             bool exact, cudaStream_t s);
void dense_release();          // frees the per-stream workspaces (before the CUDA context goes away)
// The grow-on-demand scratch of the tensor-core paths (dense_gemm / tc_split / tc8_split here, bw_dense_gemm_* in q4_prefill_bw.cu, the QSA envelopes in q4_qsa_bw.cu)
// is freed and reallocated when a larger batch comes.  A captured CUDA graph keeps the old addresses, so every reallocation bumps this counter and the engine
// re-captures its multi-row graphs (verify windows, batch steps, trees) when it moved (#8955).
uint64_t scratch_epoch();
void scratch_epoch_bump();

}  // namespace strata::q4lite::gpu
