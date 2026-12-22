#pragma once
// FP16 tensor-core paths for Volta (sm_70: FP16 tensor cores but no INT8 ones, so the Q8_1 kernels run there without them).
//  - repack(): once at load time, reorders a quantized matrix in place (same size, lossless) so that a warp reads it in whole cache
//    lines; the other kernels cannot read the matrix afterwards. It also measures, once per matrix shape, how many warps per CTA are
//    fastest for project(). Results never depend on that number.
//  - project(): up to 64 tokens. Weights are decoded 16 x 16 at a time straight into WMMA fragments and multiplied with 16 or 32
//    activation rows per pass.
//  - project_gemm(), attention(): prompt chunks. The unpacked FP16 rows and the KV cache go through cuBLAS FP16 GEMMs.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::glimmer::volta_tc {

// Allocates the decode tables on the current device. Call once, outside graph capture.
bool init();
bool supported(int qtype, int K, int N) noexcept;   // false until init() succeeded
bool repack(int qtype, void* W, int K, int N, cudaStream_t stream);
// FP32 x[T][K] -> the FP16 tile layout project() reads; out holds ceil16(T) * K values.
void tile_x(const float* x, __half* out, int K, int T, cudaStream_t stream);
// y[T][N] = x[T][K] * W[N][K]^T for a repacked W; x comes from tile_x().
bool project(int qtype, const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t stream);

// Prompt chunks (T > 64). The rows of a repacked W are unpacked to FP16 for a cuBLAS GEMM; x is plain row-major FP16 [T][K].
bool project_gemm(cublasHandle_t blas, int qtype, const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t stream);
// Causal attention of a prompt chunk through cuBLAS: 16 query heads per KV head, head size 128. q[T][n_head][128] (normalized, rotated),
// k / v FP16 [slot][n_kv][128] with slot = position (ring_cap <= 0) or position % ring_cap; a query at position p sees the positions
// (p - sw_win, p], all of [0, p] for sw_win == 0. out[T][n_head][128]. false: nothing usable was written, use another path.
bool attention(cublasHandle_t blas, const float* q, const __half* k, const __half* v, float* out, int pos0, int T, int n_head, int n_kv,
               int sw_win, int ring_cap, float scale, cudaStream_t stream);
// Tokens [0, tokens) of a Q4_1 KV cache as FP16 for attention(); the pointers stay valid until the next call.
bool stage_q4_1(const void* cache_k, const void* cache_v, int tokens, int n_kv, const __half** k, const __half** v, cudaStream_t stream);

// For tests and tuning: force the warps per CTA of the following project() calls (0 = the measured count), read the measured
// count of a shape, and how many CTAs of the T <= 16 kernel fit on one SM.
void debug_force_warps(int nw);
int debug_tuned_warps(int qtype, int K, int N, int T);
int debug_blocks_per_sm(int qtype, int nw);

}  // namespace strata::glimmer::volta_tc
