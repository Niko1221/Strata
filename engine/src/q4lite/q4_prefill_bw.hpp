// src/q4lite/q4_prefill_bw.hpp - Blackwell sm_120 Tensor-Core dense trunk prefill:
//   1. bw_dense_gemm_qp: 2-stage 16-byte cp.async INT8 m16n8k32 kernel directly reusing
//      resident packed S8_K (qp, ep) with 0x4B400000 fast exact I2F (zero wire decode!).
//   2. bw_dense_gemm_cublaslt_fp8: dlopen("libcublasLt.so.13"/".12" / cublasLt64_*.dll)
//      FP8 E4M3 Tensor-Core GEMM for large dense trunk matrices (rows>=512, N>=128, K>=512).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// Reuses resident packed S8_K (qp int8 [rows][K], ep fp32 [rows][K/64]) with 2-stage cp.async
// and INT8 m16n8k32 + 0x4B400000 fast exact I2F. Exact per-64-group scales.
// x1, x2: pre-quantized int8 activation slices [N][K]; xs: [N][K/64] group scales; ns in {1, 2}.
bool bw_dense_gemm_qp(const int8_t* qp, const float* ep, int rows, int K, int N, int ns,
                      const int8_t* x1, const int8_t* x2, const float* xs,
                      float* out, int out_stride, int dev, cudaStream_t s);

// Optional dynamic cublasLt INT8/FP16 dense trunk GEMM (loaded via dlopen/LoadLibraryA).
// Fails soft (returns false) if cublasLt is unavailable or shape is below threshold.
bool bw_dense_gemm_cublaslt_fp8(const uint8_t* W, int code, const int8_t* qp, const float* ep,
                                int rows, int K, const float* x, int N,
                                float* out, int out_stride, int dev, cudaStream_t s);

// Lossless FP16 -> FP32 cublasLt GEMM consuming pre-converted __half activations x_f16 [N][K] (used by fused HC4 prefill down-projection).
bool bw_dense_gemm_cublaslt_x16(const uint8_t* W, int code, const int8_t* qp, const float* ep,
                                int rows, int K, const void* x_f16, int N,
                                float* out, int out_stride, int dev, cudaStream_t s);

// Eagerly load cublasLt and initialize device workspace during engine init so the first prompt chunk has zero cold-load penalty.
void bw_prefill_warmup(int dev);

void bw_prefill_release();

}  // namespace strata::q4lite::gpu
