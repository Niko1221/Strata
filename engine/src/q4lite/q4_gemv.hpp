// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N >= 1 tokens (chunked by 16 above 16), K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// out[t * out_stride + r] = silu(Wg[r] . x[t]) * (Wu[r] . x[t]) over two packed S8_K matrices (shared-expert gate + up), N >= 1 tokens, K % 256 == 0.
void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// the same over the file form of an S8_K matrix (262-byte superblocks), bit-identical to gemv_s8_split of the packed copy; N = 1..4, K % 256 == 0
void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// Indexed row-subset variants for sparse --draft-vocab (row_ids[n_rows] on device, 0 <= row_ids[i] < full_rows); N = 1..4, K % 256 == 0.
void gemv_s8_split_indexed(const int8_t* q, const float* ep, const int* row_ids, int n_rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8f_indexed(const uint8_t* W, const int* row_ids, int n_rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
