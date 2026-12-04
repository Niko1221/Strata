// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// Batched decode steps (Q4Engine::forward_batch) set this: gemv_dense then runs 5..64 rows through gemv_s8_split too, with the arithmetic of a single row (a slot gets the lone request's bits).
inline bool g_batch_exact = false;

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N = 1..4 tokens (any N >= 1 in wide launches), K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
