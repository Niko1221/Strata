// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// out[r] = sum_k W[r][k] * x[k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); one token, K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, cudaStream_t s);

}  // namespace strata::q4lite::gpu
