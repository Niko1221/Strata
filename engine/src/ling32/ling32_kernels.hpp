// src/ling32/ling32_kernels.hpp - host-callable launchers of the Ling-3.2-Air CUDA kernels (ling32_kernels.cu).
// Activations are float32 [tokens, features], row major.  A "Q8 activation" is the Q8_1 / 64-wide form the S_K dot products use.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::ling32::gpu {

// One 64-wide Q8_1 block: int8 q[64], d = amax / 127, s = d * sum(q).  72 B (the CPU BlockQ8_1_G64 is padded to 128 B).
struct Q8Blk {
    int8_t qs[64];
    float d;
    float s;
};
static_assert(sizeof(Q8Blk) == 72, "Q8Blk is 72 B");

// y = Q8_1(x) with an FWHT-128 first when `fwht` (K % 128 == 0), else plain Q8_1 (K % 64 == 0).  out: [M, K/64] blocks.
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s);
// y = x @ H128 per 128-block, float out (the float-activation form of the routed experts' input).
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s);

// out[t][row] (+)= dot(W_row, act_t) for W an S4_K / S5_K / S6_K / S8_K matrix [rows, K] (K % 256 == 0, row-contiguous superblocks),
// t < N.  act is Q8Blk [N][K/64] (act_q8) or float [N][K].  code = 4, 5, 6 or 8.
void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate,
             cudaStream_t s);
// out[t][row] = dot(W_row, x_t) for a float32 matrix [rows, K] (routers, b_proj, g_proj).
void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s);

// y = x * rsqrt(mean(x^2) + eps) [* gamma]; gamma may be null (the lookahead routers' unit RMSNorm).
void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s);
// x[t] = dequant(row ids[t]) of an S8_K [V, D] table.
void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s);

}  // namespace strata::ling32::gpu
