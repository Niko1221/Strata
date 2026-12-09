// src/ling32/ling32_cpu_expert.hpp - routed-expert rows on the CPU, BIT-IDENTICAL to the GPU's float-activation S_K row dot (ling32_dev.cuh row_dot + warp_sum).
//
// The GPU computes one output row with a warp: lane l holds 8 consecutive weights (l * 8 .. l * 8 + 7) of every 256-weight superblock, accumulates
//     s = 0; for j in 0..7: s = fma(q_j, x_j, s);   acc = fma(eff, s, acc)       (eff = D * (scale_byte[l / 8] / 255))
// over the superblocks, and the 32 lane sums are added by the butterfly  for o in 16, 8, 4, 2, 1: v[l] += v[l ^ o].
// This file does the same arithmetic with the 32 lanes as SIMD lanes (AVX2 + FMA; a scalar fmaf fallback), so a slab computed here equals the GPU's result
// bit for bit and the greedy tokens stay identical when the CPU takes part (tested against the kernels in tests/ling32/ling32_cpu_expert_test.cu).
#pragma once

#include <cstdint>

namespace strata::ling32 {

constexpr int cpu_sk_bytes(int code) { return code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

// x[K] (K % 256 == 0) -> xT[K]: xT[sb * 256 + j * 32 + lane] = x[sb * 256 + lane * 8 + j]  (the lane-major layout of the SIMD loop); done once per activation.
void sk_transpose_x(const float* x, int K, float* xT);

// out[r] for rows r0 .. r1 - 1 of the S_K matrix at W (row r at W + r * nsb * superblock bytes), code 4 / 5 / 6 / 8, against the activation xT (nsb * 256 values).
void sk_rows_exact(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out);

}  // namespace strata::ling32
