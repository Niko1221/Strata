#pragma once
// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_kernels.hpp
// Cleanroom per-TU isolated SIMD microkernels for CPU Vision encoder (AVX2+FMA and AVX-512).
// Strictly zero third-party or external library code.

#include <cstddef>
#include <cstdint>

namespace strata::glimmer::vision_cpu {

enum class SimdLevel : int {
    Scalar = 0,
    Avx2   = 1,
    Avx512 = 2,
};

#if defined(__x86_64__) || defined(_M_X64)

// --- AVX2 + FMA + F16C kernels (compiled in glimmer_vision_avx2.cpp) ---
// MR = 6, NR = 16
void gemm_ukernel_6x16_avx2(int kb,
                            const float* ap,
                            const float* bp,
                            float* c,
                            int ldc,
                            int mr_valid,
                            int nr_valid,
                            const float* bias,
                            bool accum) noexcept;

void gelu_f32_avx2(float* data, size_t n) noexcept;

void softmax_tile_avx2(float* scores,
                       float* o_acc,
                       float* m_row,
                       float* l_row,
                       int bq,
                       int bk,
                       int bk_stride,
                       int d_pad,
                       float scale) noexcept;

void pack_bf16_panel_16_avx2(const uint16_t* w_base,
                             size_t row_stride_u16,
                             int nr_valid,
                             int kb,
                             float* bp_panel) noexcept;

void pack_f16_panel_16_avx2(const uint16_t* w_base,
                            size_t row_stride_u16,
                            int nr_valid,
                            int kb,
                            float* bp_panel) noexcept;

// --- AVX-512F/BW/VL/DQ + FMA + F16C kernels (compiled in glimmer_vision_avx512.cpp) ---
// MR = 8, NR = 32
void gemm_ukernel_8x32_avx512(int kb,
                              const float* ap,
                              const float* bp,
                              float* c,
                              int ldc,
                              int mr_valid,
                              int nr_valid,
                              const float* bias,
                              bool accum) noexcept;

void gelu_f32_avx512(float* data, size_t n) noexcept;

void softmax_tile_avx512(float* scores,
                         float* o_acc,
                         float* m_row,
                         float* l_row,
                         int bq,
                         int bk,
                         int bk_stride,
                         int d_pad,
                         float scale) noexcept;

void pack_bf16_panel_32_avx512(const uint16_t* w_base,
                               size_t row_stride_u16,
                               int nr_valid,
                               int kb,
                               float* bp_panel) noexcept;

void pack_f16_panel_32_avx512(const uint16_t* w_base,
                              size_t row_stride_u16,
                              int nr_valid,
                              int kb,
                              float* bp_panel) noexcept;

#endif // defined(__x86_64__) || defined(_M_X64)

} // namespace strata::glimmer::vision_cpu
