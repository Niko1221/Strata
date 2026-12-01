// ink_sy_b70_gguf.h - Custom Intel Arc Pro B70 (Xe2 / bmg_g31) GGUF MoE Kernels
// Targets:
//   - IQ3_S & GSQ-RCO: IQ3_S(21), IQ2_S(22), IQ2_XS(17), IQ2_XXS(16), IQ1_S(19), Q2_0(42), IQ3_XXS(18)
//   - Unsloth UD-Q4_K_XL: Q4_K(12), Q5_K(13), Q6_K(14), IQ4_XS(23), IQ4_NL(20), Q8_0(8)
//
// Three Xe2-specialized execution tiers:
//   1. Exact Mode (M <= 16): 32-tile Persistent-SLM SG32 Half-Split Small-GRF GEMV with
//      cooperative SLM Codebook Preload (0 global USM iq_grids random gathers!) & 0-ULP parity.
//   2. Turbo Mode (M <= 16): Q8_1 (32-block int8x4 + d + sum) activation quantization +
//      SG32 Half-Split dp4a_s8 (`sycl::ext::oneapi::dot_acc`) integer dot-product kernels.
//   3. Turbo XMX Prefill (M >= 16): Native SG16 VNNI-2 `joint_matrix` FP16 DPAS (8x16x16,
//      stride 136, explicit captures, SLM Codebook Preload) for GGUF_RAW MoE experts.
//
// CRITICAL BATTLEMAGE B70 RULES:
//   - ZERO reqd_sub_group_size(8) anywhere (strictly SG16 and SG32!).
//   - Explicit lambda captures on all #if INK_SY_DEV_JM_SG16 kernels.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>

#include "ink_sy_codecs.h"
#include "ink_sy_common.h"
#include "ink_sy_intelarc_xmx.h"
#include "ink_sy_ops.h"

#ifndef INK_REQD_SG32
#define INK_REQD_SG32 [[sycl::reqd_sub_group_size(32)]]
#endif

namespace ink_sycl {

// 16-lane half-subgroup sum inside an SG32 (lanes 0..15 sum independently of lanes 16..31)
inline float b70_gguf_sg32_half_sum16(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

// 8-lane sub-block sum inside an SG32 (lanes 0..7, 8..15, 16..23, 24..31 sum independently)
inline int32_t b70_gguf_sg32_sum8_i32(const sycl::sub_group& sg, int32_t v) {
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

inline int8_t b70_iq4_nl_i8(uint32_t nib) {
    constexpr int8_t kLut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return kLut[nib & 15u];
}

inline int8_t b70_mxfp4_2x_i8(uint32_t nib) {
    constexpr int8_t kLut[16] = {
        0,  1,  2,  3,  4,  6,  8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return kLut[nib & 15u];
}

// ============================================================================
// 1. SLM Codebook Sizing & Cooperative Preload Helpers
// ============================================================================

template <uint32_t T>
constexpr size_t b70_gguf_grid_u64_len() {
    if constexpr (T == 16u) return 256;   // IQ2_XXS (2 KiB)
    if constexpr (T == 17u) return 512;   // IQ2_XS  (4 KiB)
    if constexpr (T == 22u) return 1024;  // IQ2_S   (8 KiB)
    if constexpr (T == 19u) return 2048;  // IQ1_S   (16 KiB)
    return 1;
}

template <uint32_t T>
constexpr size_t b70_gguf_grid_u32_len() {
    if constexpr (T == 21u) return 512;   // IQ3_S   (2 KiB)
    if constexpr (T == 18u) return 256;   // IQ3_XXS (1 KiB)
    return 1;
}

template <uint32_t T>
constexpr bool b70_gguf_needs_ksigns() {
    return (T == 16u || T == 17u || T == 18u);
}

template <uint32_t T, class Acc64, class Acc32, class AccSign>
inline void b70_gguf_preload_slm_lut(int tid, int wg_size, const InkSyIqGridTable* g,
                                     Acc64& s_g64, Acc32& s_g32, AccSign& s_sgn) {
    if constexpr (T == 21u) {
        for (int i = tid; i < 512; i += wg_size) s_g32[i] = g->iq3s_grid[i];
    } else if constexpr (T == 18u) {
        for (int i = tid; i < 256; i += wg_size) s_g32[i] = g->iq3xxs_grid[i];
        if (tid < 128) s_sgn[tid] = g->ksigns_iq2[tid];
    } else if constexpr (T == 16u) {
        for (int i = tid; i < 256; i += wg_size) s_g64[i] = g->iq2xxs_grid[i];
        if (tid < 128) s_sgn[tid] = g->ksigns_iq2[tid];
    } else if constexpr (T == 17u) {
        for (int i = tid; i < 512; i += wg_size) s_g64[i] = g->iq2xs_grid[i];
        if (tid < 128) s_sgn[tid] = g->ksigns_iq2[tid];
    } else if constexpr (T == 22u) {
        for (int i = tid; i < 1024; i += wg_size) s_g64[i] = g->iq2s_grid[i];
    } else if constexpr (T == 19u) {
        for (int i = tid; i < 2048; i += wg_size) s_g64[i] = g->iq1s_grid[i];
    }
    (void)g; (void)s_g64; (void)s_g32; (void)s_sgn;
}

// Compile-time specialized, SLM-LUT-backed 8-weight FP32 decoder (0 global LUT gathers, 0 switch!)
template <uint32_t T, class Acc64, class Acc32, class AccSign>
inline void b70_gguf_decode_8_slm(const uint8_t* row, int col, float ext_sc, float* out,
                                  const Acc64& s_g64, const Acc32& s_g32, const AccSign& s_sgn) {
    if constexpr (T == 21u) {  // IQ3_S (110 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 110u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t qh = b[66 + sub];
        const uint8_t* qs = b + 2 + sub * 8;
        const uint32_t i1 = (uint32_t)qs[2 * l4]     | (((uint32_t)qh << (8 - 2 * l4)) & 256u);
        const uint32_t i2 = (uint32_t)qs[2 * l4 + 1] | (((uint32_t)qh << (7 - 2 * l4)) & 256u);
        const uint8_t sg = b[74 + sub * 4 + l4];
        const uint8_t scb = b[106 + (sub >> 1)];
        const float dl = d * (float)(1 + 2 * (int)((scb >> (4 * (sub & 1))) & 0xFu));
        const uint32_t w0 = s_g32[i1];
        const uint32_t w1 = s_g32[i2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v0 = (float)((w0 >> (i * 8)) & 0xFFu) * dl;
            const float v1 = (float)((w1 >> (i * 8)) & 0xFFu) * dl;
            out[i]     = (sg & (1u << i)) ? -v0 : v0;
            out[i + 4] = (sg & (1u << (i + 4))) ? -v1 : v1;
        }
    } else if constexpr (T == 22u) {  // IQ2_S (82 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 82u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t qh = b[66 + sub];
        const uint8_t sc = b[74 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)qh << (8 - 2 * l4)) & 0x300u);
        const uint8_t sg = b[34 + sub * 4 + l4];
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint64_t g = s_g64[gi];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if constexpr (T == 17u) {  // IQ2_XS (74 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 74u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint16_t qv = ld16(b + 2 + sub * 8 + l4 * 2);
        const uint8_t sc = b[66 + sub];
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint8_t sg = s_sgn[qv >> 9];
        const uint64_t g = s_g64[qv & 511u];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if constexpr (T == 16u) {  // IQ2_XXS (66 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 66u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint8_t* q = b + 2 + sub * 8;
        const uint32_t gi = sy_ld32(q);
        const uint32_t sw = sy_ld32(q + 4);
        const float dl = d * (0.5f + (float)(sw >> 28)) * 0.25f;
        const uint8_t sg = s_sgn[(sw >> (7 * l4)) & 127u];
        const uint64_t g = s_g64[(gi >> (8 * l4)) & 0xFFu];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = (float)((g >> (i * 8)) & 0xFFu) * dl;
            out[i] = (sg & (1u << i)) ? -v : v;
        }
    } else if constexpr (T == 19u) {  // IQ1_S (50 B / 256, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 8) * 50u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint16_t qh = ld16(b + 34 + sub * 2);
        const float dl = d * (float)(2 * (int)((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)(qh >> (3 * l4)) & 7u) << 8);
        const uint64_t g = s_g64[gi];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int8_t qv = (int8_t)((g >> (i * 8)) & 0xFFu);
            out[i] = dl * ((float)qv + delta);
        }
    } else if constexpr (T == 42u) {  // Q2_0 (18 B / 64, GSQ-RCO)
        const uint8_t* b = row + (size_t)(col >> 6) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j0 = col & 63;
        const uint16_t pk = ld16(b + 2 + (j0 >> 2));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = (int)((pk >> (2 * i)) & 3u) - 1;
            out[i] = d * (float)q;
        }
    } else if constexpr (T == 18u) {  // IQ3_XXS (98 B / 256)
        const uint8_t* b = row + (size_t)(col >> 8) * 98u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, ib = j >> 5, l = (j & 31) >> 3;
        const uint32_t aux = sy_ld32(b + 66 + ib * 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t signs = s_sgn[(aux >> (7 * l)) & 127u];
        const uint32_t g0 = s_g32[b[2 + ib * 8 + l * 2 + 0]];
        const uint32_t g1 = s_g32[b[2 + ib * 8 + l * 2 + 1]];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v0 = (float)((g0 >> (i * 8)) & 0xFFu) * db;
            const float v1 = (float)((g1 >> (i * 8)) & 0xFFu) * db;
            out[i]     = (signs & (1u << i)) ? -v0 : v0;
            out[i + 4] = (signs & (1u << (i + 4))) ? -v1 : v1;
        }
    } else if constexpr (T == 12u) {  // Q4_K (144 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 8) * 144u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int j = col & 255, g = j >> 6, is_hi = (j >> 5) & 1, is = g * 2 + is_hi;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint8_t* qs = b + 16 + g * 32 + (j & 31);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
        const int sh = is_hi ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = d1 * (float)(((q0 >> (8 * i + sh)) & 0xFu)) - m1;
            out[i + 4] = d1 * (float)(((q1 >> (8 * i + sh)) & 0xFu)) - m1;
        }
    } else if constexpr (T == 13u) {  // Q5_K (176 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 8) * 176u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int j = col & 255, g = j >> 6, is_hi = (j >> 5) & 1, is = g * 2 + is_hi;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint8_t* qh = b + 16 + (j & 31);
        const uint8_t* qs = b + 48 + g * 32 + (j & 31);
        const uint32_t h0 = sy_ld32(qh), h1 = sy_ld32(qh + 4);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
        const int sh = is_hi ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v0 = ((q0 >> (8 * i + sh)) & 0xFu) | ((((h0 >> (8 * i + is)) & 1u)) << 4);
            const uint32_t v1 = ((q1 >> (8 * i + sh)) & 0xFu) | ((((h1 >> (8 * i + is)) & 1u)) << 4);
            out[i]     = d1 * (float)v0 - m1;
            out[i + 4] = d1 * (float)v1 - m1;
        }
    } else if constexpr (T == 14u) {  // Q6_K (210 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 8) * 210u;
        const float d = h2f_bits(ld16(b + 208)) * ext_sc;
        const int j = col & 255, h = j >> 7, q4 = (j >> 5) & 3, l0 = j & 31;
        const uint8_t* ql = b + h * 64 + ((q4 & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + h * 32 + l0;
        const float sc = d * (float)((int8_t)b[192 + h * 8 + q4 * 2 + (l0 >> 4)]);
        const int sh_ql = (q4 >= 2) ? 4 : 0;
        const int sh_qh = q4 * 2;
        const uint32_t ql0 = sy_ld32(ql), ql1 = sy_ld32(ql + 4);
        const uint32_t qh0 = sy_ld32(qh), qh1 = sy_ld32(qh + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v0 = (int)((((ql0 >> (8 * i + sh_ql)) & 0xFu) | (((qh0 >> (8 * i + sh_qh)) & 3u) << 4))) - 32;
            const int v1 = (int)((((ql1 >> (8 * i + sh_ql)) & 0xFu) | (((qh1 >> (8 * i + sh_qh)) & 3u) << 4))) - 32;
            out[i]     = sc * (float)v0;
            out[i + 4] = sc * (float)v1;
        }
    } else if constexpr (T == 23u) {  // IQ4_XS (136 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 8) * 136u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint16_t sh = ld16(b + 2);
        const int j = col & 255, ib = j >> 5, l = j & 31;
        const int ls = (int)(((b[4 + (ib >> 1)] >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = d * (float)ls;
        const uint8_t* qs = b + 8 + ib * 16 + (l & 15);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
        const int shift = (l >= 16) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = dl * sy_iq4_nl((q0 >> (8 * i + shift)) & 0xFu);
            out[i + 4] = dl * sy_iq4_nl((q1 >> (8 * i + shift)) & 0xFu);
        }
    } else if constexpr (T == 20u) {  // IQ4_NL (18 B / 32, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 5) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = col & 31, shift = (l >= 16) ? 4 : 0;
        const uint8_t* qs = b + 2 + (l & 15);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = d * sy_iq4_nl((q0 >> (8 * i + shift)) & 0xFu);
            out[i + 4] = d * sy_iq4_nl((q1 >> (8 * i + shift)) & 0xFu);
        }
    } else if constexpr (T == 8u) {  // Q8_0 (34 B / 32, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(col >> 5) * 34u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint8_t* qs = b + 2 + (col & 31);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = d * (float)(int8_t)((q0 >> (8 * i)) & 0xFFu);
            out[i + 4] = d * (float)(int8_t)((q1 >> (8 * i)) & 0xFFu);
        }
    } else if constexpr (T == 2u) {  // Q4_0 (18 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = col & 31, shift = (l >= 16) ? 4 : 0;
        const uint8_t* qs = b + 2 + (l & 15);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = d * (float)((int)((q0 >> (8 * i + shift)) & 0xFu) - 8);
            out[i + 4] = d * (float)((int)((q1 >> (8 * i + shift)) & 0xFu) - 8);
        }
    } else if constexpr (T == 39u) {  // MXFP4 (17 B / 32)
        const uint8_t* b = row + (size_t)(col >> 5) * 17u;
        const float d = ue8m0_to_f32(b[0]) * 2.0f * ext_sc;
        const int l = col & 31, shift = (l >= 16) ? 4 : 0;
        const uint8_t* qs = b + 1 + (l & 15);
        const uint32_t q0 = sy_ld32(qs), q1 = sy_ld32(qs + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i]     = d * e2m1_lut((q0 >> (8 * i + shift)) & 0xFu);
            out[i + 4] = d * e2m1_lut((q1 >> (8 * i + shift)) & 0xFu);
        }
    }
    (void)s_g64; (void)s_g32; (void)s_sgn;
}

// ============================================================================
// 2. Tier 1: Exact 32-Tile Persistent-SLM SG32 Half-Split GGUF MoE (0-ULP Exact!)
// ============================================================================

template <uint32_t GT>
inline void k_b70_moe_gu_gguf_exact_sg32(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t G64 = b70_gguf_grid_u64_len<GT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<GT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<GT>() ? 128 : 1;
    // IQ1_S uses 16 KiB codebook + 9 KiB s_x = 25 KiB/WG -> 32 WGs (4/core = 100 KiB <= 128 KiB SLM/core) fits cleanly!
    const size_t rb_2304 = sy_gguf_row_bytes(GT, 2304);

    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1>    s_x(2304, h);
            sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
            sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
            sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                for (int idx = tid; idx < 576; idx += 256) {
                    const sycl::float4 v = x4[idx];
                    const int d = idx * 4;
                    s_x[d + 0] = v.x(); s_x[d + 1] = v.y(); s_x[d + 2] = v.z(); s_x[d + 3] = v.w();
                }
                b70_gguf_preload_slm_lut<GT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const bool ilv = (hdr->flags & 1u) != 0;
                const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

                for (int r = r_base; r < 1152; r += 256) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb_2304;
                    float acc = 0.0f;
                    for (int unit = lane16; unit < 288; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_slm<GT>(rw, col, ext_sc, w, s_g64, s_g32, s_sgn);
                        float d = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) d += w[t] * s_x[col + t];
                        acc += d;
                    }
                    const float sum_h = b70_gguf_sg32_half_sum16(sg, acc);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) {
                        const float out_v = situ_act(sum_h, u_val);
                        for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                    }
                }
            });
        });
        return;
    }

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int r = (int)it.get_group(1) * 8 + sgi;

            b70_gguf_preload_slm_lut<GT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());
            if (r >= 1152) return;

            const int e = uexp[y], off = uoff[y], n = ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const bool ilv = (hdr->flags & 1u) != 0;
            const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;
            const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
            const uint8_t* rw = body + 32 + (size_t)row_idx * rb_2304;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4], tk[4];
                for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
                float acc[4] = {0, 0, 0, 0};
                for (int unit = lane16; unit < 288; unit += 16) {
                    const int col = unit << 3;
                    float w[8];
                    b70_gguf_decode_8_slm<GT>(rw, col, ext_sc, w, s_g64, s_g32, s_sgn);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = x_in + (size_t)tk[i] * 2304 + col;
                        float d = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) d += w[t] * xp[t];
                        acc[i] += d;
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float sum_h = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(sum_h, u_val);
                }
            }
        });
    });
}

template <uint32_t DT>
inline void k_b70_moe_dn_gguf_exact_sg32(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t G64 = b70_gguf_grid_u64_len<DT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<DT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<DT>() ? 128 : 1;
    // Note: K=1152 is NOT divisible by 256 (1152 = 36*32 = 18*64), so GGUF ffn_down_exps always uses 32/64-block types (Q2_0, IQ4_NL, Q8_0, Q4_0, MXFP4).
    const size_t rb_1152 = sy_gguf_row_bytes(DT, 1152);
    if (rb_1152 == 0) return;

    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1>    s_h(1152, h);
            sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
            sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
            sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int rp_base = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                for (int idx = tid; idx < 288; idx += 256) {
                    const sycl::float4 v = h4[idx];
                    const int d = idx * 4;
                    s_h[d + 0] = v.x(); s_h[d + 1] = v.y(); s_h[d + 2] = v.z(); s_h[d + 3] = v.w();
                }
                b70_gguf_preload_slm_lut<DT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const size_t rb = sy_gguf_row_bytes(DT, 1152);
                const float ext_sc = hdr->dn_scale;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;
                    float acc = 0.0f;
                    for (int unit = lane16; unit < 144; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_slm<DT>(rw, col, ext_sc, w, s_g64, s_g32, s_sgn);
                        float d = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) d += w[t] * s_h[col + t];
                        acc += d;
                    }
                    const float v = b70_gguf_sg32_half_sum16(sg, acc);
                    if (lane16 == 0) {
                        for (int i = 0; i < n; ++i) {
                            const int pid = pair_list[off + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
            });
        });
        return;
    }

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int rp = (int)it.get_group(1) * 8 + sgi;

            b70_gguf_preload_slm_lut<DT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());
            if (rp >= 1152) return;

            const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const size_t rb = sy_gguf_row_bytes(DT, 1152);
            const float ext_sc = hdr->dn_scale;
            const int row = 2 * rp + half_id;
            const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4];
                for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
                float acc[4] = {0, 0, 0, 0};
                for (int unit = lane16; unit < 144; unit += 16) {
                    const int col = unit << 3;
                    float w[8];
                    b70_gguf_decode_8_slm<DT>(rw, col, ext_sc, w, s_g64, s_g32, s_sgn);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_act + (size_t)pid[i] * 1152 + col;
                        float d = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) d += w[t] * xp[t];
                        acc[i] += d;
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    if (lane16 == 0) y_pairs[(size_t)pid[i] * 2304 + row] = v * topk_w[pid[i]];
                }
            }
        });
    });
}

// ============================================================================
// 3. Tier 2: Turbo Q8_1 + SG32 Half-Split dp4a_s8 (`dot_acc`) GGUF MoE (M <= 16)
// ============================================================================

struct alignas(16) InkSyQ8_1_G32 {
    int32_t qs4[8];  // 32 x int8_t packed as 8 x int32_t (4 int8s per lane g4 in 0..7)
    float d;         // amax / 127.0f
    float s;         // d * sum(qs[0..31]) (exact zero-point compensation for Q4_K / Q5_K / IQ1_S!)
    float pad0;
    float pad1;
};
static_assert(sizeof(InkSyQ8_1_G32) == 48, "InkSyQ8_1_G32 size");

// Quantize X [rows, K] (K multiple of 32) -> InkSyQ8_1_G32 [rows * (K/32)]
// 1 SG16 = 2 blocks of 32 floats (8 lanes per 32-block, each lane quantizes 4 contiguous floats -> 1 int32_t!)
inline void k_b70_quant_q8_1_g32_sg16(const float* X, int total_blocks32, InkSyQ8_1_G32* out_q8) {
    const int n_wg = (total_blocks32 + 31) / 32;  // 256 threads = 16 SG16 = 32 blocks/WG
    Q().parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        auto sg = it.get_sub_group();
        const int lane = (int)it.get_local_id(0) & 15;
        const int sub = lane >> 3, g4 = lane & 7;
        const int blk = (int)it.get_group(0) * 32 + ((int)it.get_local_id(0) >> 4) * 2 + sub;
        const sycl::float4 xv = (blk < total_blocks32)
            ? *reinterpret_cast<const sycl::float4*>(X + (size_t)blk * 32 + g4 * 4)
            : sycl::float4(0.0f);
        float amax = sycl::fmax(sycl::fmax(sycl::fabs(xv.x()), sycl::fabs(xv.y())),
                                sycl::fmax(sycl::fabs(xv.z()), sycl::fabs(xv.w())));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = sycl::clamp((int)sycl::rint(xv.x() * inv), -127, 127);
        const int q1 = sycl::clamp((int)sycl::rint(xv.y() * inv), -127, 127);
        const int q2 = sycl::clamp((int)sycl::rint(xv.z() * inv), -127, 127);
        const int q3 = sycl::clamp((int)sycl::rint(xv.w() * inv), -127, 127);
        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += sycl::permute_group_by_xor(sg, qsum, 4);
        qsum += sycl::permute_group_by_xor(sg, qsum, 2);
        qsum += sycl::permute_group_by_xor(sg, qsum, 1);
        if (blk < total_blocks32) {
            const sycl::char4 pk((int8_t)q0, (int8_t)q1, (int8_t)q2, (int8_t)q3);
            out_q8[blk].qs4[g4] = sycl::bit_cast<int32_t>(pk);
            if (g4 == 0) {
                out_q8[blk].d = d;
                out_q8[blk].s = d * (float)qsum;
            }
        }
    });
}

// Helper: unpack 4 weights at (b32, g4 in 0..7) and compute sub-block contribution with dp4a_s8!
// Returns per-lane float partial product (summing across all 16 lanes of half-SG32 yields the full row dot product!).
template <uint32_t T, class Acc64, class Acc32, class AccSign>
inline float b70_gguf_dp4a_step(
    const sycl::sub_group& sg, const uint8_t* row, int b32, int g4, float ext_sc,
    int32_t x_qs4, float x_d, float x_s,
    const Acc64& s_g64, const Acc32& s_g32, const AccSign& s_sgn) {
    if constexpr (T == 21u) {  // IQ3_S (110 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 110u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t qh = b[66 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 8 + g4] | (((uint32_t)qh << (8 - g4)) & 256u);
        const uint8_t sn = (b[74 + sub * 4 + l4] >> (4 * odd)) & 0xFu;
        const uint8_t scb = b[106 + (sub >> 1)];
        const float dl = d * (float)(1 + 2 * (int)((scb >> (4 * (sub & 1))) & 0xFu));
        const auto u4 = sycl::bit_cast<sycl::uchar4>(s_g32[gi]);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        const int32_t dot4 = dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0);
        return (float)dot4 * (dl * x_d);
    } else if constexpr (T == 22u) {  // IQ2_S (82 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 82u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t qh = b[66 + sub], sc = b[74 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)qh << (8 - 2 * l4)) & 0x300u);
        const uint8_t sn = (b[34 + sub * 4 + l4] >> (4 * odd)) & 0xFu;
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint32_t w32 = (uint32_t)(s_g64[gi] >> (32 * odd));
        const auto u4 = sycl::bit_cast<sycl::uchar4>(w32);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (dl * x_d);
    } else if constexpr (T == 17u) {  // IQ2_XS (74 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 74u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint16_t qv = ld16(b + 2 + sub * 8 + l4 * 2);
        const uint8_t sc = b[66 + sub];
        const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint8_t sn = (s_sgn[qv >> 9] >> (4 * odd)) & 0xFu;
        const uint32_t w32 = (uint32_t)(s_g64[qv & 511u] >> (32 * odd));
        const auto u4 = sycl::bit_cast<sycl::uchar4>(w32);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (dl * x_d);
    } else if constexpr (T == 16u) {  // IQ2_XXS (66 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 66u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t* q = b + 2 + sub * 8;
        const uint32_t gi = sy_ld32(q), sw = sy_ld32(q + 4);
        const float dl = d * (0.5f + (float)(sw >> 28)) * 0.25f;
        const uint8_t sn = (s_sgn[(sw >> (7 * l4)) & 127u] >> (4 * odd)) & 0xFu;
        const uint32_t w32 = (uint32_t)(s_g64[(gi >> (8 * l4)) & 0xFFu] >> (32 * odd));
        const auto u4 = sycl::bit_cast<sycl::uchar4>(w32);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (dl * x_d);
    } else if constexpr (T == 19u) {  // IQ1_S (50 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 50u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint16_t qh = ld16(b + 34 + sub * 2);
        const float dl = d * (float)(2 * (int)((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)(qh >> (3 * l4)) & 7u) << 8);
        const int32_t w_s8x4 = (int32_t)(uint32_t)(s_g64[gi] >> (32 * odd));
        const int32_t dot4 = dp4a_s8(w_s8x4, x_qs4, 0);
        return dl * (x_d * (float)dot4 + ((g4 == 0) ? (delta * x_s) : 0.0f));
    } else if constexpr (T == 42u) {  // Q2_0 (18 B / 64, 1 byte per lane = 4 x 2b weights!)
        const uint8_t* b = row + (size_t)(b32 >> 1) * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint8_t qb = b[2 + (b32 & 1) * 8 + g4];
        const sycl::char4 w4(
            (int8_t)((int)((qb >> 0) & 3u) - 1),
            (int8_t)((int)((qb >> 2) & 3u) - 1),
            (int8_t)((int)((qb >> 4) & 3u) - 1),
            (int8_t)((int)((qb >> 6) & 3u) - 1));
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (d * x_d);
    } else if constexpr (T == 18u) {  // IQ3_XXS (98 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 98u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int ib = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint32_t aux = sy_ld32(b + 66 + ib * 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t sn = (s_sgn[(aux >> (7 * l4)) & 127u] >> (4 * odd)) & 0xFu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(s_g32[b[2 + ib * 8 + g4]]);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (db * x_d);
    } else if constexpr (T == 12u) {  // Q4_K (144 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 144u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int is = b32 & 7, g = is >> 1, is_hi = is & 1;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint32_t qw = (sy_ld32(b + 16 + g * 32 + g4 * 4) >> (is_hi ? 4 : 0)) & 0x0F0F0F0Fu;
        const int32_t dot4 = dp4a_s8((int32_t)qw, x_qs4, 0);
        return (float)dot4 * (d1 * x_d) - ((g4 == 0) ? (m1 * x_s) : 0.0f);
    } else if constexpr (T == 13u) {  // Q5_K (176 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 176u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int is = b32 & 7, g = is >> 1, is_hi = is & 1;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        const float d1 = d * (float)s, m1 = dmin * (float)m;
        const uint32_t ql = (sy_ld32(b + 48 + g * 32 + g4 * 4) >> (is_hi ? 4 : 0)) & 0x0F0F0F0Fu;
        const uint32_t qh = ((sy_ld32(b + 16 + g4 * 4) >> is) & 0x01010101u) << 4;
        const int32_t dot4 = dp4a_s8((int32_t)(ql | qh), x_qs4, 0);
        return (float)dot4 * (d1 * x_d) - ((g4 == 0) ? (m1 * x_s) : 0.0f);
    } else if constexpr (T == 14u) {  // Q6_K (210 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 210u;
        const float d = h2f_bits(ld16(b + 208)) * ext_sc;
        const int sub = b32 & 7, h = sub >> 2, q4 = sub & 3, l0 = g4 * 4;
        const uint32_t ql = (sy_ld32(b + h * 64 + ((q4 & 1) ? 32 : 0) + l0) >> ((q4 >= 2) ? 4 : 0)) & 0x0F0F0F0Fu;
        const uint32_t qh = ((sy_ld32(b + 128 + h * 32 + l0) >> (q4 * 2)) & 0x03030303u) << 4;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(ql | qh);
        const sycl::char4 w4((int8_t)((int)u4[0] - 32), (int8_t)((int)u4[1] - 32),
                             (int8_t)((int)u4[2] - 32), (int8_t)((int)u4[3] - 32));
        const float sc = d * (float)((int8_t)b[192 + h * 8 + q4 * 2 + (g4 >> 2)]);
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (sc * x_d);
    } else if constexpr (T == 23u) {  // IQ4_XS (136 B / 256, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 136u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint16_t sh = ld16(b + 2);
        const int ib = b32 & 7, l = g4 * 4;
        const int ls = (int)(((b[4 + (ib >> 1)] >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const float dl = d * (float)ls;
        const uint32_t qw = sy_ld32(b + 8 + ib * 16 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_iq4_nl_i8(qw >> 0), b70_iq4_nl_i8(qw >> 8),
            b70_iq4_nl_i8(qw >> 16), b70_iq4_nl_i8(qw >> 24));
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (dl * x_d);
    } else if constexpr (T == 20u) {  // IQ4_NL (18 B / 32, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)b32 * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = sy_ld32(b + 2 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_iq4_nl_i8(qw >> 0), b70_iq4_nl_i8(qw >> 8),
            b70_iq4_nl_i8(qw >> 16), b70_iq4_nl_i8(qw >> 24));
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (d * x_d);
    } else if constexpr (T == 8u) {  // Q8_0 (34 B / 32, UD-Q4_K_XL)
        const uint8_t* b = row + (size_t)b32 * 34u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int32_t qw = (int32_t)sy_ld32(b + 2 + g4 * 4);
        return (float)dp4a_s8(qw, x_qs4, 0) * (d * x_d);
    } else if constexpr (T == 2u) {  // Q4_0 (18 B / 32)
        const uint8_t* b = row + (size_t)b32 * 18u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = (sy_ld32(b + 2 + (l & 15)) >> ((l >= 16) ? 4 : 0)) & 0x0F0F0F0Fu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(qw);
        const sycl::char4 w4((int8_t)((int)u4[0] - 8), (int8_t)((int)u4[1] - 8),
                             (int8_t)((int)u4[2] - 8), (int8_t)((int)u4[3] - 8));
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (d * x_d);
    } else if constexpr (T == 39u) {  // MXFP4 (17 B / 32: 2*e2m1 is exact int8!)
        const uint8_t* b = row + (size_t)b32 * 17u;
        const float d = ue8m0_to_f32(b[0]) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = sy_ld32(b + 1 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_mxfp4_2x_i8(qw >> 0), b70_mxfp4_2x_i8(qw >> 8),
            b70_mxfp4_2x_i8(qw >> 16), b70_mxfp4_2x_i8(qw >> 24));
        return (float)dp4a_s8(sycl::bit_cast<int32_t>(w4), x_qs4, 0) * (d * x_d);
    }
    (void)sg; (void)s_g64; (void)s_g32; (void)s_sgn; (void)x_s;
    return 0.0f;
}

template <uint32_t GT>
inline void k_b70_moe_gu_gguf_dp4a_sg32(
    const InkSyExpertDev* ex_layer, const InkSyQ8_1_G32* xq_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t G64 = b70_gguf_grid_u64_len<GT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<GT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<GT>() ? 128 : 1;

    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<InkSyQ8_1_G32, 1> s_xq(72, h);  // 3.375 KiB in SLM!
            sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
            sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
            sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int sub_off = lane16 >> 3, g4 = lane16 & 7;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                if (tid < 72) s_xq[tid] = xq_in[tid];
                b70_gguf_preload_slm_lut<GT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const size_t rb = sy_gguf_row_bytes(GT, 2304);
                const bool ilv = (hdr->flags & 1u) != 0;
                const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

                for (int r = r_base; r < 1152; r += 256) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb;
                    float acc = 0.0f;
                    // 72 blocks of 32 weights -> 36 iterations of 2 blocks (64 weights/step across 16 lanes!)
                    for (int b0 = 0; b0 < 72; b0 += 2) {
                        const int b32 = b0 + sub_off;
                        const InkSyQ8_1_G32 xb = s_xq[b32];
                        acc += b70_gguf_dp4a_step<GT>(sg, rw, b32, g4, ext_sc, xb.qs4[g4], xb.d, xb.s, s_g64, s_g32, s_sgn);
                    }
                    const float sum_h = b70_gguf_sg32_half_sum16(sg, acc);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) {
                        const float out_v = situ_act(sum_h, u_val);
                        for (int i = 0; i < n; ++i) h_act[(size_t)pair_list[off + i] * 1152 + r] = out_v;
                    }
                }
            });
        });
        return;
    }

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int sub_off = lane16 >> 3, g4 = lane16 & 7;
            const int r = (int)it.get_group(1) * 8 + sgi;

            b70_gguf_preload_slm_lut<GT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());
            if (r >= 1152) return;

            const int e = uexp[y], off = uoff[y], n = ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const size_t rb = sy_gguf_row_bytes(GT, 2304);
            const bool ilv = (hdr->flags & 1u) != 0;
            const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;
            const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
            const uint8_t* rw = body + 32 + (size_t)row_idx * rb;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4], tk[4];
                for (int i = 0; i < mm; ++i) { pid[i] = pair_list[off + t0 + i]; tk[i] = pid[i] >> 3; }
                float acc[4] = {0, 0, 0, 0};
                for (int b0 = 0; b0 < 72; b0 += 2) {
                    const int b32 = b0 + sub_off;
                    for (int i = 0; i < mm; ++i) {
                        const InkSyQ8_1_G32 xb = xq_in[(size_t)tk[i] * 72 + b32];
                        acc[i] += b70_gguf_dp4a_step<GT>(sg, rw, b32, g4, ext_sc, xb.qs4[g4], xb.d, xb.s, s_g64, s_g32, s_sgn);
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float sum_h = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) h_act[(size_t)pid[i] * 1152 + r] = situ_act(sum_h, u_val);
                }
            }
        });
    });
}

template <uint32_t DT>
inline void k_b70_moe_dn_gguf_dp4a_sg32(
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const InkSyQ8_1_G32* hq_in, float* y_pairs, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t G64 = b70_gguf_grid_u64_len<DT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<DT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<DT>() ? 128 : 1;

    if (M == 1) {
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<InkSyQ8_1_G32, 1> s_hq(36, h);  // 1.6875 KiB in SLM!
            sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
            sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
            sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int yy = (int)it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int sub_off = lane16 >> 3, g4 = lane16 & 7;
                const int rp_base = (int)it.get_group(1) * 8 + sgi;

                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const int pid0 = pair_list[off];
                if (tid < 36) s_hq[tid] = hq_in[(size_t)pid0 * 36 + tid];
                b70_gguf_preload_slm_lut<DT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const size_t rb = sy_gguf_row_bytes(DT, 1152);
                const float ext_sc = hdr->dn_scale;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;
                    float acc = 0.0f;
                    // 36 blocks of 32 weights -> 18 iterations of 2 blocks!
                    for (int b0 = 0; b0 < 36; b0 += 2) {
                        const int b32 = b0 + sub_off;
                        const InkSyQ8_1_G32 hb = s_hq[b32];
                        acc += b70_gguf_dp4a_step<DT>(sg, rw, b32, g4, ext_sc, hb.qs4[g4], hb.d, hb.s, s_g64, s_g32, s_sgn);
                    }
                    const float v = b70_gguf_sg32_half_sum16(sg, acc);
                    if (lane16 == 0) {
                        for (int i = 0; i < n; ++i) {
                            const int pid = pair_list[off + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
            });
        });
        return;
    }

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(144, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int sub_off = lane16 >> 3, g4 = lane16 & 7;
            const int rp = (int)it.get_group(1) * 8 + sgi;

            b70_gguf_preload_slm_lut<DT>(tid, 256, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());
            if (rp >= 1152) return;

            const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const size_t rb = sy_gguf_row_bytes(DT, 1152);
            const float ext_sc = hdr->dn_scale;
            const int row = 2 * rp + half_id;
            const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4];
                for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
                float acc[4] = {0, 0, 0, 0};
                for (int b0 = 0; b0 < 36; b0 += 2) {
                    const int b32 = b0 + sub_off;
                    for (int i = 0; i < mm; ++i) {
                        const InkSyQ8_1_G32 hb = hq_in[(size_t)pid[i] * 36 + b32];
                        acc[i] += b70_gguf_dp4a_step<DT>(sg, rw, b32, g4, ext_sc, hb.qs4[g4], hb.d, hb.s, s_g64, s_g32, s_sgn);
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    if (lane16 == 0) y_pairs[(size_t)pid[i] * 2304 + row] = v * topk_w[pid[i]];
                }
            }
        });
    });
}

// ============================================================================
// 4. Tier 3: Native Xe2 VNNI-2 `joint_matrix` FP16 XMX DPAS GGUF Prefill (M >= 16)
//    Explicit lambda captures + SLM Codebook Preload + VNNI-2 sB[8 * 136] (stride 136)!
// ============================================================================

#if INK_SY_HAS_JOINT_MATRIX
template <uint32_t GT>
inline void k_jm_moe_gu_gguf_type_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    float* h_act, const InkSyIqGridTable* iq_grids) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr size_t G64 = b70_gguf_grid_u64_len<GT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<GT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<GT>() ? 128 : 1;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1>     sA(32 * 16, h);
        sycl::local_accessor<half, 1>     sB(8 * 136, h);
        sycl::local_accessor<float, 1>    sC(32 * 64, h);
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(36, (size_t)max_xm, 128),
                       [bk, ex_layer, pair_list, x_in, h_act, iq_grids, sA, sB, sC, s_g64, s_g32, s_sgn](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);  // 0..35 -> 32 paired (gate, up) channels = 64 rows
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

            b70_gguf_preload_slm_lut<GT>(tid, 128, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
#endif
            const int e = bk->xm_uexp[y];
            const int off = bk->xm_uoff[y];
            const int n_tok = bk->xm_ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const size_t rb = sy_gguf_row_bytes(GT, 2304);
            const bool ilv = (hdr->flags & 1u) != 0;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
#else
                float acc[4][4] = {};
                const int r0 = sgi * 4, c0_idx = lane * 4;
#endif
                for (int k0 = 0; k0 < 2304; k0 += 16) {
                    for (int idx = tid; idx < 32 * 16; idx += 128) {
                        const int r = idx >> 4, k = idx & 15;
                        if (r < tm) {
                            const int tk = pair_list[off + t0 + r] >> 3;
                            sA[idx] = (half)x_in[(size_t)tk * 2304 + k0 + k];
                        } else {
                            sA[idx] = (half)0.0f;
                        }
                    }
                    // 128 threads = 64 cols (nr = tid >> 1: even=gate, odd=up) x 2 groups of 8 K-elems (hi = (tid & 1) * 8)
                    const int nr = tid >> 1;
                    const int hi = (tid & 1) * 8;
                    const int inter = bn * 32 + (nr >> 1);
                    const int is_up = nr & 1;
                    const int row_idx = ilv ? (2 * inter + is_up) : (is_up ? (1152 + inter) : inter);
                    const float ext_sc = is_up ? hdr->up_scale : hdr->gate_scale;
                    float w8[8];
                    b70_gguf_decode_8_slm<GT>(body + 32 + (size_t)row_idx * rb, k0 + hi, ext_sc, w8, s_g64, s_g32, s_sgn);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int kk = hi + j;
                        sB[(kk >> 1) * 136 + nr * 2 + (kk & 1)] = (half)w8[j];
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                    jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                    jm::joint_matrix_load(sg, a_m, sA_mp + sg_m * 8 * 16, 16);
                    jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 64, 136);
                    jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 64 + 32, 136);
                    jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                    jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                    for (int k = 0; k < 16; ++k) {
                        const int kp = (k >> 1) * 136 + (k & 1);
                        float bv[4] = {(float)sB[kp + (c0_idx + 0) * 2], (float)sB[kp + (c0_idx + 1) * 2],
                                       (float)sB[kp + (c0_idx + 2) * 2], (float)sB[kp + (c0_idx + 3) * 2]};
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            const float av = (float)sA[(r0 + ri) * 16 + k];
                            acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                            acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                        }
                    }
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
#else
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sC[(r0 + ri) * 64 + c0_idx + ci] = acc[ri][ci];
                }
#endif
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < tm * 32; idx += 128) {
                    const int r = idx >> 5, c32 = idx & 31;
                    const int pid = pair_list[off + t0 + r];
                    const float g = sC[r * 64 + 2 * c32];
                    const float u = sC[r * 64 + 2 * c32 + 1];
                    h_act[(size_t)pid * 1152 + bn * 32 + c32] = situ_act(g, u);
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

template <uint32_t DT>
inline void k_jm_moe_dn_gguf_type_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    const float* h_act, float* y_pairs, const InkSyIqGridTable* iq_grids) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr size_t G64 = b70_gguf_grid_u64_len<DT>();
    constexpr size_t G32 = b70_gguf_grid_u32_len<DT>();
    constexpr size_t GSG = b70_gguf_needs_ksigns<DT>() ? 128 : 1;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1>     sA(32 * 16, h);
        sycl::local_accessor<half, 1>     sB(8 * 136, h);
        sycl::local_accessor<float, 1>    sC(32 * 64, h);
        sycl::local_accessor<uint64_t, 1> s_g64(G64, h);
        sycl::local_accessor<uint32_t, 1> s_g32(G32, h);
        sycl::local_accessor<uint8_t, 1>  s_sgn(GSG, h);
        h.parallel_for(NR2(36, (size_t)max_xm, 128),
                       [bk, ex_layer, pair_list, topk_w, h_act, y_pairs, iq_grids, sA, sB, sC, s_g64, s_g32, s_sgn](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

            b70_gguf_preload_slm_lut<DT>(tid, 128, iq_grids, s_g64, s_g32, s_sgn);
            sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
            auto sg = it.get_sub_group();
            const int sg_m = sgi >> 1, sg_n = sgi & 1;
#endif
            const int e = bk->xm_uexp[y];
            const int off = bk->xm_uoff[y];
            const int n_tok = bk->xm_ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const size_t rb = sy_gguf_row_bytes(DT, 1152);
            const float ext_sc = hdr->dn_scale;
            const int row0 = bn * 64;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
#else
                float acc[4][4] = {};
                const int r0 = sgi * 4, c0_idx = lane * 4;
#endif
                for (int k0 = 0; k0 < 1152; k0 += 16) {
                    for (int idx = tid; idx < 32 * 16; idx += 128) {
                        const int r = idx >> 4, k = idx & 15;
                        if (r < tm) {
                            const int pid = pair_list[off + t0 + r];
                            sA[idx] = (half)h_act[(size_t)pid * 1152 + k0 + k];
                        } else {
                            sA[idx] = (half)0.0f;
                        }
                    }
                    const int nr = tid >> 1;
                    const int hi = (tid & 1) * 8;
                    const int gr = row0 + nr;
                    float w8[8];
                    b70_gguf_decode_8_slm<DT>(body + ed.dn_off + (size_t)gr * rb, k0 + hi, ext_sc, w8, s_g64, s_g32, s_sgn);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int kk = hi + j;
                        sB[(kk >> 1) * 136 + nr * 2 + (kk & 1)] = (half)w8[j];
                    }
                    sycl::group_barrier(it.get_group());
#if INK_SY_DEV_JM_SG16
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a_m;
                    jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                    jm::joint_matrix_load(sg, a_m, sA_mp + sg_m * 8 * 16, 16);
                    jm::joint_matrix_load(sg, b0, sB_mp + sg_n * 64, 136);
                    jm::joint_matrix_load(sg, b1, sB_mp + sg_n * 64 + 32, 136);
                    jm::joint_matrix_mad(sg, c0, a_m, b0, c0);
                    jm::joint_matrix_mad(sg, c1, a_m, b1, c1);
#else
                    for (int k = 0; k < 16; ++k) {
                        const int kp = (k >> 1) * 136 + (k & 1);
                        float bv[4] = {(float)sB[kp + (c0_idx + 0) * 2], (float)sB[kp + (c0_idx + 1) * 2],
                                       (float)sB[kp + (c0_idx + 2) * 2], (float)sB[kp + (c0_idx + 3) * 2]};
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            const float av = (float)sA[(r0 + ri) * 16 + k];
                            acc[ri][0] += av * bv[0]; acc[ri][1] += av * bv[1];
                            acc[ri][2] += av * bv[2]; acc[ri][3] += av * bv[3];
                        }
                    }
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
#else
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
#pragma unroll
                    for (int ci = 0; ci < 4; ++ci) sC[(r0 + ri) * 64 + c0_idx + ci] = acc[ri][ci];
                }
#endif
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < tm * 64; idx += 128) {
                    const int r = idx >> 6, c = idx & 63;
                    const int pid = pair_list[off + t0 + r];
                    y_pairs[(size_t)pid * 2304 + row0 + c] = sC[idx] * topk_w[pid];
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
}
#endif  // INK_SY_HAS_JOINT_MATRIX

// ============================================================================
// 5. Host-Side Per-Type Dispatchers (Zero Runtime Switch Inside Kernels!)
// ============================================================================

inline bool b70_dispatch_moe_gu_gguf_exact(
    uint32_t gt, const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    switch (gt) {
        case 21u: k_b70_moe_gu_gguf_exact_sg32<21u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 22u: k_b70_moe_gu_gguf_exact_sg32<22u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 17u: k_b70_moe_gu_gguf_exact_sg32<17u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 16u: k_b70_moe_gu_gguf_exact_sg32<16u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 19u: k_b70_moe_gu_gguf_exact_sg32<19u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 42u: k_b70_moe_gu_gguf_exact_sg32<42u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 18u: k_b70_moe_gu_gguf_exact_sg32<18u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 12u: k_b70_moe_gu_gguf_exact_sg32<12u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 13u: k_b70_moe_gu_gguf_exact_sg32<13u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 14u: k_b70_moe_gu_gguf_exact_sg32<14u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 23u: k_b70_moe_gu_gguf_exact_sg32<23u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 20u: k_b70_moe_gu_gguf_exact_sg32<20u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case  8u: k_b70_moe_gu_gguf_exact_sg32< 8u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case  2u: k_b70_moe_gu_gguf_exact_sg32< 2u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 39u: k_b70_moe_gu_gguf_exact_sg32<39u>(ex_layer, x_in, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        default: return false;
    }
}

// Note: K = 1152 (36 * 32 = 18 * 64) is NOT divisible by 256, so GGUF ffn_down_exps strictly uses 32/64-block types!
inline bool b70_dispatch_moe_dn_gguf_exact(
    uint32_t dt, const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, float* y_pairs, int M) {
    switch (dt) {
        case 42u: k_b70_moe_dn_gguf_exact_sg32<42u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M); return true;
        case 20u: k_b70_moe_dn_gguf_exact_sg32<20u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M); return true;
        case  8u: k_b70_moe_dn_gguf_exact_sg32< 8u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M); return true;
        case  2u: k_b70_moe_dn_gguf_exact_sg32< 2u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M); return true;
        case 39u: k_b70_moe_dn_gguf_exact_sg32<39u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, y_pairs, M); return true;
        default: return false;
    }
}

inline bool b70_dispatch_moe_gu_gguf_dp4a(
    uint32_t gt, const InkSyExpertDev* ex_layer, const float* x_in, InkSyQ8_1_G32* xq_scratch,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    if (!xq_scratch) return false;
    switch (gt) {
        case 21u: case 22u: case 17u: case 16u: case 19u: case 42u: case 18u:
        case 12u: case 13u: case 14u: case 23u: case 20u: case  8u: case  2u: case 39u:
            k_b70_quant_q8_1_g32_sg16(x_in, M * 72, xq_scratch);
            break;
        default: return false;
    }
    switch (gt) {
        case 21u: k_b70_moe_gu_gguf_dp4a_sg32<21u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 22u: k_b70_moe_gu_gguf_dp4a_sg32<22u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 17u: k_b70_moe_gu_gguf_dp4a_sg32<17u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 16u: k_b70_moe_gu_gguf_dp4a_sg32<16u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 19u: k_b70_moe_gu_gguf_dp4a_sg32<19u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 42u: k_b70_moe_gu_gguf_dp4a_sg32<42u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 18u: k_b70_moe_gu_gguf_dp4a_sg32<18u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 12u: k_b70_moe_gu_gguf_dp4a_sg32<12u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 13u: k_b70_moe_gu_gguf_dp4a_sg32<13u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 14u: k_b70_moe_gu_gguf_dp4a_sg32<14u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 23u: k_b70_moe_gu_gguf_dp4a_sg32<23u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 20u: k_b70_moe_gu_gguf_dp4a_sg32<20u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case  8u: k_b70_moe_gu_gguf_dp4a_sg32< 8u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case  2u: k_b70_moe_gu_gguf_dp4a_sg32< 2u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        case 39u: k_b70_moe_gu_gguf_dp4a_sg32<39u>(ex_layer, xq_scratch, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, h_act, M); return true;
        default: return false;
    }
}

inline bool b70_dispatch_moe_dn_gguf_dp4a(
    uint32_t dt, const InkSyExpertDev* ex_layer, const float* topk_w,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, const float* h_act, InkSyQ8_1_G32* hq_scratch, float* y_pairs, int M) {
    if (!hq_scratch) return false;
    switch (dt) {
        case 42u: case 20u: case 8u: case 2u: case 39u:
            k_b70_quant_q8_1_g32_sg16(h_act, M * 8 * 36, hq_scratch);
            break;
        default: return false;
    }
    switch (dt) {
        case 42u: k_b70_moe_dn_gguf_dp4a_sg32<42u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, hq_scratch, y_pairs, M); return true;
        case 20u: k_b70_moe_dn_gguf_dp4a_sg32<20u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, hq_scratch, y_pairs, M); return true;
        case  8u: k_b70_moe_dn_gguf_dp4a_sg32< 8u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, hq_scratch, y_pairs, M); return true;
        case  2u: k_b70_moe_dn_gguf_dp4a_sg32< 2u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, hq_scratch, y_pairs, M); return true;
        case 39u: k_b70_moe_dn_gguf_dp4a_sg32<39u>(ex_layer, topk_w, uexp, uoff, ucnt, pair_list, n_uniq_dev, max_uniq, hq_scratch, y_pairs, M); return true;
        default: return false;
    }
}

#if INK_SY_HAS_JOINT_MATRIX
inline bool b70_dispatch_jm_moe_gu_gguf(
    sycl::queue& q, uint32_t gt,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    float* h_act, const InkSyIqGridTable* iq_grids) {
    switch (gt) {
        case 21u: k_jm_moe_gu_gguf_type_sg16<21u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 22u: k_jm_moe_gu_gguf_type_sg16<22u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 17u: k_jm_moe_gu_gguf_type_sg16<17u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 16u: k_jm_moe_gu_gguf_type_sg16<16u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 19u: k_jm_moe_gu_gguf_type_sg16<19u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 42u: k_jm_moe_gu_gguf_type_sg16<42u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 18u: k_jm_moe_gu_gguf_type_sg16<18u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 12u: k_jm_moe_gu_gguf_type_sg16<12u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 13u: k_jm_moe_gu_gguf_type_sg16<13u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 14u: k_jm_moe_gu_gguf_type_sg16<14u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 23u: k_jm_moe_gu_gguf_type_sg16<23u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 20u: k_jm_moe_gu_gguf_type_sg16<20u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case  8u: k_jm_moe_gu_gguf_type_sg16< 8u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case  2u: k_jm_moe_gu_gguf_type_sg16< 2u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        case 39u: k_jm_moe_gu_gguf_type_sg16<39u>(q, ex_layer, x_in, bk, pair_list, max_xm, h_act, iq_grids); return true;
        default: return false;
    }
}

inline bool b70_dispatch_jm_moe_dn_gguf(
    sycl::queue& q, uint32_t dt,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    const float* h_act, float* y_pairs, const InkSyIqGridTable* iq_grids) {
    switch (dt) {
        case 42u: k_jm_moe_dn_gguf_type_sg16<42u>(q, ex_layer, topk_w, bk, pair_list, max_xm, h_act, y_pairs, iq_grids); return true;
        case 20u: k_jm_moe_dn_gguf_type_sg16<20u>(q, ex_layer, topk_w, bk, pair_list, max_xm, h_act, y_pairs, iq_grids); return true;
        case  8u: k_jm_moe_dn_gguf_type_sg16< 8u>(q, ex_layer, topk_w, bk, pair_list, max_xm, h_act, y_pairs, iq_grids); return true;
        case  2u: k_jm_moe_dn_gguf_type_sg16< 2u>(q, ex_layer, topk_w, bk, pair_list, max_xm, h_act, y_pairs, iq_grids); return true;
        case 39u: k_jm_moe_dn_gguf_type_sg16<39u>(q, ex_layer, topk_w, bk, pair_list, max_xm, h_act, y_pairs, iq_grids); return true;
        default: return false;
    }
}
#endif

}  // namespace ink_sycl
