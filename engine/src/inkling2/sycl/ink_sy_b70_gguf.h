// ink_sy_b70_gguf.h - Custom Intel Arc Pro B70 (Xe2 / bmg_g31) GGUF MoE Kernels
// Targets:
//   - IQ3_S & GSQ-RCO: IQ3_S(21), IQ2_S(22), IQ2_XS(17), IQ2_XXS(16), IQ1_S(19), Q2_0(42), IQ3_XXS(18)
//   - Unsloth UD-Q4_K_XL: Q4_K(12), Q5_K(13), Q6_K(14), IQ4_XS(23), IQ4_NL(20), Q8_0(8), Q4_0(2), MXFP4(39)
//
// Four Xe2-specialized execution tiers:
//   1. Exact Decode/Verify (M <= 16): Zero-spill SG32 Half-Split Small-GRF GEMV with
//      16B-aligned bank-conflict-free STRIDE32=36 SLM, persistent SLM fast path (n<=1 GU / n<=4 DN),
//      single-pass K-tiled multi-token verify (unit_step % 16 == 0 -> 0-ULP parity M=1 vs M=2..16!).
//   2. Turbo Decode/Verify (M <= 16): Compact SoA Q8_1 SLM staging (2.81 KiB/tok) +
//      single-unpack weight-reuse SG32 dp4a_s8 (`sycl::ext::oneapi::dot_acc`) across all mm<=16 tokens.
//   3. Exact & Turbo BM=128, BN=128 XMX Prefill (M >= 64): Flat-worklist NR2(18, max_xm_tiles, 256)
//      unioned-SLM (<= 28.25 KiB <= 32 KiB -> full 4 WGs/Xe2 core across ALL 15 GGUF types!)
//      + contiguous sorted h_act[(off+tr)*1152] + optional HALF_X / HALF_INTER / HALF_YP (--turbo).
//   4. Legacy BM=32, BN=64 XMX Prefill fallback (16 < M < 64).
//
// CRITICAL BATTLEMAGE B70 RULES:
//   - ZERO reqd_sub_group_size(8) anywhere (strictly SG16 and SG32!).
//   - Explicit lambda captures & flat outer-scope joint_matrix SSA declarations on all XMX kernels.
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

inline constexpr bool b70_gguf_gu_xmx_supported(uint32_t gt) {
    return gt == 21u || gt == 22u || gt == 17u || gt == 16u || gt == 19u ||
           gt == 42u || gt == 18u || gt == 12u || gt == 13u || gt == 14u ||
           gt == 23u || gt == 20u || gt == 8u  || gt == 2u  || gt == 39u;
}

inline constexpr bool b70_gguf_dn_xmx_supported(uint32_t dt) {
    return dt == 42u || dt == 20u || dt == 8u || dt == 2u || dt == 39u;
}

// ============================================================================
// 1. Unified Single-Accessor SLM Codebook Sizing & Cooperative Preload Helpers
//    IQ1_S (16 KiB) stays in Xe2's 192 KiB L1 cache (0 generic-addrspace branches,
//    0 B SLM -> 8 WGs/core at M=1!), while <= 8 KiB IQ tables preload into SLM.
// ============================================================================

template <uint32_t T>
constexpr size_t b70_gguf_lut_u32_words() {
    if constexpr (T == 16u) return 256 * 2 + 32;            // IQ2_XXS: 2048 + 128 = 2176 B
    if constexpr (T == 17u) return 512 * 2 + 32;            // IQ2_XS : 4096 + 128 = 4224 B
    if constexpr (T == 22u) return 1024 * 2;                // IQ2_S  : 8192 B
    if constexpr (T == 21u) return 512;                     // IQ3_S  : 2048 B
    if constexpr (T == 18u) return 256 + 32;                // IQ3_XXS: 1024 + 128 = 1152 B
    return 0;                                               // IQ1_S(19) & non-IQ: 0 B SLM (192 KiB L1!)
}

template <uint32_t T>
inline void b70_gguf_preload_lut_ptr(int tid, int wg_size, const InkSyIqGridTable* g, uint32_t* lut_u32) {
    if constexpr (T == 21u) {
        for (int i = tid; i < 512; i += wg_size) lut_u32[i] = g->iq3s_grid[i];
    } else if constexpr (T == 18u) {
        for (int i = tid; i < 256; i += wg_size) lut_u32[i] = g->iq3xxs_grid[i];
        uint8_t* sgn = reinterpret_cast<uint8_t*>(lut_u32 + 256);
        for (int i = tid; i < 128; i += wg_size) sgn[i] = g->ksigns_iq2[i];
    } else if constexpr (T == 16u) {
        uint64_t* g64 = reinterpret_cast<uint64_t*>(lut_u32);
        for (int i = tid; i < 256; i += wg_size) g64[i] = g->iq2xxs_grid[i];
        uint8_t* sgn = reinterpret_cast<uint8_t*>(lut_u32 + 512);
        for (int i = tid; i < 128; i += wg_size) sgn[i] = g->ksigns_iq2[i];
    } else if constexpr (T == 17u) {
        uint64_t* g64 = reinterpret_cast<uint64_t*>(lut_u32);
        for (int i = tid; i < 512; i += wg_size) g64[i] = g->iq2xs_grid[i];
        uint8_t* sgn = reinterpret_cast<uint8_t*>(lut_u32 + 1024);
        for (int i = tid; i < 128; i += wg_size) sgn[i] = g->ksigns_iq2[i];
    } else if constexpr (T == 22u) {
        uint64_t* g64 = reinterpret_cast<uint64_t*>(lut_u32);
        for (int i = tid; i < 1024; i += wg_size) g64[i] = g->iq2s_grid[i];
    }
    (void)tid; (void)wg_size; (void)g; (void)lut_u32;
}

// Legacy 3-accessor helpers preserved for Tier 4 (16 < M < 64) fallback compatibility
template <uint32_t T>
constexpr size_t b70_gguf_grid_u64_len() {
    if constexpr (T == 16u) return 256;
    if constexpr (T == 17u) return 512;
    if constexpr (T == 22u) return 1024;
    return 1;
}

template <uint32_t T>
constexpr size_t b70_gguf_grid_u32_len() {
    if constexpr (T == 21u) return 512;
    if constexpr (T == 18u) return 256;
    return 1;
}

template <uint32_t T>
constexpr bool b70_gguf_needs_ksigns() {
    return (T == 16u || T == 17u || T == 18u);
}

// Compile-time specialized, raw-SLM-pointer 8-weight FP32 decoder (0 global random LUT gathers, 0 switch!)
template <uint32_t T>
inline void b70_gguf_decode_8_ptr(const uint8_t* row, int col, float ext_sc, float* out,
                                  const uint32_t* lut_u32, const InkSyIqGridTable* iq_grids) {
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
        const uint32_t w0 = lut_u32[i1];
        const uint32_t w1 = lut_u32[i2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v0 = (float)((w0 >> (i * 8)) & 0xFFu) * dl;
            const float v1 = (float)((w1 >> (i * 8)) & 0xFFu) * dl;
            out[i]     = (sg & (1u << i)) ? -v0 : v0;
            out[i + 4] = (sg & (1u << (i + 4))) ? -v1 : v1;
        }
    } else if constexpr (T == 22u) {  // IQ2_S (82 B / 256, GSQ-RCO)
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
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
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 1024);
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
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 512);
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
    } else if constexpr (T == 19u) {  // IQ1_S (50 B / 256, GSQ-RCO; 16 KiB codebook L1-resident!)
        const uint8_t* b = row + (size_t)(col >> 8) * 50u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, sub = j >> 5, l4 = (j & 31) >> 3;
        const uint16_t qh = ld16(b + 34 + sub * 2);
        const float dl = d * (float)(2 * (int)((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)(qh >> (3 * l4)) & 7u) << 8);
        const uint64_t g = iq_grids->iq1s_grid[gi];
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
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 256);
        const uint8_t* b = row + (size_t)(col >> 8) * 98u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int j = col & 255, ib = j >> 5, l = (j & 31) >> 3;
        const uint32_t aux = sy_ld32(b + 66 + ib * 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t signs = s_sgn[(aux >> (7 * l)) & 127u];
        const uint32_t g0 = lut_u32[b[2 + ib * 8 + l * 2 + 0]];
        const uint32_t g1 = lut_u32[b[2 + ib * 8 + l * 2 + 1]];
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
    } else if constexpr (T == 20u) {  // IQ4_NL (18 B / 32, GSQ-RCO & UD-Q4_K_XL)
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
    (void)lut_u32; (void)iq_grids;
}

// Decode 16 contiguous weights (col is 16-aligned!) straight into VNNI-2 SLM sB as 8 x sycl::half2
template <uint32_t T, int LD_SB>
inline void b70_gguf_decode_16_to_sB(const uint8_t* row, int col16, float ext_sc,
                                     half* sB_col_ptr, const uint32_t* lut_u32,
                                     const InkSyIqGridTable* iq_grids) {
    float w8[8];
    b70_gguf_decode_8_ptr<T>(row, col16, ext_sc, w8, lut_u32, iq_grids);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<sycl::half2*>(&sB_col_ptr[j * LD_SB]) =
            sycl::half2((half)w8[2 * j], (half)w8[2 * j + 1]);
    }
    b70_gguf_decode_8_ptr<T>(row, col16 + 8, ext_sc, w8, lut_u32, iq_grids);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<sycl::half2*>(&sB_col_ptr[(4 + j) * LD_SB]) =
            sycl::half2((half)w8[2 * j], (half)w8[2 * j + 1]);
    }
}

// 16B-aligned SLM dot8 helper (preserves exact left-to-right (((0+w0*x0)+w1*x1)+...+w7*x7) FP32 order!)
inline float b70_dot8_f4x2(const float* w, const float* sx_aligned16) {
    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(sx_aligned16 + 0);
    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(sx_aligned16 + 4);
    float d = 0.0f;
    d += w[0] * x0.x(); d += w[1] * x0.y(); d += w[2] * x0.z(); d += w[3] * x0.w();
    d += w[4] * x1.x(); d += w[5] * x1.y(); d += w[6] * x1.z(); d += w[7] * x1.w();
    return d;
}

// ============================================================================
// 2. Tier 1: Zero-Spill SG32 16B-Aligned STRIDE32=36 GGUF MoE (0-ULP Exact!)
// ============================================================================

template <uint32_t GT>
inline void k_b70_moe_gu_gguf_exact_sg32(
    const InkSyExpertDev* ex_layer, const float* x_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<GT>();
    const size_t rb_2304 = sy_gguf_row_bytes(GT, 2304);

    if (M == 1) {
        // STRIDE32=36 floats (72 * 36 = 2592 floats = 10.125 KiB) -> 16B-aligned float4 loads & 0.0% SLM bank conflicts!
        // When total SLM <= 16.00 KiB, launch NR2(32, max_uniq, 256) (8 WGs/core = 256 WGs in 1 wave!).
        // When total SLM > 16.00 KiB (IQ2_S = 18.1 KiB, IQ1_S = 22.1 KiB), launch NR2(16, max_uniq, 256) (4 WGs/core = 128 WGs in 1 wave, 0 tail stall!).
        constexpr size_t SX_U32 = 72 * 36;
        constexpr size_t TOT_U32 = SX_U32 + LUT_U32;
        constexpr size_t R_GROUPS = (TOT_U32 <= 4096) ? 32 : 16;
        constexpr int R_STRIDE = (int)R_GROUPS * 8;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
            h.parallel_for(NR2(R_GROUPS, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sx_ptr = reinterpret_cast<float*>(raw_ptr);
                uint32_t* lut_ptr = raw_ptr + SX_U32;
                const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x_in);
                sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
                for (int idx = tid; idx < 576; idx += 256) {
                    sx4[(idx >> 3) * 9 + (idx & 7)] = x4[idx];
                }
                b70_gguf_preload_lut_ptr<GT>(tid, 256, iq_grids, lut_ptr);
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const bool ilv = (hdr->flags & 1u) != 0;
                const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

                for (int r = r_base; r < 1152; r += R_STRIDE) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb_2304;
                    float acc = 0.0f;
                    for (int unit = lane16; unit < 288; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_ptr<GT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                        acc += b70_dot8_f4x2(w, sx_ptr + (unit >> 2) * 36 + (unit & 3) * 8);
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

    // M in 2..16 (and 17..63 tail fallback): NR2(72, max_uniq, 256) -> 2 row-pairs/SG32,
    // 2 * 72 * 36 = 5184 floats (20.25 KiB + <= 8.00 KiB LUT = <= 28.25 KiB <= 32.00 KiB -> 4 WGs/Xe2 core!).
    // 1-barrier ZERO-K-tiling persistent SLM fast path for n <= 2 (>85% of M=8 verify experts!),
    // outer-K-loop single-pass SLM (unit_step % 16 == 0 -> 0-ULP bit-identical to M==1!) for n >= 3!
    constexpr size_t SX_U32 = 2 * 72 * 36;  // 5184 floats (20.25 KiB)
    constexpr size_t TOT_U32 = SX_U32 + LUT_U32;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
        h.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int r_base = (int)it.get_group(1) * 8 + sgi;

            uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* sx_ptr = reinterpret_cast<float*>(raw_ptr);
            sycl::float4* sx4 = reinterpret_cast<sycl::float4*>(sx_ptr);
            uint32_t* lut_ptr = raw_ptr + SX_U32;
            b70_gguf_preload_lut_ptr<GT>(tid, 256, iq_grids, lut_ptr);

            const int e = uexp[y], off = uoff[y], n = ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const bool ilv = (hdr->flags & 1u) != 0;
            const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

            if (n <= 2) {
                const int p0 = pair_list[off];
                const sycl::float4* gx0 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)(p0 >> 3) * 2304);
                for (int idx = tid; idx < 576; idx += 256) {
                    sx4[(idx >> 3) * 9 + (idx & 7)] = gx0[idx];
                }
                int p1 = p0;
                if (n == 2) {
                    p1 = pair_list[off + 1];
                    const sycl::float4* gx1 = reinterpret_cast<const sycl::float4*>(x_in + (size_t)(p1 >> 3) * 2304);
                    for (int idx = tid; idx < 576; idx += 256) {
                        sx4[(72 + (idx >> 3)) * 9 + (idx & 7)] = gx1[idx];
                    }
                }
                sycl::group_barrier(it.get_group());

                for (int r = r_base; r < 1152; r += 576) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb_2304;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int unit = lane16; unit < 288; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_ptr<GT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                        const int sub_off = (unit >> 2) * 36 + (unit & 3) * 8;
                        acc0 += b70_dot8_f4x2(w, sx_ptr + sub_off);
                        if (n == 2) acc1 += b70_dot8_f4x2(w, sx_ptr + (72 * 36) + sub_off);
                    }
                    const float sum0 = b70_gguf_sg32_half_sum16(sg, acc0);
                    const float u0_val = sycl::select_from_group(sg, sum0, 16u);
                    if (lid == 0) h_act[(size_t)p0 * 1152 + r] = situ_act(sum0, u0_val);
                    if (n == 2) {
                        const float sum1 = b70_gguf_sg32_half_sum16(sg, acc1);
                        const float u1_val = sycl::select_from_group(sg, sum1, 16u);
                        if (lid == 0) h_act[(size_t)p1 * 1152 + r] = situ_act(sum1, u1_val);
                    }
                }
                return;
            }

            if constexpr (LUT_U32 > 0) {
                sycl::group_barrier(it.get_group());
            }

            for (int t_base = 0; t_base < n; t_base += 16) {
                const int mm = sycl::min(16, n - t_base);
                const int unit_step = (mm <= 3) ? 144
                                    : (mm <= 4) ? 128
                                    : (mm <= 8) ? 64
                                                : 32;
                const int b32_stride = unit_step >> 2;  // 36, 32, 16, or 8 (always exact & %16==0!)

                for (int r = r_base; r < 1152; r += 576) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb_2304;
                    float acc[16] = {};
                    for (int u0 = 0; u0 < 288; u0 += unit_step) {
                        const int u_cnt = sycl::min(unit_step, 288 - u0);
                        const int b32_cnt = u_cnt >> 2;
                        const int f4_per_tok = b32_cnt * 8;
                        const int tot4 = mm * f4_per_tok;
                        const int col_base = u0 << 3;
                        for (int idx = tid; idx < tot4; idx += 256) {
                            const int ti = idx / f4_per_tok;
                            const int rem = idx - ti * f4_per_tok;
                            const int tk = pair_list[off + t_base + ti] >> 3;
                            sx4[(ti * b32_stride + (rem >> 3)) * 9 + (rem & 7)] =
                                reinterpret_cast<const sycl::float4*>(x_in + (size_t)tk * 2304 + col_base)[rem];
                        }
                        sycl::group_barrier(it.get_group());

                        for (int sub_u = lane16; sub_u < u_cnt; sub_u += 16) {
                            const int col = col_base + (sub_u << 3);
                            const int sub_off = (sub_u >> 2) * 36 + (sub_u & 3) * 8;
                            float w[8];
                            b70_gguf_decode_8_ptr<GT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                            for (int i = 0; i < mm; ++i) {
                                acc[i] += b70_dot8_f4x2(w, sx_ptr + i * (b32_stride * 36) + sub_off);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float sum_h = b70_gguf_sg32_half_sum16(sg, acc[i]);
                        const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                        if (lid == 0) h_act[(size_t)pair_list[off + t_base + i] * 1152 + r] = situ_act(sum_h, u_val);
                    }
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
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<DT>();
    const size_t rb_1152 = sy_gguf_row_bytes(DT, 1152);
    if (rb_1152 == 0) return;

    if (M == 1) {
        // 36 * 36 = 1296 floats = 5.06 KiB SLM -> full 8 WGs/Xe2 core = 256 WGs in 1 wave!
        constexpr size_t SH_U32 = 36 * 36;
        constexpr size_t TOT_U32 = SH_U32 + LUT_U32;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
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
                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sh_ptr = reinterpret_cast<float*>(raw_ptr);
                uint32_t* lut_ptr = raw_ptr + SH_U32;
                const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid0 * 1152);
                sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
                for (int idx = tid; idx < 288; idx += 256) {
                    sh4[(idx >> 3) * 9 + (idx & 7)] = h4[idx];
                }
                b70_gguf_preload_lut_ptr<DT>(tid, 256, iq_grids, lut_ptr);
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const float ext_sc = hdr->dn_scale;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb_1152;
                    float acc = 0.0f;
                    for (int unit = lane16; unit < 144; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_ptr<DT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                        acc += b70_dot8_f4x2(w, sh_ptr + (unit >> 2) * 36 + (unit & 3) * 8);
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

    // M in 2..16: 6 * 36 * 36 = 7776 floats (30.375 KiB <= 32.00 KiB -> 4 WGs/core!).
    // Persistent 1-barrier SLM fast path for ALL n <= 6 (>98% of M=8 verify experts!),
    // outer-K-loop single-pass SLM (unit_step in {96, 48} -> 0-ULP bit-identical to M==1!) for n=7..16!
    constexpr size_t SH_U32 = 6 * 36 * 36;
    constexpr size_t TOT_U32 = SH_U32 + LUT_U32;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
        h.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int rp_base = (int)it.get_group(1) * 8 + sgi;

            uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* sh_ptr = reinterpret_cast<float*>(raw_ptr);
            sycl::float4* sh4 = reinterpret_cast<sycl::float4*>(sh_ptr);
            uint32_t* lut_ptr = raw_ptr + SH_U32;
            b70_gguf_preload_lut_ptr<DT>(tid, 256, iq_grids, lut_ptr);

            const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const float ext_sc = hdr->dn_scale;

            if (n <= 6) {
                const int tot4 = n * 288;
                for (int idx = tid; idx < tot4; idx += 256) {
                    const int ti = idx / 288;
                    const int rem = idx - ti * 288;
                    const int pid = pair_list[off + ti];
                    sh4[(ti * 36 + (rem >> 3)) * 9 + (rem & 7)] =
                        reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid * 1152)[rem];
                }
                sycl::group_barrier(it.get_group());

                for (int rp = rp_base; rp < 1152; rp += 576) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb_1152;
                    float acc[6] = {};
                    for (int unit = lane16; unit < 144; unit += 16) {
                        const int col = unit << 3;
                        float w[8];
                        b70_gguf_decode_8_ptr<DT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                        const int sub_off = (unit >> 2) * 36 + (unit & 3) * 8;
                        for (int i = 0; i < n; ++i) {
                            acc[i] += b70_dot8_f4x2(w, sh_ptr + i * (36 * 36) + sub_off);
                        }
                    }
                    for (int i = 0; i < n; ++i) {
                        const float v = b70_gguf_sg32_half_sum16(sg, acc[i]);
                        if (lane16 == 0) {
                            const int pid = pair_list[off + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
                return;
            }

            if constexpr (LUT_U32 > 0) {
                sycl::group_barrier(it.get_group());
            }

            for (int t_base = 0; t_base < n; t_base += 16) {
                const int mm = sycl::min(16, n - t_base);
                const int unit_step = (mm <= 8) ? 96 : 48;  // 24 or 12 blocks of 32 (both % 16 == 0!)
                const int b32_stride = unit_step >> 2;

                for (int rp = rp_base; rp < 1152; rp += 576) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb_1152;
                    float acc[16] = {};
                    for (int u0 = 0; u0 < 144; u0 += unit_step) {
                        const int u_cnt = sycl::min(unit_step, 144 - u0);
                        const int b32_cnt = u_cnt >> 2;
                        const int f4_per_tok = b32_cnt * 8;
                        const int tot4 = mm * f4_per_tok;
                        const int col_base = u0 << 3;
                        for (int idx = tid; idx < tot4; idx += 256) {
                            const int ti = idx / f4_per_tok;
                            const int rem = idx - ti * f4_per_tok;
                            const int pid = pair_list[off + t_base + ti];
                            sh4[(ti * b32_stride + (rem >> 3)) * 9 + (rem & 7)] =
                                reinterpret_cast<const sycl::float4*>(h_act + (size_t)pid * 1152 + col_base)[rem];
                        }
                        sycl::group_barrier(it.get_group());

                        for (int sub_u = lane16; sub_u < u_cnt; sub_u += 16) {
                            const int col = col_base + (sub_u << 3);
                            const int sub_off = (sub_u >> 2) * 36 + (sub_u & 3) * 8;
                            float w[8];
                            b70_gguf_decode_8_ptr<DT>(rw, col, ext_sc, w, lut_ptr, iq_grids);
                            for (int i = 0; i < mm; ++i) {
                                acc[i] += b70_dot8_f4x2(w, sh_ptr + i * (b32_stride * 36) + sub_off);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float v = b70_gguf_sg32_half_sum16(sg, acc[i]);
                        if (lane16 == 0) {
                            const int pid = pair_list[off + t_base + i];
                            y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                        }
                    }
                }
            }
        });
    });
}

// ============================================================================
// 3. Tier 2: Compact SoA Q8_1 SLM + Single-Unpack SG32 dp4a_s8 (`dot_acc`) MoE
//    Eliminates 48B struct copies (0 register spill!) & unpacks weights ONCE across mm tokens!
// ============================================================================

struct alignas(16) InkSyQ8_1_G32 {
    int32_t qs4[8];  // 32 x int8_t packed as 8 x int32_t (4 int8s per lane g4 in 0..7)
    float d;         // amax / 127.0f
    float s;         // d * sum(qs[0..31]) (exact zero-point compensation for Q4_K / Q5_K / IQ1_S!)
    float pad0;
    float pad1;
};
static_assert(sizeof(InkSyQ8_1_G32) == 48, "InkSyQ8_1_G32 size");

inline void k_b70_quant_q8_1_g32_sg16(const float* X, int total_blocks32, InkSyQ8_1_G32* out_q8) {
    const int n_wg = (total_blocks32 + 31) / 32;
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

// Unpack 4 weights at (b32, g4 in 0..7) ONCE into (w_s8x4, dl, zp_term) for reuse across all mm tokens!
template <uint32_t T>
inline void b70_gguf_unpack4_s8_ptr(
    const uint8_t* row, int b32, int g4, float ext_sc,
    int32_t& w_s8x4, float& dl, float& zp_term,
    const uint32_t* lut_u32, const InkSyIqGridTable* iq_grids) {
    zp_term = 0.0f;
    if constexpr (T == 21u) {  // IQ3_S (110 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 110u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t qh = b[66 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 8 + g4] | (((uint32_t)qh << (8 - g4)) & 256u);
        const uint8_t sn = (b[74 + sub * 4 + l4] >> (4 * odd)) & 0xFu;
        const uint8_t scb = b[106 + (sub >> 1)];
        dl = d * (float)(1 + 2 * (int)((scb >> (4 * (sub & 1))) & 0xFu));
        const auto u4 = sycl::bit_cast<sycl::uchar4>(lut_u32[gi]);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 22u) {  // IQ2_S (82 B / 256)
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
        const uint8_t* b = row + (size_t)(b32 >> 3) * 82u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t qh = b[66 + sub], sc = b[74 + sub];
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)qh << (8 - 2 * l4)) & 0x300u);
        const uint8_t sn = (b[34 + sub * 4 + l4] >> (4 * odd)) & 0xFu;
        dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const auto u4 = sycl::bit_cast<sycl::uchar4>((uint32_t)(s_g64[gi] >> (32 * odd)));
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 17u) {  // IQ2_XS (74 B / 256)
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 1024);
        const uint8_t* b = row + (size_t)(b32 >> 3) * 74u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint16_t qv = ld16(b + 2 + sub * 8 + l4 * 2);
        const uint8_t sc = b[66 + sub];
        dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
        const uint8_t sn = (s_sgn[qv >> 9] >> (4 * odd)) & 0xFu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>((uint32_t)(s_g64[qv & 511u] >> (32 * odd)));
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 16u) {  // IQ2_XXS (66 B / 256)
        const uint64_t* s_g64 = reinterpret_cast<const uint64_t*>(lut_u32);
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 512);
        const uint8_t* b = row + (size_t)(b32 >> 3) * 66u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint8_t* q = b + 2 + sub * 8;
        const uint32_t gi = sy_ld32(q), sw = sy_ld32(q + 4);
        dl = d * (0.5f + (float)(sw >> 28)) * 0.25f;
        const uint8_t sn = (s_sgn[(sw >> (7 * l4)) & 127u] >> (4 * odd)) & 0xFu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>((uint32_t)(s_g64[(gi >> (8 * l4)) & 0xFFu] >> (32 * odd)));
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 19u) {  // IQ1_S (50 B / 256; 16 KiB codebook L1-resident!)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 50u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int sub = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint16_t qh = ld16(b + 34 + sub * 2);
        dl = d * (float)(2 * (int)((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + sub * 4 + l4] | (((uint32_t)(qh >> (3 * l4)) & 7u) << 8);
        w_s8x4 = (int32_t)(uint32_t)(iq_grids->iq1s_grid[gi] >> (32 * odd));
        zp_term = dl * delta;
    } else if constexpr (T == 42u) {  // Q2_0 (18 B / 64)
        const uint8_t* b = row + (size_t)(b32 >> 1) * 18u;
        dl = h2f_bits(ld16(b)) * ext_sc;
        const uint8_t qb = b[2 + (b32 & 1) * 8 + g4];
        const sycl::char4 w4(
            (int8_t)((int)((qb >> 0) & 3u) - 1),
            (int8_t)((int)((qb >> 2) & 3u) - 1),
            (int8_t)((int)((qb >> 4) & 3u) - 1),
            (int8_t)((int)((qb >> 6) & 3u) - 1));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 18u) {  // IQ3_XXS (98 B / 256)
        const uint8_t* s_sgn = reinterpret_cast<const uint8_t*>(lut_u32 + 256);
        const uint8_t* b = row + (size_t)(b32 >> 3) * 98u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const int ib = b32 & 7, l4 = g4 >> 1, odd = g4 & 1;
        const uint32_t aux = sy_ld32(b + 66 + ib * 4);
        dl = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t sn = (s_sgn[(aux >> (7 * l4)) & 127u] >> (4 * odd)) & 0xFu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(lut_u32[b[2 + ib * 8 + g4]]);
        const sycl::char4 w4(
            (sn & 1u) ? -(int8_t)u4[0] : (int8_t)u4[0],
            (sn & 2u) ? -(int8_t)u4[1] : (int8_t)u4[1],
            (sn & 4u) ? -(int8_t)u4[2] : (int8_t)u4[2],
            (sn & 8u) ? -(int8_t)u4[3] : (int8_t)u4[3]);
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 12u) {  // Q4_K (144 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 144u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int is = b32 & 7, g = is >> 1, is_hi = is & 1;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        dl = d * (float)s;
        zp_term = -(dmin * (float)m);
        w_s8x4 = (int32_t)((sy_ld32(b + 16 + g * 32 + g4 * 4) >> (is_hi ? 4 : 0)) & 0x0F0F0F0Fu);
    } else if constexpr (T == 13u) {  // Q5_K (176 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 176u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const float dmin = h2f_bits(ld16(b + 2)) * ext_sc;
        const int is = b32 & 7, g = is >> 1, is_hi = is & 1;
        const uint8_t* sc = b + 4;
        uint32_t s, m;
        if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
        else { s = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
        dl = d * (float)s;
        zp_term = -(dmin * (float)m);
        const uint32_t ql = (sy_ld32(b + 48 + g * 32 + g4 * 4) >> (is_hi ? 4 : 0)) & 0x0F0F0F0Fu;
        const uint32_t qh = ((sy_ld32(b + 16 + g4 * 4) >> is) & 0x01010101u) << 4;
        w_s8x4 = (int32_t)(ql | qh);
    } else if constexpr (T == 14u) {  // Q6_K (210 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 210u;
        const float d = h2f_bits(ld16(b + 208)) * ext_sc;
        const int sub = b32 & 7, h = sub >> 2, q4 = sub & 3, l0 = g4 * 4;
        const uint32_t ql = (sy_ld32(b + h * 64 + ((q4 & 1) ? 32 : 0) + l0) >> ((q4 >= 2) ? 4 : 0)) & 0x0F0F0F0Fu;
        const uint32_t qh = ((sy_ld32(b + 128 + h * 32 + l0) >> (q4 * 2)) & 0x03030303u) << 4;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(ql | qh);
        const sycl::char4 w4((int8_t)((int)u4[0] - 32), (int8_t)((int)u4[1] - 32),
                             (int8_t)((int)u4[2] - 32), (int8_t)((int)u4[3] - 32));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
        dl = d * (float)((int8_t)b[192 + h * 8 + q4 * 2 + (g4 >> 2)]);
    } else if constexpr (T == 23u) {  // IQ4_XS (136 B / 256)
        const uint8_t* b = row + (size_t)(b32 >> 3) * 136u;
        const float d = h2f_bits(ld16(b)) * ext_sc;
        const uint16_t sh = ld16(b + 2);
        const int ib = b32 & 7, l = g4 * 4;
        const int ls = (int)(((b[4 + (ib >> 1)] >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
        dl = d * (float)ls;
        const uint32_t qw = sy_ld32(b + 8 + ib * 16 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_iq4_nl_i8(qw >> 0), b70_iq4_nl_i8(qw >> 8),
            b70_iq4_nl_i8(qw >> 16), b70_iq4_nl_i8(qw >> 24));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 20u) {  // IQ4_NL (18 B / 32)
        const uint8_t* b = row + (size_t)b32 * 18u;
        dl = h2f_bits(ld16(b)) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = sy_ld32(b + 2 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_iq4_nl_i8(qw >> 0), b70_iq4_nl_i8(qw >> 8),
            b70_iq4_nl_i8(qw >> 16), b70_iq4_nl_i8(qw >> 24));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 8u) {  // Q8_0 (34 B / 32)
        const uint8_t* b = row + (size_t)b32 * 34u;
        dl = h2f_bits(ld16(b)) * ext_sc;
        w_s8x4 = (int32_t)sy_ld32(b + 2 + g4 * 4);
    } else if constexpr (T == 2u) {  // Q4_0 (18 B / 32)
        const uint8_t* b = row + (size_t)b32 * 18u;
        dl = h2f_bits(ld16(b)) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = (sy_ld32(b + 2 + (l & 15)) >> ((l >= 16) ? 4 : 0)) & 0x0F0F0F0Fu;
        const auto u4 = sycl::bit_cast<sycl::uchar4>(qw);
        const sycl::char4 w4((int8_t)((int)u4[0] - 8), (int8_t)((int)u4[1] - 8),
                             (int8_t)((int)u4[2] - 8), (int8_t)((int)u4[3] - 8));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else if constexpr (T == 39u) {  // MXFP4 (17 B / 32)
        const uint8_t* b = row + (size_t)b32 * 17u;
        dl = ue8m0_to_f32(b[0]) * ext_sc;
        const int l = g4 * 4;
        const uint32_t qw = sy_ld32(b + 1 + (l & 15)) >> ((l >= 16) ? 4 : 0);
        const sycl::char4 w4(
            b70_mxfp4_2x_i8(qw >> 0), b70_mxfp4_2x_i8(qw >> 8),
            b70_mxfp4_2x_i8(qw >> 16), b70_mxfp4_2x_i8(qw >> 24));
        w_s8x4 = sycl::bit_cast<int32_t>(w4);
    } else {
        w_s8x4 = 0; dl = 0.0f;
    }
    (void)lut_u32; (void)iq_grids;
}

template <uint32_t GT>
inline void k_b70_moe_gu_gguf_dp4a_sg32(
    const InkSyExpertDev* ex_layer, const InkSyQ8_1_G32* xq_in,
    const int* uexp, const int* uoff, const int* ucnt, const int* pair_list, const int* n_uniq_dev,
    int max_uniq, float* h_act, int M) {
    const InkSyIqGridTable* iq_grids = iq_grid_table_dev();
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<GT>();
    const size_t rb = sy_gguf_row_bytes(GT, 2304);

    if (M == 1) {
        // SoA s_qs4[72*8] (2304 B) + s_ds[72] (576 B) = 2880 B (720 u32 = 2.81 KiB)
        // + <=12.0 KiB LUT = <=14.81 KiB <= 16.00 KiB -> FULL 8 WGs/Xe2 core across ALL 15 GGUF types!
        constexpr size_t QS_U32 = 72 * 8;
        constexpr size_t DS_U32 = 72 * 2;
        constexpr size_t TOT_U32 = QS_U32 + DS_U32 + LUT_U32;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
            h.parallel_for(NR2(32, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
                const int y = (int)it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                const int tid = (int)it.get_local_id(1);
                auto sg = it.get_sub_group();
                const int sgi = tid >> 5, lid = tid & 31;
                const int half_id = lid >> 4, lane16 = lid & 15;
                const int sub_off = lane16 >> 3, g4 = lane16 & 7;
                const int r_base = (int)it.get_group(1) * 8 + sgi;

                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t* s_qs4 = reinterpret_cast<int32_t*>(raw_ptr);
                sycl::float2* s_ds = reinterpret_cast<sycl::float2*>(raw_ptr + QS_U32);
                uint32_t* lut_ptr = raw_ptr + QS_U32 + DS_U32;

                for (int idx = tid; idx < 72 * 8; idx += 256) {
                    const int b = idx >> 3, c = idx & 7;
                    s_qs4[idx] = xq_in[b].qs4[c];
                    if (c == 0) s_ds[b] = sycl::float2(xq_in[b].d, xq_in[b].s);
                }
                b70_gguf_preload_lut_ptr<GT>(tid, 256, iq_grids, lut_ptr);
                sycl::group_barrier(it.get_group());

                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const bool ilv = (hdr->flags & 1u) != 0;
                const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

                for (int r = r_base; r < 1152; r += 256) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb;
                    float acc = 0.0f;
                    for (int b0 = 0; b0 < 72; b0 += 2) {
                        const int b32 = b0 + sub_off;
                        int32_t w_s8x4; float dl, zp;
                        b70_gguf_unpack4_s8_ptr<GT>(rw, b32, g4, ext_sc, w_s8x4, dl, zp, lut_ptr, iq_grids);
                        const sycl::float2 ds = s_ds[b32];
                        const int32_t xq = s_qs4[b32 * 8 + g4];
                        float v = (float)dp4a_s8(w_s8x4, xq, 0) * (dl * ds.x());
                        if constexpr (GT == 12u || GT == 13u || GT == 19u) {
                            if (g4 == 0) v += zp * ds.y();
                        }
                        acc += v;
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

    // M in 2..16: 5 * 72 blocks = 360 blocks (14,400 B = 14.06 KiB) + <=12 KiB LUT = <=26.06 KiB <= 32.00 KiB -> 4 WGs/core!
    // Persistent 1-barrier SLM for ALL n <= 5 (~93% of verify experts!), 2-chunk K-tiled SLM (blk_step=18/36) for n=6..16!
    constexpr size_t MAX_SLM_BLKS = 360;  // 5 * 72 (also holds 10 * 36 or 16 * 22 -> 16 * 18 = 288!)
    constexpr size_t QS_U32 = MAX_SLM_BLKS * 8;
    constexpr size_t DS_U32 = MAX_SLM_BLKS * 2;
    constexpr size_t TOT_U32 = QS_U32 + DS_U32 + LUT_U32;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
        h.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int y = (int)it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int sub_off = lane16 >> 3, g4 = lane16 & 7;
            const int r_base = (int)it.get_group(1) * 8 + sgi;

            uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* s_qs4 = reinterpret_cast<int32_t*>(raw_ptr);
            sycl::float2* s_ds = reinterpret_cast<sycl::float2*>(raw_ptr + QS_U32);
            uint32_t* lut_ptr = raw_ptr + QS_U32 + DS_U32;
            b70_gguf_preload_lut_ptr<GT>(tid, 256, iq_grids, lut_ptr);

            const int e = uexp[y], off = uoff[y], n = ucnt[y];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const bool ilv = (hdr->flags & 1u) != 0;
            const float ext_sc = half_id ? hdr->up_scale : hdr->gate_scale;

            if (n <= 5) {
                const int tot_q = n * 72 * 8;
                for (int idx = tid; idx < tot_q; idx += 256) {
                    const int ti = idx / 576;
                    const int rem = idx - ti * 576;
                    const int b = rem >> 3, c = rem & 7;
                    const int tk = pair_list[off + ti] >> 3;
                    const InkSyQ8_1_G32& src = xq_in[(size_t)tk * 72 + b];
                    s_qs4[idx] = src.qs4[c];
                    if (c == 0) s_ds[ti * 72 + b] = sycl::float2(src.d, src.s);
                }
                sycl::group_barrier(it.get_group());

                for (int r = r_base; r < 1152; r += 576) {
                    const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                    const uint8_t* rw = body + 32 + (size_t)row_idx * rb;
                    float acc[5] = {};
                    for (int b0 = 0; b0 < 72; b0 += 2) {
                        const int b32 = b0 + sub_off;
                        int32_t w_s8x4; float dl, zp;
                        b70_gguf_unpack4_s8_ptr<GT>(rw, b32, g4, ext_sc, w_s8x4, dl, zp, lut_ptr, iq_grids);
                        for (int i = 0; i < n; ++i) {
                            const int b_slm = i * 72 + b32;
                            const sycl::float2 ds = s_ds[b_slm];
                            const int32_t xq = s_qs4[b_slm * 8 + g4];
                            float v = (float)dp4a_s8(w_s8x4, xq, 0) * (dl * ds.x());
                            if constexpr (GT == 12u || GT == 13u || GT == 19u) {
                                if (g4 == 0) v += zp * ds.y();
                            }
                            acc[i] += v;
                        }
                    }
                    for (int i = 0; i < n; ++i) {
                        const float sum_h = b70_gguf_sg32_half_sum16(sg, acc[i]);
                        const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                        if (lid == 0) h_act[(size_t)pair_list[off + i] * 1152 + r] = situ_act(sum_h, u_val);
                    }
                }
                return;
            }

            if constexpr (LUT_U32 > 0) {
                sycl::group_barrier(it.get_group());
            }

            const int mm = sycl::min(16, n);
            const int blk_step = (mm <= 10) ? 36 : 18;  // both even & exact divisors of 72!
            for (int r = r_base; r < 1152; r += 576) {
                const int row_idx = ilv ? (2 * r + half_id) : (half_id ? (1152 + r) : r);
                const uint8_t* rw = body + 32 + (size_t)row_idx * rb;
                float acc[16] = {};
                for (int blk_base = 0; blk_base < 72; blk_base += blk_step) {
                    const int q_per_tok = blk_step * 8;
                    const int tot_q = mm * q_per_tok;
                    for (int idx = tid; idx < tot_q; idx += 256) {
                        const int ti = idx / q_per_tok;
                        const int rem = idx - ti * q_per_tok;
                        const int b = rem >> 3, c = rem & 7;
                        const int tk = pair_list[off + ti] >> 3;
                        const InkSyQ8_1_G32& src = xq_in[(size_t)tk * 72 + blk_base + b];
                        s_qs4[idx] = src.qs4[c];
                        if (c == 0) s_ds[ti * blk_step + b] = sycl::float2(src.d, src.s);
                    }
                    sycl::group_barrier(it.get_group());

                    for (int sub_b = 0; sub_b < blk_step; sub_b += 2) {
                        const int b32 = blk_base + sub_b + sub_off;
                        int32_t w_s8x4; float dl, zp;
                        b70_gguf_unpack4_s8_ptr<GT>(rw, b32, g4, ext_sc, w_s8x4, dl, zp, lut_ptr, iq_grids);
                        for (int i = 0; i < mm; ++i) {
                            const int b_slm = i * blk_step + sub_b + sub_off;
                            const sycl::float2 ds = s_ds[b_slm];
                            const int32_t xq = s_qs4[b_slm * 8 + g4];
                            float v = (float)dp4a_s8(w_s8x4, xq, 0) * (dl * ds.x());
                            if constexpr (GT == 12u || GT == 13u || GT == 19u) {
                                if (g4 == 0) v += zp * ds.y();
                            }
                            acc[i] += v;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int i = 0; i < mm; ++i) {
                    const float sum_h = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    const float u_val = sycl::select_from_group(sg, sum_h, 16u);
                    if (lid == 0) h_act[(size_t)pair_list[off + i] * 1152 + r] = situ_act(sum_h, u_val);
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
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<DT>();
    const size_t rb = sy_gguf_row_bytes(DT, 1152);
    if (rb == 0) return;

    if (M == 1) {
        // 36 * 40 B = 1,440 B (1.41 KiB) -> 8 WGs/Xe2 core!
        constexpr size_t QS_U32 = 36 * 8;
        constexpr size_t DS_U32 = 36 * 2;
        constexpr size_t TOT_U32 = QS_U32 + DS_U32 + LUT_U32;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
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
                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t* s_qs4 = reinterpret_cast<int32_t*>(raw_ptr);
                sycl::float2* s_ds = reinterpret_cast<sycl::float2*>(raw_ptr + QS_U32);
                uint32_t* lut_ptr = raw_ptr + QS_U32 + DS_U32;

                for (int idx = tid; idx < 36 * 8; idx += 256) {
                    const int b = idx >> 3, c = idx & 7;
                    const InkSyQ8_1_G32& src = hq_in[(size_t)pid0 * 36 + b];
                    s_qs4[idx] = src.qs4[c];
                    if (c == 0) s_ds[b] = sycl::float2(src.d, src.s);
                }
                b70_gguf_preload_lut_ptr<DT>(tid, 256, iq_grids, lut_ptr);
                sycl::group_barrier(it.get_group());

                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const float ext_sc = hdr->dn_scale;

                for (int rp = rp_base; rp < 1152; rp += 256) {
                    const int row = 2 * rp + half_id;
                    const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;
                    float acc = 0.0f;
                    for (int b0 = 0; b0 < 36; b0 += 2) {
                        const int b32 = b0 + sub_off;
                        int32_t w_s8x4; float dl, zp;
                        b70_gguf_unpack4_s8_ptr<DT>(rw, b32, g4, ext_sc, w_s8x4, dl, zp, lut_ptr, iq_grids);
                        const sycl::float2 ds = s_ds[b32];
                        const int32_t xq = s_qs4[b32 * 8 + g4];
                        acc += (float)dp4a_s8(w_s8x4, xq, 0) * (dl * ds.x());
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

    // M in 2..16: ALL 16 tokens * 36 blocks * 40 B = 23,040 B (22.50 KiB <= 32.00 KiB -> 4 WGs/core!)
    // ZERO K-tiling needed even at n = 16 -> 1 SINGLE BARRIER TOTAL for ANY n in 1..16!
    constexpr size_t MAX_SLM_BLKS = 16 * 36;
    constexpr size_t QS_U32 = MAX_SLM_BLKS * 8;
    constexpr size_t DS_U32 = MAX_SLM_BLKS * 2;
    constexpr size_t TOT_U32 = QS_U32 + DS_U32 + LUT_U32;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(TOT_U32, h);
        h.parallel_for(NR2(72, (size_t)max_uniq, 256), [=](sycl::nd_item<2> it) INK_REQD_SG32 {
            const int yy = (int)it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            const int tid = (int)it.get_local_id(1);
            auto sg = it.get_sub_group();
            const int sgi = tid >> 5, lid = tid & 31;
            const int half_id = lid >> 4, lane16 = lid & 15;
            const int sub_off = lane16 >> 3, g4 = lane16 & 7;
            const int rp_base = (int)it.get_group(1) * 8 + sgi;

            uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* s_qs4 = reinterpret_cast<int32_t*>(raw_ptr);
            sycl::float2* s_ds = reinterpret_cast<sycl::float2*>(raw_ptr + QS_U32);
            uint32_t* lut_ptr = raw_ptr + QS_U32 + DS_U32;
            b70_gguf_preload_lut_ptr<DT>(tid, 256, iq_grids, lut_ptr);

            const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
            const InkSyExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
            const float ext_sc = hdr->dn_scale;

            const int mm = sycl::min(16, n);
            const int tot_q = mm * 36 * 8;
            for (int idx = tid; idx < tot_q; idx += 256) {
                const int ti = idx / 288;
                const int rem = idx - ti * 288;
                const int b = rem >> 3, c = rem & 7;
                const int pid = pair_list[off + ti];
                const InkSyQ8_1_G32& src = hq_in[(size_t)pid * 36 + b];
                s_qs4[idx] = src.qs4[c];
                if (c == 0) s_ds[ti * 36 + b] = sycl::float2(src.d, src.s);
            }
            sycl::group_barrier(it.get_group());

            for (int rp = rp_base; rp < 1152; rp += 576) {
                const int row = 2 * rp + half_id;
                const uint8_t* rw = body + ed.dn_off + (size_t)row * rb;
                float acc[16] = {};
                for (int b0 = 0; b0 < 36; b0 += 2) {
                    const int b32 = b0 + sub_off;
                    int32_t w_s8x4; float dl, zp;
                    b70_gguf_unpack4_s8_ptr<DT>(rw, b32, g4, ext_sc, w_s8x4, dl, zp, lut_ptr, iq_grids);
                    for (int i = 0; i < mm; ++i) {
                        const int b_slm = i * 36 + b32;
                        const sycl::float2 ds = s_ds[b_slm];
                        const int32_t xq = s_qs4[b_slm * 8 + g4];
                        acc[i] += (float)dp4a_s8(w_s8x4, xq, 0) * (dl * ds.x());
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = b70_gguf_sg32_half_sum16(sg, acc[i]);
                    if (lane16 == 0) {
                        const int pid = pair_list[off + i];
                        y_pairs[(size_t)pid * 2304 + row] = v * topk_w[pid];
                    }
                }
            }
        });
    });
}

// ============================================================================
// 4. Tier 3: Flat-Worklist BM=128, BN=128, BK=32 Unioned-SLM XMX GGUF Prefill!
//    - NR2(18, max_xm_tiles, 256): ZERO Zipf hot-expert serial t0+=32 stalls!
//    - 4x fewer GGUF weight unpacks (128-token reuse vs 32-token) & 2x fewer x_in gathers!
//    - Unioned sRaw (16.25 KiB) + LUT (<= 12.00 KiB) = <= 28.25 KiB <= 32.00 KiB -> 4 WGs/Xe2 core!
//    - Contiguous sorted h_act[(off + tr) * 1152] + optional HALF_X / HALF_INTER / HALF_YP (--turbo)!
// ============================================================================

#if INK_SY_HAS_JOINT_MATRIX
template <uint32_t GT, bool HALF_INTER, bool HALF_X = false>
inline void k_b70_jm_moe_gu_gguf_bm128_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const void* x_in_raw,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm_tiles,
    void* h_act_raw, const InkSyIqGridTable* iq_grids) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int LD_SB128 = 264;                  // 528B stride -> 0 SLM bank conflicts!
    constexpr size_t BASE_U32 = 4160;              // 16,640 B = 16.25 KiB (64B-aligned!)
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<GT>();
    const size_t rb = sy_gguf_row_bytes(GT, 2304);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(BASE_U32 + LUT_U32, h);
        h.parallel_for(
            NR2(18, (size_t)max_xm_tiles, 256),
            [bk, ex_layer, pair_list, x_in_raw, h_act_raw, iq_grids, rb, sRaw](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int tile_id = (int)it.get_group(0);
                if (tile_id >= bk->n_xm_tiles) return;
                const int bn = (int)it.get_group(1);  // 0..17 -> 128 rows (64 gate+up inter channels)
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                half* sA = reinterpret_cast<half*>(raw_ptr);
                half* sB = sA + 4096;
                uint32_t* lut_ptr = raw_ptr + BASE_U32;
                auto sA_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sA);
                auto sB_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sB);
                auto sC_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    reinterpret_cast<float*>(raw_ptr));
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

                b70_gguf_preload_lut_ptr<GT>(tid, 256, iq_grids, lut_ptr);
                if constexpr (LUT_U32 > 0) {
                    sycl::group_barrier(it.get_group());
                }

#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 2, sg_n = sgi & 3;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_fill(sg, c0_0, 0.0f); jm::joint_matrix_fill(sg, c1_0, 0.0f);
                jm::joint_matrix_fill(sg, c0_1, 0.0f); jm::joint_matrix_fill(sg, c1_1, 0.0f);
                jm::joint_matrix_fill(sg, c0_2, 0.0f); jm::joint_matrix_fill(sg, c1_2, 0.0f);
                jm::joint_matrix_fill(sg, c0_3, 0.0f); jm::joint_matrix_fill(sg, c1_3, 0.0f);
#endif
                const int e = bk->xm_tile_exp[tile_id];
                const int off = bk->xm_tile_off[tile_id];
                const int tm = bk->xm_tile_cnt[tile_id];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8 && ed.dn_code != FMT_GGUF_RAW);
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const bool ilv = (hdr->flags & 1u) != 0;

                const int nr = tid >> 1;      // 0..127 (even = gate, odd = up)
                const int ks_w = tid & 1;     // 0 or 1
                const int inter_w = bn * 64 + (nr >> 1);
                const int is_up = nr & 1;
                const int row_idx = ilv ? (2 * inter_w + is_up) : (is_up ? (1152 + inter_w) : inter_w);
                const uint8_t* rw = body + 32 + (size_t)row_idx * rb;

                if constexpr (!HALF_X && !HALF_INTER) {
                    // Lossless Exact 2-Term BK=16 XMX (S_A=4, S_B=64 -> 21-bit mantissa, 0 extra SLM, 0 extra GRFs!)
                    constexpr float S_A = 4.0f;
                    constexpr float S_B = 64.0f;
                    const int hi8 = ks_w * 8;
                    half* sA_hi = sA;
                    half* sA_lo = sA + 2048;
                    half* sB_hi = sB;
                    half* sB_lo = sB + 8 * LD_SB128;
                    auto sA_hi_mp = sA_mp;
                    auto sA_lo_mp = sA_mp + 2048;
                    auto sB_hi_mp = sB_mp;
                    auto sB_lo_mp = sB_mp + 8 * LD_SB128;
                    (void)sA_hi_mp; (void)sA_lo_mp; (void)sB_hi_mp; (void)sB_lo_mp;

                    for (int k0 = 0; k0 < 2304; k0 += 16) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 2, k4 = (idx4 & 3) * 4;
                            sycl::float4 xv(0.0f);
                            if (r < tm) {
                                const int tk = pair_list[off + r] >> 3;
                                xv = *reinterpret_cast<const sycl::float4*>(
                                    reinterpret_cast<const float*>(x_in_raw) + (size_t)tk * 2304 + k0 + k4) * S_A;
                            }
                            const sycl::half4 xh((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                            const sycl::half4 xl(
                                (sycl::fabs(xv.x()) < 65500.0f) ? (half)(xv.x() - (float)xh.x()) : (half)0.0f,
                                (sycl::fabs(xv.y()) < 65500.0f) ? (half)(xv.y() - (float)xh.y()) : (half)0.0f,
                                (sycl::fabs(xv.z()) < 65500.0f) ? (half)(xv.z() - (float)xh.z()) : (half)0.0f,
                                (sycl::fabs(xv.w()) < 65500.0f) ? (half)(xv.w() - (float)xh.w()) : (half)0.0f);
                            *reinterpret_cast<sycl::half4*>(&sA_hi[r * 16 + k4]) = xh;
                            *reinterpret_cast<sycl::half4*>(&sA_lo[r * 16 + k4]) = xl;
                        }

                        float w8[8];
                        b70_gguf_decode_8_ptr<GT>(rw, k0 + hi8, 1.0f, w8, lut_ptr, iq_grids);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float wf0 = w8[2 * j] * S_B;
                            const float wf1 = w8[2 * j + 1] * S_B;
                            const sycl::half2 wh((half)wf0, (half)wf1);
                            const sycl::half2 wl(
                                (sycl::fabs(wf0) < 65500.0f) ? (half)(wf0 - (float)wh.x()) : (half)0.0f,
                                (sycl::fabs(wf1) < 65500.0f) ? (half)(wf1 - (float)wh.y()) : (half)0.0f);
                            const int boff = ((hi8 >> 1) + j) * LD_SB128 + nr * 2;
                            *reinterpret_cast<sycl::half2*>(&sB_hi[boff]) = wh;
                            *reinterpret_cast<sycl::half2*>(&sB_lo[boff]) = wl;
                        }
                        sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
                        auto pBh = sB_hi_mp + sg_n * 64;
                        auto pBl = sB_lo_mp + sg_n * 64;
                        auto pAh = sA_hi_mp + (sg_m * 32) * 16;
                        auto pAl = sA_lo_mp + (sg_m * 32) * 16;
                        jm::joint_matrix_load(sg, b0, pBh, LD_SB128);
                        jm::joint_matrix_load(sg, b1, pBh + 32, LD_SB128);
                        jm::joint_matrix_load(sg, a0, pAh +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                        jm::joint_matrix_load(sg, a0, pAl +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAl +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);

                        jm::joint_matrix_load(sg, a0, pAh + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
                        jm::joint_matrix_load(sg, a0, pAl + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAl + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);

                        jm::joint_matrix_load(sg, b0, pBl, LD_SB128);
                        jm::joint_matrix_load(sg, b1, pBl + 32, LD_SB128);
                        jm::joint_matrix_load(sg, a0, pAh +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                        jm::joint_matrix_load(sg, a0, pAh + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
#endif
                        sycl::group_barrier(it.get_group());
                    }
                } else {
                    half* sB_col = &sB[ks_w * 8 * LD_SB128 + nr * 2];
                    for (int k0 = 0; k0 < 2304; k0 += 32) {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 3, k4 = (idx4 & 7) * 4;
                            if constexpr (HALF_X) {
                                sycl::half4 xh((half)0.0f);
                                if (r < tm) {
                                    const int tk = pair_list[off + r] >> 3;
                                    xh = *reinterpret_cast<const sycl::half4*>(
                                        reinterpret_cast<const half*>(x_in_raw) + (size_t)tk * 2304 + k0 + k4);
                                }
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) = xh;
                            } else {
                                sycl::float4 xv(0.0f);
                                if (r < tm) {
                                    const int tk = pair_list[off + r] >> 3;
                                    xv = *reinterpret_cast<const sycl::float4*>(
                                        reinterpret_cast<const float*>(x_in_raw) + (size_t)tk * 2304 + k0 + k4);
                                }
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) =
                                    sycl::half4((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                            }
                        }

                        b70_gguf_decode_16_to_sB<GT, LD_SB128>(rw, k0 + ks_w * 16, 1.0f, sB_col, lut_ptr, iq_grids);
                        sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            auto pB = sB_mp + ks * 8 * LD_SB128 + sg_n * 64;
                            auto pA_base = sA_mp + (sg_m * 32) * 32 + ks * 16;
                            jm::joint_matrix_load(sg, b0, pB, LD_SB128);
                            jm::joint_matrix_load(sg, b1, pB + 32, LD_SB128);
                            jm::joint_matrix_load(sg, a0, pA_base +  0 * 32, 32);
                            jm::joint_matrix_load(sg, a1, pA_base +  8 * 32, 32);
                            jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                            jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                            jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                            jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                            jm::joint_matrix_load(sg, a0, pA_base + 16 * 32, 32);
                            jm::joint_matrix_load(sg, a1, pA_base + 24 * 32, 32);
                            jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                            jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                            jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                            jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
                        }
#endif
                        sycl::group_barrier(it.get_group());
                    }
                }

#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sgi * 256;
                const int inter = bn * 64 + sg_n * 16 + lane;
                const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + 2 * inter))) : 1.0f;
                constexpr float POST_SC = (!HALF_X && !HALF_INTER) ? (1.0f / 256.0f) : 1.0f;
                const float g_post = hdr->gate_scale * POST_SC;
                const float u_post = hdr->up_scale * POST_SC;
#define INK_B70_GGUF_GU_STORE_SUB(MSUB, C0M, C1M)                                                                \
    do {                                                                                                         \
        jm::joint_matrix_store(sg, C0M, pS, 32, jm::layout::row_major);                                          \
        jm::joint_matrix_store(sg, C1M, pS + 16, 32, jm::layout::row_major);                                     \
        sycl::group_barrier(sg);                                                                                 \
        for (int r = 0; r < 8; ++r) {                                                                            \
            const int tr = sg_m * 32 + (MSUB) * 8 + r;                                                           \
            if (tr < tm) {                                                                                       \
                const float g = pS[r * 32 + 2 * lane] * g_post;                                                  \
                const float u = pS[r * 32 + 2 * lane + 1] * u_post;                                              \
                const float act = situ_act(g, u) * inv_sq;                                                       \
                if constexpr (HALF_INTER) reinterpret_cast<half*>(h_act_raw)[(size_t)(off + tr) * 1152 + inter] = (half)act; \
                else reinterpret_cast<float*>(h_act_raw)[(size_t)(off + tr) * 1152 + inter] = act;               \
            }                                                                                                    \
        }                                                                                                        \
        sycl::group_barrier(sg);                                                                                 \
    } while (0)
                INK_B70_GGUF_GU_STORE_SUB(0, c0_0, c1_0);
                INK_B70_GGUF_GU_STORE_SUB(1, c0_1, c1_1);
                INK_B70_GGUF_GU_STORE_SUB(2, c0_2, c1_2);
                INK_B70_GGUF_GU_STORE_SUB(3, c0_3, c1_3);
#undef INK_B70_GGUF_GU_STORE_SUB
#else
                (void)h_act_raw; (void)is_sk_dn;
#endif
            });
    });
}

template <uint32_t DT, bool HALF_INTER, bool HALF_YP = false>
inline void k_b70_jm_moe_dn_gguf_bm128_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm_tiles,
    const void* h_act_raw, void* y_pairs_raw, const InkSyIqGridTable* iq_grids) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int LD_SB128 = 264;
    constexpr size_t BASE_U32 = 4160;
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<DT>();
    const size_t rb = sy_gguf_row_bytes(DT, 1152);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sRaw(BASE_U32 + LUT_U32, h);
        h.parallel_for(
            NR2(18, (size_t)max_xm_tiles, 256),
            [bk, ex_layer, pair_list, topk_w, h_act_raw, y_pairs_raw, iq_grids, rb, sRaw](sycl::nd_item<2> it) INK_REQD_SG16 {
                const int tile_id = (int)it.get_group(0);
                if (tile_id >= bk->n_xm_tiles) return;
                const int bn = (int)it.get_group(1);  // 0..17 -> 128 output cols each = 2304
                const int tid = (int)it.get_local_id(1);
                const int sgi = tid >> 4, lane = tid & 15;
                uint32_t* raw_ptr = sRaw.template get_multi_ptr<sycl::access::decorated::no>().get();
                half* sA = reinterpret_cast<half*>(raw_ptr);
                half* sB = sA + 4096;
                uint32_t* lut_ptr = raw_ptr + BASE_U32;
                auto sA_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sA);
                auto sB_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sB);
                auto sC_mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    reinterpret_cast<float*>(raw_ptr));
                (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

                b70_gguf_preload_lut_ptr<DT>(tid, 256, iq_grids, lut_ptr);
                if constexpr (LUT_U32 > 0) {
                    sycl::group_barrier(it.get_group());
                }

#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                const int sg_m = sgi >> 2, sg_n = sgi & 3;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
                jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                jm::joint_matrix_fill(sg, c0_0, 0.0f); jm::joint_matrix_fill(sg, c1_0, 0.0f);
                jm::joint_matrix_fill(sg, c0_1, 0.0f); jm::joint_matrix_fill(sg, c1_1, 0.0f);
                jm::joint_matrix_fill(sg, c0_2, 0.0f); jm::joint_matrix_fill(sg, c1_2, 0.0f);
                jm::joint_matrix_fill(sg, c0_3, 0.0f); jm::joint_matrix_fill(sg, c1_3, 0.0f);
#endif
                const int e = bk->xm_tile_exp[tile_id];
                const int off = bk->xm_tile_off[tile_id];
                const int tm = bk->xm_tile_cnt[tile_id];
                const InkSyExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const InkSyGgufExpertHeader* hdr = reinterpret_cast<const InkSyGgufExpertHeader*>(body);
                const int row0 = bn * 128;
                const int nr = tid >> 1;      // 0..127
                const int ks_w = tid & 1;     // 0 or 1
                const int gr = row0 + nr;
                const uint8_t* rw = body + ed.dn_off + (size_t)gr * rb;

                if constexpr (!HALF_INTER && !HALF_YP) {
                    // Lossless Exact 2-Term BK=16 XMX (S_A=4, S_B=64 -> 21-bit mantissa, 0 extra SLM, 0 extra GRFs!)
                    constexpr float S_A = 4.0f;
                    constexpr float S_B = 64.0f;
                    const int hi8 = ks_w * 8;
                    half* sA_hi = sA;
                    half* sA_lo = sA + 2048;
                    half* sB_hi = sB;
                    half* sB_lo = sB + 8 * LD_SB128;
                    auto sA_hi_mp = sA_mp;
                    auto sA_lo_mp = sA_mp + 2048;
                    auto sB_hi_mp = sB_mp;
                    auto sB_lo_mp = sB_mp + 8 * LD_SB128;
                    (void)sA_hi_mp; (void)sA_lo_mp; (void)sB_hi_mp; (void)sB_lo_mp;

                    for (int k0 = 0; k0 < 1152; k0 += 16) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 2, k4 = (idx4 & 3) * 4;
                            sycl::float4 xv(0.0f);
                            if (r < tm) {
                                xv = *reinterpret_cast<const sycl::float4*>(
                                    reinterpret_cast<const float*>(h_act_raw) + (size_t)(off + r) * 1152 + k0 + k4) * S_A;
                            }
                            const sycl::half4 xh((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                            const sycl::half4 xl(
                                (sycl::fabs(xv.x()) < 65500.0f) ? (half)(xv.x() - (float)xh.x()) : (half)0.0f,
                                (sycl::fabs(xv.y()) < 65500.0f) ? (half)(xv.y() - (float)xh.y()) : (half)0.0f,
                                (sycl::fabs(xv.z()) < 65500.0f) ? (half)(xv.z() - (float)xh.z()) : (half)0.0f,
                                (sycl::fabs(xv.w()) < 65500.0f) ? (half)(xv.w() - (float)xh.w()) : (half)0.0f);
                            *reinterpret_cast<sycl::half4*>(&sA_hi[r * 16 + k4]) = xh;
                            *reinterpret_cast<sycl::half4*>(&sA_lo[r * 16 + k4]) = xl;
                        }

                        float w8[8];
                        b70_gguf_decode_8_ptr<DT>(rw, k0 + hi8, 1.0f, w8, lut_ptr, iq_grids);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float wf0 = w8[2 * j] * S_B;
                            const float wf1 = w8[2 * j + 1] * S_B;
                            const sycl::half2 wh((half)wf0, (half)wf1);
                            const sycl::half2 wl(
                                (sycl::fabs(wf0) < 65500.0f) ? (half)(wf0 - (float)wh.x()) : (half)0.0f,
                                (sycl::fabs(wf1) < 65500.0f) ? (half)(wf1 - (float)wh.y()) : (half)0.0f);
                            const int boff = ((hi8 >> 1) + j) * LD_SB128 + nr * 2;
                            *reinterpret_cast<sycl::half2*>(&sB_hi[boff]) = wh;
                            *reinterpret_cast<sycl::half2*>(&sB_lo[boff]) = wl;
                        }
                        sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
                        auto pBh = sB_hi_mp + sg_n * 64;
                        auto pBl = sB_lo_mp + sg_n * 64;
                        auto pAh = sA_hi_mp + (sg_m * 32) * 16;
                        auto pAl = sA_lo_mp + (sg_m * 32) * 16;
                        jm::joint_matrix_load(sg, b0, pBh, LD_SB128);
                        jm::joint_matrix_load(sg, b1, pBh + 32, LD_SB128);
                        jm::joint_matrix_load(sg, a0, pAh +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                        jm::joint_matrix_load(sg, a0, pAl +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAl +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);

                        jm::joint_matrix_load(sg, a0, pAh + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
                        jm::joint_matrix_load(sg, a0, pAl + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAl + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);

                        jm::joint_matrix_load(sg, b0, pBl, LD_SB128);
                        jm::joint_matrix_load(sg, b1, pBl + 32, LD_SB128);
                        jm::joint_matrix_load(sg, a0, pAh +  0 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh +  8 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                        jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                        jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                        jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                        jm::joint_matrix_load(sg, a0, pAh + 16 * 16, 16);
                        jm::joint_matrix_load(sg, a1, pAh + 24 * 16, 16);
                        jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                        jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                        jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                        jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
#endif
                        sycl::group_barrier(it.get_group());
                    }
                } else {
                    half* sB_col = &sB[ks_w * 8 * LD_SB128 + nr * 2];
                    for (int k0 = 0; k0 < 1152; k0 += 32) {
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int idx4 = p * 256 + tid;
                            const int r = idx4 >> 3, k4 = (idx4 & 7) * 4;
                            if constexpr (HALF_INTER) {
                                sycl::half4 hv((half)0.0f);
                                if (r < tm) {
                                    hv = *reinterpret_cast<const sycl::half4*>(
                                        reinterpret_cast<const half*>(h_act_raw) + (size_t)(off + r) * 1152 + k0 + k4);
                                }
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) = hv;
                            } else {
                                sycl::float4 xv(0.0f);
                                if (r < tm) {
                                    xv = *reinterpret_cast<const sycl::float4*>(
                                        reinterpret_cast<const float*>(h_act_raw) + (size_t)(off + r) * 1152 + k0 + k4);
                                }
                                *reinterpret_cast<sycl::half4*>(&sA[r * 32 + k4]) =
                                    sycl::half4((half)xv.x(), (half)xv.y(), (half)xv.z(), (half)xv.w());
                            }
                        }

                        b70_gguf_decode_16_to_sB<DT, LD_SB128>(rw, k0 + ks_w * 16, 1.0f, sB_col, lut_ptr, iq_grids);
                        sycl::group_barrier(it.get_group());

#if INK_SY_DEV_JM_SG16
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            auto pB = sB_mp + ks * 8 * LD_SB128 + sg_n * 64;
                            auto pA_base = sA_mp + (sg_m * 32) * 32 + ks * 16;
                            jm::joint_matrix_load(sg, b0, pB, LD_SB128);
                            jm::joint_matrix_load(sg, b1, pB + 32, LD_SB128);
                            jm::joint_matrix_load(sg, a0, pA_base +  0 * 32, 32);
                            jm::joint_matrix_load(sg, a1, pA_base +  8 * 32, 32);
                            jm::joint_matrix_mad(sg, c0_0, a0, b0, c0_0);
                            jm::joint_matrix_mad(sg, c1_0, a0, b1, c1_0);
                            jm::joint_matrix_mad(sg, c0_1, a1, b0, c0_1);
                            jm::joint_matrix_mad(sg, c1_1, a1, b1, c1_1);
                            jm::joint_matrix_load(sg, a0, pA_base + 16 * 32, 32);
                            jm::joint_matrix_load(sg, a1, pA_base + 24 * 32, 32);
                            jm::joint_matrix_mad(sg, c0_2, a0, b0, c0_2);
                            jm::joint_matrix_mad(sg, c1_2, a0, b1, c1_2);
                            jm::joint_matrix_mad(sg, c0_3, a1, b0, c0_3);
                            jm::joint_matrix_mad(sg, c1_3, a1, b1, c1_3);
                        }
#endif
                        sycl::group_barrier(it.get_group());
                    }
                }

#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sgi * 256;
                const int c0_col = row0 + sg_n * 32 + lane;
                const int c1_col = c0_col + 16;
                constexpr float POST_SC = (!HALF_INTER && !HALF_YP) ? (1.0f / 256.0f) : 1.0f;
                const float d_post = hdr->dn_scale * POST_SC;
#define INK_B70_GGUF_DN_STORE_SUB(MSUB, C0M, C1M)                                                                \
    do {                                                                                                         \
        jm::joint_matrix_store(sg, C0M, pS, 32, jm::layout::row_major);                                          \
        jm::joint_matrix_store(sg, C1M, pS + 16, 32, jm::layout::row_major);                                     \
        sycl::group_barrier(sg);                                                                                 \
        for (int r = 0; r < 8; ++r) {                                                                            \
            const int tr = sg_m * 32 + (MSUB) * 8 + r;                                                           \
            if (tr < tm) {                                                                                       \
                const int pid = pair_list[off + tr];                                                             \
                const float rw_tok = topk_w[pid] * d_post;                                                       \
                const float v0 = pS[r * 32 + lane] * rw_tok;                                                     \
                const float v1 = pS[r * 32 + 16 + lane] * rw_tok;                                                \
                if constexpr (HALF_YP) {                                                                         \
                    half* yp = reinterpret_cast<half*>(y_pairs_raw) + (size_t)pid * 2304;                        \
                    yp[c0_col] = (half)v0; yp[c1_col] = (half)v1;                                                \
                } else {                                                                                         \
                    float* yp = reinterpret_cast<float*>(y_pairs_raw) + (size_t)pid * 2304;                      \
                    yp[c0_col] = v0; yp[c1_col] = v1;                                                            \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        sycl::group_barrier(sg);                                                                                 \
    } while (0)
                INK_B70_GGUF_DN_STORE_SUB(0, c0_0, c1_0);
                INK_B70_GGUF_DN_STORE_SUB(1, c0_1, c1_1);
                INK_B70_GGUF_DN_STORE_SUB(2, c0_2, c1_2);
                INK_B70_GGUF_DN_STORE_SUB(3, c0_3, c1_3);
#undef INK_B70_GGUF_DN_STORE_SUB
#else
                (void)y_pairs_raw;
#endif
            });
    });
}

// ============================================================================
// 4B. Tier 4: BM=32, BN=64 XMX GGUF Prefill (preserved for 16 < M < 64 tails)
// ============================================================================

template <uint32_t GT>
inline void k_jm_moe_gu_gguf_type_sg16(
    sycl::queue& q,
    const InkSyExpertDev* ex_layer, const float* x_in,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm,
    float* h_act, const InkSyIqGridTable* iq_grids) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<GT>();
    const size_t rb = sy_gguf_row_bytes(GT, 2304);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1>     sA(32 * 16, h);
        sycl::local_accessor<half, 1>     sB(8 * 136, h);
        sycl::local_accessor<float, 1>    sC(32 * 64, h);
        sycl::local_accessor<uint32_t, 1> sLut(std::max<size_t>(1, LUT_U32), h);
        h.parallel_for(NR2(36, (size_t)max_xm, 128),
                       [bk, ex_layer, pair_list, x_in, h_act, iq_grids, rb, sA, sB, sC, sLut](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* lut_ptr = sLut.template get_multi_ptr<sycl::access::decorated::no>().get();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

            b70_gguf_preload_lut_ptr<GT>(tid, 128, iq_grids, lut_ptr);
            if constexpr (LUT_U32 > 0) sycl::group_barrier(it.get_group());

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
            const bool ilv = (hdr->flags & 1u) != 0;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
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
                    const int nr = tid >> 1;
                    const int hi = (tid & 1) * 8;
                    const int inter = bn * 32 + (nr >> 1);
                    const int is_up = nr & 1;
                    const int row_idx = ilv ? (2 * inter + is_up) : (is_up ? (1152 + inter) : inter);
                    const float ext_sc = is_up ? hdr->up_scale : hdr->gate_scale;
                    float w8[8];
                    b70_gguf_decode_8_ptr<GT>(body + 32 + (size_t)row_idx * rb, k0 + hi, ext_sc, w8, lut_ptr, iq_grids);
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
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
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
    constexpr size_t LUT_U32 = b70_gguf_lut_u32_words<DT>();
    const size_t rb = sy_gguf_row_bytes(DT, 1152);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1>     sA(32 * 16, h);
        sycl::local_accessor<half, 1>     sB(8 * 136, h);
        sycl::local_accessor<float, 1>    sC(32 * 64, h);
        sycl::local_accessor<uint32_t, 1> sLut(std::max<size_t>(1, LUT_U32), h);
        h.parallel_for(NR2(36, (size_t)max_xm, 128),
                       [bk, ex_layer, pair_list, topk_w, h_act, y_pairs, iq_grids, rb, sA, sB, sC, sLut](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int y = (int)it.get_group(0);
            if (y >= bk->n_xm) return;
            const int bn = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sgi = tid >> 4, lane = tid & 15;
            auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
            auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* lut_ptr = sLut.template get_multi_ptr<sycl::access::decorated::no>().get();
            (void)sA_mp; (void)sB_mp; (void)sC_mp; (void)lane;

            b70_gguf_preload_lut_ptr<DT>(tid, 128, iq_grids, lut_ptr);
            if constexpr (LUT_U32 > 0) sycl::group_barrier(it.get_group());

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
            const float ext_sc = hdr->dn_scale;
            const int row0 = bn * 64;

            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int tm = sycl::min(32, n_tok - t0);
#if INK_SY_DEV_JM_SG16
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> c0, c1;
                jm::joint_matrix_fill(sg, c0, 0.0f);
                jm::joint_matrix_fill(sg, c1, 0.0f);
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
                    b70_gguf_decode_8_ptr<DT>(body + ed.dn_off + (size_t)gr * rb, k0 + hi, ext_sc, w8, lut_ptr, iq_grids);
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
#endif
                    sycl::group_barrier(it.get_group());
                }
#if INK_SY_DEV_JM_SG16
                auto pS = sC_mp + sg_m * 8 * 64 + sg_n * 32;
                jm::joint_matrix_store(sg, c0, pS, 64, jm::layout::row_major);
                jm::joint_matrix_store(sg, c1, pS + 16, 64, jm::layout::row_major);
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
template <bool HALF_INTER, bool HALF_X = false>
inline bool b70_dispatch_jm_moe_gu_gguf_bm128(
    sycl::queue& q, uint32_t gt,
    const InkSyExpertDev* ex_layer, const void* x_in_raw,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm_tiles,
    void* h_act_raw, const InkSyIqGridTable* iq_grids) {
    switch (gt) {
        case 21u: k_b70_jm_moe_gu_gguf_bm128_sg16<21u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 22u: k_b70_jm_moe_gu_gguf_bm128_sg16<22u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 17u: k_b70_jm_moe_gu_gguf_bm128_sg16<17u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 16u: k_b70_jm_moe_gu_gguf_bm128_sg16<16u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 19u: k_b70_jm_moe_gu_gguf_bm128_sg16<19u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 42u: k_b70_jm_moe_gu_gguf_bm128_sg16<42u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 18u: k_b70_jm_moe_gu_gguf_bm128_sg16<18u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 12u: k_b70_jm_moe_gu_gguf_bm128_sg16<12u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 13u: k_b70_jm_moe_gu_gguf_bm128_sg16<13u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 14u: k_b70_jm_moe_gu_gguf_bm128_sg16<14u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 23u: k_b70_jm_moe_gu_gguf_bm128_sg16<23u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 20u: k_b70_jm_moe_gu_gguf_bm128_sg16<20u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case  8u: k_b70_jm_moe_gu_gguf_bm128_sg16< 8u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case  2u: k_b70_jm_moe_gu_gguf_bm128_sg16< 2u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        case 39u: k_b70_jm_moe_gu_gguf_bm128_sg16<39u, HALF_INTER, HALF_X>(q, ex_layer, x_in_raw, bk, pair_list, max_xm_tiles, h_act_raw, iq_grids); return true;
        default: return false;
    }
}

template <bool HALF_INTER, bool HALF_YP = false>
inline bool b70_dispatch_jm_moe_dn_gguf_bm128(
    sycl::queue& q, uint32_t dt,
    const InkSyExpertDev* ex_layer, const float* topk_w,
    const InkSyMoeBuckets* bk, const int* pair_list, int max_xm_tiles,
    const void* h_act_raw, void* y_pairs_raw, const InkSyIqGridTable* iq_grids) {
    switch (dt) {
        case 42u: k_b70_jm_moe_dn_gguf_bm128_sg16<42u, HALF_INTER, HALF_YP>(q, ex_layer, topk_w, bk, pair_list, max_xm_tiles, h_act_raw, y_pairs_raw, iq_grids); return true;
        case 20u: k_b70_jm_moe_dn_gguf_bm128_sg16<20u, HALF_INTER, HALF_YP>(q, ex_layer, topk_w, bk, pair_list, max_xm_tiles, h_act_raw, y_pairs_raw, iq_grids); return true;
        case  8u: k_b70_jm_moe_dn_gguf_bm128_sg16< 8u, HALF_INTER, HALF_YP>(q, ex_layer, topk_w, bk, pair_list, max_xm_tiles, h_act_raw, y_pairs_raw, iq_grids); return true;
        case  2u: k_b70_jm_moe_dn_gguf_bm128_sg16< 2u, HALF_INTER, HALF_YP>(q, ex_layer, topk_w, bk, pair_list, max_xm_tiles, h_act_raw, y_pairs_raw, iq_grids); return true;
        case 39u: k_b70_jm_moe_dn_gguf_bm128_sg16<39u, HALF_INTER, HALF_YP>(q, ex_layer, topk_w, bk, pair_list, max_xm_tiles, h_act_raw, y_pairs_raw, iq_grids); return true;
        default: return false;
    }
}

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
