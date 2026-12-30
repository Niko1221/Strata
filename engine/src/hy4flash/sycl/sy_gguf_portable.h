// SPDX-License-Identifier: MIT
// sy_gguf_portable.h - Cleanroom portable SYCL (REQD_SG32) kernels for ALL Hy4.1-Flash GGUF types:
//   F32(0), F16(1), Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//   IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23),
//   BF16(30), Q1_0(41).
// Provides:
//   * Full fallback on older Intel Arc (Alchemist acm_g10 A770/A750, Core Ultra iGPUs, spir64 JIT).
//   * Unified linear_gguf_auto() dispatching to Wave-2/Wave-3 Xe2 GRF128 ESIMD XMX DPAS on bmg-g31/bmg-g21
//     and portable SYCL SG32 on older Intel GPUs seamlessly in the same binary!
//   * GGUF embedding row gather (4-stream embed_hc_gguf + 1-stream embed_rows_gguf) for all formats.
//   * GGUF MLA kv_b split / absorb / vup helpers for all formats.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "sy_common.h"
#include "sy_gguf_tables.hpp"
#include "sy_linear.h"
#include "sy_xe2_esimd.hpp"

namespace hy4s {
namespace gguf_kern {

struct PortableTables {
    const uint64_t* iq2xxs = nullptr;
    const uint64_t* iq2xs = nullptr;
    const uint64_t* iq2s = nullptr;
    const uint32_t* iq3xxs = nullptr;
    const uint32_t* iq3s = nullptr;
    const int8_t* iq4nl = nullptr;
};

inline PortableTables make_portable_tables(const GgufDevTables& dt) {
    return {dt.iq2xxs_raw, dt.iq2xs_raw, dt.iq2s_raw, dt.iq3xxs_raw, dt.iq3s_raw, dt.kvalues_iq4nl};
}

inline float bf16_bits_to_f32(uint16_t b) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint32_t parity_sign8(uint32_t s7) {
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return (s7 & 127u) | ((p & 1u) << 7);
}

// Dequantize a single element `k` of a GGUF weight row `row` (format FMT).
template <int FMT>
inline float dequant_elem_gguf(const uint8_t* row, int k, PortableTables tbl) {
    if constexpr (FMT == FMT_GGUF_F32) {
        return reinterpret_cast<const float*>(row)[k];
    } else if constexpr (FMT == FMT_GGUF_F16) {
        return static_cast<float>(reinterpret_cast<const half*>(row)[k]);
    } else if constexpr (FMT == FMT_GGUF_BF16) {
        return bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row)[k]);
    } else if constexpr (FMT == FMT_GGUF_Q8_0) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 5) * 34;
        return h2f_bits(ld16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (k & 31)]));
    } else if constexpr (FMT == FMT_GGUF_Q1_0) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 7) * 18;
        const int idx = k & 127;
        const float d = h2f_bits(ld16(blk));
        return ((blk[2 + (idx >> 3)] >> (idx & 7)) & 1u) ? d : -d;
    } else if constexpr (FMT == FMT_GGUF_Q2_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 84;
        const int j = k & 255;
        const float d = h2f_bits(ld16(blk + 80));
        const float dmin = h2f_bits(ld16(blk + 82));
        const uint8_t scb = blk[j >> 4];
        const int n = j >> 7, q = (j & 127) >> 5, l = j & 31;
        const uint32_t q2 = (blk[16 + n * 32 + l] >> (2 * q)) & 3u;
        return d * static_cast<float>(scb & 15u) * static_cast<float>(q2) - dmin * static_cast<float>(scb >> 4);
    } else if constexpr (FMT == FMT_GGUF_Q3_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 110;
        const int j = k & 255;
        const int g16 = j >> 4;
        const float d = h2f_bits(ld16(blk + 108));
        const uint8_t* sp = blk + 96;
        const int i = g16 & 3;
        int sc = 0;
        if (g16 < 4)       sc = static_cast<int>((sp[i] & 15u) | ((sp[8 + i] & 3u) << 4)) - 32;
        else if (g16 < 8)  sc = static_cast<int>((sp[4 + i] & 15u) | (((sp[8 + i] >> 2) & 3u) << 4)) - 32;
        else if (g16 < 12) sc = static_cast<int>((sp[i] >> 4) | (((sp[8 + i] >> 4) & 3u) << 4)) - 32;
        else               sc = static_cast<int>((sp[4 + i] >> 4) | (((sp[8 + i] >> 6) & 3u) << 4)) - 32;
        const int n = j >> 7, q = (j & 127) >> 5, l = j & 31;
        const int lo2 = (blk[32 + n * 32 + l] >> (2 * q)) & 3;
        const int hbit = ((blk[l] >> (n * 4 + q)) & 1) ? 0 : 4;
        return d * static_cast<float>(sc) * static_cast<float>(lo2 - hbit);
    } else if constexpr (FMT == FMT_GGUF_Q4_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 144;
        const int j = k & 255;
        const int ib = j >> 5;
        const float d = h2f_bits(ld16(blk));
        const float dmin = h2f_bits(ld16(blk + 2));
        const uint8_t* sp = blk + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) { sc = sp[ib] & 63u; mn = sp[4 + ib] & 63u; }
        else {
            const int jj = ib - 4;
            sc = (sp[8 + jj] & 15u) | ((sp[jj] >> 6) << 4);
            mn = (sp[8 + jj] >> 4) | ((sp[4 + jj] >> 6) << 4);
        }
        const uint32_t q4 = (blk[16 + (ib >> 1) * 32 + (j & 31)] >> ((ib & 1) * 4)) & 15u;
        return d * static_cast<float>(sc) * static_cast<float>(q4) - dmin * static_cast<float>(mn);
    } else if constexpr (FMT == FMT_GGUF_Q5_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 176;
        const int j = k & 255;
        const int ib = j >> 5;
        const int l = j & 31;
        const float d = h2f_bits(ld16(blk));
        const float dmin = h2f_bits(ld16(blk + 2));
        const uint8_t* sp = blk + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) { sc = sp[ib] & 63u; mn = sp[4 + ib] & 63u; }
        else {
            const int jj = ib - 4;
            sc = (sp[8 + jj] & 15u) | ((sp[jj] >> 6) << 4);
            mn = (sp[8 + jj] >> 4) | ((sp[4 + jj] >> 6) << 4);
        }
        const uint32_t lo = (blk[48 + (ib >> 1) * 32 + l] >> ((ib & 1) * 4)) & 15u;
        const uint32_t hi = ((blk[16 + l] >> ib) & 1u) << 4;
        return d * static_cast<float>(sc) * static_cast<float>(lo | hi) - dmin * static_cast<float>(mn);
    } else if constexpr (FMT == FMT_GGUF_Q6_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 210;
        const int j = k & 255;
        const float d = h2f_bits(ld16(blk + 208));
        const float eff = d * static_cast<float>(static_cast<int8_t>(blk[192 + (j >> 4)]));
        const int h = j >> 7, q = (j & 127) >> 5, l = j & 31;
        const int lo = (blk[h * 64 + (q & 1) * 32 + l] >> ((q >> 1) * 4)) & 15;
        const int hi = (blk[128 + h * 32 + l] >> (2 * q)) & 3;
        return eff * static_cast<float>((lo | (hi << 4)) - 32);
    } else if constexpr (FMT == FMT_GGUF_IQ2_XXS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 66;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = h2f_bits(ld16(blk));
        const uint32_t a = ld_u32(blk + 2 + 8 * s);
        const uint32_t c = ld_u32(blk + 6 + 8 * s);
        const uint32_t idx = (a >> (8 * l)) & 255u;
        const uint32_t sgn = parity_sign8((c >> (7 * l)) & 127u);
        const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.25f;
        const float gv = static_cast<float>((tbl.iq2xxs[idx] >> (8 * e)) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if constexpr (FMT == FMT_GGUF_IQ2_XS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 74;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = h2f_bits(ld16(blk));
        const uint32_t q16 = static_cast<uint32_t>(blk[2 + 8 * s + 2 * l]) |
                             (static_cast<uint32_t>(blk[3 + 8 * s + 2 * l]) << 8);
        const uint32_t sgn = parity_sign8(q16 >> 9);
        const uint32_t sc4 = (l < 2) ? (blk[66 + s] & 15u) : (blk[66 + s] >> 4);
        const float eff = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
        const float gv = static_cast<float>((tbl.iq2xs[q16 & 511u] >> (8 * e)) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if constexpr (FMT == FMT_GGUF_IQ2_S) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 82;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = h2f_bits(ld16(blk));
        const uint32_t idx = static_cast<uint32_t>(blk[2 + 4 * s + l]) |
                             (((static_cast<uint32_t>(blk[66 + s]) >> (2 * l)) & 3u) << 8);
        const uint32_t sgn = static_cast<uint32_t>(blk[34 + 4 * s + l]);
        const uint32_t sc4 = (l < 2) ? (blk[74 + s] & 15u) : (blk[74 + s] >> 4);
        const float eff = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
        const float gv = static_cast<float>((tbl.iq2s[idx] >> (8 * e)) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if constexpr (FMT == FMT_GGUF_IQ3_XXS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 98;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = h2f_bits(ld16(blk));
        const uint32_t c = ld_u32(blk + 66 + 4 * s);
        const uint32_t sgn = parity_sign8((c >> (7 * l)) & 127u);
        const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.5f;
        const uint32_t g = tbl.iq3xxs[blk[2 + 8 * s + 2 * l + (e >> 2)]];
        const float gv = static_cast<float>((g >> (8 * (e & 3))) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if constexpr (FMT == FMT_GGUF_IQ3_S) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 110;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = h2f_bits(ld16(blk));
        const uint32_t sc4 = (static_cast<uint32_t>(blk[106 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
        const float eff = d * static_cast<float>(1u + 2u * sc4);
        const int sub4 = 2 * l + (e >> 2);
        const uint32_t idx = static_cast<uint32_t>(blk[2 + 8 * s + sub4]) |
                             (((static_cast<uint32_t>(blk[66 + s]) >> sub4) & 1u) << 8);
        const uint32_t sgn = static_cast<uint32_t>(blk[74 + 4 * s + l]);
        const float gv = static_cast<float>((tbl.iq3s[idx] >> (8 * (e & 3))) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if constexpr (FMT == FMT_GGUF_IQ4_NL) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 5) * 18;
        const int l = k & 31;
        const uint32_t nib = (l < 16) ? (blk[2 + l] & 15u) : (blk[2 + l - 16] >> 4);
        return h2f_bits(ld16(blk)) * static_cast<float>(tbl.iq4nl[nib]);
    } else if constexpr (FMT == FMT_GGUF_IQ4_XS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 136;
        const int j = k & 255;
        const int s = j >> 5, l = j & 31;
        const float d = h2f_bits(ld16(blk));
        const uint32_t sh = ld16(blk + 2);
        const uint32_t sl = (static_cast<uint32_t>(blk[4 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
        const int sc = static_cast<int>(sl | (((sh >> (2 * s)) & 3u) << 4)) - 32;
        const uint8_t* qs = blk + 8 + 16 * s;
        const uint32_t nib = (l < 16) ? (qs[l] & 15u) : (qs[l - 16] >> 4);
        return d * static_cast<float>(sc) * static_cast<float>(tbl.iq4nl[nib]);
    }
    return 0.0f;
}

// Compute dot product of ONE GGUF weight row `row` (K elements, format FMT) with activation vector `x` (half or float).
// Called by 32 lanes of a subgroup; returns per-lane partial sum (caller reduces via sg_sum).
template <int FMT, class ActT>
inline float dot_row_sg32_lane(const uint8_t* row, int K, const ActT* x, int lane, PortableTables tbl) {
    float acc = 0.0f;
    if constexpr (FMT == FMT_GGUF_F32) {
        const float* wf = reinterpret_cast<const float*>(row);
        for (int k = lane; k < K; k += 32) acc += wf[k] * static_cast<float>(x[k]);
    } else if constexpr (FMT == FMT_GGUF_F16) {
        const half* wh = reinterpret_cast<const half*>(row);
        for (int k = lane; k < K; k += 32) acc += static_cast<float>(wh[k]) * static_cast<float>(x[k]);
    } else if constexpr (FMT == FMT_GGUF_BF16) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(row);
        for (int k = lane; k < K; k += 32) acc += bf16_bits_to_f32(wb[k]) * static_cast<float>(x[k]);
    } else if constexpr (FMT == FMT_GGUF_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 34;
            const float d = h2f_bits(ld16(blk));
            const int8_t q = static_cast<int8_t>(blk[2 + lane]);
            acc += (d * static_cast<float>(q)) * static_cast<float>(x[b * 32 + lane]);
        }
    } else if constexpr (FMT == FMT_GGUF_Q1_0) {
        const int nb = K >> 7;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 18;
            const float d = h2f_bits(ld16(blk));
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = j * 32 + lane;
                const float wv = ((blk[2 + (idx >> 3)] >> (idx & 7)) & 1u) ? 1.0f : -1.0f;
                sq += wv * static_cast<float>(x[b * 128 + idx]);
            }
            acc += d * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_Q2_K) {
        const int nsb = K >> 8;
        const int g16 = lane >> 1;      // 0..15 scale group of 16 weights
        const int j0 = (lane & 1) * 8;  // 0 or 8 within the 16-weight group
        const int base_j = g16 * 16 + j0;
        const int n = base_j >> 7;
        const int q = (base_j & 127) >> 5;
        const int l0 = base_j & 31;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 84;
            const float d = h2f_bits(ld16(blk + 80));
            const float dmin = h2f_bits(ld16(blk + 82));
            const uint8_t scb = blk[g16];
            const float ds = d * static_cast<float>(scb & 15u);
            const float dm = dmin * static_cast<float>(scb >> 4);
            const ActT* xp = x + sb * 256 + base_j;
            float s_q = 0.0f, s_x = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float xv = static_cast<float>(xp[t]);
                const uint32_t q2 = (blk[16 + n * 32 + l0 + t] >> (2 * q)) & 3u;
                s_q += static_cast<float>(q2) * xv;
                s_x += xv;
            }
            acc += ds * s_q - dm * s_x;
        }
    } else if constexpr (FMT == FMT_GGUF_Q4_K) {
        const int nsb = K >> 8;
        const int ib = lane >> 2;          // 0..7 sub-block of 32 weights
        const int j0 = (lane & 3) * 8;     // 0, 8, 16, 24 within sub-block
        const int qs_off = 16 + (ib >> 1) * 32 + j0;
        const int nib_sh = (ib & 1) * 4;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 144;
            const float d = h2f_bits(ld16(blk));
            const float dmin = h2f_bits(ld16(blk + 2));
            const uint8_t* sp = blk + 4;
            uint32_t sc = 0, mn = 0;
            if (ib < 4) {
                sc = sp[ib] & 63u;
                mn = sp[4 + ib] & 63u;
            } else {
                const int j = ib - 4;
                sc = (sp[8 + j] & 15u) | ((sp[j] >> 6) << 4);
                mn = (sp[8 + j] >> 4) | ((sp[4 + j] >> 6) << 4);
            }
            const float ds = d * static_cast<float>(sc);
            const float dm = dmin * static_cast<float>(mn);
            const ActT* xp = x + sb * 256 + ib * 32 + j0;
            float s_q = 0.0f, s_x = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float xv = static_cast<float>(xp[t]);
                const uint32_t q = (blk[qs_off + t] >> nib_sh) & 15u;
                s_q += static_cast<float>(q) * xv;
                s_x += xv;
            }
            acc += ds * s_q - dm * s_x;
        }
    } else if constexpr (FMT == FMT_GGUF_Q5_K) {
        const int nsb = K >> 8;
        const int ib = lane >> 2;          // 0..7 sub-block of 32 weights
        const int j0 = (lane & 3) * 8;     // 0, 8, 16, 24 within sub-block
        const int qs_off = 48 + (ib >> 1) * 32 + j0;
        const int nib_sh = (ib & 1) * 4;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 176;
            const float d = h2f_bits(ld16(blk));
            const float dmin = h2f_bits(ld16(blk + 2));
            const uint8_t* sp = blk + 4;
            uint32_t sc = 0, mn = 0;
            if (ib < 4) {
                sc = sp[ib] & 63u;
                mn = sp[4 + ib] & 63u;
            } else {
                const int j = ib - 4;
                sc = (sp[8 + j] & 15u) | ((sp[j] >> 6) << 4);
                mn = (sp[8 + j] >> 4) | ((sp[4 + j] >> 6) << 4);
            }
            const float ds = d * static_cast<float>(sc);
            const float dm = dmin * static_cast<float>(mn);
            const ActT* xp = x + sb * 256 + ib * 32 + j0;
            float s_q = 0.0f, s_x = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float xv = static_cast<float>(xp[t]);
                const uint32_t lo = (blk[qs_off + t] >> nib_sh) & 15u;
                const uint32_t hi = ((blk[16 + j0 + t] >> ib) & 1u) << 4;
                s_q += static_cast<float>(lo | hi) * xv;
                s_x += xv;
            }
            acc += ds * s_q - dm * s_x;
        }
    } else if constexpr (FMT == FMT_GGUF_Q6_K) {
        const int nsb = K >> 8;
        const int g16 = lane >> 1;         // 0..15 scale group of 16 weights
        const int j0 = (lane & 1) * 8;     // 0 or 8 within the 16-weight group
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 210;
            const float d = h2f_bits(ld16(blk + 208));
            const float eff = d * static_cast<float>(static_cast<int8_t>(blk[192 + g16]));
            float s_q = 0.0f;
            const int base_j = g16 * 16 + j0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = base_j + t;
                const int h = j >> 7;
                const int q = (j & 127) >> 5;
                const int l = j & 31;
                const int lo = (blk[h * 64 + (q & 1) * 32 + l] >> ((q >> 1) * 4)) & 15;
                const int hi = (blk[128 + h * 32 + l] >> (2 * q)) & 3;
                const int val = (lo | (hi << 4)) - 32;
                s_q += static_cast<float>(val) * static_cast<float>(x[sb * 256 + j]);
            }
            acc += eff * s_q;
        }
    } else if constexpr (FMT == FMT_GGUF_Q3_K) {
        const int nsb = K >> 8;
        const int g16 = lane >> 1;
        const int j0 = (lane & 1) * 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 110;
            const float d = h2f_bits(ld16(blk + 108));
            const uint8_t* sp = blk + 96;
            int sc = 0;
            const int i = g16 & 3;
            if (g16 < 4)       sc = static_cast<int>((sp[i] & 15u) | ((sp[8 + i] & 3u) << 4)) - 32;
            else if (g16 < 8)  sc = static_cast<int>((sp[4 + i] & 15u) | (((sp[8 + i] >> 2) & 3u) << 4)) - 32;
            else if (g16 < 12) sc = static_cast<int>((sp[i] >> 4) | (((sp[8 + i] >> 4) & 3u) << 4)) - 32;
            else               sc = static_cast<int>((sp[4 + i] >> 4) | (((sp[8 + i] >> 6) & 3u) << 4)) - 32;
            const float eff = d * static_cast<float>(sc);
            float s_q = 0.0f;
            const int base_j = g16 * 16 + j0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = base_j + t;
                const int n = j >> 7;
                const int q = (j & 127) >> 5;
                const int l = j & 31;
                const int lo2 = (blk[32 + n * 32 + l] >> (2 * q)) & 3;
                const int hbit = ((blk[l] >> (n * 4 + q)) & 1) ? 0 : 4;
                s_q += static_cast<float>(lo2 - hbit) * static_cast<float>(x[sb * 256 + j]);
            }
            acc += eff * s_q;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ2_XXS) {
        const int nsb = K >> 8;
        const int s = lane >> 2;      // 0..7 sub-block of 32 weights
        const int l = lane & 3;       // 0..3 group of 8 weights
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 66;
            const float d = h2f_bits(ld16(blk));
            const uint32_t a = ld_u32(blk + 2 + 8 * s);
            const uint32_t c = ld_u32(blk + 6 + 8 * s);
            const uint32_t idx = (a >> (8 * l)) & 255u;
            const uint32_t sgn = parity_sign8((c >> (7 * l)) & 127u);
            const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.25f;
            const uint64_t g = tbl.iq2xxs[idx];
            const ActT* xp = x + sb * 256 + s * 32 + l * 8;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = static_cast<float>((g >> (8 * k)) & 255u);
                const float sv = ((sgn >> k) & 1u) ? -gv : gv;
                sq += sv * static_cast<float>(xp[k]);
            }
            acc += eff * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ2_XS) {
        const int nsb = K >> 8;
        const int s = lane >> 2;
        const int l = lane & 3;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 74;
            const float d = h2f_bits(ld16(blk));
            const uint32_t q16 = static_cast<uint32_t>(blk[2 + 8 * s + 2 * l]) |
                                 (static_cast<uint32_t>(blk[3 + 8 * s + 2 * l]) << 8);
            const uint32_t idx = q16 & 511u;
            const uint32_t sgn = parity_sign8(q16 >> 9);
            const uint32_t sc4 = (l < 2) ? (blk[66 + s] & 15u) : (blk[66 + s] >> 4);
            const float eff = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const uint64_t g = tbl.iq2xs[idx];
            const ActT* xp = x + sb * 256 + s * 32 + l * 8;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = static_cast<float>((g >> (8 * k)) & 255u);
                sq += (((sgn >> k) & 1u) ? -gv : gv) * static_cast<float>(xp[k]);
            }
            acc += eff * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ2_S) {
        const int nsb = K >> 8;
        const int s = lane >> 2;
        const int l = lane & 3;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 82;
            const float d = h2f_bits(ld16(blk));
            const uint32_t idx = static_cast<uint32_t>(blk[2 + 4 * s + l]) |
                                 (((static_cast<uint32_t>(blk[66 + s]) >> (2 * l)) & 3u) << 8);
            const uint32_t sgn = static_cast<uint32_t>(blk[34 + 4 * s + l]);
            const uint32_t sc4 = (l < 2) ? (blk[74 + s] & 15u) : (blk[74 + s] >> 4);
            const float eff = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const uint64_t g = tbl.iq2s[idx];
            const ActT* xp = x + sb * 256 + s * 32 + l * 8;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gv = static_cast<float>((g >> (8 * k)) & 255u);
                sq += (((sgn >> k) & 1u) ? -gv : gv) * static_cast<float>(xp[k]);
            }
            acc += eff * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ3_XXS) {
        const int nsb = K >> 8;
        const int s = lane >> 2;      // 0..7 sub-block of 32 weights
        const int l = lane & 3;       // 0..3 group of 8 weights (2 x 4-weight grid entries)
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 98;
            const float d = h2f_bits(ld16(blk));
            const uint32_t c = ld_u32(blk + 66 + 4 * s);
            const uint32_t sgn = parity_sign8((c >> (7 * l)) & 127u);
            const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.5f;
            const uint32_t g0 = tbl.iq3xxs[blk[2 + 8 * s + 2 * l]];
            const uint32_t g1 = tbl.iq3xxs[blk[2 + 8 * s + 2 * l + 1]];
            const ActT* xp = x + sb * 256 + s * 32 + l * 8;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = static_cast<float>((g0 >> (8 * k)) & 255u);
                const float v1 = static_cast<float>((g1 >> (8 * k)) & 255u);
                sq += (((sgn >> k) & 1u) ? -v0 : v0) * static_cast<float>(xp[k]);
                sq += (((sgn >> (k + 4)) & 1u) ? -v1 : v1) * static_cast<float>(xp[k + 4]);
            }
            acc += eff * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ3_S) {
        const int nsb = K >> 8;
        const int s = lane >> 2;
        const int l = lane & 3;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 110;
            const float d = h2f_bits(ld16(blk));
            const uint32_t sc4 = (static_cast<uint32_t>(blk[106 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
            const float eff = d * static_cast<float>(1u + 2u * sc4);
            const uint32_t qh = static_cast<uint32_t>(blk[66 + s]);
            const uint32_t idx0 = static_cast<uint32_t>(blk[2 + 8 * s + 2 * l]) | (((qh >> (2 * l)) & 1u) << 8);
            const uint32_t idx1 = static_cast<uint32_t>(blk[2 + 8 * s + 2 * l + 1]) | (((qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sgn = static_cast<uint32_t>(blk[74 + 4 * s + l]);
            const uint32_t g0 = tbl.iq3s[idx0];
            const uint32_t g1 = tbl.iq3s[idx1];
            const ActT* xp = x + sb * 256 + s * 32 + l * 8;
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = static_cast<float>((g0 >> (8 * k)) & 255u);
                const float v1 = static_cast<float>((g1 >> (8 * k)) & 255u);
                sq += (((sgn >> k) & 1u) ? -v0 : v0) * static_cast<float>(xp[k]);
                sq += (((sgn >> (k + 4)) & 1u) ? -v1 : v1) * static_cast<float>(xp[k + 4]);
            }
            acc += eff * sq;
        }
    } else if constexpr (FMT == FMT_GGUF_IQ4_NL) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 18;
            const float d = h2f_bits(ld16(blk));
            const uint32_t nib = (lane < 16) ? (blk[2 + lane] & 15u) : (blk[2 + lane - 16] >> 4);
            acc += (d * static_cast<float>(tbl.iq4nl[nib])) * static_cast<float>(x[b * 32 + lane]);
        }
    } else if constexpr (FMT == FMT_GGUF_IQ4_XS) {
        const int nsb = K >> 8;
        const int s = lane >> 2;      // 0..7 sub-block of 32 weights
        const int q = lane & 3;       // 0..3 quarter of 8 weights
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * 136;
            const float d = h2f_bits(ld16(blk));
            const uint32_t sh = ld16(blk + 2);
            const uint32_t sl = (static_cast<uint32_t>(blk[4 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
            const int sc = static_cast<int>(sl | (((sh >> (2 * s)) & 3u) << 4)) - 32;
            const float eff = d * static_cast<float>(sc);
            const uint8_t* qs = blk + 8 + 16 * s;
            const ActT* xp = x + sb * 256 + s * 32 + q * 8;
            float sq = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = q * 8 + t;
                const uint32_t nib = (j < 16) ? (qs[j] & 15u) : (qs[j - 16] >> 4);
                sq += static_cast<float>(tbl.iq4nl[nib]) * static_cast<float>(xp[t]);
            }
            acc += eff * sq;
        }
    }
    return acc;
}

template <int FMT, int MT, class ActT>
inline void k_linear_gguf_sg32(const uint8_t* W, int N, int K, const ActT* X, float* Y, int M,
                               PortableTables tbl) {
    const size_t rb = gguf_row_bytes(FMT, K);
    Q().parallel_for(NR((N + 7) / 8, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int wave = static_cast<int>(it.get_local_id(0)) >> 5;
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        const int row = static_cast<int>(it.get_group(0)) * 8 + wave;
        if (row >= N) return;
        const uint8_t* rp = W + static_cast<size_t>(row) * rb;
        for (int m0 = 0; m0 < M; m0 += MT) {
            float acc[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = (m0 + i < M) ? dot_row_sg32_lane<FMT>(rp, K, X + static_cast<size_t>(m0 + i) * K, lane, tbl) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const float v = sg_sum(it, acc[i]);
                if (lane == 0 && m0 + i < M) Y[static_cast<size_t>(m0 + i) * N + row] = v;
            }
        }
    });
}

template <class ActT>
inline void linear_gguf_portable(int fmt, const void* Wv, int N, int K, const ActT* X, float* Y, int M) {
    if (fmt == FMT_GGUF_F32 && M >= 16) {
        k_gemm_f32<ActT>(reinterpret_cast<const float*>(Wv), N, K, X, Y, M);
        return;
    }
    const uint8_t* W = static_cast<const uint8_t*>(Wv);
    const PortableTables tbl = make_portable_tables(gguf_dev_tables(Q()));
    switch (fmt) {
#define HY4S_GLIN_FAST(F) \
    case F: \
        if (M <= 8) k_linear_gguf_sg32<F, 8>(W, N, K, X, Y, M, tbl); \
        else        k_linear_gguf_sg32<F, 16>(W, N, K, X, Y, M, tbl); \
        break
#define HY4S_GLIN_TIGHT(F) \
    case F: \
        k_linear_gguf_sg32<F, 4>(W, N, K, X, Y, M, tbl); \
        break
        HY4S_GLIN_FAST(FMT_GGUF_F32);
        HY4S_GLIN_FAST(FMT_GGUF_F16);
        HY4S_GLIN_FAST(FMT_GGUF_BF16);
        HY4S_GLIN_FAST(FMT_GGUF_Q8_0);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q1_0);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q2_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q3_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q4_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q5_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q6_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ2_XXS);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ2_XS);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ2_S);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ3_XXS);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ3_S);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ4_NL);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ4_XS);
#undef HY4S_GLIN_FAST
#undef HY4S_GLIN_TIGHT
        default:
            std::fprintf(stderr, "linear_gguf_portable: unsupported fmt %d\n", fmt);
            std::abort();
    }
}

inline xe2::DenseScratch& shared_xe2_scratch() {
    static xe2::DenseScratch sc;
    return sc;
}

inline void prealloc_xe2_dec_scratch() {
    // Warm device codebook tables before any SYCL command_graph capture (avoids .wait() inside graph recording!)
    (void)gguf_dev_tables(Q());
    if (xe2::esimd_enabled()) {
        shared_xe2_scratch().ensure_dec(Q(), 2u << 20);
    }
}

// Unified GGUF linear entry: uses Wave-2/Wave-3 GRF128 Xe2 ESIMD XMX DPAS on bmg-g31/bmg-g21,
// and portable SYCL SG32 on Alchemist (acm_g10) / Core Ultra / spir64!
inline void linear_gguf_auto(int fmt, const void* W, bool is_xe2_packed,
                             int N, int K, const half* X_h, const float* X_f, float* Y, int M) {
    if (xe2::esimd_enabled()) {
        if (xe2::linear_gguf_xe2(Q(), fmt, W, is_xe2_packed, N, K, X_h, X_f, Y, M, shared_xe2_scratch())) {
            return;
        }
    }
    if (X_f) linear_gguf_portable(fmt, W, N, K, X_f, Y, M);
    else     linear_gguf_portable(fmt, W, N, K, X_h, Y, M);
}
inline void linear_gguf_auto(int fmt, const void* W, int N, int K,
                             const half* X_h, float* Y, int M, bool is_xe2_packed) {
    linear_gguf_auto(fmt, W, is_xe2_packed, N, K, X_h, nullptr, Y, M);
}

// Dispatch helper over all 17 GGUF formats (keeps every kernel specialization tiny & 0-spill!).
template <class Fn>
inline bool dispatch_all_gguf_fmts(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_F32:     fn(std::integral_constant<int, FMT_GGUF_F32>{});     return true;
        case FMT_GGUF_F16:     fn(std::integral_constant<int, FMT_GGUF_F16>{});     return true;
        case FMT_GGUF_BF16:    fn(std::integral_constant<int, FMT_GGUF_BF16>{});    return true;
        case FMT_GGUF_Q8_0:    fn(std::integral_constant<int, FMT_GGUF_Q8_0>{});    return true;
        case FMT_GGUF_Q1_0:    fn(std::integral_constant<int, FMT_GGUF_Q1_0>{});    return true;
        case FMT_GGUF_Q2_K:    fn(std::integral_constant<int, FMT_GGUF_Q2_K>{});    return true;
        case FMT_GGUF_Q3_K:    fn(std::integral_constant<int, FMT_GGUF_Q3_K>{});    return true;
        case FMT_GGUF_Q4_K:    fn(std::integral_constant<int, FMT_GGUF_Q4_K>{});    return true;
        case FMT_GGUF_Q5_K:    fn(std::integral_constant<int, FMT_GGUF_Q5_K>{});    return true;
        case FMT_GGUF_Q6_K:    fn(std::integral_constant<int, FMT_GGUF_Q6_K>{});    return true;
        case FMT_GGUF_IQ2_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ2_XXS>{}); return true;
        case FMT_GGUF_IQ2_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ2_XS>{});  return true;
        case FMT_GGUF_IQ2_S:   fn(std::integral_constant<int, FMT_GGUF_IQ2_S>{});   return true;
        case FMT_GGUF_IQ3_XXS: fn(std::integral_constant<int, FMT_GGUF_IQ3_XXS>{}); return true;
        case FMT_GGUF_IQ3_S:   fn(std::integral_constant<int, FMT_GGUF_IQ3_S>{});   return true;
        case FMT_GGUF_IQ4_NL:  fn(std::integral_constant<int, FMT_GGUF_IQ4_NL>{});  return true;
        case FMT_GGUF_IQ4_XS:  fn(std::integral_constant<int, FMT_GGUF_IQ4_XS>{});  return true;
        default: return false;
    }
}

// GGUF embedding lookup: token_embd.weight [V][3072] (all GGUF formats) -> 4-stream x[T][4][3072] or 1-stream out[T][3072].
template <int FMT>
inline void k_embed_gguf_t(const uint8_t* W, const int32_t* ids, float* out, int T, int n_streams, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(FMT, HID);
    Q().parallel_for(NR(T, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int t = static_cast<int>(it.get_group(0));
        const int id = ids[t];
        const uint8_t* row = W + static_cast<size_t>(id >= 0 ? id : 0) * rb;
        for (int d = static_cast<int>(it.get_local_id(0)); d < HID; d += 256) {
            const float v = dequant_elem_gguf<FMT>(row, d, tbl);
            for (int h = 0; h < n_streams; ++h) {
                out[(static_cast<size_t>(t) * n_streams + h) * HID + d] = v;
            }
        }
    });
}

inline void embed_gguf_impl(int fmt, const uint8_t* W, const int32_t* ids, float* out, int T, int n_streams) {
    const PortableTables tbl = make_portable_tables(gguf_dev_tables(Q()));
    if (!dispatch_all_gguf_fmts(fmt, [&](auto tag) {
            k_embed_gguf_t<decltype(tag)::value>(W, ids, out, T, n_streams, tbl);
        })) {
        std::fprintf(stderr, "embed_gguf_impl: unsupported fmt %d\n", fmt);
        std::abort();
    }
}

inline void embed_hc_gguf(int fmt, const void* W, const int32_t* ids, float* x, int T) {
    embed_gguf_impl(fmt, static_cast<const uint8_t*>(W), ids, x, T, NHC);
}

inline void embed_rows_gguf(int fmt, const void* W, const int32_t* ids, float* out, int T) {
    embed_gguf_impl(fmt, static_cast<const uint8_t*>(W), ids, out, T, 1);
}

// Portable GGUF dequantization of separate attn_k_b [NH][512][192] and attn_v_b [NH][256][512] into FP16 scratch wk_b / wv_b
// (works on BOTH Xe2 and Alchemist for prefill MLA XMX, across all compatible GGUF formats!).
template <int FMT>
inline void k_dequant_gguf_kb_t(const uint8_t* W_kb, half* wk_b, int NH, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(FMT, 192);
    Q().parallel_for(NR(static_cast<size_t>(NH) * 512, 192), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int h = r / 512;
        const int c = r % 512;
        const int n = static_cast<int>(it.get_local_id(0));  // 0..191
        const uint8_t* row = W_kb + static_cast<size_t>(r) * rb;
        wk_b[(static_cast<size_t>(h) * 192 + n) * 512 + c] = static_cast<half>(dequant_elem_gguf<FMT>(row, n, tbl));
    });
}

inline void dequant_gguf_kb_to_fp16(int fmt, const void* W_kb_v, half* wk_b /*[NH][192][512]*/, int NH) {
    const uint8_t* W_kb = static_cast<const uint8_t*>(W_kb_v);
    const PortableTables tbl = make_portable_tables(gguf_dev_tables(Q()));
    switch (fmt) {
        case FMT_GGUF_Q8_0:   k_dequant_gguf_kb_t<FMT_GGUF_Q8_0>(W_kb, wk_b, NH, tbl); break;
        case FMT_GGUF_IQ4_NL: k_dequant_gguf_kb_t<FMT_GGUF_IQ4_NL>(W_kb, wk_b, NH, tbl); break;
        case FMT_GGUF_BF16:   k_dequant_gguf_kb_t<FMT_GGUF_BF16>(W_kb, wk_b, NH, tbl); break;
        case FMT_GGUF_F16:    k_dequant_gguf_kb_t<FMT_GGUF_F16>(W_kb, wk_b, NH, tbl); break;
        case FMT_GGUF_F32:    k_dequant_gguf_kb_t<FMT_GGUF_F32>(W_kb, wk_b, NH, tbl); break;
        default:
            std::fprintf(stderr, "dequant_gguf_kb_to_fp16: unsupported fmt %d\n", fmt);
            std::abort();
    }
}

template <int FMT>
inline void k_dequant_gguf_vb_t(const uint8_t* W_vb, half* wv_b, int NH, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(FMT, 512);
    Q().parallel_for(NR(static_cast<size_t>(NH) * 256, 256), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const uint8_t* row = W_vb + static_cast<size_t>(r) * rb;
        half* dst = wv_b + static_cast<size_t>(r) * 512;
        for (int c = static_cast<int>(it.get_local_id(0)); c < 512; c += 256) {
            dst[c] = static_cast<half>(dequant_elem_gguf<FMT>(row, c, tbl));
        }
    });
}

inline void dequant_gguf_vb_to_fp16(int fmt, const void* W_vb_v, half* wv_b /*[NH][256][512]*/, int NH) {
    const uint8_t* W_vb = static_cast<const uint8_t*>(W_vb_v);
    const PortableTables tbl = make_portable_tables(gguf_dev_tables(Q()));
    if (!dispatch_all_gguf_fmts(fmt, [&](auto tag) {
            k_dequant_gguf_vb_t<decltype(tag)::value>(W_vb, wv_b, NH, tbl);
        })) {
        std::fprintf(stderr, "dequant_gguf_vb_to_fp16: unsupported fmt %d\n", fmt);
        std::abort();
    }
}

// Portable GPU MoE evaluator for raw GGUF VRAM-resident experts on older Intel Arc (Alchemist acm_g10 / spir64).
// Supports arbitrary mixed (gate_fmt, up_fmt, dn_fmt) across all 17 GGUF formats with linear kernel count (0 B spills!).
struct PortableMoePair {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t tok;
    float weight;
};

template <int GATE_FMT>
inline void launch_portable_moe_gate_t(sycl::queue& q, const PortableMoePair* d_pairs, int npairs,
                                       const float* d_z, float* d_gmid, int D, int F, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(GATE_FMT, D);
    q.parallel_for(NR(static_cast<size_t>(npairs) * ((F + 7) / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int blocks_per_pair = (F + 7) / 8;
        const int gid = static_cast<int>(it.get_group(0));
        const int p = gid / blocks_per_pair;
        const int row = (gid % blocks_per_pair) * 8 + (static_cast<int>(it.get_local_id(0)) >> 5);
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        if (p >= npairs || row >= F) return;
        const PortableMoePair pr = d_pairs[p];
        const float* x = d_z + static_cast<size_t>(pr.tok) * D;
        const float gv = sg_sum(it, dot_row_sg32_lane<GATE_FMT>(pr.gate + static_cast<size_t>(row) * rb, D, x, lane, tbl));
        if (lane == 0) d_gmid[static_cast<size_t>(p) * F + row] = gv;
    });
}

template <int UP_FMT>
inline void launch_portable_moe_up_swiglu_t(sycl::queue& q, const PortableMoePair* d_pairs, int npairs,
                                            const float* d_z, const float* d_gmid, float* d_hmid,
                                            int D, int F, float clamp_lim, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(UP_FMT, D);
    q.parallel_for(NR(static_cast<size_t>(npairs) * ((F + 7) / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int blocks_per_pair = (F + 7) / 8;
        const int gid = static_cast<int>(it.get_group(0));
        const int p = gid / blocks_per_pair;
        const int row = (gid % blocks_per_pair) * 8 + (static_cast<int>(it.get_local_id(0)) >> 5);
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        if (p >= npairs || row >= F) return;
        const PortableMoePair pr = d_pairs[p];
        const float* x = d_z + static_cast<size_t>(pr.tok) * D;
        const float uv = sg_sum(it, dot_row_sg32_lane<UP_FMT>(pr.up + static_cast<size_t>(row) * rb, D, x, lane, tbl));
        if (lane == 0) {
            float g = d_gmid[static_cast<size_t>(p) * F + row];
            float u = uv;
            if (clamp_lim > 0.0f) {
                g = sycl::fmin(g, clamp_lim);
                u = sycl::fmin(sycl::fmax(u, -clamp_lim), clamp_lim);
            }
            d_hmid[static_cast<size_t>(p) * F + row] = (g / (1.0f + sycl::native::exp(-g))) * u;
        }
    });
}

template <int DN_FMT>
inline void launch_portable_moe_down_t(sycl::queue& q, const PortableMoePair* d_pairs, int npairs,
                                       const float* d_hmid, float* d_zout, int M, int D, int F, PortableTables tbl) {
    const size_t rb = gguf_row_bytes(DN_FMT, F);
    q.parallel_for(NR(static_cast<size_t>(M) * ((D + 7) / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int blocks_per_tok = (D + 7) / 8;
        const int gid = static_cast<int>(it.get_group(0));
        const int tok = gid / blocks_per_tok;
        const int row = (gid % blocks_per_tok) * 8 + (static_cast<int>(it.get_local_id(0)) >> 5);
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        if (tok >= M || row >= D) return;
        float sum = 0.0f;
        for (int p = 0; p < npairs; ++p) {
            const PortableMoePair pr = d_pairs[p];
            if (pr.tok != tok) continue;
            const float dv = sg_sum(it, dot_row_sg32_lane<DN_FMT>(pr.down + static_cast<size_t>(row) * rb, F, d_hmid + static_cast<size_t>(p) * F, lane, tbl));
            if (lane == 0) sum += dv * pr.weight;
        }
        if (lane == 0) d_zout[static_cast<size_t>(tok) * D + row] = sum;
    });
}

inline bool moe_gguf_portable_mixed(int gate_fmt, int up_fmt, int dn_fmt,
                                    const PortableMoePair* d_pairs, int npairs,
                                    const float* d_z, float* d_gmid, float* d_hmid, float* d_zout,
                                    int M, int D, int F, float clamp_lim = 10.0f,
                                    sycl::queue& q = Q()) {
    if (npairs <= 0 || M <= 0 || !d_gmid || !d_hmid) return false;
    const PortableTables tbl = make_portable_tables(gguf_dev_tables(q));
    bool ok_g = dispatch_all_gguf_fmts(gate_fmt, [&](auto tag) {
        launch_portable_moe_gate_t<decltype(tag)::value>(q, d_pairs, npairs, d_z, d_gmid, D, F, tbl);
    });
    if (!ok_g) return false;
    bool ok_u = dispatch_all_gguf_fmts(up_fmt, [&](auto tag) {
        launch_portable_moe_up_swiglu_t<decltype(tag)::value>(q, d_pairs, npairs, d_z, d_gmid, d_hmid, D, F, clamp_lim, tbl);
    });
    if (!ok_u) return false;
    return dispatch_all_gguf_fmts(dn_fmt, [&](auto tag) {
        launch_portable_moe_down_t<decltype(tag)::value>(q, d_pairs, npairs, d_hmid, d_zout, M, D, F, tbl);
    });
}

inline bool moe_gguf_portable(int gu_fmt, int dn_fmt,
                              const PortableMoePair* d_pairs, int npairs,
                              const float* d_z, float* d_gmid, float* d_hmid, float* d_zout,
                              int M, int D, int F, float clamp_lim = 10.0f,
                              sycl::queue& q = Q()) {
    return moe_gguf_portable_mixed(gu_fmt, gu_fmt, dn_fmt, d_pairs, npairs, d_z, d_gmid, d_hmid, d_zout, M, D, F, clamp_lim, q);
}

}  // namespace gguf_kern
}  // namespace hy4s
