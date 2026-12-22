// engine/src/glimmer/sycl/glimmer_sycl_kquant.dp.cpp
// Universal cleanroom SYCL Q8_1 GEMV (all 22 quantized GGUF formats),
// fused SwiGLU FFN GEMV (homogeneous & mixed GSQ-RCO pairs),
// and tiled BF16/FP16 dequantization (all 25 GGUF formats).
// Tuned for Intel Xe2 Battlemage (SG32 / grf_size<128>, 0 B register spill).

#include "glimmer_sycl_kernels.hpp"
#include "glimmer_gguf.hpp"

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GLIMMER_KQ_GRF_PROP 1
#else
#define GLIMMER_KQ_GRF_PROP 0
#endif

#include <cstdint>

namespace strata::glimmer::sycl_kernels {

namespace {

using sycl_rt::SyclIqTables;

inline float sg32_sum(sycl::sub_group sg, float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(d));
    }
    return v;
}

inline void decode_k4_sc_mn(int idx, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (idx < 4) {
        sc = static_cast<uint8_t>(sc12[idx] & 63u);
        mn = static_cast<uint8_t>(sc12[idx + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((sc12[idx + 4] & 0x0Fu) | ((sc12[idx - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((sc12[idx + 4] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

// Compute dot product of ONE 32-element Q8_1 activation block against 32 unpacked int8 weights.
// Uses integer accumulation for speed and accuracy.
inline float dot_q81_blk(const Q81BlockRaw& xb, const int8_t* w32, float w_scale, float w_bias = 0.0f) {
    const float xd = fp16_bits_to_f32_dev(xb.d_bits);
    const float xs = fp16_bits_to_f32_dev(xb.s_bits);
    int isum = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        isum += static_cast<int>(w32[j]) * static_cast<int>(xb.qs[j]);
    }
    return w_scale * (xd * static_cast<float>(isum)) + w_bias * xs;
}

// Per-block dot product for ANY of the 22 quantized GGUF formats (1 thread processes 1 block/superblock).
// Returns dot(W_row[blk], X_q8_1[blk_q8..blk_q8+q8_per_blk]).
template <int QT>
inline float dot_block_q81(const uint8_t* blk, const Q81BlockRaw* x_blk, const SyclIqTables& tbl) {
    if constexpr (QT == 2) { // Q4_0: 32 elems, 18 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            isum += (static_cast<int>(b & 0x0Fu) - 8) * static_cast<int>(x_blk->qs[j]) +
                    (static_cast<int>(b >> 4) - 8) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return (d * xd) * static_cast<float>(isum);
    } else if constexpr (QT == 3) { // Q4_1: 32 elems, 20 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const float m = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
        const uint8_t* qs = blk + 4;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        const float xs = fp16_bits_to_f32_dev(x_blk->s_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            isum += static_cast<int>(b & 0x0Fu) * static_cast<int>(x_blk->qs[j]) +
                    static_cast<int>(b >> 4) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return sycl::fma(d * xd, static_cast<float>(isum), m * xs);
    } else if constexpr (QT == 6) { // Q5_0: 32 elems, 22 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint32_t qh = rd_u32_le_dev(blk + 2);
        const uint8_t* qs = blk + 6;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            const int h0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int h1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            isum += (static_cast<int>((b & 0x0Fu) | h0) - 16) * static_cast<int>(x_blk->qs[j]) +
                    (static_cast<int>((b >> 4) | h1) - 16) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return (d * xd) * static_cast<float>(isum);
    } else if constexpr (QT == 7) { // Q5_1: 32 elems, 24 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const float m = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
        const uint32_t qh = rd_u32_le_dev(blk + 4);
        const uint8_t* qs = blk + 8;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        const float xs = fp16_bits_to_f32_dev(x_blk->s_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            const int h0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int h1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            isum += static_cast<int>((b & 0x0Fu) | h0) * static_cast<int>(x_blk->qs[j]) +
                    static_cast<int>((b >> 4) | h1) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return sycl::fma(d * xd, static_cast<float>(isum), m * xs);
    } else if constexpr (QT == 8) { // Q8_0: 32 elems, 34 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            isum += static_cast<int>(qs[j]) * static_cast<int>(x_blk->qs[j]);
        }
        return (d * xd) * static_cast<float>(isum);
    } else if constexpr (QT == 20) { // IQ4_NL: 32 elems, 18 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            isum += static_cast<int>(tbl.kvalues_iq4nl[b & 0x0Fu]) * static_cast<int>(x_blk->qs[j]) +
                    static_cast<int>(tbl.kvalues_iq4nl[b >> 4]) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return (d * xd) * static_cast<float>(isum);
    } else if constexpr (QT == 39) { // MXFP4: 32 elems, 17 B
        const float d = e8m0_to_f32_half_dev(blk[0]);
        const uint8_t* qs = blk + 1;
        const float xd = fp16_bits_to_f32_dev(x_blk->d_bits);
        int isum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = qs[j];
            isum += static_cast<int>(tbl.kvalues_fp4[b & 0x0Fu]) * static_cast<int>(x_blk->qs[j]) +
                    static_cast<int>(tbl.kvalues_fp4[b >> 4]) * static_cast<int>(x_blk->qs[j + 16]);
        }
        return (d * xd) * static_cast<float>(isum);
    } else if constexpr (QT == 40) { // NVFP4: 64 elems, 36 B (2 x Q8_1 blocks)
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 4;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_to_f32_half_dev(sc[s]);
            const uint8_t* qsub = qs + s * 8;
            const Q81BlockRaw& xb = x_blk[s >> 1];
            const int xoff = (s & 1) * 16;
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            int isum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = qsub[j];
                isum += static_cast<int>(tbl.kvalues_fp4[b & 0x0Fu]) * static_cast<int>(xb.qs[xoff + j]) +
                        static_cast<int>(tbl.kvalues_fp4[b >> 4]) * static_cast<int>(xb.qs[xoff + j + 8]);
            }
            acc = sycl::fma(d * xd, static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == 42) { // Q2_0: 64 elems, 18 B (2 x Q8_1 blocks)
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        float acc = 0.0f;
#pragma unroll
        for (int b2 = 0; b2 < 2; ++b2) {
            const Q81BlockRaw& xb = x_blk[b2];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            const uint8_t* qp = qs + b2 * 8;
            int isum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = qp[j];
                isum += (static_cast<int>((byte >> 0) & 3u) - 1) * static_cast<int>(xb.qs[j * 4 + 0]) +
                        (static_cast<int>((byte >> 2) & 3u) - 1) * static_cast<int>(xb.qs[j * 4 + 1]) +
                        (static_cast<int>((byte >> 4) & 3u) - 1) * static_cast<int>(xb.qs[j * 4 + 2]) +
                        (static_cast<int>((byte >> 6) & 3u) - 1) * static_cast<int>(xb.qs[j * 4 + 3]);
            }
            acc = sycl::fma(d * xd, static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == 10) { // Q2_K: 256 elems, 84 B
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 80));
        const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 82));
        float acc = 0.0f;
        int is = 0;
        for (int half = 0; half < 2; ++half) {
            for (int sh = 0; sh < 8; sh += 2) {
                const Q81BlockRaw& xb = x_blk[half * 4 + (sh >> 1)];
                const float xd = fp16_bits_to_f32_dev(xb.d_bits);
                const uint8_t s0 = sc[is++];
                const uint8_t s1 = sc[is++];
                int sum0 = 0, sum1 = 0, xsum0 = 0, xsum1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int x0 = static_cast<int>(xb.qs[l]);
                    const int x1 = static_cast<int>(xb.qs[l + 16]);
                    sum0 += static_cast<int>((qs[l] >> sh) & 3u) * x0;
                    sum1 += static_cast<int>((qs[l + 16] >> sh) & 3u) * x1;
                    xsum0 += x0;
                    xsum1 += x1;
                }
                const float term = d * static_cast<float>(static_cast<int>(s0 & 0x0Fu) * sum0 +
                                                          static_cast<int>(s1 & 0x0Fu) * sum1) -
                                   dmin * static_cast<float>(static_cast<int>(s0 >> 4) * xsum0 +
                                                             static_cast<int>(s1 >> 4) * xsum1);
                acc = sycl::fma(xd, term, acc);
            }
            qs += 32;
        }
        return acc;
    } else if constexpr (QT == 11) { // Q3_K: 256 elems, 110 B
        const uint8_t* hm = blk;
        const uint8_t* qs = blk + 32;
        uint32_t sc_w[4] = {
            rd_u32_le_dev(blk + 96),
            rd_u32_le_dev(blk + 100),
            rd_u32_le_dev(blk + 104),
            0u
        };
        const uint32_t hi = sc_w[2];
        constexpr uint32_t kM1 = 0x03030303u;
        constexpr uint32_t kM2 = 0x0F0F0F0Fu;
        sc_w[2] = ((sc_w[0] >> 4) & kM2) | (((hi >> 4) & kM1) << 4);
        sc_w[3] = ((sc_w[1] >> 4) & kM2) | (((hi >> 6) & kM1) << 4);
        sc_w[0] = (sc_w[0] & kM2) | (((hi >> 0) & kM1) << 4);
        sc_w[1] = (sc_w[1] & kM2) | (((hi >> 2) & kM1) << 4);
        const float d_all = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 108));
        auto get_sc = [&](int idx) -> int {
            const uint8_t b = static_cast<uint8_t>((sc_w[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu);
            return static_cast<int>(b) - 32;
        };
        float acc = 0.0f;
        int is = 0;
        uint8_t bit = 1u;
        for (int half = 0; half < 2; ++half) {
            for (int sh = 0; sh < 8; sh += 2) {
                const Q81BlockRaw& xb = x_blk[half * 4 + (sh >> 1)];
                const float xd = fp16_bits_to_f32_dev(xb.d_bits);
                const int sc0 = get_sc(is++);
                const int sc1 = get_sc(is++);
                int sum0 = 0, sum1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int q0 = static_cast<int>((qs[l] >> sh) & 3u) - ((hm[l] & bit) ? 0 : 4);
                    const int q1 = static_cast<int>((qs[l + 16] >> sh) & 3u) - ((hm[l + 16] & bit) ? 0 : 4);
                    sum0 += q0 * static_cast<int>(xb.qs[l]);
                    sum1 += q1 * static_cast<int>(xb.qs[l + 16]);
                }
                acc = sycl::fma(d_all * xd, static_cast<float>(sc0 * sum0 + sc1 * sum1), acc);
                bit = static_cast<uint8_t>(bit << 1);
            }
            qs += 32;
        }
        return acc;
    } else if constexpr (QT == 12) { // Q4_K: 256 elems, 144 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
        const uint8_t* sc12 = blk + 4;
        const uint8_t* qs = blk + 16;
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            decode_k4_sc_mn(2 * j + 0, sc12, sc0, m0);
            decode_k4_sc_mn(2 * j + 1, sc12, sc1, m1);
            const Q81BlockRaw& xb0 = x_blk[2 * j + 0];
            const Q81BlockRaw& xb1 = x_blk[2 * j + 1];
            int s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) {
                const uint8_t b = qs[l];
                s0 += static_cast<int>(b & 0x0Fu) * static_cast<int>(xb0.qs[l]);
                s1 += static_cast<int>(b >> 4) * static_cast<int>(xb1.qs[l]);
            }
            const float xd0 = fp16_bits_to_f32_dev(xb0.d_bits);
            const float xs0 = fp16_bits_to_f32_dev(xb0.s_bits);
            const float xd1 = fp16_bits_to_f32_dev(xb1.d_bits);
            const float xs1 = fp16_bits_to_f32_dev(xb1.s_bits);
            acc = sycl::fma(d * static_cast<float>(sc0) * xd0, static_cast<float>(s0), acc);
            acc = sycl::fma(-dmin * static_cast<float>(m0), xs0, acc);
            acc = sycl::fma(d * static_cast<float>(sc1) * xd1, static_cast<float>(s1), acc);
            acc = sycl::fma(-dmin * static_cast<float>(m1), xs1, acc);
            qs += 32;
        }
        return acc;
    } else if constexpr (QT == 13) { // Q5_K: 256 elems, 176 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
        const uint8_t* sc12 = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        float acc = 0.0f;
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            decode_k4_sc_mn(2 * j + 0, sc12, sc0, m0);
            decode_k4_sc_mn(2 * j + 1, sc12, sc1, m1);
            const Q81BlockRaw& xb0 = x_blk[2 * j + 0];
            const Q81BlockRaw& xb1 = x_blk[2 * j + 1];
            int s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) {
                const uint8_t b = qs[l];
                const int q0 = static_cast<int>(b & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                const int q1 = static_cast<int>(b >> 4) + ((qh[l] & u2) ? 16 : 0);
                s0 += q0 * static_cast<int>(xb0.qs[l]);
                s1 += q1 * static_cast<int>(xb1.qs[l]);
            }
            const float xd0 = fp16_bits_to_f32_dev(xb0.d_bits);
            const float xs0 = fp16_bits_to_f32_dev(xb0.s_bits);
            const float xd1 = fp16_bits_to_f32_dev(xb1.d_bits);
            const float xs1 = fp16_bits_to_f32_dev(xb1.s_bits);
            acc = sycl::fma(d * static_cast<float>(sc0) * xd0, static_cast<float>(s0), acc);
            acc = sycl::fma(-dmin * static_cast<float>(m0), xs0, acc);
            acc = sycl::fma(d * static_cast<float>(sc1) * xd1, static_cast<float>(s1), acc);
            acc = sycl::fma(-dmin * static_cast<float>(m1), xs1, acc);
            qs += 32;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        return acc;
    } else if constexpr (QT == 14) { // Q6_K: 256 elems, 210 B
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 208));
        float acc = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int xbase = half * 4;
            int sum[4][2] = {};
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                sum[0][is] += q1 * static_cast<int>(x_blk[xbase + 0].qs[l]);
                sum[1][is] += q2 * static_cast<int>(x_blk[xbase + 1].qs[l]);
                sum[2][is] += q3 * static_cast<int>(x_blk[xbase + 2].qs[l]);
                sum[3][is] += q4 * static_cast<int>(x_blk[xbase + 3].qs[l]);
            }
            for (int g = 0; g < 4; ++g) {
                const float xd = fp16_bits_to_f32_dev(x_blk[xbase + g].d_bits);
                const int dot_g = static_cast<int>(sc[g * 2 + 0]) * sum[g][0] +
                                  static_cast<int>(sc[g * 2 + 1]) * sum[g][1];
                acc = sycl::fma(d * xd, static_cast<float>(dot_g), acc);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        return acc;
    } else if constexpr (QT == 16) { // IQ2_XXS: 256 elems, 66 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux0 = rd_u32_le_dev(qs + ib * 8);
            const uint32_t aux1 = rd_u32_le_dev(qs + ib * 8 + 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            int isum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t qidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
                const uint64_t gval = tbl.iq2xxs_grid[qidx];
                const uint8_t sgn = tbl.ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((gval >> (8 * j)) & 0xFFu);
                    const int w = (sgn & tbl.kmask_iq2xs[j]) ? -gv : gv;
                    isum += w * static_cast<int>(xb.qs[l * 8 + j]);
                }
            }
            acc = sycl::fma(db * xd, static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == 17) { // IQ2_XS: 256 elems, 74 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            int s0 = 0, s1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t q16 = rd_u16_le_dev(qs + (ib * 4 + l) * 2);
                const uint64_t gval = tbl.iq2xs_grid[q16 & 511u];
                const uint8_t sgn = tbl.ksigns_iq2xs[q16 >> 9];
                int part = 0;
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((gval >> (8 * j)) & 0xFFu);
                    const int w = (sgn & tbl.kmask_iq2xs[j]) ? -gv : gv;
                    part += w * static_cast<int>(xb.qs[l * 8 + j]);
                }
                if (l < 2) s0 += part;
                else s1 += part;
            }
            acc = sycl::fma(xd, db0 * static_cast<float>(s0) + db1 * static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == 18) { // IQ3_XXS: 256 elems, 98 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = rd_u32_le_dev(ss + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            int isum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint32_t g0 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 0]];
                const uint32_t g1 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 1]];
                for (int j = 0; j < 4; ++j) {
                    const int b0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                    const int b1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                    isum += ((sgn & tbl.kmask_iq2xs[j]) ? -b0 : b0) * static_cast<int>(xb.qs[l * 8 + j]) +
                            ((sgn & tbl.kmask_iq2xs[j + 4]) ? -b1 : b1) * static_cast<int>(xb.qs[l * 8 + j + 4]);
                }
            }
            acc = sycl::fma(db * xd, static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == 19) { // IQ1_S: 256 elems, 50 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 34;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = rd_u16_le_dev(qh + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            const float xs = fp16_bits_to_f32_dev(xb.s_bits);
            int isum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((hw >> (3 * l)) & 7u) << 8);
                const uint64_t gval = tbl.iq1s_grid[idx];
                for (int j = 0; j < 8; ++j) {
                    const int w = static_cast<int>(static_cast<int8_t>((gval >> (8 * j)) & 0xFFu));
                    isum += w * static_cast<int>(xb.qs[l * 8 + j]);
                }
            }
            acc = sycl::fma(dl, sycl::fma(xd, static_cast<float>(isum), delta * xs), acc);
        }
        return acc;
    } else if constexpr (QT == 21) { // IQ3_S: 256 elems, 110 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* sgn = blk + 74;
        const uint8_t* sc = blk + 106;
        float acc = 0.0f;
        for (int ib = 0; ib < 4; ++ib) {
            const float db[2] = {
                d * static_cast<float>(1 + 2 * (sc[ib] & 0x0Fu)),
                d * static_cast<float>(1 + 2 * (sc[ib] >> 4)),
            };
            for (int sub = 0; sub < 2; ++sub) {
                const uint8_t hb = qh[ib * 2 + sub];
                const int blk_i = ib * 2 + sub;
                const Q81BlockRaw& xb = x_blk[blk_i];
                const float xd = fp16_bits_to_f32_dev(xb.d_bits);
                int isum = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = qs[blk_i * 8 + l * 2 + 0] | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = qs[blk_i * 8 + l * 2 + 1] | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                    const uint32_t g0 = tbl.iq3s_grid[i0];
                    const uint32_t g1 = tbl.iq3s_grid[i1];
                    const uint8_t sb = sgn[blk_i * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        const int b0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                        const int b1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                        isum += ((sb & tbl.kmask_iq2xs[j]) ? -b0 : b0) * static_cast<int>(xb.qs[l * 8 + j]) +
                                ((sb & tbl.kmask_iq2xs[j + 4]) ? -b1 : b1) * static_cast<int>(xb.qs[l * 8 + j + 4]);
                    }
                }
                acc = sycl::fma(db[sub] * xd, static_cast<float>(isum), acc);
            }
        }
        return acc;
    } else if constexpr (QT == 22) { // IQ2_S: 256 elems, 82 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint8_t* qs = blk + 2;
        const uint8_t* sgn = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            int s0 = 0, s1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[ib * 4 + l] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                const uint64_t gval = tbl.iq2s_grid[idx];
                const uint8_t sb = sgn[ib * 4 + l];
                int part = 0;
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((gval >> (8 * j)) & 0xFFu);
                    part += ((sb & tbl.kmask_iq2xs[j]) ? -gv : gv) * static_cast<int>(xb.qs[l * 8 + j]);
                }
                if (l < 2) s0 += part;
                else s1 += part;
            }
            acc = sycl::fma(xd, db0 * static_cast<float>(s0) + db1 * static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == 23) { // IQ4_XS: 256 elems, 136 B
        const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
        const uint16_t sc_h = rd_u16_le_dev(blk + 2);
        const uint8_t* sc_l = blk + 4;
        const uint8_t* qs = blk + 8;
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((sc_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            const uint8_t* qp = qs + ib * 16;
            int isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = qp[j];
                isum += static_cast<int>(tbl.kvalues_iq4nl[b & 0x0Fu]) * static_cast<int>(xb.qs[j]) +
                        static_cast<int>(tbl.kvalues_iq4nl[b >> 4]) * static_cast<int>(xb.qs[j + 16]);
            }
            acc = sycl::fma(dl * xd, static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == 29) { // IQ1_M: 256 elems, 56 B
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        const uint16_t s0 = rd_u16_le_dev(blk + 48);
        const uint16_t s1 = rd_u16_le_dev(blk + 50);
        const uint16_t s2 = rd_u16_le_dev(blk + 52);
        const uint16_t s3 = rd_u16_le_dev(blk + 54);
        const uint16_t scw[4] = {s0, s1, s2, s3};
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                      ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = fp16_bits_to_f32_dev(d_bits);
        float acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sw = scw[ib >> 1];
            const int sh = 6 * (ib & 1);
            const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
            const uint8_t qh0 = qh[ib * 2 + 0];
            const uint8_t qh1 = qh[ib * 2 + 1];
            const uint32_t idx[4] = {
                static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
                static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
                static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
                static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
            };
            const float delta[4] = {
                (qh0 & 0x08u) ? -0.125f : 0.125f,
                (qh0 & 0x80u) ? -0.125f : 0.125f,
                (qh1 & 0x08u) ? -0.125f : 0.125f,
                (qh1 & 0x80u) ? -0.125f : 0.125f,
            };
            const Q81BlockRaw& xb = x_blk[ib];
            const float xd = fp16_bits_to_f32_dev(xb.d_bits);
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? dl0 : dl1;
                const uint64_t gval = tbl.iq1s_grid[idx[l]];
                int isum = 0;
                int xsum = 0;
                for (int j = 0; j < 8; ++j) {
                    const int xj = static_cast<int>(xb.qs[l * 8 + j]);
                    const int w = static_cast<int>(static_cast<int8_t>((gval >> (8 * j)) & 0xFFu));
                    isum += w * xj;
                    xsum += xj;
                }
                acc = sycl::fma(dl * xd, static_cast<float>(isum) + delta[l] * static_cast<float>(xsum), acc);
            }
        }
        return acc;
    } else {
        return 0.0f;
    }
}

template <int QT>
constexpr int qtype_blk_elems() {
    if constexpr (QT == 2 || QT == 3 || QT == 6 || QT == 7 || QT == 8 || QT == 20 || QT == 39) return 32;
    if constexpr (QT == 40 || QT == 42) return 64;
    return 256;
}

template <int QT>
constexpr int qtype_blk_bytes() {
    if constexpr (QT == 2 || QT == 20 || QT == 42) return 18;
    if constexpr (QT == 3) return 20;
    if constexpr (QT == 6) return 22;
    if constexpr (QT == 7) return 24;
    if constexpr (QT == 8) return 34;
    if constexpr (QT == 39) return 17;
    if constexpr (QT == 40) return 36;
    if constexpr (QT == 10) return 84;
    if constexpr (QT == 11 || QT == 21) return 110;
    if constexpr (QT == 12) return 144;
    if constexpr (QT == 13) return 176;
    if constexpr (QT == 14) return 210;
    if constexpr (QT == 16) return 66;
    if constexpr (QT == 17) return 74;
    if constexpr (QT == 18) return 98;
    if constexpr (QT == 19) return 50;
    if constexpr (QT == 22) return 82;
    if constexpr (QT == 23) return 136;
    if constexpr (QT == 29) return 56;
    return 0;
}

template <int QT, int kRowsPerWg, int kTokTile> class KGemvQ81;

template <int QT, int kTokTile>
void launch_gemv_q81_typed(sycl::queue& q, const void* W, const Q81BlockRaw* X_q8_1,
                           float* Y_f32, int K, int N, int T, const SyclIqTables& tbl) {
    constexpr int kBlkE = qtype_blk_elems<QT>();
    constexpr int kBlkB = qtype_blk_bytes<QT>();
    constexpr int kQ8PerBlk = kBlkE >> 5;
    constexpr int kWarps = 8; // 8 rows per WG, 1 SG32 per row -> zero SLM, high occupancy, 0 B spill!
    constexpr int kWg = kWarps * 32;
    const int nb = K / kBlkE;
    const int nb32 = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * static_cast<size_t>(kBlkB);
    const auto* w_u8 = static_cast<const uint8_t*>(W);

    for (int t0 = 0; t0 < T; t0 += kTokTile) {
        const int tc = std::min(kTokTile, T - t0);
        const size_t n_wgs = (static_cast<size_t>(N) + kWarps - 1) / kWarps;
        q.submit([&](sycl::handler& h) {
#if GLIMMER_KQ_GRF_PROP
            constexpr int kGrf = (QT == 10 || ((QT == 11 || QT == 13) && kTokTile >= 4)) ? 256 : 128;
            auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kGrf>};
            h.parallel_for<KGemvQ81<QT, kWarps, kTokTile>>(sycl::nd_range<1>(n_wgs * kWg, kWg), props,
#else
            h.parallel_for<KGemvQ81<QT, kWarps, kTokTile>>(sycl::nd_range<1>(n_wgs * kWg, kWg),
#endif
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    auto sg = it.get_sub_group();
                    const int wg = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int row = wg * kWarps + warp;
                    if (row >= N) return;

                    const uint8_t* w_row = w_u8 + static_cast<size_t>(row) * row_bytes;
                    float acc[kTokTile];
#pragma unroll
                    for (int t = 0; t < kTokTile; ++t) acc[t] = 0.0f;

                    for (int b = lane; b < nb; b += 32) {
                        const uint8_t* blk = w_row + static_cast<size_t>(b) * kBlkB;
                        const int xb_off = b * kQ8PerBlk;
#pragma unroll
                        for (int t = 0; t < kTokTile; ++t) {
                            if (t < tc) {
                                const Q81BlockRaw* xb = X_q8_1 + static_cast<size_t>(t0 + t) * nb32 + xb_off;
                                acc[t] += dot_block_q81<QT>(blk, xb, tbl);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < kTokTile; ++t) {
                        if (t < tc) {
                            const float sum = sg32_sum(sg, acc[t]);
                            if (lane == 0) {
                                Y_f32[static_cast<size_t>(t0 + t) * static_cast<size_t>(N) + row] = sum;
                            }
                        }
                    }
                });
        });
    }
}

template <int QT>
bool dispatch_gemv_q81_qt(sycl::queue& q, const void* W, const Q81BlockRaw* X_q8_1,
                          float* Y_f32, int K, int N, int T, const SyclIqTables& tbl) {
    constexpr int kBlkE = qtype_blk_elems<QT>();
    if ((K % kBlkE) != 0) return false;
    if (T == 1) {
        launch_gemv_q81_typed<QT, 1>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
    } else if (T <= 4) {
        launch_gemv_q81_typed<QT, 4>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
    } else {
        launch_gemv_q81_typed<QT, 8>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
    }
    return true;
}

// ============================================================================
// Tiled Dequantization to BF16 / FP16 (ALL 25 GGUF Formats!)
// ============================================================================

template <bool TO_BF16>
inline uint16_t f32_to_u16(float v) {
    if constexpr (TO_BF16) return f32_to_bf16_bits_dev(v);
    else return f32_to_fp16_bits_dev(v);
}

template <int QT, bool TO_BF16>
inline void deq_one_blk_to_u16(const uint8_t* blk, uint16_t* out, const SyclIqTables& tbl) {
        if constexpr (QT == 2) { // Q4_0
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                out[j]      = f32_to_u16<TO_BF16>(static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d);
                out[j + 16] = f32_to_u16<TO_BF16>(static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d);
            }
        } else if constexpr (QT == 3) { // Q4_1
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const float m = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
            const uint8_t* qs = blk + 4;
            for (int j = 0; j < 16; ++j) {
                out[j]      = f32_to_u16<TO_BF16>(static_cast<float>(qs[j] & 0x0Fu) * d + m);
                out[j + 16] = f32_to_u16<TO_BF16>(static_cast<float>(qs[j] >> 4) * d + m);
            }
        } else if constexpr (QT == 6) { // Q5_0
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint32_t qh = rd_u32_le_dev(blk + 2);
            const uint8_t* qs = blk + 6;
            for (int j = 0; j < 16; ++j) {
                const uint32_t h0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t h1 = (qh >> (j + 12)) & 0x10u;
                out[j]      = f32_to_u16<TO_BF16>(static_cast<float>(static_cast<int>((qs[j] & 0x0Fu) | h0) - 16) * d);
                out[j + 16] = f32_to_u16<TO_BF16>(static_cast<float>(static_cast<int>((qs[j] >> 4) | h1) - 16) * d);
            }
        } else if constexpr (QT == 7) { // Q5_1
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const float m = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
            const uint32_t qh = rd_u32_le_dev(blk + 4);
            const uint8_t* qs = blk + 8;
            for (int j = 0; j < 16; ++j) {
                const uint32_t h0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t h1 = (qh >> (j + 12)) & 0x10u;
                out[j]      = f32_to_u16<TO_BF16>(static_cast<float>((qs[j] & 0x0Fu) | h0) * d + m);
                out[j + 16] = f32_to_u16<TO_BF16>(static_cast<float>((qs[j] >> 4) | h1) * d + m);
            }
        } else if constexpr (QT == 8) { // Q8_0
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) out[j] = f32_to_u16<TO_BF16>(static_cast<float>(qs[j]) * d);
        } else if constexpr (QT == 20) { // IQ4_NL
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                out[j]      = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_iq4nl[qs[j] & 0x0Fu]));
                out[j + 16] = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_iq4nl[qs[j] >> 4]));
            }
        } else if constexpr (QT == 39) { // MXFP4
            const float d = e8m0_to_f32_half_dev(blk[0]);
            const uint8_t* qs = blk + 1;
            for (int j = 0; j < 16; ++j) {
                out[j]      = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_fp4[qs[j] & 0x0Fu]));
                out[j + 16] = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_fp4[qs[j] >> 4]));
            }
        } else if constexpr (QT == 40) { // NVFP4
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 4;
            for (int s = 0; s < 4; ++s) {
                const float d = ue4m3_to_f32_half_dev(sc[s]);
                const uint8_t* qsub = qs + s * 8;
                uint16_t* o = out + s * 16;
                for (int j = 0; j < 8; ++j) {
                    o[j]     = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_fp4[qsub[j] & 0x0Fu]));
                    o[j + 8] = f32_to_u16<TO_BF16>(d * static_cast<float>(tbl.kvalues_fp4[qsub[j] >> 4]));
                }
            }
        } else if constexpr (QT == 42) { // Q2_0
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 64; ++j) {
                const int qv = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
                out[j] = f32_to_u16<TO_BF16>(static_cast<float>(qv - 1) * d);
            }
        } else if constexpr (QT == 10) { // Q2_K
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 80));
            const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 82));
            uint16_t* y = out;
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8_t s0 = sc[is++];
                    const float d0 = d * static_cast<float>(s0 & 0x0Fu);
                    const float m0 = dmin * static_cast<float>(s0 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = f32_to_u16<TO_BF16>(d0 * static_cast<float>((qs[l] >> sh) & 3u) - m0);
                    const uint8_t s1 = sc[is++];
                    const float d1 = d * static_cast<float>(s1 & 0x0Fu);
                    const float m1 = dmin * static_cast<float>(s1 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = f32_to_u16<TO_BF16>(d1 * static_cast<float>((qs[l + 16] >> sh) & 3u) - m1);
                }
                qs += 32;
            }
        } else if constexpr (QT == 11) { // Q3_K
            const uint8_t* hm = blk;
            const uint8_t* qs = blk + 32;
            uint32_t sc_w[4] = { rd_u32_le_dev(blk + 96), rd_u32_le_dev(blk + 100), rd_u32_le_dev(blk + 104), 0u };
            const uint32_t hi = sc_w[2];
            constexpr uint32_t kM1 = 0x03030303u, kM2 = 0x0F0F0F0Fu;
            sc_w[2] = ((sc_w[0] >> 4) & kM2) | (((hi >> 4) & kM1) << 4);
            sc_w[3] = ((sc_w[1] >> 4) & kM2) | (((hi >> 6) & kM1) << 4);
            sc_w[0] = (sc_w[0] & kM2) | (((hi >> 0) & kM1) << 4);
            sc_w[1] = (sc_w[1] & kM2) | (((hi >> 2) & kM1) << 4);
            const float d_all = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 108));
            auto get_sc = [&](int idx) -> int {
                return static_cast<int>((sc_w[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu) - 32;
            };
            uint16_t* y = out;
            int is = 0;
            uint8_t bit = 1u;
            for (int half = 0; half < 2; ++half) {
                for (int sh = 0; sh < 8; sh += 2) {
                    const float dl0 = d_all * static_cast<float>(get_sc(is++));
                    for (int l = 0; l < 16; ++l) {
                        const int qv = static_cast<int>((qs[l] >> sh) & 3u) - ((hm[l] & bit) ? 0 : 4);
                        *y++ = f32_to_u16<TO_BF16>(dl0 * static_cast<float>(qv));
                    }
                    const float dl1 = d_all * static_cast<float>(get_sc(is++));
                    for (int l = 0; l < 16; ++l) {
                        const int qv = static_cast<int>((qs[l + 16] >> sh) & 3u) - ((hm[l + 16] & bit) ? 0 : 4);
                        *y++ = f32_to_u16<TO_BF16>(dl1 * static_cast<float>(qv));
                    }
                    bit = static_cast<uint8_t>(bit << 1);
                }
                qs += 32;
            }
        } else if constexpr (QT == 12) { // Q4_K
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qs = blk + 16;
            uint16_t* y = out;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                decode_k4_sc_mn(2 * j + 0, sc12, sc0, m0);
                decode_k4_sc_mn(2 * j + 1, sc12, sc1, m1);
                const float d0 = d * static_cast<float>(sc0), mn0 = dmin * static_cast<float>(m0);
                const float d1 = d * static_cast<float>(sc1), mn1 = dmin * static_cast<float>(m1);
                for (int l = 0; l < 32; ++l) y[l]      = f32_to_u16<TO_BF16>(d0 * static_cast<float>(qs[l] & 0x0Fu) - mn0);
                for (int l = 0; l < 32; ++l) y[l + 32] = f32_to_u16<TO_BF16>(d1 * static_cast<float>(qs[l] >> 4) - mn1);
                qs += 32;
                y += 64;
            }
        } else if constexpr (QT == 13) { // Q5_K
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const float dmin = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            uint16_t* y = out;
            uint8_t u1 = 1u, u2 = 2u;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                decode_k4_sc_mn(2 * j + 0, sc12, sc0, m0);
                decode_k4_sc_mn(2 * j + 1, sc12, sc1, m1);
                const float d0 = d * static_cast<float>(sc0), mn0 = dmin * static_cast<float>(m0);
                const float d1 = d * static_cast<float>(sc1), mn1 = dmin * static_cast<float>(m1);
                for (int l = 0; l < 32; ++l) {
                    y[l]      = f32_to_u16<TO_BF16>(d0 * static_cast<float>((qs[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - mn0);
                    y[l + 32] = f32_to_u16<TO_BF16>(d1 * static_cast<float>((qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mn1);
                }
                qs += 32;
                y += 64;
                u1 = static_cast<uint8_t>(u1 << 2);
                u2 = static_cast<uint8_t>(u2 << 2);
            }
        } else if constexpr (QT == 14) { // Q6_K
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 208));
            uint16_t* y = out;
            for (int half = 0; half < 2; ++half) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l >> 4;
                    const int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0]  = f32_to_u16<TO_BF16>(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
                    y[l + 32] = f32_to_u16<TO_BF16>(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
                    y[l + 64] = f32_to_u16<TO_BF16>(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
                    y[l + 96] = f32_to_u16<TO_BF16>(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
                }
                ql += 64;
                qh += 32;
                sc += 8;
                y += 128;
            }
        } else if constexpr (QT == 16) { // IQ2_XXS
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux0 = rd_u32_le_dev(qs + ib * 8);
                const uint32_t aux1 = rd_u32_le_dev(qs + ib * 8 + 4);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gval = tbl.iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t sgn = tbl.ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((gval >> (8 * j)) & 0xFFu);
                        y[j] = f32_to_u16<TO_BF16>(db * ((sgn & tbl.kmask_iq2xs[j]) ? -gv : gv));
                    }
                    y += 8;
                }
            }
        } else if constexpr (QT == 17) { // IQ2_XS
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* sc = blk + 66;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {
                    d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f,
                    d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = rd_u16_le_dev(qs + (ib * 4 + l) * 2);
                    const uint64_t gval = tbl.iq2xs_grid[q16 & 511u];
                    const uint8_t sgn = tbl.ksigns_iq2xs[q16 >> 9];
                    const float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((gval >> (8 * j)) & 0xFFu);
                        y[j] = f32_to_u16<TO_BF16>(dl * ((sgn & tbl.kmask_iq2xs[j]) ? -gv : gv));
                    }
                    y += 8;
                }
            }
        } else if constexpr (QT == 18) { // IQ3_XXS
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* ss = blk + 66;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = rd_u32_le_dev(ss + ib * 4);
                const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sgn = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 0]];
                    const uint32_t g1 = tbl.iq3xxs_grid[qs[ib * 8 + l * 2 + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const float b0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                        const float b1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                        y[j]     = f32_to_u16<TO_BF16>(db * ((sgn & tbl.kmask_iq2xs[j]) ? -b0 : b0));
                        y[j + 4] = f32_to_u16<TO_BF16>(db * ((sgn & tbl.kmask_iq2xs[j + 4]) ? -b1 : b1));
                    }
                    y += 8;
                }
            }
        } else if constexpr (QT == 19) { // IQ1_S
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t hw = rd_u16_le_dev(qh + ib * 2);
                const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
                const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((hw >> (3 * l)) & 7u) << 8);
                    const uint64_t gval = tbl.iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>(static_cast<int8_t>((gval >> (8 * j)) & 0xFFu));
                        y[j] = f32_to_u16<TO_BF16>(dl * (gv + delta));
                    }
                    y += 8;
                }
            }
        } else if constexpr (QT == 21) { // IQ3_S
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sgn = blk + 74;
            const uint8_t* sc = blk + 106;
            uint16_t* y = out;
            for (int ib = 0; ib < 4; ++ib) {
                const float db[2] = {
                    d * static_cast<float>(1 + 2 * (sc[ib] & 0x0Fu)),
                    d * static_cast<float>(1 + 2 * (sc[ib] >> 4)),
                };
                for (int sub = 0; sub < 2; ++sub) {
                    const uint8_t hb = qh[ib * 2 + sub];
                    const int blk_i = ib * 2 + sub;
                    const float dl = db[sub];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i0 = qs[blk_i * 8 + l * 2 + 0] | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                        const uint32_t i1 = qs[blk_i * 8 + l * 2 + 1] | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                        const uint32_t g0 = tbl.iq3s_grid[i0];
                        const uint32_t g1 = tbl.iq3s_grid[i1];
                        const uint8_t sb = sgn[blk_i * 4 + l];
                        for (int j = 0; j < 4; ++j) {
                            const float b0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                            const float b1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            y[j]     = f32_to_u16<TO_BF16>(dl * ((sb & tbl.kmask_iq2xs[j]) ? -b0 : b0));
                            y[j + 4] = f32_to_u16<TO_BF16>(dl * ((sb & tbl.kmask_iq2xs[j + 4]) ? -b1 : b1));
                        }
                        y += 8;
                    }
                }
            }
        } else if constexpr (QT == 22) { // IQ2_S
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* sgn = blk + 34;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {
                    d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f,
                    d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = qs[ib * 4 + l] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                    const uint64_t gval = tbl.iq2s_grid[idx];
                    const uint8_t sb = sgn[ib * 4 + l];
                    const float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>((gval >> (8 * j)) & 0xFFu);
                        y[j] = f32_to_u16<TO_BF16>(dl * ((sb & tbl.kmask_iq2xs[j]) ? -gv : gv));
                    }
                    y += 8;
                }
            }
        } else if constexpr (QT == 23) { // IQ4_XS
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const uint16_t sc_h = rd_u16_le_dev(blk + 2);
            const uint8_t* sc_l = blk + 4;
            const uint8_t* qs = blk + 8;
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = static_cast<int>(((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                                (((sc_h >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t* qp = qs + ib * 16;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = f32_to_u16<TO_BF16>(dl * static_cast<float>(tbl.kvalues_iq4nl[qp[j] & 0x0Fu]));
                    y[j + 16] = f32_to_u16<TO_BF16>(dl * static_cast<float>(tbl.kvalues_iq4nl[qp[j] >> 4]));
                }
                y += 32;
            }
        } else if constexpr (QT == 29) { // IQ1_M
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint16_t s0 = rd_u16_le_dev(blk + 48);
            const uint16_t s1 = rd_u16_le_dev(blk + 50);
            const uint16_t s2 = rd_u16_le_dev(blk + 52);
            const uint16_t s3 = rd_u16_le_dev(blk + 54);
            const uint16_t scw[4] = {s0, s1, s2, s3};
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                          ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = fp16_bits_to_f32_dev(d_bits);
            uint16_t* y = out;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = scw[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
                const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
                const uint8_t qh0 = qh[ib * 2 + 0];
                const uint8_t qh1 = qh[ib * 2 + 1];
                const uint32_t idx[4] = {
                    static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
                    static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
                };
                const float delta[4] = {
                    (qh0 & 0x08u) ? -0.125f : 0.125f,
                    (qh0 & 0x80u) ? -0.125f : 0.125f,
                    (qh1 & 0x08u) ? -0.125f : 0.125f,
                    (qh1 & 0x80u) ? -0.125f : 0.125f,
                };
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? dl0 : dl1;
                    const uint64_t gval = tbl.iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = static_cast<float>(static_cast<int8_t>((gval >> (8 * j)) & 0xFFu));
                        y[j] = f32_to_u16<TO_BF16>(dl * (gv + delta[l]));
                    }
                    y += 8;
                }
            }
        }
}

template <int QT, bool TO_BF16> class KDeqTile;
template <int QT> class KDeqTileSoa16;

template <int QT, bool TO_BF16>
void launch_deq_tile_quant(sycl::queue& q, const void* W, uint16_t* dst,
                           int row0, int tile_n, int K, const SyclIqTables& tbl) {
    constexpr int kBlkE = qtype_blk_elems<QT>();
    constexpr int kBlkB = qtype_blk_bytes<QT>();
    const int nb_row = K / kBlkE;
    const size_t total_blks = static_cast<size_t>(tile_n) * static_cast<size_t>(nb_row);
    const size_t row_bytes = static_cast<size_t>(nb_row) * static_cast<size_t>(kBlkB);
    const auto* w_u8 = static_cast<const uint8_t*>(W) + static_cast<size_t>(row0) * row_bytes;
    constexpr size_t kWg = (kBlkE == 256) ? 32 : 128;
    const size_t n_wgs = (total_blks + kWg - 1) / kWg;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> s_out(kWg * static_cast<size_t>(kBlkE), h);
        h.parallel_for<KDeqTile<QT, TO_BF16>>(sycl::nd_range<1>(n_wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
            const size_t wg = it.get_group(0);
            const size_t lid = it.get_local_id(0);
            const size_t blk0 = wg * kWg;
            const size_t gidx = blk0 + lid;
            uint16_t* slm_base = s_out.template get_multi_ptr<sycl::access::decorated::no>().get();
            if (gidx < total_blks) {
                const size_t r = gidx / static_cast<size_t>(nb_row);
                const size_t b = gidx % static_cast<size_t>(nb_row);
                const uint8_t* blk = w_u8 + r * row_bytes + b * static_cast<size_t>(kBlkB);
                uint16_t* out = slm_base + lid * static_cast<size_t>(kBlkE);
                deq_one_blk_to_u16<QT, TO_BF16>(blk, out, tbl);
            }
            it.barrier(sycl::access::fence_space::local_space);
            const size_t n_valid = (blk0 + kWg <= total_blks) ? kWg : (total_blks - blk0);
            const size_t n_u32 = n_valid * (static_cast<size_t>(kBlkE) >> 1);
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst + blk0 * static_cast<size_t>(kBlkE));
            const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(slm_base);
            for (size_t i = lid; i < n_u32; i += kWg) {
                dst_u32[i] = src_u32[i];
            }
        });
    });
}

// Coalesced SOA-16 -> row-major BF16 tile dequantizer (for T > 64 prefill on repacked weights, 0 B spill!).
template <int QT>
void launch_deq_tile_soa16_typed(sycl::queue& q, const void* W_soa16, uint16_t* dst_bf16,
                                 int row0, int tile_n, int K, const SyclIqTables& tbl) {
    constexpr int kBlkE = qtype_blk_elems<QT>();
    constexpr int kBlkB = qtype_blk_bytes<QT>();
    constexpr int kSubPerSb = 256 / kBlkE;
    constexpr uint32_t kSbBytes = static_cast<uint32_t>(kSubPerSb * kBlkB);
    constexpr uint32_t kRawStride = (kSbBytes + 3u) & ~3u;
    constexpr int kMode =
        (QT == 8) ? 3 :
        (QT == 42) ? 4 :
        (QT == 11 || QT == 14) ? 2 :
        (QT == 16 || QT == 17 || QT == 18 || QT == 19 || QT == 21 || QT == 22) ? 1 : 0;

    const int nsb = K / 256;
    const int t0 = row0 / 16;
    const int n_tiles = tile_n / 16;
    const size_t total_jobs = static_cast<size_t>(n_tiles) * static_cast<size_t>(nsb);
    const size_t tile_sb_bytes = 16u * static_cast<size_t>(kSbBytes);
    const auto* w_base = static_cast<const uint8_t*>(W_soa16) +
                         static_cast<size_t>(t0) * static_cast<size_t>(nsb) * tile_sb_bytes;
    constexpr size_t kJobsPerWg = 4u; // 64 threads/WG = 2 full SG32 waves on Xe2!
    const size_t n_wgs = (total_jobs + kJobsPerWg - 1u) / kJobsPerWg;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> s_raw(kJobsPerWg * 16u * kRawStride, h);
        sycl::local_accessor<uint16_t, 1> s_out(kJobsPerWg * 16u * 256u, h);
#if GLIMMER_KQ_GRF_PROP
        constexpr int kDeqGrf = (QT == 12 || QT == 23) ? 256 : 128;
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kDeqGrf>};
        h.parallel_for<KDeqTileSoa16<QT>>(sycl::nd_range<1>(n_wgs * (kJobsPerWg * 16u), kJobsPerWg * 16u), props,
#else
        h.parallel_for<KDeqTileSoa16<QT>>(sycl::nd_range<1>(n_wgs * (kJobsPerWg * 16u), kJobsPerWg * 16u),
#endif
            [=](sycl::nd_item<1> it) {
                const size_t lid = it.get_local_id(0);
                const size_t jsub = lid >> 4; // 0..3
                const int r = static_cast<int>(lid & 15u);
                const size_t job = it.get_group(0) * kJobsPerWg + jsub;
                uint8_t* raw_base = s_raw.template get_multi_ptr<sycl::access::decorated::no>().get() +
                                    jsub * (16u * kRawStride);
                uint16_t* out_base = s_out.template get_multi_ptr<sycl::access::decorated::no>().get() +
                                     jsub * (16u * 256u);
                if (job < total_jobs) {
                    const uint8_t* stile = w_base + job * tile_sb_bytes;
                    uint8_t* my_raw = raw_base + static_cast<size_t>(r) * kRawStride;

                if constexpr (kMode == 0) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(stile);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(my_raw);
                    constexpr uint32_t nw = kSbBytes >> 2;
                    for (uint32_t w = 0; w < nw; ++w) d32[w] = s32[w * 16u + static_cast<uint32_t>(r)];
                } else if constexpr (kMode == 1) {
                    const uint16_t d = reinterpret_cast<const uint16_t*>(stile)[r];
                    my_raw[0] = static_cast<uint8_t>(d & 0xFFu);
                    my_raw[1] = static_cast<uint8_t>(d >> 8);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(stile + 32u);
                    constexpr uint32_t nw = (kSbBytes - 2u) >> 2;
                    for (uint32_t w = 0; w < nw; ++w) {
                        const uint32_t v = s32[w * 16u + static_cast<uint32_t>(r)];
                        my_raw[2u + w * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
                        my_raw[2u + w * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                        my_raw[2u + w * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                        my_raw[2u + w * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
                    }
                } else if constexpr (kMode == 2) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(stile + 32u);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(my_raw);
                    constexpr uint32_t nw = (kSbBytes - 2u) >> 2;
                    for (uint32_t w = 0; w < nw; ++w) d32[w] = s32[w * 16u + static_cast<uint32_t>(r)];
                    const uint16_t d = reinterpret_cast<const uint16_t*>(stile)[r];
                    my_raw[kSbBytes - 2u] = static_cast<uint8_t>(d & 0xFFu);
                    my_raw[kSbBytes - 1u] = static_cast<uint8_t>(d >> 8);
                } else if constexpr (kMode == 3) {
                    for (uint32_t sub = 0; sub < 8u; ++sub) {
                        const uint8_t* sp = stile + sub * 544u;
                        uint8_t* dp = my_raw + sub * 34u;
                        const uint16_t d = reinterpret_cast<const uint16_t*>(sp)[r];
                        dp[0] = static_cast<uint8_t>(d & 0xFFu);
                        dp[1] = static_cast<uint8_t>(d >> 8);
                        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sp + 32u);
                        for (uint32_t w = 0; w < 8u; ++w) {
                            const uint32_t v = s32[w * 16u + static_cast<uint32_t>(r)];
                            dp[2u + w * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
                            dp[2u + w * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                            dp[2u + w * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                            dp[2u + w * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
                        }
                    }
                } else { // kMode == 4 (Q2_0)
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const uint8_t* sp = stile + b * 288u;
                        uint8_t* dp = my_raw + b * 18u;
                        const uint16_t d = reinterpret_cast<const uint16_t*>(sp)[r];
                        dp[0] = static_cast<uint8_t>(d & 0xFFu);
                        dp[1] = static_cast<uint8_t>(d >> 8);
                        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sp + 32u);
                        for (uint32_t w = 0; w < 4u; ++w) {
                            const uint32_t v = s32[w * 16u + static_cast<uint32_t>(r)];
                            dp[2u + w * 4u + 0u] = static_cast<uint8_t>(v & 0xFFu);
                            dp[2u + w * 4u + 1u] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                            dp[2u + w * 4u + 2u] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                            dp[2u + w * 4u + 3u] = static_cast<uint8_t>((v >> 24) & 0xFFu);
                        }
                    }
                }

                    uint16_t* my_out = out_base + static_cast<size_t>(r) * 256u;
                    for (int sub = 0; sub < kSubPerSb; ++sub) {
                        deq_one_blk_to_u16<QT, true>(my_raw + sub * kBlkB, my_out + sub * kBlkE, tbl);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (job < total_jobs) {
                    const size_t t = job / static_cast<size_t>(nsb);
                    const size_t sb = job % static_cast<size_t>(nsb);
                    // Coalesced 64-bit stores: 16 threads write 64 u64s (512B) per row across all 16 rows.
                    for (int rr = 0; rr < 16; ++rr) {
                        uint64_t* dst_u64 = reinterpret_cast<uint64_t*>(
                            dst_bf16 + (t * 16u + static_cast<size_t>(rr)) * static_cast<size_t>(K) + sb * 256u);
                        const uint64_t* src_u64 = reinterpret_cast<const uint64_t*>(out_base + static_cast<size_t>(rr) * 256u);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            dst_u64[j * 16 + r] = src_u64[j * 16 + r];
                        }
                    }
                }
            });
    });
}

template <bool TO_BF16> class KDeqTileFloat;

template <bool TO_BF16>
bool launch_deq_tile_impl(sycl::queue& q, int qtype, const void* W, uint16_t* dst,
                          int row0, int tile_n, int K, const SyclIqTables& tbl) {
    if (tile_n <= 0 || K <= 0) return true;
    const size_t n_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(K);
    if (qtype == 0) { // F32
        const float* src = static_cast<const float*>(W) + static_cast<size_t>(row0) * static_cast<size_t>(K);
        constexpr size_t kWg = 256;
        const size_t gs = ((n_elems + kWg - 1) / kWg) * kWg;
        q.parallel_for<KDeqTileFloat<TO_BF16>>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < n_elems) dst[i] = f32_to_u16<TO_BF16>(src[i]);
        });
        return true;
    }
    if (qtype == 1) { // F16
        const uint16_t* src = static_cast<const uint16_t*>(W) + static_cast<size_t>(row0) * static_cast<size_t>(K);
        if constexpr (!TO_BF16) {
            q.memcpy(dst, src, n_elems * sizeof(uint16_t));
        } else {
            constexpr size_t kWg = 256;
            const size_t gs = ((n_elems + kWg - 1) / kWg) * kWg;
            q.parallel_for<KDeqTile<1, true>>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i < n_elems) dst[i] = f32_to_bf16_bits_dev(fp16_bits_to_f32_dev(src[i]));
            });
        }
        return true;
    }
    if (qtype == 30) { // BF16
        const uint16_t* src = static_cast<const uint16_t*>(W) + static_cast<size_t>(row0) * static_cast<size_t>(K);
        if constexpr (TO_BF16) {
            q.memcpy(dst, src, n_elems * sizeof(uint16_t));
        } else {
            constexpr size_t kWg = 256;
            const size_t gs = ((n_elems + kWg - 1) / kWg) * kWg;
            q.parallel_for<KDeqTile<30, false>>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i < n_elems) dst[i] = f32_to_fp16_bits_dev(bf16_bits_to_f32_dev(src[i]));
            });
        }
        return true;
    }

    switch (qtype) {
        case 2:  if (K % 32) return false; launch_deq_tile_quant<2, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 3:  if (K % 32) return false; launch_deq_tile_quant<3, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 6:  if (K % 32) return false; launch_deq_tile_quant<6, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 7:  if (K % 32) return false; launch_deq_tile_quant<7, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 8:  if (K % 32) return false; launch_deq_tile_quant<8, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 10: if (K % 256) return false; launch_deq_tile_quant<10, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 11: if (K % 256) return false; launch_deq_tile_quant<11, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 12: if (K % 256) return false; launch_deq_tile_quant<12, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 13: if (K % 256) return false; launch_deq_tile_quant<13, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 14: if (K % 256) return false; launch_deq_tile_quant<14, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 16: if (K % 256) return false; launch_deq_tile_quant<16, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 17: if (K % 256) return false; launch_deq_tile_quant<17, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 18: if (K % 256) return false; launch_deq_tile_quant<18, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 19: if (K % 256) return false; launch_deq_tile_quant<19, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 20: if (K % 32) return false; launch_deq_tile_quant<20, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 21: if (K % 256) return false; launch_deq_tile_quant<21, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 22: if (K % 256) return false; launch_deq_tile_quant<22, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 23: if (K % 256) return false; launch_deq_tile_quant<23, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 29: if (K % 256) return false; launch_deq_tile_quant<29, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 39: if (K % 32) return false; launch_deq_tile_quant<39, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 40: if (K % 64) return false; launch_deq_tile_quant<40, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        case 42: if (K % 64) return false; launch_deq_tile_quant<42, TO_BF16>(q, W, dst, row0, tile_n, K, tbl); return true;
        default: return false;
    }
}

// Fused homogeneous SwiGLU GEMV (T=1): reads X_q8_1 once for both gate & up and emits SiLU(g)*u directly!
template <int QT> class KFusedSwigluHom;

template <int QT>
bool launch_fused_swiglu_hom(sycl::queue& q, const void* W_gate, const void* W_up,
                             const Q81BlockRaw* X_q8_1, float* Y_f32,
                             int K, int N, int T, const SyclIqTables& tbl) {
    constexpr int kBlkE = qtype_blk_elems<QT>();
    constexpr int kBlkB = qtype_blk_bytes<QT>();
    if ((K % kBlkE) != 0 || T != 1) return false;
    constexpr int kQ8PerBlk = kBlkE >> 5;
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    const int nb = K / kBlkE;
    const size_t row_bytes = static_cast<size_t>(nb) * static_cast<size_t>(kBlkB);
    const auto* wg_u8 = static_cast<const uint8_t*>(W_gate);
    const auto* wu_u8 = static_cast<const uint8_t*>(W_up);
    const size_t n_wgs = (static_cast<size_t>(N) + kWarps - 1) / kWarps;

    q.submit([&](sycl::handler& h) {
#if GLIMMER_KQ_GRF_PROP
        constexpr int kGrf = (QT == 10 || QT == 11 || QT == 14 || QT == 42) ? 256 : 128;
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kGrf>};
        h.parallel_for<KFusedSwigluHom<QT>>(sycl::nd_range<1>(n_wgs * kWg, kWg), props,
#else
        h.parallel_for<KFusedSwigluHom<QT>>(sycl::nd_range<1>(n_wgs * kWg, kWg),
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0)) * kWarps + (static_cast<int>(it.get_local_id(0)) >> 5);
                const int lane = static_cast<int>(it.get_local_id(0)) & 31;
                if (row >= N) return;
                const uint8_t* gr = wg_u8 + static_cast<size_t>(row) * row_bytes;
                const uint8_t* ur = wu_u8 + static_cast<size_t>(row) * row_bytes;
                float ag = 0.0f, au = 0.0f;
                for (int b = lane; b < nb; b += 32) {
                    const Q81BlockRaw* xb = X_q8_1 + b * kQ8PerBlk;
                    ag += dot_block_q81<QT>(gr + static_cast<size_t>(b) * kBlkB, xb, tbl);
                    au += dot_block_q81<QT>(ur + static_cast<size_t>(b) * kBlkB, xb, tbl);
                }
                ag = sg32_sum(sg, ag);
                au = sg32_sum(sg, au);
                if (lane == 0) {
                    Y_f32[row] = (ag / (1.0f + sycl::exp(-ag))) * au;
                }
            });
    });
    return true;
}

} // namespace

bool launch_gemv_q8_1(sycl::queue& q, int qtype, const void* W, const Q81BlockRaw* X_q8_1,
                      float* Y_f32, int K, int N, int T, const SyclIqTables& tbl) {
    if (T <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
    switch (qtype) {
        case 2:  return dispatch_gemv_q81_qt<2>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 3:  return dispatch_gemv_q81_qt<3>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 6:  return dispatch_gemv_q81_qt<6>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 7:  return dispatch_gemv_q81_qt<7>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 8:  return dispatch_gemv_q81_qt<8>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 10: return dispatch_gemv_q81_qt<10>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 11: return dispatch_gemv_q81_qt<11>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 12: return dispatch_gemv_q81_qt<12>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 13: return dispatch_gemv_q81_qt<13>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 14: return dispatch_gemv_q81_qt<14>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 16: return dispatch_gemv_q81_qt<16>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 17: return dispatch_gemv_q81_qt<17>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 18: return dispatch_gemv_q81_qt<18>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 19: return dispatch_gemv_q81_qt<19>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 20: return dispatch_gemv_q81_qt<20>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 21: return dispatch_gemv_q81_qt<21>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 22: return dispatch_gemv_q81_qt<22>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 23: return dispatch_gemv_q81_qt<23>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 29: return dispatch_gemv_q81_qt<29>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 39: return dispatch_gemv_q81_qt<39>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 40: return dispatch_gemv_q81_qt<40>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        case 42: return dispatch_gemv_q81_qt<42>(q, W, X_q8_1, Y_f32, K, N, T, tbl);
        default: return false;
    }
}

bool launch_gemv_ffn_swiglu_q8_1(sycl::queue& q,
                                 int qt_gate, const void* W_gate,
                                 int qt_up, const void* W_up,
                                 const Q81BlockRaw* X_q8_1,
                                 float* Y_f32, Q81BlockRaw* Y_q8_out,
                                 int K, int N, int T, const SyclIqTables& tbl) {
    if (T != 1 || qt_gate != qt_up || Y_f32 == nullptr) return false;
    bool ok = false;
    switch (qt_gate) {
        case 10: ok = launch_fused_swiglu_hom<10>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 11: ok = launch_fused_swiglu_hom<11>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 12: ok = launch_fused_swiglu_hom<12>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 13: ok = launch_fused_swiglu_hom<13>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 14: ok = launch_fused_swiglu_hom<14>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 16: ok = launch_fused_swiglu_hom<16>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 17: ok = launch_fused_swiglu_hom<17>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 18: ok = launch_fused_swiglu_hom<18>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 19: ok = launch_fused_swiglu_hom<19>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 21: ok = launch_fused_swiglu_hom<21>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 22: ok = launch_fused_swiglu_hom<22>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 23: ok = launch_fused_swiglu_hom<23>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 29: ok = launch_fused_swiglu_hom<29>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        case 42: ok = launch_fused_swiglu_hom<42>(q, W_gate, W_up, X_q8_1, Y_f32, K, N, T, tbl); break;
        default: ok = false; break;
    }
    if (ok && Y_q8_out != nullptr && (N & 31) == 0) {
        launch_quantize_q8_1(q, Y_f32, Y_q8_out, N);
    }
    return ok;
}

bool launch_dequant_tile_bf16(sycl::queue& q, int qtype, const void* W, uint16_t* dst_bf16,
                              int row0, int tile_n, int K, const SyclIqTables& tbl) {
    return launch_deq_tile_impl<true>(q, qtype, W, dst_bf16, row0, tile_n, K, tbl);
}

bool launch_dequant_tile_bf16_soa16(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_bf16,
                                    int row0, int tile_n, int K, const SyclIqTables& tbl) {
    if (tile_n <= 0 || K <= 0) return true;
    if ((row0 & 15) != 0 || (tile_n & 15) != 0 || (K & 255) != 0) return false;
    // Fast Xe2 ESIMD vectorized BF16 dequant path (covers all 8 standard hot + all 6 Fast-IQ formats!)
    if (launch_esimd_dequant_tile_bf16_soa16(q, qtype, W_soa16, dst_bf16, row0, tile_n, K, tbl)) {
        return true;
    }
    switch (qtype) {
        case 8:  launch_deq_tile_soa16_typed<8>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 10: launch_deq_tile_soa16_typed<10>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 11: launch_deq_tile_soa16_typed<11>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 12: launch_deq_tile_soa16_typed<12>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 13: launch_deq_tile_soa16_typed<13>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 14: launch_deq_tile_soa16_typed<14>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 16: launch_deq_tile_soa16_typed<16>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 17: launch_deq_tile_soa16_typed<17>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 18: launch_deq_tile_soa16_typed<18>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 19: launch_deq_tile_soa16_typed<19>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 21: launch_deq_tile_soa16_typed<21>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 22: launch_deq_tile_soa16_typed<22>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 23: launch_deq_tile_soa16_typed<23>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 29: launch_deq_tile_soa16_typed<29>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        case 42: launch_deq_tile_soa16_typed<42>(q, W_soa16, dst_bf16, row0, tile_n, K, tbl); return true;
        default: return false;
    }
}

bool launch_dequant_tile_f16(sycl::queue& q, int qtype, const void* W, uint16_t* dst_f16,
                             int row0, int tile_n, int K, const SyclIqTables& tbl) {
    return launch_deq_tile_impl<false>(q, qtype, W, dst_f16, row0, tile_n, K, tbl);
}

} // namespace strata::glimmer::sycl_kernels
