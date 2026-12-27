// SPDX-License-Identifier: MIT
// sy_gguf_portable.h - Cleanroom portable SYCL (REQD_SG32) kernels for ALL Hy4.1-Flash GGUF types:
//   F32(0), F16(1), Q8_0(8), Q3_K(11), Q4_K(12), Q6_K(14), IQ2_XXS(16), IQ3_XXS(18), BF16(30).
// Provides:
//   * Full fallback on older Intel Arc (Alchemist acm_g10 A770/A750, Core Ultra iGPUs, spir64 JIT).
//   * Unified linear_gguf_auto() dispatching to Wave-2/Wave-3 Xe2 GRF128 ESIMD XMX DPAS on bmg-g31/bmg-g21
//     and portable SYCL SG32 on older Intel GPUs seamlessly in the same binary!
//   * GGUF embedding row gather (4-stream embed_hc_gguf + 1-stream embed_rows_gguf).
//   * GGUF MLA kv_b split / absorb / vup helpers for Q8_0 / BF16 / F16.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "sy_common.h"
#include "sy_gguf_tables.hpp"
#include "sy_xe2_esimd.hpp"

namespace hy4s {
namespace gguf_kern {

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

// Compute dot product of ONE GGUF weight row `row` (K elements, format FMT) with activation vector `x` (half or float).
// Called by 32 lanes of a subgroup; returns per-lane partial sum (caller reduces via sg_sum).
template <int FMT, class ActT>
inline float dot_row_sg32_lane(const uint8_t* row, int K, const ActT* x, int lane,
                               const uint64_t* iq2_grid, const uint32_t* iq3_grid) {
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
            const uint64_t g = iq2_grid[idx];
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
            const uint32_t g0 = iq3_grid[blk[2 + 8 * s + 2 * l]];
            const uint32_t g1 = iq3_grid[blk[2 + 8 * s + 2 * l + 1]];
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
    }
    return acc;
}

template <int FMT, int MT, class ActT>
inline void k_linear_gguf_sg32(const uint8_t* W, int N, int K, const ActT* X, float* Y, int M,
                               const uint64_t* iq2_grid, const uint32_t* iq3_grid) {
    const size_t rb = gguf_row_bytes(FMT, K);
    // The indexer's FP32 head projection has only 16 outputs. Spread
    // independent prefill tiles over the grid and keep the SG32 dot order.
    const int tiles = FMT == FMT_GGUF_F32 && N <= 32 && M > MT && dev_caps().is_bmg ? (M + MT - 1) / MT : 1;
    Q().parallel_for(NR(size_t((N + 7) / 8) * tiles, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int wave = static_cast<int>(it.get_local_id(0)) >> 5;
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        const int group = static_cast<int>(it.get_group(0));
        const int row = group / tiles * 8 + wave;
        if (row >= N) return;
        const uint8_t* rp = W + static_cast<size_t>(row) * rb;
        for (int m0 = group % tiles * MT; m0 < M; m0 += tiles * MT) {
            float acc[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = (m0 + i < M) ? dot_row_sg32_lane<FMT>(rp, K, X + static_cast<size_t>(m0 + i) * K, lane, iq2_grid, iq3_grid) : 0.0f;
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
    const uint8_t* W = static_cast<const uint8_t*>(Wv);
    const GgufDevTables& dt = gguf_dev_tables(Q());
    const uint64_t* g2 = dt.iq2xxs_raw;
    const uint32_t* g3 = dt.iq3xxs_raw;
    switch (fmt) {
#define HY4S_GLIN_FAST(F) \
    case F: \
        if (M <= 8) k_linear_gguf_sg32<F, 8>(W, N, K, X, Y, M, g2, g3); \
        else        k_linear_gguf_sg32<F, 16>(W, N, K, X, Y, M, g2, g3); \
        break
#define HY4S_GLIN_TIGHT(F) \
    case F: \
        k_linear_gguf_sg32<F, 4>(W, N, K, X, Y, M, g2, g3); \
        break
        HY4S_GLIN_FAST(FMT_GGUF_F32);
        HY4S_GLIN_FAST(FMT_GGUF_F16);
        HY4S_GLIN_FAST(FMT_GGUF_BF16);
        HY4S_GLIN_FAST(FMT_GGUF_Q8_0);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q3_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q4_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_Q6_K);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ2_XXS);
        HY4S_GLIN_TIGHT(FMT_GGUF_IQ3_XXS);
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

// GGUF embedding lookup: token_embd.weight [V][3072] (Q8_0, BF16, F16, F32) -> 4-stream x[T][4][3072] or 1-stream out[T][3072].
inline void embed_gguf_impl(int fmt, const uint8_t* W, const int32_t* ids, float* out, int T, int n_streams) {
    const size_t rb = gguf_row_bytes(fmt, HID);
    Q().parallel_for(NR(T, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int t = static_cast<int>(it.get_group(0));
        const int id = ids[t];
        const uint8_t* row = W + static_cast<size_t>(id >= 0 ? id : 0) * rb;
        for (int d = static_cast<int>(it.get_local_id(0)); d < HID; d += 256) {
            float v = 0.0f;
            if (fmt == FMT_GGUF_Q8_0) {
                const uint8_t* blk = row + static_cast<size_t>(d >> 5) * 34;
                v = h2f_bits(ld16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (d & 31)]));
            } else if (fmt == FMT_GGUF_BF16) {
                v = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row)[d]);
            } else if (fmt == FMT_GGUF_F16) {
                v = static_cast<float>(reinterpret_cast<const half*>(row)[d]);
            } else if (fmt == FMT_GGUF_F32) {
                v = reinterpret_cast<const float*>(row)[d];
            }
            for (int h = 0; h < n_streams; ++h) {
                out[(static_cast<size_t>(t) * n_streams + h) * HID + d] = v;
            }
        }
    });
}

inline void embed_hc_gguf(int fmt, const void* W, const int32_t* ids, float* x, int T) {
    embed_gguf_impl(fmt, static_cast<const uint8_t*>(W), ids, x, T, NHC);
}

inline void embed_rows_gguf(int fmt, const void* W, const int32_t* ids, float* out, int T) {
    embed_gguf_impl(fmt, static_cast<const uint8_t*>(W), ids, out, T, 1);
}

// Portable GGUF dequantization of separate attn_k_b [NH][192][512] and attn_v_b [NH][256][512] into FP16 scratch wk_b / wv_b
// (works on BOTH Xe2 and Alchemist for prefill MLA XMX!).
// Note GGUF shapes:
//   blk.{L}.attn_k_b.weight: [192, 512, NH] -> GGUF dim0=192, dim1=512, dim2=NH -> row r = (h*512 + c), col = k_nope in [0..191]!
//   Wait: verify GGUF layout! In GGUF [ne0=192, ne1=512, ne2=NH] (for attn_k_b) means 512*NH rows of length 192 (transposed vs wk_b [NH][192][512])!
//   And blk.{L}.attn_v_b.weight: [ne0=512, ne1=256, ne2=NH] means 256*NH rows of length 512 (exact match to wv_b [NH][256][512])!
inline void dequant_gguf_kb_to_fp16(int fmt, const void* W_kb_v, half* wk_b /*[NH][192][512]*/, int NH) {
    const uint8_t* W_kb = static_cast<const uint8_t*>(W_kb_v);
    // Source W_kb has shape [NH][512][192] (rows of 192 elements), destination wk_b has shape [NH][192][512].
    const size_t rb = gguf_row_bytes(fmt, 192);
    Q().parallel_for(NR(static_cast<size_t>(NH) * 512, 192), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int h = r / 512;
        const int c = r % 512;
        const int n = static_cast<int>(it.get_local_id(0));  // 0..191
        const uint8_t* row = W_kb + static_cast<size_t>(r) * rb;
        float v = 0.0f;
        if (fmt == FMT_GGUF_Q8_0) {
            const uint8_t* blk = row + static_cast<size_t>(n >> 5) * 34;
            v = h2f_bits(ld16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (n & 31)]));
        } else if (fmt == FMT_GGUF_BF16) {
            v = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row)[n]);
        } else if (fmt == FMT_GGUF_F16) {
            v = static_cast<float>(reinterpret_cast<const half*>(row)[n]);
        } else if (fmt == FMT_GGUF_F32) {
            v = reinterpret_cast<const float*>(row)[n];
        }
        wk_b[(static_cast<size_t>(h) * 192 + n) * 512 + c] = static_cast<half>(v);
    });
}

inline void dequant_gguf_vb_to_fp16(int fmt, const void* W_vb_v, half* wv_b /*[NH][256][512]*/, int NH) {
    const uint8_t* W_vb = static_cast<const uint8_t*>(W_vb_v);
    // Source W_vb has shape [NH][256][512] (rows of 512 elements), exact match to wv_b [NH][256][512].
    const size_t rb = gguf_row_bytes(fmt, 512);
    Q().parallel_for(NR(static_cast<size_t>(NH) * 256, 256), [=](sycl::nd_item<1> it) {
        const int r = static_cast<int>(it.get_group(0));
        const uint8_t* row = W_vb + static_cast<size_t>(r) * rb;
        half* dst = wv_b + static_cast<size_t>(r) * 512;
        for (int c = static_cast<int>(it.get_local_id(0)); c < 512; c += 256) {
            float v = 0.0f;
            if (fmt == FMT_GGUF_Q8_0) {
                const uint8_t* blk = row + static_cast<size_t>(c >> 5) * 34;
                v = h2f_bits(ld16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (c & 31)]));
            } else if (fmt == FMT_GGUF_BF16) {
                v = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row)[c]);
            } else if (fmt == FMT_GGUF_F16) {
                v = static_cast<float>(reinterpret_cast<const half*>(row)[c]);
            } else if (fmt == FMT_GGUF_F32) {
                v = reinterpret_cast<const float*>(row)[c];
            }
            dst[c] = static_cast<half>(v);
        }
    });
}

// Portable GPU MoE evaluator for raw GGUF VRAM-resident experts on older Intel Arc (Alchemist acm_g10 / spir64).
// Evaluates `npairs` (token, expert) pairs with Hy4.1 clamped SwiGLU (gate <= clamp, up in [-clamp, +clamp]).
struct PortableMoePair {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    int32_t tok;
    float weight;
};

template <int GU_FMT, int DN_FMT>
inline void launch_portable_moe_t(const PortableMoePair* d_pairs, int npairs,
                                  const float* d_z, float* d_hmid, float* d_zout,
                                  int M, int D, int F, float clamp_lim,
                                  const uint64_t* g2, const uint32_t* g3) {
    const size_t rb_gu = gguf_row_bytes(GU_FMT, D);
    const size_t rb_dn = gguf_row_bytes(DN_FMT, F);
    // Phase 1: Gate + Up + Clamped SwiGLU -> d_hmid[npairs][F]
    Q().parallel_for(NR(static_cast<size_t>(npairs) * ((F + 7) / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int blocks_per_pair = (F + 7) / 8;
        const int gid = static_cast<int>(it.get_group(0));
        const int p = gid / blocks_per_pair;
        const int row = (gid % blocks_per_pair) * 8 + (static_cast<int>(it.get_local_id(0)) >> 5);
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;
        if (p >= npairs || row >= F) return;
        const PortableMoePair pr = d_pairs[p];
        const float* x = d_z + static_cast<size_t>(pr.tok) * D;
        const float gv = sg_sum(it, dot_row_sg32_lane<GU_FMT>(pr.gate + static_cast<size_t>(row) * rb_gu, D, x, lane, g2, g3));
        const float uv = sg_sum(it, dot_row_sg32_lane<GU_FMT>(pr.up + static_cast<size_t>(row) * rb_gu, D, x, lane, g2, g3));
        if (lane == 0) {
            float g = gv, u = uv;
            if (clamp_lim > 0.0f) {
                g = sycl::fmin(g, clamp_lim);
                u = sycl::fmin(sycl::fmax(u, -clamp_lim), clamp_lim);
            }
            d_hmid[static_cast<size_t>(p) * F + row] = (g / (1.0f + sycl::native::exp(-g))) * u;
        }
    });
    // Phase 2: Down + weighted sum into d_zout[M][D] (ascending pair order -> deterministic)
    Q().parallel_for(NR(static_cast<size_t>(M) * ((D + 7) / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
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
            const float dv = sg_sum(it, dot_row_sg32_lane<DN_FMT>(pr.down + static_cast<size_t>(row) * rb_dn, F, d_hmid + static_cast<size_t>(p) * F, lane, g2, g3));
            if (lane == 0) sum += dv * pr.weight;
        }
        if (lane == 0) d_zout[static_cast<size_t>(tok) * D + row] = sum;
    });
}

inline bool moe_gguf_portable(int gu_fmt, int dn_fmt,
                              const PortableMoePair* d_pairs, int npairs,
                              const float* d_z, float* d_hmid, float* d_zout,
                              int M, int D, int F, float clamp_lim = 10.0f) {
    if (npairs <= 0 || M <= 0) return false;
    const GgufDevTables& dt = gguf_dev_tables(Q());
    auto disp_dn = [&](auto gu_tag) -> bool {
        constexpr int G = decltype(gu_tag)::value;
        switch (dn_fmt) {
            case FMT_GGUF_Q4_K:    launch_portable_moe_t<G, FMT_GGUF_Q4_K>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_Q6_K:    launch_portable_moe_t<G, FMT_GGUF_Q6_K>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_Q3_K:    launch_portable_moe_t<G, FMT_GGUF_Q3_K>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_IQ3_XXS: launch_portable_moe_t<G, FMT_GGUF_IQ3_XXS>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_IQ2_XXS: launch_portable_moe_t<G, FMT_GGUF_IQ2_XXS>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_Q8_0:    launch_portable_moe_t<G, FMT_GGUF_Q8_0>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            case FMT_GGUF_BF16:    launch_portable_moe_t<G, FMT_GGUF_BF16>(d_pairs, npairs, d_z, d_hmid, d_zout, M, D, F, clamp_lim, dt.iq2xxs_raw, dt.iq3xxs_raw); return true;
            default: return false;
        }
    };
    switch (gu_fmt) {
        case FMT_GGUF_Q4_K:    return disp_dn(std::integral_constant<int, FMT_GGUF_Q4_K>{});
        case FMT_GGUF_Q3_K:    return disp_dn(std::integral_constant<int, FMT_GGUF_Q3_K>{});
        case FMT_GGUF_IQ2_XXS: return disp_dn(std::integral_constant<int, FMT_GGUF_IQ2_XXS>{});
        case FMT_GGUF_IQ3_XXS: return disp_dn(std::integral_constant<int, FMT_GGUF_IQ3_XXS>{});
        case FMT_GGUF_Q8_0:    return disp_dn(std::integral_constant<int, FMT_GGUF_Q8_0>{});
        case FMT_GGUF_BF16:    return disp_dn(std::integral_constant<int, FMT_GGUF_BF16>{});
        default: return false;
    }
}

}  // namespace gguf_kern
}  // namespace hy4s
