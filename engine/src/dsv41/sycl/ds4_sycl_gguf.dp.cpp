// engine/src/dsv41/sycl/ds4_sycl_gguf.dp.cpp
// 100% Cleanroom Intel Arc SYCL implementation of:
//   - strata::ds4::gguf::* (ds4_gguf.cuh): BF16, Q8_0, MXFP4 dense & MoE kernels + activation quantizers
//   - strata::ds4::gguf::iq::* (ds4_iq.cuh): Q1_0, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL, Q2_K..Q6_K
// Tuned for Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 32 GiB / bmg-g21 B580) + portable spir64.

#include "ds4_sycl_rt.hpp"
#include "ds4_sycl_q10_esimd.hpp"
#include "ds4_sycl_w2_esimd.hpp"
#include "ds4_sycl_w3_esimd.hpp"
#include "ds4_sycl_w4_esimd.hpp"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_GG_GRF_PROP 1
#else
#define DS4_GG_GRF_PROP 0
#endif
// Q5_K sub-block dot (the trunk's GEMVs at decode) with 16-byte loads and dp4a; 0 = the byte loop (same results).
#ifndef DS4_SYCL_Q5K_VEC
#define DS4_SYCL_Q5K_VEC 1
#endif
// Q8_0 GEMV (launch_q8_mv) with 4-byte-aligned weight loads (shifted into place) and dp4a; 0 = the byte loop (same results).
#ifndef DS4_SYCL_Q8_VEC
#define DS4_SYCL_Q8_VEC 1
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace strata::ds4::gguf {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256
constexpr int kMaxEnt = 16;
constexpr int kMaxQK = 16384;

std::atomic<int> g_errors{0};

inline float bf16_f(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f_bf16(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float f16_f(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline uint16_t f_f16(float f) { return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f)); }
inline uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }
inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline float h2f(const uint8_t* p) { return f16_f(rd16(p)); }
inline float e8m0_half(uint32_t e) {
    return sycl::bit_cast<float>((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23));
}
// Register-resident FP4 & IQ4_NL nibble decoders (zero global memory LUT loads!)
inline int fp4_nib(uint32_t nib) {
    // {0, 1, 2, 3, 4, 6, 8, 12} with sign bit 3 -> {0, -1, -2, -3, -4, -6, -8, -12}
    const int mag = static_cast<int>((0x0C08060403020100ull >> ((nib & 7u) * 8u)) & 0xFFu);
    return (nib & 8u) ? -mag : mag;
}
inline int iq4nl_nib(uint32_t nib) {
    // {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}
    const uint64_t w = (nib < 8u) ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull;
    return static_cast<int>(static_cast<int8_t>((w >> ((nib & 7u) * 8u)) & 0xFFu));
}
inline float sg_sum(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float sg_max(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}
inline float swiglu_c(float gv, float uv, float lim) {
    if (lim > 0.0f) {
        gv = sycl::fmin(gv, lim);
        uv = sycl::clamp(uv, -lim, lim);
    }
    return (gv / (1.0f + sycl::exp(-gv))) * uv;
}

inline int q3k_sc(const uint8_t* sc, int is) {
    const int lo = (is < 8) ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
inline void q4k_sc(const uint8_t* q, int j, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
inline uint16_t iq1m_d_bits(const uint8_t* b) {
    const uint32_t s0 = rd16(b + 48), s1 = rd16(b + 50), s2 = rd16(b + 52), s3 = rd16(b + 54);
    return static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
}

template <int T> constexpr int kBlockVals = (T == kTypeMXFP4 || T == iq::kIQ4_NL) ? 32 : (T == iq::kQ1_0) ? 128 : 256;
template <int T> constexpr int kSBPerBlk = kBlockVals<T> / 32;
template <int T> constexpr int kBlkBytes =
    (T == kTypeMXFP4)   ? 17  :
    (T == iq::kQ1_0)    ? 18  :
    (T == iq::kIQ4_NL)  ? 18  :
    (T == iq::kIQ1_S)   ? 50  :
    (T == iq::kIQ1_M)   ? 56  :
    (T == iq::kIQ2_XXS) ? 66  :
    (T == iq::kIQ2_XS)  ? 74  :
    (T == iq::kIQ2_S)   ? 82  :
    (T == iq::kQ2_K)    ? 84  :
    (T == iq::kIQ3_XXS) ? 98  :
    (T == iq::kIQ3_S)   ? 110 :
    (T == iq::kQ3_K)    ? 110 :
    (T == iq::kIQ4_XS)  ? 136 :
    (T == iq::kQ4_K)    ? 144 :
    (T == iq::kQ5_K)    ? 176 :
    (T == iq::kQ6_K)    ? 210 : 0;

template <int T>
inline size_t row_bytes_t(int k) {
    return static_cast<size_t>(k / kBlockVals<T>) * static_cast<size_t>(kBlkBytes<T>);
}

// Unified exact 32-element sub-block decoder:
// Produces w[0..31] as int8 codes + scales (val[j] = d * (j<16 ? s0 : s1) * q[j] - (j<16 ? m0 : m1)).
// Works uniformly for Q1_0, MXFP4, all IQ1/2/3/4, and all Q2_K..Q6_K!
struct DecSub {
    int8_t q[32];
    float d, m0, m1;
    int s0, s1;
};

template <int T>
inline void decode_sub32(const uint8_t* row, int kb, const sycl_rt::Ds4IqTables& tbl, DecSub& s) {
    const uint8_t* b = row + static_cast<size_t>(kb / kSBPerBlk<T>) * kBlkBytes<T>;
    const int ib = kb & (kSBPerBlk<T> - 1);
    s.m0 = 0.0f;
    s.m1 = 0.0f;

    if constexpr (T == iq::kQ1_0) {
        const uint32_t m32 = rd32(b + 2 + 4 * ib);
#pragma unroll
        for (int j = 0; j < 32; ++j) s.q[j] = ((m32 >> j) & 1u) ? int8_t(1) : int8_t(-1);
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
    } else if constexpr (T == kTypeMXFP4) {
        const uint8_t* qs = b + 1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = qs[j];
            s.q[j]      = tbl.kvalues_fp4[bv & 0x0Fu];
            s.q[j + 16] = tbl.kvalues_fp4[bv >> 4];
        }
        s.s0 = s.s1 = 1;
        s.d = e8m0_half(b[0]);
    } else if constexpr (T == iq::kIQ4_NL) {
        const uint8_t* qs = b + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = qs[j];
            s.q[j]      = tbl.kvalues_iq4nl[bv & 0x0Fu];
            s.q[j + 16] = tbl.kvalues_iq4nl[bv >> 4];
        }
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
    } else if constexpr (T == iq::kIQ1_S) {
        const uint8_t* qs = b + 2;
        const uint32_t qh = rd16(b + 34 + 2 * ib);
        const int delta = (qh & 0x8000u) ? -1 : 1;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) | (((qh >> (3 * l)) & 7u) << 8);
            const uint64_t g = tbl.iq1s_grid[idx];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFull));
                s.q[l * 8 + j] = static_cast<int8_t>(8 * gv + delta);
            }
        }
        s.s0 = s.s1 = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == iq::kIQ1_M) {
        const uint8_t* qs = b + 4 * ib;
        const uint8_t qh0 = b[32 + 2 * ib], qh1 = b[33 + 2 * ib];
        const uint32_t sc = rd16(b + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1);
        const uint32_t ii[4] = {
            static_cast<uint32_t>(qs[0]) | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
            static_cast<uint32_t>(qs[1]) | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
            static_cast<uint32_t>(qs[2]) | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
            static_cast<uint32_t>(qs[3]) | ((static_cast<uint32_t>(qh1) << 4) & 0x700u)
        };
        const int dlta[4] = {
            (qh0 & 0x08u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
            (qh1 & 0x08u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1
        };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = tbl.iq1s_grid[ii[l]];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFull));
                s.q[l * 8 + j] = static_cast<int8_t>(8 * gv + dlta[l]);
            }
        }
        s.s0 = 2 * static_cast<int>((sc >> sh) & 7u) + 1;
        s.s1 = 2 * static_cast<int>((sc >> (sh + 3)) & 7u) + 1;
        s.d = f16_f(iq1m_d_bits(b)) * 0.125f;
    } else if constexpr (T == iq::kIQ2_XXS) {
        const uint32_t a0 = rd32(b + 2 + 8 * ib), a1 = rd32(b + 6 + 8 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = tbl.iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = tbl.ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                s.q[l * 8 + j] = static_cast<int8_t>(((sg >> j) & 1u) ? -gv : gv);
            }
        }
        s.s0 = s.s1 = 2 * static_cast<int>(a1 >> 28) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == iq::kIQ2_XS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = rd16(b + 2 + (ib * 4 + l) * 2);
            const uint64_t g = tbl.iq2xs_grid[v & 0x1FFu];
            const uint8_t sg = tbl.ksigns_iq2xs[v >> 9];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                s.q[l * 8 + j] = static_cast<int8_t>(((sg >> j) & 1u) ? -gv : gv);
            }
        }
        const uint8_t sc = b[66 + ib];
        s.s0 = 2 * static_cast<int>(sc & 15) + 1;
        s.s1 = 2 * static_cast<int>(sc >> 4) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == iq::kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint8_t h = b[66 + ib], sc = b[74 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) | (((static_cast<uint32_t>(h) >> (2 * l)) & 3u) << 8);
            const uint64_t g = tbl.iq2s_grid[idx];
            const uint8_t sg = qs[32 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                s.q[l * 8 + j] = static_cast<int8_t>(((sg >> j) & 1u) ? -gv : gv);
            }
        }
        s.s0 = 2 * static_cast<int>(sc & 15) + 1;
        s.s1 = 2 * static_cast<int>(sc >> 4) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == iq::kIQ3_XXS) {
        const uint8_t* qs = b + 2;
        const uint32_t aux = rd32(qs + 64 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = tbl.iq3xxs_grid[qs[8 * ib + 2 * l]];
            const uint32_t g1 = tbl.iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            const uint8_t sg = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 0x7Fu];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                s.q[l * 8 + j]     = static_cast<int8_t>(((sg >> j) & 1u) ? -v0 : v0);
                s.q[l * 8 + 4 + j] = static_cast<int8_t>(((sg >> (4 + j)) & 1u) ? -v1 : v1);
            }
        }
        s.s0 = s.s1 = 2 * static_cast<int>(aux >> 28) + 1;
        s.d = h2f(b) * 0.25f;
    } else if constexpr (T == iq::kIQ3_S) {
        const uint8_t* qs = b + 2;
        const uint32_t h = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(qs[8 * ib + 2 * l]) | (((h >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[8 * ib + 2 * l + 1]) | (((h >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = tbl.iq3s_grid[i0];
            const uint32_t g1 = tbl.iq3s_grid[i1];
            const uint8_t sg = b[74 + 4 * ib + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                s.q[l * 8 + j]     = static_cast<int8_t>(((sg >> j) & 1u) ? -v0 : v0);
                s.q[l * 8 + 4 + j] = static_cast<int8_t>(((sg >> (4 + j)) & 1u) ? -v1 : v1);
            }
        }
        s.s0 = s.s1 = 1 + 2 * static_cast<int>((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
        s.d = h2f(b);
    } else if constexpr (T == iq::kIQ4_XS) {
        const uint32_t sh = rd16(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (static_cast<int>((sh >> (2 * ib)) & 3u) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = qs[j];
            s.q[j]      = tbl.kvalues_iq4nl[bv & 0x0Fu];
            s.q[j + 16] = tbl.kvalues_iq4nl[bv >> 4];
        }
        s.s0 = s.s1 = ls - 32;
        s.d = h2f(b);
    } else if constexpr (T == iq::kQ4_K) {
        int sc, mn;
        q4k_sc(b + 4, ib, sc, mn);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int j = 0; j < 32; ++j) s.q[j] = static_cast<int8_t>((qs[j] >> sh) & 0x0Fu);
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        s.m0 = s.m1 = h2f(b + 2) * static_cast<float>(mn);
    } else if constexpr (T == iq::kQ5_K) {
        int sc, mn;
        q4k_sc(b + 4, ib, sc, mn);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const uint8_t* qh = b + 16;
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int j = 0; j < 32; ++j)
            s.q[j] = static_cast<int8_t>(((qs[j] >> sh) & 0x0Fu) | (((qh[j] >> ib) & 1u) << 4));
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        s.m0 = s.m1 = h2f(b + 2) * static_cast<float>(mn);
    } else if constexpr (T == iq::kQ6_K) {
        const int h = ib >> 2, quarter = ib & 3;
        const uint8_t* ql = b + 64 * h + ((quarter & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + 32 * h;
        const int sh = 4 * (quarter >> 1);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = static_cast<int>(((ql[j] >> sh) & 0x0Fu) | (((qh[j] >> (2 * quarter)) & 3u) << 4)) - 32;
            s.q[j] = static_cast<int8_t>(v);
        }
        const int8_t* scl = reinterpret_cast<const int8_t*>(b + 192) + 8 * h + 2 * quarter;
        s.s0 = scl[0];
        s.s1 = scl[1];
        s.d = h2f(b + 208);
    } else if constexpr (T == iq::kQ2_K) {
        const int n = ib >> 2, qj = ib & 3;
        const uint8_t* qs = b + 16 + 32 * n;
#pragma unroll
        for (int j = 0; j < 32; ++j) s.q[j] = static_cast<int8_t>((qs[j] >> (2 * qj)) & 3u);
        const int c0 = b[8 * n + 2 * qj], c1 = b[8 * n + 2 * qj + 1];
        const float dmin = h2f(b + 82);
        s.s0 = c0 & 15;
        s.s1 = c1 & 15;
        s.d = h2f(b + 80);
        s.m0 = dmin * static_cast<float>(c0 >> 4);
        s.m1 = dmin * static_cast<float>(c1 >> 4);
    } else if constexpr (T == iq::kQ3_K) {
        const int n = ib >> 2, qj = ib & 3;
        const uint8_t* qs = b + 32 + 32 * n;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int ql = static_cast<int>((qs[j] >> (2 * qj)) & 3u);
            const int hb = ((b[j] >> (4 * n + qj)) & 1u) ? 0 : 4;
            s.q[j] = static_cast<int8_t>(ql - hb);
        }
        s.s0 = q3k_sc(b + 96, 8 * n + 2 * qj);
        s.s1 = q3k_sc(b + 96, 8 * n + 2 * qj + 1);
        s.d = h2f(b + 108);
    }
}

template <int T>
inline float sub32_dot_q8(const DecSub& s, const int8_t* xq) {
    int lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) lo += static_cast<int>(s.q[j]) * static_cast<int>(xq[j]);
#pragma unroll
    for (int j = 16; j < 32; ++j) hi += static_cast<int>(s.q[j]) * static_cast<int>(xq[j]);
    float v = s.d * static_cast<float>(s.s0 * lo + s.s1 * hi);
    if constexpr (T == iq::kQ2_K || T == iq::kQ4_K || T == iq::kQ5_K) {
        int sl = 0, sh = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) sl += static_cast<int>(xq[j]);
#pragma unroll
        for (int j = 16; j < 32; ++j) sh += static_cast<int>(xq[j]);
        v -= (s.m0 * static_cast<float>(sl) + s.m1 * static_cast<float>(sh));
    }
    return v;
}

// Direct zero-array 32-element sub-block dot product against Q8_0 activations (zero private memory / zero GRF spill).
template <int T>
inline float direct_dot_sub32(const uint8_t* row, int kb, const sycl_rt::Ds4IqTables& tbl, const int8_t* xq) {
    const uint8_t* b = row + static_cast<size_t>(kb / kSBPerBlk<T>) * kBlkBytes<T>;
    const int ib = kb & (kSBPerBlk<T> - 1);

    if constexpr (T == iq::kQ1_0) {
        const uint32_t m32 = rd32(b + 2 + 4 * ib);
        const uint32_t* xq4 = reinterpret_cast<const uint32_t*>(xq);
        int isum = 0;
#pragma unroll 4
        for (int g = 0; g < 8; ++g) {
            const uint32_t xv = xq4[g];
            const uint32_t mb = m32 >> (g * 4);
            const int x0 = static_cast<int>(static_cast<int8_t>(xv & 0xFFu));
            const int x1 = static_cast<int>(static_cast<int8_t>((xv >> 8) & 0xFFu));
            const int x2 = static_cast<int>(static_cast<int8_t>((xv >> 16) & 0xFFu));
            const int x3 = static_cast<int>(static_cast<int8_t>((xv >> 24) & 0xFFu));
            isum += ((mb & 1u) ? x0 : -x0) + ((mb & 2u) ? x1 : -x1) +
                    ((mb & 4u) ? x2 : -x2) + ((mb & 8u) ? x3 : -x3);
        }
        return h2f(b) * static_cast<float>(isum);
    } else if constexpr (T == kTypeMXFP4) {
        const uint8_t* qs = b + 1;
        const uint32_t* x0 = reinterpret_cast<const uint32_t*>(xq);
        const uint32_t* x1 = reinterpret_cast<const uint32_t*>(xq + 16);
        int isum = 0;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t wb = rd32(qs + g * 4);
            const uint32_t a0 = x0[g];
            const uint32_t a1 = x1[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t bv = (wb >> (k * 8)) & 0xFFu;
                const int q0 = static_cast<int>(static_cast<int8_t>((a0 >> (k * 8)) & 0xFFu));
                const int q1 = static_cast<int>(static_cast<int8_t>((a1 >> (k * 8)) & 0xFFu));
                isum += fp4_nib(bv & 0x0Fu) * q0 + fp4_nib(bv >> 4) * q1;
            }
        }
        return e8m0_half(b[0]) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ4_NL) {
        const uint8_t* qs = b + 2;
        const uint32_t* x0 = reinterpret_cast<const uint32_t*>(xq);
        const uint32_t* x1 = reinterpret_cast<const uint32_t*>(xq + 16);
        int isum = 0;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t wb = rd32(qs + g * 4);
            const uint32_t a0 = x0[g];
            const uint32_t a1 = x1[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t bv = (wb >> (k * 8)) & 0xFFu;
                const int q0 = static_cast<int>(static_cast<int8_t>((a0 >> (k * 8)) & 0xFFu));
                const int q1 = static_cast<int>(static_cast<int8_t>((a1 >> (k * 8)) & 0xFFu));
                isum += iq4nl_nib(bv & 0x0Fu) * q0 + iq4nl_nib(bv >> 4) * q1;
            }
        }
        return h2f(b) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ4_XS) {
        const uint32_t sh = rd16(b + 2);
        const int ls = (((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (static_cast<int>((sh >> (2 * ib)) & 3u) << 4)) - 32;
        const uint8_t* qs = b + 8 + 16 * ib;
        const uint32_t* x0 = reinterpret_cast<const uint32_t*>(xq);
        const uint32_t* x1 = reinterpret_cast<const uint32_t*>(xq + 16);
        int isum = 0;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t wb = rd32(qs + g * 4);
            const uint32_t a0 = x0[g];
            const uint32_t a1 = x1[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t bv = (wb >> (k * 8)) & 0xFFu;
                const int q0 = static_cast<int>(static_cast<int8_t>((a0 >> (k * 8)) & 0xFFu));
                const int q1 = static_cast<int>(static_cast<int8_t>((a1 >> (k * 8)) & 0xFFu));
                isum += iq4nl_nib(bv & 0x0Fu) * q0 + iq4nl_nib(bv >> 4) * q1;
            }
        }
        return (h2f(b) * static_cast<float>(ls)) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ1_S) {
        const uint8_t* qs = b + 2;
        const uint32_t qh = rd16(b + 34 + 2 * ib);
        const int delta = (qh & 0x8000u) ? -1 : 1;
        const int sc = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
        int isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) | (((qh >> (3 * l)) & 7u) << 8);
            const uint64_t g = tbl.iq1s_grid[idx];
            const int8_t* q = xq + l * 8;
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFull));
                isum += (8 * gv + delta) * static_cast<int>(q[j]);
            }
        }
        return (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ1_M) {
        const uint8_t* qs = b + 4 * ib;
        const uint8_t qh0 = b[32 + 2 * ib], qh1 = b[33 + 2 * ib];
        const uint32_t sc = rd16(b + 48 + 2 * (ib >> 1));
        const int sh = 6 * (ib & 1);
        const int s0 = 2 * static_cast<int>((sc >> sh) & 7u) + 1;
        const int s1 = 2 * static_cast<int>((sc >> (sh + 3)) & 7u) + 1;
        int lo = 0, hi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint8_t qhb = (l < 2) ? qh0 : qh1;
            const int sub = l & 1;
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | (((static_cast<uint32_t>(qhb) >> (4 * sub)) & 7u) << 8);
            const int dlta = ((qhb >> (4 * sub + 3)) & 1u) ? -1 : 1;
            const uint64_t g = tbl.iq1s_grid[idx];
            const int8_t* q = xq + l * 8;
            int part = 0;
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFull));
                part += (8 * gv + dlta) * static_cast<int>(q[j]);
            }
            if (l < 2) lo += part; else hi += part;
        }
        return (f16_f(iq1m_d_bits(b)) * 0.125f) * static_cast<float>(s0 * lo + s1 * hi);
    } else if constexpr (T == iq::kIQ2_XXS) {
        const uint32_t a0 = rd32(b + 2 + 8 * ib), a1 = rd32(b + 6 + 8 * ib);
        const int sc = 2 * static_cast<int>(a1 >> 28) + 1;
        int isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = tbl.iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = tbl.ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
            const int8_t* q = xq + l * 8;
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                isum += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
            }
        }
        return (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ2_XS) {
        const uint8_t sc = b[66 + ib];
        const int s0 = 2 * static_cast<int>(sc & 15) + 1;
        const int s1 = 2 * static_cast<int>(sc >> 4) + 1;
        int lo = 0, hi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = rd16(b + 2 + (ib * 4 + l) * 2);
            const uint64_t g = tbl.iq2xs_grid[v & 0x1FFu];
            const uint8_t sg = tbl.ksigns_iq2xs[v >> 9];
            const int8_t* q = xq + l * 8;
            int part = 0;
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
            }
            if (l < 2) lo += part; else hi += part;
        }
        return (h2f(b) * 0.125f) * static_cast<float>(s0 * lo + s1 * hi);
    } else if constexpr (T == iq::kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint8_t h = b[66 + ib], sc = b[74 + ib];
        const int s0 = 2 * static_cast<int>(sc & 15) + 1;
        const int s1 = 2 * static_cast<int>(sc >> 4) + 1;
        int lo = 0, hi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) | (((static_cast<uint32_t>(h) >> (2 * l)) & 3u) << 8);
            const uint64_t g = tbl.iq2s_grid[idx];
            const uint8_t sg = qs[32 + 4 * ib + l];
            const int8_t* q = xq + l * 8;
            int part = 0;
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>((g >> (8 * j)) & 0xFFull);
                part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
            }
            if (l < 2) lo += part; else hi += part;
        }
        return (h2f(b) * 0.125f) * static_cast<float>(s0 * lo + s1 * hi);
    } else if constexpr (T == iq::kIQ3_XXS) {
        const uint8_t* qs = b + 2;
        const uint32_t aux = rd32(qs + 64 + 4 * ib);
        const int sc = 2 * static_cast<int>(aux >> 28) + 1;
        int isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = tbl.iq3xxs_grid[qs[8 * ib + 2 * l]];
            const uint32_t g1 = tbl.iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            const uint8_t sg = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 0x7Fu];
            const int8_t* q = xq + l * 8;
            for (int j = 0; j < 4; ++j) {
                const int v0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                isum += (((sg >> j) & 1u) ? -v0 : v0) * static_cast<int>(q[j]) +
                        (((sg >> (4 + j)) & 1u) ? -v1 : v1) * static_cast<int>(q[4 + j]);
            }
        }
        return (h2f(b) * 0.25f * static_cast<float>(sc)) * static_cast<float>(isum);
    } else if constexpr (T == iq::kIQ3_S) {
        const uint8_t* qs = b + 2;
        const uint32_t h = b[66 + ib];
        const int sc = 1 + 2 * static_cast<int>((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
        int isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = static_cast<uint32_t>(qs[8 * ib + 2 * l]) | (((h >> (2 * l)) & 1u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[8 * ib + 2 * l + 1]) | (((h >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = tbl.iq3s_grid[i0];
            const uint32_t g1 = tbl.iq3s_grid[i1];
            const uint8_t sg = b[74 + 4 * ib + l];
            const int8_t* q = xq + l * 8;
            for (int j = 0; j < 4; ++j) {
                const int v0 = static_cast<int>((g0 >> (8 * j)) & 0xFFu);
                const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu);
                isum += (((sg >> j) & 1u) ? -v0 : v0) * static_cast<int>(q[j]) +
                        (((sg >> (4 + j)) & 1u) ? -v1 : v1) * static_cast<int>(q[4 + j]);
            }
        }
        return (h2f(b) * static_cast<float>(sc)) * static_cast<float>(isum);
    } else if constexpr (T == iq::kQ4_K) {
        int sc, mn;
        q4k_sc(b + 4, ib, sc, mn);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        int isum = 0, qsum = 0;
        for (int j = 0; j < 32; ++j) {
            const int xv = static_cast<int>(xq[j]);
            isum += static_cast<int>((qs[j] >> sh) & 0x0Fu) * xv;
            qsum += xv;
        }
        return (h2f(b) * static_cast<float>(sc)) * static_cast<float>(isum) -
               (h2f(b + 2) * static_cast<float>(mn)) * static_cast<float>(qsum);
    } else if constexpr (T == iq::kQ5_K) {
        int sc, mn;
        q4k_sc(b + 4, ib, sc, mn);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const uint8_t* qh = b + 16;
        const int sh = 4 * (ib & 1);
        int isum = 0, qsum = 0;
#if DS4_SYCL_Q5K_VEC
        // 16-byte loads (a block is 176 = 11 x 16 bytes; qs, qh and the activations' sub-block start 16-aligned) and
        // dp4a on 4 values at a time: the weights are 0..31, so the integer sums are the byte loop's exactly
        const sycl::uint4* q16 = reinterpret_cast<const sycl::uint4*>(qs);
        const sycl::uint4* h16 = reinterpret_cast<const sycl::uint4*>(qh);
        const sycl::uint4* x16 = reinterpret_cast<const sycl::uint4*>(xq);
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const sycl::uint4 qv = q16[v], hv = h16[v], xv = x16[v];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w4 = ((qv[g] >> sh) & 0x0F0F0F0Fu) | (((hv[g] >> ib) & 0x01010101u) << 4);
                isum = sycl::ext::oneapi::dot_acc(static_cast<int32_t>(w4), static_cast<int32_t>(xv[g]), isum);
                qsum = sycl::ext::oneapi::dot_acc(static_cast<int32_t>(0x01010101), static_cast<int32_t>(xv[g]), qsum);
            }
        }
#else
        for (int j = 0; j < 32; ++j) {
            const int xv = static_cast<int>(xq[j]);
            const int wv = static_cast<int>(((qs[j] >> sh) & 0x0Fu) | (((qh[j] >> ib) & 1u) << 4));
            isum += wv * xv;
            qsum += xv;
        }
#endif
        return (h2f(b) * static_cast<float>(sc)) * static_cast<float>(isum) -
               (h2f(b + 2) * static_cast<float>(mn)) * static_cast<float>(qsum);
    } else if constexpr (T == iq::kQ6_K) {
        const int h = ib >> 2, quarter = ib & 3;
        const uint8_t* ql = b + 64 * h + ((quarter & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + 32 * h;
        const int sh = 4 * (quarter >> 1);
        int lo = 0, hi = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = static_cast<int>(((ql[j] >> sh) & 0x0Fu) | (((qh[j] >> (2 * quarter)) & 3u) << 4)) - 32;
            const int v1 = static_cast<int>(((ql[j + 16] >> sh) & 0x0Fu) | (((qh[j + 16] >> (2 * quarter)) & 3u) << 4)) - 32;
            lo += v0 * static_cast<int>(xq[j]);
            hi += v1 * static_cast<int>(xq[j + 16]);
        }
        const int8_t* scl = reinterpret_cast<const int8_t*>(b + 192) + 8 * h + 2 * quarter;
        return h2f(b + 208) * static_cast<float>(static_cast<int>(scl[0]) * lo + static_cast<int>(scl[1]) * hi);
    } else if constexpr (T == iq::kQ2_K) {
        const int n = ib >> 2, qj = ib & 3;
        const uint8_t* qs = b + 16 + 32 * n;
        const int c0 = b[8 * n + 2 * qj], c1 = b[8 * n + 2 * qj + 1];
        int lo = 0, hi = 0, sl = 0, sh = 0;
        for (int j = 0; j < 16; ++j) {
            const int x0 = static_cast<int>(xq[j]);
            const int x1 = static_cast<int>(xq[j + 16]);
            lo += static_cast<int>((qs[j] >> (2 * qj)) & 3u) * x0;
            hi += static_cast<int>((qs[j + 16] >> (2 * qj)) & 3u) * x1;
            sl += x0;
            sh += x1;
        }
        return h2f(b + 80) * static_cast<float>((c0 & 15) * lo + (c1 & 15) * hi) -
               h2f(b + 82) * static_cast<float>((c0 >> 4) * sl + (c1 >> 4) * sh);
    } else if constexpr (T == iq::kQ3_K) {
        const int n = ib >> 2, qj = ib & 3;
        const uint8_t* qs = b + 32 + 32 * n;
        int lo = 0, hi = 0;
        for (int j = 0; j < 16; ++j) {
            const int w0 = static_cast<int>((qs[j] >> (2 * qj)) & 3u) - (((b[j] >> (4 * n + qj)) & 1u) ? 0 : 4);
            const int w1 = static_cast<int>((qs[j + 16] >> (2 * qj)) & 3u) - (((b[j + 16] >> (4 * n + qj)) & 1u) ? 0 : 4);
            lo += w0 * static_cast<int>(xq[j]);
            hi += w1 * static_cast<int>(xq[j + 16]);
        }
        const int s0 = q3k_sc(b + 96, 8 * n + 2 * qj);
        const int s1 = q3k_sc(b + 96, 8 * n + 2 * qj + 1);
        return h2f(b + 108) * static_cast<float>(s0 * lo + s1 * hi);
    }
    return 0.0f;
}

// Per-stream scratch buffer (matches ds4_gguf.cu's Scratch)
struct Scratch {
    int8_t* xq = nullptr;
    float* xd = nullptr;
    int8_t* hq = nullptr;
    float* hd = nullptr;
    float* part = nullptr;
    int8_t* mq = nullptr;
    float* md = nullptr;
};

std::mutex g_sc_mu;
std::map<std::pair<int, cudaStream_t>, Scratch> g_scratch;

Scratch* get_scratch(cudaStream_t s) {
    const int dev = sycl_rt::device_from_stream(s);
    thread_local int tl_dev = -1;
    thread_local cudaStream_t tl_s = reinterpret_cast<cudaStream_t>(uintptr_t(1));
    thread_local Scratch* tl_sc = nullptr;
    if (tl_sc != nullptr && tl_dev == dev && tl_s == s) return tl_sc;
    std::lock_guard<std::mutex> lk(g_sc_mu);
    auto key = std::make_pair(dev, s);
    auto it = g_scratch.find(key);
    if (it != g_scratch.end()) {
        tl_dev = dev;
        tl_s = s;
        tl_sc = &it->second;
        return tl_sc;
    }
    auto& q = sycl_rt::queue_from_stream(s);
    Scratch sc{};
    const size_t x_n = static_cast<size_t>(kMaxEnt) * 8192u;
    const size_t h_n = static_cast<size_t>(kMaxEnt) * 8u * 4096u;
    const size_t p_n = 8u * 8192u;
    const size_t m_n = static_cast<size_t>(x3::kMaxMvJobs) * static_cast<size_t>(x3::kMaxMvCols) * kMaxQK;
    sc.xq = sycl::aligned_alloc_device<int8_t>(256, x_n, q);
    sc.xd = sycl::aligned_alloc_device<float>(256, x_n / 32u, q);
    sc.hq = sycl::aligned_alloc_device<int8_t>(256, h_n, q);
    sc.hd = sycl::aligned_alloc_device<float>(256, h_n / 32u, q);
    sc.part = sycl::aligned_alloc_device<float>(256, p_n, q);
    sc.mq = sycl::aligned_alloc_device<int8_t>(256, m_n, q);
    sc.md = sycl::aligned_alloc_device<float>(256, m_n / 32u, q);
    if (!sc.xq || !sc.xd || !sc.hq || !sc.hd || !sc.part || !sc.mq || !sc.md) {
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    auto res = g_scratch.emplace(key, sc);
    tl_dev = dev;
    tl_s = s;
    tl_sc = &res.first->second;
    return tl_sc;
}

// Quantize activation rows to Q8_0 (per-32)
void q8_quant_sycl(const float* x, size_t ldx, int rows, int k, int8_t* qout, float* dout, cudaStream_t s) {
    if (rows <= 0 || k <= 0) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    if (sycl_w2::w2_q8_quant_esimd(sq, sycl_rt::device_from_stream(s), x, ldx, rows, k, qout, dout)) return;
    const int nb = k / 32;
    const size_t gx = static_cast<size_t>((nb + kWarps - 1) / kWarps) * kThreads;
    sq.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int r = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int b = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
            if (b >= nb) return;
            const float v = x[static_cast<size_t>(r) * ldx + static_cast<size_t>(b) * 32 + lane];
            const float am = sg_max(sg, sycl::fabs(v));
            const float sc = am / 127.0f;
            int qv = (am > 0.0f) ? static_cast<int>(sycl::rint(v / sc)) : 0;
            qv = sycl::clamp(qv, -127, 127);
            qout[static_cast<size_t>(r) * k + static_cast<size_t>(b) * 32 + lane] = static_cast<int8_t>(qv);
            if (lane == 0) dout[static_cast<size_t>(r) * nb + b] = sc;
        });
}

// Quantize activation rows to Q8_K (per-256)
void q8k_quant_sycl(const float* x, size_t ldx, int rows, int k, int8_t* qout, float* dout, cudaStream_t s) {
    if (rows <= 0 || k <= 0) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int n256 = k / 256;
    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> s_am(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   s_at(sycl::range<1>(kWarps), cg);
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(n256) * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int r = static_cast<int>(it.get_group(0));
                const int blk = static_cast<int>(it.get_group(1));
                const int j = static_cast<int>(it.get_local_id(1));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int w = static_cast<int>(sg.get_group_linear_id());
                const size_t at = static_cast<size_t>(blk) * 256 + j;
                const float v = x[static_cast<size_t>(r) * ldx + at];
                float am = sycl::fabs(v);
                int ix = j;
                for (uint32_t o = 16u; o > 0u; o >>= 1) {
                    const float oa = sycl::permute_group_by_xor(sg, am, o);
                    const int oi = sycl::permute_group_by_xor(sg, ix, o);
                    if (oa > am || (oa == am && oi < ix)) { am = oa; ix = oi; }
                }
                if (lane == 0) { s_am[w] = am; s_at[w] = ix; }
                it.barrier(sycl::access::fence_space::local_space);
                if (j == 0) {
                    for (int i = 1; i < kWarps; ++i)
                        if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) {
                            s_am[0] = s_am[i];
                            s_at[0] = s_at[i];
                        }
                }
                it.barrier(sycl::access::fence_space::local_space);
                int8_t qv = 0;
                float dv = 0.0f;
                if (s_am[0] > 0.0f) {
                    const float mx = x[static_cast<size_t>(r) * ldx + static_cast<size_t>(blk) * 256 + s_at[0]];
                    const float iscale = -127.0f / mx;
                    const float val = iscale * v + 12582912.0f;
                    const int iv = (static_cast<int>(sycl::bit_cast<uint32_t>(val)) & 0x007FFFFF) - 0x00400000;
                    qv = static_cast<int8_t>(sycl::min(127, iv));
                    dv = 1.0f / iscale;
                }
                qout[static_cast<size_t>(r) * k + at] = qv;
                if (lane == 0) dout[static_cast<size_t>(r) * (k / 32) + at / 32] = dv;
            });
    });
}

bool iq_q8k_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ_Q8K");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void iq_act_quant_sycl(const float* x, size_t ldx, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    if (iq_q8k_enabled() && (k % 256) == 0) q8k_quant_sycl(x, ldx, rows, k, q, d, s);
    else q8_quant_sycl(x, ldx, rows, k, q, d, s);
}

// ---------------------------------------------------------------- BF16 / Q8_0 / MXFP4 MV kernels
struct BfJob {
    const void* w;
    size_t ld;
    const float* x;
    size_t xcs;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
    const int8_t* xq;
    const float* xd;
};
struct BfJobs {
    BfJob j[x3::kMaxMvJobs];
};

template <int NC>
void launch_bf16_mv(sycl::queue& q, const BfJobs& J, int nj, int max_n) {
    const size_t gx = static_cast<size_t>((max_n + kWarps - 1) / kWarps) * kThreads;
    q.submit([&](sycl::handler& cg) {
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const BfJob& b = J.j[it.get_group(0)];
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (row >= b.n) return;
                const uint16_t* w = static_cast<const uint16_t*>(b.w) + static_cast<size_t>(row) * b.ld;
                float acc[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
                for (int i = lane * 8; i < b.k; i += 256) {
                    float wf[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) wf[t] = (i + t < b.k) ? bf16_f(w[i + t]) : 0.0f;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < b.ncol) {
                            const float* xp = b.x + static_cast<size_t>(c) * b.xcs + i;
                            float a = acc[c];
#pragma unroll
                            for (int t = 0; t < 8; ++t)
                                if (i + t < b.k) a = sycl::fma(wf[t], xp[t], a);
                            acc[c] = a;
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < b.ncol) {
                        const float v = sg_sum(sg, acc[c]);
                        if (lane == 0) b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
                    }
                }
            });
    });
}

template <int NC>
void launch_q8_mv(sycl::queue& q, const BfJobs& J, int nj, int max_n) {
    const size_t gx = static_cast<size_t>((max_n + kWarps - 1) / kWarps) * kThreads;
    q.submit([&](sycl::handler& cg) {
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const BfJob& b = J.j[it.get_group(0)];
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (row >= b.n) return;
                const uint8_t* w = static_cast<const uint8_t*>(b.w) + static_cast<size_t>(row) * b.ld;
                const int nb = b.k / 32;
                float acc[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
                for (int kb = lane; kb < nb; kb += 32) {
                    const uint8_t* blk = w + static_cast<size_t>(kb) * kQ8Bytes;
                    const float dw = h2f(blk);
                    const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
#if DS4_SYCL_Q8_VEC
                    // the 32 quants start 2 bytes into a 34-byte block: 2-byte loads packed into 4-byte words, then dp4a
                    // (the integer sum is the byte loop's exactly)
                    int32_t w4[8];
                    {
                        // the 4-byte words that hold the quants, shifted into place (a 9th word only when they are not
                        // 4-aligned: never past the row's end)
                        const uintptr_t a = reinterpret_cast<uintptr_t>(wq);
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
                        const uint32_t sh = static_cast<uint32_t>(a & 3u) * 8u;
                        uint32_t v[9];
#pragma unroll
                        for (int g = 0; g < 8; ++g) v[g] = p[g];
                        v[8] = sh ? p[8] : 0u;
#pragma unroll
                        for (int g = 0; g < 8; ++g)
                            w4[g] = static_cast<int32_t>(sh ? ((v[g] >> sh) | (v[g + 1] << (32u - sh))) : v[g]);
                    }
#endif
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < b.ncol) {
                            const int8_t* xq = b.xq + static_cast<size_t>(c) * b.k + static_cast<size_t>(kb) * 32;
                            int sum = 0;
#if DS4_SYCL_Q8_VEC
                            const sycl::int4* x16 = reinterpret_cast<const sycl::int4*>(xq);
#pragma unroll
                            for (int v = 0; v < 2; ++v) {
                                const sycl::int4 xv = x16[v];
#pragma unroll
                                for (int g = 0; g < 4; ++g) sum = sycl::ext::oneapi::dot_acc(w4[4 * v + g], xv[g], sum);
                            }
#else
#pragma unroll
                            for (int j = 0; j < 32; ++j) sum += static_cast<int>(wq[j]) * static_cast<int>(xq[j]);
#endif
                            acc[c] = sycl::fma(dw * b.xd[static_cast<size_t>(c) * nb + kb], static_cast<float>(sum), acc[c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < b.ncol) {
                        const float v = sg_sum(sg, acc[c]);
                        if (lane == 0) b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
                    }
                }
            });
    });
}

template <int NC>
void launch_mx_mv(sycl::queue& q, const BfJobs& J, int nj, int max_n, const sycl_rt::Ds4IqTables& tbl) {
    const size_t gx = static_cast<size_t>((max_n + kWarps - 1) / kWarps) * kThreads;
    q.submit([&](sycl::handler& cg) {
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const BfJob& b = J.j[it.get_group(0)];
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (row >= b.n) return;
                const uint8_t* w = static_cast<const uint8_t*>(b.w) + static_cast<size_t>(row) * b.ld;
                const int nb = b.k / 32;
                for (int c0 = 0; c0 < b.ncol; c0 += NC) {
                    const int nc = sycl::min(NC, b.ncol - c0);
                    float acc[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
                    for (int kb = lane; kb < nb; kb += 32) {
                        const uint8_t* blk = w + static_cast<size_t>(kb) * kMxBytes;
                        const float d = e8m0_half(blk[0]);
                        const uint8_t* qs = blk + 1;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) {
                                const float* xp = b.x + static_cast<size_t>(c0 + c) * b.xcs + static_cast<size_t>(kb) * 32;
                                float s = 0.0f;
#pragma unroll 4
                                for (int j = 0; j < 16; ++j) {
                                    const uint8_t bv = qs[j];
                                    s = sycl::fma(static_cast<float>(fp4_nib(bv & 0x0Fu)), xp[j], s);
                                    s = sycl::fma(static_cast<float>(fp4_nib(bv >> 4)), xp[j + 16], s);
                                }
                                acc[c] = sycl::fma(d, s, acc[c]);
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const float v = sg_sum(sg, acc[c]);
                            if (lane == 0) b.y[static_cast<size_t>(c0 + c) * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------- Generic Quantized MoE Gate+Up & Down (all types!)
template <int T, int NE>
void launch_quant_gu(sycl::queue& sq, const iq::Args& a, int groups, const sycl_rt::Ds4IqTables& tbl) {
    const size_t gx = static_cast<size_t>((a.n_ff + kWarps - 1) / kWarps) * kThreads;
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nb = a.n_embd / 32;
    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<int, 1> es(sycl::range<1>(NE), cg);
        sycl::local_accessor<int, 1> xr(sycl::range<1>(NE), cg);
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const int grp = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(1));
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (a.grp_ptr == nullptr) {
                    const unsigned long long p = a.plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *a.n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(a.grp_ptr[grp]));
                    m0 = a.grp_start[grp]; m1 = a.grp_start[grp + 1];
                }
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                const uint8_t* gw = blob + a.tr[0] + static_cast<size_t>(row) * rb;
                const uint8_t* uw = blob + a.tr[1] + static_cast<size_t>(row) * rb;

                for (int mm = m0; mm < m1; mm += NE) {
                    const int ne = sycl::min(NE, m1 - mm);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < ne) {
                        const int e = (a.grp_ptr != nullptr) ? a.grp_ent[mm + tid] : (mm + tid);
                        es[tid] = e;
                        xr[tid] = (a.grp_ptr != nullptr) ? (e >> 3) : 0;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (row >= a.n_ff) continue;
                    float ag[NE], au[NE];
#pragma unroll
                    for (int i = 0; i < NE; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
                    for (int kb = lane; kb < nb; kb += 32) {
#pragma unroll 1
                        for (int i = 0; i < ne; ++i) {
                            const int xi = xr[i];
                            const int8_t* xq = a.xq + static_cast<size_t>(xi) * a.n_embd + static_cast<size_t>(kb) * 32;
                            const float dx = a.xd[static_cast<size_t>(xi) * nb + kb];
                            ag[i] = sycl::fma(dx, direct_dot_sub32<T>(gw, kb, tbl, xq), ag[i]);
                            au[i] = sycl::fma(dx, direct_dot_sub32<T>(uw, kb, tbl, xq), au[i]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        if (i < ne) {
                            const float gv = sg_sum(sg, ag[i]);
                            const float uv = sg_sum(sg, au[i]);
                            if (lane == 0) a.h[static_cast<size_t>(es[i]) * a.n_ff + row] = swiglu_c(gv, uv, a.limit);
                        }
                    }
                }
            });
    });
}

template <int T, int NE>
void launch_quant_dn(sycl::queue& sq, const iq::Args& a, int groups, const sycl_rt::Ds4IqTables& tbl) {
    const size_t gx = static_cast<size_t>((a.n_embd + kWarps - 1) / kWarps) * kThreads;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nb = a.n_ff / 32;
    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<int, 1> es(sycl::range<1>(NE), cg);
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const int grp = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(1));
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (a.grp_ptr == nullptr) {
                    const unsigned long long p = a.plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *a.n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(a.grp_ptr[grp]));
                    m0 = a.grp_start[grp]; m1 = a.grp_start[grp + 1];
                }
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                const uint8_t* dw = blob + a.tr[2] + static_cast<size_t>(row) * rb;

                for (int mm = m0; mm < m1; mm += NE) {
                    const int ne = sycl::min(NE, m1 - mm);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < ne) es[tid] = (a.grp_ptr != nullptr) ? a.grp_ent[mm + tid] : (mm + tid);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (row >= a.n_embd) continue;
                    float ad[NE];
#pragma unroll
                    for (int i = 0; i < NE; ++i) ad[i] = 0.0f;
                    for (int kb = lane; kb < nb; kb += 32) {
#pragma unroll 1
                        for (int i = 0; i < ne; ++i) {
                            const int ei = es[i];
                            const int8_t* hq = a.hq + static_cast<size_t>(ei) * a.n_ff + static_cast<size_t>(kb) * 32;
                            const float dh = a.hd[static_cast<size_t>(ei) * nb + kb];
                            ad[i] = sycl::fma(dh, direct_dot_sub32<T>(dw, kb, tbl, hq), ad[i]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        if (i < ne) {
                            const float v = sg_sum(sg, ad[i]);
                            if (lane == 0) a.part[static_cast<size_t>(es[i]) * a.n_embd + row] = v;
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------- Prompt Expert Set SLM-tiled GEMM (all types!)
// Tile: BM=32 rows, BN=64 outputs, BK=32 (one sub-block), 256 threads (16x16), each thread 2x4 outputs.
template <int T, bool GATE_UP>
void launch_quant_set(sycl::queue& sq, const iq::SetArgs& a, const sycl_rt::Ds4IqTables& tbl) {
    constexpr int BM = 32, BN = 64;
    const int out_dim = GATE_UP ? a.n_ff : a.n_embd;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int nb = K / 32;
    const int nbm = (a.max_rows + BM - 1) / BM;
    const int nbn = (out_dim + BN - 1) / BN;
    if (nbm <= 0 || nbn <= 0 || a.n_exp <= 0) return;

    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> wg(sycl::range<1>(32 * (BN + 4)), cg);
        sycl::local_accessor<float, 1> wu(sycl::range<1>((GATE_UP ? 32 : 1) * (BN + 4)), cg);
        sycl::local_accessor<float, 1> xs(sycl::range<1>(BM * 36), cg);
        sycl::local_accessor<int, 1> src_idx(sycl::range<1>(BM), cg);
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(a.n_exp), static_cast<size_t>(nbn) * 16u, static_cast<size_t>(nbm) * 16u),
                              sycl::range<3>(1, 16u, 16u)), props,
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(a.n_exp), static_cast<size_t>(nbn) * 16u, static_cast<size_t>(nbm) * 16u),
                              sycl::range<3>(1, 16u, 16u)),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const int e = static_cast<int>(it.get_group(0));
                const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
                const int nrows_e = hi - lo;
                if (nrows_e <= a.skip_le || (a.skip_ge > 0 && nrows_e >= a.skip_ge)) return;
                const int r0 = lo + static_cast<int>(it.get_group(2)) * BM;
                if (r0 >= hi) return;
                const int nr = sycl::min(BM, hi - r0);
                const int c0 = static_cast<int>(it.get_group(1)) * BN;
                const int tn = static_cast<int>(it.get_local_id(1));  // 0..15 -> 4 cols each
                const int tm = static_cast<int>(it.get_local_id(2));  // 0..15 -> 2 rows each
                const int tid = tn * 16 + tm;                         // 0..255
                const uint8_t* blob = a.wbase + static_cast<size_t>(e) * a.stride;
                const uint8_t* w0 = blob + a.tr[GATE_UP ? 0 : 2];
                const uint8_t* w1 = GATE_UP ? (blob + a.tr[1]) : nullptr;

                if (tid < BM) {
                    src_idx[tid] = (tid < nr) ? (GATE_UP ? a.idx[r0 + tid] : (r0 + tid)) : -1;
                }
                it.barrier(sycl::access::fence_space::local_space);

                float ag[2][4], au[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) { ag[i][j] = 0.0f; au[i][j] = 0.0f; }

                constexpr int STR_W = BN + 4;
                for (int kb = 0; kb < nb; ++kb) {
                    // Decode 64 weight rows (1 sub-block = 32 values each) using first 64 threads
                    if (tid < BN) {
                        const int col = c0 + tid;
                        if (col < out_dim) {
                            DecSub ds;
                            decode_sub32<T>(w0 + static_cast<size_t>(col) * rb, kb, tbl, ds);
                            const float d0 = ds.d * static_cast<float>(ds.s0);
                            const float d1 = ds.d * static_cast<float>(ds.s1);
#pragma unroll
                            for (int kk = 0; kk < 16; ++kk) wg[kk * STR_W + tid] = d0 * static_cast<float>(ds.q[kk]) - ds.m0;
#pragma unroll
                            for (int kk = 16; kk < 32; ++kk) wg[kk * STR_W + tid] = d1 * static_cast<float>(ds.q[kk]) - ds.m1;
                            if constexpr (GATE_UP) {
                                DecSub du;
                                decode_sub32<T>(w1 + static_cast<size_t>(col) * rb, kb, tbl, du);
                                const float u0 = du.d * static_cast<float>(du.s0);
                                const float u1 = du.d * static_cast<float>(du.s1);
#pragma unroll
                                for (int kk = 0; kk < 16; ++kk) wu[kk * STR_W + tid] = u0 * static_cast<float>(du.q[kk]) - du.m0;
#pragma unroll
                                for (int kk = 16; kk < 32; ++kk) wu[kk * STR_W + tid] = u1 * static_cast<float>(du.q[kk]) - du.m1;
                            }
                        } else {
#pragma unroll
                            for (int kk = 0; kk < 32; ++kk) {
                                wg[kk * STR_W + tid] = 0.0f;
                                if constexpr (GATE_UP) wu[kk * STR_W + tid] = 0.0f;
                            }
                        }
                    }
                    // Load BM x 32 = 1024 activation values using 256 threads (4 per thread)
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const int idx = tid + step * 256;
                        const int lr = idx >> 5;
                        const int kk = idx & 31;
                        const int sr = src_idx[lr];
                        float xv = 0.0f;
                        if (sr >= 0) {
                            const size_t pos = static_cast<size_t>(sr) * a.ldx + static_cast<size_t>(kb) * 32 + kk;
                            if constexpr (GATE_UP) {
                                xv = (a.xf16 != nullptr) ? f16_f(a.xf16[pos]) : a.xf[pos];
                            } else {
                                xv = f16_f(a.xh[pos]);
                            }
                        }
                        xs[lr * 36 + kk] = xv;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

#pragma unroll 4
                    for (int kk = 0; kk < 32; ++kk) {
                        const float x0 = xs[(tm * 2) * 36 + kk];
                        const float x1 = xs[(tm * 2 + 1) * 36 + kk];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float wgv = wg[kk * STR_W + tn * 4 + j];
                            ag[0][j] = sycl::fma(x0, wgv, ag[0][j]);
                            ag[1][j] = sycl::fma(x1, wgv, ag[1][j]);
                            if constexpr (GATE_UP) {
                                const float wuv = wu[kk * STR_W + tn * 4 + j];
                                au[0][j] = sycl::fma(x0, wuv, au[0][j]);
                                au[1][j] = sycl::fma(x1, wuv, au[1][j]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int lr = tm * 2 + i;
                    if (lr >= nr) continue;
                    const int gr = r0 + lr;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = c0 + tn * 4 + j;
                        if (col >= out_dim) continue;
                        if constexpr (GATE_UP) {
                            a.h[static_cast<size_t>(gr) * a.ldo + col] = f_f16(swiglu_c(ag[i][j], au[i][j], a.limit));
                        } else {
                            a.y[static_cast<size_t>(gr) * a.ldo + col] = ag[i][j];
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------- IQ MV + Dequant Rows
struct IqJobs {
    iq::MvJob j[8];
};

template <int T, int NC>
void launch_iq_mv_one(sycl::queue& q, const iq::MvJob& b, const sycl_rt::Ds4IqTables& tbl) {
    const size_t gx = static_cast<size_t>((b.n + kWarps - 1) / kWarps) * kThreads;
    q.submit([&](sycl::handler& cg) {
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<1>(gx, kThreads), props,
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<1>(gx, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(0)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (row >= b.n) return;
                const uint8_t* w = b.w + static_cast<size_t>(row) * b.ld;
                const int nb = b.k / 32;
                for (int c0 = 0; c0 < b.ncol; c0 += NC) {
                    const int nc = sycl::min(NC, b.ncol - c0);
                    float acc[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
                    for (int kb = lane; kb < nb; kb += 32) {
#pragma unroll 1
                        for (int c = 0; c < nc; ++c) {
                            const int8_t* xq = b.xq + static_cast<size_t>(c0 + c) * b.k + static_cast<size_t>(kb) * 32;
                            const float dx = b.xd[static_cast<size_t>(c0 + c) * nb + kb];
                            acc[c] = sycl::fma(dx, direct_dot_sub32<T>(w, kb, tbl, xq), acc[c]);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const float v = sg_sum(sg, acc[c]);
                            if (lane == 0) b.y[static_cast<size_t>(c0 + c) * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
                        }
                    }
                }
            });
    });
}

template <int T, int NC>
void launch_iq_mv(sycl::queue& q, const IqJobs& J, int nj, int max_n, const sycl_rt::Ds4IqTables& tbl) {
    if (nj == 1) {
        launch_iq_mv_one<T, NC>(q, J.j[0], tbl);
        return;
    }
    const size_t gx = static_cast<size_t>((max_n + kWarps - 1) / kWarps) * kThreads;
    q.submit([&](sycl::handler& cg) {
#if DS4_GG_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        cg.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nj), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const iq::MvJob& b = J.j[it.get_group(0)];
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (row >= b.n) return;
                const uint8_t* w = b.w + static_cast<size_t>(row) * b.ld;
                const int nb = b.k / 32;
                for (int c0 = 0; c0 < b.ncol; c0 += NC) {
                    const int nc = sycl::min(NC, b.ncol - c0);
                    float acc[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
                    for (int kb = lane; kb < nb; kb += 32) {
#pragma unroll 1
                        for (int c = 0; c < nc; ++c) {
                            const int8_t* xq = b.xq + static_cast<size_t>(c0 + c) * b.k + static_cast<size_t>(kb) * 32;
                            const float dx = b.xd[static_cast<size_t>(c0 + c) * nb + kb];
                            acc[c] = sycl::fma(dx, direct_dot_sub32<T>(w, kb, tbl, xq), acc[c]);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const float v = sg_sum(sg, acc[c]);
                            if (lane == 0) b.y[static_cast<size_t>(c0 + c) * b.ycs + row] = b.alpha * v + (b.bias ? b.bias[row] : 0.0f);
                        }
                    }
                }
            });
    });
}

template <int T>
void launch_dq_rows(sycl::queue& q, const uint8_t* raw, size_t ld, int k, int n, uint16_t* dst, int ldd, bool bf16,
                    const sycl_rt::Ds4IqTables& tbl) {
    if constexpr (T == iq::kQ1_0) {
        // 100% coalesced Q1_0 -> F16/BF16 dequant: 1 subgroup (32 lanes) = 1 Q1_0 block (128 elems, 4 elems/lane).
        const int nblk = k / 128;
        const size_t lanes_row = static_cast<size_t>(nblk) * 32u;
        const size_t gx = ((lanes_row + 255u) / 256u) * 256u;
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n), gx), sycl::range<2>(1, 256u)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const size_t lid = it.get_global_id(1);
                if (lid >= lanes_row) return;
                const size_t r = it.get_group(0);
                const int bk = static_cast<int>(lid >> 5);
                const int lane = static_cast<int>(lid & 31u);
                const uint8_t* b = raw + r * ld + static_cast<size_t>(bk) * 18u;
                const uint16_t d16 = rd16(b);
                const uint16_t pos = bf16 ? f_bf16(f16_f(d16)) : d16;
                const uint16_t neg = static_cast<uint16_t>(pos ^ 0x8000u);
                const uint32_t m32 = rd32(b + 2 + 4 * (lane >> 3));
                const int sh = (lane & 7) * 4;
                const uint32_t nib = (m32 >> sh) & 0xFu;
                sycl::ushort4 v;
                v.x() = (nib & 1u) ? pos : neg;
                v.y() = (nib & 2u) ? pos : neg;
                v.z() = (nib & 4u) ? pos : neg;
                v.w() = (nib & 8u) ? pos : neg;
                reinterpret_cast<sycl::ushort4*>(dst + r * static_cast<size_t>(ldd) + static_cast<size_t>(bk) * 128u)[lane] = v;
            });
        return;
    }
    // 100% coalesced 1-thread-per-element dequant (32 lanes = 1 sub-block of 32 elems -> 64 B contiguous write, zero DecSub!).
    const size_t k_u = static_cast<size_t>(k);
    const size_t gx = ((k_u + 255u) / 256u) * 256u;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n), gx), sycl::range<2>(1, 256u)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t col = it.get_global_id(1);
            if (col >= k_u) return;
            const size_t r = it.get_group(0);
            const int kb = static_cast<int>(col >> 5);
            const int j = static_cast<int>(col & 31u);
            const uint8_t* row = raw + r * ld;
            const uint8_t* b = row + static_cast<size_t>(kb / kSBPerBlk<T>) * kBlkBytes<T>;
            const int ib = kb & (kSBPerBlk<T> - 1);
            float val = 0.0f;

            if constexpr (T == kTypeMXFP4) {
                const uint8_t bv = b[1 + (j & 15)];
                val = e8m0_half(b[0]) * static_cast<float>(fp4_nib((j < 16) ? (bv & 0x0Fu) : (bv >> 4)));
            } else if constexpr (T == iq::kIQ4_NL) {
                const uint8_t bv = b[2 + (j & 15)];
                val = h2f(b) * static_cast<float>(iq4nl_nib((j < 16) ? (bv & 0x0Fu) : (bv >> 4)));
            } else if constexpr (T == iq::kIQ4_XS) {
                const uint32_t sh = rd16(b + 2);
                const int ls = (((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (static_cast<int>((sh >> (2 * ib)) & 3u) << 4)) - 32;
                const uint8_t bv = b[8 + 16 * ib + (j & 15)];
                val = (h2f(b) * static_cast<float>(ls)) * static_cast<float>(iq4nl_nib((j < 16) ? (bv & 0x0Fu) : (bv >> 4)));
            } else if constexpr (T == iq::kIQ1_S) {
                const int l = j >> 3, jj = j & 7;
                const uint32_t qh = rd16(b + 34 + 2 * ib);
                const int delta = (qh & 0x8000u) ? -1 : 1;
                const int sc = 2 * static_cast<int>((qh >> 12) & 7u) + 1;
                const uint32_t idx = static_cast<uint32_t>(b[2 + 4 * ib + l]) | (((qh >> (3 * l)) & 7u) << 8);
                const uint64_t g = tbl.iq1s_grid[idx];
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * jj)) & 0xFFull));
                val = (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(8 * gv + delta);
            } else if constexpr (T == iq::kIQ1_M) {
                const int l = j >> 3, jj = j & 7;
                const uint8_t qhb = b[32 + 2 * ib + (l >> 1)];
                const int sub = l & 1;
                const uint32_t idx = static_cast<uint32_t>(b[4 * ib + l]) | (((static_cast<uint32_t>(qhb) >> (4 * sub)) & 7u) << 8);
                const int dlta = ((qhb >> (4 * sub + 3)) & 1u) ? -1 : 1;
                const uint64_t g = tbl.iq1s_grid[idx];
                const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * jj)) & 0xFFull));
                const uint32_t scw = rd16(b + 48 + 2 * (ib >> 1));
                const int sh = 6 * (ib & 1) + ((j >= 16) ? 3 : 0);
                const int sc = 2 * static_cast<int>((scw >> sh) & 7u) + 1;
                val = (f16_f(iq1m_d_bits(b)) * 0.125f * static_cast<float>(sc)) * static_cast<float>(8 * gv + dlta);
            } else if constexpr (T == iq::kIQ2_XXS) {
                const int l = j >> 3, jj = j & 7;
                const uint32_t a0 = rd32(b + 2 + 8 * ib), a1 = rd32(b + 6 + 8 * ib);
                const uint64_t g = tbl.iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
                const uint8_t sg = tbl.ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
                const int gv = static_cast<int>((g >> (8 * jj)) & 0xFFull);
                const int qv = ((sg >> jj) & 1u) ? -gv : gv;
                const int sc = 2 * static_cast<int>(a1 >> 28) + 1;
                val = (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(qv);
            } else if constexpr (T == iq::kIQ2_XS) {
                const int l = j >> 3, jj = j & 7;
                const uint32_t v = rd16(b + 2 + (ib * 4 + l) * 2);
                const uint64_t g = tbl.iq2xs_grid[v & 0x1FFu];
                const uint8_t sg = tbl.ksigns_iq2xs[v >> 9];
                const int gv = static_cast<int>((g >> (8 * jj)) & 0xFFull);
                const int qv = ((sg >> jj) & 1u) ? -gv : gv;
                const uint8_t scb = b[66 + ib];
                const int sc = 2 * static_cast<int>((j < 16) ? (scb & 15) : (scb >> 4)) + 1;
                val = (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(qv);
            } else if constexpr (T == iq::kIQ2_S) {
                const int l = j >> 3, jj = j & 7;
                const uint8_t* qs = b + 2;
                const uint8_t h = b[66 + ib], scb = b[74 + ib];
                const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) | (((static_cast<uint32_t>(h) >> (2 * l)) & 3u) << 8);
                const uint64_t g = tbl.iq2s_grid[idx];
                const uint8_t sg = qs[32 + 4 * ib + l];
                const int gv = static_cast<int>((g >> (8 * jj)) & 0xFFull);
                const int qv = ((sg >> jj) & 1u) ? -gv : gv;
                const int sc = 2 * static_cast<int>((j < 16) ? (scb & 15) : (scb >> 4)) + 1;
                val = (h2f(b) * 0.125f * static_cast<float>(sc)) * static_cast<float>(qv);
            } else if constexpr (T == iq::kIQ3_XXS) {
                const int l = j >> 3, jj = j & 7;
                const uint8_t* qs = b + 2;
                const uint32_t aux = rd32(qs + 64 + 4 * ib);
                const uint32_t g = tbl.iq3xxs_grid[qs[8 * ib + 2 * l + (jj >> 2)]];
                const uint8_t sg = tbl.ksigns_iq2xs[(aux >> (7 * l)) & 0x7Fu];
                const int gv = static_cast<int>((g >> (8 * (jj & 3))) & 0xFFu);
                const int qv = ((sg >> jj) & 1u) ? -gv : gv;
                const int sc = 2 * static_cast<int>(aux >> 28) + 1;
                val = (h2f(b) * 0.25f * static_cast<float>(sc)) * static_cast<float>(qv);
            } else if constexpr (T == iq::kIQ3_S) {
                const int l = j >> 3, jj = j & 7;
                const uint8_t* qs = b + 2;
                const uint32_t h = b[66 + ib];
                const int sub = jj >> 2;
                const uint32_t idx = static_cast<uint32_t>(qs[8 * ib + 2 * l + sub]) | (((h >> (2 * l + sub)) & 1u) << 8);
                const uint32_t g = tbl.iq3s_grid[idx];
                const uint8_t sg = b[74 + 4 * ib + l];
                const int gv = static_cast<int>((g >> (8 * (jj & 3))) & 0xFFu);
                const int qv = ((sg >> jj) & 1u) ? -gv : gv;
                const int sc = 1 + 2 * static_cast<int>((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
                val = (h2f(b) * static_cast<float>(sc)) * static_cast<float>(qv);
            } else if constexpr (T == iq::kQ4_K) {
                int sc, mn;
                q4k_sc(b + 4, ib, sc, mn);
                const uint8_t* qs = b + 16 + 32 * (ib >> 1);
                const int qv = static_cast<int>((qs[j] >> (4 * (ib & 1))) & 0x0Fu);
                val = (h2f(b) * static_cast<float>(sc)) * static_cast<float>(qv) - h2f(b + 2) * static_cast<float>(mn);
            } else if constexpr (T == iq::kQ5_K) {
                int sc, mn;
                q4k_sc(b + 4, ib, sc, mn);
                const uint8_t* qs = b + 48 + 32 * (ib >> 1);
                const int qv = static_cast<int>(((qs[j] >> (4 * (ib & 1))) & 0x0Fu) | (((b[16 + j] >> ib) & 1u) << 4));
                val = (h2f(b) * static_cast<float>(sc)) * static_cast<float>(qv) - h2f(b + 2) * static_cast<float>(mn);
            } else if constexpr (T == iq::kQ6_K) {
                const int h = ib >> 2, quarter = ib & 3;
                const uint8_t* ql = b + 64 * h + ((quarter & 1) ? 32 : 0);
                const uint8_t* qh = b + 128 + 32 * h;
                const int qv = static_cast<int>(((ql[j] >> (4 * (quarter >> 1))) & 0x0Fu) | (((qh[j] >> (2 * quarter)) & 3u) << 4)) - 32;
                const int sc = reinterpret_cast<const int8_t*>(b + 192)[8 * h + 2 * quarter + (j >> 4)];
                val = h2f(b + 208) * static_cast<float>(sc * qv);
            } else if constexpr (T == iq::kQ2_K) {
                const int n2 = ib >> 2, qj = ib & 3;
                const int qv = static_cast<int>((b[16 + 32 * n2 + j] >> (2 * qj)) & 3u);
                const int cb = b[8 * n2 + 2 * qj + (j >> 4)];
                val = h2f(b + 80) * static_cast<float>((cb & 15) * qv) - h2f(b + 82) * static_cast<float>(cb >> 4);
            } else if constexpr (T == iq::kQ3_K) {
                const int n2 = ib >> 2, qj = ib & 3;
                const int ql = static_cast<int>((b[32 + 32 * n2 + j] >> (2 * qj)) & 3u);
                const int hb = ((b[j] >> (4 * n2 + qj)) & 1u) ? 0 : 4;
                const int sc = q3k_sc(b + 96, 8 * n2 + 2 * qj + (j >> 4));
                val = h2f(b + 108) * static_cast<float>(sc * (ql - hb));
            }
            dst[r * static_cast<size_t>(ldd) + static_cast<size_t>(kb) * 32 + j] = bf16 ? f_bf16(val) : f_f16(val);
        });
}

#define DS4_SYCL_IQ_SWITCH(type, FN)                                      \
    switch (type) {                                                       \
        case iq::kQ1_0:    FN(iq::kQ1_0); break;                          \
        case kTypeMXFP4:   FN(kTypeMXFP4); break;                         \
        case iq::kIQ1_S:   FN(iq::kIQ1_S); break;                         \
        case iq::kIQ1_M:   FN(iq::kIQ1_M); break;                         \
        case iq::kIQ2_XXS: FN(iq::kIQ2_XXS); break;                       \
        case iq::kIQ2_XS:  FN(iq::kIQ2_XS); break;                        \
        case iq::kIQ2_S:   FN(iq::kIQ2_S); break;                         \
        case iq::kIQ3_XXS: FN(iq::kIQ3_XXS); break;                       \
        case iq::kIQ3_S:   FN(iq::kIQ3_S); break;                         \
        case iq::kIQ4_XS:  FN(iq::kIQ4_XS); break;                        \
        case iq::kIQ4_NL:  FN(iq::kIQ4_NL); break;                        \
        case iq::kQ2_K:    FN(iq::kQ2_K); break;                          \
        case iq::kQ3_K:    FN(iq::kQ3_K); break;                          \
        case iq::kQ4_K:    FN(iq::kQ4_K); break;                          \
        case iq::kQ5_K:    FN(iq::kQ5_K); break;                          \
        case iq::kQ6_K:    FN(iq::kQ6_K); break;                          \
        default: return false;                                            \
    }

void mx_combine_sycl(sycl::queue& q, const unsigned long long* plan_ptr, const float* plan_w,
                     const float* part, const float* cpu_part, size_t cpu_stride, const int* cpu_flag,
                     const float* sh_out, float* out, size_t out_stride, int T, int k, int n_embd) {
    const size_t gx = static_cast<size_t>((n_embd + 127) / 128) * 128u;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, 128u)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int r = static_cast<int>(it.get_global_id(1));
            if (r >= n_embd) return;
            float m = 0.0f;
            for (int i = 0; i < k; ++i) {
                const int e = t * 8 + i;
                const float pv = (plan_ptr[e] != 0ull) ? part[static_cast<size_t>(e) * n_embd + r] : 0.0f;
                m = sycl::fma(plan_w[e], pv, m);
            }
            if (cpu_flag != nullptr && cpu_flag[t] != 0 && cpu_part != nullptr)
                m += cpu_part[static_cast<size_t>(t) * cpu_stride + r];
            if (sh_out != nullptr) m += sh_out[static_cast<size_t>(t) * n_embd + r];
            out[static_cast<size_t>(t) * out_stride + r] = m;
        });
}

size_t row_stride_of(const x3::Mat& m) {
    if (m.ld > 0) return static_cast<size_t>(m.ld);
    return (m.fmt == kFmtMXFP4) ? mx_row_bytes(m.k)
         : (m.fmt == kFmtQ8_0)  ? q8_row_bytes(m.k)
         : (m.fmt == kFmtGG)    ? type_row_bytes(m.K, m.k)
                                : static_cast<size_t>(m.k);
}

bool make_iq_args(const x3::ExpertLayout& lay, int n_embd, int n_ff, float limit, iq::Args& ia) {
    ia = iq::Args{};
    for (int r = 0; r < 3; ++r) ia.tr[r] = lay.trellis[r];
    ia.n_embd = n_embd;
    ia.n_ff = n_ff;
    ia.limit = limit;
    ia.tg = expert_type(lay, 0);
    ia.td = expert_type(lay, 2);
    if (ia.tg != expert_type(lay, 1) || !type_on_device(ia.tg) || !type_on_device(ia.td)) return false;
    return true;
}

}  // namespace

// ================================================================ strata::ds4::gguf API
size_t type_row_bytes(int type, int64_t k) {
    if (type == kTypeMXFP4) return (k % kMxBlock == 0) ? mx_row_bytes(k) : 0;
    const int bv = iq::block_values(type);
    if (bv <= 0 || (k % bv) != 0) return 0;
    return iq::row_bytes(type, k);
}

int type_block(int type) {
    if (type == kTypeMXFP4) return kMxBlock;
    return iq::block_values(type);
}

const char* type_name(int type) {
    if (type == kTypeMXFP4) return "MXFP4";
    return iq::name(type);
}

bool type_on_device(int type) { return type == kTypeMXFP4 || iq::supported(type); }
bool type_on_chunk(int type) { return type_on_device(type); }

bool prepare(cudaStream_t s) { return get_scratch(s) != nullptr; }

x3::Mat view(const x3::Mat& m, int c0, int nc) {
    x3::Mat v = m;
    const size_t ld = row_stride_of(m);
    v.ld = static_cast<int>(ld);
    v.raw = (m.fmt != kFmtBF16) ? static_cast<const void*>(static_cast<const uint8_t*>(m.raw) + static_cast<size_t>(c0) * ld)
                                : static_cast<const void*>(static_cast<const uint16_t*>(m.raw) + static_cast<size_t>(c0) * ld);
    v.n = nc;
    return v;
}

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s) {
    if (n <= 0 || n > x3::kMaxMvJobs) return false;
    auto& sq = sycl_rt::queue_from_stream(s);
    const auto tbl = sycl_rt::iq_tables_of(sycl_rt::device_from_stream(s));
    BfJobs J[3] = {};
    int nj[3] = {0, 0, 0}, max_n[3] = {0, 0, 0}, max_c[3] = {1, 1, 1};
    iq::MvJob IJ[x3::kMaxMvJobs];
    int nij = 0;
    Scratch* sc = nullptr;

    struct QCache {
        const float* xf;
        size_t ldx;
        int ncol;
        int k;
        const int8_t* mq;
        const float* md;
    };
    QCache qcache[x3::kMaxMvJobs];
    int n_qcache = 0;
    auto get_q8 = [&](const float* xf, size_t ldx, int ncol, int k, int slot_i,
                      const int8_t*& out_q, const float*& out_d) -> bool {
        if (sycl_w3::w3_norm3_try_reuse_q8(sq, sycl_rt::device_from_stream(s), xf, ncol, k, out_q, out_d)) {
            return true;
        }
        for (int c = 0; c < n_qcache; ++c) {
            if (qcache[c].xf == xf && qcache[c].ldx == ldx && qcache[c].ncol == ncol && qcache[c].k == k) {
                out_q = qcache[c].mq;
                out_d = qcache[c].md;
                return true;
            }
        }
        if (!sc) sc = get_scratch(s);
        if (!sc || k > kMaxQK) return false;
        const size_t at = static_cast<size_t>(slot_i) * x3::kMaxMvCols * kMaxQK;
        q8_quant_sycl(xf, ldx, ncol, k, sc->mq + at, sc->md + at / 32, s);
        out_q = sc->mq + at;
        out_d = sc->md + at / 32;
        qcache[n_qcache++] = {xf, ldx, ncol, k, out_q, out_d};
        return true;
    };

    const int dev_all = sycl_rt::device_from_stream(s);
    // Wave-3 xe2_splitk_narrow_gemv (`gemm2_jobs`): fuse multi-matrix or narrow-N raw-GGUF batches
    // (e.g. wq_a+wkv+c_wkv+c_wgate, wo_a[0..7], s1+s3) into one ESIMD launch (+ SYCL command_graph).
    bool handled_w3_jobs[x3::kMaxMvJobs] = {};
    for (int i = 0; i < n; ++i) {
        if (handled_w3_jobs[i]) continue;
        const x3::MvJob& qi = jobs[i];
        const x3::Mat& mi = *qi.m;
        if (mi.fmt != kFmtGG || !mi.raw || !qi.xf || !qi.y || qi.ncol < 1 || qi.ncol > x3::kMaxMvCols || mi.k > kMaxQK) continue;
        int idxs[x3::kMaxMvJobs];
        sycl_w3::W3MvJobDesc descs[x3::kMaxMvJobs];
        int nb = 0;
        bool has_narrow = false;
        for (int j = i; j < n && nb < 16; ++j) {
            if (handled_w3_jobs[j]) continue;
            const x3::MvJob& qj = jobs[j];
            const x3::Mat& mj = *qj.m;
            if (mj.fmt != kFmtGG || mj.K != mi.K || !mj.raw || !qj.xf || !qj.y ||
                qj.ncol < 1 || qj.ncol > x3::kMaxMvCols || mj.k > kMaxQK) continue;
            idxs[nb] = j;
            descs[nb] = {static_cast<const uint8_t*>(mj.raw), row_stride_of(mj),
                         qj.xf, qj.ncol > 1 ? qj.xf_cs : static_cast<size_t>(mj.k),
                         qj.y, qj.y_cs, qj.bias, qj.alpha, mj.n, mj.k, qj.ncol};
            if (mj.n <= 2048) has_narrow = true;
            ++nb;
        }
        if ((nb >= 2 || has_narrow) && sycl_w3::w3_quant_mv_jobs_esimd(sq, dev_all, mi.K, descs, nb)) {
            for (int b = 0; b < nb; ++b) {
                handled_w3_jobs[idxs[b]] = true;
                sycl_w3::w3_norm3_invalidate(dev_all, jobs[idxs[b]].y);
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (handled_w3_jobs[i]) continue;
        const x3::MvJob& q = jobs[i];
        sycl_w3::w3_norm3_invalidate(dev_all, q.y);
        const x3::Mat& m = *q.m;
        if (m.fmt == kFmtGG) {
            if (!m.raw || !q.xf || !q.y || q.ncol < 1 || q.ncol > x3::kMaxMvCols || m.k > kMaxQK) return false;
            const int dev_mv = sycl_rt::device_from_stream(s);
            const size_t ld_m = row_stride_of(m);
            // Wave-4 Intel Xe2 Battlemage: packed-tile Q5_K verify GEMM & fused LM-head + greedy argmax (0 B extra VRAM).
            if (m.K == iq::kQ5_K &&
                sycl_w4::w4_q5k_mv_esimd(sq, dev_mv, static_cast<const uint8_t*>(m.raw), ld_m,
                                         q.xf, q.ncol > 1 ? q.xf_cs : static_cast<size_t>(m.k),
                                         q.y, q.y_cs, q.bias, q.alpha, m.n, m.k, q.ncol)) {
                continue;
            }
            // Wave-3 Intel Xe2 Battlemage: use xe2_iq_fast_unpack_dpas for IQ2_XXS/XS/S, IQ3_XXS/S
            // (3.24x-5.56x faster on real Arc Pro B70; Q1_0 keeps faster Wave-2 q10 path).
            const bool prefer_w3 =
                m.K == iq::kIQ2_XXS || m.K == iq::kIQ2_XS || m.K == iq::kIQ2_S ||
                m.K == iq::kIQ3_XXS || m.K == iq::kIQ3_S;
            if (prefer_w3 &&
                sycl_w3::w3_quant_mv_esimd(sq, dev_mv, m.K, static_cast<const uint8_t*>(m.raw), ld_m,
                                           q.xf, q.ncol > 1 ? q.xf_cs : static_cast<size_t>(m.k),
                                           q.y, q.y_cs, q.bias, q.alpha, m.n, m.k, q.ncol)) {
                continue;
            }
            const int8_t* mq = nullptr;
            const float* md = nullptr;
            if (!get_q8(q.xf, q.ncol > 1 ? q.xf_cs : static_cast<size_t>(m.k), q.ncol, m.k, i, mq, md)) return false;
            iq::MvJob& b = IJ[nij++];
            b.w = static_cast<const uint8_t*>(m.raw);
            b.ld = ld_m;
            b.type = m.K;
            b.k = m.k;
            b.n = m.n;
            b.ncol = q.ncol;
            b.xq = mq;
            b.xd = md;
            b.y = q.y;
            b.ycs = q.y_cs;
            b.bias = q.bias;
            b.alpha = q.alpha;
            continue;
        }
        const int f = (m.fmt == kFmtMXFP4) ? 1 : (m.fmt == kFmtQ8_0) ? 2 : 0;
        if ((m.fmt != kFmtBF16 && m.fmt != kFmtMXFP4 && m.fmt != kFmtQ8_0) || !m.raw || !q.xf || !q.y ||
            q.ncol < 1 || q.ncol > x3::kMaxMvCols || m.k <= 0 || m.n <= 0) {
            return false;
        }
        BfJob& b = J[f].j[nj[f]++];
        b.w = m.raw;
        b.ld = row_stride_of(m);
        b.x = q.xf;
        b.xcs = q.xf_cs;
        b.y = q.y;
        b.ycs = q.y_cs;
        b.bias = q.bias;
        b.alpha = q.alpha;
        b.k = m.k;
        b.n = m.n;
        b.ncol = q.ncol;
        max_n[f] = std::max(max_n[f], m.n);
        max_c[f] = std::max(max_c[f], q.ncol);
        if (f == 2) {
            const int8_t* mq = nullptr;
            const float* md = nullptr;
            if (!get_q8(q.xf, q.ncol > 1 ? q.xf_cs : static_cast<size_t>(m.k), q.ncol, m.k, i, mq, md)) return false;
            b.xq = mq;
            b.xd = md;
        }
    }
    const int dev = sycl_rt::device_from_stream(s);
    if (nj[0] > 0) {
        BfJobs rem{};
        int rnj = 0, rmax_n = 0, rmax_c = 1;
        for (int i = 0; i < nj[0]; ++i) {
            const BfJob& b = J[0].j[i];
            if (!sycl_w2::w2_bf16_mv_esimd(sq, dev, static_cast<const uint16_t*>(b.w), b.ld,
                                           b.x, b.xcs, b.y, b.ycs, b.bias, b.alpha, b.n, b.k, b.ncol)) {
                rem.j[rnj++] = b;
                rmax_n = std::max(rmax_n, b.n);
                rmax_c = std::max(rmax_c, b.ncol);
            }
        }
        if (rnj > 0) {
            if (rmax_c <= 1) launch_bf16_mv<1>(sq, rem, rnj, rmax_n);
            else if (rmax_c <= 4) launch_bf16_mv<4>(sq, rem, rnj, rmax_n);
            else launch_bf16_mv<16>(sq, rem, rnj, rmax_n);
        }
    }
    if (nj[1] > 0) {
        BfJobs rem{};
        int rnj = 0, rmax_n = 0, rmax_c = 1;
        for (int i = 0; i < nj[1]; ++i) {
            const BfJob& b = J[1].j[i];
            const int8_t* mq = nullptr;
            const float* md = nullptr;
            if (get_q8(b.x, b.ncol > 1 ? b.xcs : static_cast<size_t>(b.k), b.ncol, b.k, i, mq, md) &&
                sycl_w2::w2_quant_mv_esimd(sq, dev, kTypeMXFP4, static_cast<const uint8_t*>(b.w), b.ld,
                                           mq, md, b.y, b.ycs, b.bias, b.alpha, b.n, b.k, b.ncol)) {
                continue;
            }
            rem.j[rnj++] = b;
            rmax_n = std::max(rmax_n, b.n);
            rmax_c = std::max(rmax_c, b.ncol);
        }
        if (rnj > 0) {
            if (rmax_c <= 1) launch_mx_mv<1>(sq, rem, rnj, rmax_n, tbl);
            else launch_mx_mv<4>(sq, rem, rnj, rmax_n, tbl);
        }
    }
    if (nj[2] > 0) {
        BfJobs rem{};
        int rnj = 0, rmax_n = 0, rmax_c = 1;
        for (int i = 0; i < nj[2]; ++i) {
            const BfJob& b = J[2].j[i];
            if (!sycl_w2::w2_quant_mv_esimd(sq, dev, 8, static_cast<const uint8_t*>(b.w), b.ld,
                                            b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha, b.n, b.k, b.ncol)) {
                rem.j[rnj++] = b;
                rmax_n = std::max(rmax_n, b.n);
                rmax_c = std::max(rmax_c, b.ncol);
            }
        }
        if (rnj > 0) {
            if (rmax_c <= 1) launch_q8_mv<1>(sq, rem, rnj, rmax_n);
            else if (rmax_c <= 4) launch_q8_mv<4>(sq, rem, rnj, rmax_n);
            else launch_q8_mv<16>(sq, rem, rnj, rmax_n);
        }
    }
    if (nij > 0 && !iq::mv(IJ, nij, s)) return false;
    return true;
}

void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (!m.raw || !dst || m.k <= 0 || m.n <= 0) return;
    if (m.fmt == kFmtGG) {
        iq::dequant_rows(m.K, m.raw, row_stride_of(m), m.k, m.n, dst, bf16, s);
        return;
    }
    if (m.fmt == kFmtMXFP4) {
        iq::dequant_rows(kTypeMXFP4, m.raw, row_stride_of(m), m.k, m.n, dst, bf16, s);
        return;
    }
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t ld = row_stride_of(m);
    const size_t total = static_cast<size_t>(m.n) * static_cast<size_t>(m.k);
    const int k = m.k;
    if (m.fmt == kFmtQ8_0) {
        const uint8_t* w = static_cast<const uint8_t*>(m.raw);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const size_t r = i / static_cast<size_t>(k), c = i - r * static_cast<size_t>(k);
            const uint8_t* p = w + r * ld + (c / 32u) * kQ8Bytes;
            const float v = h2f(p) * static_cast<float>(static_cast<int8_t>(p[2 + (c & 31u)]));
            dst[i] = bf16 ? f_bf16(v) : f_f16(v);
        });
    } else if (m.fmt == kFmtBF16) {
        const uint16_t* w = static_cast<const uint16_t*>(m.raw);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const size_t r = i / static_cast<size_t>(k), c = i - r * static_cast<size_t>(k);
            const uint16_t b = w[r * ld + c];
            dst[i] = bf16 ? b : f_f16(bf16_f(b));
        });
    }
}

void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s) {
    q8k_quant_sycl(x, static_cast<size_t>(k), rows, k, q, d, s);
}

void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    Scratch* sc = get_scratch(s);
    if (!sc || !h) return;
    iq::Args ia;
    if (!make_iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia)) return;
    ia.plan_ptr = a.plan_ptr;
    ia.h = h;
    ia.xq = sc->xq;
    ia.xd = sc->xd;
    if (mx_experts(a.lay)) q8_quant_sycl(x, static_cast<size_t>(a.n_embd), 1, a.n_embd, sc->xq, sc->xd, s);
    else iq_act_quant_sycl(x, static_cast<size_t>(a.n_embd), 1, a.n_embd, sc->xq, sc->xd, s);
    iq::gate_up(ia, a.k, 1, s);
}

void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    Scratch* sc = get_scratch(s);
    if (!sc || !h) return;
    iq::Args ia;
    if (!make_iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia)) return;
    ia.plan_ptr = a.plan_ptr;
    ia.part = sc->part;
    ia.hq = sc->hq;
    ia.hd = sc->hd;
    if (mx_experts(a.lay)) q8_quant_sycl(h, static_cast<size_t>(a.n_ff), a.k, a.n_ff, sc->hq, sc->hd, s);
    else iq_act_quant_sycl(h, static_cast<size_t>(a.n_ff), a.k, a.n_ff, sc->hq, sc->hd, s);
    iq::down(ia, a.k, 1, s);
    auto& q = sycl_rt::queue_from_stream(s);
    mx_combine_sycl(q, a.plan_ptr, a.plan_w, sc->part, a.cpu_part, static_cast<size_t>(a.n_embd),
                    a.cpu_flag, sh_out, out, static_cast<size_t>(a.n_embd), 1, a.k, a.n_embd);
}

bool win_experts(const x3::WinArgs& a, cudaStream_t s) {
    if (a.T < 1 || a.T > kMaxEnt || !a.h || !a.part || !a.out) return false;
    Scratch* sc = get_scratch(s);
    if (!sc) return false;
    iq::Args ia;
    if (!make_iq_args(a.lay, a.n_embd, a.n_ff, a.limit, ia)) return false;
    {
        auto& sq = sycl_rt::queue_from_stream(s);
        const int dev = sycl_rt::device_from_stream(s);
        if (sycl_w3::w3_win_experts_esimd(sq, dev, a, ia.tg, ia.td)) return true;
    }
    ia.grp_ptr = a.grp_ptr;
    ia.grp_start = a.grp_start;
    ia.grp_ent = a.grp_ent;
    ia.n_groups = a.n_groups;
    ia.h = a.h;
    ia.part = a.part;
    ia.xq = sc->xq;
    ia.xd = sc->xd;
    ia.hq = sc->hq;
    ia.hd = sc->hd;
    const int groups = a.T * a.k;
    const bool mx = mx_experts(a.lay);
    if (mx) q8_quant_sycl(a.x, a.x_stride, a.T, a.n_embd, sc->xq, sc->xd, s);
    else iq_act_quant_sycl(a.x, a.x_stride, a.T, a.n_embd, sc->xq, sc->xd, s);
    if (!iq::gate_up(ia, groups, a.T, s)) return false;
    if (mx) q8_quant_sycl(a.h, static_cast<size_t>(a.n_ff), a.T * 8, a.n_ff, sc->hq, sc->hd, s);
    else iq_act_quant_sycl(a.h, static_cast<size_t>(a.n_ff), a.T * 8, a.n_ff, sc->hq, sc->hd, s);
    if (!iq::down(ia, groups, a.T, s)) return false;
    if (a.wait_ptr != nullptr) {
        auto& q = sycl_rt::queue_from_stream(s);
        unsigned* wp = const_cast<unsigned*>(a.wait_ptr);
        const unsigned wv = a.wait_val;
        q.single_task([=]() {
            sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                aref(*wp);
            while (aref.load(sycl::memory_order::acquire) != wv) {}
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        });
    }
    auto& q = sycl_rt::queue_from_stream(s);
    mx_combine_sycl(q, a.plan_ptr, a.plan_w, a.part, a.cpu_part,
                    a.cpu_stride != 0 ? a.cpu_stride : static_cast<size_t>(a.n_embd),
                    a.cpu_flag, a.sh_out, a.out, a.out_stride, a.T, a.k, a.n_embd);
    return true;
}

void set_gate_up(const x3::SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    iq::SetArgs q{};
    q.wbase = sa.wbase;
    q.stride = sa.stride;
    for (int r = 0; r < 3; ++r) q.tr[r] = sa.lay.trellis[r];
    q.bounds = sa.bounds;
    q.row0 = sa.row0;
    q.max_rows = sa.max_rows;
    q.n_exp = sa.n_exp;
    q.n_embd = sa.n_embd;
    q.n_ff = sa.n_ff;
    q.limit = sa.limit;
    q.xf = x;
    q.idx = row_idx;
    q.xf16 = sa.x16;
    q.ldx = ldx;
    q.h = h16;
    q.ldo = ldh;
    q.tg = expert_type(sa.lay, 0);
    q.td = expert_type(sa.lay, 2);
    q.skip_ge = sa.skip_ge;
    iq::set_gate_up(q, s);
}

void set_down(const x3::SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    iq::SetArgs q{};
    q.wbase = sa.wbase;
    q.stride = sa.stride;
    for (int r = 0; r < 3; ++r) q.tr[r] = sa.lay.trellis[r];
    q.bounds = sa.bounds;
    q.row0 = sa.row0;
    q.max_rows = sa.max_rows;
    q.n_exp = sa.n_exp;
    q.n_embd = sa.n_embd;
    q.n_ff = sa.n_ff;
    q.limit = sa.limit;
    q.xh = h16;
    q.ldx = ldh;
    q.y = y;
    q.ldo = ldy;
    q.tg = expert_type(sa.lay, 0);
    q.td = expert_type(sa.lay, 2);
    q.skip_ge = sa.skip_ge;
    iq::set_down(q, s);
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

// ================================================================ strata::ds4::gguf::iq API
namespace iq {

bool supported(int t) {
    switch (t) {
        case kQ1_0:
        case kIQ2_XXS: case kIQ2_XS: case kIQ2_S: case kIQ3_XXS: case kIQ3_S: case kIQ4_XS:
        case kIQ1_S: case kIQ1_M: case kIQ4_NL:
        case kQ4_K: case kQ5_K: case kQ6_K: case kQ2_K: case kQ3_K:
            return true;
        default:
            return false;
    }
}

bool known(int t) { return block_bytes(t) > 0; }

int block_values(int t) {
    if (t == kIQ4_NL) return 32;
    if (t == kQ1_0) return 128;
    return is_tq(t) ? 128 : (block_bytes(t) > 0 ? 256 : 0);
}

int block_bytes(int t) {
    if (is_tq(t)) return 2 + 4 * tq_kbits(t);
    switch (t) {
        case kQ1_0: return 18;
        case kIQ2_XXS: return 66;
        case kIQ2_XS: return 74;
        case kIQ2_S: return 82;
        case kIQ3_XXS: return 98;
        case kIQ3_S: return 110;
        case kIQ4_XS: return 136;
        case kQ4_K: return 144;
        case kQ5_K: return 176;
        case kQ6_K: return 210;
        case kQ2_K: return 84;
        case kQ3_K: return 110;
        case kIQ1_S: return 50;
        case kIQ1_M: return 56;
        case kIQ4_NL: return 18;
        default: return 0;
    }
}

const char* name(int t) {
    switch (t) {
        case kQ1_0: return "Q1_0";
        case kTQK6: return "TQK6";
        case kTQK7: return "TQK7";
        case kTQK5X: return "TQK5X";
        case kTQK4X: return "TQK4X";
        case kTQK5T: return "TQK5T";
        case kTQK4T: return "TQK4T";
        case kIQ2_XXS: return "IQ2_XXS";
        case kIQ2_XS: return "IQ2_XS";
        case kIQ2_S: return "IQ2_S";
        case kIQ3_XXS: return "IQ3_XXS";
        case kIQ3_S: return "IQ3_S";
        case kIQ4_XS: return "IQ4_XS";
        case kQ4_K: return "Q4_K";
        case kQ5_K: return "Q5_K";
        case kQ6_K: return "Q6_K";
        case kQ2_K: return "Q2_K";
        case kQ3_K: return "Q3_K";
        case kIQ1_S: return "IQ1_S";
        case kIQ1_M: return "IQ1_M";
        case kIQ4_NL: return "IQ4_NL";
        default: return "?";
    }
}

bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (groups <= 0) return true;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (a.tg == kQ1_0 &&
        sycl_q10::q10_moe_gu_esimd(sq, dev, a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                   a.tr[0], a.tr[1], groups, ne_max, a.n_embd, a.n_ff, a.limit,
                                   a.xq, a.xd, a.h)) {
        return true;
    }
    if (a.tg == kTypeMXFP4 &&
        sycl_w2::w2_mxfp4_moe_gu_esimd(sq, dev, a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                       a.tr[0], a.tr[1], groups, ne_max, a.n_embd, a.n_ff, a.limit,
                                       a.xq, a.xd, a.h)) {
        return true;
    }
    const auto tbl = sycl_rt::iq_tables_of(dev);
    if (ne_max <= 1) {
#define GU1(T) launch_quant_gu<T, 1>(sq, a, groups, tbl)
        DS4_SYCL_IQ_SWITCH(a.tg, GU1)
#undef GU1
    } else {
#define GU4(T) launch_quant_gu<T, 4>(sq, a, groups, tbl)
        DS4_SYCL_IQ_SWITCH(a.tg, GU4)
#undef GU4
    }
    return true;
}

bool down(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (groups <= 0) return true;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (a.td == kQ1_0 &&
        sycl_q10::q10_moe_dn_esimd(sq, dev, a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                   a.tr[2], groups, ne_max, a.n_embd, a.n_ff,
                                   a.hq, a.hd, a.part)) {
        return true;
    }
    if (a.td == kTypeMXFP4 &&
        sycl_w2::w2_mxfp4_moe_dn_esimd(sq, dev, a.plan_ptr, a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups,
                                       a.tr[2], groups, ne_max, a.n_embd, a.n_ff,
                                       a.hq, a.hd, a.part)) {
        return true;
    }
    const auto tbl = sycl_rt::iq_tables_of(dev);
    if (ne_max <= 1) {
#define DN1(T) launch_quant_dn<T, 1>(sq, a, groups, tbl)
        DS4_SYCL_IQ_SWITCH(a.td, DN1)
#undef DN1
    } else {
#define DN4(T) launch_quant_dn<T, 4>(sq, a, groups, tbl)
        DS4_SYCL_IQ_SWITCH(a.td, DN4)
#undef DN4
    }
    return true;
}

bool set_gate_up(const SetArgs& a, cudaStream_t s) {
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (sycl_w3::w3_set_gate_up_esimd(sq, dev, a)) return true;
    const auto tbl = sycl_rt::iq_tables_of(dev);
#define SGU(T) launch_quant_set<T, true>(sq, a, tbl)
    DS4_SYCL_IQ_SWITCH(a.tg, SGU)
#undef SGU
    return true;
}

bool set_down(const SetArgs& a, cudaStream_t s) {
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (sycl_w3::w3_set_down_esimd(sq, dev, a)) return true;
    const auto tbl = sycl_rt::iq_tables_of(dev);
#define SDN(T) launch_quant_set<T, false>(sq, a, tbl)
    DS4_SYCL_IQ_SWITCH(a.td, SDN)
#undef SDN
    return true;
}

bool light_gate_up(const SetArgs&, cudaStream_t) { return false; }
bool light_down(const SetArgs&, cudaStream_t) { return false; }
bool hipk_force(int) { return false; }
long long hipk_launches() { return -1; }

bool f16_rows_ok(int type) { return type == kTypeMXFP4 || supported(type); }

bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    if (!w || !dst || k <= 0 || n <= 0) return false;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (type == kQ5_K && sycl_w4::w4_is_packed_q5k(w)) {
        return sycl_w4::w4_dequant_packed_q5k_rows(sq, dev, w, type_row_bytes(type, k), k, n, dst, ldd, false);
    }
    const auto tbl = sycl_rt::iq_tables_of(dev);
    const size_t ld = type_row_bytes(type, k);
    if (ld == 0) return false;
#define F16R(T) launch_dq_rows<T>(sq, w, ld, k, n, dst, ldd, false, tbl)
    DS4_SYCL_IQ_SWITCH(type, F16R)
#undef F16R
    return true;
}

void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    if (n <= 0 || k <= 0) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    sq.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const int r = static_cast<int>(i / static_cast<size_t>(k));
        const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(k));
        dst[i] = x[static_cast<size_t>(idx[r]) * ldx + c];
    });
}

void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s) {
    if (n <= 0 || ff <= 0) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(ff);
    sq.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const int r = static_cast<int>(i / static_cast<size_t>(ff));
        const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(ff));
        const float* gr = gu + static_cast<size_t>(r) * ld;
        h[static_cast<size_t>(r) * ldh + c] = f_f16(swiglu_c(gr[c], gr[ff + c], limit));
    });
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    if (n <= 0 || n > x3::kMaxMvJobs) return false;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    const auto tbl = sycl_rt::iq_tables_of(dev);
    bool done[x3::kMaxMvJobs] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        if (jobs[i].type == kQ1_0 &&
            sycl_q10::q10_mv_esimd(sq, dev, jobs[i].w, jobs[i].ld, jobs[i].xq, jobs[i].xd,
                                   jobs[i].y, jobs[i].ycs, jobs[i].bias, jobs[i].alpha,
                                   jobs[i].n, jobs[i].k, jobs[i].ncol)) {
            done[i] = true;
            continue;
        }
        if (sycl_w2::w2_quant_mv_esimd(sq, dev, jobs[i].type, jobs[i].w, jobs[i].ld, jobs[i].xq, jobs[i].xd,
                                       jobs[i].y, jobs[i].ycs, jobs[i].bias, jobs[i].alpha,
                                       jobs[i].n, jobs[i].k, jobs[i].ncol)) {
            done[i] = true;
            continue;
        }
        const int ty = jobs[i].type;
        IqJobs batch{};
        int nb = 0, max_n = 0, max_c = 1;
        for (int j = i; j < n && nb < 8; ++j) {
            if (!done[j] && jobs[j].type == ty) {
                batch.j[nb++] = jobs[j];
                max_n = std::max(max_n, jobs[j].n);
                max_c = std::max(max_c, jobs[j].ncol);
                done[j] = true;
            }
        }
        if (max_c <= 1) {
#define MV1(T) launch_iq_mv<T, 1>(sq, batch, nb, max_n, tbl)
            DS4_SYCL_IQ_SWITCH(ty, MV1)
#undef MV1
        } else {
#define MV4(T) launch_iq_mv<T, 4>(sq, batch, nb, max_n, tbl)
            DS4_SYCL_IQ_SWITCH(ty, MV4)
#undef MV4
        }
    }
    return true;
}

bool dequant_rows(int type, const void* raw, size_t ld, int k, int n, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (!raw || !dst || k <= 0 || n <= 0 || (k % 32) != 0) return false;
    auto& sq = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (type == kQ5_K && sycl_w4::w4_is_packed_q5k(raw)) {
        return sycl_w4::w4_dequant_packed_q5k_rows(sq, dev, raw, ld, k, n, dst, k, bf16);
    }
    const auto tbl = sycl_rt::iq_tables_of(dev);
#define DQR(T) launch_dq_rows<T>(sq, static_cast<const uint8_t*>(raw), ld, k, n, dst, k, bf16, tbl)
    DS4_SYCL_IQ_SWITCH(type, DQR)
#undef DQR
    return true;
}

bool use_wmma_dense_gemm() { return false; }
bool use_fp32_dense_gemm() { return false; }
void f16_to_f32(const uint16_t*, int, float*, int, int, int, cudaStream_t) {}
int default_fat_rows() {
    // On Xe2 Battlemage (Arc Pro B70 / B580), busy prefill experts run coalesced f16_rows + 181-TFLOPS XMX FP16 DPAS.
    return sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus ? 32 : 0;
}
bool device_is_gb10() { return false; }
bool gemm_f16_f32_wmma(const uint16_t*, int, const uint16_t*, int, float*, int, int, int, int, float, cudaStream_t) {
    return false;
}

namespace tq {
bool gate_up(const Args&, int, int, cudaStream_t) { return false; }
bool down(const Args&, int, int, cudaStream_t) { return false; }
bool set_gate_up(const SetArgs&, cudaStream_t) { return false; }
bool set_down(const SetArgs&, cudaStream_t) { return false; }
bool mv(const MvJob*, int, cudaStream_t) { return false; }
}  // namespace tq

}  // namespace iq
}  // namespace strata::ds4::gguf
