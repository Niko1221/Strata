// engine/src/dsv41/sycl/ds4_sycl_kernels.dp.cpp
// 100% Cleanroom Intel SYCL kernels for DeepSeek-V4.1-Flash-1214 (strata-dsv41).
// Tuned for Intel Xe2 Battlemage (Arc Pro B70 32 GiB bmg-g31 / B580 bmg-g21, SG32 / grf_size<128>).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sycl_backend.hpp"
#include "ds4_sycl_q10_esimd.hpp"
#include "ds4_sycl_rt.hpp"

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_SYCL_GRF_PROP 1
#else
#define DS4_SYCL_GRF_PROP 0
#endif

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::ds4::sycl_mv {
namespace {

struct Ds4SyclIqTables {
    uint64_t iq1s_grid[2048];
    uint64_t iq2s_grid[1024];
    uint64_t iq2xs_grid[512];
    uint64_t iq2xxs_grid[256];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
    int8_t   kvalues_fp4[16];
    uint8_t  pad[16];
};

inline uint32_t rd_u16_s(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

inline uint32_t rd_u32_s(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float rd_f16_s(const uint8_t* p) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(rd_u16_s(p))));
}

inline float bf16_to_f32_s(uint16_t b) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_s(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float e8m0_to_f32_half_s(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return sycl::bit_cast<float>(bits);
}

inline float fp8_e4m3fn_to_f32_s(uint8_t c) {
    const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(c) >> 3) & 0x0Fu;
    const uint32_t man  = static_cast<uint32_t>(c) & 0x07u;
    uint32_t bits = 0u;
    if (exp == 0x0Fu && man == 0x07u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) { m <<= 1; --e; }
            m &= 0x07u;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20);
        }
    } else {
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    return sycl::bit_cast<float>(bits);
}

inline float e8m0_scale_to_f32_s(uint8_t sb) {
    if (sb == 0xFFu) return sycl::bit_cast<float>(0x7FC00000u);
    if (sb == 0u) return 5.877471754111438e-39f;
    return sycl::bit_cast<float>(static_cast<uint32_t>(sb) << 23);
}

inline void decode_k4_sc_mn_s(uint32_t idx, const uint8_t* sc12, uint32_t& sc, uint32_t& mn) {
    if (idx < 4u) {
        sc = static_cast<uint32_t>(sc12[idx] & 63u);
        mn = static_cast<uint32_t>(sc12[idx + 4u] & 63u);
    } else {
        sc = static_cast<uint32_t>((sc12[idx + 4u] & 0x0Fu) | ((sc12[idx - 4u] >> 6) << 4));
        mn = static_cast<uint32_t>((sc12[idx + 4u] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

inline float sg32_sum(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t d = 16u; d > 0u; d >>= 1) v += sycl::permute_group_by_xor(sg, v, d);
    return v;
}

inline float sg32_max(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t d = 16u; d > 0u; d >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, d));
    return v;
}

inline float swiglu_clamped_s(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = sycl::fmin(g, lim);
        u = sycl::clamp(u, -lim, lim);
    }
    return (g / (1.0f + sycl::exp(-g))) * u;
}

template <int QT>
inline float dot_block_q8_sycl(const uint8_t* blk, const int8_t* xq, const float* xd, const Ds4SyclIqTables* tbl) {
    if constexpr (QT == mv::kQtQ1_0) {
        // Native Q1_0 (18 B / 128 elems) — zero-spill 32-bit packed int8 loads
        const float d = rd_f16_s(blk);
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            const uint32_t m32 = rd_u32_s(blk + 2u + sb * 4u);
            const uint32_t* q4 = reinterpret_cast<const uint32_t*>(xq + sb * 32u);
            int isum = 0;
#pragma unroll 4
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t xv = q4[g];
                const uint32_t mb = m32 >> (g * 4u);
                const int x0 = static_cast<int>(static_cast<int8_t>(xv & 0xFFu));
                const int x1 = static_cast<int>(static_cast<int8_t>((xv >> 8) & 0xFFu));
                const int x2 = static_cast<int>(static_cast<int8_t>((xv >> 16) & 0xFFu));
                const int x3 = static_cast<int>(static_cast<int8_t>((xv >> 24) & 0xFFu));
                isum += ((mb & 1u) ? x0 : -x0) + ((mb & 2u) ? x1 : -x1) +
                        ((mb & 4u) ? x2 : -x2) + ((mb & 8u) ? x3 : -x3);
            }
            acc = sycl::fma(d * xd[sb], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtMXFP4) {
        // Register-resident FP4 LUT + 32-bit packed weight & activation loads (zero global LUT loads!)
        const float d = e8m0_to_f32_half_s(blk[0]);
        const uint8_t* qs = blk + 1u;
        const uint32_t* x0 = reinterpret_cast<const uint32_t*>(xq);
        const uint32_t* x1 = reinterpret_cast<const uint32_t*>(xq + 16u);
        int isum = 0;
        auto fp4v = [](uint32_t nib) -> int {
            const int m = static_cast<int>((0x0C08060403020100ull >> ((nib & 7u) * 8u)) & 0xFFu);
            return (nib & 8u) ? -m : m;
        };
#pragma unroll 4
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t wb = rd_u32_s(qs + g * 4u);
            const uint32_t a0 = x0[g];
            const uint32_t a1 = x1[g];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t bv = (wb >> (k * 8u)) & 0xFFu;
                const int q0 = static_cast<int>(static_cast<int8_t>((a0 >> (k * 8u)) & 0xFFu));
                const int q1 = static_cast<int>(static_cast<int8_t>((a1 >> (k * 8u)) & 0xFFu));
                isum += fp4v(bv & 0x0Fu) * q0 + fp4v(bv >> 4) * q1;
            }
        }
        return (d * xd[0]) * static_cast<float>(isum);
    } else if constexpr (QT == mv::kQtQ8_0) {
        const float d = rd_f16_s(blk);
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2u);
        int isum = 0;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) isum += static_cast<int>(wq[j]) * static_cast<int>(xq[j]);
        return (d * xd[0]) * static_cast<float>(isum);
    } else if constexpr (QT == mv::kQtIQ4_NL) {
        const float d = rd_f16_s(blk);
        const uint8_t* qs = blk + 2u;
        int isum = 0;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = qs[j];
            isum += static_cast<int>(tbl->kvalues_iq4nl[b & 0x0Fu]) * static_cast<int>(xq[j]) +
                    static_cast<int>(tbl->kvalues_iq4nl[b >> 4]) * static_cast<int>(xq[j + 16u]);
        }
        return (d * xd[0]) * static_cast<float>(isum);
    } else if constexpr (QT == mv::kQtIQ1_S) {
        const float d = rd_f16_s(blk);
        const uint8_t* qs = blk + 2u;
        const uint8_t* qh = blk + 34u;
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t qhv = rd_u16_s(qh + ib * 2u);
            const float dl = d * static_cast<float>(2u * ((qhv >> 12) & 7u) + 1u);
            const int delta_i = (qhv & 0x8000u) ? -1 : 1;
            int isum = 0;
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + l]) | (((qhv >> (3u * l)) & 7u) << 8);
                const uint64_t g = tbl->iq1s_grid[idx];
                const int8_t* q = xq + ib * 32u + l * 8u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>(static_cast<int8_t>((g >> (8u * j)) & 0xFFull));
                    isum += (8 * gv + delta_i) * static_cast<int>(q[j]);
                }
            }
            acc = sycl::fma((dl * 0.125f) * xd[ib], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ1_M) {
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32u;
        const uint32_t sc[4] = {rd_u16_s(blk + 48u), rd_u16_s(blk + 50u), rd_u16_s(blk + 52u), rd_u16_s(blk + 54u)};
        const uint16_t d16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                   ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d16));
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t scw = sc[ib >> 1];
            const float xdi = xd[ib];
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t sh = (scw >> (6u * (ib & 1u) + 3u * h)) & 7u;
                const float dl = d * static_cast<float>(2u * sh + 1u);
                const uint32_t qhb = static_cast<uint32_t>(qh[ib * 2u + h]);
                int isum = 0;
                for (uint32_t l = 0u; l < 2u; ++l) {
                    const uint32_t gidx = h * 2u + l;
                    const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + gidx]) | (((qhb >> (4u * l)) & 7u) << 8);
                    const int delta_i = ((qhb >> (4u * l + 3u)) & 1u) ? -1 : 1;
                    const uint64_t g = tbl->iq1s_grid[idx];
                    const int8_t* q = xq + ib * 32u + gidx * 8u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const int gv = static_cast<int>(static_cast<int8_t>((g >> (8u * j)) & 0xFFull));
                        isum += (8 * gv + delta_i) * static_cast<int>(q[j]);
                    }
                }
                acc = sycl::fma((dl * 0.125f) * xdi, static_cast<float>(isum), acc);
            }
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_XXS) {
        const float d = rd_f16_s(blk);
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t a0 = rd_u32_s(blk + 2u + ib * 8u);
            const uint32_t a1 = rd_u32_s(blk + 2u + ib * 8u + 4u);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            int isum = 0;
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint64_t g = tbl->iq2xxs_grid[(a0 >> (8u * l)) & 0xFFu];
                const uint8_t sg = tbl->ksigns_iq2xs[(a1 >> (7u * l)) & 0x7Fu];
                const int8_t* q = xq + ib * 32u + l * 8u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    isum += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
            }
            acc = sycl::fma(db * xd[ib], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_XS) {
        const float d = rd_f16_s(blk);
        const uint8_t* sc = blk + 66u;
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t qv = rd_u16_s(blk + 2u + (ib * 4u + l) * 2u);
                const uint64_t g = tbl->iq2xs_grid[qv & 0x1FFu];
                const uint8_t sg = tbl->ksigns_iq2xs[qv >> 9];
                const int8_t* q = xq + ib * 32u + l * 8u;
                int part = 0;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = sycl::fma(db0 * xd[ib], static_cast<float>(s0), acc);
            acc = sycl::fma(db1 * xd[ib], static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_S) {
        const float d = rd_f16_s(blk);
        const uint8_t* qs = blk + 2u;
        const uint8_t* signs = blk + 34u;
        const uint8_t* qh = blk + 66u;
        const uint8_t* sc = blk + 74u;
        float acc = 0.0f;
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + l]) | (((static_cast<uint32_t>(qh[ib]) >> (2u * l)) & 3u) << 8);
                const uint64_t g = tbl->iq2s_grid[idx];
                const uint8_t sg = signs[ib * 4u + l];
                const int8_t* q = xq + ib * 32u + l * 8u;
                int part = 0;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = sycl::fma(db0 * xd[ib], static_cast<float>(s0), acc);
            acc = sycl::fma(db1 * xd[ib], static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtQ4_K) {
        const float d = rd_f16_s(blk), dmin = rd_f16_s(blk + 2u);
        const uint8_t* sc12 = blk + 4u;
        const uint8_t* qs = blk + 16u;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sc0, mn0, sc1, mn1;
            decode_k4_sc_mn_s(c * 2u, sc12, sc0, mn0);
            decode_k4_sc_mn_s(c * 2u + 1u, sc12, sc1, mn1);
            int i0 = 0, q0 = 0, i1 = 0, q1 = 0;
            const uint8_t* qc = qs + c * 32u;
            const int8_t* x0 = xq + c * 64u;
            const int8_t* x1 = xq + c * 64u + 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t b = qc[j];
                const int v0 = static_cast<int>(x0[j]), v1 = static_cast<int>(x1[j]);
                i0 += static_cast<int>(b & 0x0Fu) * v0;
                q0 += v0;
                i1 += static_cast<int>(b >> 4) * v1;
                q1 += v1;
            }
            acc = sycl::fma((d * static_cast<float>(sc0) * static_cast<float>(i0) -
                             dmin * static_cast<float>(mn0) * static_cast<float>(q0)), xd[c * 2u], acc);
            acc = sycl::fma((d * static_cast<float>(sc1) * static_cast<float>(i1) -
                             dmin * static_cast<float>(mn1) * static_cast<float>(q1)), xd[c * 2u + 1u], acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtQ6_K) {
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128u;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192u);
        const float d = rd_f16_s(blk + 208u);
        float acc = 0.0f;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* qlp = ql + h * 64u;
            const uint8_t* qhp = qh + h * 32u;
            const int8_t* scp = sc + h * 8u;
            const int8_t* xp = xq + h * 128u;
            const float* xdp = xd + h * 4u;
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                int s_lo = 0, s_hi = 0;
                const uint32_t qh_sh = sb * 2u;
                const bool use_hi = (sb >= 2u);
                const uint32_t ql_off = (sb & 1u) ? 32u : 0u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t b0 = qlp[ql_off + j];
                    const int w0 = static_cast<int>((use_hi ? (b0 >> 4) : (b0 & 15u)) | (((qhp[j] >> qh_sh) & 3u) << 4)) - 32;
                    s_lo += w0 * static_cast<int>(xp[sb * 32u + j]);
                    const uint8_t b1 = qlp[ql_off + j + 16u];
                    const int w1 = static_cast<int>((use_hi ? (b1 >> 4) : (b1 & 15u)) | (((qhp[j + 16u] >> qh_sh) & 3u) << 4)) - 32;
                    s_hi += w1 * static_cast<int>(xp[sb * 32u + j + 16u]);
                }
                acc = sycl::fma(d * xdp[sb], static_cast<float>(static_cast<int>(scp[sb * 2u]) * s_lo +
                                                                static_cast<int>(scp[sb * 2u + 1u]) * s_hi), acc);
            }
        }
        return acc;
    }
    return 0.0f;
}

template <int QT>
void launch_gemv_sycl(sycl::queue& q, uint32_t sgs_per_wg, const uint8_t* d_w, const int8_t* d_xq,
                      const float* d_xd, float* d_y, const Ds4SyclIqTables* d_iq,
                      uint32_t N, uint32_t K, uint32_t T, uint32_t rb) {
    constexpr auto qi = mv::qtype_info(QT);
    const size_t wg_x = static_cast<size_t>(sgs_per_wg) * 32u;
    const size_t n_wgs = (static_cast<size_t>(N) + sgs_per_wg - 1u) / sgs_per_wg;
    const sycl::range<2> gsize(static_cast<size_t>(T), n_wgs * wg_x);
    const sycl::range<2> lsize(1, wg_x);
    q.submit([&](sycl::handler& h) {
#if DS4_SYCL_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        h.parallel_for(sycl::nd_range<2>(gsize, lsize), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        h.parallel_for(sycl::nd_range<2>(gsize, lsize),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const uint32_t tok = static_cast<uint32_t>(it.get_group(0));
                const auto sg = it.get_sub_group();
                const uint32_t lane = sg.get_local_linear_id();
                const uint32_t sg_id = sg.get_group_linear_id();
                const uint32_t row = static_cast<uint32_t>(it.get_group(1)) * sgs_per_wg + sg_id;
                if (row >= N || tok >= T) return;

                const uint32_t nblk = K / static_cast<uint32_t>(qi.block_elems);
                const uint32_t sb_per_blk = static_cast<uint32_t>(qi.block_elems) / 32u;
                const uint8_t* wrow = d_w + static_cast<size_t>(row) * rb;
                const int8_t* xqt = d_xq + static_cast<size_t>(tok) * K;
                const float* xdt = d_xd + static_cast<size_t>(tok) * (K / 32u);

                float sum = 0.0f;
                for (uint32_t b = lane; b < nblk; b += 32u) {
                    sum += dot_block_q8_sycl<QT>(wrow + static_cast<size_t>(b) * qi.block_bytes,
                                                 xqt + static_cast<size_t>(b) * qi.block_elems,
                                                 xdt + static_cast<size_t>(b) * sb_per_blk, d_iq);
                }
                sum = sg32_sum(sg, sum);
                if (lane == 0u) d_y[static_cast<size_t>(tok) * N + row] = sum;
            });
    });
}

template <int QT>
void launch_gate_up_sycl(sycl::queue& q, uint32_t sgs_per_wg, const uint8_t* d_w1, const uint8_t* d_w3,
                         const int8_t* d_xq, const float* d_xd, float* d_hid, const Ds4SyclIqTables* d_iq,
                         uint32_t FF, uint32_t D, uint32_t T, uint32_t rb, float lim) {
    constexpr auto qi = mv::qtype_info(QT);
    const size_t wg_x = static_cast<size_t>(sgs_per_wg) * 32u;
    const size_t n_wgs = (static_cast<size_t>(FF) + sgs_per_wg - 1u) / sgs_per_wg;
    const sycl::range<2> gsize(static_cast<size_t>(T), n_wgs * wg_x);
    const sycl::range<2> lsize(1, wg_x);
    q.submit([&](sycl::handler& h) {
#if DS4_SYCL_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        h.parallel_for(sycl::nd_range<2>(gsize, lsize), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        h.parallel_for(sycl::nd_range<2>(gsize, lsize),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const uint32_t tok = static_cast<uint32_t>(it.get_group(0));
                const auto sg = it.get_sub_group();
                const uint32_t lane = sg.get_local_linear_id();
                const uint32_t sg_id = sg.get_group_linear_id();
                const uint32_t row = static_cast<uint32_t>(it.get_group(1)) * sgs_per_wg + sg_id;
                if (row >= FF || tok >= T) return;

                const uint32_t nblk = D / static_cast<uint32_t>(qi.block_elems);
                const uint32_t sb_per_blk = static_cast<uint32_t>(qi.block_elems) / 32u;
                const uint8_t* w1r = d_w1 + static_cast<size_t>(row) * rb;
                const uint8_t* w3r = d_w3 + static_cast<size_t>(row) * rb;
                const int8_t* xqt = d_xq + static_cast<size_t>(tok) * D;
                const float* xdt = d_xd + static_cast<size_t>(tok) * (D / 32u);

                float g = 0.0f, u = 0.0f;
                for (uint32_t b = lane; b < nblk; b += 32u) {
                    const int8_t* xb = xqt + static_cast<size_t>(b) * qi.block_elems;
                    const float* xdb = xdt + static_cast<size_t>(b) * sb_per_blk;
                    g += dot_block_q8_sycl<QT>(w1r + static_cast<size_t>(b) * qi.block_bytes, xb, xdb, d_iq);
                    u += dot_block_q8_sycl<QT>(w3r + static_cast<size_t>(b) * qi.block_bytes, xb, xdb, d_iq);
                }
                g = sg32_sum(sg, g);
                u = sg32_sum(sg, u);
                if (lane == 0u) d_hid[static_cast<size_t>(tok) * FF + row] = swiglu_clamped_s(g, u, lim);
            });
    });
}

}  // namespace

struct SyclBackend::Impl {
    sycl::queue q;
    std::string dev_name;
    uint64_t vram_bytes = 0;
    mv::SyclArch arch = mv::SyclArch::Unknown;
    mv::SyclArchTuning tuning = mv::sycl_arch_tuning(mv::SyclArch::Unknown);
    Ds4SyclIqTables* d_iq = nullptr;
};

SyclBackend::~SyclBackend() { shutdown(); }

bool SyclBackend::init(int device_index, std::string& err) {
    shutdown();
    try {
        std::vector<sycl::device> gpus;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        }
        if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.empty() || device_index < 0 || device_index >= static_cast<int>(gpus.size())) {
            err = "No SYCL GPU device found";
            return false;
        }
        sycl::device dev = gpus[static_cast<size_t>(device_index)];
        sycl::queue q(dev, sycl::property::queue::in_order{});

        Ds4SyclIqTables h_iq{};
        std::memcpy(h_iq.iq1s_grid, iq1s_grid, sizeof(h_iq.iq1s_grid));
        std::memcpy(h_iq.iq2s_grid, iq2s_grid, sizeof(h_iq.iq2s_grid));
        std::memcpy(h_iq.iq2xs_grid, iq2xs_grid, sizeof(h_iq.iq2xs_grid));
        std::memcpy(h_iq.iq2xxs_grid, iq2xxs_grid, sizeof(h_iq.iq2xxs_grid));
        std::memcpy(h_iq.iq3s_grid, iq3s_grid, sizeof(h_iq.iq3s_grid));
        std::memcpy(h_iq.iq3xxs_grid, iq3xxs_grid, sizeof(h_iq.iq3xxs_grid));
        std::memcpy(h_iq.ksigns_iq2xs, ksigns_iq2xs, sizeof(h_iq.ksigns_iq2xs));
        std::memcpy(h_iq.kvalues_iq4nl, kvalues_iq4nl, sizeof(h_iq.kvalues_iq4nl));
        std::memcpy(h_iq.kvalues_fp4, kvalues_fp4, sizeof(h_iq.kvalues_fp4));

        auto* d_iq = sycl::malloc_device<Ds4SyclIqTables>(1, q);
        if (!d_iq) { err = "sycl::malloc_device failed for IQ tables"; return false; }
        q.memcpy(d_iq, &h_iq, sizeof(Ds4SyclIqTables)).wait();

        impl_ = new Impl{std::move(q), {}, 0, mv::SyclArch::Unknown, mv::sycl_arch_tuning(mv::SyclArch::Unknown), d_iq};
        impl_->dev_name = dev.get_info<sycl::info::device::name>();
        impl_->vram_bytes = dev.get_info<sycl::info::device::global_mem_size>();
        impl_->arch = mv::classify_sycl_device_name(impl_->dev_name.c_str());
        impl_->tuning = mv::sycl_arch_tuning(impl_->arch);
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

void SyclBackend::shutdown() {
    if (!impl_) return;
    if (impl_->d_iq) sycl::free(impl_->d_iq, impl_->q);
    delete impl_;
    impl_ = nullptr;
}

bool SyclBackend::ready() const noexcept { return impl_ != nullptr; }
std::string SyclBackend::device_name() const { return impl_ ? impl_->dev_name : ""; }
uint64_t SyclBackend::total_vram_bytes() const noexcept { return impl_ ? impl_->vram_bytes : 0; }
mv::SyclArch SyclBackend::arch() const noexcept { return impl_ ? impl_->arch : mv::SyclArch::Unknown; }
mv::SyclArchTuning SyclBackend::tuning() const noexcept { return impl_ ? impl_->tuning : mv::sycl_arch_tuning(mv::SyclArch::Unknown); }
bool SyclBackend::vision_use_gpu(mv::VisionMode mode) const noexcept {
    if (!impl_) return false;
    const bool is_uma = (impl_->arch == mv::SyclArch::XeLPG);
    return mv::resolve_vision_use_gpu(mode, impl_->vram_bytes, is_uma);
}

bool SyclBackend::alloc_device(size_t bytes, void** ptr, std::string& err) {
    *ptr = nullptr;
    if (!impl_) { err = "SyclBackend not initialized"; return false; }
    *ptr = sycl::malloc_device(bytes > 0 ? bytes : 16u, impl_->q);
    if (!*ptr) { err = "sycl::malloc_device failed"; return false; }
    return true;
}
void SyclBackend::free_device(void* ptr) { if (impl_ && ptr) sycl::free(ptr, impl_->q); }
bool SyclBackend::copy_h2d(void* dst, const void* src, size_t bytes) {
    if (!impl_) return false;
    impl_->q.memcpy(dst, src, bytes).wait();
    return true;
}
bool SyclBackend::copy_d2h(void* dst, const void* src, size_t bytes) {
    if (!impl_) return false;
    impl_->q.memcpy(dst, src, bytes).wait();
    return true;
}
bool SyclBackend::sync() { if (!impl_) return false; impl_->q.wait(); return true; }

bool SyclBackend::quant_q8_0(const float* d_x, int8_t* d_xq, float* d_xd,
                             uint32_t rows, uint32_t K, double* elapsed_ms) {
    if (!impl_ || (K % 32u) != 0) return false;
    auto t0 = std::chrono::steady_clock::now();
    const sycl::range<2> gsize(rows, K);
    const sycl::range<2> lsize(1, 32);
    impl_->q.parallel_for(sycl::nd_range<2>(gsize, lsize),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const uint32_t row = static_cast<uint32_t>(it.get_group(0));
            const uint32_t sb  = static_cast<uint32_t>(it.get_group(1));
            const auto sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const size_t idx = static_cast<size_t>(row) * K + sb * 32u + lane;
            const float v = d_x[idx];
            const float amax = sg32_max(sg, sycl::fabs(v));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qv = static_cast<int>(sycl::rint(v * inv_d));
            qv = sycl::clamp(qv, -127, 127);
            d_xq[idx] = static_cast<int8_t>(qv);
            if (lane == 0u) d_xd[static_cast<size_t>(row) * (K / 32u) + sb] = d;
        }).wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::q10_dequant(const uint8_t* d_w, void* d_out, uint32_t rows, uint32_t K,
                              bool out_f16, double* elapsed_ms) {
    if (!impl_ || (K % 128u) != 0) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(mv::kQtQ1_0, K));
    auto* out_f32 = out_f16 ? nullptr : static_cast<float*>(d_out);
    auto* out_h16 = out_f16 ? static_cast<uint16_t*>(d_out) : nullptr;
    auto t0 = std::chrono::steady_clock::now();
    impl_->q.parallel_for(sycl::range<2>(rows, K), [=](sycl::item<2> it) {
        const uint32_t row = static_cast<uint32_t>(it.get_id(0));
        const uint32_t col = static_cast<uint32_t>(it.get_id(1));
        const uint32_t blk = col >> 7;
        const uint32_t j   = col & 127u;
        const uint8_t* b = d_w + static_cast<size_t>(row) * rb + static_cast<size_t>(blk) * 18u;
        const float d = rd_f16_s(b);
        const float v = ((b[2u + (j >> 3)] >> (j & 7u)) & 1u) ? d : -d;
        const size_t idx = static_cast<size_t>(row) * K + col;
        if (out_f16) out_h16[idx] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
        else out_f32[idx] = v;
    }).wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::gemv_q8(int qtype, const uint8_t* d_w, const int8_t* d_xq, const float* d_xd,
                          float* d_y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms) {
    if (!impl_) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(qtype, K));
    if (rb == 0) return false;
    const uint32_t sgs = static_cast<uint32_t>((qtype == mv::kQtQ1_0) ? impl_->tuning.q10_sgs_per_wg
                                                                      : impl_->tuning.gemv_sgs_per_wg);
    auto t0 = std::chrono::steady_clock::now();
    if (qtype == mv::kQtQ1_0 &&
        sycl_q10::q10_mv_esimd(impl_->q, sycl_rt::current_device(), d_w, rb, d_xq, d_xd,
                               d_y, N, nullptr, 1.0f, static_cast<int>(N), static_cast<int>(K), static_cast<int>(T))) {
        impl_->q.wait();
        if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    switch (qtype) {
        case mv::kQtQ1_0:    launch_gemv_sycl<mv::kQtQ1_0>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtMXFP4:   launch_gemv_sycl<mv::kQtMXFP4>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ8_0:    launch_gemv_sycl<mv::kQtQ8_0>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ4_NL:  launch_gemv_sycl<mv::kQtIQ4_NL>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ1_S:   launch_gemv_sycl<mv::kQtIQ1_S>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ1_M:   launch_gemv_sycl<mv::kQtIQ1_M>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_XXS: launch_gemv_sycl<mv::kQtIQ2_XXS>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_XS:  launch_gemv_sycl<mv::kQtIQ2_XS>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_S:   launch_gemv_sycl<mv::kQtIQ2_S>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ4_K:    launch_gemv_sycl<mv::kQtQ4_K>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ6_K:    launch_gemv_sycl<mv::kQtQ6_K>(impl_->q, sgs, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        default: return false;
    }
    impl_->q.wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::moe_gate_up_q8(int qtype, const uint8_t* d_w1, const uint8_t* d_w3,
                                 const int8_t* d_xq, const float* d_xd, float* d_hid,
                                 uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms) {
    if (!impl_) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(qtype, D));
    if (rb == 0) return false;
    const uint32_t sgs = static_cast<uint32_t>((qtype == mv::kQtQ1_0) ? impl_->tuning.q10_sgs_per_wg
                                                                      : impl_->tuning.gemv_sgs_per_wg);
    auto t0 = std::chrono::steady_clock::now();
    if (qtype == mv::kQtQ1_0 &&
        sycl_q10::q10_single_gu_esimd(impl_->q, sycl_rt::current_device(), d_w1, d_w3, rb, d_xq, d_xd, d_hid,
                                      static_cast<int>(FF), static_cast<int>(D), static_cast<int>(T), limit)) {
        impl_->q.wait();
        if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    switch (qtype) {
        case mv::kQtQ1_0:    launch_gate_up_sycl<mv::kQtQ1_0>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtMXFP4:   launch_gate_up_sycl<mv::kQtMXFP4>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ8_0:    launch_gate_up_sycl<mv::kQtQ8_0>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ4_NL:  launch_gate_up_sycl<mv::kQtIQ4_NL>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ1_S:   launch_gate_up_sycl<mv::kQtIQ1_S>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ1_M:   launch_gate_up_sycl<mv::kQtIQ1_M>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_XXS: launch_gate_up_sycl<mv::kQtIQ2_XXS>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_XS:  launch_gate_up_sycl<mv::kQtIQ2_XS>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_S:   launch_gate_up_sycl<mv::kQtIQ2_S>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ4_K:    launch_gate_up_sycl<mv::kQtQ4_K>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ6_K:    launch_gate_up_sycl<mv::kQtQ6_K>(impl_->q, sgs, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        default: return false;
    }
    impl_->q.wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::engram_dequant(mv::EngramFormat fmt, const uint8_t* d_rows, const uint8_t* d_scales,
                                 float* d_out, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                                 double* elapsed_ms) {
    if (!impl_) return false;
    const uint32_t fmt_u = static_cast<uint32_t>(fmt);
    const uint8_t* sc_ptr = d_scales ? d_scales : d_rows;
    const Ds4SyclIqTables* d_iq = impl_->d_iq;
    auto t0 = std::chrono::steady_clock::now();
    impl_->q.parallel_for(sycl::range<2>(n_rows, hd), [=](sycl::item<2> it) {
        const uint32_t r = static_cast<uint32_t>(it.get_id(0));
        const uint32_t e = static_cast<uint32_t>(it.get_id(1));
        const uint8_t* row = d_rows + static_cast<size_t>(r) * row_stride;
        float val = 0.0f;
        if (fmt_u == 0u) {
            const uint8_t sb = sc_ptr[static_cast<size_t>(r) * (hd / 32u) + (e >> 5)];
            val = fp8_e4m3fn_to_f32_s(row[e]) * e8m0_scale_to_f32_s(sb);
        } else if (fmt_u == 4u) {
            val = bf16_to_f32_s(static_cast<uint16_t>(rd_u16_s(row + e * 2u)));
        } else if (fmt_u == 5u) {
            const uint8_t* blk = row + static_cast<size_t>(e >> 5) * 34u;
            val = rd_f16_s(blk) * static_cast<float>(static_cast<int8_t>(blk[2u + (e & 31u)]));
        } else if (fmt_u == 2u) {
            const uint8_t* blk = row + static_cast<size_t>(e >> 5) * 18u;
            const uint32_t j = e & 31u;
            const uint8_t q = blk[2u + (j & 15u)];
            const uint32_t nib = (j < 16u) ? (q & 0x0Fu) : (q >> 4);
            val = rd_f16_s(blk) * static_cast<float>(d_iq->kvalues_iq4nl[nib]);
        }
        d_out[static_cast<size_t>(r) * hd + e] = val;
    }).wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::vision_rmsnorm(const float* d_x, const uint16_t* d_w, uint16_t* d_out,
                                 uint32_t rows, uint32_t dim, float eps, double* elapsed_ms) {
    if (!impl_) return false;
    auto t0 = std::chrono::steady_clock::now();
    impl_->q.parallel_for(sycl::nd_range<1>(rows * 32u, 32u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const uint32_t row = static_cast<uint32_t>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const uint32_t lane = sg.get_local_linear_id();
            const float* xr = d_x + static_cast<size_t>(row) * dim;
            float ss = 0.0f;
            for (uint32_t i = lane; i < dim; i += 32u) ss = sycl::fma(xr[i], xr[i], ss);
            ss = sg32_sum(sg, ss);
            const float inv = sycl::rsqrt(ss / static_cast<float>(dim) + eps);
            uint16_t* yr = d_out + static_cast<size_t>(row) * dim;
            for (uint32_t i = lane; i < dim; i += 32u) {
                yr[i] = f32_to_bf16_s(xr[i] * inv * bf16_to_f32_s(d_w[i]));
            }
        }).wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool SyclBackend::vision_bf16_gemm(const uint16_t* d_a, const uint16_t* d_b, float* d_c,
                                   uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms) {
    if (!impl_) return false;
    auto t0 = std::chrono::steady_clock::now();
    impl_->q.parallel_for(sycl::range<2>(M, N), [=](sycl::item<2> it) {
        const uint32_t row = static_cast<uint32_t>(it.get_id(0));
        const uint32_t col = static_cast<uint32_t>(it.get_id(1));
        const uint16_t* ar = d_a + static_cast<size_t>(row) * K;
        const uint16_t* br = d_b + static_cast<size_t>(col) * K;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) acc = sycl::fma(bf16_to_f32_s(ar[k]), bf16_to_f32_s(br[k]), acc);
        d_c[static_cast<size_t>(row) * N + col] = acc;
    }).wait();
    if (elapsed_ms) *elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::ds4::sycl_mv
