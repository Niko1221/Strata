// engine/src/dsv41/hip/ds4_hip_kernels.hip
// 100% Cleanroom AMD HIP Wave32 kernels for DeepSeek-V4.1-Flash-1214 (strata-dsv41).
// Strict per-architecture separation: RDNA4 (gfx120x) != RDNA3 (gfx110x) != RDNA35 (gfx115x) != RDNA2 (gfx103x).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_hip_backend.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::ds4::hip {
namespace {

struct Ds4HipIqTables {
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

__device__ __forceinline__ uint32_t rd_u16_d(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t rd_u32_d(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float rd_f16_d(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(rd_u16_d(p))));
}

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float e8m0_to_f32_half_d(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32_d(uint8_t c) {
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
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e8m0_scale_to_f32_d(uint8_t sb) {
    if (sb == 0xFFu) return __uint_as_float(0x7FC00000u);
    if (sb == 0u) return 5.877471754111438e-39f;
    return __uint_as_float(static_cast<uint32_t>(sb) << 23);
}

__device__ __forceinline__ void decode_k4_sc_mn_d(uint32_t idx, const uint8_t* sc12, uint32_t& sc, uint32_t& mn) {
    if (idx < 4u) {
        sc = static_cast<uint32_t>(sc12[idx] & 63u);
        mn = static_cast<uint32_t>(sc12[idx + 4u] & 63u);
    } else {
        sc = static_cast<uint32_t>((sc12[idx + 4u] & 0x0Fu) | ((sc12[idx - 4u] >> 6) << 4));
        mn = static_cast<uint32_t>((sc12[idx + 4u] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 32));
    }
    return v;
}

__device__ __forceinline__ float swiglu_clamped_d(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fmaxf(-lim, fminf(lim, u));
    }
    return (g / (1.0f + expf(-g))) * u;
}

// ---- 1. Activation Q8_0 Quantizer ----
__global__ void k_hip_quant_q8_0(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd,
                                 uint32_t rows, uint32_t K) {
    const uint32_t row = blockIdx.y;
    const uint32_t sb  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= rows || sb * 32u >= K) return;
    const size_t idx = static_cast<size_t>(row) * K + sb * 32u + lane;
    const float v = x[idx];
    const float amax = wave32_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    xq[idx] = static_cast<int8_t>(q);
    if (lane == 0u) xd[static_cast<size_t>(row) * (K / 32u) + sb] = d;
}

// ---- 2. Block-Level Dot Product (Template-Specialized per QType) ----
template <int QT>
__device__ __forceinline__ float dot_block_q8_hip(const uint8_t* __restrict__ blk,
                                                  const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xd,
                                                  const Ds4HipIqTables* __restrict__ tbl) {
    if constexpr (QT == mv::kQtQ1_0) {
        // Native Q1_0 (18 B / 128 elems: fp16 d + 16 B LSB-first sign bits)
        const float d = rd_f16_d(blk);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            const uint32_t m32 = rd_u32_d(blk + 2u + sb * 4u);
            const int8_t* q = xq + sb * 32u;
            int isum = 0;
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const int xv = static_cast<int>(q[j]);
                isum += ((m32 >> j) & 1u) ? xv : -xv;
            }
            acc = fmaf(d * xd[sb], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtMXFP4) {
        // MXFP4 (17 B / 32 elems, DSpark-3 MoE drafter)
        const float d = e8m0_to_f32_half_d(blk[0]);
        const uint8_t* qs = blk + 1u;
        int isum = 0;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t b = qs[j];
            isum += static_cast<int>(tbl->kvalues_fp4[b & 0x0Fu]) * static_cast<int>(xq[j]) +
                    static_cast<int>(tbl->kvalues_fp4[b >> 4]) * static_cast<int>(xq[j + 16u]);
        }
        return (d * xd[0]) * static_cast<float>(isum);
    } else if constexpr (QT == mv::kQtQ8_0) {
        const float d = rd_f16_d(blk);
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2u);
        int isum = 0;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) isum += static_cast<int>(wq[j]) * static_cast<int>(xq[j]);
        return (d * xd[0]) * static_cast<float>(isum);
    } else if constexpr (QT == mv::kQtIQ4_NL) {
        const float d = rd_f16_d(blk);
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
        const float d = rd_f16_d(blk);
        const uint8_t* qs = blk + 2u;
        const uint8_t* qh = blk + 34u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t qhv = rd_u16_d(qh + ib * 2u);
            const float dl = d * static_cast<float>(2u * ((qhv >> 12) & 7u) + 1u);
            const int delta_i = (qhv & 0x8000u) ? -1 : 1;
            int isum = 0;
#pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + l]) | (((qhv >> (3u * l)) & 7u) << 8);
                const uint64_t g = tbl->iq1s_grid[idx];
                const int8_t* q = xq + ib * 32u + l * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>(static_cast<int8_t>((g >> (8u * j)) & 0xFFull));
                    isum += (8 * gv + delta_i) * static_cast<int>(q[j]);
                }
            }
            acc = fmaf((dl * 0.125f) * xd[ib], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ1_M) {
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32u;
        const uint32_t sc[4] = {rd_u16_d(blk + 48u), rd_u16_d(blk + 50u), rd_u16_d(blk + 52u), rd_u16_d(blk + 54u)};
        const uint16_t d16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                   ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = __half2float(__ushort_as_half(d16));
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t scw = sc[ib >> 1];
            const float xdi = xd[ib];
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t sh = (scw >> (6u * (ib & 1u) + 3u * h)) & 7u;
                const float dl = d * static_cast<float>(2u * sh + 1u);
                const uint32_t qhb = static_cast<uint32_t>(qh[ib * 2u + h]);
                int isum = 0;
#pragma unroll
                for (uint32_t l = 0u; l < 2u; ++l) {
                    const uint32_t gidx = h * 2u + l;
                    const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + gidx]) | (((qhb >> (4u * l)) & 7u) << 8);
                    const int delta_i = ((qhb >> (4u * l + 3u)) & 1u) ? -1 : 1;
                    const uint64_t g = tbl->iq1s_grid[idx];
                    const int8_t* q = xq + ib * 32u + gidx * 8u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const int gv = static_cast<int>(static_cast<int8_t>((g >> (8u * j)) & 0xFFull));
                        isum += (8 * gv + delta_i) * static_cast<int>(q[j]);
                    }
                }
                acc = fmaf((dl * 0.125f) * xdi, static_cast<float>(isum), acc);
            }
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_XXS) {
        const float d = rd_f16_d(blk);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const uint32_t a0 = rd_u32_d(blk + 2u + ib * 8u);
            const uint32_t a1 = rd_u32_d(blk + 2u + ib * 8u + 4u);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            int isum = 0;
#pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint64_t g = tbl->iq2xxs_grid[(a0 >> (8u * l)) & 0xFFu];
                const uint8_t sg = tbl->ksigns_iq2xs[(a1 >> (7u * l)) & 0x7Fu];
                const int8_t* q = xq + ib * 32u + l * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    isum += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
            }
            acc = fmaf(db * xd[ib], static_cast<float>(isum), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_XS) {
        const float d = rd_f16_d(blk);
        const uint8_t* sc = blk + 66u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t qv = rd_u16_d(blk + 2u + (ib * 4u + l) * 2u);
                const uint64_t g = tbl->iq2xs_grid[qv & 0x1FFu];
                const uint8_t sg = tbl->ksigns_iq2xs[qv >> 9];
                const int8_t* q = xq + ib * 32u + l * 8u;
                int part = 0;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = fmaf(db0 * xd[ib], static_cast<float>(s0), acc);
            acc = fmaf(db1 * xd[ib], static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtIQ2_S) {
        const float d = rd_f16_d(blk);
        const uint8_t* qs = blk + 2u;
        const uint8_t* signs = blk + 34u;
        const uint8_t* qh = blk + 66u;
        const uint8_t* sc = blk + 74u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4u + l]) | (((static_cast<uint32_t>(qh[ib]) >> (2u * l)) & 3u) << 8);
                const uint64_t g = tbl->iq2s_grid[idx];
                const uint8_t sg = signs[ib * 4u + l];
                const int8_t* q = xq + ib * 32u + l * 8u;
                int part = 0;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int gv = static_cast<int>((g >> (8u * j)) & 0xFFull);
                    part += (((sg >> j) & 1u) ? -gv : gv) * static_cast<int>(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = fmaf(db0 * xd[ib], static_cast<float>(s0), acc);
            acc = fmaf(db1 * xd[ib], static_cast<float>(s1), acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtQ4_K) {
        const float d = rd_f16_d(blk), dmin = rd_f16_d(blk + 2u);
        const uint8_t* sc12 = blk + 4u;
        const uint8_t* qs = blk + 16u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t sc0, mn0, sc1, mn1;
            decode_k4_sc_mn_d(c * 2u, sc12, sc0, mn0);
            decode_k4_sc_mn_d(c * 2u + 1u, sc12, sc1, mn1);
            int i0 = 0, q0 = 0, i1 = 0, q1 = 0;
            const uint8_t* qc = qs + c * 32u;
            const int8_t* x0 = xq + c * 64u;
            const int8_t* x1 = xq + c * 64u + 32u;
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t b = qc[j];
                const int v0 = static_cast<int>(x0[j]), v1 = static_cast<int>(x1[j]);
                i0 += static_cast<int>(b & 0x0Fu) * v0;
                q0 += v0;
                i1 += static_cast<int>(b >> 4) * v1;
                q1 += v1;
            }
            acc = fmaf((d * static_cast<float>(sc0) * static_cast<float>(i0) -
                        dmin * static_cast<float>(mn0) * static_cast<float>(q0)), xd[c * 2u], acc);
            acc = fmaf((d * static_cast<float>(sc1) * static_cast<float>(i1) -
                        dmin * static_cast<float>(mn1) * static_cast<float>(q1)), xd[c * 2u + 1u], acc);
        }
        return acc;
    } else if constexpr (QT == mv::kQtQ6_K) {
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128u;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192u);
        const float d = rd_f16_d(blk + 208u);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* qlp = ql + h * 64u;
            const uint8_t* qhp = qh + h * 32u;
            const int8_t* scp = sc + h * 8u;
            const int8_t* xp = xq + h * 128u;
            const float* xdp = xd + h * 4u;
#pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                int s_lo = 0, s_hi = 0;
                const uint32_t qh_sh = sb * 2u;
                const bool use_hi = (sb >= 2u);
                const uint32_t ql_off = (sb & 1u) ? 32u : 0u;
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t b0 = qlp[ql_off + j];
                    const int w0 = static_cast<int>((use_hi ? (b0 >> 4) : (b0 & 15u)) | (((qhp[j] >> qh_sh) & 3u) << 4)) - 32;
                    s_lo += w0 * static_cast<int>(xp[sb * 32u + j]);
                    const uint8_t b1 = qlp[ql_off + j + 16u];
                    const int w1 = static_cast<int>((use_hi ? (b1 >> 4) : (b1 & 15u)) | (((qhp[j + 16u] >> qh_sh) & 3u) << 4)) - 32;
                    s_hi += w1 * static_cast<int>(xp[sb * 32u + j + 16u]);
                }
                acc = fmaf(d * xdp[sb], static_cast<float>(static_cast<int>(scp[sb * 2u]) * s_lo +
                                                           static_cast<int>(scp[sb * 2u + 1u]) * s_hi), acc);
            }
        }
        return acc;
    }
    return 0.0f;
}

template <int QT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
k_hip_gemv_q8(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
              float* __restrict__ y, const Ds4HipIqTables* __restrict__ tbl,
              uint32_t N, uint32_t K, uint32_t T, uint32_t row_bytes) {
    constexpr auto qi = mv::qtype_info(QT);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * WARPS + warp;
    const uint32_t tok = blockIdx.y;
    if (row >= N || tok >= T) return;

    const uint32_t nblk = K / static_cast<uint32_t>(qi.block_elems);
    const uint32_t sb_per_blk = static_cast<uint32_t>(qi.block_elems) / 32u;
    const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
    const int8_t* xqt = xq + static_cast<size_t>(tok) * K;
    const float* xdt = xd + static_cast<size_t>(tok) * (K / 32u);

    float sum = 0.0f;
    for (uint32_t b = lane; b < nblk; b += 32u) {
        sum += dot_block_q8_hip<QT>(wrow + static_cast<size_t>(b) * qi.block_bytes,
                                    xqt + static_cast<size_t>(b) * qi.block_elems,
                                    xdt + static_cast<size_t>(b) * sb_per_blk, tbl);
    }
    sum = wave32_sum(sum);
    if (lane == 0u) y[static_cast<size_t>(tok) * N + row] = sum;
}

template <int QT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
k_hip_moe_gate_up_q8(const uint8_t* __restrict__ W1, const uint8_t* __restrict__ W3,
                     const int8_t* __restrict__ xq, const float* __restrict__ xd,
                     float* __restrict__ hid, const Ds4HipIqTables* __restrict__ tbl,
                     uint32_t FF, uint32_t D, uint32_t T, uint32_t row_bytes, float limit) {
    constexpr auto qi = mv::qtype_info(QT);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * WARPS + warp;
    const uint32_t tok = blockIdx.y;
    if (row >= FF || tok >= T) return;

    const uint32_t nblk = D / static_cast<uint32_t>(qi.block_elems);
    const uint32_t sb_per_blk = static_cast<uint32_t>(qi.block_elems) / 32u;
    const uint8_t* w1r = W1 + static_cast<size_t>(row) * row_bytes;
    const uint8_t* w3r = W3 + static_cast<size_t>(row) * row_bytes;
    const int8_t* xqt = xq + static_cast<size_t>(tok) * D;
    const float* xdt = xd + static_cast<size_t>(tok) * (D / 32u);

    float g = 0.0f, u = 0.0f;
    for (uint32_t b = lane; b < nblk; b += 32u) {
        const int8_t* xb = xqt + static_cast<size_t>(b) * qi.block_elems;
        const float* xdb = xdt + static_cast<size_t>(b) * sb_per_blk;
        g += dot_block_q8_hip<QT>(w1r + static_cast<size_t>(b) * qi.block_bytes, xb, xdb, tbl);
        u += dot_block_q8_hip<QT>(w3r + static_cast<size_t>(b) * qi.block_bytes, xb, xdb, tbl);
    }
    g = wave32_sum(g);
    u = wave32_sum(u);
    if (lane == 0u) hid[static_cast<size_t>(tok) * FF + row] = swiglu_clamped_d(g, u, limit);
}

// ---- 3. Q1_0 Dequant (F32 / F16) ----
__global__ void k_hip_q10_dequant(const uint8_t* __restrict__ W, float* __restrict__ out_f32,
                                  uint16_t* __restrict__ out_f16, uint32_t rows, uint32_t K,
                                  uint32_t row_bytes, bool f16) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= rows || col >= K) return;
    const uint32_t blk = col >> 7;
    const uint32_t j   = col & 127u;
    const uint8_t* b = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(blk) * 18u;
    const float d = rd_f16_d(b);
    const float v = ((b[2u + (j >> 3)] >> (j & 7u)) & 1u) ? d : -d;
    const size_t idx = static_cast<size_t>(row) * K + col;
    if (f16) out_f16[idx] = __half_as_ushort(__float2half_rn(v));
    else out_f32[idx] = v;
}

// ---- 4. All-4-Format Engram Dequantizer (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5) ----
__global__ void k_hip_engram_dequant(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ scales,
                                     float* __restrict__ out, const Ds4HipIqTables* __restrict__ tbl,
                                     uint32_t n_rows, uint32_t hd, uint32_t fmt, uint32_t row_stride) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= n_rows || e >= hd) return;
    const uint8_t* row = rows + static_cast<size_t>(r) * row_stride;
    float val = 0.0f;
    if (fmt == 0u) {
        const uint8_t sb = scales[static_cast<size_t>(r) * (hd / 32u) + (e >> 5)];
        val = fp8_e4m3fn_to_f32_d(row[e]) * e8m0_scale_to_f32_d(sb);
    } else if (fmt == 4u) {
        val = bf16_to_f32_d(static_cast<uint16_t>(rd_u16_d(row + e * 2u)));
    } else if (fmt == 5u) {
        const uint8_t* blk = row + static_cast<size_t>(e >> 5) * 34u;
        val = rd_f16_d(blk) * static_cast<float>(static_cast<int8_t>(blk[2u + (e & 31u)]));
    } else if (fmt == 2u) {
        const uint8_t* blk = row + static_cast<size_t>(e >> 5) * 18u;
        const uint32_t j = e & 31u;
        const uint8_t q = blk[2u + (j & 15u)];
        const uint32_t nib = (j < 16u) ? (q & 0x0Fu) : (q >> 4);
        val = rd_f16_d(blk) * static_cast<float>(tbl->kvalues_iq4nl[nib]);
    }
    out[static_cast<size_t>(r) * hd + e] = val;
}

// ---- 5. Cleanroom Vision Kernels ----
__global__ void k_hip_vision_rmsnorm(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                     uint16_t* __restrict__ out, uint32_t rows, uint32_t dim, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const float* xr = x + static_cast<size_t>(row) * dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    ss = wave32_sum(ss);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) red[warp] = ss;
    __syncthreads();
    float tot = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
    tot = wave32_sum(tot);
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    uint16_t* yr = out + static_cast<size_t>(row) * dim;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = f32_to_bf16_d(xr[i] * inv * bf16_to_f32_d(w[i]));
    }
}

__global__ void k_hip_vision_bf16_gemm(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                                       float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    const uint16_t* ar = A + static_cast<size_t>(row) * K;
    const uint16_t* br = B + static_cast<size_t>(col) * K;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) acc = fmaf(bf16_to_f32_d(ar[k]), bf16_to_f32_d(br[k]), acc);
    C[static_cast<size_t>(row) * N + col] = acc;
}

template <int QT>
bool dispatch_gemv_t(int warps, const uint8_t* w, const int8_t* xq, const float* xd, float* y,
                     const Ds4HipIqTables* tbl, uint32_t N, uint32_t K, uint32_t T, uint32_t rb) {
    if (warps >= 8) {
        dim3 grid((N + 7u) / 8u, T);
        hipLaunchKernelGGL((k_hip_gemv_q8<QT, 8>), grid, dim3(256), 0, 0, w, xq, xd, y, tbl, N, K, T, rb);
    } else {
        dim3 grid((N + 3u) / 4u, T);
        hipLaunchKernelGGL((k_hip_gemv_q8<QT, 4>), grid, dim3(128), 0, 0, w, xq, xd, y, tbl, N, K, T, rb);
    }
    return hipPeekAtLastError() == hipSuccess;
}

template <int QT>
bool dispatch_gate_up_t(int warps, const uint8_t* w1, const uint8_t* w3, const int8_t* xq, const float* xd,
                        float* hid, const Ds4HipIqTables* tbl, uint32_t FF, uint32_t D, uint32_t T,
                        uint32_t rb, float lim) {
    if (warps >= 8) {
        dim3 grid((FF + 7u) / 8u, T);
        hipLaunchKernelGGL((k_hip_moe_gate_up_q8<QT, 8>), grid, dim3(256), 0, 0, w1, w3, xq, xd, hid, tbl, FF, D, T, rb, lim);
    } else {
        dim3 grid((FF + 3u) / 4u, T);
        hipLaunchKernelGGL((k_hip_moe_gate_up_q8<QT, 4>), grid, dim3(128), 0, 0, w1, w3, xq, xd, hid, tbl, FF, D, T, rb, lim);
    }
    return hipPeekAtLastError() == hipSuccess;
}

}  // namespace

struct HipBackend::Impl {
    int dev_id = 0;
    std::string dev_name;
    std::string gcn_arch;
    uint64_t vram_bytes = 0;
    mv::HipArch arch = mv::HipArch::Unknown;
    mv::HipArchTuning tuning = mv::hip_arch_tuning(mv::HipArch::Unknown);
    Ds4HipIqTables* d_iq = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
};

HipBackend::~HipBackend() { shutdown(); }

bool HipBackend::init(int device_id, std::string& err) {
    shutdown();
    int cnt = 0;
    hipError_t he = hipGetDeviceCount(&cnt);
    if (he != hipSuccess || cnt <= 0 || device_id < 0 || device_id >= cnt) {
        err = "No valid HIP device found";
        return false;
    }
    if (hipSetDevice(device_id) != hipSuccess) {
        err = "hipSetDevice failed";
        return false;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
        err = "hipGetDeviceProperties failed";
        return false;
    }
    Ds4HipIqTables h_iq{};
    std::memcpy(h_iq.iq1s_grid, iq1s_grid, sizeof(h_iq.iq1s_grid));
    std::memcpy(h_iq.iq2s_grid, iq2s_grid, sizeof(h_iq.iq2s_grid));
    std::memcpy(h_iq.iq2xs_grid, iq2xs_grid, sizeof(h_iq.iq2xs_grid));
    std::memcpy(h_iq.iq2xxs_grid, iq2xxs_grid, sizeof(h_iq.iq2xxs_grid));
    std::memcpy(h_iq.iq3s_grid, iq3s_grid, sizeof(h_iq.iq3s_grid));
    std::memcpy(h_iq.iq3xxs_grid, iq3xxs_grid, sizeof(h_iq.iq3xxs_grid));
    std::memcpy(h_iq.ksigns_iq2xs, ksigns_iq2xs, sizeof(h_iq.ksigns_iq2xs));
    std::memcpy(h_iq.kvalues_iq4nl, kvalues_iq4nl, sizeof(h_iq.kvalues_iq4nl));
    std::memcpy(h_iq.kvalues_fp4, kvalues_fp4, sizeof(h_iq.kvalues_fp4));

    Ds4HipIqTables* d_iq = nullptr;
    if (hipMalloc(&d_iq, sizeof(Ds4HipIqTables)) != hipSuccess ||
        hipMemcpy(d_iq, &h_iq, sizeof(Ds4HipIqTables), hipMemcpyHostToDevice) != hipSuccess) {
        if (d_iq) (void)hipFree(d_iq);
        err = "Failed to upload HIP IQ tables";
        return false;
    }

    impl_ = new Impl();
    impl_->dev_id = device_id;
    impl_->dev_name = prop.name;
    impl_->gcn_arch = prop.gcnArchName;
    impl_->vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    impl_->arch = mv::classify_hip_gcn_arch(prop.gcnArchName);
    impl_->tuning = mv::hip_arch_tuning(impl_->arch);
    impl_->d_iq = d_iq;
    (void)hipEventCreate(&impl_->ev0);
    (void)hipEventCreate(&impl_->ev1);
    return true;
}

void HipBackend::shutdown() {
    if (!impl_) return;
    if (impl_->ev0) (void)hipEventDestroy(impl_->ev0);
    if (impl_->ev1) (void)hipEventDestroy(impl_->ev1);
    if (impl_->d_iq) (void)hipFree(impl_->d_iq);
    delete impl_;
    impl_ = nullptr;
}

bool HipBackend::ready() const noexcept { return impl_ != nullptr; }
int HipBackend::device_id() const noexcept { return impl_ ? impl_->dev_id : -1; }
std::string HipBackend::device_name() const { return impl_ ? impl_->dev_name : ""; }
std::string HipBackend::gcn_arch_name() const { return impl_ ? impl_->gcn_arch : ""; }
uint64_t HipBackend::total_vram_bytes() const noexcept { return impl_ ? impl_->vram_bytes : 0; }
mv::HipArch HipBackend::arch() const noexcept { return impl_ ? impl_->arch : mv::HipArch::Unknown; }
mv::HipArchTuning HipBackend::tuning() const noexcept { return impl_ ? impl_->tuning : mv::hip_arch_tuning(mv::HipArch::Unknown); }
bool HipBackend::vision_use_gpu(mv::VisionMode mode) const noexcept {
    return impl_ ? mv::resolve_vision_use_gpu(mode, impl_->vram_bytes, impl_->tuning.is_uma) : false;
}

bool HipBackend::alloc_device(size_t bytes, void** ptr, std::string& err) {
    *ptr = nullptr;
    hipError_t he = hipMalloc(ptr, bytes > 0 ? bytes : 16u);
    if (he != hipSuccess) { err = hipGetErrorString(he); return false; }
    return true;
}
void HipBackend::free_device(void* ptr) { if (ptr) (void)hipFree(ptr); }
bool HipBackend::copy_h2d(void* dst, const void* src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
}
bool HipBackend::copy_d2h(void* dst, const void* src, size_t bytes) {
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost) == hipSuccess;
}
bool HipBackend::sync() { return hipDeviceSynchronize() == hipSuccess; }

static bool finish_timed(hipEvent_t ev0, hipEvent_t ev1, double* elapsed_ms) {
    if (elapsed_ms) {
        (void)hipEventRecord(ev1, 0);
        if (hipEventSynchronize(ev1) != hipSuccess) return false;
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, ev0, ev1);
        *elapsed_ms = (ms > 0.0f) ? static_cast<double>(ms) : 0.001;
        return true;
    }
    return hipDeviceSynchronize() == hipSuccess;
}

bool HipBackend::quant_q8_0(const float* d_x, int8_t* d_xq, float* d_xd,
                            uint32_t rows, uint32_t K, double* elapsed_ms) {
    if (!impl_ || (K % 32u) != 0) return false;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    hipLaunchKernelGGL(k_hip_quant_q8_0, dim3(K / 32u, rows), dim3(32), 0, 0, d_x, d_xq, d_xd, rows, K);
    return hipPeekAtLastError() == hipSuccess && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::q10_dequant(const uint8_t* d_w, void* d_out, uint32_t rows, uint32_t K,
                             bool out_f16, double* elapsed_ms) {
    if (!impl_ || (K % 128u) != 0) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(mv::kQtQ1_0, K));
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    dim3 grid((K + 127u) / 128u, rows);
    hipLaunchKernelGGL(k_hip_q10_dequant, grid, dim3(128), 0, 0, d_w,
                       out_f16 ? nullptr : static_cast<float*>(d_out),
                       out_f16 ? static_cast<uint16_t*>(d_out) : nullptr,
                       rows, K, rb, out_f16);
    return hipPeekAtLastError() == hipSuccess && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::gemv_q8(int qtype, const uint8_t* d_w, const int8_t* d_xq, const float* d_xd,
                         float* d_y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms) {
    if (!impl_) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(qtype, K));
    if (rb == 0) return false;
    const int warps = (qtype == mv::kQtQ1_0) ? impl_->tuning.q10_warps_per_block : impl_->tuning.gemv_warps_per_block;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    bool ok = false;
    switch (qtype) {
        case mv::kQtQ1_0:    ok = dispatch_gemv_t<mv::kQtQ1_0>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtMXFP4:   ok = dispatch_gemv_t<mv::kQtMXFP4>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ8_0:    ok = dispatch_gemv_t<mv::kQtQ8_0>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ4_NL:  ok = dispatch_gemv_t<mv::kQtIQ4_NL>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ1_S:   ok = dispatch_gemv_t<mv::kQtIQ1_S>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ1_M:   ok = dispatch_gemv_t<mv::kQtIQ1_M>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_XXS: ok = dispatch_gemv_t<mv::kQtIQ2_XXS>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_XS:  ok = dispatch_gemv_t<mv::kQtIQ2_XS>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtIQ2_S:   ok = dispatch_gemv_t<mv::kQtIQ2_S>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ4_K:    ok = dispatch_gemv_t<mv::kQtQ4_K>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        case mv::kQtQ6_K:    ok = dispatch_gemv_t<mv::kQtQ6_K>(warps, d_w, d_xq, d_xd, d_y, impl_->d_iq, N, K, T, rb); break;
        default: return false;
    }
    return ok && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::moe_gate_up_q8(int qtype, const uint8_t* d_w1, const uint8_t* d_w3,
                                const int8_t* d_xq, const float* d_xd, float* d_hid,
                                uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms) {
    if (!impl_) return false;
    const uint32_t rb = static_cast<uint32_t>(mv::qtype_row_bytes(qtype, D));
    if (rb == 0) return false;
    const int warps = (qtype == mv::kQtQ1_0) ? impl_->tuning.q10_warps_per_block : impl_->tuning.gemv_warps_per_block;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    bool ok = false;
    switch (qtype) {
        case mv::kQtQ1_0:    ok = dispatch_gate_up_t<mv::kQtQ1_0>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtMXFP4:   ok = dispatch_gate_up_t<mv::kQtMXFP4>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ8_0:    ok = dispatch_gate_up_t<mv::kQtQ8_0>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ4_NL:  ok = dispatch_gate_up_t<mv::kQtIQ4_NL>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ1_S:   ok = dispatch_gate_up_t<mv::kQtIQ1_S>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ1_M:   ok = dispatch_gate_up_t<mv::kQtIQ1_M>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_XXS: ok = dispatch_gate_up_t<mv::kQtIQ2_XXS>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_XS:  ok = dispatch_gate_up_t<mv::kQtIQ2_XS>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtIQ2_S:   ok = dispatch_gate_up_t<mv::kQtIQ2_S>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ4_K:    ok = dispatch_gate_up_t<mv::kQtQ4_K>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        case mv::kQtQ6_K:    ok = dispatch_gate_up_t<mv::kQtQ6_K>(warps, d_w1, d_w3, d_xq, d_xd, d_hid, impl_->d_iq, FF, D, T, rb, limit); break;
        default: return false;
    }
    return ok && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::engram_dequant(mv::EngramFormat fmt, const uint8_t* d_rows, const uint8_t* d_scales,
                                float* d_out, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                                double* elapsed_ms) {
    if (!impl_) return false;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    const uint32_t tpb = (hd >= 256u) ? 256u : hd;
    dim3 grid((hd + tpb - 1u) / tpb, n_rows);
    hipLaunchKernelGGL(k_hip_engram_dequant, grid, dim3(tpb), 0, 0,
                       d_rows, d_scales ? d_scales : d_rows, d_out, impl_->d_iq,
                       n_rows, hd, static_cast<uint32_t>(fmt), row_stride);
    return hipPeekAtLastError() == hipSuccess && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::vision_rmsnorm(const float* d_x, const uint16_t* d_w, uint16_t* d_out,
                                uint32_t rows, uint32_t dim, float eps, double* elapsed_ms) {
    if (!impl_) return false;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    hipLaunchKernelGGL(k_hip_vision_rmsnorm, dim3(rows), dim3(256), 0, 0, d_x, d_w, d_out, rows, dim, eps);
    return hipPeekAtLastError() == hipSuccess && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

bool HipBackend::vision_bf16_gemm(const uint16_t* d_a, const uint16_t* d_b, float* d_c,
                                  uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms) {
    if (!impl_) return false;
    if (elapsed_ms) (void)hipEventRecord(impl_->ev0, 0);
    dim3 grid((N + 15u) / 16u, (M + 15u) / 16u);
    hipLaunchKernelGGL(k_hip_vision_bf16_gemm, grid, dim3(16, 16), 0, 0, d_a, d_b, d_c, M, N, K);
    return hipPeekAtLastError() == hipSuccess && finish_timed(impl_->ev0, impl_->ev1, elapsed_ms);
}

}  // namespace strata::ds4::hip
