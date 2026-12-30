// hy4_sdot4_verify.hip.h - Standalone AMD HIP Wave32/Wave64 v_dot4_i32_i8 (sdot4/sudot4) Q8_1 Decode,
// Small-N K-Split, GGUF Multi-Linear Fusion, GPU-Sorted Deduplicated W=2..8 Verify MoE (Fused Gate+Up+SwiGLU->Q8_1),
// Split-Occupancy Solo/Multi Dispatch, and Zipf Hybrid Placement + Device-Hits Plan Helper.
//
// Targets ALL AMD HIP architectures:
//   - RDNA4  (gfx120x), RDNA3 (gfx110x), RDNA3.5 Strix Halo (gfx115x): Wave32 sudot4 + DPP reduction
//   - RDNA2  (gfx103x): Wave32 sdot4 + shuffle reduction
//   - Vega20 / CDNA (gfx906/908/90a/94x): Wave64-safe 32-lane sub-warp sdot4 + explicit width=32 shuffle reduction
//
// Supports ALL 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL.
// Cleanroom drop-in header for Hy4.1-Flash HIP v2.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "hy4_wmma128_gguf.hip.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace hy4 {
namespace hipv2 {
namespace sdot4 {

#if !HY4_CUDA

// Compact 36-byte Q8_1 activation block (32 int8 quants + fp16 scale d + fp16 weighted sum s = d * sum(qs)).
struct alignas(4) Hy4Q81 {
    __half2 ds;      // low = d = amax / 127.0f, high = s = d * sum_i qs[i]
    int8_t  qs[32];
};
static_assert(sizeof(Hy4Q81) == 36, "Hy4Q81 must be 36 bytes");

// Wave32/Wave64-safe 32-lane dot4 + reduction primitives.
__device__ __forceinline__ int v2_dot4(int w, int x, int acc) {
    return sdot4_i32(w, x, acc);
}

__device__ __forceinline__ float v2_wsum32(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
#define HY4V2_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += HY4V2_DPP(v, 0x161);
    v += HY4V2_DPP(v, 0x162);
    v += HY4V2_DPP(v, 0x164);
    v += HY4V2_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef HY4V2_DPP
    return v;
#else
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#endif
}

__device__ __forceinline__ float v2_wmax32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ int v2_wsum32_i(int v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// =================================================================================================
// 1. Fast FP16/FP32 -> Hy4Q81 Activation Quantizer (Optional Fused RMSNorm!)
//    Grid: (K / 128, M), Block: 128 (4 sub-warps of 32 lanes = 4 Q8_1 blocks per CTA).
// =================================================================================================
__global__ void __launch_bounds__(128) k_quantize_q8_1_f16(
    const __half* __restrict__ X, Hy4Q81* __restrict__ Xq, int K, int M) {
    const int m = (int)blockIdx.y;
    if (m >= M) return;
    const int nb = K >> 5;
    const int sw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = (int)blockIdx.x * 4 + sw;
    if (blk >= nb) return;

    const float v = __half2float(X[(size_t)m * K + blk * 32 + lane]);
    const float amax = v2_wmax32(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const int qsum = v2_wsum32_i(q);
    Hy4Q81* dst = Xq + (size_t)m * nb + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)qsum);
}

__global__ void __launch_bounds__(128) k_quantize_q8_1_f32(
    const float* __restrict__ X, Hy4Q81* __restrict__ Xq, int K, int M) {
    const int m = (int)blockIdx.y;
    if (m >= M) return;
    const int nb = K >> 5;
    const int sw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = (int)blockIdx.x * 4 + sw;
    if (blk >= nb) return;

    const float v = X[(size_t)m * K + blk * 32 + lane];
    const float amax = v2_wmax32(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    const int qsum = v2_wsum32_i(q);
    Hy4Q81* dst = Xq + (size_t)m * nb + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)qsum);
}

inline void quantize_q8_1(hipStream_t s, const __half* X, Hy4Q81* Xq, int K, int M) {
    const int nb = K >> 5;
    hipLaunchKernelGGL(k_quantize_q8_1_f16, dim3((nb + 3) / 4, M), dim3(128), 0, s, X, Xq, K, M);
}

inline void quantize_q8_1_f32(hipStream_t s, const float* X, Hy4Q81* Xq, int K, int M) {
    const int nb = K >> 5;
    hipLaunchKernelGGL(k_quantize_q8_1_f32, dim3((nb + 3) / 4, M), dim3(128), 0, s, X, Xq, K, M);
}

// =================================================================================================
// 2. Hoisted Decode-Once 8-Weight sdot4 Sub-Block Traits (1 lane = 8 weights = 2x v_dot4_i32_i8)
//    Decode the weight ONCE per superblock, then apply across MT = 1..8 Q8_1 tokens!
// =================================================================================================
struct Sdot4W8 {
    int w0, w1;   // 8 packed signed int8 weights
    float sc;     // multiplicative scale
    float mn;     // additive min (non-zero only for Q2_K, Q4_K, Q5_K)
};

template <int FMT>
__device__ __forceinline__ Sdot4W8 load_sdot4_w8(const uint8_t* __restrict__ rp, int sb, int lane,
                                                 const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    const int ib = lane >> 2;  // 0..7 (32-elem sub-block)
    const int l  = lane & 3;   // 0..3 (8-elem chunk)
    Sdot4W8 r{0, 0, 0.f, 0.f};

    if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)sb * 66u;
        const uint8_t* gidx = b + 2 + ib * 8;
        const uint32_t aux = gq::ld32u(gidx + 4);
        const uint64_t gv = iq2_tab ? iq2_tab[gidx[l]] : gqtab::iq2xxs_grid[gidx[l]];
        const uint32_t sgn = gq::ksigns_even8(aux >> (7 * l));
        r.w0 = (int)wmma128::neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
    } else if constexpr (FMT == FMT_G_IQ2_XS) {
        const uint8_t* b = rp + (size_t)sb * 74u;
        const uint8_t sc_n = (l < 2) ? (b[66 + ib] & 0xFu) : (b[66 + ib] >> 4);
        const uint16_t v = gq::ld16u(b + 2 + (ib * 4 + l) * 2);
        const uint64_t gv = iq2_tab ? iq2_tab[v & 511u] : gqtab::iq2xs_grid[v & 511u];
        const uint32_t sgn = gq::ksigns_even8(v >> 9);
        r.w0 = (int)wmma128::neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
    } else if constexpr (FMT == FMT_G_Q1_0) {
        const uint8_t* blk = rp + (size_t)(sb * 2 + (lane >> 4)) * 18u;
        const uint32_t neg_bits = (uint32_t)(~blk[2 + (lane & 15)]);
        r.w0 = (int)wmma128::neg_nz_bytes4(0x01010101u, neg_bits & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4(0x01010101u, (neg_bits >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(blk));
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)sb * 82u;
        const uint8_t sc_n = (l < 2) ? (b[74 + ib] & 0xFu) : (b[74 + ib] >> 4);
        const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint64_t gv = iq2_tab ? iq2_tab[idx] : gqtab::iq2s_grid[idx];
        const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
        r.w0 = (int)wmma128::neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (0.5f + (float)sc_n) * 0.25f;
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const uint8_t* b = rp + (size_t)sb * 84u;
        const int n = ib >> 2, j32 = ib & 3, l0 = l * 8;
        const int is = (ib << 1) | (l >> 1);
        const uint8_t scb = b[is];
        const uint8_t* qs = b + 16 + n * 32 + l0;
        const int sh = 2 * j32;
        r.w0 = (int)((gq::ld32u(qs) >> sh) & 0x03030303u);
        r.w1 = (int)((gq::ld32u(qs + 4) >> sh) & 0x03030303u);
        r.sc = gq::fp16_f32(gq::ld16u(b + 80)) * (float)(scb & 0xFu);
        r.mn = gq::fp16_f32(gq::ld16u(b + 82)) * (float)(scb >> 4);
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)sb * 110u;
        const int n128 = ib >> 2, j32 = ib & 3, l0 = l * 8;
        const int is = (ib << 1) | (l >> 1);
        const uint8_t* qs = b + 32 + n128 * 32 + l0;
        const uint8_t* hm = b + l0;
        const int qsh = 2 * j32, hsh = ib;
        const uint32_t qu0 = ((gq::ld32u(qs) >> qsh) & 0x03030303u) | (((gq::ld32u(hm) >> hsh) & 0x01010101u) << 2);
        const uint32_t qu1 = ((gq::ld32u(qs + 4) >> qsh) & 0x03030303u) | (((gq::ld32u(hm + 4) >> hsh) & 0x01010101u) << 2);
        r.w0 = (int)(((qu0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        r.w1 = (int)(((qu1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        r.sc = gq::fp16_f32(gq::ld16u(b + 108)) * (float)gq::q3k_scale_at(b + 96, is);
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(sb * 8 + ib) * 34u;
        r.w0 = (int)gq::ld32u(blk + 2 + l * 8);
        r.w1 = (int)gq::ld32u(blk + 6 + l * 8);
        r.sc = gq::fp16_f32(gq::ld16u(blk));
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)sb * 144u;
        uint8_t sc, mn;
        gq::q4k_sc_min(ib, b + 4, sc, mn);
        const uint8_t* qs = b + 16 + ((ib >> 1) << 5) + l * 8;
        const int sh = (ib & 1) ? 4 : 0;
        r.w0 = (int)((gq::ld32u(qs) >> sh) & 0x0F0F0F0Fu);
        r.w1 = (int)((gq::ld32u(qs + 4) >> sh) & 0x0F0F0F0Fu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (float)sc;
        r.mn = gq::fp16_f32(gq::ld16u(b + 2)) * (float)mn;
    } else if constexpr (FMT == FMT_G_Q5_K) {
        const uint8_t* b = rp + (size_t)sb * 176u;
        uint8_t sc, mn;
        gq::q4k_sc_min(ib, b + 4, sc, mn);
        const uint8_t* qs = b + 48 + ((ib >> 1) << 5) + l * 8;
        const uint8_t* qh = b + 16 + l * 8;
        const int sh = (ib & 1) ? 4 : 0;
        r.w0 = (int)(((gq::ld32u(qs) >> sh) & 0x0F0F0F0Fu) | (((gq::ld32u(qh) >> ib) & 0x01010101u) << 4));
        r.w1 = (int)(((gq::ld32u(qs + 4) >> sh) & 0x0F0F0F0Fu) | (((gq::ld32u(qh + 4) >> ib) & 0x01010101u) << 4));
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (float)sc;
        r.mn = gq::fp16_f32(gq::ld16u(b + 2)) * (float)mn;
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)sb * 210u;
        const int h128 = ib >> 2, qgrp = ib & 3, l0 = l * 8, is = l >> 1;
        const uint8_t* ql = b + h128 * 64 + ((qgrp & 1) ? 32 : 0) + l0;
        const uint8_t* qh = b + 128 + h128 * 32 + l0;
        const int8_t sc = ((const int8_t*)(b + 192 + h128 * 8))[is + 2 * qgrp];
        const int ql_sh = (qgrp >= 2) ? 4 : 0, qh_sh = 2 * qgrp;
        const uint32_t qu0 = ((gq::ld32u(ql) >> ql_sh) & 0x0F0F0F0Fu) | (((gq::ld32u(qh) >> qh_sh) & 0x03030303u) << 4);
        const uint32_t qu1 = ((gq::ld32u(ql + 4) >> ql_sh) & 0x0F0F0F0Fu) | (((gq::ld32u(qh + 4) >> qh_sh) & 0x03030303u) << 4);
        r.w0 = (int)(((qu0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        r.w1 = (int)(((qu1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        r.sc = gq::fp16_f32(gq::ld16u(b + 208)) * (float)sc;
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)sb * 98u;
        const uint32_t aux = gq::ld32u(b + 66 + ib * 4);
        const uint32_t sgn = gq::ksigns_even8(aux >> (7 * l));
        const uint16_t qp = gq::ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t g0 = iq3_tab ? iq3_tab[qp & 0xFFu] : gqtab::iq3xxs_grid[qp & 0xFFu];
        const uint32_t g1 = iq3_tab ? iq3_tab[qp >> 8]    : gqtab::iq3xxs_grid[qp >> 8];
        r.w0 = (int)wmma128::neg_nz_bytes4(g0, sgn & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4(g1, (sgn >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
    } else if constexpr (FMT == FMT_G_IQ3_S) {
        const uint8_t* b = rp + (size_t)sb * 110u;
        const int sc_n = (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
        const uint32_t qh = (uint32_t)b[66 + ib];
        const uint16_t qp = gq::ld16u(b + 2 + ib * 8 + l * 2);
        const uint32_t i1 = (uint32_t)(qp & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
        const uint32_t i2 = (uint32_t)(qp >> 8)    | ((qh << (7 - 2 * l)) & 256u);
        const uint32_t g0 = iq3_tab ? iq3_tab[i1] : gqtab::iq3s_grid[i1];
        const uint32_t g1 = iq3_tab ? iq3_tab[i2] : gqtab::iq3s_grid[i2];
        const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
        r.w0 = (int)wmma128::neg_nz_bytes4(g0, sgn & 0xFu);
        r.w1 = (int)wmma128::neg_nz_bytes4(g1, (sgn >> 4) & 0xFu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (float)(1 + 2 * sc_n);
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)sb * 136u;
        const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((gq::ld16u(b + 2) >> (2 * ib)) & 3u) << 4);
        const uint8_t* qp = b + 8 + ib * 16 + (l & 1) * 8;
        const int sh = (l >= 2) ? 4 : 0;
        r.w0 = (int)wmma128::iq4nl_lut4((gq::ld32u(qp) >> sh) & 0x0F0F0F0Fu);
        r.w1 = (int)wmma128::iq4nl_lut4((gq::ld32u(qp + 4) >> sh) & 0x0F0F0F0Fu);
        r.sc = gq::fp16_f32(gq::ld16u(b)) * (float)(ls - 32);
    } else if constexpr (FMT == FMT_G_IQ4_NL) {
        const uint8_t* blk = rp + (size_t)(sb * 8 + ib) * 18u;
        const uint8_t* qp = blk + 2 + (l & 1) * 8;
        const int sh = (l >= 2) ? 4 : 0;
        r.w0 = (int)wmma128::iq4nl_lut4((gq::ld32u(qp) >> sh) & 0x0F0F0F0Fu);
        r.w1 = (int)wmma128::iq4nl_lut4((gq::ld32u(qp + 4) >> sh) & 0x0F0F0F0Fu);
        r.sc = gq::fp16_f32(gq::ld16u(blk));
    }
    return r;
}

__device__ __forceinline__ Sdot4W8 load_sdot4_w8_rt(int code, const uint8_t* rp, int sb, int lane,
                                                    const uint64_t* iq2_tab = nullptr, const uint32_t* iq3_tab = nullptr) {
    if (code == FMT_G_IQ2_XXS)      return load_sdot4_w8<FMT_G_IQ2_XXS>(rp, sb, lane, iq2_tab, iq3_tab);
    else if (code == FMT_G_IQ2_XS)  return load_sdot4_w8<FMT_G_IQ2_XS>(rp, sb, lane);
    else if (code == FMT_G_Q1_0)    return load_sdot4_w8<FMT_G_Q1_0>(rp, sb, lane);
    else if (code == FMT_G_IQ2_S)   return load_sdot4_w8<FMT_G_IQ2_S>(rp, sb, lane, iq2_tab, iq3_tab);
    else if (code == FMT_G_Q2_K)    return load_sdot4_w8<FMT_G_Q2_K>(rp, sb, lane);
    else if (code == FMT_G_Q3_K)    return load_sdot4_w8<FMT_G_Q3_K>(rp, sb, lane);
    else if (code == FMT_G_Q8_0)    return load_sdot4_w8<FMT_G_Q8_0>(rp, sb, lane);
    else if (code == FMT_G_Q4_K)    return load_sdot4_w8<FMT_G_Q4_K>(rp, sb, lane);
    else if (code == FMT_G_Q5_K)    return load_sdot4_w8<FMT_G_Q5_K>(rp, sb, lane);
    else if (code == FMT_G_Q6_K)    return load_sdot4_w8<FMT_G_Q6_K>(rp, sb, lane);
    else if (code == FMT_G_IQ3_XXS) return load_sdot4_w8<FMT_G_IQ3_XXS>(rp, sb, lane, iq2_tab, iq3_tab);
    else if (code == FMT_G_IQ3_S)   return load_sdot4_w8<FMT_G_IQ3_S>(rp, sb, lane, iq2_tab, iq3_tab);
    else if (code == FMT_G_IQ4_XS)  return load_sdot4_w8<FMT_G_IQ4_XS>(rp, sb, lane);
    else if (code == FMT_G_IQ4_NL)  return load_sdot4_w8<FMT_G_IQ4_NL>(rp, sb, lane);
    return Sdot4W8{0, 0, 0.f, 0.f};
}

template <bool HAS_MIN>
__device__ __forceinline__ float apply_sdot4_w8(const Sdot4W8& w, const Hy4Q81* xb, int l) {
    const int* qp = reinterpret_cast<const int*>(xb->qs) + l * 2;
    const int x0 = qp[0], x1 = qp[1];
    const float dx = __low2float(xb->ds);
    int d1 = v2_dot4(w.w0, x0, 0);
    d1 = v2_dot4(w.w1, x1, d1);
    if constexpr (HAS_MIN) {
        int d2 = v2_dot4(0x01010101, x0, 0);
        d2 = v2_dot4(0x01010101, x1, d2);
        return dx * (w.sc * (float)d1 - w.mn * (float)d2);
    } else {
        return (dx * w.sc) * (float)d1;
    }
}

__device__ __forceinline__ float apply_sdot4_w8_rt(const Sdot4W8& w, const Hy4Q81* xb, int l, bool has_min) {
    const int* qp = reinterpret_cast<const int*>(xb->qs) + l * 2;
    const int x0 = qp[0], x1 = qp[1];
    const float dx = __low2float(xb->ds);
    int d1 = v2_dot4(w.w0, x0, 0);
    d1 = v2_dot4(w.w1, x1, d1);
    if (has_min) {
        int d2 = v2_dot4(0x01010101, x0, 0);
        d2 = v2_dot4(0x01010101, x1, d2);
        return dx * (w.sc * (float)d1 - w.mn * (float)d2);
    }
    return (dx * w.sc) * (float)d1;
}

// =================================================================================================
// 3. Dense sdot4 Q8_1 Multi-Column Decode GEMV (MT = 1..8, LDS-Staged X, Wave32/Wave64 Safe!)
//    8 sub-warps per CTA (256 threads = 8 output rows). Stages Xq in dynamic LDS when K <= 4096!
// =================================================================================================
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_sdot4_gemv(
    const uint8_t* __restrict__ W, int N, int K,
    const Hy4Q81* __restrict__ Xq, float* __restrict__ Y, int M, bool use_lds) {
    constexpr bool HAS_MIN = (FMT == FMT_G_Q2_K || FMT == FMT_G_Q4_K || FMT == FMT_G_Q5_K);
    __shared__ gq::IqLdsConst<FMT> s_iq;
    extern __shared__ int sx_raw[];

    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    const int nb = K >> 5;
    const int nsb = K >> 8;

    s_iq.load_and_sync();
    if (use_lds) {
        // Stage M x nb Hy4Q81 blocks (9 int32 per block) into LDS ONCE across all 8 output rows!
        const int n_words_row = nb * 9;
        for (int m = 0; m < MT; ++m) {
            if (m >= M) break;
            const int* src = reinterpret_cast<const int*>(Xq + (size_t)m * nb);
            int* dst = sx_raw + m * n_words_row;
            for (int i = tid; i < n_words_row; i += 256) dst[i] = src[i];
        }
        __syncthreads();
    }

    const int row = (int)blockIdx.x * 8 + sw;
    if (row >= N) return;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)row * rb;
    const uint64_t* iq2p = s_iq.p64();
    const uint32_t* iq3p = s_iq.p32();
    const int ib = lane >> 2, l = lane & 3;
    const Hy4Q81* sx = reinterpret_cast<const Hy4Q81*>(sx_raw);

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    for (int sb = 0; sb < nsb; ++sb) {
        const Sdot4W8 w = load_sdot4_w8<FMT>(rp, sb, lane, iq2p, iq3p);
        const int blk_idx = sb * 8 + ib;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const Hy4Q81* xb = use_lds ? (sx + m * nb + blk_idx) : (Xq + (size_t)m * nb + blk_idx);
                acc[m] += apply_sdot4_w8<HAS_MIN>(w, xb, l);
            }
        }
    }
    // K tail for Q8_0 / IQ4_NL when K is a multiple of 32 but not 256 (e.g. K=128, K=192)
    if constexpr (FMT == FMT_G_Q8_0 || FMT == FMT_G_IQ4_NL) {
        const int rem_blk0 = nsb * 8;
        if (rem_blk0 < nb) {
            const int blk = rem_blk0 + ib;
            if (blk < nb) {
                const Sdot4W8 w = load_sdot4_w8<FMT>(rp, nsb, lane, iq2p, iq3p);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const Hy4Q81* xb = use_lds ? (sx + m * nb + blk) : (Xq + (size_t)m * nb + blk);
                        acc[m] += apply_sdot4_w8<false>(w, xb, l);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v2_wsum32(acc[m]);
        if (lane == 0 && m < M) Y[(size_t)m * N + row] = v;
    }
}

// Fast LDS-staged BF16 / F16 multi-column decode GEMV (replaces un-staged scalar k_gguf_gemv for BF16/F16 dense trunk!).
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_fp16_lds_gemv(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M, bool use_lds) {
    extern __shared__ uint4 sx_h[];
    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    const int k8 = K >> 3;
    if (use_lds) {
        for (int m = 0; m < MT; ++m) {
            if (m >= M) break;
            const uint4* src = reinterpret_cast<const uint4*>(X + (size_t)m * K);
            uint4* dst = sx_h + m * k8;
            for (int i = tid; i < k8; i += 256) dst[i] = src[i];
        }
        __syncthreads();
    }
    const int row = (int)blockIdx.x * 8 + sw;
    if (row >= N) return;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)K * 2u);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    for (int c = lane; c < k8; c += 32) {
        const uint4 wv = wp[c];
        if constexpr (FMT == FMT_G_F16) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 xv = use_lds ? sx_h[m * k8 + c] : *reinterpret_cast<const uint4*>(X + (size_t)m * K + c * 8);
                    float a = h2_dot_f32(wv.x, xv.x, 0.f);
                    a = h2_dot_f32(wv.y, xv.y, a);
                    a = h2_dot_f32(wv.z, xv.z, a);
                    acc[m] += h2_dot_f32(wv.w, xv.w, a);
                }
            }
        } else {  // BF16
            const float w0 = gq::bf16_f32((uint16_t)(wv.x & 0xFFFFu)), w1 = gq::bf16_f32((uint16_t)(wv.x >> 16));
            const float w2 = gq::bf16_f32((uint16_t)(wv.y & 0xFFFFu)), w3 = gq::bf16_f32((uint16_t)(wv.y >> 16));
            const float w4 = gq::bf16_f32((uint16_t)(wv.z & 0xFFFFu)), w5 = gq::bf16_f32((uint16_t)(wv.z >> 16));
            const float w6 = gq::bf16_f32((uint16_t)(wv.w & 0xFFFFu)), w7 = gq::bf16_f32((uint16_t)(wv.w >> 16));
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 xv = use_lds ? sx_h[m * k8 + c] : *reinterpret_cast<const uint4*>(X + (size_t)m * K + c * 8);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
                    h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
                    acc[m] = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3,
                             fmaf(w4, x4, fmaf(w5, x5, fmaf(w6, x6, fmaf(w7, x7, acc[m]))))))));
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v2_wsum32(acc[m]);
        if (lane == 0 && m < M) Y[(size_t)m * N + row] = v;
    }
}

// Exact FP16-activation Small-N K-Split GEMV for BF16/F16 (head_weight_projection N=16, token_key_projection N=128).
// 0 activation quantization drift, bit-invariant across M=1..8, 8x CU utilization vs k_gguf_gemv!
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_fp16_ksplit(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M) {
    const int row = (int)blockIdx.x;
    if (row >= N) return;
    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    const int k8 = K >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)K * 2u);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    for (int c = sw * 32 + lane; c < k8; c += 256) {
        const uint4 wv = wp[c];
        if constexpr (FMT == FMT_G_F16) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)m * K + c * 8);
                    float a = h2_dot_f32(wv.x, xv.x, 0.f);
                    a = h2_dot_f32(wv.y, xv.y, a);
                    a = h2_dot_f32(wv.z, xv.z, a);
                    acc[m] += h2_dot_f32(wv.w, xv.w, a);
                }
            }
        } else {
            const float w0 = gq::bf16_f32((uint16_t)(wv.x & 0xFFFFu)), w1 = gq::bf16_f32((uint16_t)(wv.x >> 16));
            const float w2 = gq::bf16_f32((uint16_t)(wv.y & 0xFFFFu)), w3 = gq::bf16_f32((uint16_t)(wv.y >> 16));
            const float w4 = gq::bf16_f32((uint16_t)(wv.z & 0xFFFFu)), w5 = gq::bf16_f32((uint16_t)(wv.z >> 16));
            const float w6 = gq::bf16_f32((uint16_t)(wv.w & 0xFFFFu)), w7 = gq::bf16_f32((uint16_t)(wv.w >> 16));
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)m * K + c * 8);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
                    h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
                    acc[m] = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3,
                             fmaf(w4, x4, fmaf(w5, x5, fmaf(w6, x6, fmaf(w7, x7, acc[m]))))))));
                }
            }
        }
    }
    __shared__ float s_red[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v2_wsum32(acc[m]);
        if (lane == 0) s_red[m][sw] = v;
    }
    __syncthreads();
    if (tid < M) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
        Y[(size_t)tid * N + row] = tot;
    }
}

// =================================================================================================
// 4. Small-N K-Split sdot4 GEMV (Fixes 95% Idle CUs on indexer.proj N=16, kv_a N=576, indexer N=128!)
//    Grid: (N, KSPLIT), Block: 256 (8 sub-warps split K -> single-CTA atomicAdd or 2-stage reduction).
// =================================================================================================
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_gguf_sdot4_ksplit(
    const uint8_t* __restrict__ W, int N, int K,
    const Hy4Q81* __restrict__ Xq, float* __restrict__ Y, int M) {
    constexpr bool HAS_MIN = (FMT == FMT_G_Q2_K || FMT == FMT_G_Q4_K || FMT == FMT_G_Q5_K);
    const int row = (int)blockIdx.x;
    if (row >= N) return;
    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    const int nb = K >> 5, nsb = K >> 8;
    const int ib = lane >> 2, l = lane & 3;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* rp = W + (size_t)row * rb;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    // 8 sub-warps cooperatively stride across K superblocks -> 8x CU utilization on small-N!
    for (int sb = sw; sb < nsb; sb += 8) {
        const Sdot4W8 w = load_sdot4_w8<FMT>(rp, sb, lane);
        const int blk_idx = sb * 8 + ib;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) acc[m] += apply_sdot4_w8<HAS_MIN>(w, Xq + (size_t)m * nb + blk_idx, l);
        }
    }
    __shared__ float s_red[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v2_wsum32(acc[m]);
        if (lane == 0) s_red[m][sw] = v;
    }
    __syncthreads();
    if (tid < M) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
        Y[(size_t)tid * N + row] = tot;
    }
}

// =================================================================================================
// 5. GGUF Multi-Linear Fusion (Replaces HY4_TUNE=66 Stripped LinMulti: q_a+kv_a+gate, sh_gate+up!)
//    Up to 5 projections sharing the same Q8_1 input Xq (staged in LDS ONCE -> 1 launch instead of 2..5!).
// =================================================================================================
struct LinMultiGgufJob {
    const uint8_t* W;
    float* Y;
    int N;
    int fmt;
    int row_blk_off;  // cumulative (N+7)/8 offset
};

struct LinMultiGgufPlan {
    static constexpr int kMaxJobs = 5;
    LinMultiGgufJob jobs[kMaxJobs];
    int n_jobs = 0;
    int total_blocks = 0;
    int K = 0;
};

template <int MT>
__global__ void __launch_bounds__(256) k_gguf_sdot4_linmulti(
    LinMultiGgufPlan plan, const Hy4Q81* __restrict__ Xq, int M, bool use_lds) {
    extern __shared__ int sx_raw[];
    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    const int K = plan.K, nb = K >> 5, nsb = K >> 8;
    const int blk_id = (int)blockIdx.x;

    // Find which job owns blk_id
    int ji = 0;
    for (int j = 0; j < plan.n_jobs; ++j) {
        if (blk_id >= plan.jobs[j].row_blk_off) ji = j;
    }
    const LinMultiGgufJob job = plan.jobs[ji];
    const int local_blk = blk_id - job.row_blk_off;
    const int row = local_blk * 8 + sw;

    if (use_lds) {
        const int n_words_row = nb * 9;
        for (int m = 0; m < MT; ++m) {
            if (m >= M) break;
            const int* src = reinterpret_cast<const int*>(Xq + (size_t)m * nb);
            int* dst = sx_raw + m * n_words_row;
            for (int i = tid; i < n_words_row; i += 256) dst[i] = src[i];
        }
        __syncthreads();
    }
    if (row >= job.N) return;

    const size_t rb = gguf_row_bytes(job.fmt, K);
    const uint8_t* rp = job.W + (size_t)row * rb;
    const int ib = lane >> 2, l = lane & 3;
    const bool has_min = (job.fmt == FMT_G_Q2_K || job.fmt == FMT_G_Q4_K || job.fmt == FMT_G_Q5_K);
    const Hy4Q81* sx = reinterpret_cast<const Hy4Q81*>(sx_raw);

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    for (int sb = 0; sb < nsb; ++sb) {
        const Sdot4W8 w = load_sdot4_w8_rt(job.fmt, rp, sb, lane);
        const int blk_idx = sb * 8 + ib;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const Hy4Q81* xb = use_lds ? (sx + m * nb + blk_idx) : (Xq + (size_t)m * nb + blk_idx);
                acc[m] += apply_sdot4_w8_rt(w, xb, l, has_min);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = v2_wsum32(acc[m]);
        if (lane == 0 && m < M) job.Y[(size_t)m * job.N + row] = v;
    }
}

// =================================================================================================
// 6. GPU-Sorted Deduplicated W=2..8 Verify MoE (Zero Host Sync, 100% HIP-Graph Capturable!)
//    - k_group_verify_hy4: single-CTA deterministic grouping of P <= 128 (W <= 8) pairs into:
//        * solo_items (cnt == 1, ~75-85% of verify experts!): runs low-LDS MT=1 kernel (4.2 KiB LDS!)
//        * multi_items (cnt >= 2, colliding experts grouped up to 8 tokens): reads weights ONCE!
//    - k_moe_gu_sdot4_dedup: Fused Gate + Up + Hy4.1 Clamped SwiGLU + In-Register Hy4Q81 Quantize!
//      Emits Hy4Q81 directly (48 blocks/pair = 1,728 B vs 3,072 B FP16) -> 0 separate quantize kernel!
//      Supports mixed gate_code != up_code!
//    - k_moe_dn_sdot4_dedup: Reads LDS-staged Hy4Q81 (<= 13.8 KiB even at MT=8!) + weighted output!
// =================================================================================================
constexpr int MAX_VERIFY_W = 8;
constexpr int MAX_VERIFY_P = MAX_VERIFY_W * MOE_TOPK;  // 128 pairs

struct VerifyDedupWs {
    int* solo_exp   = nullptr;  // [MAX_VERIFY_P]
    int* solo_pair  = nullptr;  // [MAX_VERIFY_P]
    int* n_solo     = nullptr;  // [1]
    int* multi_exp  = nullptr;  // [MAX_VERIFY_P]
    int* multi_cnt  = nullptr;  // [MAX_VERIFY_P]
    int* multi_pair = nullptr;  // [MAX_VERIFY_P * MAX_VERIFY_W]
    int* n_multi    = nullptr;  // [1]
    int* miss_cnt   = nullptr;  // [1] CPU/cold expert misses detected on GPU
    int* miss_pairs = nullptr;  // [MAX_VERIFY_P] pair indices with ex[e].pad != 0
    Hy4Q81* zq      = nullptr;  // [MAX_VERIFY_W * (MOE_D / 32)] quantized latent z
    Hy4Q81* hq      = nullptr;  // [MAX_VERIFY_P * (MOE_D / 32)] fused SwiGLU Q8_1 output
    float*  y       = nullptr;  // [MAX_VERIFY_P * MOE_D] weighted slot outputs
    bool ready = false;

    bool init() {
        if (ready) return true;
        const bool ok =
            hipMalloc(&solo_exp,   MAX_VERIFY_P * sizeof(int)) == hipSuccess &&
            hipMalloc(&solo_pair,  MAX_VERIFY_P * sizeof(int)) == hipSuccess &&
            hipMalloc(&n_solo,     sizeof(int)) == hipSuccess &&
            hipMalloc(&multi_exp,  MAX_VERIFY_P * sizeof(int)) == hipSuccess &&
            hipMalloc(&multi_cnt,  MAX_VERIFY_P * sizeof(int)) == hipSuccess &&
            hipMalloc(&multi_pair, MAX_VERIFY_P * MAX_VERIFY_W * sizeof(int)) == hipSuccess &&
            hipMalloc(&n_multi,    sizeof(int)) == hipSuccess &&
            hipMalloc(&miss_cnt,   sizeof(int)) == hipSuccess &&
            hipMalloc(&miss_pairs, MAX_VERIFY_P * sizeof(int)) == hipSuccess &&
            hipMalloc(&zq,         (size_t)MAX_VERIFY_W * (MOE_D / 32) * sizeof(Hy4Q81)) == hipSuccess &&
            hipMalloc(&hq,         (size_t)MAX_VERIFY_P * (MOE_D / 32) * sizeof(Hy4Q81)) == hipSuccess &&
            hipMalloc(&y,          (size_t)MAX_VERIFY_P * MOE_D * sizeof(float)) == hipSuccess;
        if (!ok) { destroy(); return false; }
        ready = true;
        return true;
    }

    void destroy() {
        if (solo_exp)   (void)hipFree(solo_exp);
        if (solo_pair)  (void)hipFree(solo_pair);
        if (n_solo)     (void)hipFree(n_solo);
        if (multi_exp)  (void)hipFree(multi_exp);
        if (multi_cnt)  (void)hipFree(multi_cnt);
        if (multi_pair) (void)hipFree(multi_pair);
        if (n_multi)    (void)hipFree(n_multi);
        if (miss_cnt)   (void)hipFree(miss_cnt);
        if (miss_pairs) (void)hipFree(miss_pairs);
        if (zq)         (void)hipFree(zq);
        if (hq)         (void)hipFree(hq);
        if (y)          (void)hipFree(y);
        solo_exp = solo_pair = n_solo = multi_exp = multi_cnt = multi_pair = n_multi = miss_cnt = miss_pairs = nullptr;
        zq = hq = nullptr; y = nullptr;
        ready = false;
    }
};

// Single-CTA GPU grouping + device_hits_plan: classifies GPU hits (solo cnt==1 vs multi cnt>=2) and CPU misses (pad!=0).
__global__ void __launch_bounds__(128) k_group_verify_hy4(
    const ExpertDev* __restrict__ ex, const int32_t* __restrict__ topk_idx, int P,
    int* __restrict__ solo_exp, int* __restrict__ solo_pair, int* __restrict__ n_solo,
    int* __restrict__ multi_exp, int* __restrict__ multi_cnt, int* __restrict__ multi_pair, int* __restrict__ n_multi,
    int* __restrict__ miss_cnt, int* __restrict__ miss_pairs) {
    __shared__ int s_e[MAX_VERIFY_P];
    __shared__ int s_tot[MAX_VERIFY_P];
    __shared__ int s_rank[MAX_VERIFY_P];
    __shared__ int s_grp[MAX_VERIFY_P];
    __shared__ int s_nsolo, s_nmulti, s_nmiss;

    const int tid = (int)threadIdx.x;
    if (tid == 0) { s_nsolo = 0; s_nmulti = 0; s_nmiss = 0; }
    int e = -1;
    bool is_miss = false;
    if (tid < P) {
        const int eid = topk_idx[tid];
        if (ex[eid].pad != 0) {
            is_miss = true;
            e = -1;
        } else {
            e = eid;
        }
    }
    s_e[tid] = e;
    __syncthreads();

    if (tid < P) {
        if (is_miss) {
            const int mp = atomicAdd(&s_nmiss, 1);
            miss_pairs[mp] = tid;
            s_tot[tid] = 0; s_rank[tid] = 0; s_grp[tid] = -1;
        } else {
            int rank = 0, tot = 0;
            for (int j = 0; j < P; ++j) {
                if (s_e[j] == e) {
                    if (j < tid) ++rank;
                    ++tot;
                }
            }
            s_rank[tid] = rank;
            s_tot[tid] = tot;
            if (tot == 1) {
                const int si = atomicAdd(&s_nsolo, 1);
                solo_exp[si] = e;
                solo_pair[si] = tid;
                s_grp[tid] = -1;
            } else if ((rank & 7) == 0) {
                const int mi = atomicAdd(&s_nmulti, 1);
                multi_exp[mi] = e;
                multi_cnt[mi] = min(MAX_VERIFY_W, tot - rank);
                s_grp[tid] = mi;
            } else {
                s_grp[tid] = -1;
            }
        }
    }
    __syncthreads();

    if (tid < P && !is_miss && s_tot[tid] >= 2) {
        const int rank = s_rank[tid];
        const int lead = rank & ~7;
        int g = s_grp[tid];
        if (g < 0) {
            for (int j = 0; j < tid; ++j) {
                if (s_e[j] == e && s_rank[j] == lead) { g = s_grp[j]; break; }
            }
        }
        multi_pair[g * MAX_VERIFY_W + (rank & 7)] = tid;
    }
    if (tid == 0) {
        *n_solo = s_nsolo;
        *n_multi = s_nmulti;
        *miss_cnt = s_nmiss;
    }
}

// Fused Gate + Up + Hy4.1 Clamped SwiGLU -> Hy4Q81 (ONE block = 32 hidden features = ONE Q8_1 block per token!).
// SOLO=true: cnt==1 (3.8 KiB LDS total -> maximum CU occupancy!); SOLO=false: cnt=2..MT (reads expert weights ONCE!).
template <bool SOLO, int MT>
__global__ void __launch_bounds__(256) k_moe_gu_sdot4_dedup(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const Hy4Q81* __restrict__ zq,
    const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_pair, const int* __restrict__ n_it,
    Hy4Q81* __restrict__ hq) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const int e = it_exp[it];
    const int cnt = SOLO ? 1 : it_cnt[it];

    uint64_t body_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw    = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code   = up_raw ? up_raw : gate_code;

    constexpr int NB = MOE_D / 32;  // 48 Q8_1 blocks per 1536 latent
    __shared__ Hy4Q81 sx[SOLO ? 1 : MT][NB];      // 1,728 B (solo) .. 13,824 B (MT=8)
    __shared__ gq::IqLdsCompact2K s_iq;           // 2,048 B
    __shared__ float s_h[SOLO ? 1 : MT][32];      // 128 B .. 1,024 B

    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    gq::load_iq_lds_compact2k(gate_code, s_iq);

    int pairs_l[SOLO ? 1 : MT];
#pragma unroll
    for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
        pairs_l[q] = (q < cnt) ? (SOLO ? it_pair[it] : it_pair[it * MAX_VERIFY_W + q]) : 0;
    }

    // Cooperatively load cnt x 48 Hy4Q81 blocks into LDS (432 int32 per token)
    for (int q = 0; q < cnt; ++q) {
        const int tok = pairs_l[q] >> 4;
        const int* src = reinterpret_cast<const int*>(zq + (size_t)tok * NB);
        int* dst = reinterpret_cast<int*>(&sx[q][0]);
        for (int i = tid; i < NB * 9; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    const uint64_t* g_iq64 = (gate_code == FMT_G_IQ2_XXS) ? s_iq.u64 : nullptr;
    const uint32_t* g_iq32 = (gate_code == FMT_G_IQ3_XXS) ? s_iq.u32 : nullptr;
    const size_t gate_rb = gguf_row_bytes(gate_code, MOE_D);
    const size_t up_rb   = gguf_row_bytes(up_code, MOE_D);
    const uint8_t* wg = sec4 + body_off;
    const uint8_t* wu = wg + (size_t)MOE_D * gate_rb;
    const bool g_has_min = (gate_code == FMT_G_Q2_K || gate_code == FMT_G_Q4_K || gate_code == FMT_G_Q5_K);
    const bool u_has_min = (up_code   == FMT_G_Q2_K || up_code   == FMT_G_Q4_K || up_code   == FMT_G_Q5_K);
    const bool swap_lds  = (up_code != gate_code) && (up_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ3_XXS);

    const int blk_out = (int)blockIdx.x;  // 0..47 (32 features per CTA = 4 features per sub-warp!)
    const int r_base = blk_out * 32 + sw * 4;
    const int ib = lane >> 2, l = lane & 3;

    // 4 output features per sub-warp -> 8 sub-warps x 4 = 32 features = 1 exact Hy4Q81 block!
    // Stage gate outputs directly into s_h[q][sw*4+f] (owned exclusively by lane 0 of sub-warp sw)
    // to eliminate 4*MT live VGPRs across the up-projection loop with zero extra LDS or syncs.
#pragma unroll 1
    for (int f = 0; f < 4; ++f) {
        const uint8_t* rpg = wg + (size_t)(r_base + f) * gate_rb;
        float ag[SOLO ? 1 : MT];
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) ag[q] = 0.f;
        if (gate_code == FMT_G_IQ2_XXS) {
#pragma unroll 1
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8<FMT_G_IQ2_XXS>(rpg, sb, lane, g_iq64, nullptr);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) ag[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, false);
                }
            }
        } else {
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8_rt(gate_code, rpg, sb, lane, g_iq64, g_iq32);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) ag[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, g_has_min);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
            const float g = v2_wsum32(ag[q]);
            if (lane == 0 && (SOLO || q < cnt)) s_h[q][sw * 4 + f] = g;
        }
    }

    const uint64_t* u_iq64 = (up_code == gate_code) ? g_iq64 : nullptr;
    const uint32_t* u_iq32 = (up_code == gate_code) ? g_iq32 : nullptr;
    if (swap_lds) {
        __syncthreads();
        gq::load_iq_lds_compact2k(up_code, s_iq);
        __syncthreads();
        u_iq64 = (up_code == FMT_G_IQ2_XXS) ? s_iq.u64 : nullptr;
        u_iq32 = (up_code == FMT_G_IQ3_XXS) ? s_iq.u32 : nullptr;
    }

#pragma unroll 1
    for (int f = 0; f < 4; ++f) {
        const uint8_t* rpu = wu + (size_t)(r_base + f) * up_rb;
        float au[SOLO ? 1 : MT];
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) au[q] = 0.f;
        if (up_code == FMT_G_IQ2_XXS) {
#pragma unroll 1
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8<FMT_G_IQ2_XXS>(rpu, sb, lane, u_iq64, nullptr);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) au[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, false);
                }
            }
        } else {
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8_rt(up_code, rpu, sb, lane, u_iq64, u_iq32);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) au[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, u_has_min);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
            const float u = v2_wsum32(au[q]);
            if (lane == 0 && (SOLO || q < cnt)) {
                s_h[q][sw * 4 + f] = wmma128::swiglu_hy4(s_h[q][sw * 4 + f], u);
            }
        }
    }
    __syncthreads();

    // Epilogue: sub-warps 0..cnt-1 concurrently quantize the 32 SwiGLU outputs -> 1 Hy4Q81 block each!
    if (sw < cnt) {
        const float hv = s_h[sw][lane];
        const float amax = v2_wmax32(fabsf(hv));
        const float d = amax * (1.0f / 127.0f);
        const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
        const int qv = max(-127, min(127, __float2int_rn(hv * inv)));
        const int qsum = v2_wsum32_i(qv);
        Hy4Q81* dst = hq + (size_t)pairs_l[sw] * NB + blk_out;
        dst->qs[lane] = (int8_t)qv;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)qsum);
    }
}

// Deduplicated sdot4 Down Projection reading LDS-staged Hy4Q81 directly (grid: (96, n_items), 8 sub-warps x 2 rows = 16 rows/CTA).
template <bool SOLO, int MT>
__global__ void __launch_bounds__(256) k_moe_dn_sdot4_dedup(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const float* __restrict__ topk_w,
    const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_pair, const int* __restrict__ n_it,
    const Hy4Q81* __restrict__ hq, float* __restrict__ y) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const int e = it_exp[it];
    const int cnt = SOLO ? 1 : it_cnt[it];

    uint64_t body_off; uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int dn_code = (int)ex_raw[(size_t)e * 16 + 13];

    constexpr int NB = MOE_D / 32;  // 48
    __shared__ Hy4Q81 sx[SOLO ? 1 : MT][NB];
    __shared__ gq::IqLdsCompact2K s_iq;

    const int tid = (int)threadIdx.x;
    const int sw = tid >> 5, lane = tid & 31;
    gq::load_iq_lds_compact2k(dn_code, s_iq);

    int pairs_l[SOLO ? 1 : MT];
#pragma unroll
    for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
        pairs_l[q] = (q < cnt) ? (SOLO ? it_pair[it] : it_pair[it * MAX_VERIFY_W + q]) : 0;
    }
    for (int q = 0; q < cnt; ++q) {
        const int* src = reinterpret_cast<const int*>(hq + (size_t)pairs_l[q] * NB);
        int* dst = reinterpret_cast<int*>(&sx[q][0]);
        for (int i = tid; i < NB * 9; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    const uint64_t* iq64 = (dn_code == FMT_G_IQ2_XXS) ? s_iq.u64 : nullptr;
    const uint32_t* iq32 = (dn_code == FMT_G_IQ3_XXS) ? s_iq.u32 : nullptr;
    const size_t rb = gguf_row_bytes(dn_code, MOE_D);
    const uint8_t* dn = sec4 + body_off + dn_off;
    const bool has_min = (dn_code == FMT_G_Q2_K || dn_code == FMT_G_Q4_K || dn_code == FMT_G_Q5_K);
    const int r0 = ((int)blockIdx.x * 8 + sw) * 2;
    const int ib = lane >> 2, l = lane & 3;

#pragma unroll 1
    for (int rr = 0; rr < 2; ++rr) {
        const int r = r0 + rr;
        const uint8_t* rp = dn + (size_t)r * rb;
        float acc[SOLO ? 1 : MT];
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) acc[q] = 0.f;
        if (dn_code == FMT_G_IQ2_XXS) {
#pragma unroll 1
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8<FMT_G_IQ2_XXS>(rp, sb, lane, iq64, nullptr);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) acc[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, false);
                }
            }
        } else {
            for (int sb = 0; sb < 6; ++sb) {
                const Sdot4W8 w = load_sdot4_w8_rt(dn_code, rp, sb, lane, iq64, iq32);
                const int bi = sb * 8 + ib;
#pragma unroll
                for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
                    if (SOLO || q < cnt) acc[q] += apply_sdot4_w8_rt(w, &sx[q][bi], l, has_min);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < (SOLO ? 1 : MT); ++q) {
            const float v = v2_wsum32(acc[q]);
            if (lane == 0 && (SOLO || q < cnt)) {
                const int pid = pairs_l[q];
                y[(size_t)pid * MOE_D + r] = v * topk_w[pid];
            }
        }
    }
}

// Deterministic slot-order reduction: z_out[t][d] = sum_{s=0..15, !ex[idx[t,s]].pad} y[t*16+s][d].
__global__ void __launch_bounds__(256) k_moe_reduce_dedup(
    const float* __restrict__ y, float* __restrict__ z_out,
    const ExpertDev* __restrict__ ex, const int32_t* __restrict__ topk_idx, int M) {
    const int t = (int)blockIdx.x;
    if (t >= M) return;
    __shared__ uint8_t s_ok[MOE_TOPK];
    if (threadIdx.x < MOE_TOPK) s_ok[threadIdx.x] = (ex[topk_idx[t * MOE_TOPK + threadIdx.x]].pad == 0) ? 1 : 0;
    __syncthreads();
    for (int d = (int)threadIdx.x; d < MOE_D; d += 256) {
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < MOE_TOPK; ++s) {
            if (s_ok[s]) sum += y[(size_t)(t * MOE_TOPK + s) * MOE_D + d];
        }
        z_out[(size_t)t * MOE_D + d] = sum;
    }
}

// =================================================================================================
// 7. Zipf Hybrid Placement Planner (Replaces Blind e=0..511 Static Fill!) + Host Launchers
// =================================================================================================
struct ZipfHybridPlanner {
    // Given per-expert empirical routing weights/frequencies for one layer (length n_experts),
    // returns expert indices sorted descending by hotness (ties broken by id ascending) so the
    // hottest `vram_slots` experts fill static VRAM and the remaining cold tail lives in RAM/SSD.
    static std::vector<int> rank_experts_zipf(const float* freq, int n_experts = MOE_E) {
        std::vector<int> order(n_experts);
        std::iota(order.begin(), order.end(), 0);
        if (!freq) return order;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return freq[a] > freq[b];
        });
        return order;
    }

    // Online EMA hotness tracker for turn-adaptive promotion without offline expert-profile.bin.
    static void update_ema_freq(std::vector<float>& ema, const int32_t* topk_idx, int n_pairs, float decay = 0.995f) {
        for (float& v : ema) v *= decay;
        for (int i = 0; i < n_pairs; ++i) {
            const int e = topk_idx[i];
            if (e >= 0 && (size_t)e < ema.size()) ema[e] += 1.0f;
        }
    }
};

// Host dispatcher for Dense sdot4 Q8_1 GEMV (auto-picks K-split for small N <= 128, LDS X for K <= 4096).
template <int FMT>
inline bool launch_dense_sdot4_t(hipStream_t s, const void* W, int N, int K, const Hy4Q81* Xq, float* Y, int M) {
    if (M < 1 || M > 8 || (K & 31) != 0) return false;
    if constexpr (FMT != FMT_G_Q8_0 && FMT != FMT_G_IQ4_NL) {
        if ((K & 255) != 0) return false;
    }
    auto& st = hip_v2_stats();
    if (N <= 128 && (K & 255) == 0 && K >= 2048) {
        st.sdot4_ksplit_gemv.fetch_add(1, std::memory_order_relaxed);
        if (M <= 1)      hipLaunchKernelGGL((k_gguf_sdot4_ksplit<FMT, 1>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xq, Y, M);
        else if (M <= 2) hipLaunchKernelGGL((k_gguf_sdot4_ksplit<FMT, 2>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xq, Y, M);
        else if (M <= 4) hipLaunchKernelGGL((k_gguf_sdot4_ksplit<FMT, 4>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xq, Y, M);
        else             hipLaunchKernelGGL((k_gguf_sdot4_ksplit<FMT, 8>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xq, Y, M);
        return true;
    }
    st.sdot4_dense_gemv.fetch_add(1, std::memory_order_relaxed);
    const dim3 g((N + 7) / 8);
    const int nb = K >> 5;
    const size_t lds_bytes = (size_t)M * (size_t)nb * sizeof(Hy4Q81);
    const bool use_lds = (lds_bytes <= 24576u);
    const size_t smem = use_lds ? lds_bytes : 0u;
    if (M <= 1)      hipLaunchKernelGGL((k_gguf_sdot4_gemv<FMT, 1>), g, dim3(256), smem, s, (const uint8_t*)W, N, K, Xq, Y, M, use_lds);
    else if (M <= 2) hipLaunchKernelGGL((k_gguf_sdot4_gemv<FMT, 2>), g, dim3(256), smem, s, (const uint8_t*)W, N, K, Xq, Y, M, use_lds);
    else if (M <= 4) hipLaunchKernelGGL((k_gguf_sdot4_gemv<FMT, 4>), g, dim3(256), smem, s, (const uint8_t*)W, N, K, Xq, Y, M, use_lds);
    else             hipLaunchKernelGGL((k_gguf_sdot4_gemv<FMT, 8>), g, dim3(256), smem, s, (const uint8_t*)W, N, K, Xq, Y, M, use_lds);
    return true;
}

inline bool linear_ksplit_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const Hy4Q81* Xq, const __half* Xh, float* Y, int M) {
    if (M < 1 || M > 8 || N <= 0 || N > 128 || K < 2048 || (K & 255) != 0) return false;
    if (fmt == FMT_G_BF16 || fmt == FMT_G_F16) {
        if (!Xh) return false;
        hip_v2_stats().sdot4_ksplit_gemv.fetch_add(1, std::memory_order_relaxed);
        if (fmt == FMT_G_BF16) {
            if (M <= 1)      hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_BF16, 1>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else if (M <= 2) hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_BF16, 2>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_BF16, 4>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else             hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_BF16, 8>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
        } else {
            if (M <= 1)      hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_F16, 1>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else if (M <= 2) hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_F16, 2>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_F16, 4>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
            else             hipLaunchKernelGGL((k_gguf_fp16_ksplit<FMT_G_F16, 8>), dim3(N), dim3(256), 0, s, (const uint8_t*)W, N, K, Xh, Y, M);
        }
        return true;
    }
    if (!Xq) return false;
    switch (fmt) {
        case FMT_G_Q8_0:    return launch_dense_sdot4_t<FMT_G_Q8_0>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q4_K:    return launch_dense_sdot4_t<FMT_G_Q4_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q5_K:    return launch_dense_sdot4_t<FMT_G_Q5_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q6_K:    return launch_dense_sdot4_t<FMT_G_Q6_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ4_XS:  return launch_dense_sdot4_t<FMT_G_IQ4_XS>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ4_NL:  return launch_dense_sdot4_t<FMT_G_IQ4_NL>(s, W, N, K, Xq, Y, M);
        default: return false;
    }
}

inline bool linear_sdot4_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const Hy4Q81* Xq, const __half* Xh, float* Y, int M) {
    if (fmt == FMT_G_BF16 || fmt == FMT_G_F16) {
        if (M < 1 || M > 8 || (K & 7) != 0 || !Xh) return false;
        if (N <= 128 && K >= 2048 && (K & 255) == 0) return linear_ksplit_gguf(s, fmt, W, N, K, nullptr, Xh, Y, M);
        hip_v2_stats().sdot4_dense_gemv.fetch_add(1, std::memory_order_relaxed);
        const dim3 g((N + 7) / 8);
        const bool use_lds = ((size_t)M * (size_t)K * 2u <= 28672u);
        const size_t lds = use_lds ? ((size_t)M * (size_t)K * 2u) : 0u;
        if (fmt == FMT_G_BF16) {
            if (M <= 1)      hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_BF16, 1>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else if (M <= 2) hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_BF16, 2>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_BF16, 4>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else             hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_BF16, 8>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
        } else {
            if (M <= 1)      hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_F16, 1>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else if (M <= 2) hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_F16, 2>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else if (M <= 4) hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_F16, 4>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
            else             hipLaunchKernelGGL((k_gguf_fp16_lds_gemv<FMT_G_F16, 8>), g, dim3(256), lds, s, (const uint8_t*)W, N, K, Xh, Y, M, use_lds);
        }
        return true;
    }
    switch (fmt) {
        case FMT_G_IQ2_XXS: return launch_dense_sdot4_t<FMT_G_IQ2_XXS>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ2_XS:  return launch_dense_sdot4_t<FMT_G_IQ2_XS>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q1_0:    return launch_dense_sdot4_t<FMT_G_Q1_0>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ2_S:   return launch_dense_sdot4_t<FMT_G_IQ2_S>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q2_K:    return launch_dense_sdot4_t<FMT_G_Q2_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q3_K:    return launch_dense_sdot4_t<FMT_G_Q3_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q8_0:    return launch_dense_sdot4_t<FMT_G_Q8_0>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q4_K:    return launch_dense_sdot4_t<FMT_G_Q4_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q5_K:    return launch_dense_sdot4_t<FMT_G_Q5_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_Q6_K:    return launch_dense_sdot4_t<FMT_G_Q6_K>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ3_XXS: return launch_dense_sdot4_t<FMT_G_IQ3_XXS>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ3_S:   return launch_dense_sdot4_t<FMT_G_IQ3_S>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ4_XS:  return launch_dense_sdot4_t<FMT_G_IQ4_XS>(s, W, N, K, Xq, Y, M);
        case FMT_G_IQ4_NL:  return launch_dense_sdot4_t<FMT_G_IQ4_NL>(s, W, N, K, Xq, Y, M);
        default: return false;
    }
}

inline void launch_linmulti_sdot4(hipStream_t s, const LinMultiGgufPlan& plan, const Hy4Q81* Xq, int M) {
    if (plan.n_jobs <= 0 || plan.total_blocks <= 0 || M < 1 || M > 8) return;
    hip_v2_stats().sdot4_linmulti.fetch_add(1, std::memory_order_relaxed);
    const bool use_lds = ((size_t)M * (size_t)(plan.K >> 5) * sizeof(Hy4Q81) <= 28672u);
    const size_t lds = use_lds ? ((size_t)M * (size_t)(plan.K >> 5) * sizeof(Hy4Q81)) : 0u;
    if (M <= 1)      hipLaunchKernelGGL((k_gguf_sdot4_linmulti<1>), dim3(plan.total_blocks), dim3(256), lds, s, plan, Xq, M, use_lds);
    else if (M <= 4) hipLaunchKernelGGL((k_gguf_sdot4_linmulti<4>), dim3(plan.total_blocks), dim3(256), lds, s, plan, Xq, M, use_lds);
    else             hipLaunchKernelGGL((k_gguf_sdot4_linmulti<8>), dim3(plan.total_blocks), dim3(256), lds, s, plan, Xq, M, use_lds);
}

inline size_t verify_dedup_ws_bytes() {
    auto up = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    size_t off = 0;
    off += up(MAX_VERIFY_P * sizeof(int));                        // solo_exp
    off += up(MAX_VERIFY_P * sizeof(int));                        // solo_pair
    off += up(sizeof(int));                                       // n_solo
    off += up(MAX_VERIFY_P * sizeof(int));                        // multi_exp
    off += up(MAX_VERIFY_P * sizeof(int));                        // multi_cnt
    off += up(MAX_VERIFY_P * MAX_VERIFY_W * sizeof(int));         // multi_pair
    off += up(sizeof(int));                                       // n_multi
    off += up(sizeof(int));                                       // miss_cnt
    off += up(MAX_VERIFY_P * sizeof(int));                        // miss_pairs
    off += up((size_t)MAX_VERIFY_W * (MOE_D / 32) * sizeof(Hy4Q81)); // zq
    off += up((size_t)MAX_VERIFY_P * (MOE_D / 32) * sizeof(Hy4Q81)); // hq
    off += up((size_t)MAX_VERIFY_P * MOE_D * sizeof(float));      // y
    return off;
}

inline VerifyDedupWs verify_dedup_ws_from_raw(void* raw) {
    VerifyDedupWs w{};
    if (!raw) return w;
    auto up = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    uint8_t* p = static_cast<uint8_t*>(raw);
    auto take = [&](size_t bytes) -> void* { void* r = p; p += up(bytes); return r; };
    w.solo_exp   = static_cast<int*>(take(MAX_VERIFY_P * sizeof(int)));
    w.solo_pair  = static_cast<int*>(take(MAX_VERIFY_P * sizeof(int)));
    w.n_solo     = static_cast<int*>(take(sizeof(int)));
    w.multi_exp  = static_cast<int*>(take(MAX_VERIFY_P * sizeof(int)));
    w.multi_cnt  = static_cast<int*>(take(MAX_VERIFY_P * sizeof(int)));
    w.multi_pair = static_cast<int*>(take(MAX_VERIFY_P * MAX_VERIFY_W * sizeof(int)));
    w.n_multi    = static_cast<int*>(take(sizeof(int)));
    w.miss_cnt   = static_cast<int*>(take(sizeof(int)));
    w.miss_pairs = static_cast<int*>(take(MAX_VERIFY_P * sizeof(int)));
    w.zq         = static_cast<Hy4Q81*>(take((size_t)MAX_VERIFY_W * (MOE_D / 32) * sizeof(Hy4Q81)));
    w.hq         = static_cast<Hy4Q81*>(take((size_t)MAX_VERIFY_P * (MOE_D / 32) * sizeof(Hy4Q81)));
    w.y          = static_cast<float*>(take((size_t)MAX_VERIFY_P * MOE_D * sizeof(float)));
    w.ready      = true;
    return w;
}

// Zero-extra-VRAM dispatcher aliasing MoeWs (supports z_f32, z_out_h, and accum=1 via skd::k_moe_reduce!).
inline bool moe_verify_sdot4_dedup_raw(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const float* z_f32, const int32_t* topk_idx, const float* topk_w,
    float* z_out, __half* z_out_h, int M, void* raw_ws, int accum = 0) {
    if (M < 1 || M > MAX_VERIFY_W || !raw_ws) return false;
    VerifyDedupWs ws = verify_dedup_ws_from_raw(raw_ws);
    const int P = M * MOE_TOPK;
    auto& st = hip_v2_stats();

    if (z_f32) quantize_q8_1_f32(s, z_f32, ws.zq, MOE_D, M);
    else       quantize_q8_1(s, z, ws.zq, MOE_D, M);

    hipLaunchKernelGGL(k_group_verify_hy4, dim3(1), dim3(128), 0, s,
                       experts, topk_idx, P,
                       ws.solo_exp, ws.solo_pair, ws.n_solo,
                       ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi,
                       ws.miss_cnt, ws.miss_pairs);

    st.sdot4_moe_dedup_solo.fetch_add(2, std::memory_order_relaxed);
    hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<true, 1>), dim3(MOE_D / 32, P), dim3(256), 0, s,
                       sec4_base, (const uint8_t*)experts, ws.zq, ws.solo_exp, (const int*)nullptr, ws.solo_pair, ws.n_solo, ws.hq);
    hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<true, 1>), dim3(MOE_D / 16, P), dim3(256), 0, s,
                       sec4_base, (const uint8_t*)experts, topk_w, ws.solo_exp, (const int*)nullptr, ws.solo_pair, ws.n_solo, ws.hq, ws.y);

    if (M >= 2) {
        const int max_multi = P / 2;
        st.sdot4_moe_dedup_multi.fetch_add(2, std::memory_order_relaxed);
        if (M <= 2) {
            hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<false, 2>), dim3(MOE_D / 32, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, ws.zq, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq);
            hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<false, 2>), dim3(MOE_D / 16, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, topk_w, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq, ws.y);
        } else if (M <= 4) {
            hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<false, 4>), dim3(MOE_D / 32, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, ws.zq, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq);
            hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<false, 4>), dim3(MOE_D / 16, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, topk_w, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq, ws.y);
        } else {
            hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<false, 8>), dim3(MOE_D / 32, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, ws.zq, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq);
            hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<false, 8>), dim3(MOE_D / 16, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, topk_w, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq, ws.y);
        }
    }

    if (z_out) {
        hipLaunchKernelGGL(skd::k_moe_reduce, dim3(M), dim3(256), 0, s, ws.y, z_out, z_out_h, experts, topk_idx, accum);
    }
    return true;
}

// Complete GPU-sorted deduplicated W=1..8 verify MoE pipeline (zero host sync, 100% HIP-Graph safe!).
inline bool moe_verify_sdot4_dedup(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const int32_t* topk_idx, const float* topk_w,
    float* z_out, int M, VerifyDedupWs& ws) {
    if (M < 1 || M > MAX_VERIFY_W || !ws.ready) return false;
    const int P = M * MOE_TOPK;
    auto& st = hip_v2_stats();

    // 1. Quantize M latent activation vectors [M, 1536] -> Hy4Q81 (1 tiny kernel)
    quantize_q8_1(s, z, ws.zq, MOE_D, M);

    // 2. Deterministic single-CTA GPU grouping into solo (cnt==1) + multi (cnt>=2) + CPU miss list
    hipLaunchKernelGGL(k_group_verify_hy4, dim3(1), dim3(128), 0, s,
                       experts, topk_idx, P,
                       ws.solo_exp, ws.solo_pair, ws.n_solo,
                       ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi,
                       ws.miss_cnt, ws.miss_pairs);

    // 3. Low-LDS solo pass (cnt == 1 experts: 3.8 KiB LDS -> max CU occupancy!)
    st.sdot4_moe_dedup_solo.fetch_add(2, std::memory_order_relaxed);
    hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<true, 1>), dim3(MOE_D / 32, P), dim3(256), 0, s,
                       sec4_base, (const uint8_t*)experts, ws.zq, ws.solo_exp, (const int*)nullptr, ws.solo_pair, ws.n_solo, ws.hq);
    hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<true, 1>), dim3(MOE_D / 16, P), dim3(256), 0, s,
                       sec4_base, (const uint8_t*)experts, topk_w, ws.solo_exp, (const int*)nullptr, ws.solo_pair, ws.n_solo, ws.hq, ws.y);

    // 4. Deduplicated multi pass (cnt >= 2 colliding experts: reads weights ONCE across all colliding tokens!)
    if (M >= 2) {
        const int max_multi = P / 2;
        st.sdot4_moe_dedup_multi.fetch_add(2, std::memory_order_relaxed);
        if (M <= 4) {
            hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<false, 4>), dim3(MOE_D / 32, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, ws.zq, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq);
            hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<false, 4>), dim3(MOE_D / 16, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, topk_w, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq, ws.y);
        } else {
            hipLaunchKernelGGL((k_moe_gu_sdot4_dedup<false, 8>), dim3(MOE_D / 32, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, ws.zq, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq);
            hipLaunchKernelGGL((k_moe_dn_sdot4_dedup<false, 8>), dim3(MOE_D / 16, max_multi), dim3(256), 0, s,
                               sec4_base, (const uint8_t*)experts, topk_w, ws.multi_exp, ws.multi_cnt, ws.multi_pair, ws.n_multi, ws.hq, ws.y);
        }
    }

    // 5. Deterministic slot-order reduction
    if (z_out) {
        hipLaunchKernelGGL(k_moe_reduce_dedup, dim3(M), dim3(256), 0, s, ws.y, z_out, experts, topk_idx, M);
    }
    return true;
}

#endif  // !HY4_CUDA

}  // namespace sdot4
}  // namespace hipv2
}  // namespace hy4
