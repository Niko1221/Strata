// hy4_wmma128_gguf.hip.h - Standalone AMD HIP Pipelined BM=128xBN=128xBK=64 WMMA MoE & Dense GEMM
// + RDNA4/RDNA3/RDNA3.5 Native INT8 WMMA (383/206/119 TOPS) + RDNA2 sdot4 INT8 Tiled Prefill.
//
// Strict per-architecture separation (Standing Rule #2):
//   - RDNA4  (gfx1200/gfx1201): 2-CTA/CU XOR-swizzled 128x128x64 FP16 WMMA + Native INT8 WMMA (1-term & 2-term exact)
//                               + bit-exact Q3_K/Q2_K int8 folding + FP16 HG codebook LUT + v_perm_b32 unpack
//   - RDNA3  (gfx1100..1103)  : Dedicated discrete-VRAM 128x128x64 FP16 WMMA (L2 group=8) + gfx11 INT8 WMMA
//   - RDNA3.5(gfx1150..1153)  : Dedicated Strix Halo UMA 128x128x64 FP16 WMMA (MALL group=4, 4x weight reuse vs BM=32)
//   - RDNA2  (gfx1030..1036)  : Zero-WMMA 64x64x32 v_dot4_i32_i8 (sdot4) Q8_1 tiled Dense & Grouped MoE (2x fdot2 rate!)
//
// Supports ALL 4 official GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL
// including mixed gate_code != up_code != dn_code MoE experts.
// Cleanroom drop-in header for Hy4.1-Flash HIP v2.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "hy4_gguf_quant.hip.h"
#include "skmoe.hip.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace hy4 {
namespace hipv2 {

// Shared Rule-2 zero-env telemetry counters across all 4 HIP v2 kernel rewrite headers.
struct HipV2Stats {
    std::atomic<uint64_t> wmma128_dense_fp16{0};
    std::atomic<uint64_t> wmma128_dense_int8{0};
    std::atomic<uint64_t> wmma128_moe_fp16{0};
    std::atomic<uint64_t> wmma128_moe_int8{0};
    std::atomic<uint64_t> rdna2_sdot4_prefill{0};
    std::atomic<uint64_t> sdot4_dense_gemv{0};
    std::atomic<uint64_t> sdot4_ksplit_gemv{0};
    std::atomic<uint64_t> sdot4_linmulti{0};
    std::atomic<uint64_t> sdot4_moe_dedup_solo{0};
    std::atomic<uint64_t> sdot4_moe_dedup_multi{0};
    std::atomic<uint64_t> wmma_indexer_score{0};
    std::atomic<uint64_t> mla_q8_v2_attend{0};
    std::atomic<uint64_t> suffix_sam_queries{0};
    std::atomic<uint64_t> dfly_dev_chain_steps{0};
    std::atomic<uint64_t> hip_graph_replays{0};
    std::atomic<uint64_t> async_promo_swaps{0};
};

inline HipV2Stats& hip_v2_stats() {
    static HipV2Stats s;
    return s;
}

namespace wmma128 {

#if !HY4_CUDA

using h2_t  = _Float16 __attribute__((ext_vector_type(2)));
using h8_t  = _Float16 __attribute__((ext_vector_type(8)));
using h16_t = _Float16 __attribute__((ext_vector_type(16)));
using b8_t  = short __attribute__((ext_vector_type(8)));
using b16_t = short __attribute__((ext_vector_type(16)));
using f8_t  = float __attribute__((ext_vector_type(8)));
using i2_t  = int __attribute__((ext_vector_type(2)));
using i4_t  = int __attribute__((ext_vector_type(4)));
using i8_t  = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f8_t f8_zero() { return f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; }
__device__ __forceinline__ i8_t i8_zero() { return i8_t{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ __forceinline__ h8_t ld_h8(const _Float16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(h8_t, v);
}

__device__ __forceinline__ h16_t pack_h16(uint4 a, uint4 b) {
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(h16_t, t);
}

__device__ __forceinline__ i2_t ld_i2(const int8_t* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    return __builtin_bit_cast(i2_t, v);
}

__device__ __forceinline__ i4_t ld_i4(const int8_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(i4_t, v);
}

__device__ __forceinline__ float swiglu_hy4(float g, float u) {
    const float gc = fminf(g, 10.0f);
    const float uc = fminf(fmaxf(u, -10.0f), 10.0f);
    return __fdividef(gc * uc, 1.0f + __expf(-gc));
}

__device__ __forceinline__ uint32_t pack_f32_h2(float a, float b) {
    const h2_t v = {(_Float16)gq::clamp_fp16_safe(a), (_Float16)gq::clamp_fp16_safe(b)};
    return __builtin_bit_cast(uint32_t, v);
}

// Carry-free per-byte two's complement negation for non-zero magnitudes in [1..127].
// All IQ2/IQ3 codebook bytes lie strictly in [1..62] (never 0, never 0x80), so (g ^ sg) + (sg & 0x01010101u) is exact.
__device__ __forceinline__ uint32_t neg_nz_bytes4(uint32_t g, uint32_t mask4) {
    const uint32_t sg = ((mask4 & 1u) ? 0x000000FFu : 0u) |
                        ((mask4 & 2u) ? 0x0000FF00u : 0u) |
                        ((mask4 & 4u) ? 0x00FF0000u : 0u) |
                        ((mask4 & 8u) ? 0xFF000000u : 0u);
    return (g ^ sg) + (sg & 0x01010101u);
}

// Hardware v_perm_b32: unpack 4 unsigned bytes in [0..255] into two packed _Float16 pairs (lo = bytes 0,1; hi = bytes 2,3).
__device__ __forceinline__ void u8x4_to_h2x2(uint32_t u, h2_t& lo, h2_t& hi, float bias = -1024.0f) {
    const h2_t off = {(_Float16)bias, (_Float16)bias};
    lo = __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off;
    hi = __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off;
}

// Hardware v_perm_b32: unpack 4 signed int8 in [-128..127] into two packed _Float16 pairs.
__device__ __forceinline__ void s8x4_to_h2x2(uint32_t s, h2_t& lo, h2_t& hi) {
    const uint32_t u = s ^ 0x80808080u;
    const h2_t off = {(_Float16)-1152.0f, (_Float16)-1152.0f};
    lo = __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off;
    hi = __builtin_bit_cast(h2_t, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off;
}

// Hardware v_perm_b32: 4-nibble IQ4_NL LUT in 4 VGPR instructions (zero LDS required).
__device__ __forceinline__ uint32_t iq4nl_lut4(uint32_t nib4) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = nib4 & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((nib4 >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

// Build 16-entry FP16 sign-mask table (128 B LDS): entry i in 0..15 maps 4 sign bits to 2x uint32 XOR masks for 4 FP16 values.
__device__ __forceinline__ void init_sign16_h2(uint2 ssign[16]) {
    if (threadIdx.x < 16) {
        const uint32_t i = (uint32_t)threadIdx.x;
        ssign[i] = make_uint2(((i & 1u) ? 0x00008000u : 0u) | ((i & 2u) ? 0x80000000u : 0u),
                              ((i & 4u) ? 0x00008000u : 0u) | ((i & 8u) ? 0x80000000u : 0u));
    }
}

// Build pre-expanded FP16 HG codebook for IQ2_XXS (256 x 8 FP16 = 4,096 B LDS).
__device__ __forceinline__ void init_iq2xxs_hg(uint4 sgrid_h[256]) {
    const int tid = (int)threadIdx.x;
    if (tid < 256) {
        const uint64_t g = gqtab::iq2xxs_grid[tid];
        const uint32_t lo = (uint32_t)g, hi = (uint32_t)(g >> 32);
        h2_t a, b, c, d;
        u8x4_to_h2x2(lo, a, b, -1024.0f);
        u8x4_to_h2x2(hi, c, d, -1024.0f);
        sgrid_h[tid] = make_uint4(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b),
                                  __builtin_bit_cast(uint32_t, c), __builtin_bit_cast(uint32_t, d));
    }
}

// =================================================================================================
// 1. Fast Register-Prefetched 32-Weight Sub-Block Load & FP16 Unpack (All GSQ-RCO + Dense Formats)
//    One thread owns 32 consecutive weights (ib = 0..7 within a 256-elem superblock -> 16 packed h2 = 4 uint4).
// =================================================================================================
template <int FMT>
struct RawSub32 {
    static constexpr int NW =
        (FMT == FMT_G_IQ2_XXS || FMT == FMT_G_IQ2_S || FMT == FMT_G_IQ2_XS) ? 3 :
        (FMT == FMT_G_IQ3_XXS || FMT == FMT_G_IQ3_S) ? 4 :
        (FMT == FMT_G_IQ4_XS || FMT == FMT_G_IQ4_NL) ? 5 :
        (FMT == FMT_G_Q8_0) ? 9 :
        (FMT == FMT_G_Q2_K || FMT == FMT_G_Q4_K) ? 10 :
        (FMT == FMT_G_BF16 || FMT == FMT_G_F16) ? 16 : 18;
    uint32_t w[NW];
};

template <int FMT>
__device__ __forceinline__ void prefetch_sub32(const uint8_t* __restrict__ rp, int sb, int ib, RawSub32<FMT>& r) {
    if constexpr (FMT == FMT_G_IQ2_XXS) {
        const uint8_t* b = rp + (size_t)sb * 66u;
        const uint8_t* gidx = b + 2 + ib * 8;
        r.w[0] = gq::ld32u(gidx);
        r.w[1] = gq::ld32u(gidx + 4);
        r.w[2] = gq::ld16u(b);
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const uint8_t* b = rp + (size_t)sb * 82u;
        r.w[0] = gq::ld32u(b + 2 + ib * 4);
        r.w[1] = gq::ld32u(b + 34 + ib * 4);
        r.w[2] = (uint32_t)gq::ld16u(b) | ((uint32_t)b[66 + ib] << 16) | ((uint32_t)b[74 + ib] << 24);
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const uint8_t* b = rp + (size_t)sb * 84u;
        const uint8_t* qs = b + 16 + 32 * (ib >> 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[k] = gq::ld32u(qs + 4 * k);
        r.w[8] = gq::ld32u(b + 80);
        r.w[9] = (uint32_t)gq::ld16u(b + 2 * ib) | ((uint32_t)(ib & 3) << 16);
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const uint8_t* b = rp + (size_t)sb * 110u;
        const uint8_t* qs = b + 32 + 32 * (ib >> 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[k] = gq::ld32u(qs + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[8 + k] = gq::ld32u(b + 4 * k);
        const int sc0 = gq::q3k_scale_at(b + 96, 2 * ib);
        const int sc1 = gq::q3k_scale_at(b + 96, 2 * ib + 1);
        r.w[16] = (uint32_t)gq::ld16u(b + 108) | ((uint32_t)(uint8_t)(int8_t)sc0 << 16) | ((uint32_t)(uint8_t)(int8_t)sc1 << 24);
        r.w[17] = (uint32_t)ib;
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const uint8_t* blk = rp + (size_t)(sb * 8 + ib) * 34u;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[k] = gq::ld32u(blk + 2 + 4 * k);
        r.w[8] = gq::ld16u(blk);
    } else if constexpr (FMT == FMT_G_BF16 || FMT == FMT_G_F16) {
        const uint4* p = reinterpret_cast<const uint4*>(rp + (size_t)(sb * 256 + ib * 32) * 2u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 v = p[k];
            r.w[4 * k + 0] = v.x; r.w[4 * k + 1] = v.y; r.w[4 * k + 2] = v.z; r.w[4 * k + 3] = v.w;
        }
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const uint8_t* b = rp + (size_t)sb * 144u;
        const uint8_t* qs = b + 16 + ((ib >> 1) << 5);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[k] = gq::ld32u(qs + 4 * k);
        r.w[8] = gq::ld32u(b);
        uint8_t sc, mn;
        gq::q4k_sc_min(ib, b + 4, sc, mn);
        r.w[9] = (uint32_t)sc | ((uint32_t)mn << 8) | ((uint32_t)(ib & 1) << 16);
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const uint8_t* b = rp + (size_t)sb * 210u;
        const int h128 = ib >> 2, qgrp = ib & 3;
        const uint8_t* ql = b + h128 * 64 + ((qgrp & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + h128 * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[k] = gq::ld32u(ql + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.w[8 + k] = gq::ld32u(qh + 4 * k);
        r.w[16] = (uint32_t)gq::ld16u(b + 208) | ((uint32_t)gq::ld16u(b + 192 + h128 * 8 + 2 * qgrp) << 16);
        r.w[17] = (uint32_t)qgrp;
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const uint8_t* b = rp + (size_t)sb * 98u;
        r.w[0] = gq::ld32u(b + 2 + ib * 8);
        r.w[1] = gq::ld32u(b + 6 + ib * 8);
        r.w[2] = gq::ld32u(b + 66 + ib * 4);
        r.w[3] = gq::ld16u(b);
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const uint8_t* b = rp + (size_t)sb * 136u;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = gq::ld32u(b + 8 + ib * 16 + 4 * k);
        const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((gq::ld16u(b + 2) >> (2 * ib)) & 3u) << 4);
        r.w[4] = (uint32_t)gq::ld16u(b) | ((uint32_t)(uint8_t)(int8_t)(ls - 32) << 16);
    }
}

// Fast decode of RawSub32<FMT> -> 16 packed _Float16 pairs (hw[0..15] = 32 FP16 weights).
template <int FMT>
__device__ __forceinline__ void decode_sub32_fp16(const RawSub32<FMT>& r, uint32_t (&hw)[16],
                                                  const uint4* sgrid_xxs_h = nullptr, const uint2* ssign16 = nullptr) {
    if constexpr (FMT == FMT_G_F16) {
#pragma unroll
        for (int k = 0; k < 16; ++k) hw[k] = r.w[k];
    } else if constexpr (FMT == FMT_G_BF16) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a = gq::bf16_f32((uint16_t)(r.w[k] & 0xFFFFu));
            const float b = gq::bf16_f32((uint16_t)(r.w[k] >> 16));
            hw[k] = pack_f32_h2(a, b);
        }
    } else if constexpr (FMT == FMT_G_Q8_0) {
        const _Float16 d = (_Float16)gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
        const h2_t sc = {d, d};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            h2_t a, b;
            s8x4_to_h2x2(r.w[k], a, b);
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc);
        }
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const float dbf = gq::clamp_fp16_safe(gq::fp16_f32((uint16_t)(r.w[2] & 0xFFFFu)) * (0.5f + (float)(r.w[1] >> 28)) * 0.25f);
        const h2_t sc = {(_Float16)dbf, (_Float16)dbf};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (r.w[0] >> (8 * l)) & 0xFFu;
            const uint32_t sgn = gq::ksigns_even8(r.w[1] >> (7 * l));
            if (sgrid_xxs_h && ssign16) {
                const uint4 g = sgrid_xxs_h[idx];
                const uint2 sl = ssign16[sgn & 15u];
                const uint2 sh = ssign16[(sgn >> 4) & 15u];
                hw[4 * l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, g.x ^ sl.x) * sc);
                hw[4 * l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, g.y ^ sl.y) * sc);
                hw[4 * l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, g.z ^ sh.x) * sc);
                hw[4 * l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2_t, g.w ^ sh.y) * sc);
            } else {
                const uint64_t gv = gqtab::iq2xxs_grid[idx];
                const uint32_t q0 = neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
                const uint32_t q1 = neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
                h2_t a, b, c, d;
                s8x4_to_h2x2(q0, a, b);
                s8x4_to_h2x2(q1, c, d);
                hw[4 * l + 0] = __builtin_bit_cast(uint32_t, a * sc);
                hw[4 * l + 1] = __builtin_bit_cast(uint32_t, b * sc);
                hw[4 * l + 2] = __builtin_bit_cast(uint32_t, c * sc);
                hw[4 * l + 3] = __builtin_bit_cast(uint32_t, d * sc);
            }
        }
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const float d = gq::fp16_f32((uint16_t)(r.w[2] & 0xFFFFu));
        const uint32_t qh = (r.w[2] >> 16) & 0xFFu;
        const uint32_t scb = r.w[2] >> 24;
        const float db0 = gq::clamp_fp16_safe(d * (0.5f + (float)(scb & 0xFu)) * 0.25f);
        const float db1 = gq::clamp_fp16_safe(d * (0.5f + (float)(scb >> 4)) * 0.25f);
        const h2_t sc0 = {(_Float16)db0, (_Float16)db0};
        const h2_t sc1 = {(_Float16)db1, (_Float16)db1};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((r.w[0] >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t sgn = (r.w[1] >> (8 * l)) & 0xFFu;
            const uint64_t gv = gqtab::iq2s_grid[idx];
            const uint32_t q0 = neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
            const uint32_t q1 = neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
            const h2_t sc = (l < 2) ? sc0 : sc1;
            h2_t a, b, c, d2;
            s8x4_to_h2x2(q0, a, b);
            s8x4_to_h2x2(q1, c, d2);
            hw[4 * l + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[4 * l + 1] = __builtin_bit_cast(uint32_t, b * sc);
            hw[4 * l + 2] = __builtin_bit_cast(uint32_t, c * sc);
            hw[4 * l + 3] = __builtin_bit_cast(uint32_t, d2 * sc);
        }
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
        const float dmin = gq::fp16_f32((uint16_t)(r.w[8] >> 16));
        const uint32_t sc2 = r.w[9] & 0xFFFFu;
        const int sh = 2 * (int)((r.w[9] >> 16) & 3u);
        const h2_t sa = {(_Float16)gq::clamp_fp16_safe(d * (float)(sc2 & 0xFu)),
                         (_Float16)gq::clamp_fp16_safe(d * (float)(sc2 & 0xFu))};
        const h2_t sb = {(_Float16)gq::clamp_fp16_safe(d * (float)((sc2 >> 8) & 0xFu)),
                         (_Float16)gq::clamp_fp16_safe(d * (float)((sc2 >> 8) & 0xFu))};
        const h2_t ma = {(_Float16)gq::clamp_fp16_safe(-dmin * (float)((sc2 >> 4) & 0xFu)),
                         (_Float16)gq::clamp_fp16_safe(-dmin * (float)((sc2 >> 4) & 0xFu))};
        const h2_t mb = {(_Float16)gq::clamp_fp16_safe(-dmin * (float)((sc2 >> 12) & 0xFu)),
                         (_Float16)gq::clamp_fp16_safe(-dmin * (float)((sc2 >> 12) & 0xFu))};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (r.w[k] >> sh) & 0x03030303u;
            const h2_t sc = (k < 4) ? sa : sb;
            const h2_t mn = (k < 4) ? ma : mb;
            h2_t a, b;
            u8x4_to_h2x2(q, a, b, -1024.0f);
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc + mn);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc + mn);
        }
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[16] & 0xFFFFu));
        const float e0 = gq::clamp_fp16_safe(d * (float)(int8_t)((r.w[16] >> 16) & 0xFFu));
        const float e1 = gq::clamp_fp16_safe(d * (float)(int8_t)((r.w[16] >> 24) & 0xFFu));
        const h2_t sa = {(_Float16)e0, (_Float16)e0};
        const h2_t sb = {(_Float16)e1, (_Float16)e1};
        const int ib = (int)r.w[17];
        const int qsh = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qu = ((r.w[k] >> qsh) & 0x03030303u) | (((r.w[8 + k] >> ib) & 0x01010101u) << 2);
            const h2_t sc = (k < 4) ? sa : sb;
            h2_t a, b;
            u8x4_to_h2x2(qu, a, b, -1028.0f);  // (1024 + qu) - 1028 == qu - 4 in [-4..3]
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc);
        }
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
        const float dm = gq::fp16_f32((uint16_t)(r.w[8] >> 16));
        const float scf = gq::clamp_fp16_safe(d * (float)(r.w[9] & 0xFFu));
        const float mnf = gq::clamp_fp16_safe(-dm * (float)((r.w[9] >> 8) & 0xFFu));
        const int sh = (r.w[9] & 0x10000u) ? 4 : 0;
        const h2_t sc = {(_Float16)scf, (_Float16)scf}, mn = {(_Float16)mnf, (_Float16)mnf};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (r.w[k] >> sh) & 0x0F0F0F0Fu;
            h2_t a, b;
            u8x4_to_h2x2(q, a, b, -1024.0f);
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc + mn);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc + mn);
        }
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[16] & 0xFFFFu));
        const float e0 = gq::clamp_fp16_safe(d * (float)(int8_t)((r.w[16] >> 16) & 0xFFu));
        const float e1 = gq::clamp_fp16_safe(d * (float)(int8_t)((r.w[16] >> 24) & 0xFFu));
        const h2_t sa = {(_Float16)e0, (_Float16)e0}, sb = {(_Float16)e1, (_Float16)e1};
        const int qgrp = (int)r.w[17];
        const int ql_sh = (qgrp >= 2) ? 4 : 0, qh_sh = 2 * qgrp;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qu = ((r.w[k] >> ql_sh) & 0x0F0F0F0Fu) | (((r.w[8 + k] >> qh_sh) & 0x03030303u) << 4);
            const h2_t sc = (k < 4) ? sa : sb;
            h2_t a, b;
            u8x4_to_h2x2(qu, a, b, -1056.0f);  // (1024 + qu) - 1056 == qu - 32
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc);
        }
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const float dbf = gq::clamp_fp16_safe(gq::fp16_f32((uint16_t)(r.w[3] & 0xFFFFu)) * (0.5f + (float)(r.w[2] >> 28)) * 0.5f);
        const h2_t sc = {(_Float16)dbf, (_Float16)dbf};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t pair = (r.w[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
            const uint32_t sgn = gq::ksigns_even8(r.w[2] >> (7 * l));
            const uint32_t q0 = neg_nz_bytes4(gqtab::iq3xxs_grid[pair & 0xFFu], sgn & 0xFu);
            const uint32_t q1 = neg_nz_bytes4(gqtab::iq3xxs_grid[pair >> 8], (sgn >> 4) & 0xFu);
            h2_t a, b, c, d2;
            s8x4_to_h2x2(q0, a, b);
            s8x4_to_h2x2(q1, c, d2);
            hw[4 * l + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[4 * l + 1] = __builtin_bit_cast(uint32_t, b * sc);
            hw[4 * l + 2] = __builtin_bit_cast(uint32_t, c * sc);
            hw[4 * l + 3] = __builtin_bit_cast(uint32_t, d2 * sc);
        }
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const float dl = gq::clamp_fp16_safe(gq::fp16_f32((uint16_t)(r.w[4] & 0xFFFFu)) * (float)(int8_t)((r.w[4] >> 16) & 0xFFu));
        const h2_t sc = {(_Float16)dl, (_Float16)dl};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qlo = iq4nl_lut4(r.w[k] & 0x0F0F0F0Fu);
            const uint32_t qhi = iq4nl_lut4((r.w[k] >> 4) & 0x0F0F0F0Fu);
            h2_t a, b, c, d2;
            s8x4_to_h2x2(qlo, a, b);
            s8x4_to_h2x2(qhi, c, d2);
            hw[2 * k + 0] = __builtin_bit_cast(uint32_t, a * sc);
            hw[2 * k + 1] = __builtin_bit_cast(uint32_t, b * sc);
            hw[8 + 2 * k + 0] = __builtin_bit_cast(uint32_t, c * sc);
            hw[8 + 2 * k + 1] = __builtin_bit_cast(uint32_t, d2 * sc);
        }
    }
}

// Runtime-format 32-weight decode (for mixed gate_code != up_code MoE rows).
__device__ __forceinline__ void decode_sub32_fp16_rt(int code, const uint8_t* rp, int sb, int ib, uint32_t (&hw)[16],
                                                     const uint4* sgrid_xxs_h = nullptr, const uint2* ssign16 = nullptr) {
    if (code == FMT_G_IQ2_XXS) {
        RawSub32<FMT_G_IQ2_XXS> r; prefetch_sub32<FMT_G_IQ2_XXS>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_IQ2_XXS>(r, hw, sgrid_xxs_h, ssign16);
    } else if (code == FMT_G_IQ2_S) {
        RawSub32<FMT_G_IQ2_S> r; prefetch_sub32<FMT_G_IQ2_S>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_IQ2_S>(r, hw);
    } else if (code == FMT_G_Q2_K) {
        RawSub32<FMT_G_Q2_K> r; prefetch_sub32<FMT_G_Q2_K>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_Q2_K>(r, hw);
    } else if (code == FMT_G_Q3_K) {
        RawSub32<FMT_G_Q3_K> r; prefetch_sub32<FMT_G_Q3_K>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_Q3_K>(r, hw);
    } else if (code == FMT_G_Q8_0) {
        RawSub32<FMT_G_Q8_0> r; prefetch_sub32<FMT_G_Q8_0>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_Q8_0>(r, hw);
    } else if (code == FMT_G_BF16) {
        RawSub32<FMT_G_BF16> r; prefetch_sub32<FMT_G_BF16>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_BF16>(r, hw);
    } else if (code == FMT_G_F16) {
        RawSub32<FMT_G_F16> r; prefetch_sub32<FMT_G_F16>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_F16>(r, hw);
    } else if (code == FMT_G_Q4_K) {
        RawSub32<FMT_G_Q4_K> r; prefetch_sub32<FMT_G_Q4_K>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_Q4_K>(r, hw);
    } else if (code == FMT_G_Q6_K) {
        RawSub32<FMT_G_Q6_K> r; prefetch_sub32<FMT_G_Q6_K>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_Q6_K>(r, hw);
    } else if (code == FMT_G_IQ3_XXS) {
        RawSub32<FMT_G_IQ3_XXS> r; prefetch_sub32<FMT_G_IQ3_XXS>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_IQ3_XXS>(r, hw);
    } else if (code == FMT_G_IQ4_XS) {
        RawSub32<FMT_G_IQ4_XS> r; prefetch_sub32<FMT_G_IQ4_XS>(rp, sb, ib, r);
        decode_sub32_fp16<FMT_G_IQ4_XS>(r, hw);
    } else {
        // Fallback for remaining rare formats (Q1_0, Q5_K, IQ2_XS, IQ3_S, IQ4_NL)
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float wf[8];
            gq::decode_8_f32_sw(code, rp, sb, ib * 4 + l, wf);
            hw[4 * l + 0] = pack_f32_h2(wf[0], wf[1]);
            hw[4 * l + 1] = pack_f32_h2(wf[2], wf[3]);
            hw[4 * l + 2] = pack_f32_h2(wf[4], wf[5]);
            hw[4 * l + 3] = pack_f32_h2(wf[6], wf[7]);
        }
    }
}

// =================================================================================================
// 2. Exact Signed INT8 Decode for 32-Weight Sub-Blocks (Bit-Exact Q3_K & Q2_K Folding, IQ2_XXS, IQ2_S, Q8_0)
//    Outputs 8 packed uint32 (32 signed int8_t), per-16-elem scales (s0, s1) & optional mins (m0, m1).
//    For Q3_K: folds -(sc * q) in [-128, +124] bit-exact -> s0 == s1 == -d (1 scale across all 256!).
//    For Q2_K: folds (sc & 15) * q in [0, 45] bit-exact -> s0 == s1 == d, m0/m1 = -dmin * mn_sub!
// =================================================================================================
template <int FMT>
__device__ __forceinline__ void decode_sub32_i8(const RawSub32<FMT>& r, uint32_t (&q8)[8],
                                                float& s0, float& s1, float& m0, float& m1) {
    m0 = 0.0f; m1 = 0.0f;
    if constexpr (FMT == FMT_G_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q8[k] = r.w[k];
        s0 = s1 = gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
    } else if constexpr (FMT == FMT_G_Q3_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[16] & 0xFFFFu));
        const int sc0 = (int)(int8_t)((r.w[16] >> 16) & 0xFFu);
        const int sc1 = (int)(int8_t)((r.w[16] >> 24) & 0xFFu);
        const int ib = (int)r.w[17], qsh = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sc = (k < 4) ? sc0 : sc1;
            const uint32_t qu = ((r.w[k] >> qsh) & 0x03030303u) | (((r.w[8 + k] >> ib) & 0x01010101u) << 2);
            // Bit-exact fold: -(sc * (qu - 4)) in [-128, +124] fits in int8_t with 0 saturation!
            uint32_t out = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int qv = (int)((qu >> (8 * b)) & 7u) - 4;
                const int8_t fv = (int8_t)(-(sc * qv));
                out |= (uint32_t)(uint8_t)fv << (8 * b);
            }
            q8[k] = out;
        }
        s0 = s1 = -d;
    } else if constexpr (FMT == FMT_G_Q2_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
        const float dmin = gq::fp16_f32((uint16_t)(r.w[8] >> 16));
        const uint32_t sc2 = r.w[9] & 0xFFFFu;
        const int sh = 2 * (int)((r.w[9] >> 16) & 3u);
        const uint32_t sc0 = sc2 & 0xFu, sc1 = (sc2 >> 8) & 0xFu;
        m0 = -dmin * (float)((sc2 >> 4) & 0xFu);
        m1 = -dmin * (float)((sc2 >> 12) & 0xFu);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (r.w[k] >> sh) & 0x03030303u;
            q8[k] = q * ((k < 4) ? sc0 : sc1);  // exact in [0..45] per byte, zero cross-byte carry!
        }
        s0 = s1 = d;
    } else if constexpr (FMT == FMT_G_IQ2_XXS) {
        const float db = gq::fp16_f32((uint16_t)(r.w[2] & 0xFFFFu)) * (0.5f + (float)(r.w[1] >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gv = gqtab::iq2xxs_grid[(r.w[0] >> (8 * l)) & 0xFFu];
            const uint32_t sgn = gq::ksigns_even8(r.w[1] >> (7 * l));
            q8[2 * l + 0] = neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
            q8[2 * l + 1] = neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
        }
        s0 = s1 = db;
    } else if constexpr (FMT == FMT_G_IQ2_S) {
        const float d = gq::fp16_f32((uint16_t)(r.w[2] & 0xFFFFu));
        const uint32_t qh = (r.w[2] >> 16) & 0xFFu;
        const uint32_t scb = r.w[2] >> 24;
        s0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        s1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((r.w[0] >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t sgn = (r.w[1] >> (8 * l)) & 0xFFu;
            const uint64_t gv = gqtab::iq2s_grid[idx];
            q8[2 * l + 0] = neg_nz_bytes4((uint32_t)gv, sgn & 0xFu);
            q8[2 * l + 1] = neg_nz_bytes4((uint32_t)(gv >> 32), (sgn >> 4) & 0xFu);
        }
    } else if constexpr (FMT == FMT_G_Q4_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[8] & 0xFFFFu));
        const float dm = gq::fp16_f32((uint16_t)(r.w[8] >> 16));
        const int sh = (r.w[9] & 0x10000u) ? 4 : 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) q8[k] = (r.w[k] >> sh) & 0x0F0F0F0Fu;
        s0 = s1 = d * (float)(r.w[9] & 0xFFu);
        m0 = m1 = -dm * (float)((r.w[9] >> 8) & 0xFFu);
    } else if constexpr (FMT == FMT_G_Q6_K) {
        const float d = gq::fp16_f32((uint16_t)(r.w[16] & 0xFFFFu));
        s0 = d * (float)(int8_t)((r.w[16] >> 16) & 0xFFu);
        s1 = d * (float)(int8_t)((r.w[16] >> 24) & 0xFFu);
        const int qgrp = (int)r.w[17];
        const int ql_sh = (qgrp >= 2) ? 4 : 0, qh_sh = 2 * qgrp;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qu = ((r.w[k] >> ql_sh) & 0x0F0F0F0Fu) | (((r.w[8 + k] >> qh_sh) & 0x03030303u) << 4);
            q8[k] = ((qu | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
    } else if constexpr (FMT == FMT_G_IQ3_XXS) {
        const float db = gq::fp16_f32((uint16_t)(r.w[3] & 0xFFFFu)) * (0.5f + (float)(r.w[2] >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t pair = (r.w[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
            const uint32_t sgn = gq::ksigns_even8(r.w[2] >> (7 * l));
            q8[2 * l + 0] = neg_nz_bytes4(gqtab::iq3xxs_grid[pair & 0xFFu], sgn & 0xFu);
            q8[2 * l + 1] = neg_nz_bytes4(gqtab::iq3xxs_grid[pair >> 8], (sgn >> 4) & 0xFu);
        }
        s0 = s1 = db;
    } else if constexpr (FMT == FMT_G_IQ4_XS) {
        const float dl = gq::fp16_f32((uint16_t)(r.w[4] & 0xFFFFu)) * (float)(int8_t)((r.w[4] >> 16) & 0xFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q8[k]     = iq4nl_lut4(r.w[k] & 0x0F0F0F0Fu);
            q8[4 + k] = iq4nl_lut4((r.w[k] >> 4) & 0x0F0F0F0Fu);
        }
        s0 = s1 = dl;
    }
}

// =================================================================================================
// 3. RDNA4 (gfx1200/gfx1201) Pipelined BM=128 x BN=128 x BK=64 FP16 WMMA Dense GEMM
//    256 threads (4 M-waves x 2 N-waves, 2x4 = 8 WMMA tiles/wave), 2D L2-grouped CTA swizzle (GROUP=8).
//    Exact 32,768 B XOR-swizzled LDS (0 bank conflicts) -> 2 CTAs/CU, 2 barriers per 64-K stage!
//    IQ2_XXS uses 28.8 KiB half-staged sA[128][32] + sB[128][64] + FP16 HG codebook -> STILL 2 CTAs/CU!
// =================================================================================================
template <int FMT>
__global__ void __launch_bounds__(256, 2) k_dense_wmma128_g12(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M,
    int grid_m, int grid_n) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, BK = 64, GROUP = 8;
    constexpr bool USE_HG = (FMT == FMT_G_IQ2_XXS);
    constexpr int A_LD = USE_HG ? 32 : 64;

    __shared__ __align__(16) _Float16 sA[BM][A_LD];          // 16 KiB (8 KiB for IQ2_XXS)
    __shared__ __align__(16) _Float16 sB[BN][BK];            // 16 KiB
    __shared__ __align__(16) uint4 sgrid_h[USE_HG ? 256 : 1]; // 4 KiB for IQ2_XXS
    __shared__ __align__(16) uint2 ssign16[USE_HG ? 16 : 1];  // 128 B for IQ2_XXS

    if constexpr (USE_HG) {
        init_iq2xxs_hg(sgrid_h);
        init_sign16_h2(ssign16);
    }

    // 2D L2-grouped CTA swizzle
    const int pid = (int)blockIdx.x;
    const int tpg = GROUP * grid_n;
    const int gid = pid / tpg;
    const int fm = gid * GROUP;
    const int gm_cnt = (fm + GROUP <= grid_m) ? GROUP : (grid_m - fm);
    const int rem = pid - gid * tpg;
    const int bm = fm + (rem % gm_cnt);
    const int bn = rem / gm_cnt;
    const int m0 = bm * BM, n0 = bn * BN;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;  // 4 M-waves (32 rows) x 2 N-waves (64 cols)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz64 = l16 & 7;
    const int l16_swz32 = (l16 >> 1) & 3;

    const int ur = tid >> 1, uj = tid & 1;  // 128 rows x 2 sub-blocks of 32
    const int ur_swz64 = ur & 7;
    const int ur_swz32 = (ur >> 1) & 3;
    const size_t rb = gguf_row_bytes(FMT, K);
    const bool valid_n = (n0 + ur) < N;
    const uint8_t* wrow = valid_n ? (W + (size_t)(n0 + ur) * rb) : nullptr;
    const bool valid_m = (m0 + ur) < M;
    const uint4* xrow = valid_m ? reinterpret_cast<const uint4*>(X + (size_t)(m0 + ur) * K) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;

    f8_t acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8_zero();

    auto put_w = [&](const RawSub32<FMT>& raw) {
        uint32_t hw[16];
        if (valid_n) {
            decode_sub32_fp16<FMT>(raw, hw, USE_HG ? sgrid_h : nullptr, USE_HG ? ssign16 : nullptr);
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) hw[k] = 0u;
        }
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 0) ^ ur_swz64) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 1) ^ ur_swz64) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 2) ^ ur_swz64) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 3) ^ ur_swz64) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
    };

    const int ns = K >> 6;  // BK = 64 stages
    RawSub32<FMT> w_reg;
    if (valid_n) prefetch_sub32<FMT>(wrow, 0, uj, w_reg);

    if constexpr (USE_HG) {
        // Half-staged sA[128][32] + sB[128][64] + 4 KiB HG LUT -> 28.8 KiB LDS (2 CTAs/CU!)
        hy4_sync_lds();
        uint4 a0 = valid_m ? xrow[2 * uj + 0] : z4;
        uint4 a1 = valid_m ? xrow[2 * uj + 1] : z4;
        put_w(w_reg);
        *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = a0;
        *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = a1;
        if (ns > 1 && valid_n) prefetch_sub32<FMT>(wrow, 1 >> 2, 2 * (1 & 3) + uj, w_reg);

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            const uint4 a2 = valid_m ? xrow[8 * s + 4 + 2 * uj + 0] : z4;
            const uint4 a3 = valid_m ? xrow[8 * s + 4 + 2 * uj + 1] : z4;
            hy4_sync_lds();
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int ka = ((2 * q + hi) ^ l16_swz32) * 8;
                const int kb = ((2 * q + hi) ^ l16_swz64) * 8;
                const h8_t A0 = ld_h8(&sA[ar0][ka]), A1 = ld_h8(&sA[ar1][ka]);
                const h8_t B0 = ld_h8(&sB[br0][kb]), B1 = ld_h8(&sB[br1][kb]);
                const h8_t B2 = ld_h8(&sB[br2][kb]), B3 = ld_h8(&sB[br3][kb]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
            }
            hy4_sync_lds();
            *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = a2;
            *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = a3;
            if (s + 1 < ns) {
                a0 = valid_m ? xrow[8 * (s + 1) + 2 * uj + 0] : z4;
                a1 = valid_m ? xrow[8 * (s + 1) + 2 * uj + 1] : z4;
            }
            hy4_sync_lds();
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int ka = ((2 * q + hi) ^ l16_swz32) * 8;
                const int kb = ((4 + 2 * q + hi) ^ l16_swz64) * 8;
                const h8_t A0 = ld_h8(&sA[ar0][ka]), A1 = ld_h8(&sA[ar1][ka]);
                const h8_t B0 = ld_h8(&sB[br0][kb]), B1 = ld_h8(&sB[br1][kb]);
                const h8_t B2 = ld_h8(&sB[br2][kb]), B3 = ld_h8(&sB[br3][kb]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
            }
            if (s + 1 < ns) {
                hy4_sync_lds();
                put_w(w_reg);
                *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = a0;
                *reinterpret_cast<uint4*>(&sA[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = a1;
                if (s + 2 < ns && valid_n) prefetch_sub32<FMT>(wrow, (s + 2) >> 2, 2 * ((s + 2) & 3) + uj, w_reg);
            }
        }
    } else {
        // Full BK=64 sA[128][64] + sB[128][64] = 32,768 B exact (2 CTAs/CU, ONLY 2 barriers per 64-K stage!)
        const int r0 = tid >> 3, c8 = tid & 7;
        const int store_c8 = (c8 ^ (r0 & 7)) * 8;
        const int gm0 = m0 + r0, gm1 = gm0 + 32, gm2 = gm0 + 64, gm3 = gm0 + 96;
        const bool vm0 = gm0 < M, vm1 = gm1 < M, vm2 = gm2 < M, vm3 = gm3 < M;
        const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;
        const __half* pA1 = X + (vm1 ? (size_t)gm1 * K : 0u) + c8 * 8;
        const __half* pA2 = X + (vm2 ? (size_t)gm2 * K : 0u) + c8 * 8;
        const __half* pA3 = X + (vm3 ? (size_t)gm3 * K : 0u) + c8 * 8;

        uint4 a_reg[4];
        a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0) : z4;
        a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1) : z4;
        a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2) : z4;
        a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3) : z4;

        *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
        *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
        *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
        *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
        put_w(w_reg);
        hy4_sync_lds();

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            const int sn = s + 1;
            const bool has_next = sn < ns;
            if (has_next) {
                const int kn = sn * BK;
                a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : z4;
                a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : z4;
                a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2 + kn) : z4;
                a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3 + kn) : z4;
                if (valid_n) prefetch_sub32<FMT>(wrow, sn >> 2, 2 * (sn & 3) + uj, w_reg);
            }

#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int koff = ((2 * q + hi) ^ l16_swz64) * 8;
                const h8_t A0 = ld_h8(&sA[ar0][koff]), A1 = ld_h8(&sA[ar1][koff]);
                const h8_t B0 = ld_h8(&sB[br0][koff]), B1 = ld_h8(&sB[br1][koff]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                const h8_t B2 = ld_h8(&sB[br2][koff]), B3 = ld_h8(&sB[br3][koff]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (has_next) {
                hy4_sync_lds();
                *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
                *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
                *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
                *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
                put_w(w_reg);
                hy4_sync_lds();
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_base = m0 + 32 * wm + 16 * m + 8 * hi;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = n0 + 64 * wn + 16 * n + l16;
            if (col >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = row_base + r;
                if (row < M) Y[(size_t)row * N + col] = acc[m][n][r];
            }
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

// =================================================================================================
// 4. RDNA4 (gfx1200/gfx1201) Native INT8 WMMA Dense GEMM (382.7 TOPS = 2x FP16 WMMA!)
//    BM=128 x BN=128 x BK=64, 256 threads, <= 24 KiB LDS (2-3 CTAs/CU!).
//    HI=false: 1-term Q8_G32 (maximum 383 TOPS throughput); HI=true: 2-term exact residual (<1e-4 err!).
//    Bit-exact int8 folding for Q3_K (-(sc*q) in [-128..124]), Q2_K ((sc&15)*q in [0..45] + exact min),
//    IQ2_XXS, IQ2_S, and zero-unpack direct Q8_0!
// =================================================================================================
template <int FMT, bool HI>
__global__ void __launch_bounds__(256, 2) k_dense_wmma128_i8_g12(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M,
    int grid_m, int grid_n) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, GROUP = 8;
    constexpr int LD = 72;  // 64 + 8 pad (8-byte aligned, bank-conflict-free)
    constexpr bool HAS_MIN = (FMT == FMT_G_Q2_K || FMT == FMT_G_Q4_K);
    constexpr bool PER16_SC = (FMT == FMT_G_IQ2_S || FMT == FMT_G_Q6_K);
    constexpr bool SINGLE_64_SC = (FMT == FMT_G_Q3_K || FMT == FMT_G_Q2_K);

    __shared__ __align__(16) int8_t sXq[BM][LD];         // 9,216 B
    __shared__ __align__(16) int8_t sWq[BN][LD];         // 9,216 B
    __shared__ __align__(16) float  sXd[BM][2];          // 1,024 B (per-32-elem X scale)
    __shared__ __align__(16) float  sWd[BN][4];          // 2,048 B (per-16-elem W scale)
    __shared__ __align__(16) float  sXsum[HAS_MIN ? BM : 1][HAS_MIN ? 4 : 1]; // 2,048 B
    __shared__ __align__(16) float  sWmin[HAS_MIN ? BN : 1][HAS_MIN ? 4 : 1]; // 2,048 B

    const int pid = (int)blockIdx.x;
    const int tpg = GROUP * grid_n;
    const int gid = pid / tpg;
    const int fm = gid * GROUP;
    const int gm_cnt = (fm + GROUP <= grid_m) ? GROUP : (grid_m - fm);
    const int rem = pid - gid * tpg;
    const int bm = fm + (rem % gm_cnt);
    const int bn = rem / gm_cnt;
    const int m0 = bm * BM, n0 = bn * BN;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1;

    const size_t rb = gguf_row_bytes(FMT, K);
    const bool valid_n = (n0 + ur) < N;
    const bool valid_m = (m0 + ur) < M;
    const uint8_t* wrow = valid_n ? (W + (size_t)(n0 + ur) * rb) : nullptr;
    const __half* xrow = valid_m ? (X + (size_t)(m0 + ur) * K) : nullptr;

    f8_t acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8_zero();

    const int ns = K >> 6;
    RawSub32<FMT> w_cur, w_nxt;
    if (valid_n) prefetch_sub32<FMT>(wrow, 0, uj, w_cur);

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        if (s + 1 < ns && valid_n) prefetch_sub32<FMT>(wrow, (s + 1) >> 2, 2 * ((s + 1) & 3) + uj, w_nxt);

        // 1. Decode 32 weights -> int8 into sWq[ur][uj*32..+31] + per-16 scales
        {
            uint32_t q8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float sc0 = 0.f, sc1 = 0.f, mn0 = 0.f, mn1 = 0.f;
            if (valid_n) decode_sub32_i8<FMT>(w_cur, q8, sc0, sc1, mn0, mn1);
            uint4* dst = reinterpret_cast<uint4*>(&sWq[ur][uj * 32]);
            dst[0] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
            dst[1] = make_uint4(q8[4], q8[5], q8[6], q8[7]);
            sWd[ur][2 * uj + 0] = sc0;
            sWd[ur][2 * uj + 1] = sc1;
            if constexpr (HAS_MIN) {
                sWmin[ur][2 * uj + 0] = mn0;
                sWmin[ur][2 * uj + 1] = mn1;
            }
        }

        // 2. Quantize 32 activation elements -> int8 into sXq[ur][uj*32..+31] (+ optional residual q1)
        // Keeps X in compact half2 (16 VGPRs instead of 32 fp32 VGPRs) to prevent any VGPR spills!
        uint32_t q1w[HI ? 8 : 1];
        float d1 = 0.f;
        {
            uint4 x4[4];
            float amax = 0.f;
            float sum0 = 0.f, sum1 = 0.f;
            if (valid_m) {
                const uint4* xp = reinterpret_cast<const uint4*>(xrow + s * 64 + uj * 32);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    x4[k] = xp[k];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    h2_unpack(x4[k].x, f0, f1); h2_unpack(x4[k].y, f2, f3);
                    h2_unpack(x4[k].z, f4, f5); h2_unpack(x4[k].w, f6, f7);
                    amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                                             fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)))));
                    if constexpr (HAS_MIN) {
                        const float ps = (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
                        if (k < 2) sum0 += ps; else sum1 += ps;
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) x4[k] = make_uint4(0u, 0u, 0u, 0u);
            }
            const float d0 = amax * (1.0f / 127.0f);
            const float inv0 = amax > 0.f ? (127.0f / amax) : 0.f;
            uint32_t q0w[8];
            float amax1 = 0.f;
            auto pack4 = [](float a, float b, float c, float d, float inv) -> uint32_t {
                int v0 = max(-127, min(127, __float2int_rn(a * inv)));
                int v1 = max(-127, min(127, __float2int_rn(b * inv)));
                int v2 = max(-127, min(127, __float2int_rn(c * inv)));
                int v3 = max(-127, min(127, __float2int_rn(d * inv)));
                return (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                       ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
            };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float f0, f1, f2, f3, f4, f5, f6, f7;
                h2_unpack(x4[k].x, f0, f1); h2_unpack(x4[k].y, f2, f3);
                h2_unpack(x4[k].z, f4, f5); h2_unpack(x4[k].w, f6, f7);
                const uint32_t p0 = pack4(f0, f1, f2, f3, inv0);
                const uint32_t p1 = pack4(f4, f5, f6, f7, inv0);
                q0w[2 * k + 0] = p0;
                q0w[2 * k + 1] = p1;
                if constexpr (HI) {
                    const float r0 = f0 - d0 * (float)(int8_t)(p0 & 0xFFu);
                    const float r1 = f1 - d0 * (float)(int8_t)((p0 >> 8) & 0xFFu);
                    const float r2 = f2 - d0 * (float)(int8_t)((p0 >> 16) & 0xFFu);
                    const float r3 = f3 - d0 * (float)(int8_t)((p0 >> 24) & 0xFFu);
                    const float r4 = f4 - d0 * (float)(int8_t)(p1 & 0xFFu);
                    const float r5 = f5 - d0 * (float)(int8_t)((p1 >> 8) & 0xFFu);
                    const float r6 = f6 - d0 * (float)(int8_t)((p1 >> 16) & 0xFFu);
                    const float r7 = f7 - d0 * (float)(int8_t)((p1 >> 24) & 0xFFu);
                    amax1 = fmaxf(amax1, fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                                               fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7)))));
                    x4[k] = make_uint4(h2_pack(r0, r1), h2_pack(r2, r3), h2_pack(r4, r5), h2_pack(r6, r7));
                }
            }
            uint4* xdst = reinterpret_cast<uint4*>(&sXq[ur][uj * 32]);
            xdst[0] = make_uint4(q0w[0], q0w[1], q0w[2], q0w[3]);
            xdst[1] = make_uint4(q0w[4], q0w[5], q0w[6], q0w[7]);
            sXd[ur][uj] = d0;
            if constexpr (HAS_MIN) {
                sXsum[ur][2 * uj + 0] = sum0;
                sXsum[ur][2 * uj + 1] = sum1;
            }
            if constexpr (HI) {
                d1 = amax1 * (1.0f / 127.0f);
                const float inv1 = amax1 > 0.f ? (127.0f / amax1) : 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float r0, r1, r2, r3, r4, r5, r6, r7;
                    h2_unpack(x4[k].x, r0, r1); h2_unpack(x4[k].y, r2, r3);
                    h2_unpack(x4[k].z, r4, r5); h2_unpack(x4[k].w, r6, r7);
                    q1w[2 * k + 0] = pack4(r0, r1, r2, r3, inv1);
                    q1w[2 * k + 1] = pack4(r4, r5, r6, r7, inv1);
                }
            }
        }
        hy4_sync_lds();

        // Single-body pass loop (pass=0: primary Q8, pass=1 when HI: exact residual Q8) — 1x codegen, 0 VGPR spills!
        const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;
#pragma unroll 1
        for (int pass = 0; pass < (HI ? 2 : 1); ++pass) {
            if constexpr (HI) {
                if (pass == 1) {
                    hy4_sync_lds();
                    uint4* xdst = reinterpret_cast<uint4*>(&sXq[ur][uj * 32]);
                    xdst[0] = make_uint4(q1w[0], q1w[1], q1w[2], q1w[3]);
                    xdst[1] = make_uint4(q1w[4], q1w[5], q1w[6], q1w[7]);
                    sXd[ur][uj] = d1;
                    hy4_sync_lds();
                }
            }
            if constexpr (PER16_SC) {
                // 4 sub-blocks of K=16, 1 M-tile at a time -> only 32 i32 VGPRs live instead of 64!
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    const int koff = q * 16 + hi * 8;
                    const i2_t B0 = ld_i2(&sWq[br0][koff]), B1 = ld_i2(&sWq[br1][koff]);
                    const i2_t B2 = ld_i2(&sWq[br2][koff]), B3 = ld_i2(&sWq[br3][koff]);
                    const float ws0 = sWd[br0][q], ws1 = sWd[br1][q], ws2 = sWd[br2][q], ws3 = sWd[br3][q];
                    const int sg = q >> 1;
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const i2_t Am = ld_i2(&sXq[32 * wm + 16 * m + l16][koff]);
                        const i8_t c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B0, i8_zero(), false);
                        const i8_t c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B1, i8_zero(), false);
                        const i8_t c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B2, i8_zero(), false);
                        const i8_t c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B3, i8_zero(), false);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xm = sXd[32 * wm + 16 * m + 8 * hi + r][sg];
                            acc[m][0][r] = fmaf((float)c0[r], xm * ws0, acc[m][0][r]);
                            acc[m][1][r] = fmaf((float)c1[r], xm * ws1, acc[m][1][r]);
                            acc[m][2][r] = fmaf((float)c2[r], xm * ws2, acc[m][2][r]);
                            acc[m][3][r] = fmaf((float)c3[r], xm * ws3, acc[m][3][r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                // 2 sub-blocks of K=32, 1 M-tile at a time -> 32 i32 VGPRs live instead of 64!
                (void)SINGLE_64_SC;
#pragma unroll 1
                for (int sg = 0; sg < 2; ++sg) {
                    const float ws0 = sWd[br0][2 * sg], ws1 = sWd[br1][2 * sg], ws2 = sWd[br2][2 * sg], ws3 = sWd[br3][2 * sg];
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        i8_t ic0 = i8_zero(), ic1 = i8_zero(), ic2 = i8_zero(), ic3 = i8_zero();
                        const int arm = 32 * wm + 16 * m + l16;
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int koff = sg * 32 + sub * 16 + hi * 8;
                            const i2_t Am = ld_i2(&sXq[arm][koff]);
                            const i2_t B0 = ld_i2(&sWq[br0][koff]), B1 = ld_i2(&sWq[br1][koff]);
                            const i2_t B2 = ld_i2(&sWq[br2][koff]), B3 = ld_i2(&sWq[br3][koff]);
                            ic0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B0, ic0, false);
                            ic1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B1, ic1, false);
                            ic2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B2, ic2, false);
                            ic3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, Am, true, B3, ic3, false);
                        }
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float xm = sXd[32 * wm + 16 * m + 8 * hi + r][sg];
                            acc[m][0][r] = fmaf((float)ic0[r], xm * ws0, acc[m][0][r]);
                            acc[m][1][r] = fmaf((float)ic1[r], xm * ws1, acc[m][1][r]);
                            acc[m][2][r] = fmaf((float)ic2[r], xm * ws2, acc[m][2][r]);
                            acc[m][3][r] = fmaf((float)ic3[r], xm * ws3, acc[m][3][r]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }

        // Exact FP32 min correction for Q2_K / Q4_K (computed once per stage, independent of HI term)
        if constexpr (HAS_MIN) {
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const float wm0 = sWmin[br0][q], wm1 = sWmin[br1][q], wm2 = sWmin[br2][q], wm3 = sWmin[br3][q];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs0 = sXsum[32 * wm + 8 * hi + r][q];
                    const float xs1 = sXsum[32 * wm + 16 + 8 * hi + r][q];
                    acc[0][0][r] = fmaf(xs0, wm0, acc[0][0][r]);
                    acc[0][1][r] = fmaf(xs0, wm1, acc[0][1][r]);
                    acc[0][2][r] = fmaf(xs0, wm2, acc[0][2][r]);
                    acc[0][3][r] = fmaf(xs0, wm3, acc[0][3][r]);
                    acc[1][0][r] = fmaf(xs1, wm0, acc[1][0][r]);
                    acc[1][1][r] = fmaf(xs1, wm1, acc[1][1][r]);
                    acc[1][2][r] = fmaf(xs1, wm2, acc[1][2][r]);
                    acc[1][3][r] = fmaf(xs1, wm3, acc[1][3][r]);
                }
            }
        }

        if (s + 1 < ns) {
            hy4_sync_lds();
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_base = m0 + 32 * wm + 16 * m + 8 * hi;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = n0 + 64 * wn + 16 * n + l16;
            if (col >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = row_base + r;
                if (row < M) Y[(size_t)row * N + col] = acc[m][n][r];
            }
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

// =================================================================================================
// 5. RDNA3 (gfx110x, GROUP=8) & RDNA3.5 Strix Halo UMA (gfx115x, GROUP=4) Separate Pipelined
//    BM=128 x BN=128 x BK=64 FP16 WMMA Dense GEMM (XOR-swizzled 32,768 B LDS -> 2 CTAs/CU!)
// =================================================================================================
template <int FMT, int GROUP_M>
__device__ __forceinline__ void dense_wmma128_g11_body(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M,
    int grid_m, int grid_n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) _Float16 sA[BM][BK];  // 16,384 B XOR-swizzled
    __shared__ __align__(16) _Float16 sB[BN][BK];  // 16,384 B XOR-swizzled (32,768 B exact -> 2 WGs/CU!)

    const int pid = (int)blockIdx.x;
    const int tpg = GROUP_M * grid_n;
    const int gid = pid / tpg;
    const int fm = gid * GROUP_M;
    const int gm_cnt = (fm + GROUP_M <= grid_m) ? GROUP_M : (grid_m - fm);
    const int rem = pid - gid * tpg;
    const int bm = fm + (rem % gm_cnt);
    const int bn = rem / gm_cnt;
    const int m0 = bm * BM, n0 = bn * BN;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;

    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int r0 = tid >> 3, c8 = tid & 7;
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;

    const size_t rb = gguf_row_bytes(FMT, K);
    const bool valid_n = (n0 + ur) < N;
    const uint8_t* wrow = valid_n ? (W + (size_t)(n0 + ur) * rb) : nullptr;
    const int gm0 = m0 + r0, gm1 = gm0 + 32, gm2 = gm0 + 64, gm3 = gm0 + 96;
    const bool vm0 = gm0 < M, vm1 = gm1 < M, vm2 = gm2 < M, vm3 = gm3 < M;
    const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;
    const __half* pA1 = X + (vm1 ? (size_t)gm1 * K : 0u) + c8 * 8;
    const __half* pA2 = X + (vm2 ? (size_t)gm2 * K : 0u) + c8 * 8;
    const __half* pA3 = X + (vm3 ? (size_t)gm3 * K : 0u) + c8 * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto ld_h16_swz = [&](const _Float16 (&buf)[128][64], int row, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(&buf[row][((2 * q + 0) ^ l16_swz) * 8]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&buf[row][((2 * q + 1) ^ l16_swz) * 8]);
        return pack_h16(u0, u1);
    };

    auto put_w = [&](const RawSub32<FMT>& raw) {
        uint32_t hw[16];
        if (valid_n) decode_sub32_fp16<FMT>(raw, hw);
        else {
#pragma unroll
            for (int k = 0; k < 16; ++k) hw[k] = 0u;
        }
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 0) ^ ur_swz) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 1) ^ ur_swz) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 2) ^ ur_swz) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
        *reinterpret_cast<uint4*>(&sB[ur][((c0 + 3) ^ ur_swz) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
    };

    f8_t acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8_zero();

    const int ns = K >> 6;
    uint4 a_reg[4];
    RawSub32<FMT> w_reg;
    a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0) : z4;
    a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1) : z4;
    a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2) : z4;
    a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3) : z4;
    if (valid_n) prefetch_sub32<FMT>(wrow, 0, uj, w_reg);

    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
    put_w(w_reg);
    __syncthreads();

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < ns;
        if (has_next) {
            const int kn = sn * BK;
            a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : z4;
            a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : z4;
            a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2 + kn) : z4;
            a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3 + kn) : z4;
            if (valid_n) prefetch_sub32<FMT>(wrow, sn >> 2, 2 * (sn & 3) + uj, w_reg);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const h16_t A0 = ld_h16_swz(sA, ar0, q), A1 = ld_h16_swz(sA, ar1, q);
            {
                const h16_t B0 = ld_h16_swz(sB, br0, q);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, acc[1][0]);
            }
            {
                const h16_t B1 = ld_h16_swz(sB, br1, q);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, acc[1][1]);
            }
            {
                const h16_t B2 = ld_h16_swz(sB, br2, q);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B2, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B2, acc[1][2]);
            }
            {
                const h16_t B3 = ld_h16_swz(sB, br3, q);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B3, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B3, acc[1][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
            put_w(w_reg);
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rbase = m0 + 32 * wm + 16 * m;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = n0 + 64 * wn + 16 * n + l16;
            if (col >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = rbase + 2 * r + hi;
                if (row < M) Y[(size_t)row * N + col] = acc[m][n][r];
            }
        }
    }
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

template <int FMT>
__global__ void __launch_bounds__(256, 2) k_dense_wmma128_g11_rdna3(
    const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    dense_wmma128_g11_body<FMT, 8>(W, N, K, X, Y, M, grid_m, grid_n);
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

template <int FMT>
__global__ void __launch_bounds__(256, 2) k_dense_wmma128_g11_rdna35(
    const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    dense_wmma128_g11_body<FMT, 4>(W, N, K, X, Y, M, grid_m, grid_n);
#else
    (void)W; (void)N; (void)K; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

// =================================================================================================
// 6. RDNA2 (gfx103x, ZERO WMMA!) BM=64 x BN=64 x BK=32 v_dot4_i32_i8 (sdot4) Q8_1 Tiled Dense GEMM
//    52.8 TOPS INT8 on RX 6700 XT (2x FP16 fdot2!), 9.5 KiB LDS -> high CU occupancy!
// =================================================================================================
template <int FMT>
__global__ void __launch_bounds__(256) k_dense_sdot4_rdna2(
    const uint8_t* __restrict__ W, int N, int K,
    const __half* __restrict__ X, float* __restrict__ Y, int M) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr bool HAS_MIN = (FMT == FMT_G_Q2_K || FMT == FMT_G_Q4_K);
    constexpr bool PER16_SC = (FMT == FMT_G_IQ2_S || FMT == FMT_G_Q6_K);
    __shared__ __align__(16) uint32_t sXq[BM][9];   // 64 x 32 int8 (8 u32 + 1 pad = 2,304 B)
    __shared__ __align__(16) uint32_t sWq[BN][9];   // 64 x 32 int8 (2,304 B)
    __shared__ float sXd[BM];                       // 256 B
    __shared__ float sWd[BN][2];                    // 512 B
    __shared__ float sXsum[HAS_MIN ? BM : 1][HAS_MIN ? 2 : 1];
    __shared__ float sWmin[HAS_MIN ? BN : 1][HAS_MIN ? 2 : 1];

    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
    const int ty = tid >> 4, tx = tid & 15;  // 16 x 16 threads -> 4 x 4 output tile per thread
    const size_t rb = gguf_row_bytes(FMT, K);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    const int r_id = tid & 63;  // 0..63
    const int grp  = tid >> 6;  // 0: load/quant X[0..63], 1: decode W[0..63], 2..3: assist

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (grp == 0) {
            const int gm = m0 + r_id;
            float xf[32];
            float amax = 0.f, sm0 = 0.f, sm1 = 0.f;
            if (gm < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)gm * K + k0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 v = xp[k];
                    h2_unpack(v.x, xf[8 * k + 0], xf[8 * k + 1]);
                    h2_unpack(v.y, xf[8 * k + 2], xf[8 * k + 3]);
                    h2_unpack(v.z, xf[8 * k + 4], xf[8 * k + 5]);
                    h2_unpack(v.w, xf[8 * k + 6], xf[8 * k + 7]);
                }
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    amax = fmaxf(amax, fabsf(xf[i]));
                    if constexpr (HAS_MIN) { if (i < 16) sm0 += xf[i]; else sm1 += xf[i]; }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) xf[i] = 0.f;
            }
            const float d0 = amax * (1.0f / 127.0f);
            const float inv0 = amax > 0.f ? (127.0f / amax) : 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int v0 = max(-127, min(127, __float2int_rn(xf[4 * k + 0] * inv0)));
                int v1 = max(-127, min(127, __float2int_rn(xf[4 * k + 1] * inv0)));
                int v2 = max(-127, min(127, __float2int_rn(xf[4 * k + 2] * inv0)));
                int v3 = max(-127, min(127, __float2int_rn(xf[4 * k + 3] * inv0)));
                sXq[r_id][k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                               ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
            }
            sXd[r_id] = d0;
            if constexpr (HAS_MIN) { sXsum[r_id][0] = sm0; sXsum[r_id][1] = sm1; }
        } else if (grp == 1) {
            const int gn = n0 + r_id;
            uint32_t q8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float sc0 = 0.f, sc1 = 0.f, mn0 = 0.f, mn1 = 0.f;
            if (gn < N) {
                RawSub32<FMT> raw;
                prefetch_sub32<FMT>(W + (size_t)gn * rb, k0 >> 8, (k0 & 255) >> 5, raw);
                decode_sub32_i8<FMT>(raw, q8, sc0, sc1, mn0, mn1);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) sWq[r_id][k] = q8[k];
            sWd[r_id][0] = sc0; sWd[r_id][1] = sc1;
            if constexpr (HAS_MIN) { sWmin[r_id][0] = mn0; sWmin[r_id][1] = mn1; }
        }
        __syncthreads();

        int s0[4][4] = {}, s1[4][4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = (int)sXq[ty * 4 + i][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = (int)sWq[tx + 16 * j][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s0[i][j] = sdot4_i32(a[i], b[j], s0[i][j]);
        }
#pragma unroll
        for (int k = 4; k < 8; ++k) {
            int a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = (int)sXq[ty * 4 + i][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = (int)sWq[tx + 16 * j][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (PER16_SC) s1[i][j] = sdot4_i32(a[i], b[j], s1[i][j]);
                    else s0[i][j] = sdot4_i32(a[i], b[j], s0[i][j]);
                }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xd = sXd[ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nj = tx + 16 * j;
                if constexpr (PER16_SC) {
                    acc[i][j] = fmaf((float)s0[i][j], xd * sWd[nj][0], acc[i][j]);
                    acc[i][j] = fmaf((float)s1[i][j], xd * sWd[nj][1], acc[i][j]);
                } else {
                    acc[i][j] = fmaf((float)s0[i][j], xd * sWd[nj][0], acc[i][j]);
                }
                if constexpr (HAS_MIN) {
                    acc[i][j] = fmaf(sXsum[ty * 4 + i][0], sWmin[nj][0], acc[i][j]);
                    acc[i][j] = fmaf(sXsum[ty * 4 + i][1], sWmin[nj][1], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx + 16 * j;
            if (gn < N) Y[(size_t)gm * N + gn] = acc[i][j];
        }
    }
}

// =================================================================================================
// 7. Pipelined BM=128 x BN=128 x BK=64 Grouped MoE Prefill (RDNA4 gfx12, RDNA3 gfx110x, RDNA3.5 gfx115x)
//    - IS_GU=true:  BN=128 = 64 interleaved (gate, up) pairs (even rows = gate, odd rows = up -> supports gate_code != up_code!)
//                   Single sW[128][64] buffer + half-staged sX[128][32] + s_row[128] + 4 KiB IQ2_XXS HG LUT <= 29.3 KiB -> 2 CTAs/CU!
//                   Fused Hy4.1 Clamped SwiGLU directly from WMMA registers (0 LDS round-trip!).
//    - IS_GU=false: BN=128 = 128 output cols, weighted by topk_w[pid], exact coalesced FP32 output!
//    Consumes k_moe_route compact worklists (wl_e, wl_ty, wcnt_p) + ExpertDev[512] with ZERO layout change.
// =================================================================================================
template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma128_g12(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0);
    if (m0 >= n) return;
    const int nrows = min(BM, n - m0);

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw    = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code   = up_raw ? up_raw : gate_code;
    const int dn_code   = (int)ex_raw[(size_t)e * 16 + 13];

    const size_t gate_rb = gguf_row_bytes(gate_code, MOE_D);
    const size_t up_rb   = gguf_row_bytes(up_code, MOE_D);
    const size_t dn_rb   = gguf_row_bytes(dn_code, MOE_D);

    // 16 KiB sW + 8 KiB sX + 512 B s_row + 4 KiB sgrid_h + 128 B ssign = 29,312 B < 32 KiB -> 2 CTAs/CU!
    __shared__ __align__(16) _Float16 sW[BN][BK];
    __shared__ __align__(16) _Float16 sX[BM][32];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;  // 4 W-row waves (32 W-rows) x 2 token waves (64 tokens)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz64 = l16 & 7;
    const int l16_swz32 = (l16 >> 1) & 3;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz64 = ur & 7;
    const int ur_swz32 = (ur >> 1) & 3;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) {
        init_iq2xxs_hg(sgrid_h);
        init_sign16_h2(ssign16);
    }
    if (tid < BM) {
        const int ml = m0 + min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    hy4_sync_lds();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[ur] * MOE_D + 16 * uj);

    const bool on = 64 * wn < nrows;
    const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16;

    f8_t acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = f8_zero();

    auto put_wt64 = [&](int s) {
        uint32_t hw[16];
        decode_sub32_fp16_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, hw,
                             any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz64) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz64) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz64) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz64) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
    };

    auto run_half = [&](int half_idx) {
        if (!on) return;
        if (n_nt == 4) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kw = ((4 * half_idx + 2 * q + hi) ^ l16_swz64) * 8;
                const int kx = ((2 * q + hi) ^ l16_swz32) * 8;
                const h8_t A0 = ld_h8(&sW[ar0][kw]), A1 = ld_h8(&sW[ar1][kw]);
                const h8_t B0 = ld_h8(&sX[br0 +  0][kx]), B1 = ld_h8(&sX[br0 + 16][kx]);
                const h8_t B2 = ld_h8(&sX[br0 + 32][kx]), B3 = ld_h8(&sX[br0 + 48][kx]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kw = ((4 * half_idx + 2 * q + hi) ^ l16_swz64) * 8;
                const int kx = ((2 * q + hi) ^ l16_swz32) * 8;
                const h8_t A0 = ld_h8(&sW[ar0][kw]), A1 = ld_h8(&sW[ar1][kw]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt >= n_nt) continue;
                    const h8_t B = ld_h8(&sX[br0 + 16 * nt][kx]);
                    acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B, acc[0][nt]);
                    acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B, acc[1][nt]);
                }
            }
        }
    };

    constexpr int NS = MOE_D / BK;  // 24 stages
    uint4 b0 = xsrc[0], b1 = xsrc[1];
    put_wt64(0);
    *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b0;
    *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b1;

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const uint4 b2 = xsrc[8 * s + 4], b3 = xsrc[8 * s + 5];
        hy4_sync_lds();
        run_half(0);
        hy4_sync_lds();
        *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b2;
        *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b3;
        if (s + 1 < NS) {
            b0 = xsrc[8 * (s + 1) + 0];
            b1 = xsrc[8 * (s + 1) + 1];
        }
        hy4_sync_lds();
        run_half(1);
        if (s + 1 < NS) {
            hy4_sync_lds();
            put_wt64(s + 1);
            *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b0;
            *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b1;
        }
    }

    // Epilogue: A is W[128] (rows), B is X[128] (cols), so acc[mt][nt][r] is (w_row = 32*wm + 16*mt + 8*hi + r, tok = 64*wn + 16*nt + l16)!
    if (on) {
        if constexpr (IS_GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int r = 64 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = base + m0 + r;
                        uint32_t pk0, pk1;
                        pk0 = pack_f32_h2(swiglu_hy4(acc[mt][nt][0], acc[mt][nt][1]),
                                          swiglu_hy4(acc[mt][nt][2], acc[mt][nt][3]));
                        pk1 = pack_f32_h2(swiglu_hy4(acc[mt][nt][4], acc[mt][nt][5]),
                                          swiglu_hy4(acc[mt][nt][6], acc[mt][nt][7]));
                        *reinterpret_cast<uint2*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = make_uint2(pk0, pk1);
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int r = 64 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = pairs[base + m0 + r];
                        const float wt = topk_w[pid];
                        const int col = fb * 128 + 32 * wm + 16 * mt + 8 * hi;
                        float4* d4 = reinterpret_cast<float4*>(y_out + (size_t)pid * MOE_D + col);
                        d4[0] = make_float4(acc[mt][nt][0] * wt, acc[mt][nt][1] * wt, acc[mt][nt][2] * wt, acc[mt][nt][3] * wt);
                        d4[1] = make_float4(acc[mt][nt][4] * wt, acc[mt][nt][5] * wt, acc[mt][nt][6] * wt, acc[mt][nt][7] * wt);
                    }
                }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// RDNA3 (gfx110x) & RDNA3.5 Strix Halo UMA (gfx115x) Pipelined BM=128 x BN=128 x BK=64 Grouped MoE Prefill.
// Separate per-arch kernels (RDNA3 != RDNA3.5) with zero-skip empty 16-token columns & 2-CTA/CU 29 KiB LDS!
template <bool IS_GU>
__device__ __forceinline__ void moe_wmma128_g11_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 128, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0);
    if (m0 >= n) return;
    const int nrows = min(BM, n - m0);

    uint64_t body_off;
    uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw    = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code   = up_raw ? up_raw : gate_code;
    const int dn_code   = (int)ex_raw[(size_t)e * 16 + 13];
    const size_t gate_rb = gguf_row_bytes(gate_code, MOE_D);
    const size_t up_rb   = gguf_row_bytes(up_code, MOE_D);
    const size_t dn_rb   = gguf_row_bytes(dn_code, MOE_D);

    __shared__ __align__(16) _Float16 sW[BN][BK];
    __shared__ __align__(16) _Float16 sX[BM][32];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz64 = l16 & 7;
    const int l16_swz32 = (l16 >> 1) & 3;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz64 = ur & 7;
    const int ur_swz32 = (ur >> 1) & 3;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) {
        init_iq2xxs_hg(sgrid_h);
        init_sign16_h2(ssign16);
    }
    if (tid < BM) {
        const int ml = m0 + min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    __syncthreads();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[ur] * MOE_D + 16 * uj);

    const bool on = 64 * wn < nrows;
    const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16;

    f8_t acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = f8_zero();

    auto put_wt64 = [&](int s) {
        uint32_t hw[16];
        decode_sub32_fp16_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, hw,
                             any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz64) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz64) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz64) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz64) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
    };

    auto ld_w16 = [&](int row, int half_idx, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(&sW[row][((4 * half_idx + 2 * q + 0) ^ l16_swz64) * 8]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&sW[row][((4 * half_idx + 2 * q + 1) ^ l16_swz64) * 8]);
        return pack_h16(u0, u1);
    };
    auto ld_x16 = [&](int row, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(&sX[row][((2 * q + 0) ^ l16_swz32) * 8]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&sX[row][((2 * q + 1) ^ l16_swz32) * 8]);
        return pack_h16(u0, u1);
    };

    auto run_half = [&](int half_idx) {
        if (!on) return;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const h16_t A0 = ld_w16(ar0, half_idx, q), A1 = ld_w16(ar1, half_idx, q);
            if (n_nt == 4) {
                const h16_t B0 = ld_x16(br0 +  0, q), B1 = ld_x16(br0 + 16, q);
                const h16_t B2 = ld_x16(br0 + 32, q), B3 = ld_x16(br0 + 48, q);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, acc[1][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B2, acc[0][2]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B2, acc[1][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B3, acc[0][3]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B3, acc[1][3]);
            } else {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt >= n_nt) continue;
                    const h16_t B = ld_x16(br0 + 16 * nt, q);
                    acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B, acc[0][nt]);
                    acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B, acc[1][nt]);
                }
            }
        }
    };

    constexpr int NS = MOE_D / BK;
    uint4 b0 = xsrc[0], b1 = xsrc[1];
    put_wt64(0);
    *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b0;
    *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b1;

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const uint4 b2 = xsrc[8 * s + 4], b3 = xsrc[8 * s + 5];
        __syncthreads();
        run_half(0);
        __syncthreads();
        *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b2;
        *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b3;
        if (s + 1 < NS) {
            b0 = xsrc[8 * (s + 1) + 0];
            b1 = xsrc[8 * (s + 1) + 1];
        }
        __syncthreads();
        run_half(1);
        if (s + 1 < NS) {
            __syncthreads();
            put_wt64(s + 1);
            *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 0) ^ ur_swz32) * 8]) = b0;
            *reinterpret_cast<uint4*>(&sX[ur][((2 * uj + 1) ^ ur_swz32) * 8]) = b1;
        }
    }

    // gfx11 WMMA output: row = 32*wm + 16*mt + 2*i + hi (hi=0 is GATE, hi=1 is UP!), col = tok = 64*wn + 16*nt + l16.
    if (on) {
        if constexpr (IS_GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float hv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gt = acc[mt][nt][i];
                        const float up = __int_as_float(__builtin_amdgcn_permlanex16(
                            __float_as_int(gt), __float_as_int(gt), 0x76543210u, 0xfedcba98u, false, false));
                        hv[i] = swiglu_hy4(gt, up);
                    }
                    const int r = 64 * wn + 16 * nt + l16;
                    if (hi == 0 && r < nrows) {
                        const int pid = base + m0 + r;
                        uint32_t hw[4] = {
                            pack_f32_h2(hv[0], hv[1]), pack_f32_h2(hv[2], hv[3]),
                            pack_f32_h2(hv[4], hv[5]), pack_f32_h2(hv[6], hv[7])
                        };
                        *reinterpret_cast<uint4*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 16 * wm + 8 * mt) =
                            make_uint4(hw[0], hw[1], hw[2], hw[3]);
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int r = 64 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = pairs[base + m0 + r];
                        const float wt = topk_w[pid];
                        float* dst = y_out + (size_t)pid * MOE_D + fb * 128 + 32 * wm + 16 * mt + hi;
#pragma unroll
                        for (int i = 0; i < 8; ++i) dst[2 * i] = acc[mt][nt][i] * wt;
                    }
                }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma128_g11_rdna3(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    moe_wmma128_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma128_g11_rdna35(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    moe_wmma128_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// =================================================================================================
// 8. RDNA2 (gfx103x, ZERO WMMA!) BM=64 x BN=64 x BK=32 v_dot4_i32_i8 Grouped MoE Prefill
// =================================================================================================
template <bool IS_GU>
__global__ void __launch_bounds__(256) k_moe_sdot4_rdna2(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    const int m0 = (wl_ty ? wl_ty[wi] * 128 : 0) + (int)blockIdx.z * 64;
    if (m0 >= n) return;
    const int n0 = (int)blockIdx.x * 64;

    uint64_t body_off; uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw    = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code   = up_raw ? up_raw : gate_code;
    const int dn_code   = (int)ex_raw[(size_t)e * 16 + 13];
    const int code0     = IS_GU ? gate_code : dn_code;
    const size_t rb0    = gguf_row_bytes(code0, MOE_D);
    const size_t rb1    = IS_GU ? gguf_row_bytes(up_code, MOE_D) : 0u;
    const uint8_t* W0   = sec4 + body_off + (IS_GU ? 0u : (size_t)dn_off);
    const uint8_t* W1   = IS_GU ? (W0 + (size_t)MOE_D * rb0) : nullptr;

    __shared__ __align__(16) uint32_t sXq[64][9];
    __shared__ __align__(16) uint32_t sWq0[64][9];
    __shared__ __align__(16) uint32_t sWq1[IS_GU ? 64 : 1][IS_GU ? 9 : 1];
    __shared__ float sXd[64], sXsum[64][2];
    __shared__ float sWd0[64][2], sWmin0[64][2];
    __shared__ float sWd1[IS_GU ? 64 : 1][2], sWmin1[IS_GU ? 64 : 1][2];
    __shared__ int s_row[64];

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int r_id = tid & 63, grp = tid >> 6;
    if (tid < 64) {
        const int ml = m0 + tid;
        s_row[tid] = (ml < n) ? (IS_GU ? (pairs[base + ml] >> 4) : (base + ml)) : -1;
    }
    __syncthreads();

    auto decode_rt_i8 = [](int code, const uint8_t* rp, int sb, int ib, uint32_t (&q8)[8],
                           float& sc0, float& sc1, float& mn0, float& mn1) {
        if (code == FMT_G_IQ2_XXS)      { RawSub32<FMT_G_IQ2_XXS> r; prefetch_sub32<FMT_G_IQ2_XXS>(rp, sb, ib, r); decode_sub32_i8<FMT_G_IQ2_XXS>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_IQ2_S)   { RawSub32<FMT_G_IQ2_S> r;   prefetch_sub32<FMT_G_IQ2_S>(rp, sb, ib, r);   decode_sub32_i8<FMT_G_IQ2_S>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_Q2_K)    { RawSub32<FMT_G_Q2_K> r;    prefetch_sub32<FMT_G_Q2_K>(rp, sb, ib, r);    decode_sub32_i8<FMT_G_Q2_K>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_Q3_K)    { RawSub32<FMT_G_Q3_K> r;    prefetch_sub32<FMT_G_Q3_K>(rp, sb, ib, r);    decode_sub32_i8<FMT_G_Q3_K>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_Q8_0)    { RawSub32<FMT_G_Q8_0> r;    prefetch_sub32<FMT_G_Q8_0>(rp, sb, ib, r);    decode_sub32_i8<FMT_G_Q8_0>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_Q4_K)    { RawSub32<FMT_G_Q4_K> r;    prefetch_sub32<FMT_G_Q4_K>(rp, sb, ib, r);    decode_sub32_i8<FMT_G_Q4_K>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_Q6_K)    { RawSub32<FMT_G_Q6_K> r;    prefetch_sub32<FMT_G_Q6_K>(rp, sb, ib, r);    decode_sub32_i8<FMT_G_Q6_K>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_IQ3_XXS) { RawSub32<FMT_G_IQ3_XXS> r; prefetch_sub32<FMT_G_IQ3_XXS>(rp, sb, ib, r); decode_sub32_i8<FMT_G_IQ3_XXS>(r, q8, sc0, sc1, mn0, mn1); }
        else if (code == FMT_G_IQ4_XS)  { RawSub32<FMT_G_IQ4_XS> r;  prefetch_sub32<FMT_G_IQ4_XS>(rp, sb, ib, r);  decode_sub32_i8<FMT_G_IQ4_XS>(r, q8, sc0, sc1, mn0, mn1); }
        else {
            float wf[32], am = 0.f;
            for (int l = 0; l < 4; ++l) {
                float tmp[8];
                gq::decode_8_f32_sw(code, rp, sb, ib * 4 + l, tmp);
                for (int u = 0; u < 8; ++u) { wf[l * 8 + u] = tmp[u]; am = fmaxf(am, fabsf(tmp[u])); }
            }
            const float d = am * (1.0f / 127.0f), inv = am > 0.f ? (127.0f / am) : 0.f;
            for (int k = 0; k < 8; ++k) {
                int v0 = max(-127, min(127, __float2int_rn(wf[4 * k + 0] * inv)));
                int v1 = max(-127, min(127, __float2int_rn(wf[4 * k + 1] * inv)));
                int v2 = max(-127, min(127, __float2int_rn(wf[4 * k + 2] * inv)));
                int v3 = max(-127, min(127, __float2int_rn(wf[4 * k + 3] * inv)));
                q8[k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                        ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
            }
            sc0 = sc1 = d; mn0 = mn1 = 0.f;
        }
    };

    float ag[4][4], au[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { ag[i][j] = 0.f; au[i][j] = 0.f; }

    for (int k0 = 0; k0 < MOE_D; k0 += 32) {
        if (grp == 0) {
            float xf[32], amax = 0.f, sm0 = 0.f, sm1 = 0.f;
            const int sr = s_row[r_id];
            if (sr >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)sr * MOE_D + k0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 v = xp[k];
                    h2_unpack(v.x, xf[8 * k + 0], xf[8 * k + 1]);
                    h2_unpack(v.y, xf[8 * k + 2], xf[8 * k + 3]);
                    h2_unpack(v.z, xf[8 * k + 4], xf[8 * k + 5]);
                    h2_unpack(v.w, xf[8 * k + 6], xf[8 * k + 7]);
                }
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    amax = fmaxf(amax, fabsf(xf[i]));
                    if (i < 16) sm0 += xf[i]; else sm1 += xf[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) xf[i] = 0.f;
            }
            const float d0 = amax * (1.0f / 127.0f), inv0 = amax > 0.f ? (127.0f / amax) : 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int v0 = max(-127, min(127, __float2int_rn(xf[4 * k + 0] * inv0)));
                int v1 = max(-127, min(127, __float2int_rn(xf[4 * k + 1] * inv0)));
                int v2 = max(-127, min(127, __float2int_rn(xf[4 * k + 2] * inv0)));
                int v3 = max(-127, min(127, __float2int_rn(xf[4 * k + 3] * inv0)));
                sXq[r_id][k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                               ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
            }
            sXd[r_id] = d0; sXsum[r_id][0] = sm0; sXsum[r_id][1] = sm1;
        } else if (grp == 1) {
            uint32_t q8[8]; float sc0, sc1, mn0, mn1;
            decode_rt_i8(code0, W0 + (size_t)(n0 + r_id) * rb0, k0 >> 8, (k0 & 255) >> 5, q8, sc0, sc1, mn0, mn1);
#pragma unroll
            for (int k = 0; k < 8; ++k) sWq0[r_id][k] = q8[k];
            sWd0[r_id][0] = sc0; sWd0[r_id][1] = sc1; sWmin0[r_id][0] = mn0; sWmin0[r_id][1] = mn1;
        } else if (IS_GU && grp == 2) {
            uint32_t q8[8]; float sc0, sc1, mn0, mn1;
            decode_rt_i8(up_code, W1 + (size_t)(n0 + r_id) * rb1, k0 >> 8, (k0 & 255) >> 5, q8, sc0, sc1, mn0, mn1);
#pragma unroll
            for (int k = 0; k < 8; ++k) sWq1[r_id][k] = q8[k];
            sWd1[r_id][0] = sc0; sWd1[r_id][1] = sc1; sWmin1[r_id][0] = mn0; sWmin1[r_id][1] = mn1;
        }
        __syncthreads();

        int sg0[4][4] = {}, sg1[4][4] = {};
        int su0[4][4] = {}, su1[4][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int a[4], b0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = (int)sXq[ty * 4 + i][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b0[j] = (int)sWq0[tx + 16 * j][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (k < 4) sg0[i][j] = sdot4_i32(a[i], b0[j], sg0[i][j]);
                    else       sg1[i][j] = sdot4_i32(a[i], b0[j], sg1[i][j]);
                }
            if constexpr (IS_GU) {
                int b1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) b1[j] = (int)sWq1[tx + 16 * j][k];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (k < 4) su0[i][j] = sdot4_i32(a[i], b1[j], su0[i][j]);
                        else       su1[i][j] = sdot4_i32(a[i], b1[j], su1[i][j]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xd = sXd[ty * 4 + i];
            const float xs0 = sXsum[ty * 4 + i][0], xs1 = sXsum[ty * 4 + i][1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nj = tx + 16 * j;
                ag[i][j] = fmaf((float)sg0[i][j], xd * sWd0[nj][0], ag[i][j]);
                ag[i][j] = fmaf((float)sg1[i][j], xd * sWd0[nj][1], ag[i][j]);
                ag[i][j] = fmaf(xs0, sWmin0[nj][0], fmaf(xs1, sWmin0[nj][1], ag[i][j]));
                if constexpr (IS_GU) {
                    au[i][j] = fmaf((float)su0[i][j], xd * sWd1[nj][0], au[i][j]);
                    au[i][j] = fmaf((float)su1[i][j], xd * sWd1[nj][1], au[i][j]);
                    au[i][j] = fmaf(xs0, sWmin1[nj][0], fmaf(xs1, sWmin1[nj][1], au[i][j]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ml = m0 + ty * 4 + i;
        if (ml >= n) continue;
        const int pid = IS_GU ? (base + ml) : pairs[base + ml];
        const float wt = IS_GU ? 1.0f : topk_w[pid];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + tx + 16 * j;
            if constexpr (IS_GU) h2_out[(size_t)pid * MOE_D + col] = __float2half(swiglu_hy4(ag[i][j], au[i][j]));
            else y_out[(size_t)pid * MOE_D + col] = ag[i][j] * wt;
        }
    }
}

// =================================================================================================
// 9. Host Dispatchers (Strict Per-Arch Separation: RDNA4 != RDNA3 != RDNA3.5 != RDNA2)
// =================================================================================================

inline bool fmt_supports_wmma128(int fmt) {
    return fmt == FMT_G_IQ2_XXS || fmt == FMT_G_IQ2_S || fmt == FMT_G_Q2_K || fmt == FMT_G_Q3_K ||
           fmt == FMT_G_Q8_0 || fmt == FMT_G_BF16 || fmt == FMT_G_F16 ||
           fmt == FMT_G_Q4_K || fmt == FMT_G_Q6_K || fmt == FMT_G_IQ3_XXS || fmt == FMT_G_IQ4_XS;
}

inline bool fmt_supports_i8_wmma128(int fmt) {
    return fmt == FMT_G_IQ2_XXS || fmt == FMT_G_IQ2_S || fmt == FMT_G_Q2_K || fmt == FMT_G_Q3_K ||
           fmt == FMT_G_Q8_0 || fmt == FMT_G_Q4_K || fmt == FMT_G_Q6_K || fmt == FMT_G_IQ3_XXS || fmt == FMT_G_IQ4_XS;
}

// Dense GEMM launcher: int8_mode = 0 (FP16 WMMA), 1 (1-term 383 TOPS INT8 WMMA on RDNA4), 2 (2-term exact INT8 WMMA on RDNA4).
template <int FMT>
inline bool launch_dense_wmma128_t(hipStream_t s, const void* W, int N, int K, const __half* X, float* Y, int M, int int8_mode = 0) {
    if ((K & 63) != 0 || K < 64) return false;
    if constexpr (FMT != FMT_G_Q8_0 && FMT != FMT_G_BF16 && FMT != FMT_G_F16) {
        if ((K & 255) != 0) return false;
    }
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const unsigned blocks = (unsigned)(grid_m * grid_n);
    auto& st = hip_v2_stats();

    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        if constexpr (FMT != FMT_G_BF16 && FMT != FMT_G_F16) {
            if (int8_mode == 1) {
                st.wmma128_dense_int8.fetch_add(1, std::memory_order_relaxed);
                hipLaunchKernelGGL((k_dense_wmma128_i8_g12<FMT, false>), dim3(blocks), dim3(256), 0, s,
                                   (const uint8_t*)W, N, K, X, Y, M, grid_m, grid_n);
                return true;
            }
            if (int8_mode == 2) {
                st.wmma128_dense_int8.fetch_add(1, std::memory_order_relaxed);
                hipLaunchKernelGGL((k_dense_wmma128_i8_g12<FMT, true>), dim3(blocks), dim3(256), 0, s,
                                   (const uint8_t*)W, N, K, X, Y, M, grid_m, grid_n);
                return true;
            }
        }
        st.wmma128_dense_fp16.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_dense_wmma128_g12<FMT>), dim3(blocks), dim3(256), 0, s,
                           (const uint8_t*)W, N, K, X, Y, M, grid_m, grid_n);
        return true;
    }
    if (arch == gq::HipArch::Rdna3 && allow_wmma) {
        st.wmma128_dense_fp16.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_dense_wmma128_g11_rdna3<FMT>), dim3(blocks), dim3(256), 0, s,
                           (const uint8_t*)W, N, K, X, Y, M, grid_m, grid_n);
        return true;
    }
    if (arch == gq::HipArch::Rdna35 && allow_wmma) {
        st.wmma128_dense_fp16.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_dense_wmma128_g11_rdna35<FMT>), dim3(blocks), dim3(256), 0, s,
                           (const uint8_t*)W, N, K, X, Y, M, grid_m, grid_n);
        return true;
    }
    if (arch == gq::HipArch::Rdna2) {
        if constexpr (FMT != FMT_G_BF16 && FMT != FMT_G_F16) {
            st.rdna2_sdot4_prefill.fetch_add(1, std::memory_order_relaxed);
            dim3 g((N + 63) / 64, (M + 63) / 64);
            hipLaunchKernelGGL((k_dense_sdot4_rdna2<FMT>), g, dim3(256), 0, s, (const uint8_t*)W, N, K, X, Y, M);
            return true;
        }
    }
    return false;
}

inline bool linear_wmma128_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M, int int8_mode = 0) {
    switch (fmt) {
        case FMT_G_IQ2_XXS: return launch_dense_wmma128_t<FMT_G_IQ2_XXS>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_IQ2_S:   return launch_dense_wmma128_t<FMT_G_IQ2_S>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_Q2_K:    return launch_dense_wmma128_t<FMT_G_Q2_K>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_Q3_K:    return launch_dense_wmma128_t<FMT_G_Q3_K>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_Q8_0:    return launch_dense_wmma128_t<FMT_G_Q8_0>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_BF16:    return launch_dense_wmma128_t<FMT_G_BF16>(s, W, N, K, X, Y, M, 0);
        case FMT_G_F16:     return launch_dense_wmma128_t<FMT_G_F16>(s, W, N, K, X, Y, M, 0);
        case FMT_G_Q4_K:    return launch_dense_wmma128_t<FMT_G_Q4_K>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_Q6_K:    return launch_dense_wmma128_t<FMT_G_Q6_K>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_IQ3_XXS: return launch_dense_wmma128_t<FMT_G_IQ3_XXS>(s, W, N, K, X, Y, M, int8_mode);
        case FMT_G_IQ4_XS:  return launch_dense_wmma128_t<FMT_G_IQ4_XS>(s, W, N, K, X, Y, M, int8_mode);
        default: return false;
    }
}

// Grouped MoE Prefill BM=128xBN=128xBK=64 launcher for wl128 (or wl64) buckets (strictly separated per arch).
inline bool moe_pf_wmma128_bucket(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const float* topk_w,
    const int* cnt, const int* off, const int* pairs,
    const int* wl_e, const int* wl_ty, const int* wcnt_p, int gy,
    __half* h2, float* y) {
    if (gy <= 0) return true;
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    auto& st = hip_v2_stats();
    const dim3 g_gu(MOE_D / 64, gy);   // 24 feature blocks x 64 features (128 interleaved gate+up rows)
    const dim3 g_dn(MOE_D / 128, gy);  // 12 column blocks x 128 cols

    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma128_g12<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma128_g12<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna3 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna35 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna2) {
        st.rdna2_sdot4_prefill.fetch_add(2, std::memory_order_relaxed);
        const int gz = wl_ty ? 2 : 1;  // wl128 has 128 tokens -> 2 x BM=64; wl64 has <=64 tokens -> 1 x BM=64
        const dim3 g2(MOE_D / 64, gy, gz);
        hipLaunchKernelGGL((k_moe_sdot4_rdna2<true>),  g2, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_sdot4_rdna2<false>), g2, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        return true;
    }
    return false;
}

#endif  // !HY4_CUDA

}  // namespace wmma128
}  // namespace hipv2
}  // namespace hy4
