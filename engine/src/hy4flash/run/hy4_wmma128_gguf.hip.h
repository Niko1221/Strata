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
#include <type_traits>

namespace hy4 {
namespace hipv2 {

// Shared Rule-2 zero-env telemetry counters across all 4 HIP v2 kernel rewrite headers.
struct HipV2Stats {
    std::atomic<uint64_t> wmma128_dense_fp16{0};
    std::atomic<uint64_t> wmma128_dense_f16_predeq{0};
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
    std::atomic<uint64_t> dfly_prob_dev_chain{0};
    std::atomic<uint64_t> gpu_sample_topk{0};
    std::atomic<uint64_t> hip_graph_replays{0};
    std::atomic<uint64_t> async_promo_swaps{0};
    std::atomic<uint64_t> vc_reclaims{0};
    std::atomic<uint64_t> hyb_doorbell_steps{0};
    std::atomic<uint64_t> hyb_doorbell_rings{0};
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

// Zero-scratch runtime-format 32-weight FP16 decode into 4 scalar uint4s (priv = 0 B across all 11 formats!).
template <int FMT>
__device__ __forceinline__ void decode_sub32_to_u4_t(
    const uint8_t* __restrict__ rp, int sb, int ib,
    uint4& w0, uint4& w1, uint4& w2, uint4& w3,
    const uint4* sgrid_xxs_h = nullptr, const uint2* ssign16 = nullptr) {
    RawSub32<FMT> raw;
    prefetch_sub32<FMT>(rp, sb, ib, raw);
    uint32_t hw[16];
    decode_sub32_fp16<FMT>(raw, hw, sgrid_xxs_h, ssign16);
    w0 = make_uint4(hw[0],  hw[1],  hw[2],  hw[3]);
    w1 = make_uint4(hw[4],  hw[5],  hw[6],  hw[7]);
    w2 = make_uint4(hw[8],  hw[9],  hw[10], hw[11]);
    w3 = make_uint4(hw[12], hw[13], hw[14], hw[15]);
}

__device__ __forceinline__ void decode_sub32_fp16_u4_rt(
    int code, const uint8_t* __restrict__ rp, int sb, int ib,
    uint4& w0, uint4& w1, uint4& w2, uint4& w3,
    const uint4* sgrid_xxs_h = nullptr, const uint2* ssign16 = nullptr) {
    if (code == FMT_G_IQ2_XXS)      decode_sub32_to_u4_t<FMT_G_IQ2_XXS>(rp, sb, ib, w0, w1, w2, w3, sgrid_xxs_h, ssign16);
    else if (code == FMT_G_Q3_K)    decode_sub32_to_u4_t<FMT_G_Q3_K>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_IQ2_S)   decode_sub32_to_u4_t<FMT_G_IQ2_S>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_Q2_K)    decode_sub32_to_u4_t<FMT_G_Q2_K>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_Q8_0)    decode_sub32_to_u4_t<FMT_G_Q8_0>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_Q4_K)    decode_sub32_to_u4_t<FMT_G_Q4_K>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_Q6_K)    decode_sub32_to_u4_t<FMT_G_Q6_K>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_IQ3_XXS) decode_sub32_to_u4_t<FMT_G_IQ3_XXS>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_IQ4_XS)  decode_sub32_to_u4_t<FMT_G_IQ4_XS>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_BF16)    decode_sub32_to_u4_t<FMT_G_BF16>(rp, sb, ib, w0, w1, w2, w3);
    else if (code == FMT_G_F16)     decode_sub32_to_u4_t<FMT_G_F16>(rp, sb, ib, w0, w1, w2, w3);
    else {
        float wf[8];
        gq::decode_8_f32_sw(code, rp, sb, ib * 4 + 0, wf);
        w0 = make_uint4(pack_f32_h2(wf[0], wf[1]), pack_f32_h2(wf[2], wf[3]), pack_f32_h2(wf[4], wf[5]), pack_f32_h2(wf[6], wf[7]));
        gq::decode_8_f32_sw(code, rp, sb, ib * 4 + 1, wf);
        w1 = make_uint4(pack_f32_h2(wf[0], wf[1]), pack_f32_h2(wf[2], wf[3]), pack_f32_h2(wf[4], wf[5]), pack_f32_h2(wf[6], wf[7]));
        gq::decode_8_f32_sw(code, rp, sb, ib * 4 + 2, wf);
        w2 = make_uint4(pack_f32_h2(wf[0], wf[1]), pack_f32_h2(wf[2], wf[3]), pack_f32_h2(wf[4], wf[5]), pack_f32_h2(wf[6], wf[7]));
        gq::decode_8_f32_sw(code, rp, sb, ib * 4 + 3, wf);
        w3 = make_uint4(pack_f32_h2(wf[0], wf[1]), pack_f32_h2(wf[2], wf[3]), pack_f32_h2(wf[4], wf[5]), pack_f32_h2(wf[6], wf[7]));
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
        // Full BK=64 sA[128][64] + sB[128][64] = 32,768 B exact (2 CTAs/CU, ONLY 2 barriers per 64-K stage, ZERO scratch!)
        const int r0 = tid >> 3, c8 = tid & 7;
        const int store_c8 = (c8 ^ (r0 & 7)) * 8;
        const int gm0 = m0 + r0;
        const bool vm0 = gm0 < M, vm1 = (gm0 + 32) < M, vm2 = (gm0 + 64) < M, vm3 = (gm0 + 96) < M;
        const size_t K32 = (size_t)K * 32u;
        const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;

        uint4 a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0)           : make_uint4(0u, 0u, 0u, 0u);
        uint4 a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + K32)     : make_uint4(0u, 0u, 0u, 0u);
        uint4 a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
        uint4 a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);

        *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
        *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
        *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
        *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
        put_w(w_reg);
        hy4_sync_lds();

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            const int sn = s + 1;
            const bool has_next = sn < ns;
            if (has_next) {
                const int kn = sn * BK;
                a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
                a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + kn + K32)     : make_uint4(0u, 0u, 0u, 0u);
                a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + kn + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
                a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + kn + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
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
                *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
                *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
                *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
                *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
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
    const int gm0 = m0 + r0;
    const bool vm0 = gm0 < M, vm1 = (gm0 + 32) < M, vm2 = (gm0 + 64) < M, vm3 = (gm0 + 96) < M;
    const size_t K32 = (size_t)K * 32u;
    const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;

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
    RawSub32<FMT> w_reg;
    uint4 a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0)           : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + K32)     : make_uint4(0u, 0u, 0u, 0u);
    uint4 a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
    if (valid_n) prefetch_sub32<FMT>(wrow, 0, uj, w_reg);

    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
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
            a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
            a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + kn + K32)     : make_uint4(0u, 0u, 0u, 0u);
            a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + kn + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
            a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + kn + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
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
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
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
// 5A. Wave 6A: Exact Pre-Dequantized FP16 Dense GEMM (0.0000 Extra KLD, 2x Less X Traffic vs BN=64!)
//     Decompresses W[N][K] -> W16[N][K] ONCE per layer into dead F1/F2 scratch (0 extra VRAM!),
//     then executes pure BM=128 x BN=128 x BK=64 XOR-swizzled FP16 WMMA (32,768 B LDS = 2 CTAs/CU,
//     32 back-to-back WMMAs/stage, 0 inline bit-unpack, 0 preq8_quant, 0 VGPR spills!).
//     Applies to ALL 13 dense projections + Engram (including blk.0, q_a, mlp0) with bit-exact FP16!
// =================================================================================================
template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_w_f16(
    const uint8_t* __restrict__ W, __half* __restrict__ W16, int N, int K, int ldW) {
    constexpr bool USE_HG = (FMT == FMT_G_IQ2_XXS);
    __shared__ __align__(16) uint4 sgrid_h[USE_HG ? 256 : 1];
    __shared__ __align__(16) uint2 ssign16[USE_HG ? 16 : 1];
    if constexpr (USE_HG) {
        init_iq2xxs_hg(sgrid_h);
        init_sign16_h2(ssign16);
        __syncthreads();
    }
    const int nsub = K >> 5;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= N * nsub) return;
    const int n = idx / nsub;
    const int sub = idx - n * nsub;
    const size_t rb = gguf_row_bytes(FMT, K);
    RawSub32<FMT> raw;
    prefetch_sub32<FMT>(W + (size_t)n * rb, sub >> 3, sub & 7, raw);
    uint32_t hw[16];
    decode_sub32_fp16<FMT>(raw, hw, USE_HG ? sgrid_h : nullptr, USE_HG ? ssign16 : nullptr);
    uint4* dst = reinterpret_cast<uint4*>(W16 + (size_t)n * ldW + (size_t)sub * 32);
    dst[0] = make_uint4(hw[0],  hw[1],  hw[2],  hw[3]);
    dst[1] = make_uint4(hw[4],  hw[5],  hw[6],  hw[7]);
    dst[2] = make_uint4(hw[8],  hw[9],  hw[10], hw[11]);
    dst[3] = make_uint4(hw[12], hw[13], hw[14], hw[15]);
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_g12(
    const __half* __restrict__ W16, int N, int K, int ldW,
    const __half* __restrict__ X, float* __restrict__ Y, int M,
    int grid_m, int grid_n, int group_sz) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) _Float16 sA[BM][BK];  // 16,384 B XOR-swizzled
    __shared__ __align__(16) _Float16 sB[BN][BK];  // 16,384 B XOR-swizzled (32,768 B exact -> 2 CTAs/CU!)

    const int pid = (int)blockIdx.x;
    int bm, bn;
    if (group_sz >= 0) {
        const int G = group_sz > 0 ? group_sz : 8;
        const int tpg = G * grid_n;
        const int gid = pid / tpg;
        const int fm = gid * G;
        const int gm_cnt = (fm + G <= grid_m) ? G : (grid_m - fm);
        const int rem = pid - gid * tpg;
        bm = fm + (rem % gm_cnt);
        bn = rem / gm_cnt;
    } else {
        const int G = -group_sz;
        const int tpg = G * grid_m;
        const int gid = pid / tpg;
        const int fn = gid * G;
        const int gn_cnt = (fn + G <= grid_n) ? G : (grid_n - fn);
        const int rem = pid - gid * tpg;
        bn = fn + (rem % gn_cnt);
        bm = rem / gn_cnt;
    }
    const int m0 = bm * BM, n0 = bn * BN;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;

    const int r0 = tid >> 3, c8 = tid & 7;
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;
    const size_t K32 = (size_t)K * 32u;
    const size_t W32 = (size_t)ldW * 32u;

    const int gm0 = m0 + r0;
    const bool vm0 = gm0 < M, vm1 = (gm0 + 32) < M, vm2 = (gm0 + 64) < M, vm3 = (gm0 + 96) < M;
    const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;

    const int gn0 = n0 + r0;
    const bool vn0 = gn0 < N, vn1 = (gn0 + 32) < N, vn2 = (gn0 + 64) < N, vn3 = (gn0 + 96) < N;
    const __half* pB0 = W16 + (vn0 ? (size_t)gn0 * ldW : 0u) + c8 * 8;

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;

    // All scalar registers (ZERO C arrays -> priv = 0 B, ZERO scratch_store/load ops!)
    f8_t c00 = f8_zero(), c01 = f8_zero(), c02 = f8_zero(), c03 = f8_zero();
    f8_t c10 = f8_zero(), c11 = f8_zero(), c12 = f8_zero(), c13 = f8_zero();

    uint4 a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0)           : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + K32)     : make_uint4(0u, 0u, 0u, 0u);
    uint4 a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b0 = vn0 ? *reinterpret_cast<const uint4*>(pB0)           : make_uint4(0u, 0u, 0u, 0u);
    uint4 b1 = vn1 ? *reinterpret_cast<const uint4*>(pB0 + W32)     : make_uint4(0u, 0u, 0u, 0u);
    uint4 b2 = vn2 ? *reinterpret_cast<const uint4*>(pB0 + 2 * W32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b3 = vn3 ? *reinterpret_cast<const uint4*>(pB0 + 3 * W32) : make_uint4(0u, 0u, 0u, 0u);

    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
    *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
    *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
    *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b2;
    *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b3;
    hy4_sync_lds();

    const int ns = K >> 6;
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < ns;
        if (has_next) {
            const int kn = sn * BK;
            a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
            a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + kn + K32)     : make_uint4(0u, 0u, 0u, 0u);
            a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + kn + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
            a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + kn + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
            b0 = vn0 ? *reinterpret_cast<const uint4*>(pB0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
            b1 = vn1 ? *reinterpret_cast<const uint4*>(pB0 + kn + W32)     : make_uint4(0u, 0u, 0u, 0u);
            b2 = vn2 ? *reinterpret_cast<const uint4*>(pB0 + kn + 2 * W32) : make_uint4(0u, 0u, 0u, 0u);
            b3 = vn3 ? *reinterpret_cast<const uint4*>(pB0 + kn + 3 * W32) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            const h8_t A0 = ld_h8(&sA[ar0][koff]), A1 = ld_h8(&sA[ar1][koff]);
            const h8_t B0 = ld_h8(&sB[br0][koff]), B1 = ld_h8(&sB[br1][koff]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, c11);
            const h8_t B2 = ld_h8(&sB[br2][koff]), B3 = ld_h8(&sB[br3][koff]);
            c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, c02);
            c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, c03);
            c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, c12);
            c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, c13);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_next) {
            hy4_sync_lds();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
            *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
            *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
            *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b2;
            *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b3;
            hy4_sync_lds();
        }
    }

    auto st_tile = [&](int m_idx, int n_idx, const f8_t& v) {
        const int col = n0 + 64 * wn + 16 * n_idx + l16;
        if (col >= N) return;
        const int row_base = m0 + 32 * wm + 16 * m_idx + 8 * hi;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = row_base + r;
            if (row < M) Y[(size_t)row * N + col] = v[r];
        }
    };
    st_tile(0, 0, c00); st_tile(0, 1, c01); st_tile(0, 2, c02); st_tile(0, 3, c03);
    st_tile(1, 0, c10); st_tile(1, 1, c11); st_tile(1, 2, c12); st_tile(1, 3, c13);
#else
    (void)W16; (void)N; (void)K; (void)ldW; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n; (void)group_sz;
#endif
}

__device__ __forceinline__ void gemm_f16_g11_body(
    const __half* __restrict__ W16, int N, int K, int ldW,
    const __half* __restrict__ X, float* __restrict__ Y, int M,
    int grid_m, int grid_n, int group_sz) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) _Float16 sA[BM][BK];  // 16,384 B XOR-swizzled
    __shared__ __align__(16) _Float16 sB[BN][BK];  // 16,384 B XOR-swizzled (32,768 B exact -> 2 WGs/CU!)

    const int pid = (int)blockIdx.x;
    int bm, bn;
    if (group_sz >= 0) {
        const int G = group_sz > 0 ? group_sz : 4;
        const int tpg = G * grid_n;
        const int gid = pid / tpg;
        const int fm = gid * G;
        const int gm_cnt = (fm + G <= grid_m) ? G : (grid_m - fm);
        const int rem = pid - gid * tpg;
        bm = fm + (rem % gm_cnt);
        bn = rem / gm_cnt;
    } else {
        const int G = -group_sz;
        const int tpg = G * grid_m;
        const int gid = pid / tpg;
        const int fn = gid * G;
        const int gn_cnt = (fn + G <= grid_n) ? G : (grid_n - fn);
        const int rem = pid - gid * tpg;
        bn = fn + (rem % gn_cnt);
        bm = rem / gn_cnt;
    }
    const int m0 = bm * BM, n0 = bn * BN;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int r0 = tid >> 3, c8 = tid & 7;
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;
    const size_t K32 = (size_t)K * 32u;
    const size_t W32 = (size_t)ldW * 32u;

    const int gm0 = m0 + r0;
    const bool vm0 = gm0 < M, vm1 = (gm0 + 32) < M, vm2 = (gm0 + 64) < M, vm3 = (gm0 + 96) < M;
    const __half* pA0 = X + (vm0 ? (size_t)gm0 * K : 0u) + c8 * 8;

    const int gn0 = n0 + r0;
    const bool vn0 = gn0 < N, vn1 = (gn0 + 32) < N, vn2 = (gn0 + 64) < N, vn3 = (gn0 + 96) < N;
    const __half* pB0 = W16 + (vn0 ? (size_t)gn0 * ldW : 0u) + c8 * 8;

    auto ld_h16_swz = [&](const _Float16 (&buf)[128][64], int row, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(&buf[row][((2 * q + 0) ^ l16_swz) * 8]);
        const uint4 u1 = *reinterpret_cast<const uint4*>(&buf[row][((2 * q + 1) ^ l16_swz) * 8]);
        return pack_h16(u0, u1);
    };

    f8_t c00 = f8_zero(), c01 = f8_zero(), c02 = f8_zero(), c03 = f8_zero();
    f8_t c10 = f8_zero(), c11 = f8_zero(), c12 = f8_zero(), c13 = f8_zero();

    uint4 a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0)           : make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + K32)     : make_uint4(0u, 0u, 0u, 0u);
    uint4 a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b0 = vn0 ? *reinterpret_cast<const uint4*>(pB0)           : make_uint4(0u, 0u, 0u, 0u);
    uint4 b1 = vn1 ? *reinterpret_cast<const uint4*>(pB0 + W32)     : make_uint4(0u, 0u, 0u, 0u);
    uint4 b2 = vn2 ? *reinterpret_cast<const uint4*>(pB0 + 2 * W32) : make_uint4(0u, 0u, 0u, 0u);
    uint4 b3 = vn3 ? *reinterpret_cast<const uint4*>(pB0 + 3 * W32) : make_uint4(0u, 0u, 0u, 0u);

    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
    *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
    *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
    *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b2;
    *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b3;
    __syncthreads();

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;
    const int ns = K >> 6;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < ns;
        if (has_next) {
            const int kn = sn * BK;
            a0 = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
            a1 = vm1 ? *reinterpret_cast<const uint4*>(pA0 + kn + K32)     : make_uint4(0u, 0u, 0u, 0u);
            a2 = vm2 ? *reinterpret_cast<const uint4*>(pA0 + kn + 2 * K32) : make_uint4(0u, 0u, 0u, 0u);
            a3 = vm3 ? *reinterpret_cast<const uint4*>(pA0 + kn + 3 * K32) : make_uint4(0u, 0u, 0u, 0u);
            b0 = vn0 ? *reinterpret_cast<const uint4*>(pB0 + kn)           : make_uint4(0u, 0u, 0u, 0u);
            b1 = vn1 ? *reinterpret_cast<const uint4*>(pB0 + kn + W32)     : make_uint4(0u, 0u, 0u, 0u);
            b2 = vn2 ? *reinterpret_cast<const uint4*>(pB0 + kn + 2 * W32) : make_uint4(0u, 0u, 0u, 0u);
            b3 = vn3 ? *reinterpret_cast<const uint4*>(pB0 + kn + 3 * W32) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const h16_t A0 = ld_h16_swz(sA, ar0, q), A1 = ld_h16_swz(sA, ar1, q);
            {
                const h16_t B0 = ld_h16_swz(sB, br0, q);
                c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, c00);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, c10);
            }
            {
                const h16_t B1 = ld_h16_swz(sB, br1, q);
                c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, c01);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, c11);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16_t B2 = ld_h16_swz(sB, br2, q);
                c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B2, c02);
                c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B2, c12);
            }
            {
                const h16_t B3 = ld_h16_swz(sB, br3, q);
                c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B3, c03);
                c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B3, c13);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
            *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
            *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
            *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b2;
            *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b3;
            __syncthreads();
        }
    }

    auto st_tile = [&](int m_idx, int n_idx, const f8_t& v) {
        const int col = n0 + 64 * wn + 16 * n_idx + l16;
        if (col >= N) return;
        const int rbase = m0 + 32 * wm + 16 * m_idx;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = rbase + 2 * r + hi;
            if (row < M) Y[(size_t)row * N + col] = v[r];
        }
    };
    st_tile(0, 0, c00); st_tile(0, 1, c01); st_tile(0, 2, c02); st_tile(0, 3, c03);
    st_tile(1, 0, c10); st_tile(1, 1, c11); st_tile(1, 2, c12); st_tile(1, 3, c13);
#else
    (void)W16; (void)N; (void)K; (void)ldW; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n; (void)group_sz;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_g11_rdna3(
    const __half* __restrict__ W16, int N, int K, int ldW, const __half* __restrict__ X, float* __restrict__ Y, int M, int grid_m, int grid_n, int group_sz) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    gemm_f16_g11_body(W16, N, K, ldW, X, Y, M, grid_m, grid_n, group_sz);
#else
    (void)W16; (void)N; (void)K; (void)ldW; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n; (void)group_sz;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_f16_g11_rdna35(
    const __half* __restrict__ W16, int N, int K, int ldW, const __half* __restrict__ X, float* __restrict__ Y, int M, int grid_m, int grid_n, int group_sz) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    gemm_f16_g11_body(W16, N, K, ldW, X, Y, M, grid_m, grid_n, group_sz);
#else
    (void)W16; (void)N; (void)K; (void)ldW; (void)X; (void)Y; (void)M; (void)grid_m; (void)grid_n; (void)group_sz;
#endif
}

// =================================================================================================
// 5B. Wave 5A (Opt-In): Pre-Quantized Q8_G128 Activation + Pre-Dequantized Q8_G128 Weights
//     + Pure BM=128 x BN=64 x BK=128 INT8 WMMA Dense GEMM (ZERO HAS_MIN, ZERO inline unpack!)
//     RDNA4 (gfx120x: 383 TOPS, GROUP=8), RDNA3 (gfx110x: 206 TOPS, GROUP=8), RDNA3.5 (gfx115x: 119 TOPS, GROUP=4)
//     32 consecutive INT8 WMMAs per 128-K stage before ONE dequant FMA (<6% VALU overhead),
//     24.75 KiB XOR-swizzled LDS (2 CTAs/CU, 0 bank conflicts), 64 VGPR acc+ic (0 spills!).
// =================================================================================================
__global__ void __launch_bounds__(256) k_quant_x_q8_g128(
    const __half* __restrict__ X, int8_t* __restrict__ Xq, float* __restrict__ Xd,
    int M, int K) {
    const int m = (int)blockIdx.y;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int g = (int)blockIdx.x * 8 + (tid >> 5);  // 32 threads (1 wave) per 128-elem group -> 8 groups/CTA
    const int ng = K >> 7;
    if (g >= ng) return;
    const int lane = tid & 31;  // 4 elements per lane
    const size_t base = (size_t)m * K + (size_t)g * 128 + (size_t)lane * 4;
    const uint2 u = *reinterpret_cast<const uint2*>(X + base);
    float f0, f1, f2, f3;
    h2_unpack(u.x, f0, f1);
    h2_unpack(u.y, f2, f3);
    float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    am = fmaxf(am, __shfl_xor(am, 1));
    am = fmaxf(am, __shfl_xor(am, 2));
    am = fmaxf(am, __shfl_xor(am, 4));
    am = fmaxf(am, __shfl_xor(am, 8));
    am = fmaxf(am, __shfl_xor(am, 16));
    const float d = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int v0 = max(-127, min(127, __float2int_rn(f0 * inv)));
    const int v1 = max(-127, min(127, __float2int_rn(f1 * inv)));
    const int v2 = max(-127, min(127, __float2int_rn(f2 * inv)));
    const int v3 = max(-127, min(127, __float2int_rn(f3 * inv)));
    const uint32_t pk = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                        ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
    *reinterpret_cast<uint32_t*>(Xq + base) = pk;
    if (lane == 0) Xd[(size_t)m * ng + g] = d;
}

template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_w_i8_g128(
    const uint8_t* __restrict__ W, int8_t* __restrict__ Wq, float* __restrict__ Wd,
    int N, int K) {
    const int tid = (int)threadIdx.x;
    const int ng = K >> 7;
    const int gid = (int)blockIdx.x * 64 + (tid >> 2);  // 4 threads per 128-elem group (32 weights/thread)
    if (gid >= N * ng) return;
    const int n = gid / ng;
    const int g = gid - n * ng;
    const int sub = tid & 3;
    const size_t rb = gguf_row_bytes(FMT, K);
    const uint8_t* wrow = W + (size_t)n * rb;

    RawSub32<FMT> raw;
    prefetch_sub32<FMT>(wrow, g >> 1, 4 * (g & 1) + sub, raw);
    uint32_t q8[8];
    float s0 = 0.f, s1 = 0.f, m0 = 0.f, m1 = 0.f;
    decode_sub32_i8<FMT>(raw, q8, s0, s1, m0, m1);

    float wd;
    if constexpr (FMT == FMT_G_Q3_K) {
        // Bit-exact zero-rescale: Q3_K folds -(sc * (qu - 4)) in [-128..+124] with shared -d across all 256!
        wd = s0;
    } else {
        float am = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sc = (k < 4) ? s0 : s1;
            const float mn = (k < 4) ? m0 : m1;
            const uint32_t w = q8[k];
            am = fmaxf(am, fabsf(fmaf((float)(int8_t)(w & 0xFFu), sc, mn)));
            am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 8) & 0xFFu), sc, mn)));
            am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 16) & 0xFFu), sc, mn)));
            am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 24) & 0xFFu), sc, mn)));
        }
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        wd = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sc = (k < 4) ? s0 : s1;
            const float mn = (k < 4) ? m0 : m1;
            const uint32_t w = q8[k];
            const int v0 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)(w & 0xFFu), sc, mn) * inv)));
            const int v1 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 8) & 0xFFu), sc, mn) * inv)));
            const int v2 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 16) & 0xFFu), sc, mn) * inv)));
            const int v3 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 24) & 0xFFu), sc, mn) * inv)));
            q8[k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                    ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
        }
    }
    int8_t* dst = Wq + (size_t)n * K + (size_t)g * 128 + (size_t)sub * 32;
    *reinterpret_cast<uint4*>(dst +  0) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(q8[4], q8[5], q8[6], q8[7]);
    if (sub == 0) Wd[(size_t)n * ng + g] = wd;
}

__device__ __forceinline__ void store_u4_swz_g12(int8_t* row_dst, int row, int c16, uint4 v) {
    const int sc16 = c16 ^ ((row >> 1) & 7);
    const uint4 vs = (row & 1) ? make_uint4(v.z, v.w, v.x, v.y) : v;
    *reinterpret_cast<uint4*>(row_dst + sc16 * 16) = vs;
}

__global__ void __launch_bounds__(256, 2) k_gemm_i8_g128_g12(
    const int8_t* __restrict__ Wq, const float* __restrict__ Wd, int N, int K,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
    float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 64, BK = 128, GROUP = 8;

    // 16 KiB sXq + 8 KiB sWq + 512 B sXd + 256 B sWd = 25,344 B (24.75 KiB) -> 2 CTAs/CU, 0 bank conflicts!
    __shared__ __align__(16) int8_t sXq[BM][BK];
    __shared__ __align__(16) int8_t sWq[BN][BK];
    __shared__ __align__(16) float  sXd[BM];
    __shared__ __align__(16) float  sWd[BN];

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
    const int wm = wave & 3, wn = wave >> 2;  // 4 M-waves (32 rows) x 2 N-waves (32 cols)
    const int l16 = lane & 15, hi = lane >> 4;
    const int xr0 = tid >> 3, xc16 = tid & 7;  // 32 rows x 8 uint4 chunks
    const int sc16 = xc16 ^ ((xr0 >> 1) & 7);
    const bool flip = (xr0 & 1) != 0;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int ng = K >> 7;
    const int gm0 = m0 + xr0, gm1 = gm0 + 32, gm2 = gm0 + 64, gm3 = gm0 + 96;
    const bool vm0 = gm0 < M, vm1 = gm1 < M, vm2 = gm2 < M, vm3 = gm3 < M;
    const int8_t* pX0 = Xq + (vm0 ? (size_t)gm0 * K : 0u) + xc16 * 16;
    const int8_t* pX1 = Xq + (vm1 ? (size_t)gm1 * K : 0u) + xc16 * 16;
    const int8_t* pX2 = Xq + (vm2 ? (size_t)gm2 * K : 0u) + xc16 * 16;
    const int8_t* pX3 = Xq + (vm3 ? (size_t)gm3 * K : 0u) + xc16 * 16;

    const int gn0 = n0 + xr0, gn1 = gn0 + 32;
    const bool vn0 = gn0 < N, vn1 = gn1 < N;
    const int8_t* pW0 = Wq + (vn0 ? (size_t)gn0 * K : 0u) + xc16 * 16;
    const int8_t* pW1 = Wq + (vn1 ? (size_t)gn1 * K : 0u) + xc16 * 16;

    const bool xd_valid = (tid < BM) && ((m0 + tid) < M);
    const bool wd_valid = (tid >= 128 && tid < 192) && ((n0 + tid - 128) < N);
    const float* pXd = xd_valid ? (Xd + (size_t)(m0 + tid) * ng) : nullptr;
    const float* pWd = wd_valid ? (Wd + (size_t)(n0 + tid - 128) * ng) : nullptr;

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    f8_t acc[2][2];
    acc[0][0] = f8_zero(); acc[0][1] = f8_zero();
    acc[1][0] = f8_zero(); acc[1][1] = f8_zero();

    auto swz_flip = [&](uint4 v) -> uint4 { return flip ? make_uint4(v.z, v.w, v.x, v.y) : v; };

    uint4 ax0 = vm0 ? *reinterpret_cast<const uint4*>(pX0) : z4;
    uint4 ax1 = vm1 ? *reinterpret_cast<const uint4*>(pX1) : z4;
    uint4 ax2 = vm2 ? *reinterpret_cast<const uint4*>(pX2) : z4;
    uint4 ax3 = vm3 ? *reinterpret_cast<const uint4*>(pX3) : z4;
    uint4 aw0 = vn0 ? *reinterpret_cast<const uint4*>(pW0) : z4;
    uint4 aw1 = vn1 ? *reinterpret_cast<const uint4*>(pW1) : z4;
    float rxd = pXd ? pXd[0] : 0.0f;
    float rwd = pWd ? pWd[0] : 0.0f;

    *reinterpret_cast<uint4*>(&sXq[xr0 +  0][sc16 * 16]) = swz_flip(ax0);
    *reinterpret_cast<uint4*>(&sXq[xr0 + 32][sc16 * 16]) = swz_flip(ax1);
    *reinterpret_cast<uint4*>(&sXq[xr0 + 64][sc16 * 16]) = swz_flip(ax2);
    *reinterpret_cast<uint4*>(&sXq[xr0 + 96][sc16 * 16]) = swz_flip(ax3);
    *reinterpret_cast<uint4*>(&sWq[xr0 +  0][sc16 * 16]) = swz_flip(aw0);
    *reinterpret_cast<uint4*>(&sWq[xr0 + 32][sc16 * 16]) = swz_flip(aw1);
    if (tid < BM) sXd[tid] = rxd;
    else if (tid < 192) sWd[tid - 128] = rwd;
    hy4_sync_lds();

#pragma unroll 1
    for (int s = 0; s < ng; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < ng;
        if (has_next) {
            const int kn = sn * BK;
            ax0 = vm0 ? *reinterpret_cast<const uint4*>(pX0 + kn) : z4;
            ax1 = vm1 ? *reinterpret_cast<const uint4*>(pX1 + kn) : z4;
            ax2 = vm2 ? *reinterpret_cast<const uint4*>(pX2 + kn) : z4;
            ax3 = vm3 ? *reinterpret_cast<const uint4*>(pX3 + kn) : z4;
            aw0 = vn0 ? *reinterpret_cast<const uint4*>(pW0 + kn) : z4;
            aw1 = vn1 ? *reinterpret_cast<const uint4*>(pW1 + kn) : z4;
            if (pXd) rxd = pXd[sn];
            if (pWd) rwd = pWd[sn];
        }

        i8_t ic00 = i8_zero(), ic01 = i8_zero(), ic10 = i8_zero(), ic11 = i8_zero();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int koff = ((2 * q + hi) ^ l16) * 8;
            const i2_t A0 = ld_i2(&sXq[ar0][koff]), A1 = ld_i2(&sXq[ar1][koff]);
            const i2_t B0 = ld_i2(&sWq[br0][koff]), B1 = ld_i2(&sWq[br1][koff]);
            ic00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B0, ic00, false);
            ic10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B0, ic10, false);
            ic01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B1, ic01, false);
            ic11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B1, ic11, false);
        }
        const float wd0 = sWd[br0], wd1 = sWd[br1];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xd0 = sXd[32 * wm +  0 + 8 * hi + r];
            const float xd1 = sXd[32 * wm + 16 + 8 * hi + r];
            acc[0][0][r] = fmaf((float)ic00[r], xd0 * wd0, acc[0][0][r]);
            acc[0][1][r] = fmaf((float)ic01[r], xd0 * wd1, acc[0][1][r]);
            acc[1][0][r] = fmaf((float)ic10[r], xd1 * wd0, acc[1][0][r]);
            acc[1][1][r] = fmaf((float)ic11[r], xd1 * wd1, acc[1][1][r]);
        }

        if (has_next) {
            hy4_sync_lds();
            *reinterpret_cast<uint4*>(&sXq[xr0 +  0][sc16 * 16]) = swz_flip(ax0);
            *reinterpret_cast<uint4*>(&sXq[xr0 + 32][sc16 * 16]) = swz_flip(ax1);
            *reinterpret_cast<uint4*>(&sXq[xr0 + 64][sc16 * 16]) = swz_flip(ax2);
            *reinterpret_cast<uint4*>(&sXq[xr0 + 96][sc16 * 16]) = swz_flip(ax3);
            *reinterpret_cast<uint4*>(&sWq[xr0 +  0][sc16 * 16]) = swz_flip(aw0);
            *reinterpret_cast<uint4*>(&sWq[xr0 + 32][sc16 * 16]) = swz_flip(aw1);
            if (tid < BM) sXd[tid] = rxd;
            else if (tid < 192) sWd[tid - 128] = rwd;
            hy4_sync_lds();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_base = m0 + 32 * wm + 16 * m + 8 * hi;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = n0 + 32 * wn + 16 * n + l16;
            if (col >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = row_base + r;
                if (row < M) Y[(size_t)row * N + col] = acc[m][n][r];
            }
        }
    }
#else
    (void)Wq; (void)Wd; (void)N; (void)K; (void)Xq; (void)Xd; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

template <int GROUP_M>
__device__ __forceinline__ void gemm_i8_g128_g11_body(
    const int8_t* __restrict__ Wq, const float* __restrict__ Wd, int N, int K,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
    float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 128, BN = 64, BK = 128;

    __shared__ __align__(16) int8_t sXq[BM][BK];
    __shared__ __align__(16) int8_t sWq[BN][BK];
    __shared__ __align__(16) float  sXd[BM];
    __shared__ __align__(16) float  sWd[BN];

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
    const int lswz = l16 & 7;
    const int xr0 = tid >> 3, xc16 = tid & 7;
    const int sc16 = (xc16 ^ (xr0 & 7)) * 16;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int ng = K >> 7;
    const int gm0 = m0 + xr0, gm1 = gm0 + 32, gm2 = gm0 + 64, gm3 = gm0 + 96;
    const bool vm0 = gm0 < M, vm1 = gm1 < M, vm2 = gm2 < M, vm3 = gm3 < M;
    const int8_t* pX0 = Xq + (vm0 ? (size_t)gm0 * K : 0u) + xc16 * 16;
    const int8_t* pX1 = Xq + (vm1 ? (size_t)gm1 * K : 0u) + xc16 * 16;
    const int8_t* pX2 = Xq + (vm2 ? (size_t)gm2 * K : 0u) + xc16 * 16;
    const int8_t* pX3 = Xq + (vm3 ? (size_t)gm3 * K : 0u) + xc16 * 16;

    const int gn0 = n0 + xr0, gn1 = gn0 + 32;
    const bool vn0 = gn0 < N, vn1 = gn1 < N;
    const int8_t* pW0 = Wq + (vn0 ? (size_t)gn0 * K : 0u) + xc16 * 16;
    const int8_t* pW1 = Wq + (vn1 ? (size_t)gn1 * K : 0u) + xc16 * 16;

    const bool xd_valid = (tid < BM) && ((m0 + tid) < M);
    const bool wd_valid = (tid >= 128 && tid < 192) && ((n0 + tid - 128) < N);
    const float* pXd = xd_valid ? (Xd + (size_t)(m0 + tid) * ng) : nullptr;
    const float* pWd = wd_valid ? (Wd + (size_t)(n0 + tid - 128) * ng) : nullptr;

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    f8_t acc[2][2];
    acc[0][0] = f8_zero(); acc[0][1] = f8_zero();
    acc[1][0] = f8_zero(); acc[1][1] = f8_zero();

    uint4 ax0 = vm0 ? *reinterpret_cast<const uint4*>(pX0) : z4;
    uint4 ax1 = vm1 ? *reinterpret_cast<const uint4*>(pX1) : z4;
    uint4 ax2 = vm2 ? *reinterpret_cast<const uint4*>(pX2) : z4;
    uint4 ax3 = vm3 ? *reinterpret_cast<const uint4*>(pX3) : z4;
    uint4 aw0 = vn0 ? *reinterpret_cast<const uint4*>(pW0) : z4;
    uint4 aw1 = vn1 ? *reinterpret_cast<const uint4*>(pW1) : z4;
    float rxd = pXd ? pXd[0] : 0.0f;
    float rwd = pWd ? pWd[0] : 0.0f;

    *reinterpret_cast<uint4*>(&sXq[xr0 +  0][sc16]) = ax0;
    *reinterpret_cast<uint4*>(&sXq[xr0 + 32][sc16]) = ax1;
    *reinterpret_cast<uint4*>(&sXq[xr0 + 64][sc16]) = ax2;
    *reinterpret_cast<uint4*>(&sXq[xr0 + 96][sc16]) = ax3;
    *reinterpret_cast<uint4*>(&sWq[xr0 +  0][sc16]) = aw0;
    *reinterpret_cast<uint4*>(&sWq[xr0 + 32][sc16]) = aw1;
    if (tid < BM) sXd[tid] = rxd;
    else if (tid < 192) sWd[tid - 128] = rwd;
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < ng; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < ng;
        if (has_next) {
            const int kn = sn * BK;
            ax0 = vm0 ? *reinterpret_cast<const uint4*>(pX0 + kn) : z4;
            ax1 = vm1 ? *reinterpret_cast<const uint4*>(pX1 + kn) : z4;
            ax2 = vm2 ? *reinterpret_cast<const uint4*>(pX2 + kn) : z4;
            ax3 = vm3 ? *reinterpret_cast<const uint4*>(pX3 + kn) : z4;
            aw0 = vn0 ? *reinterpret_cast<const uint4*>(pW0 + kn) : z4;
            aw1 = vn1 ? *reinterpret_cast<const uint4*>(pW1 + kn) : z4;
            if (pXd) rxd = pXd[sn];
            if (pWd) rwd = pWd[sn];
        }

        i8_t ic00 = i8_zero(), ic01 = i8_zero(), ic10 = i8_zero(), ic11 = i8_zero();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int koff = (q ^ lswz) * 16;
            const i4_t A0 = ld_i4(&sXq[ar0][koff]), A1 = ld_i4(&sXq[ar1][koff]);
            const i4_t B0 = ld_i4(&sWq[br0][koff]), B1 = ld_i4(&sWq[br1][koff]);
            ic00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B0, ic00, false);
            ic10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B0, ic10, false);
            ic01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B1, ic01, false);
            ic11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, ic11, false);
        }
        const float wd0 = sWd[br0], wd1 = sWd[br1];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xd0 = sXd[32 * wm +  0 + 2 * r + hi];
            const float xd1 = sXd[32 * wm + 16 + 2 * r + hi];
            acc[0][0][r] = fmaf((float)ic00[r], xd0 * wd0, acc[0][0][r]);
            acc[0][1][r] = fmaf((float)ic01[r], xd0 * wd1, acc[0][1][r]);
            acc[1][0][r] = fmaf((float)ic10[r], xd1 * wd0, acc[1][0][r]);
            acc[1][1][r] = fmaf((float)ic11[r], xd1 * wd1, acc[1][1][r]);
        }

        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sXq[xr0 +  0][sc16]) = ax0;
            *reinterpret_cast<uint4*>(&sXq[xr0 + 32][sc16]) = ax1;
            *reinterpret_cast<uint4*>(&sXq[xr0 + 64][sc16]) = ax2;
            *reinterpret_cast<uint4*>(&sXq[xr0 + 96][sc16]) = ax3;
            *reinterpret_cast<uint4*>(&sWq[xr0 +  0][sc16]) = aw0;
            *reinterpret_cast<uint4*>(&sWq[xr0 + 32][sc16]) = aw1;
            if (tid < BM) sXd[tid] = rxd;
            else if (tid < 192) sWd[tid - 128] = rwd;
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rbase = m0 + 32 * wm + 16 * m;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = n0 + 32 * wn + 16 * n + l16;
            if (col >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = rbase + 2 * r + hi;
                if (row < M) Y[(size_t)row * N + col] = acc[m][n][r];
            }
        }
    }
#else
    (void)Wq; (void)Wd; (void)N; (void)K; (void)Xq; (void)Xd; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_i8_g128_g11_rdna3(
    const int8_t* __restrict__ Wq, const float* __restrict__ Wd, int N, int K,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
    float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    gemm_i8_g128_g11_body<8>(Wq, Wd, N, K, Xq, Xd, Y, M, grid_m, grid_n);
#else
    (void)Wq; (void)Wd; (void)N; (void)K; (void)Xq; (void)Xd; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

__global__ void __launch_bounds__(256, 2) k_gemm_i8_g128_g11_rdna35(
    const int8_t* __restrict__ Wq, const float* __restrict__ Wd, int N, int K,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xd,
    float* __restrict__ Y, int M, int grid_m, int grid_n) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    gemm_i8_g128_g11_body<4>(Wq, Wd, N, K, Xq, Xd, Y, M, grid_m, grid_n);
#else
    (void)Wq; (void)Wd; (void)N; (void)K; (void)Xq; (void)Xd; (void)Y; (void)M; (void)grid_m; (void)grid_n;
#endif
}

// =================================================================================================
// 5C. Wave 5D: Exact 22-bit 2-Term FP16-WMMA FP32 Router GEMM (BM=64 x BN=64 x BK=32, 16 KiB LDS)
//     Splits a = a_hi + a_lo/1024 (22 bits = ~2.4e-7 err, FP32-exact for router top-16!),
//     turning Strix Halo 241 ms scalar router_gemv into ~60 ms (4x!) & R9700 44 ms into ~20 ms!
// =================================================================================================
__device__ __forceinline__ void split_f32x8_h2(const float4& v0, const float4& v1, uint4& hi_out, uint4& lo_out) {
    auto sp2 = [](float a, float b, uint32_t& h_pk, uint32_t& l_pk) {
        const _Float16 ha = (_Float16)a, hb = (_Float16)b;
        const _Float16 la = (_Float16)((a - (float)ha) * 1024.0f);
        const _Float16 lb = (_Float16)((b - (float)hb) * 1024.0f);
        const h2_t hv = {ha, hb}, lv = {la, lb};
        h_pk = __builtin_bit_cast(uint32_t, hv);
        l_pk = __builtin_bit_cast(uint32_t, lv);
    };
    sp2(v0.x, v0.y, hi_out.x, lo_out.x);
    sp2(v0.z, v0.w, hi_out.y, lo_out.y);
    sp2(v1.x, v1.y, hi_out.z, lo_out.z);
    sp2(v1.z, v1.w, hi_out.w, lo_out.w);
}

__global__ void __launch_bounds__(256, 2) k_f32_gemm_wmma2t_g12(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int M) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ __align__(16) _Float16 sAh[BM][BK], sAl[BM][BK], sBh[BN][BK], sBl[BN][BK];  // 16 KiB

    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;  // 4 M-waves (16 rows) x 2 N-waves (32 cols)
    const int l16 = lane & 15, hi = lane >> 4;
    const int lswz = (l16 >> 1) & 3;
    const int r0 = tid >> 2, c8 = tid & 3;
    const int sc8 = (c8 ^ ((r0 >> 1) & 3)) * 8;
    const bool vm = (m0 + r0) < M, vn = (n0 + r0) < N;
    const float* pX = vm ? (X + (size_t)(m0 + r0) * K + c8 * 8) : nullptr;
    const float* pW = vn ? (W + (size_t)(n0 + r0) * K + c8 * 8) : nullptr;

    f8_t ahi0 = f8_zero(), ahi1 = f8_zero();
    f8_t alo0 = f8_zero(), alo1 = f8_zero();
    const int ar = 16 * wm + l16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        uint4 xh = make_uint4(0, 0, 0, 0), xl = make_uint4(0, 0, 0, 0);
        uint4 wh = make_uint4(0, 0, 0, 0), wl = make_uint4(0, 0, 0, 0);
        if (pX) split_f32x8_h2(*reinterpret_cast<const float4*>(pX + k0), *reinterpret_cast<const float4*>(pX + k0 + 4), xh, xl);
        if (pW) split_f32x8_h2(*reinterpret_cast<const float4*>(pW + k0), *reinterpret_cast<const float4*>(pW + k0 + 4), wh, wl);
        *reinterpret_cast<uint4*>(&sAh[r0][sc8]) = xh;
        *reinterpret_cast<uint4*>(&sAl[r0][sc8]) = xl;
        *reinterpret_cast<uint4*>(&sBh[r0][sc8]) = wh;
        *reinterpret_cast<uint4*>(&sBl[r0][sc8]) = wl;
        hy4_sync_lds();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int koff = ((2 * q + hi) ^ lswz) * 8;
            const h8_t Ah = ld_h8(&sAh[ar][koff]), Al = ld_h8(&sAl[ar][koff]);
            const h8_t Bh0 = ld_h8(&sBh[br0][koff]), Bl0 = ld_h8(&sBl[br0][koff]);
            const h8_t Bh1 = ld_h8(&sBh[br1][koff]), Bl1 = ld_h8(&sBl[br1][koff]);
            ahi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Ah, Bh0, ahi0);
            ahi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Ah, Bh1, ahi1);
            alo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Ah, Bl0, alo0);
            alo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Al, Bh0, alo0);
            alo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Ah, Bl1, alo1);
            alo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Al, Bh1, alo1);
        }
        hy4_sync_lds();
    }
    const int row_base = m0 + 16 * wm + 8 * hi;
    const int c0 = n0 + 32 * wn + l16, c1 = c0 + 16;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row_base + r;
        if (row < M) {
            if (c0 < N) Y[(size_t)row * N + c0] = fmaf(alo0[r], (1.0f / 1024.0f), ahi0[r]);
            if (c1 < N) Y[(size_t)row * N + c1] = fmaf(alo1[r], (1.0f / 1024.0f), ahi1[r]);
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)N; (void)K; (void)M;
#endif
}

__global__ void __launch_bounds__(256, 2) k_f32_gemm_wmma2t_g11(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ __align__(16) _Float16 sAh[BM][BK], sAl[BM][BK], sBh[BN][BK], sBl[BN][BK];

    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int lswz = (l16 >> 1) & 3;
    const int r0 = tid >> 2, c8 = tid & 3;
    const int sc8 = (c8 ^ ((r0 >> 1) & 3)) * 8;
    const bool vm = (m0 + r0) < M, vn = (n0 + r0) < N;
    const float* pX = vm ? (X + (size_t)(m0 + r0) * K + c8 * 8) : nullptr;
    const float* pW = vn ? (W + (size_t)(n0 + r0) * K + c8 * 8) : nullptr;

    f8_t ahi0 = f8_zero(), ahi1 = f8_zero();
    f8_t alo0 = f8_zero(), alo1 = f8_zero();
    const int ar = 16 * wm + l16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    auto ld16 = [&](const _Float16* row_p, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(row_p + ((2 * q + 0) ^ lswz) * 8);
        const uint4 u1 = *reinterpret_cast<const uint4*>(row_p + ((2 * q + 1) ^ lswz) * 8);
        return pack_h16(u0, u1);
    };

    for (int k0 = 0; k0 < K; k0 += BK) {
        uint4 xh = make_uint4(0, 0, 0, 0), xl = make_uint4(0, 0, 0, 0);
        uint4 wh = make_uint4(0, 0, 0, 0), wl = make_uint4(0, 0, 0, 0);
        if (pX) split_f32x8_h2(*reinterpret_cast<const float4*>(pX + k0), *reinterpret_cast<const float4*>(pX + k0 + 4), xh, xl);
        if (pW) split_f32x8_h2(*reinterpret_cast<const float4*>(pW + k0), *reinterpret_cast<const float4*>(pW + k0 + 4), wh, wl);
        *reinterpret_cast<uint4*>(&sAh[r0][sc8]) = xh;
        *reinterpret_cast<uint4*>(&sAl[r0][sc8]) = xl;
        *reinterpret_cast<uint4*>(&sBh[r0][sc8]) = wh;
        *reinterpret_cast<uint4*>(&sBl[r0][sc8]) = wl;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const h16_t Ah = ld16(sAh[ar], q), Al = ld16(sAl[ar], q);
            const h16_t Bh0 = ld16(sBh[br0], q), Bl0 = ld16(sBl[br0], q);
            const h16_t Bh1 = ld16(sBh[br1], q), Bl1 = ld16(sBl[br1], q);
            ahi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Ah, Bh0, ahi0);
            ahi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Ah, Bh1, ahi1);
            alo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Ah, Bl0, alo0);
            alo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Al, Bh0, alo0);
            alo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Ah, Bl1, alo1);
            alo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Al, Bh1, alo1);
        }
        __syncthreads();
    }
    const int rbase = m0 + 16 * wm;
    const int c0 = n0 + 32 * wn + l16, c1 = c0 + 16;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = rbase + 2 * r + hi;
        if (row < M) {
            if (c0 < N) Y[(size_t)row * N + c0] = fmaf(alo0[r], (1.0f / 1024.0f), ahi0[r]);
            if (c1 < N) Y[(size_t)row * N + c1] = fmaf(alo1[r], (1.0f / 1024.0f), ahi1[r]);
        }
    }
#else
    (void)W; (void)X; (void)Y; (void)N; (void)K; (void)M;
#endif
}

inline bool f32_gemm_wmma2t(hipStream_t s, const float* W, const float* X, float* Y, int N, int K, int M) {
    if (M < 128 || (K & 31) != 0 || !gq::gq_wmma_env_enabled()) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    const dim3 g((N + 63) / 64, (M + 63) / 64);
    if (arch == gq::HipArch::Rdna4) {
        hipLaunchKernelGGL(k_f32_gemm_wmma2t_g12, g, dim3(256), 0, s, W, X, Y, N, K, M);
        return true;
    }
    if (arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35) {
        hipLaunchKernelGGL(k_f32_gemm_wmma2t_g11, g, dim3(256), 0, s, W, X, Y, N, K, M);
        return true;
    }
    return false;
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
// 7. Wave 6B: 48-Barrier Coalesced Zero-Spill BM=128 x BN=128 x BK=64 Grouped MoE Prefill
//    (RDNA4 gfx12, RDNA3 gfx110x, RDNA3.5 gfx115x)
//    - Full sW[128][64] + sX[128][64] = EXACT 32,768 B LDS when !HAS_XXS (2 CTAs/CU = 4 CTAs/WGP!)
//      and 36,992 B with FP16 HG codebook when HAS_XXS (3 CTAs/WGP, 0 VGPR spills!).
//    - Drops s_row[128] from LDS, uses 100% coalesced 128-byte cache-line sX loads (xr0 = tid >> 3, xc8 = tid & 7 -> 4x fewer L2/DRAM txns!),
//      cuts barriers 2x (96 -> 48!), overlaps both sX & wrow global prefetch behind all 32 WMMAs,
//      and scopes gfx11 B0..B3 one-at-a-time (-24 VGPRs -> 0 scratch spills!).
// =================================================================================================
struct Moe128SmemPlain {
    _Float16 sW[128][64];  // 16,384 B XOR-swizzled
    _Float16 sX[128][64];  // 16,384 B XOR-swizzled (32,768 B exact!)
};
struct Moe128SmemXxs {
    _Float16 sW[128][64];  // 16,384 B
    _Float16 sX[128][64];  // 16,384 B
    uint4 sgrid_h[256];    //  4,096 B
    uint2 ssign16[16];     //    128 B (36,992 B total -> 3 CTAs/WGP!)
};

template <bool IS_GU, bool HAS_XXS>
__global__ void __launch_bounds__(256, HAS_XXS ? 1 : 2) k_moe_wmma128_g12(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BK = 64, NS = MOE_D / BK;  // 24 stages -> 48 barriers!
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

    using SmemT = typename std::conditional<HAS_XXS, Moe128SmemXxs, Moe128SmemPlain>::type;
    __shared__ __align__(16) SmemT sm;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;  // 4 W-row waves (32 W-rows) x 2 token waves (64 tokens)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr0 = tid >> 3, xc8 = tid & 7;  // 8 consecutive threads -> 128-byte coalesced cache line!
    const int store_x8 = (xc8 ^ (xr0 & 7)) * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const bool any_xxs = HAS_XXS && (IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS));
    if constexpr (HAS_XXS) {
        if (any_xxs) {
            init_iq2xxs_hg(sm.sgrid_h);
            init_sign16_h2(sm.ssign16);
        }
    }

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);

    auto row_ptr = [&](int r_loc) -> const __half* {
        const int ml = m0 + min(r_loc, nrows - 1);
        const int sr = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
        return z_or_h2 + (size_t)sr * MOE_D + xc8 * 8;
    };
    const __half* pX0 = row_ptr(xr0 +  0);
    const __half* pX1 = row_ptr(xr0 + 32);
    const __half* pX2 = row_ptr(xr0 + 64);
    const __half* pX3 = row_ptr(xr0 + 96);
    const bool need_x2 = nrows > 64;
    const bool need_x3 = nrows > 96;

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
        uint4 w0, w1, w2, w3;
        if constexpr (HAS_XXS) {
            decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                    any_xxs ? sm.sgrid_h : nullptr, any_xxs ? sm.ssign16 : nullptr);
        } else {
            decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3, nullptr, nullptr);
        }
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    uint4 x0 = *reinterpret_cast<const uint4*>(pX0);
    uint4 x1 = *reinterpret_cast<const uint4*>(pX1);
    uint4 x2 = need_x2 ? *reinterpret_cast<const uint4*>(pX2) : make_uint4(0u, 0u, 0u, 0u);
    uint4 x3 = need_x3 ? *reinterpret_cast<const uint4*>(pX3) : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HAS_XXS) {
        if (any_xxs) hy4_sync_lds();
    }
    *reinterpret_cast<uint4*>(&sm.sX[xr0 +  0][store_x8]) = x0;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 32][store_x8]) = x1;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 64][store_x8]) = x2;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 96][store_x8]) = x3;
    __builtin_amdgcn_sched_barrier(0);
    put_wt64(0);
    hy4_sync_lds();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < NS;
        if (has_next) {
            const int kn = sn * BK;
            x0 = *reinterpret_cast<const uint4*>(pX0 + kn);
            x1 = *reinterpret_cast<const uint4*>(pX1 + kn);
            x2 = need_x2 ? *reinterpret_cast<const uint4*>(pX2 + kn) : make_uint4(0u, 0u, 0u, 0u);
            x3 = need_x3 ? *reinterpret_cast<const uint4*>(pX3 + kn) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (on) {
            if (n_nt == 4) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int koff = ((2 * q + hi) ^ l16_swz) * 8;
                    const h8_t A0 = ld_h8(&sm.sW[ar0][koff]), A1 = ld_h8(&sm.sW[ar1][koff]);
                    const h8_t B0 = ld_h8(&sm.sX[br0 +  0][koff]), B1 = ld_h8(&sm.sX[br0 + 16][koff]);
                    acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                    acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                    const h8_t B2 = ld_h8(&sm.sX[br0 + 32][koff]), B3 = ld_h8(&sm.sX[br0 + 48][koff]);
                    acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                    acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                    acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                    acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int koff = ((2 * q + hi) ^ l16_swz) * 8;
                    const h8_t A0 = ld_h8(&sm.sW[ar0][koff]), A1 = ld_h8(&sm.sW[ar1][koff]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt >= n_nt) continue;
                        const h8_t B = ld_h8(&sm.sX[br0 + 16 * nt][koff]);
                        acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B, acc[0][nt]);
                        acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B, acc[1][nt]);
                    }
                }
            }
        }
        if (has_next) {
            hy4_sync_lds();
            *reinterpret_cast<uint4*>(&sm.sX[xr0 +  0][store_x8]) = x0;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 32][store_x8]) = x1;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 64][store_x8]) = x2;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 96][store_x8]) = x3;
            __builtin_amdgcn_sched_barrier(0);
            put_wt64(sn);
            hy4_sync_lds();
        }
    }

    if (on) {
        if constexpr (IS_GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int r = 64 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = base + m0 + r;
                        const uint32_t pk0 = pack_f32_h2(swiglu_hy4(acc[mt][nt][0], acc[mt][nt][1]),
                                                         swiglu_hy4(acc[mt][nt][2], acc[mt][nt][3]));
                        const uint32_t pk1 = pack_f32_h2(swiglu_hy4(acc[mt][nt][4], acc[mt][nt][5]),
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

template <bool IS_GU, bool HAS_XXS>
__device__ __forceinline__ void moe_wmma128_g11_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 128, BK = 64, NS = MOE_D / BK;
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

    using SmemT = typename std::conditional<HAS_XXS, Moe128SmemXxs, Moe128SmemPlain>::type;
    __shared__ __align__(16) SmemT sm;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr0 = tid >> 3, xc8 = tid & 7;
    const int store_x8 = (xc8 ^ (xr0 & 7)) * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const bool any_xxs = HAS_XXS && (IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS));
    if constexpr (HAS_XXS) {
        if (any_xxs) {
            init_iq2xxs_hg(sm.sgrid_h);
            init_sign16_h2(sm.ssign16);
        }
    }

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);

    auto row_off = [&](int r_loc) -> uint32_t {
        const int ml = m0 + min(r_loc, nrows - 1);
        const int sr = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
        return (uint32_t)sr * (uint32_t)MOE_D + (uint32_t)(xc8 * 8);
    };
    const uint32_t oX0 = row_off(xr0 +  0);
    const uint32_t oX1 = row_off(xr0 + 32);
    const uint32_t oX2 = row_off(xr0 + 64);
    const uint32_t oX3 = row_off(xr0 + 96);
    const bool need_x2 = nrows > 64;
    const bool need_x3 = nrows > 96;

    const bool on = 64 * wn < nrows;
    const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16;

    // Strict scalar accumulators (ZERO C arrays -> guaranteed priv = 0 B, vgpr <= 184 -> 2 CTAs/CU on gfx11!)
    f8_t c00 = f8_zero(), c01 = f8_zero(), c02 = f8_zero(), c03 = f8_zero();
    f8_t c10 = f8_zero(), c11 = f8_zero(), c12 = f8_zero(), c13 = f8_zero();

    auto put_wt64 = [&](int s) {
        uint4 w0, w1, w2, w3;
        if constexpr (HAS_XXS) {
            decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                    any_xxs ? sm.sgrid_h : nullptr, any_xxs ? sm.ssign16 : nullptr);
        } else {
            decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3, nullptr, nullptr);
        }
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sm.sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    auto ld16 = [&](const _Float16* row_p, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(row_p + ((2 * q + 0) ^ l16_swz) * 8);
        const uint4 u1 = *reinterpret_cast<const uint4*>(row_p + ((2 * q + 1) ^ l16_swz) * 8);
        return pack_h16(u0, u1);
    };

    uint4 x0 = *reinterpret_cast<const uint4*>(z_or_h2 + oX0);
    uint4 x1 = *reinterpret_cast<const uint4*>(z_or_h2 + oX1);
    uint4 x2 = need_x2 ? *reinterpret_cast<const uint4*>(z_or_h2 + oX2) : make_uint4(0u, 0u, 0u, 0u);
    uint4 x3 = need_x3 ? *reinterpret_cast<const uint4*>(z_or_h2 + oX3) : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (HAS_XXS) {
        if (any_xxs) __syncthreads();
    }
    *reinterpret_cast<uint4*>(&sm.sX[xr0 +  0][store_x8]) = x0;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 32][store_x8]) = x1;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 64][store_x8]) = x2;
    *reinterpret_cast<uint4*>(&sm.sX[xr0 + 96][store_x8]) = x3;
    __builtin_amdgcn_sched_barrier(0);
    put_wt64(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        const bool has_next = sn < NS;
        if (has_next) {
            const uint32_t kn = (uint32_t)(sn * BK);
            x0 = *reinterpret_cast<const uint4*>(z_or_h2 + (oX0 + kn));
            x1 = *reinterpret_cast<const uint4*>(z_or_h2 + (oX1 + kn));
            x2 = need_x2 ? *reinterpret_cast<const uint4*>(z_or_h2 + (oX2 + kn)) : make_uint4(0u, 0u, 0u, 0u);
            x3 = need_x3 ? *reinterpret_cast<const uint4*>(z_or_h2 + (oX3 + kn)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (on) {
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const h16_t A0 = ld16(sm.sW[ar0], q), A1 = ld16(sm.sW[ar1], q);
                {
                    const h16_t B0 = ld16(sm.sX[br0 +  0], q);
                    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, c00);
                    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, c10);
                }
                if (n_nt > 1) {
                    const h16_t B1 = ld16(sm.sX[br0 + 16], q);
                    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, c01);
                    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, c11);
                }
                __builtin_amdgcn_sched_barrier(0);
                if (n_nt > 2) {
                    const h16_t B2 = ld16(sm.sX[br0 + 32], q);
                    c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B2, c02);
                    c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B2, c12);
                }
                if (n_nt > 3) {
                    const h16_t B3 = ld16(sm.sX[br0 + 48], q);
                    c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B3, c03);
                    c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B3, c13);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sm.sX[xr0 +  0][store_x8]) = x0;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 32][store_x8]) = x1;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 64][store_x8]) = x2;
            *reinterpret_cast<uint4*>(&sm.sX[xr0 + 96][store_x8]) = x3;
            __builtin_amdgcn_sched_barrier(0);
            put_wt64(sn);
            __syncthreads();
        }
    }

    if (on) {
        auto st_tile = [&](int mt, int nt, const f8_t& v) {
            const int r = 64 * wn + 16 * nt + l16;
            if constexpr (IS_GU) {
                float hv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gt = v[i];
                    const float up = __int_as_float(__builtin_amdgcn_permlanex16(
                        __float_as_int(gt), __float_as_int(gt), 0x76543210u, 0xfedcba98u, false, false));
                    hv[i] = swiglu_hy4(gt, up);
                }
                if (hi == 0 && r < nrows) {
                    const int pid = base + m0 + r;
                    *reinterpret_cast<uint4*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 16 * wm + 8 * mt) =
                        make_uint4(pack_f32_h2(hv[0], hv[1]), pack_f32_h2(hv[2], hv[3]),
                                   pack_f32_h2(hv[4], hv[5]), pack_f32_h2(hv[6], hv[7]));
                }
            } else {
                if (r < nrows) {
                    const int pid = pairs[base + m0 + r];
                    const float wt = topk_w[pid];
                    float* dst = y_out + (size_t)pid * MOE_D + fb * 128 + 32 * wm + 16 * mt + hi;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[2 * i] = v[i] * wt;
                }
            }
        };
        st_tile(0, 0, c00); st_tile(0, 1, c01); st_tile(0, 2, c02); st_tile(0, 3, c03);
        st_tile(1, 0, c10); st_tile(1, 1, c11); st_tile(1, 2, c12); st_tile(1, 3, c13);
    }
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU, bool HAS_XXS>
__global__ void __launch_bounds__(256, HAS_XXS ? 1 : 2) k_moe_wmma128_g11_rdna3(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    moe_wmma128_g11_body<IS_GU, HAS_XXS>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU, bool HAS_XXS>
__global__ void __launch_bounds__(256, HAS_XXS ? 1 : 2) k_moe_wmma128_g11_rdna35(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    moe_wmma128_g11_body<IS_GU, HAS_XXS>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// =================================================================================================
// 7B. Wave 4B: 100%-Active-Wave, 2-Barrier, Register-Prefetched BM=64 & BM=32 MoE Kernels
//     Eliminates the 50%-75% idle wave stall on wl64 (n in 33..64) & wl32/wl16 (n in 1..32),
//     fits FULL sX[BM][64] + sW[128][64] + IQ2_XXS HG LUT in 24-28 KiB LDS (ONLY 2 barriers/stage!),
//     and halves VGPR pressure (acc[2][2]=32 VGPRs for BM=64, acc[2]=16 VGPRs for BM=32!).
// =================================================================================================
template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma64_g12(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 64, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    if (n <= 0) return;
    const int nrows = min(BM, n);

    uint64_t body_off; uint32_t dn_off;
    memcpy(&body_off, ex_raw + (size_t)e * 16, 8);
    memcpy(&dn_off, ex_raw + (size_t)e * 16 + 8, 4);
    const int gate_code = (int)ex_raw[(size_t)e * 16 + 12];
    const int up_raw    = (int)ex_raw[(size_t)e * 16 + 15];
    const int up_code   = up_raw ? up_raw : gate_code;
    const int dn_code   = (int)ex_raw[(size_t)e * 16 + 13];
    const size_t gate_rb = gguf_row_bytes(gate_code, MOE_D);
    const size_t up_rb   = gguf_row_bytes(up_code, MOE_D);
    const size_t dn_rb   = gguf_row_bytes(dn_code, MOE_D);

    // 16 KiB sW + 8 KiB full sX[64][64] + 4 KiB HG LUT + 128 B ssign + 256 B s_row = 28.4 KiB < 32 KiB!
    __shared__ __align__(16) _Float16 sW[BN][BK];
    __shared__ __align__(16) _Float16 sX[BM][BK];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;  // 4 W-row waves (32 W-rows) x 2 token waves (32 tokens)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr0 = tid >> 3, xc = tid & 7;
    const int xr1 = xr0 + 32;
    const int xswz = (xc ^ (xr0 & 7)) * 8;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) { init_iq2xxs_hg(sgrid_h); init_sign16_h2(ssign16); }
    if (tid < BM) {
        const int ml = min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    hy4_sync_lds();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc0 = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr0] * MOE_D) + xc;
    const uint4* xsrc1 = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr1] * MOE_D) + xc;

    const bool on = 32 * wn < nrows;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    f8_t acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt] = f8_zero();

    auto put_wt64 = [&](int s) {
        uint4 w0, w1, w2, w3;
        decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    constexpr int NS = MOE_D / BK;
    uint4 x0 = xsrc0[0], x1 = xsrc1[0];
    put_wt64(0);
    *reinterpret_cast<uint4*>(&sX[xr0][xswz]) = x0;
    *reinterpret_cast<uint4*>(&sX[xr1][xswz]) = x1;
    hy4_sync_lds();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        if (sn < NS) {
            x0 = xsrc0[8 * sn];
            x1 = xsrc1[8 * sn];
        }
        if (on) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int koff = ((2 * q + hi) ^ l16_swz) * 8;
                const h8_t A0 = ld_h8(&sW[ar0][koff]), A1 = ld_h8(&sW[ar1][koff]);
                const h8_t B0 = ld_h8(&sX[br0][koff]), B1 = ld_h8(&sX[br1][koff]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
            }
        }
        if (sn < NS) {
            hy4_sync_lds();
            put_wt64(sn);
            *reinterpret_cast<uint4*>(&sX[xr0][xswz]) = x0;
            *reinterpret_cast<uint4*>(&sX[xr1][xswz]) = x1;
            hy4_sync_lds();
        }
    }

    if (on) {
        if constexpr (IS_GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r = 32 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = base + r;
                        const uint32_t pk0 = pack_f32_h2(swiglu_hy4(acc[mt][nt][0], acc[mt][nt][1]),
                                                         swiglu_hy4(acc[mt][nt][2], acc[mt][nt][3]));
                        const uint32_t pk1 = pack_f32_h2(swiglu_hy4(acc[mt][nt][4], acc[mt][nt][5]),
                                                         swiglu_hy4(acc[mt][nt][6], acc[mt][nt][7]));
                        *reinterpret_cast<uint2*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = make_uint2(pk0, pk1);
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r = 32 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = pairs[base + r];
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
    (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__device__ __forceinline__ void moe_wmma64_g11_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 64, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    if (n <= 0) return;
    const int nrows = min(BM, n);

    uint64_t body_off; uint32_t dn_off;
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
    __shared__ __align__(16) _Float16 sX[BM][BK];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr0 = tid >> 3, xc = tid & 7;
    const int xr1 = xr0 + 32;
    const int xswz = (xc ^ (xr0 & 7)) * 8;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) { init_iq2xxs_hg(sgrid_h); init_sign16_h2(ssign16); }
    if (tid < BM) {
        const int ml = min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    __syncthreads();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc0 = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr0] * MOE_D) + xc;
    const uint4* xsrc1 = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr1] * MOE_D) + xc;

    const bool on = 32 * wn < nrows;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    f8_t acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt] = f8_zero();

    auto put_wt64 = [&](int s) {
        uint4 w0, w1, w2, w3;
        decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    auto ld16 = [&](const _Float16* row_ptr, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(row_ptr + ((2 * q + 0) ^ l16_swz) * 8);
        const uint4 u1 = *reinterpret_cast<const uint4*>(row_ptr + ((2 * q + 1) ^ l16_swz) * 8);
        return pack_h16(u0, u1);
    };

    constexpr int NS = MOE_D / BK;
    uint4 x0 = xsrc0[0], x1 = xsrc1[0];
    *reinterpret_cast<uint4*>(&sX[xr0][xswz]) = x0;
    *reinterpret_cast<uint4*>(&sX[xr1][xswz]) = x1;
    __builtin_amdgcn_sched_barrier(0);
    put_wt64(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        if (sn < NS) {
            x0 = xsrc0[8 * sn];
            x1 = xsrc1[8 * sn];
        }
        if (on) {
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const h16_t A0 = ld16(sW[ar0], q), A1 = ld16(sW[ar1], q);
                const h16_t B0 = ld16(sX[br0], q), B1 = ld16(sX[br1], q);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, acc[1][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (sn < NS) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sX[xr0][xswz]) = x0;
            *reinterpret_cast<uint4*>(&sX[xr1][xswz]) = x1;
            __builtin_amdgcn_sched_barrier(0);
            put_wt64(sn);
            __syncthreads();
        }
    }

    if (on) {
        if constexpr (IS_GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    float hv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gt = acc[mt][nt][i];
                        const float up = __int_as_float(__builtin_amdgcn_permlanex16(
                            __float_as_int(gt), __float_as_int(gt), 0x76543210u, 0xfedcba98u, false, false));
                        hv[i] = swiglu_hy4(gt, up);
                    }
                    const int r = 32 * wn + 16 * nt + l16;
                    if (hi == 0 && r < nrows) {
                        const int pid = base + r;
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
                for (int nt = 0; nt < 2; ++nt) {
                    const int r = 32 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const int pid = pairs[base + r];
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
    (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma64_g11_rdna3(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    moe_wmma64_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma64_g11_rdna35(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    moe_wmma64_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// BM=32 x BN=128 x BK=64: ALL 8 waves active (8 W-row waves x 16 W-rows), acc[2] = 16 VGPRs, 24.3 KiB LDS -> 2-3 CTAs/CU!
template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma32_g12(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 32, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    if (n <= 0) return;
    const int nrows = min(BM, n);

    uint64_t body_off; uint32_t dn_off;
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
    __shared__ __align__(16) _Float16 sX[BM][BK];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wm = tid >> 5;  // ALL 8 waves active: 16 W-rows each!
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr = tid >> 3, xc = tid & 7;
    const int xswz = (xc ^ (xr & 7)) * 8;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) { init_iq2xxs_hg(sgrid_h); init_sign16_h2(ssign16); }
    if (tid < BM) {
        const int ml = min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    hy4_sync_lds();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr] * MOE_D) + xc;

    const bool has_t1 = nrows > 16;
    const int ar0 = 16 * wm + l16;
    const int br0 = l16, br1 = l16 + 16;

    f8_t acc0 = f8_zero(), acc1 = f8_zero();

    auto put_wt64 = [&](int s) {
        uint4 w0, w1, w2, w3;
        decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    constexpr int NS = MOE_D / BK;
    uint4 x0 = xsrc[0];
    put_wt64(0);
    *reinterpret_cast<uint4*>(&sX[xr][xswz]) = x0;
    hy4_sync_lds();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        if (sn < NS) {
            x0 = xsrc[8 * sn];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            const h8_t A0 = ld_h8(&sW[ar0][koff]);
            const h8_t B0 = ld_h8(&sX[br0][koff]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc0);
            if (has_t1) {
                const h8_t B1 = ld_h8(&sX[br1][koff]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc1);
            }
        }
        if (sn < NS) {
            hy4_sync_lds();
            put_wt64(sn);
            *reinterpret_cast<uint4*>(&sX[xr][xswz]) = x0;
            hy4_sync_lds();
        }
    }

    auto store_t = [&](int r, const f8_t& a) {
        if (r >= nrows) return;
        if constexpr (IS_GU) {
            const int pid = base + r;
            const uint32_t pk0 = pack_f32_h2(swiglu_hy4(a[0], a[1]), swiglu_hy4(a[2], a[3]));
            const uint32_t pk1 = pack_f32_h2(swiglu_hy4(a[4], a[5]), swiglu_hy4(a[6], a[7]));
            *reinterpret_cast<uint2*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 8 * wm + 4 * hi) = make_uint2(pk0, pk1);
        } else {
            const int pid = pairs[base + r];
            const float wt = topk_w[pid];
            const int col = fb * 128 + 16 * wm + 8 * hi;
            float4* d4 = reinterpret_cast<float4*>(y_out + (size_t)pid * MOE_D + col);
            d4[0] = make_float4(a[0] * wt, a[1] * wt, a[2] * wt, a[3] * wt);
            d4[1] = make_float4(a[4] * wt, a[5] * wt, a[6] * wt, a[7] * wt);
        }
    };
    store_t(l16, acc0);
    if (has_t1) store_t(16 + l16, acc1);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__device__ __forceinline__ void moe_wmma32_g11_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BM = 32, BN = 128, BK = 64;
    const int wi = (int)blockIdx.y;
    if (wi >= *wcnt_p) return;
    const int e = wl_e[wi];
    const int n = cnt[e], base = off[e];
    if (n <= 0) return;
    const int nrows = min(BM, n);

    uint64_t body_off; uint32_t dn_off;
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
    __shared__ __align__(16) _Float16 sX[BM][BK];
    __shared__ __align__(16) uint4 sgrid_h[256];
    __shared__ __align__(16) uint2 ssign16[16];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wm = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int xr = tid >> 3, xc = tid & 7;
    const int xswz = (xc ^ (xr & 7)) * 8;

    const bool any_xxs = IS_GU ? (gate_code == FMT_G_IQ2_XXS || up_code == FMT_G_IQ2_XXS) : (dn_code == FMT_G_IQ2_XXS);
    if (any_xxs) { init_iq2xxs_hg(sgrid_h); init_sign16_h2(ssign16); }
    if (tid < BM) {
        const int ml = min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    __syncthreads();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 64 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 64 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 128 + ur) * dn_rb);
    const uint4* xsrc = reinterpret_cast<const uint4*>(z_or_h2 + (size_t)s_row[xr] * MOE_D) + xc;

    const bool has_t1 = nrows > 16;
    const int ar0 = 16 * wm + l16;
    const int br0 = l16, br1 = l16 + 16;

    f8_t acc0 = f8_zero(), acc1 = f8_zero();

    auto put_wt64 = [&](int s) {
        uint4 w0, w1, w2, w3;
        decode_sub32_fp16_u4_rt(my_code, wrow, s >> 2, 2 * (s & 3) + uj, w0, w1, w2, w3,
                                any_xxs ? sgrid_h : nullptr, any_xxs ? ssign16 : nullptr);
        const int c0 = 4 * uj;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 0) ^ ur_swz) * 8]) = w0;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 1) ^ ur_swz) * 8]) = w1;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 2) ^ ur_swz) * 8]) = w2;
        *reinterpret_cast<uint4*>(&sW[ur][((c0 + 3) ^ ur_swz) * 8]) = w3;
    };

    auto ld16 = [&](const _Float16* row_ptr, int q) -> h16_t {
        const uint4 u0 = *reinterpret_cast<const uint4*>(row_ptr + ((2 * q + 0) ^ l16_swz) * 8);
        const uint4 u1 = *reinterpret_cast<const uint4*>(row_ptr + ((2 * q + 1) ^ l16_swz) * 8);
        return pack_h16(u0, u1);
    };

    constexpr int NS = MOE_D / BK;
    uint4 x0 = xsrc[0];
    put_wt64(0);
    *reinterpret_cast<uint4*>(&sX[xr][xswz]) = x0;
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const int sn = s + 1;
        if (sn < NS) {
            x0 = xsrc[8 * sn];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const h16_t A0 = ld16(sW[ar0], q);
            const h16_t B0 = ld16(sX[br0], q);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, acc0);
            if (has_t1) {
                const h16_t B1 = ld16(sX[br1], q);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, acc1);
            }
        }
        if (sn < NS) {
            __syncthreads();
            put_wt64(sn);
            *reinterpret_cast<uint4*>(&sX[xr][xswz]) = x0;
            __syncthreads();
        }
    }

    auto store_t = [&](int r, const f8_t& a) {
        if constexpr (IS_GU) {
            float hv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gt = a[i];
                const float up = __int_as_float(__builtin_amdgcn_permlanex16(
                    __float_as_int(gt), __float_as_int(gt), 0x76543210u, 0xfedcba98u, false, false));
                hv[i] = swiglu_hy4(gt, up);
            }
            if (hi == 0 && r < nrows) {
                const int pid = base + r;
                uint32_t hw[4] = {
                    pack_f32_h2(hv[0], hv[1]), pack_f32_h2(hv[2], hv[3]),
                    pack_f32_h2(hv[4], hv[5]), pack_f32_h2(hv[6], hv[7])
                };
                *reinterpret_cast<uint4*>(h2_out + (size_t)pid * MOE_D + fb * 64 + 8 * wm) =
                    make_uint4(hw[0], hw[1], hw[2], hw[3]);
            }
        } else {
            if (r < nrows) {
                const int pid = pairs[base + r];
                const float wt = topk_w[pid];
                float* dst = y_out + (size_t)pid * MOE_D + fb * 128 + 16 * wm + hi;
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[2 * i] = a[i] * wt;
            }
        }
    };
    store_t(l16, acc0);
    if (has_t1) store_t(16 + l16, acc1);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma32_g11_rdna3(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    moe_wmma32_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU>
__global__ void __launch_bounds__(256, 2) k_moe_wmma32_g11_rdna35(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const __half* __restrict__ z_or_h2, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wcnt_p, __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    moe_wmma32_g11_body<IS_GU>(sec4, ex_raw, z_or_h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)z_or_h2; (void)topk_w; (void)cnt; (void)off; (void)pairs; (void)wl_e; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

// =================================================================================================
// 7C. Wave 5B: Q8_G128 Native INT8 WMMA Grouped MoE Prefill (BN=64 x BK=128 x BM={128, 64, 32})
//     - ONLY 12 K-stages = 24 barriers total (4x fewer barriers than FP16 k_moe_wmma128!)
//     - Unlocks 383 TOPS (RDNA4) / 206 TOPS (RDNA3) / 119 TOPS (RDNA3.5) with 0 VGPR spills!
//     - Bit-exact zero-rescale Q3_K + 2x-range-filled IQ2_XXS (0 LDS codebook!) + exact g128 all fmts.
//     - Reuses dead qa_h (Tc * 73,728 B) for z_q8/z_d + h2_q8/h2_d (Tc * 26,928 B -> 0 extra VRAM!).
// =================================================================================================
__global__ void __launch_bounds__(256) k_quant_moe_x_g128(
    const __half* __restrict__ X, int8_t* __restrict__ Xq, float* __restrict__ Xd,
    const int* __restrict__ m_dev, int M_max) {
    const int lim = m_dev ? min(*m_dev, M_max) : M_max;
    const int tid = (int)threadIdx.x;
    const int g = (int)blockIdx.y * 8 + (tid >> 5);  // blockIdx.y in {0, 1} -> 12 groups/row (MOE_D = 1536), grid.y <= 2!
    if (g >= 12) return;
    const int lane = tid & 31;
    for (int m = (int)blockIdx.x; m < lim; m += (int)gridDim.x) {
        const size_t base = (size_t)m * MOE_D + (size_t)g * 128 + (size_t)lane * 4;
        const uint2 u = *reinterpret_cast<const uint2*>(X + base);
        float f0, f1, f2, f3;
        h2_unpack(u.x, f0, f1);
        h2_unpack(u.y, f2, f3);
        float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 16));
        const float d = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int v0 = max(-127, min(127, __float2int_rn(f0 * inv)));
        const int v1 = max(-127, min(127, __float2int_rn(f1 * inv)));
        const int v2 = max(-127, min(127, __float2int_rn(f2 * inv)));
        const int v3 = max(-127, min(127, __float2int_rn(f3 * inv)));
        const uint32_t pk = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                            ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
        *reinterpret_cast<uint32_t*>(Xq + base) = pk;
        if (lane == 0) Xd[(size_t)m * 12 + g] = d;
    }
}

// 4 consecutive lanes (sub = tid & 3) cooperatively decode one 128-weight group to Q8_G128 (0 LDS, 8 VGPRs!).
__device__ __forceinline__ void decode_moe_sub32_to_i8_g128(
    int code, const uint8_t* __restrict__ wrow, int sb, int ib, uint32_t (&q8)[8], float& wd) {
    float s0 = 0.f, s1 = 0.f, m0 = 0.f, m1 = 0.f;
    if (code == FMT_G_Q3_K) {
        RawSub32<FMT_G_Q3_K> r;
        prefetch_sub32<FMT_G_Q3_K>(wrow, sb, ib, r);
        decode_sub32_i8<FMT_G_Q3_K>(r, q8, s0, s1, m0, m1);
        wd = s0;  // bit-exact zero-rescale across all 256 weights!
        return;
    }
    if (code == FMT_G_IQ2_XXS)      { RawSub32<FMT_G_IQ2_XXS> r; prefetch_sub32<FMT_G_IQ2_XXS>(wrow, sb, ib, r); decode_sub32_i8<FMT_G_IQ2_XXS>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_IQ2_S)   { RawSub32<FMT_G_IQ2_S> r;   prefetch_sub32<FMT_G_IQ2_S>(wrow, sb, ib, r);   decode_sub32_i8<FMT_G_IQ2_S>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_Q2_K)    { RawSub32<FMT_G_Q2_K> r;    prefetch_sub32<FMT_G_Q2_K>(wrow, sb, ib, r);    decode_sub32_i8<FMT_G_Q2_K>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_Q4_K)    { RawSub32<FMT_G_Q4_K> r;    prefetch_sub32<FMT_G_Q4_K>(wrow, sb, ib, r);    decode_sub32_i8<FMT_G_Q4_K>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_Q6_K)    { RawSub32<FMT_G_Q6_K> r;    prefetch_sub32<FMT_G_Q6_K>(wrow, sb, ib, r);    decode_sub32_i8<FMT_G_Q6_K>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_Q8_0)    { RawSub32<FMT_G_Q8_0> r;    prefetch_sub32<FMT_G_Q8_0>(wrow, sb, ib, r);    decode_sub32_i8<FMT_G_Q8_0>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_IQ3_XXS) { RawSub32<FMT_G_IQ3_XXS> r; prefetch_sub32<FMT_G_IQ3_XXS>(wrow, sb, ib, r); decode_sub32_i8<FMT_G_IQ3_XXS>(r, q8, s0, s1, m0, m1); }
    else if (code == FMT_G_IQ4_XS)  { RawSub32<FMT_G_IQ4_XS> r;  prefetch_sub32<FMT_G_IQ4_XS>(wrow, sb, ib, r);  decode_sub32_i8<FMT_G_IQ4_XS>(r, q8, s0, s1, m0, m1); }
    else {
        float wf[32], am = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float tmp[8];
            gq::decode_8_f32_sw(code, wrow, sb, ib * 4 + l, tmp);
#pragma unroll
            for (int u = 0; u < 8; ++u) { wf[l * 8 + u] = tmp[u]; am = fmaxf(am, fabsf(tmp[u])); }
        }
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        wd = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int v0 = max(-127, min(127, __float2int_rn(wf[4 * k + 0] * inv)));
            const int v1 = max(-127, min(127, __float2int_rn(wf[4 * k + 1] * inv)));
            const int v2 = max(-127, min(127, __float2int_rn(wf[4 * k + 2] * inv)));
            const int v3 = max(-127, min(127, __float2int_rn(wf[4 * k + 3] * inv)));
            q8[k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                    ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
        }
        return;
    }
    // Fast 8-VGPR in-place g128 rescale for all remaining fast formats (handles s0!=s1 & m0/m1 cleanly!)
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float sc = (k < 4) ? s0 : s1;
        const float mn = (k < 4) ? m0 : m1;
        const uint32_t w = q8[k];
        am = fmaxf(am, fabsf(fmaf((float)(int8_t)(w & 0xFFu), sc, mn)));
        am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 8) & 0xFFu), sc, mn)));
        am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 16) & 0xFFu), sc, mn)));
        am = fmaxf(am, fabsf(fmaf((float)(int8_t)((w >> 24) & 0xFFu), sc, mn)));
    }
    am = fmaxf(am, __shfl_xor(am, 1));
    am = fmaxf(am, __shfl_xor(am, 2));
    wd = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float sc = (k < 4) ? s0 : s1;
        const float mn = (k < 4) ? m0 : m1;
        const uint32_t w = q8[k];
        const int v0 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)(w & 0xFFu), sc, mn) * inv)));
        const int v1 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 8) & 0xFFu), sc, mn) * inv)));
        const int v2 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 16) & 0xFFu), sc, mn) * inv)));
        const int v3 = max(-127, min(127, __float2int_rn(fmaf((float)(int8_t)((w >> 24) & 0xFFu), sc, mn) * inv)));
        q8[k] = (uint32_t)(uint8_t)(int8_t)v0 | ((uint32_t)(uint8_t)(int8_t)v1 << 8) |
                ((uint32_t)(uint8_t)(int8_t)v2 << 16) | ((uint32_t)(uint8_t)(int8_t)v3 << 24);
    }
}

template <bool IS_GU, int BM, bool IS_G12>
__device__ __forceinline__ void moe_i8_g128_body(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off,
    const int* __restrict__ pairs, const int* __restrict__ wl_e,
    const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    constexpr int BN = 64, BK = 128, NS = MOE_D / BK;  // 12 stages!
    constexpr int MT_N = (BM == 128) ? 2 : 1;          // 16-row W tiles per wave
    constexpr int NT_N = (BM >= 64)  ? 2 : 1;          // 16-tok X tiles per wave
    constexpr int W_STRIDE = 16 * MT_N;                // 32 (BM=128) or 16 (BM=64/32)
    constexpr int T_STRIDE = 16 * NT_N;                // 32 (BM=128/64) or 16 (BM=32)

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

    // 25.25 KiB (BM=128) / 16.5 KiB (BM=64) / 12.25 KiB (BM=32) -> 2-4 CTAs/CU, ZERO LDS codebook!
    __shared__ __align__(16) int8_t sW[BN][BK];
    __shared__ __align__(16) int8_t sX[BM][BK];
    __shared__ __align__(16) float  sWd[BN];
    __shared__ __align__(16) float  sXd[BM];
    __shared__ int s_row[BM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = (BM == 128) ? (wave & 1) : (wave & 3);
    const int wn = (BM == 128) ? (wave >> 1) : (wave >> 2);
    const int l16 = lane & 15, hi = lane >> 4;
    const int lswz11 = l16 & 7;
    const int ur = tid >> 2, sub = tid & 3;    // 64 W rows x 4 sub-blocks of 32
    const int xr0 = tid >> 3, xc16 = tid & 7;  // 32 X rows x 8 uint4 chunks

    if (tid < BM) {
        const int ml = m0 + min(tid, nrows - 1);
        s_row[tid] = IS_GU ? (pairs[base + ml] >> 4) : (base + ml);
    }
    if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

    const int fb = (int)blockIdx.x;
    const int my_code = IS_GU ? ((ur & 1) ? up_code : gate_code) : dn_code;
    const uint8_t* wrow = IS_GU
        ? (sec4 + body_off + ((ur & 1) ? ((size_t)MOE_D * gate_rb + (size_t)(fb * 32 + (ur >> 1)) * up_rb)
                                       : ((size_t)(fb * 32 + (ur >> 1)) * gate_rb)))
        : (sec4 + body_off + (size_t)dn_off + (size_t)(fb * 64 + ur) * dn_rb);

    const bool on = T_STRIDE * wn < nrows;
    const int ar0 = W_STRIDE * wm + l16;
    const int br0 = T_STRIDE * wn + l16;

    f8_t acc[MT_N][NT_N];
#pragma unroll
    for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT_N; ++nt) acc[mt][nt] = f8_zero();

    auto store_u4 = [](int8_t* dst_row, int row, int c16, uint4 v) {
        if constexpr (IS_G12) {
            store_u4_swz_g12(dst_row, row, c16, v);
        } else {
            *reinterpret_cast<uint4*>(dst_row + (c16 ^ (row & 7)) * 16) = v;
        }
    };

    auto load_stage = [&](int s) {
        uint32_t q8[8];
        float wd = 0.0f;
        decode_moe_sub32_to_i8_g128(my_code, wrow, s >> 1, 4 * (s & 1) + sub, q8, wd);
        store_u4(sW[ur], ur, 2 * sub + 0, make_uint4(q8[0], q8[1], q8[2], q8[3]));
        store_u4(sW[ur], ur, 2 * sub + 1, make_uint4(q8[4], q8[5], q8[6], q8[7]));
        if (sub == 0) sWd[ur] = wd;
#pragma unroll
        for (int rb = 0; rb < BM; rb += 32) {
            const int row = rb + xr0;
            const uint4 xv = *reinterpret_cast<const uint4*>(xq + (size_t)s_row[row] * MOE_D + s * BK + xc16 * 16);
            store_u4(sX[row], row, xc16, xv);
        }
        if (tid < BM) sXd[tid] = xd[(size_t)s_row[tid] * NS + s];
    };

    load_stage(0);
    if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        if (on) {
            i8_t ic[MT_N][NT_N];
#pragma unroll
            for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT_N; ++nt) ic[mt][nt] = i8_zero();
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if constexpr (IS_G12) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int koff = ((2 * q + hi) ^ l16) * 8;
                    i2_t A[MT_N], B[NT_N];
#pragma unroll
                    for (int mt = 0; mt < MT_N; ++mt) A[mt] = ld_i2(&sW[ar0 + 16 * mt][koff]);
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) B[nt] = ld_i2(&sX[br0 + 16 * nt][koff]);
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt)
#pragma unroll
                        for (int mt = 0; mt < MT_N; ++mt)
                            ic[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A[mt], true, B[nt], ic[mt][nt], false);
#endif
                } else {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
                    const int koff = (q ^ lswz11) * 16;
                    i4_t A[MT_N], B[NT_N];
#pragma unroll
                    for (int mt = 0; mt < MT_N; ++mt) A[mt] = ld_i4(&sW[ar0 + 16 * mt][koff]);
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) B[nt] = ld_i4(&sX[br0 + 16 * nt][koff]);
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt)
#pragma unroll
                        for (int mt = 0; mt < MT_N; ++mt)
                            ic[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A[mt], true, B[nt], ic[mt][nt], false);
#endif
                }
            }
            float xds[NT_N];
#pragma unroll
            for (int nt = 0; nt < NT_N; ++nt) xds[nt] = sXd[br0 + 16 * nt];
#pragma unroll
            for (int mt = 0; mt < MT_N; ++mt) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float wd = sWd[W_STRIDE * wm + 16 * mt + (IS_G12 ? (8 * hi + r) : (2 * r + hi))];
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt)
                        acc[mt][nt][r] = fmaf((float)ic[mt][nt][r], wd * xds[nt], acc[mt][nt][r]);
                }
            }
        }
        if (s + 1 < NS) {
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
            load_stage(s + 1);
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
        }
    }

    if (on) {
        if constexpr (IS_GU) {
            if constexpr (IS_G12) {
#pragma unroll
                for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) {
                        const int r = T_STRIDE * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const int pid = base + m0 + r;
                            const uint32_t pk0 = pack_f32_h2(swiglu_hy4(acc[mt][nt][0], acc[mt][nt][1]),
                                                             swiglu_hy4(acc[mt][nt][2], acc[mt][nt][3]));
                            const uint32_t pk1 = pack_f32_h2(swiglu_hy4(acc[mt][nt][4], acc[mt][nt][5]),
                                                             swiglu_hy4(acc[mt][nt][6], acc[mt][nt][7]));
                            *reinterpret_cast<uint2*>(h2_out + (size_t)pid * MOE_D + fb * 32 + (W_STRIDE >> 1) * wm + 8 * mt + 4 * hi) = make_uint2(pk0, pk1);
                        }
                    }
            } else {
#pragma unroll
                for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) {
                        float hv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float gt = acc[mt][nt][i];
                            const float up = __int_as_float(__builtin_amdgcn_permlanex16(
                                __float_as_int(gt), __float_as_int(gt), 0x76543210u, 0xfedcba98u, false, false));
                            hv[i] = swiglu_hy4(gt, up);
                        }
                        const int r = T_STRIDE * wn + 16 * nt + l16;
                        if (hi == 0 && r < nrows) {
                            const int pid = base + m0 + r;
                            *reinterpret_cast<uint4*>(h2_out + (size_t)pid * MOE_D + fb * 32 + (W_STRIDE >> 1) * wm + 8 * mt) =
                                make_uint4(pack_f32_h2(hv[0], hv[1]), pack_f32_h2(hv[2], hv[3]),
                                           pack_f32_h2(hv[4], hv[5]), pack_f32_h2(hv[6], hv[7]));
                        }
                    }
            }
        } else {
            if constexpr (IS_G12) {
#pragma unroll
                for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) {
                        const int r = T_STRIDE * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const int pid = pairs[base + m0 + r];
                            const float wt = topk_w[pid];
                            const int col = fb * 64 + W_STRIDE * wm + 16 * mt + 8 * hi;
                            float4* d4 = reinterpret_cast<float4*>(y_out + (size_t)pid * MOE_D + col);
                            d4[0] = make_float4(acc[mt][nt][0] * wt, acc[mt][nt][1] * wt, acc[mt][nt][2] * wt, acc[mt][nt][3] * wt);
                            d4[1] = make_float4(acc[mt][nt][4] * wt, acc[mt][nt][5] * wt, acc[mt][nt][6] * wt, acc[mt][nt][7] * wt);
                        }
                    }
            } else {
#pragma unroll
                for (int mt = 0; mt < MT_N; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT_N; ++nt) {
                        const int r = T_STRIDE * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const int pid = pairs[base + m0 + r];
                            const float wt = topk_w[pid];
                            float* dst = y_out + (size_t)pid * MOE_D + fb * 64 + W_STRIDE * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) dst[2 * i] = acc[mt][nt][i] * wt;
                        }
                    }
            }
        }
    }
#else
    (void)sec4; (void)ex_raw; (void)xq; (void)xd; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU, int BM>
__global__ void __launch_bounds__(256, 2) k_moe_i8_g128_g12(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
    const int* __restrict__ wl_e, const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    moe_i8_g128_body<IS_GU, BM, true>(sec4, ex_raw, xq, xd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)xq; (void)xd; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU, int BM>
__global__ void __launch_bounds__(256, 2) k_moe_i8_g128_g11_rdna3(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
    const int* __restrict__ wl_e, const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    moe_i8_g128_body<IS_GU, BM, false>(sec4, ex_raw, xq, xd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)xq; (void)xd; (void)topk_w; (void)cnt; (void)off; (void)pairs;
    (void)wl_e; (void)wl_ty; (void)wcnt_p; (void)h2_out; (void)y_out;
#endif
}

template <bool IS_GU, int BM>
__global__ void __launch_bounds__(256, 2) k_moe_i8_g128_g11_rdna35(
    const uint8_t* __restrict__ sec4, const uint8_t* __restrict__ ex_raw,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ topk_w,
    const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
    const int* __restrict__ wl_e, const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
    __half* __restrict__ h2_out, float* __restrict__ y_out) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    moe_i8_g128_body<IS_GU, BM, false>(sec4, ex_raw, xq, xd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2_out, y_out);
#else
    (void)sec4; (void)ex_raw; (void)xq; (void)xd; (void)topk_w; (void)cnt; (void)off; (void)pairs;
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

inline bool dense_f16_predeq_env_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_DENSE_F16_PREDEQ");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 1;
    }
    return v != 0;
}

inline bool arch_supports_dense_f16_predeq() {
    if (!dense_f16_predeq_env_enabled() || !gq::gq_wmma_env_enabled()) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    return arch == gq::HipArch::Rdna4 || arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35;
}

inline int& moe_gguf_has_xxs() {
    static int v = 1;
    return v;
}

inline bool moe_xxs_lut_env_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_MOE_XXS_LUT");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 0;  // Default 0: exact 32,768 B LDS (2 CTAs/CU) beats 36.1 KiB LUT by -185 ms on Strix IQ2_XXS!
    }
    return v != 0;
}

template <int FMT>
inline bool launch_dense_f16_predeq_t(hipStream_t s, const void* W, int N, int K,
                                      const __half* X, __half* w16_scratch, size_t w16_bytes, float* Y, int M) {
    if (!arch_supports_dense_f16_predeq() || (K & 63) != 0 || K < 64) return false;
    if constexpr (FMT != FMT_G_Q8_0 && FMT != FMT_G_BF16 && FMT != FMT_G_F16) {
        if ((K & 255) != 0) return false;
    }
    const __half* W16_use = nullptr;
    int ldW = K;
    if constexpr (FMT == FMT_G_F16) {
        if (M < 128) return false;
        W16_use = reinterpret_cast<const __half*>(W);
    } else {
        if (M < 256 || !w16_scratch || w16_bytes < (size_t)N * (size_t)K * sizeof(__half)) return false;
        // Break power-of-2 L1D/L2/MALL/DRAM channel aliasing (e.g. o_proj K=16384 = 32 KiB/row -> ldW=K+64 = +128 B/row!)
        if ((K & 4095) == 0 && w16_bytes >= (size_t)N * (size_t)(K + 64) * sizeof(__half)) ldW = K + 64;
        const int total_sub = N * (K >> 5);
        hipLaunchKernelGGL((k_dequant_w_f16<FMT>), dim3((total_sub + 255) / 256), dim3(256), 0, s,
                           (const uint8_t*)W, w16_scratch, N, K, ldW);
        W16_use = w16_scratch;
    }
    const gq::HipArch arch = gq::hip_device_arch();
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const unsigned blocks = (unsigned)(grid_m * grid_n);
    // Strict per-arch L2/MALL tile-swizzle sizing:
    // - M-grouped (grid_n >= grid_m, e.g. linear_gate, q_b): keep X group resident in L2 (RDNA4/RDNA3=8 -> 6 MiB in 8 MiB L2; RDNA3.5=4 -> 3 MiB in 4 MiB L2!)
    // - N-grouped (grid_n < grid_m, e.g. o_proj K=16384): hold W16 tiles in MALL (RDNA4=8 -> 32 MiB; RDNA3=12 -> 48 MiB; RDNA3.5=6 -> 24 MiB)
    const size_t tile_bytes = (size_t)128 * (size_t)K * sizeof(__half);
    const size_t l3_n = (arch == gq::HipArch::Rdna4) ? ((size_t)32 << 20)
                      : (arch == gq::HipArch::Rdna3) ? ((size_t)48 << 20)
                                                     : ((size_t)24 << 20);
    int group_sz = 0;
    if (grid_n < grid_m) {
        const int gn = (int)std::max<size_t>(4u, std::min<size_t>((size_t)grid_n, l3_n / tile_bytes));
        group_sz = -gn;
    } else {
        group_sz = (arch == gq::HipArch::Rdna35) ? 4 : 8;
    }
    auto& st = hip_v2_stats();
    st.wmma128_dense_f16_predeq.fetch_add(1, std::memory_order_relaxed);
    st.wmma128_dense_fp16.fetch_add(1, std::memory_order_relaxed);
    if (arch == gq::HipArch::Rdna4) {
        hipLaunchKernelGGL(k_gemm_f16_g12, dim3(blocks), dim3(256), 0, s, W16_use, N, K, ldW, X, Y, M, grid_m, grid_n, group_sz);
        return true;
    }
    if (arch == gq::HipArch::Rdna3) {
        hipLaunchKernelGGL(k_gemm_f16_g11_rdna3, dim3(blocks), dim3(256), 0, s, W16_use, N, K, ldW, X, Y, M, grid_m, grid_n, group_sz);
        return true;
    }
    hipLaunchKernelGGL(k_gemm_f16_g11_rdna35, dim3(blocks), dim3(256), 0, s, W16_use, N, K, ldW, X, Y, M, grid_m, grid_n, group_sz);
    return true;
}

inline bool linear_f16_predeq_wmma128_gguf(hipStream_t s, int fmt, const void* W, int N, int K,
                                           const __half* X, __half* w16_scratch, size_t w16_bytes, float* Y, int M) {
    if (!arch_supports_dense_f16_predeq()) return false;
    switch (fmt) {
        case FMT_G_IQ2_XXS: return launch_dense_f16_predeq_t<FMT_G_IQ2_XXS>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_IQ2_S:   return launch_dense_f16_predeq_t<FMT_G_IQ2_S>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_Q2_K:    return launch_dense_f16_predeq_t<FMT_G_Q2_K>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_Q3_K:    return launch_dense_f16_predeq_t<FMT_G_Q3_K>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_Q8_0:    return launch_dense_f16_predeq_t<FMT_G_Q8_0>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_BF16:    return launch_dense_f16_predeq_t<FMT_G_BF16>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_F16:     return launch_dense_f16_predeq_t<FMT_G_F16>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_Q4_K:    return launch_dense_f16_predeq_t<FMT_G_Q4_K>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_Q6_K:    return launch_dense_f16_predeq_t<FMT_G_Q6_K>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_IQ3_XXS: return launch_dense_f16_predeq_t<FMT_G_IQ3_XXS>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        case FMT_G_IQ4_XS:  return launch_dense_f16_predeq_t<FMT_G_IQ4_XS>(s, W, N, K, X, w16_scratch, w16_bytes, Y, M);
        default: return false;
    }
}

// Opt-in only (Rule-2 rejected for default-ON: 1-term g128 INT8 activation quant degrades real-text Golden-36 KLD 3.5x-4.2x).
inline bool preq8_dense_env_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_PREQ8_DENSE");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 0;
    }
    return v != 0;
}

inline bool preq8_moe_env_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_PREQ8_MOE");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 0;
    }
    return v != 0;
}

inline bool arch_supports_preq8_dense() {
    if (!preq8_dense_env_enabled() || !gq::gq_wmma_env_enabled()) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    return arch == gq::HipArch::Rdna4 || arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35;
}

inline bool arch_supports_preq8_moe() {
    if (!preq8_moe_env_enabled() || !gq::gq_wmma_env_enabled()) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    return arch == gq::HipArch::Rdna4 || arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35;
}

struct PreQ8Act {
    int8_t* Xq = nullptr;
    float* Xd = nullptr;
    int M = 0, K = 0;
    size_t used_bytes = 0;
};

inline size_t preq8_g128_bytes(int rows, int K) {
    auto al = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    return al((size_t)rows * (size_t)K) + al((size_t)rows * (size_t)(K >> 7) * sizeof(float));
}

inline PreQ8Act quantize_x_preq8(hipStream_t s, const __half* X, int M, int K, void* scratch, size_t scratch_bytes) {
    PreQ8Act pq{};
    if (!scratch || M <= 0 || K < 128 || (K & 127) != 0) return pq;
    const size_t need = preq8_g128_bytes(M, K);
    if (scratch_bytes < need) return pq;
    auto al = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
    const size_t xq_b = al((size_t)M * (size_t)K);
    pq.Xq = reinterpret_cast<int8_t*>(base);
    pq.Xd = reinterpret_cast<float*>(base + xq_b);
    pq.M = M;
    pq.K = K;
    pq.used_bytes = need;
    const int ng = K >> 7;
    hipLaunchKernelGGL(k_quant_x_q8_g128, dim3((ng + 7) / 8, M), dim3(256), 0, s, X, pq.Xq, pq.Xd, M, K);
    return pq;
}

template <int FMT>
inline bool launch_dense_preq8_t(hipStream_t s, const void* W, int N, int K, const PreQ8Act& pq,
                                 void* w_scratch, size_t w_scratch_bytes, float* Y) {
    if (!pq.Xq || !w_scratch || pq.K != K || (K & 127) != 0 || K < 128) return false;
    if constexpr (FMT != FMT_G_Q8_0) {
        if ((K & 255) != 0) return false;
    }
    const size_t w_need = preq8_g128_bytes(N, K);
    if (w_scratch_bytes < w_need) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    if (arch != gq::HipArch::Rdna4 && arch != gq::HipArch::Rdna3 && arch != gq::HipArch::Rdna35) return false;

    auto al = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    uint8_t* wb = reinterpret_cast<uint8_t*>(w_scratch);
    int8_t* Wq = reinterpret_cast<int8_t*>(wb);
    float* Wd = reinterpret_cast<float*>(wb + al((size_t)N * (size_t)K));
    const int ng = K >> 7;
    const int total_g = N * ng;
    hipLaunchKernelGGL((k_dequant_w_i8_g128<FMT>), dim3((total_g + 63) / 64), dim3(256), 0, s,
                       (const uint8_t*)W, Wq, Wd, N, K);

    const int M = pq.M;
    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 63) / 64;
    const unsigned blocks = (unsigned)(grid_m * grid_n);
    auto& st = hip_v2_stats();
    st.wmma128_dense_int8.fetch_add(1, std::memory_order_relaxed);
    if (arch == gq::HipArch::Rdna4) {
        hipLaunchKernelGGL(k_gemm_i8_g128_g12, dim3(blocks), dim3(256), 0, s, Wq, Wd, N, K, pq.Xq, pq.Xd, Y, M, grid_m, grid_n);
        return true;
    }
    if (arch == gq::HipArch::Rdna3) {
        hipLaunchKernelGGL(k_gemm_i8_g128_g11_rdna3, dim3(blocks), dim3(256), 0, s, Wq, Wd, N, K, pq.Xq, pq.Xd, Y, M, grid_m, grid_n);
        return true;
    }
    hipLaunchKernelGGL(k_gemm_i8_g128_g11_rdna35, dim3(blocks), dim3(256), 0, s, Wq, Wd, N, K, pq.Xq, pq.Xd, Y, M, grid_m, grid_n);
    return true;
}

inline bool linear_preq8_wmma128_gguf(hipStream_t s, int fmt, const void* W, int N, int K, const PreQ8Act& pq,
                                      void* w_scratch, size_t w_scratch_bytes, float* Y) {
    if (!arch_supports_preq8_dense()) return false;
    switch (fmt) {
        case FMT_G_IQ2_XXS: return launch_dense_preq8_t<FMT_G_IQ2_XXS>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_IQ2_S:   return launch_dense_preq8_t<FMT_G_IQ2_S>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_Q2_K:    return launch_dense_preq8_t<FMT_G_Q2_K>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_Q3_K:    return launch_dense_preq8_t<FMT_G_Q3_K>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_Q8_0:    return launch_dense_preq8_t<FMT_G_Q8_0>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_Q4_K:    return launch_dense_preq8_t<FMT_G_Q4_K>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_Q6_K:    return launch_dense_preq8_t<FMT_G_Q6_K>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_IQ3_XXS: return launch_dense_preq8_t<FMT_G_IQ3_XXS>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        case FMT_G_IQ4_XS:  return launch_dense_preq8_t<FMT_G_IQ4_XS>(s, W, N, K, pq, w_scratch, w_scratch_bytes, Y);
        default: return false;
    }
}

// Wave 5B: Full-layer Q8_G128 INT8 WMMA Grouped MoE Prefill (all buckets: wl16, wl32, wl64, wl128).
// Quantizes z once -> runs all GU buckets -> quantizes active h2 rows (0..off[512]) once -> runs all DN buckets!
inline bool moe_pf_i8_g128_all(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const float* topk_w, int M,
    const int* cnt, const int* off, const int* pairs,
    const int* wl16, const int* wl32, const int* wl64,
    const int* wl128_e, const int* wl128_ty, const int* wcnt,
    int g16, int g32, int g64, int g128,
    __half* h2, float* y, void* q8_scratch, size_t q8_scratch_bytes) {
    if (!arch_supports_preq8_moe() || !q8_scratch || M < 128) return false;
    const int P = M * MOE_TOPK;
    const size_t z_b = preq8_g128_bytes(M, MOE_D);
    const size_t h_b = preq8_g128_bytes(P, MOE_D);
    if (q8_scratch_bytes < z_b + h_b) return false;

    const gq::HipArch arch = gq::hip_device_arch();
    auto al = [](size_t n) { return (n + 255u) & ~(size_t)255u; };
    uint8_t* base = reinterpret_cast<uint8_t*>(q8_scratch);
    int8_t* zq = reinterpret_cast<int8_t*>(base);
    float*  zd = reinterpret_cast<float*>(base + al((size_t)M * MOE_D));
    int8_t* hq = reinterpret_cast<int8_t*>(base + z_b);
    float*  hd = reinterpret_cast<float*>(base + z_b + al((size_t)P * MOE_D));

    // Quantize z[M][1536] once (persistent grid-stride: grid.y == 2 forever, never overflows maxGridSize.y!)
    hipLaunchKernelGGL(k_quant_moe_x_g128, dim3(M < 512 ? M : 512, 2), dim3(256), 0, s, z, zq, zd, (const int*)nullptr, M);

    auto launch_gu = [&](int gy, int bm, const int* wl_e, const int* wl_ty, const int* wcnt_p) {
        if (gy <= 0) return;
        const dim3 g(MOE_D / 32, gy);  // 48 feature blocks x 32 features (64 interleaved gate+up rows)
        if (arch == gq::HipArch::Rdna4) {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g12<true, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g12<true, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g12<true, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else if (arch == gq::HipArch::Rdna3) {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<true, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<true, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<true, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<true, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<true, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<true, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, zq, zd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        }
    };
    auto launch_dn = [&](int gy, int bm, const int* wl_e, const int* wl_ty, const int* wcnt_p) {
        if (gy <= 0) return;
        const dim3 g(MOE_D / 64, gy);  // 24 col blocks x 64 cols
        if (arch == gq::HipArch::Rdna4) {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g12<false, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g12<false, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g12<false, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else if (arch == gq::HipArch::Rdna3) {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<false, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<false, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna3<false, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else {
            if (bm == 128)      hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<false, 128>), g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else if (bm == 64)  hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<false, 64>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            else                hipLaunchKernelGGL((k_moe_i8_g128_g11_rdna35<false, 32>),  g, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, hq, hd, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        }
    };

    // Phase 1: Gate+Up+SwiGLU for all active buckets -> h2[0 .. off[512])
    launch_gu(g16,  32, wl16,    nullptr,  wcnt + 0);
    launch_gu(g32,  32, wl32,    nullptr,  wcnt + 1);
    launch_gu(g64,  64, wl64,    nullptr,  wcnt + 2);
    launch_gu(g128, 128, wl128_e, wl128_ty, wcnt + 3);

    // Phase 2: Quantize ONLY active rows h2[0 .. off[512]) once (grid.y == 2 forever!)
    hipLaunchKernelGGL(k_quant_moe_x_g128, dim3(P < 512 ? P : 512, 2), dim3(256), 0, s, h2, hq, hd, off + MOE_E, P);

    // Phase 3: Down projection for all active buckets -> y
    launch_dn(g16,  32, wl16,    nullptr,  wcnt + 0);
    launch_dn(g32,  32, wl32,    nullptr,  wcnt + 1);
    launch_dn(g64,  64, wl64,    nullptr,  wcnt + 2);
    launch_dn(g128, 128, wl128_e, wl128_ty, wcnt + 3);

    hip_v2_stats().wmma128_moe_int8.fetch_add(2, std::memory_order_relaxed);
    return true;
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

    const bool use_xxs_lut = (moe_gguf_has_xxs() != 0) && moe_xxs_lut_env_enabled();
    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        if (use_xxs_lut) {
            hipLaunchKernelGGL((k_moe_wmma128_g12<true, true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g12<false, true>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else {
            hipLaunchKernelGGL((k_moe_wmma128_g12<true, false>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g12<false, false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        }
        return true;
    }
    if (arch == gq::HipArch::Rdna3 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        if (use_xxs_lut) {
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<true, true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<false, true>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else {
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<true, false>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna3<false, false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        }
        return true;
    }
    if (arch == gq::HipArch::Rdna35 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        if (use_xxs_lut) {
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<true, true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<false, true>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        } else {
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<true, false>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
            hipLaunchKernelGGL((k_moe_wmma128_g11_rdna35<false, false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wl_ty, wcnt_p, h2, y);
        }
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

// Wave 4B: 100%-wave 2-barrier BM=64 launcher for wl64 (n in 33..64), strictly per arch.
inline bool moe_pf_wmma64_bucket(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const float* topk_w,
    const int* cnt, const int* off, const int* pairs,
    const int* wl_e, const int* wcnt_p, int gy,
    __half* h2, float* y) {
    if (gy <= 0) return true;
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    auto& st = hip_v2_stats();
    const dim3 g_gu(MOE_D / 64, gy);
    const dim3 g_dn(MOE_D / 128, gy);
    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma64_g12<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma64_g12<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna3 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma64_g11_rdna3<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma64_g11_rdna3<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna35 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma64_g11_rdna35<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma64_g11_rdna35<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna2) {
        return moe_pf_wmma128_bucket(s, sec4_base, experts, z, topk_w, cnt, off, pairs, wl_e, nullptr, wcnt_p, gy, h2, y);
    }
    return false;
}

// Wave 4B: 100%-wave 2-barrier BM=32 launcher for wl32 & wl16 (n in 1..32), strictly per arch.
inline bool moe_pf_wmma32_bucket(
    hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts,
    const __half* z, const float* topk_w,
    const int* cnt, const int* off, const int* pairs,
    const int* wl_e, const int* wcnt_p, int gy,
    __half* h2, float* y) {
    if (gy <= 0) return true;
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    auto& st = hip_v2_stats();
    const dim3 g_gu(MOE_D / 64, gy);
    const dim3 g_dn(MOE_D / 128, gy);
    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma32_g12<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma32_g12<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna3 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma32_g11_rdna3<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma32_g11_rdna3<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    if (arch == gq::HipArch::Rdna35 && allow_wmma) {
        st.wmma128_moe_fp16.fetch_add(2, std::memory_order_relaxed);
        hipLaunchKernelGGL((k_moe_wmma32_g11_rdna35<true>),  g_gu, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, z,  topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        hipLaunchKernelGGL((k_moe_wmma32_g11_rdna35<false>), g_dn, dim3(256), 0, s, sec4_base, (const uint8_t*)experts, h2, topk_w, cnt, off, pairs, wl_e, wcnt_p, h2, y);
        return true;
    }
    return false;
}

#endif  // !HY4_CUDA

}  // namespace wmma128
}  // namespace hipv2
}  // namespace hy4
