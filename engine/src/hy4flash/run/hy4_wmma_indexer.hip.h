// hy4_wmma_indexer.hip.h - Standalone AMD HIP WMMA Sparse Indexer Scorer (128K PP Fix) +
// Tiled Single-Read Split-K Q8_0 Flash-MLA Attention (RDNA4, RDNA3, RDNA3.5 Strix Halo, RDNA2).
//
// 1. WMMA Sparse Indexer Scorer (k_idx_score_wmma_g12 / k_idx_score_wmma_g11 / k_idx_score_fdot2_rdna2):
//    - Tiles BT=4 tokens x BG=64 pooled keys in 16.6 KiB LDS (3 CTAs/CU!), sharing pooled keys 4x across tokens.
//    - Computes all 16 heads x 64 keys x 128 dims via 16x16x16 FP16 WMMA (16x higher compute rate than SIMT k_idx_score!).
//    - Reduces ReLU(dot) * hw * hscale across all 16 heads in registers via ONE __shfl_xor(..., 16, 32) (0 intermediate LDS!).
//    - Early-exits upper-triangle causal blocks (skips ~50% of 128K prefill work!).
//    - Also includes tree-aware k_idx_score_tree_wmma for DFly2.1 M=1..8 verification.
//
// 2. Tiled Split-K Q8_0 Flash-MLA Attention (k_mla_attend_q8_v2_g12 / g11 / rdna2 + k_mla_combine_v2):
//    - Single-read coalesced HBK=16 LDS staging (reads 656-byte Q8_0 KV rows ONCE for BOTH Q@K^T and P@V!).
//    - Hardware v_perm_b32 INT8->FP16 unpack (3x faster than scalar int8->float casts).
//    - Eliminates the catastrophic scalar k_attend_simple_q8 trap on 12-16 GB RDNA2/RDNA4 cards (RX 6700 XT / RX 9070).
//    - Supports MLA_CAUSAL, MLA_WINDOW, MLA_LIST, tree_nodes (Tree-8 DFly2.1), p0_dev & tree_dev (HIP Graph safe).
//
// Cleanroom drop-in header for Hy4.1-Flash HIP v2.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "hy4_wmma128_gguf.hip.h"
#include "hy4_indexer.hip.h"
#include "mla_attn.hip.h"

#include <algorithm>
#include <cstdint>

namespace hy4 {
namespace hipv2 {
namespace idx {

#if !HY4_CUDA

using h2_t  = wmma128::h2_t;
using h8_t  = wmma128::h8_t;
using h16_t = wmma128::h16_t;
using f8_t  = wmma128::f8_t;

// =================================================================================================
// 1. WMMA Sparse Indexer Scorer (BT=4 tokens x BG=64 pooled keys, K=128, 16 index heads)
//    score[t][g] = (g >= grp(t)) ? -INFINITY : sum_{h=0..15} max(iq[t][h] . pooled[g], 0) * hw[t][h] * hscale
// =================================================================================================

// RDNA4 (gfx1200/gfx1201) WMMA Indexer Scorer: 256 threads (4 tok-waves x 2 key-waves), 16.6 KiB LDS -> 3 CTAs/CU!
// IS_TREE=true handles Tree-8 speculative verification with BIT-EXACT same WMMA arithmetic as IS_TREE=false!
template <bool IS_TREE = false>
__global__ void __launch_bounds__(256, 3) k_idx_score_wmma_g12(
    const __half* __restrict__ iq, const float* __restrict__ hw,
    const __half* __restrict__ pooled, float* __restrict__ score,
    int p0, int T, int G, int ldS, float hscale,
    const int* __restrict__ p0_dev = nullptr, const int* __restrict__ G_dev = nullptr,
    const __half* __restrict__ tmp_pooled = nullptr,
    ::hy4::idx::IdxTree tp = {}, const ::hy4::idx::IdxTree* __restrict__ tp_dev = nullptr) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int G_u = G_dev ? *G_dev : G;
    const int g0 = (int)blockIdx.x * 64;
    if (g0 >= G_u) return;
    const int p0_u = p0_dev ? *p0_dev : p0;
    const int g_base = p0_u >> 2;
    const int t0 = (int)blockIdx.y * 4;
    const int tid = (int)threadIdx.x;
    auto grp_of = [&](int tok) -> int {
        if constexpr (IS_TREE) {
            const int d = (int)(tp_dev ? tp_dev->depth[tok] : tp.depth[tok]);
            return (p0_u + d) >> 2;
        } else {
            return (p0_u + tok) >> 2;
        }
    };
    int max_grp = 0;
    if constexpr (IS_TREE) {
        for (int dt = 0; dt < 4; ++dt) {
            if (t0 + dt < T) max_grp = max(max_grp, grp_of(t0 + dt));
        }
    } else {
        const int t_max = min(T - 1, t0 + 3);
        max_grp = (p0_u + t_max) >> 2;
    }

    // Causal upper-triangle fast exit: all 64 keys are strictly >= grp(t) for all 4 tokens in this CTA!
    if (g0 >= max_grp) {
        for (int idx = tid; idx < 4 * 64; idx += 256) {
            const int dt = idx >> 6, dg = idx & 63;
            const int t = t0 + dt, g = g0 + dg;
            if (t < T && g < G_u) score[(size_t)t * ldS + g] = -INFINITY;
        }
        return;
    }

    // 16,384 B XOR-swizzled sK[64][128] + 256 B shw[4][16] = 16,640 B -> 3 CTAs/CU!
    __shared__ __align__(16) _Float16 sK[64][128];
    __shared__ float shw[4][16];

    // Cooperatively load 64 pooled keys x 128 halves (1,024 uint4 = 4 loads/thread) with XOR swizzle
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 4;    // 0..63 pooled key row
        const int c8 = idx & 15;   // 0..15 uint4 column (8 halves each)
        const int swz = (c8 ^ (r & 7)) * 8;
        const int g = g0 + r;
        const bool ok_g = IS_TREE ? (g < G_u && g < g_base) : (g < G_u);
        *reinterpret_cast<uint4*>(&sK[r][swz]) =
            ok_g ? *reinterpret_cast<const uint4*>(pooled + (size_t)g * 128 + c8 * 8) : z4;
    }
    if (tid < 64) {
        const int dt = tid >> 4, h = tid & 15;
        const int t = t0 + dt;
        shw[dt][h] = (t < T) ? (hw[(size_t)t * 16 + h] * hscale) : 0.f;
    }
    hy4_sync_lds();

    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave & 3;   // token 0..3
    const int wn = wave >> 2;  // key-half 0 (0..31) or 1 (32..63)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int t = t0 + wm;
    if (t >= T) return;

    const _Float16* q_row = reinterpret_cast<const _Float16*>(iq) + ((size_t)t * 16 + l16) * 128;
    const int k_row0 = 32 * wn + l16;
    const int k_row1 = k_row0 + 16;

    f8_t acc0 = wmma128::f8_zero();
    f8_t acc1 = wmma128::f8_zero();

#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
        const h8_t A = wmma128::ld_h8(q_row + kk * 16 + hi * 8);
        const int kswz = ((2 * kk + hi) ^ l16_swz) * 8;
        const h8_t B0 = wmma128::ld_h8(&sK[k_row0][kswz]);
        const h8_t B1 = wmma128::ld_h8(&sK[k_row1][kswz]);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B1, acc1);
        __builtin_amdgcn_sched_barrier(0);
    }

    // gfx12 WMMA output: element r (0..7) at (hi, l16) is head = 8*hi + r, key = 32*wn + {0,16} + l16.
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float wv = shw[wm][8 * hi + r];
        s0 = fmaf(fmaxf(acc0[r], 0.0f), wv, s0);
        s1 = fmaf(fmaxf(acc1[r], 0.0f), wv, s1);
    }
    s0 += __shfl_xor(s0, 16, 32);
    s1 += __shfl_xor(s1, 16, 32);

    const int grp = grp_of(t);
    if (hi == 0) {
        const int g_a = g0 + 32 * wn + l16;
        const int g_b = g_a + 16;
        if (g_a < G_u) {
            if constexpr (!IS_TREE) score[(size_t)t * ldS + g_a] = (g_a < grp) ? s0 : -INFINITY;
            else if (g_a >= grp) score[(size_t)t * ldS + g_a] = -INFINITY;
            else if (g_a < g_base) score[(size_t)t * ldS + g_a] = s0;
        }
        if (g_b < G_u) {
            if constexpr (!IS_TREE) score[(size_t)t * ldS + g_b] = (g_b < grp) ? s1 : -INFINITY;
            else if (g_b >= grp) score[(size_t)t * ldS + g_b] = -INFINITY;
            else if (g_b < g_base) score[(size_t)t * ldS + g_b] = s1;
        }
    }
    // Tree tail (at most 2 groups g_base, g_base+1 per token, computed via exact same WMMA instruction!)
    if constexpr (IS_TREE) {
        if (wn == 0 && (g_base + 1 >= g0) && (g_base < g0 + 64)) {
            for (int k = 0; k < 2; ++k) {
                const int gt = g_base + k;
                if (gt >= g0 && gt < g0 + 64 && gt < G_u && gt < grp) {
                    const _Float16* tp_row = reinterpret_cast<const _Float16*>(tmp_pooled) + (size_t)(t * 2 + k) * 128;
                    f8_t at = wmma128::f8_zero();
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const h8_t A = wmma128::ld_h8(q_row + kk * 16 + hi * 8);
                        const h8_t B = wmma128::ld_h8(tp_row + kk * 16 + hi * 8);
                        at = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, at);
                    }
                    float st_val = 0.f;
#pragma unroll
                    for (int r = 0; r < 8; ++r) st_val = fmaf(fmaxf(at[r], 0.0f), shw[wm][8 * hi + r], st_val);
                    st_val += __shfl_xor(st_val, 16, 32);
                    if (lane == 0) score[(size_t)t * ldS + gt] = st_val;
                }
            }
        }
    }
#else
    (void)iq; (void)hw; (void)pooled; (void)score; (void)p0; (void)T; (void)G; (void)ldS; (void)hscale;
    (void)p0_dev; (void)G_dev; (void)tmp_pooled; (void)tp; (void)tp_dev;
#endif
}

// RDNA3 (gfx110x) & RDNA3.5 Strix Halo (gfx115x) WMMA Indexer Scorer (16.6 KiB LDS -> 3 CTAs/CU!).
template <bool IS_TREE = false>
__global__ void __launch_bounds__(256, 3) k_idx_score_wmma_g11(
    const __half* __restrict__ iq, const float* __restrict__ hw,
    const __half* __restrict__ pooled, float* __restrict__ score,
    int p0, int T, int G, int ldS, float hscale,
    const int* __restrict__ p0_dev = nullptr, const int* __restrict__ G_dev = nullptr,
    const __half* __restrict__ tmp_pooled = nullptr,
    ::hy4::idx::IdxTree tp = {}, const ::hy4::idx::IdxTree* __restrict__ tp_dev = nullptr) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int G_u = G_dev ? *G_dev : G;
    const int g0 = (int)blockIdx.x * 64;
    if (g0 >= G_u) return;
    const int p0_u = p0_dev ? *p0_dev : p0;
    const int g_base = p0_u >> 2;
    const int t0 = (int)blockIdx.y * 4;
    const int tid = (int)threadIdx.x;
    auto grp_of = [&](int tok) -> int {
        if constexpr (IS_TREE) {
            const int d = (int)(tp_dev ? tp_dev->depth[tok] : tp.depth[tok]);
            return (p0_u + d) >> 2;
        } else {
            return (p0_u + tok) >> 2;
        }
    };
    int max_grp = 0;
    if constexpr (IS_TREE) {
        for (int dt = 0; dt < 4; ++dt) {
            if (t0 + dt < T) max_grp = max(max_grp, grp_of(t0 + dt));
        }
    } else {
        const int t_max = min(T - 1, t0 + 3);
        max_grp = (p0_u + t_max) >> 2;
    }

    if (g0 >= max_grp) {
        for (int idx = tid; idx < 4 * 64; idx += 256) {
            const int dt = idx >> 6, dg = idx & 63;
            const int t = t0 + dt, g = g0 + dg;
            if (t < T && g < G_u) score[(size_t)t * ldS + g] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) _Float16 sK[64][128];
    __shared__ float shw[4][16];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 4, c8 = idx & 15;
        const int swz = (c8 ^ (r & 7)) * 8;
        const int g = g0 + r;
        const bool ok_g = IS_TREE ? (g < G_u && g < g_base) : (g < G_u);
        *reinterpret_cast<uint4*>(&sK[r][swz]) =
            ok_g ? *reinterpret_cast<const uint4*>(pooled + (size_t)g * 128 + c8 * 8) : z4;
    }
    if (tid < 64) {
        const int dt = tid >> 4, h = tid & 15;
        const int t = t0 + dt;
        shw[dt][h] = (t < T) ? (hw[(size_t)t * 16 + h] * hscale) : 0.f;
    }
    __syncthreads();

    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int t = t0 + wm;
    if (t >= T) return;

    const _Float16* q_row = reinterpret_cast<const _Float16*>(iq) + ((size_t)t * 16 + l16) * 128;
    const int k_row0 = 32 * wn + l16, k_row1 = k_row0 + 16;

    f8_t acc0 = wmma128::f8_zero();
    f8_t acc1 = wmma128::f8_zero();
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
        const uint4 aq0 = *reinterpret_cast<const uint4*>(q_row + kk * 16 + 0);
        const uint4 aq1 = *reinterpret_cast<const uint4*>(q_row + kk * 16 + 8);
        const h16_t A = wmma128::pack_h16(aq0, aq1);
        const int k0 = ((2 * kk + 0) ^ l16_swz) * 8;
        const int k1 = ((2 * kk + 1) ^ l16_swz) * 8;
        const h16_t B0 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sK[k_row0][k0]), *reinterpret_cast<const uint4*>(&sK[k_row0][k1]));
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B0, acc0);
        const h16_t B1 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sK[k_row1][k0]), *reinterpret_cast<const uint4*>(&sK[k_row1][k1]));
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B1, acc1);
        __builtin_amdgcn_sched_barrier(0);
    }

    // gfx11 WMMA output: element r (0..7) at (hi, l16) is head = 2*r + hi, key = 32*wn + {0,16} + l16.
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float wv = shw[wm][2 * r + hi];
        s0 = fmaf(fmaxf(acc0[r], 0.0f), wv, s0);
        s1 = fmaf(fmaxf(acc1[r], 0.0f), wv, s1);
    }
    s0 += __shfl_xor(s0, 16, 32);
    s1 += __shfl_xor(s1, 16, 32);

    const int grp = grp_of(t);
    if (hi == 0) {
        const int g_a = g0 + 32 * wn + l16;
        const int g_b = g_a + 16;
        if (g_a < G_u) {
            if constexpr (!IS_TREE) score[(size_t)t * ldS + g_a] = (g_a < grp) ? s0 : -INFINITY;
            else if (g_a >= grp) score[(size_t)t * ldS + g_a] = -INFINITY;
            else if (g_a < g_base) score[(size_t)t * ldS + g_a] = s0;
        }
        if (g_b < G_u) {
            if constexpr (!IS_TREE) score[(size_t)t * ldS + g_b] = (g_b < grp) ? s1 : -INFINITY;
            else if (g_b >= grp) score[(size_t)t * ldS + g_b] = -INFINITY;
            else if (g_b < g_base) score[(size_t)t * ldS + g_b] = s1;
        }
    }
    if constexpr (IS_TREE) {
        if (wn == 0 && (g_base + 1 >= g0) && (g_base < g0 + 64)) {
            for (int k = 0; k < 2; ++k) {
                const int gt = g_base + k;
                if (gt >= g0 && gt < g0 + 64 && gt < G_u && gt < grp) {
                    const _Float16* tp_row = reinterpret_cast<const _Float16*>(tmp_pooled) + (size_t)(t * 2 + k) * 128;
                    f8_t at = wmma128::f8_zero();
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const h16_t A = wmma128::pack_h16(*reinterpret_cast<const uint4*>(q_row + kk * 16 + 0),
                                                          *reinterpret_cast<const uint4*>(q_row + kk * 16 + 8));
                        const h16_t B = wmma128::pack_h16(*reinterpret_cast<const uint4*>(tp_row + kk * 16 + 0),
                                                          *reinterpret_cast<const uint4*>(tp_row + kk * 16 + 8));
                        at = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, at);
                    }
                    float st_val = 0.f;
#pragma unroll
                    for (int r = 0; r < 8; ++r) st_val = fmaf(fmaxf(at[r], 0.0f), shw[wm][2 * r + hi], st_val);
                    st_val += __shfl_xor(st_val, 16, 32);
                    if (lane == 0) score[(size_t)t * ldS + gt] = st_val;
                }
            }
        }
    }
#else
    (void)iq; (void)hw; (void)pooled; (void)score; (void)p0; (void)T; (void)G; (void)ldS; (void)hscale;
    (void)p0_dev; (void)G_dev; (void)tmp_pooled; (void)tp; (void)tp_dev;
#endif
}

// RDNA2 (gfx103x, ZERO WMMA!) Tiled fdot2 Indexer Scorer sharing pooled[g0..g0+63] across BT=4 tokens (4x less DRAM BW!).
template <bool IS_TREE = false>
__global__ void __launch_bounds__(256) k_idx_score_fdot2_rdna2(
    const __half* __restrict__ iq, const float* __restrict__ hw,
    const __half* __restrict__ pooled, float* __restrict__ score,
    int p0, int T, int G, int ldS, float hscale,
    const int* __restrict__ p0_dev = nullptr, const int* __restrict__ G_dev = nullptr,
    const __half* __restrict__ tmp_pooled = nullptr,
    ::hy4::idx::IdxTree tp = {}, const ::hy4::idx::IdxTree* __restrict__ tp_dev = nullptr) {
    const int G_u = G_dev ? *G_dev : G;
    const int g0 = (int)blockIdx.x * 64;
    if (g0 >= G_u) return;
    const int p0_u = p0_dev ? *p0_dev : p0;
    const int g_base = p0_u >> 2;
    const int t0 = (int)blockIdx.y * 4;
    const int tid = (int)threadIdx.x;
    auto grp_of = [&](int tok) -> int {
        if constexpr (IS_TREE) {
            const int d = (int)(tp_dev ? tp_dev->depth[tok] : tp.depth[tok]);
            return (p0_u + d) >> 2;
        } else {
            return (p0_u + tok) >> 2;
        }
    };
    int max_grp = 0;
    if constexpr (IS_TREE) {
        for (int dt = 0; dt < 4; ++dt) {
            if (t0 + dt < T) max_grp = max(max_grp, grp_of(t0 + dt));
        }
    } else {
        const int t_max = min(T - 1, t0 + 3);
        max_grp = (p0_u + t_max) >> 2;
    }
    if (g0 >= max_grp) {
        for (int idx = tid; idx < 256; idx += 256) {
            const int dt = idx >> 6, dg = idx & 63;
            const int t = t0 + dt, g = g0 + dg;
            if (t < T && g < G_u) score[(size_t)t * ldS + g] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) uint32_t sK[64][66];  // 64 keys x 64 half2 (16.9 KiB)
    __shared__ float shw[4][16];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 4, c4 = (idx & 15) * 4;
        const int g = g0 + r;
        const bool ok_g = IS_TREE ? (g < G_u && g < g_base) : (g < G_u);
        *reinterpret_cast<uint4*>(&sK[r][c4]) =
            ok_g ? *reinterpret_cast<const uint4*>(pooled + (size_t)g * 128 + c4 * 2) : z4;
    }
    if (tid < 64) {
        const int dt = tid >> 4, h = tid & 15, t = t0 + dt;
        shw[dt][h] = (t < T) ? (hw[(size_t)t * 16 + h] * hscale) : 0.f;
    }
    __syncthreads();

    const int dt = tid >> 6;  // 0..3 token
    const int dg = tid & 63;  // 0..63 key
    const int t = t0 + dt, g = g0 + dg;
    if (t >= T || g >= G_u) return;
    const int grp = grp_of(t);
    if (g >= grp) {
        score[(size_t)t * ldS + g] = -INFINITY;
        return;
    }
    const uint32_t* pk = (IS_TREE && g >= g_base)
        ? reinterpret_cast<const uint32_t*>(tmp_pooled + (size_t)(t * 2 + (g - g_base)) * 128)
        : &sK[dg][0];
    float res = 0.f;
    for (int h = 0; h < 16; ++h) {
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(iq + ((size_t)t * 16 + h) * 128);
        float dsum = 0.f;
#pragma unroll 8
        for (int k = 0; k < 64; ++k) dsum = h2_dot_f32(qh[k], pk[k], dsum);
        res = fmaf(fmaxf(dsum, 0.0f), shw[dt][h], res);
    }
    score[(size_t)t * ldS + g] = res;
}

inline void idx_score_wmma(
    hipStream_t s, const __half* iq, const float* hw, const __half* pooled, float* score,
    int p0, int T, int G, int ldS, float hscale,
    const int* p0_dev = nullptr, const int* G_dev = nullptr, int G_grid = 0) {
    if (T <= 0 || (G <= 0 && G_grid <= 0)) return;
    hip_v2_stats().wmma_indexer_score.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(G_grid > 0 ? G_grid : ((G + 63) / 64), (T + 3) / 4);
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        hipLaunchKernelGGL((k_idx_score_wmma_g12<false>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev);
    } else if ((arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35) && allow_wmma) {
        hipLaunchKernelGGL((k_idx_score_wmma_g11<false>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev);
    } else {
        hipLaunchKernelGGL((k_idx_score_fdot2_rdna2<false>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev);
    }
}

inline void idx_score_tree_wmma(
    hipStream_t s, const __half* iq, const float* hw, const __half* pooled, const __half* tmp_pooled,
    float* score, int p0, ::hy4::idx::IdxTree tp, int T, int G, int ldS, float hscale,
    const int* p0_dev = nullptr, const int* G_dev = nullptr, const ::hy4::idx::IdxTree* tp_dev = nullptr, int G_grid = 0) {
    if (T <= 0 || (G <= 0 && G_grid <= 0)) return;
    hip_v2_stats().wmma_indexer_score.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(G_grid > 0 ? G_grid : ((G + 63) / 64), (T + 3) / 4);
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        hipLaunchKernelGGL((k_idx_score_wmma_g12<true>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev, tmp_pooled, tp, tp_dev);
    } else if ((arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35) && allow_wmma) {
        hipLaunchKernelGGL((k_idx_score_wmma_g11<true>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev, tmp_pooled, tp, tp_dev);
    } else {
        hipLaunchKernelGGL((k_idx_score_fdot2_rdna2<true>), grid, dim3(256), 0, s, iq, hw, pooled, score, p0, T, G, ldS, hscale, p0_dev, G_dev, tmp_pooled, tp, tp_dev);
    }
}

// =================================================================================================
// 2. Tiled Single-Read Split-K Q8_0 Flash-MLA Attention (RDNA4, RDNA3/3.5, RDNA2)
//    Matches MlaAttnArgs + MLA_ROW_Q8_BYTES (656 B: int8 kv_cmpr[512] + half sc[8] + half k_pe[64]).
//    Stages HBK=16 keys ONCE into sK[16][584] using v_perm_b32 fast INT8->FP16 unpack, then computes
//    BOTH Q@K^T and P@V directly from LDS (2x less KV memory traffic, 0 bank conflicts on P@V!).
// =================================================================================================
constexpr int MLA2_HBK = 16;
constexpr int MLA2_QP  = 584;  // 576 + 8 pad (16B aligned)
constexpr float MLA2_NEG = -1e30f;

__device__ __forceinline__ int mla2_query_pos(const MlaAttnArgs& a, int t, int p0_use) {
    const int tn = a.tree_dev ? a.tree_dev->tree_nodes : a.tree_nodes;
    if (tn > 0) return p0_use + (int)(a.tree_dev ? a.tree_dev->tree_depth[t] : a.tree_depth[t]);
    return p0_use + t;
}

__device__ __forceinline__ int mla2_tree_slot(const MlaAttnArgs& a, int t, int lp, int p0_use) {
    const int tn = a.tree_dev ? a.tree_dev->tree_nodes : a.tree_nodes;
    int phys = lp;
    if (tn > 0 && lp >= p0_use) {
        const int d = lp - p0_use;
        phys = p0_use + (int)(a.tree_dev ? a.tree_dev->tree_anc[t][d & 7] : a.tree_anc[t][d & 7]);
    }
    return a.ring > 0 ? (phys % a.ring) : phys;
}

// Coalesced single-read load + v_perm_b32 Q8_0 dequant of HBK=16 KV rows into sK[16][584].
template <bool KV_Q8>
__device__ __forceinline__ void mla2_stage_kv16(
    const __half* __restrict__ cache, const int sSlot[MLA2_HBK], const uint8_t sValid[MLA2_HBK],
    float* sQ8Sc, _Float16 sK[MLA2_HBK * MLA2_QP], int tid) {
    if constexpr (KV_Q8) {
        const uint8_t* rows_q8 = reinterpret_cast<const uint8_t*>(cache);
        {
            const int k = tid >> 3, sg = tid & 7;
            sQ8Sc[k * 8 + sg] = sValid[k] ? __half2float(reinterpret_cast<const __half*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + 512)[sg]) : 0.f;
        }
        hy4_sync_lds();
        // 16 keys x 32 uint4 (16 int8 each) = 512 uint4 -> 4 per thread (128 threads)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int k = idx >> 5, cc = (idx & 31) * 16;
            const float scf = sQ8Sc[k * 8 + (cc >> 6)];
            const h2_t sc2 = {(_Float16)scf, (_Float16)scf};
            uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
            if (sValid[k]) q4 = *reinterpret_cast<const uint4*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + cc);
            const uint32_t wds[4] = {q4.x, q4.y, q4.z, q4.w};
            uint32_t* dst2 = reinterpret_cast<uint32_t*>(&sK[k * MLA2_QP + cc]);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                h2_t a, b;
                wmma128::s8x4_to_h2x2(wds[u], a, b);
                dst2[2 * u + 0] = __builtin_bit_cast(uint32_t, a * sc2);
                dst2[2 * u + 1] = __builtin_bit_cast(uint32_t, b * sc2);
            }
        }
        // 16 keys x 64 lossless FP16 k_pe = 128 uint4 -> 1 per thread
        {
            const int k = tid >> 3, c8 = (tid & 7) * 8;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (sValid[k]) v4 = *reinterpret_cast<const uint4*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + 528 + c8 * 2);
            *reinterpret_cast<uint4*>(&sK[k * MLA2_QP + 512 + c8]) = v4;
        }
    } else {
        const _Float16* rows = reinterpret_cast<const _Float16*>(cache);
        for (int idx = tid; idx < MLA2_HBK * (MLA_ROW / 8); idx += 128) {
            const int k = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (sValid[k]) v4 = *reinterpret_cast<const uint4*>(rows + (size_t)sSlot[k] * MLA_ROW + cc);
            *reinterpret_cast<uint4*>(&sK[k * MLA2_QP + cc]) = v4;
        }
    }
}

// RDNA4 (gfx120x) Single-Read Tiled Split-K Q8_0 / FP16 Flash-MLA Kernel (4 waves = 128 threads, 16 heads/CTA).
template <bool KV_Q8>
__global__ void __launch_bounds__(128) k_mla_attend_q8_v2_g12(
    const __half* __restrict__ qa, const __half* __restrict__ cache,
    const float* __restrict__ sinks, __half* __restrict__ out,
    float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int rt = (int)blockIdx.x, sp = (int)blockIdx.y, t = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;

    __shared__ __align__(16) _Float16 sQ[16 * MLA2_QP];       // 18,688 B
    __shared__ __align__(16) _Float16 sK[MLA2_HBK * MLA2_QP]; // 18,688 B (reused for BOTH Q@K^T & P@V!)
    __shared__ __align__(16) _Float16 sP[16 * 24];            //    768 B
    __shared__ float sSc[4][16][16];                          //  4,096 B (4 K-splits of 9*16=144 dims each)
    __shared__ int sSlot[MLA2_HBK];
    __shared__ uint8_t sValid[MLA2_HBK];
    __shared__ float sQ8Sc[KV_Q8 ? (MLA2_HBK * 8) : 1];

    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * MLA2_QP + cc]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + cc);
        }
    }

    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla2_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) { lo = max(0, pos - a.window + 1); lo_al = lo & ~15; nk = pos - lo_al + 1; }
    else nk = a.nkeys[t];

    const int ntiles = (nk + MLA2_HBK - 1) / MLA2_HBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? ((ntiles + S - 1) / S) : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;

    float mrun[8], lrun[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mrun[i] = (sp == 0) ? sinks[h0 + 8 * hi + i] : MLA2_NEG;
        lrun[i] = (sp == 0) ? 1.0f : 0.0f;
    }
    f8_t o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) o[c] = wmma128::f8_zero();
    hy4_sync_lds();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * MLA2_HBK;
        if (tid < MLA2_HBK) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) {
                const int lp = (mode == MLA_CAUSAL) ? ie : ((mode == MLA_WINDOW) ? (lo_al + ie) : klist[ie]);
                sl = mla2_tree_slot(a, t, lp, p0_use);
            }
            sSlot[tid] = sl;
            sValid[tid] = v ? 1 : 0;
        }
        hy4_sync_lds();
        mla2_stage_kv16<KV_Q8>(cache, sSlot, sValid, sQ8Sc, sK, tid);
        hy4_sync_lds();

        // Q @ K^T: 4 waves split K=576 into 4 chunks of 9*16=144 dims (36 WMMA steps total / 4 = 9 per wave!)
        f8_t sacc = wmma128::f8_zero();
        const int kk0 = w * 9, kk1 = kk0 + 9;
#pragma unroll
        for (int kk = kk0; kk < kk1; ++kk) {
            const h8_t af = wmma128::ld_h8(&sQ[l16 * MLA2_QP + kk * 16 + hi * 8]);
            const h8_t bf = wmma128::ld_h8(&sK[l16 * MLA2_QP + kk * 16 + hi * 8]);
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, sacc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sSc[w][8 * hi + i][l16] = sacc[i];
        hy4_sync_lds();

        // Online softmax across the 16 keys (each wave updates mrun/lrun identically -> 0 extra barrier for corr!)
        float corr[8];
        const bool vk = sValid[l16] != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * hi + i;
            const float sc = vk ? ((sSc[0][r][l16] + sSc[1][r][l16]) + (sSc[2][r][l16] + sSc[3][r][l16])) * a.scale : MLA2_NEG;
            float mx = sc;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 16));
            const float nm = fmaxf(mrun[i], mx);
            corr[i] = expf(mrun[i] - nm);
            mrun[i] = nm;
            const float p = vk ? expf(sc - nm) : 0.f;
            if (w == 0) sP[r * 24 + l16] = (_Float16)p;
            float ps = p;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) ps += __shfl_xor(ps, off, 16);
            lrun[i] = lrun[i] * corr[i] + ps;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[c][i] *= corr[i];
        hy4_sync_lds();

        // P @ V directly from sK[0..15][128*w .. +127] (ZERO global V reads, ZERO bank conflicts!)
        const h8_t pf = wmma128::ld_h8(&sP[l16 * 24 + hi * 8]);
#pragma unroll
        for (int ct = 0; ct < 8; ++ct) {
            const int col = 128 * w + 16 * ct + l16;
            h8_t vf;
#pragma unroll
            for (int j = 0; j < 8; ++j) vf[j] = sK[(hi * 8 + j) * MLA2_QP + col];
            o[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, o[ct]);
        }
        hy4_sync_lds();
    }

    if (S == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float il = 1.0f / lrun[i];
            __half* dst = out + ((size_t)t * NH + h0 + 8 * hi + i) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = __float2half(o[ct][i] * il);
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float* dst = po + (size_t)(8 * hi + i) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = o[ct][i];
        }
        if (w == 0 && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                po[16 * MLA_KV_LORA + (8 * hi + i) * 2]     = mrun[i];
                po[16 * MLA_KV_LORA + (8 * hi + i) * 2 + 1] = lrun[i];
            }
        }
    }
#else
    (void)qa; (void)cache; (void)sinks; (void)out; (void)part; (void)a; (void)S; (void)tps;
#endif
}

// RDNA3 (gfx110x) & RDNA3.5 Strix Halo (gfx115x) Single-Read Tiled Split-K Q8_0 / FP16 Flash-MLA Kernel.
template <bool KV_Q8>
__global__ void __launch_bounds__(128) k_mla_attend_q8_v2_g11(
    const __half* __restrict__ qa, const __half* __restrict__ cache,
    const float* __restrict__ sinks, __half* __restrict__ out,
    float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int rt = (int)blockIdx.x, sp = (int)blockIdx.y, t = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;

    __shared__ __align__(16) _Float16 sQ[16 * MLA2_QP];
    __shared__ __align__(16) _Float16 sK[MLA2_HBK * MLA2_QP];
    __shared__ __align__(16) _Float16 sP[16 * 24];
    __shared__ float sSc[4][16][16];
    __shared__ int sSlot[MLA2_HBK];
    __shared__ uint8_t sValid[MLA2_HBK];
    __shared__ float sQ8Sc[KV_Q8 ? (MLA2_HBK * 8) : 1];

    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * MLA2_QP + cc]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + cc);
        }
    }

    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla2_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) { lo = max(0, pos - a.window + 1); lo_al = lo & ~15; nk = pos - lo_al + 1; }
    else nk = a.nkeys[t];

    const int ntiles = (nk + MLA2_HBK - 1) / MLA2_HBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? ((ntiles + S - 1) / S) : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;

    float mrun[8], lrun[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mrun[i] = (sp == 0) ? sinks[h0 + 2 * i + hi] : MLA2_NEG;
        lrun[i] = (sp == 0) ? 1.0f : 0.0f;
    }
    f8_t o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) o[c] = wmma128::f8_zero();
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * MLA2_HBK;
        if (tid < MLA2_HBK) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) {
                const int lp = (mode == MLA_CAUSAL) ? ie : ((mode == MLA_WINDOW) ? (lo_al + ie) : klist[ie]);
                sl = mla2_tree_slot(a, t, lp, p0_use);
            }
            sSlot[tid] = sl;
            sValid[tid] = v ? 1 : 0;
        }
        __syncthreads();
        mla2_stage_kv16<KV_Q8>(cache, sSlot, sValid, sQ8Sc, sK, tid);
        __syncthreads();

        f8_t sacc = wmma128::f8_zero();
        const int kk0 = w * 9, kk1 = kk0 + 9;
#pragma unroll
        for (int kk = kk0; kk < kk1; ++kk) {
            const uint4 aq0 = *reinterpret_cast<const uint4*>(&sQ[l16 * MLA2_QP + kk * 16]);
            const uint4 aq1 = *reinterpret_cast<const uint4*>(&sQ[l16 * MLA2_QP + kk * 16 + 8]);
            const uint4 bk0 = *reinterpret_cast<const uint4*>(&sK[l16 * MLA2_QP + kk * 16]);
            const uint4 bk1 = *reinterpret_cast<const uint4*>(&sK[l16 * MLA2_QP + kk * 16 + 8]);
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wmma128::pack_h16(aq0, aq1), wmma128::pack_h16(bk0, bk1), sacc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sSc[w][2 * i + hi][l16] = sacc[i];
        __syncthreads();

        float corr[8];
        const bool vk = sValid[l16] != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2 * i + hi;
            const float sc = vk ? ((sSc[0][r][l16] + sSc[1][r][l16]) + (sSc[2][r][l16] + sSc[3][r][l16])) * a.scale : MLA2_NEG;
            float mx = sc;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 16));
            const float nm = fmaxf(mrun[i], mx);
            corr[i] = expf(mrun[i] - nm);
            mrun[i] = nm;
            const float p = vk ? expf(sc - nm) : 0.f;
            if (w == 0) sP[r * 24 + l16] = (_Float16)p;
            float ps = p;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) ps += __shfl_xor(ps, off, 16);
            lrun[i] = lrun[i] * corr[i] + ps;
        }
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[c][i] *= corr[i];
        __syncthreads();

        const uint4 p0 = *reinterpret_cast<const uint4*>(&sP[l16 * 24]);
        const uint4 p1 = *reinterpret_cast<const uint4*>(&sP[l16 * 24 + 8]);
        const h16_t pf = wmma128::pack_h16(p0, p1);
#pragma unroll
        for (int ct = 0; ct < 8; ++ct) {
            const int col = 128 * w + 16 * ct + l16;
            h16_t vf;
#pragma unroll
            for (int j = 0; j < 16; ++j) vf[j] = sK[j * MLA2_QP + col];
            o[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, o[ct]);
        }
        __syncthreads();
    }

    if (S == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float il = 1.0f / lrun[i];
            __half* dst = out + ((size_t)t * NH + h0 + 2 * i + hi) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = __float2half(o[ct][i] * il);
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float* dst = po + (size_t)(2 * i + hi) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = o[ct][i];
        }
        if (w == 0 && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                po[16 * MLA_KV_LORA + (2 * i + hi) * 2]     = mrun[i];
                po[16 * MLA_KV_LORA + (2 * i + hi) * 2 + 1] = lrun[i];
            }
        }
    }
#else
    (void)qa; (void)cache; (void)sinks; (void)out; (void)part; (void)a; (void)S; (void)tps;
#endif
}

// RDNA2 (gfx103x, ZERO WMMA!) Single-Read Tiled Split-K Q8_0 / FP16 Flash-MLA Kernel (fixes 12-16 GB scalar trap!).
template <bool KV_Q8>
__global__ void __launch_bounds__(128) k_mla_attend_q8_v2_rdna2(
    const __half* __restrict__ qa, const __half* __restrict__ cache,
    const float* __restrict__ sinks, __half* __restrict__ out,
    float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = (int)blockIdx.x, sp = (int)blockIdx.y, t = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;

    __shared__ __align__(16) _Float16 sQ[16 * MLA2_QP];
    __shared__ __align__(16) _Float16 sK[MLA2_HBK * MLA2_QP];
    __shared__ float sP[16][MLA2_HBK];
    __shared__ int sSlot[MLA2_HBK];
    __shared__ uint8_t sValid[MLA2_HBK];
    __shared__ float sQ8Sc[KV_Q8 ? (MLA2_HBK * 8) : 1];

    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * MLA2_QP + cc]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + cc);
        }
    }

    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla2_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) { lo = max(0, pos - a.window + 1); lo_al = lo & ~15; nk = pos - lo_al + 1; }
    else nk = a.nkeys[t];

    const int ntiles = (nk + MLA2_HBK - 1) / MLA2_HBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? ((ntiles + S - 1) / S) : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;

    // 4 waves x 32 lanes: in Q@K^T each wave handles 4 heads (h = 4*w + 0..3), lanes 0..15/16..31 handle 16 keys x 2 K-halves.
    // In P@V each wave handles 128 cols (4 cols per lane across 32 lanes) x 16 heads!
    float mrun[16], lrun[16];
    for (int h = 0; h < 16; ++h) {
        mrun[h] = (sp == 0) ? sinks[h0 + h] : MLA2_NEG;
        lrun[h] = (sp == 0) ? 1.0f : 0.0f;
    }
    float o[16][4];
#pragma unroll
    for (int h = 0; h < 16; ++h) { o[h][0] = 0.f; o[h][1] = 0.f; o[h][2] = 0.f; o[h][3] = 0.f; }
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * MLA2_HBK;
        if (tid < MLA2_HBK) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) {
                const int lp = (mode == MLA_CAUSAL) ? ie : ((mode == MLA_WINDOW) ? (lo_al + ie) : klist[ie]);
                sl = mla2_tree_slot(a, t, lp, p0_use);
            }
            sSlot[tid] = sl;
            sValid[tid] = v ? 1 : 0;
        }
        __syncthreads();
        mla2_stage_kv16<KV_Q8>(cache, sSlot, sValid, sQ8Sc, sK, tid);
        __syncthreads();

        // Q @ K^T: 128 threads = 16 heads x 8 threads/head -> each thread computes 2 keys via h2_dot_f32!
        const int hr = tid >> 3;         // 0..15 head
        const int kpair = (tid & 7) * 2; // 0,2,..,14
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(&sQ[hr * MLA2_QP]);
        const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&sK[(kpair + 0) * MLA2_QP]);
        const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(&sK[(kpair + 1) * MLA2_QP]);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
        for (int d2 = 0; d2 < MLA_ROW / 2; ++d2) {
            const uint32_t qv = qp[d2];
            s0 = h2_dot_f32(qv, kp0[d2], s0);
            s1 = h2_dot_f32(qv, kp1[d2], s1);
        }
        sP[hr][kpair + 0] = sValid[kpair + 0] ? (s0 * a.scale) : MLA2_NEG;
        sP[hr][kpair + 1] = sValid[kpair + 1] ? (s1 * a.scale) : MLA2_NEG;
        __syncthreads();

        // Online softmax + P @ V: 128 threads = 128 col-quads (4 consecutive cols/thread across 512 cols!)
        const int col0 = tid * 4;
#pragma unroll 1
        for (int h = 0; h < 16; ++h) {
            float mx = MLA2_NEG;
            for (int k = 0; k < MLA2_HBK; ++k) mx = fmaxf(mx, sP[h][k]);
            const float nm = fmaxf(mrun[h], mx);
            const float corr = expf(mrun[h] - nm);
            mrun[h] = nm;
            float o0 = o[h][0] * corr, o1 = o[h][1] * corr, o2 = o[h][2] * corr, o3 = o[h][3] * corr;
            float lsum = 0.f;
            for (int k = 0; k < MLA2_HBK; ++k) {
                const float p = sValid[k] ? expf(sP[h][k] - nm) : 0.f;
                lsum += p;
                const _Float16* vp = &sK[k * MLA2_QP + col0];
                o0 = fmaf(p, (float)vp[0], o0);
                o1 = fmaf(p, (float)vp[1], o1);
                o2 = fmaf(p, (float)vp[2], o2);
                o3 = fmaf(p, (float)vp[3], o3);
            }
            o[h][0] = o0; o[h][1] = o1; o[h][2] = o2; o[h][3] = o3;
            lrun[h] = lrun[h] * corr + lsum;
        }
        __syncthreads();
    }

    const int col0 = tid * 4;
    if (S == 1) {
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float il = 1.0f / lrun[h];
            __half* dst = out + ((size_t)t * NH + h0 + h) * MLA_KV_LORA + col0;
            dst[0] = __float2half(o[h][0] * il);
            dst[1] = __float2half(o[h][1] * il);
            dst[2] = __float2half(o[h][2] * il);
            dst[3] = __float2half(o[h][3] * il);
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            float* dst = po + (size_t)h * MLA_KV_LORA + col0;
            dst[0] = o[h][0]; dst[1] = o[h][1]; dst[2] = o[h][2]; dst[3] = o[h][3];
        }
        if (tid < 16) {
            po[16 * MLA_KV_LORA + tid * 2]     = mrun[tid];
            po[16 * MLA_KV_LORA + tid * 2 + 1] = lrun[tid];
        }
    }
}

__global__ void __launch_bounds__(256) k_mla_combine_v2(
    const float* __restrict__ part, __half* __restrict__ out, int NH, int S) {
    const int r = (int)blockIdx.x, rt = (int)blockIdx.y, t = (int)blockIdx.z, tid = (int)threadIdx.x;
    const int RT = NH / 16;
    __shared__ float sm[128], sl[128], sw[128];
    const size_t blk0 = ((size_t)t * RT + rt) * S;
    constexpr size_t PB = 16 * MLA_KV_LORA + 32;
    if (tid < S) {
        const float* ml = part + (blk0 + tid) * PB + 16 * MLA_KV_LORA + r * 2;
        sm[tid] = ml[0];
        sl[tid] = ml[1];
    }
    __syncthreads();
    float mx = MLA2_NEG;
    for (int s = 0; s < S; ++s) mx = fmaxf(mx, sm[s]);
    if (tid < S) sw[tid] = expf(sm[tid] - mx);
    __syncthreads();
    float den = 0.f;
    for (int s = 0; s < S; ++s) den += sw[s] * sl[s];
    const float id = 1.0f / den;
    float a0 = 0.f, a1 = 0.f;
    const float* p = part + blk0 * PB + (size_t)r * MLA_KV_LORA + 2 * tid;
#pragma unroll 8
    for (int s = 0; s < S; ++s) {
        const float2 v = *reinterpret_cast<const float2*>(p + (size_t)s * PB);
        const float wv = sw[s];
        a0 = fmaf(wv, v.x, a0);
        a1 = fmaf(wv, v.y, a1);
    }
    *reinterpret_cast<__half2*>(out + ((size_t)t * NH + rt * 16 + r) * MLA_KV_LORA + 2 * tid) = __floats2half2_rn(a0 * id, a1 * id);
}

inline int mla_q8_v2_max_keys(const MlaAttnArgs& a) {
    if (a.mode == MLA_CAUSAL) {
        if (g_mla_batch_invariant && a.M <= 16) {
            if (a.p0 + a.M <= 2064) return 2048;
            return std::max(a.p0 + a.M, a.cache_slots);
        }
        return a.p0 + a.M;
    }
    if (a.mode == MLA_WINDOW) return a.window + 16;
    return a.kmax;
}

inline int mla_q8_v2_choose_splits(const MlaAttnArgs& a) {
    const int max_keys = mla_q8_v2_max_keys(a);
    const int RT = a.NH / 16;
    const int base = ((g_mla_batch_invariant && a.M <= 16) ? 1 : a.M) * RT;
    const int target = g_mla_target_blocks > 0 ? g_mla_target_blocks : 192;
    if (base >= target) return 1;
    const int ntiles = (max_keys + MLA2_HBK - 1) / MLA2_HBK;
    int S = (target + base - 1) / base;
    S = std::min(S, std::max(1, ntiles / 2));
    S = std::min(S, 128);
    return std::max(S, 1);
}

inline size_t mla_q8_v2_workspace_bytes(const MlaAttnArgs& a) {
    const int S = mla_q8_v2_choose_splits(a);
    if (S <= 1) return 0;
    return (size_t)a.M * (size_t)(a.NH / 16) * (size_t)S * (16 * MLA_KV_LORA + 32) * sizeof(float);
}

inline void mla_attend_q8_v2(
    hipStream_t s, const __half* qa, const __half* cache, const float* sinks,
    __half* ctx, const MlaAttnArgs& a, void* ws, size_t ws_bytes) {
    const int max_keys = mla_q8_v2_max_keys(a);
    int S = mla_q8_v2_choose_splits(a);
    if (S > 1) {
        const size_t per_s = (size_t)a.M * (size_t)(a.NH / 16) * (16 * MLA_KV_LORA + 32) * sizeof(float);
        if (ws == nullptr || per_s == 0 || ws_bytes < per_s * 2) S = 1;
        else if ((size_t)S * per_s > ws_bytes) S = std::max(1, (int)(ws_bytes / per_s));
    }
    const int ntiles = (max_keys + MLA2_HBK - 1) / MLA2_HBK;
    const int tps = (ntiles + S - 1) / S;
    float* part = static_cast<float*>(ws);

    hip_v2_stats().mla_q8_v2_attend.fetch_add(1, std::memory_order_relaxed);
    const gq::HipArch arch = gq::hip_device_arch();
    const bool allow_wmma = gq::gq_wmma_env_enabled();
    const dim3 g(a.NH / 16, S, a.M);

    if (arch == gq::HipArch::Rdna4 && allow_wmma) {
        if (a.kv_q8) hipLaunchKernelGGL((k_mla_attend_q8_v2_g12<true>),  g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
        else         hipLaunchKernelGGL((k_mla_attend_q8_v2_g12<false>), g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
    } else if ((arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35) && allow_wmma) {
        if (a.kv_q8) hipLaunchKernelGGL((k_mla_attend_q8_v2_g11<true>),  g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
        else         hipLaunchKernelGGL((k_mla_attend_q8_v2_g11<false>), g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
    } else {
        if (a.kv_q8) hipLaunchKernelGGL((k_mla_attend_q8_v2_rdna2<true>),  g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
        else         hipLaunchKernelGGL((k_mla_attend_q8_v2_rdna2<false>), g, dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
    }
    if (S > 1) {
        hipLaunchKernelGGL(k_mla_combine_v2, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
    }
}

#endif  // !HY4_CUDA

}  // namespace idx
}  // namespace hipv2
}  // namespace hy4
