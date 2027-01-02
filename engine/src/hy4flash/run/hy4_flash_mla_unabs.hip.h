// hy4_flash_mla_unabs.hip.h - Unabsorbed Flash-MLA Prefill for Hy4.1-Flash AMD HIP
// (Strict per-arch separation: RDNA4 gfx120x != RDNA3 gfx110x != RDNA3.5 gfx115x != RDNA2 gfx103x).
//
// Cuts prefill attention FLOPs 2.1x (576/512 -> 256/256) and boosts arithmetic intensity 32x
// (BQ=32 x BKV=64 FlashAttention-2 vs BQ=1 absorbed) with ZERO extra VRAM (reuses qa_h + ctx_ws):
//   1. k_pack_q_rope_unabs:  1 block/token (64x fewer powf/sincosf!), q_b[M][NH][256] FP32 -> Q_unabs[NH][M][256] FP16
//   2. k_pack_ckv:           cache (FP16 or Q8_0, ring or linear) -> contiguous c_kv[NKV][512] + k_pe[NKV][64]
//   3. k_sparse_block_union: deterministic exact 4-token group union per BQ=32 block for MLA_LIST
//   4. k_unabs_kv_proj_*:    register-prefetched 7-tile batched GEMM c_kv @ wk^T (+ k_pe) & c_kv @ wv^T -> K_tile, V_tile
//   5. k_flash_mla_unabs_*:  zero-spill register-prefetched BQ=32 x BKV=64 FlashAttention-2 (30 KiB LDS, 2 CTAs/CU!)
//
// Cleanroom implementation for Hy4.1-Flash.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "hy4_wmma128_gguf.hip.h"
#include "mla_attn.hip.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace hy4 {
namespace hipv2 {
namespace mla_unabs {

#if !HY4_CUDA

using h2_t  = wmma128::h2_t;
using h8_t  = wmma128::h8_t;
using h16_t = wmma128::h16_t;
using f8_t  = wmma128::f8_t;

// =================================================================================================
// Stage 1: Pack q_b[M][NH][256] FP32 -> Q_unabs[NH][M][256] FP16 (exact FP32 RoPE on dims [192:256])
// Grid: (M), Block: 256 (1 block/token -> computes 32 RoPE cos/sin ONCE per token in LDS, 64x less SFU!)
// =================================================================================================
__global__ void __launch_bounds__(256) k_pack_q_rope_unabs(
    const float* __restrict__ q_b, __half* __restrict__ Q_unabs,
    int M, int NH, int p0, float theta) {
    __shared__ float s_cs[32];
    __shared__ float s_sn[32];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (tid < 32) {
        const float freq = 1.0f / powf(theta, (float)(2 * tid) / 64.0f);
        const float ang = (float)(p0 + t) * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        s_cs[tid] = cs;
        s_sn[tid] = sn;
    }
    __syncthreads();

    const int h_sub = tid >> 7;   // 0 or 1 (2 heads per iteration)
    const int d = tid & 127;      // 0..127 -> dims 2*d, 2*d+1
    const bool is_rope = (d >= 96);
    const float cs = is_rope ? s_cs[d - 96] : 0.0f;
    const float sn = is_rope ? s_sn[d - 96] : 0.0f;

    for (int h = h_sub; h < NH; h += 2) {
        const float* src = q_b + ((size_t)t * NH + h) * MLA_QHEAD;
        __half* dst = Q_unabs + ((size_t)h * M + t) * MLA_QHEAD;
        const float2 x = *reinterpret_cast<const float2*>(src + 2 * d);
        if (!is_rope) {
            *reinterpret_cast<__half2*>(dst + 2 * d) =
                __floats2half2_rn(gq::clamp_fp16_safe(x.x), gq::clamp_fp16_safe(x.y));
        } else {
            const float o0 = x.x * cs - x.y * sn;
            const float o1 = x.x * sn + x.y * cs;
            *reinterpret_cast<__half2*>(dst + 2 * d) =
                __floats2half2_rn(gq::clamp_fp16_safe(o0), gq::clamp_fp16_safe(o1));
        }
    }
}

// =================================================================================================
// Stage 2: Extract contiguous c_kv[NKV][512] FP16 + k_pe[NKV][64] FP16 from FP16 or Q8_0 KV cache.
// Grid: (NKV), Block: 256.
// =================================================================================================
template <bool KV_Q8>
__global__ void __launch_bounds__(256) k_pack_ckv(
    const __half* __restrict__ cache, __half* __restrict__ c_kv, __half* __restrict__ k_pe,
    int k_lo, int NKV, int ring) {
    const int k = (int)blockIdx.x;
    if (k >= NKV) return;
    const int tid = (int)threadIdx.x;
    const int pos = k_lo + k;
    const int slot = (ring > 0) ? (pos % ring) : pos;
    __half2* c_dst = reinterpret_cast<__half2*>(c_kv + (size_t)k * MLA_KV_LORA);
    __half2* p_dst = reinterpret_cast<__half2*>(k_pe + (size_t)k * MLA_ROPE);
    if constexpr (!KV_Q8) {
        const __half* src = cache + (size_t)slot * MLA_ROW;
        c_dst[tid] = reinterpret_cast<const __half2*>(src)[tid];
        if (tid < 32) p_dst[tid] = reinterpret_cast<const __half2*>(src + MLA_KV_LORA)[tid];
    } else {
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(cache) + (size_t)slot * MLA_ROW_Q8_BYTES;
        const int8_t* rq = reinterpret_cast<const int8_t*>(rb);
        const float sc = __half2float(reinterpret_cast<const __half*>(rb + 512)[tid >> 5]);
        c_dst[tid] = __floats2half2_rn((float)rq[2 * tid] * sc, (float)rq[2 * tid + 1] * sc);
        if (tid < 32) p_dst[tid] = reinterpret_cast<const __half2*>(rb + 528)[tid];
    }
}

// =================================================================================================
// Stage 3: Exact deterministic per-BQ=32 sparse group union for MLA_LIST (max_G <= 4096 -> 17.4 KiB LDS).
// Grid: ((M + 31) / 32), Block: 256.
// =================================================================================================
__global__ void __launch_bounds__(256, 3) k_sparse_block_union(
    const int32_t* __restrict__ keys, const int32_t* __restrict__ nkeys,
    int M, int kmax, int max_G,
    int32_t* __restrict__ blk_groups, uint32_t* __restrict__ blk_qmasks, int32_t* __restrict__ blk_cnt) {
    __shared__ uint32_t gmask[4096];
    __shared__ int32_t s_cnt[256];
    const int blk = (int)blockIdx.x;
    const int t0 = blk * 32;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;

    for (int g = tid; g < max_G; g += 256) gmask[g] = 0u;
    __syncthreads();

    for (int dt = wave; dt < 32; dt += 8) {
        const int t = t0 + dt;
        if (t < M) {
            const int nk = nkeys[t];
            const int ng = (nk + 3) >> 2;
            const int32_t* kl = keys + (size_t)t * kmax;
            const uint32_t bit = 1u << dt;
            for (int s = lane; s < ng; s += 32) {
                const int g = kl[4 * s] >> 2;
                if ((unsigned)g < (unsigned)max_G) atomicOr(&gmask[g], bit);
            }
        }
    }
    __syncthreads();

    const int chunk = (max_G + 255) >> 8;
    const int g0 = tid * chunk;
    const int g1 = min(max_G, g0 + chunk);
    int c = 0;
    for (int g = g0; g < g1; ++g) c += (gmask[g] != 0u) ? 1 : 0;
    s_cnt[tid] = c;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 256; ++i) {
            const int v = s_cnt[i];
            s_cnt[i] = acc;
            acc += v;
        }
        blk_cnt[blk] = acc;
    }
    __syncthreads();
    int dst = s_cnt[tid];
    int32_t* g_out = blk_groups + (size_t)blk * max_G;
    uint32_t* m_out = blk_qmasks + (size_t)blk * max_G;
    for (int g = g0; g < g1; ++g) {
        const uint32_t m = gmask[g];
        if (m != 0u) {
            g_out[dst] = g;
            m_out[dst] = m;
            ++dst;
        }
    }
}

// =================================================================================================
// Stage 4: Register-Prefetched 7-Tile Batched KV Projection
//   bx = 0,1,2 -> K_tile cols [0..63, 64..127, 128..191] (bx==0 also copies k_pe -> cols [192..255])
//   bx = 3,4,5,6 -> V_tile cols [0..63, 64..127, 128..191, 192..255]
//   WMMA (RDNA4/RDNA3/RDNA3.5): BM=128 x BN=64 x BK=64, 24 KiB XOR-swizzled LDS (2 CTAs/CU!).
//   RDNA2 (zero WMMA): BM=64 x BN=64 x BK=32 h2_dot_f32 (9.2 KiB LDS, 4 CTAs/WGP!).
// =================================================================================================

__global__ void __launch_bounds__(256, 2) k_unabs_kv_proj_g12(
    const __half* __restrict__ c_kv, const __half* __restrict__ k_pe,
    const __half* __restrict__ wk, const __half* __restrict__ wv,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int NKV, int h0) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int bx = (int)blockIdx.x;
    const int k0 = (int)blockIdx.y * 128;
    const int h_loc = (int)blockIdx.z;
    const int h = h0 + h_loc;
    const bool is_v = (bx >= 3);
    const int n0 = (is_v ? (bx - 3) : bx) * 64;

    __shared__ __align__(16) _Float16 sA[128][64];  // 16,384 B XOR-swizzled
    __shared__ __align__(16) _Float16 sB[64][64];   //  8,192 B XOR-swizzled (24 KiB total -> 2 CTAs/CU!)

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int r0 = tid >> 3, c8 = tid & 7;
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const __half* Wbase = is_v ? (wv + ((size_t)h * MLA_VHEAD + n0) * MLA_KV_LORA)
                               : (wk + ((size_t)h * MLA_NOPE + n0) * MLA_KV_LORA);

    f8_t acc[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = wmma128::f8_zero();

    const int gk0 = k0 + r0, gk1 = gk0 + 32, gk2 = gk0 + 64, gk3 = gk0 + 96;
    const bool vk0 = gk0 < NKV, vk1 = gk1 < NKV, vk2 = gk2 < NKV, vk3 = gk3 < NKV;
    const __half* pA0 = c_kv + (vk0 ? (size_t)gk0 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA1 = c_kv + (vk1 ? (size_t)gk1 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA2 = c_kv + (vk2 ? (size_t)gk2 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA3 = c_kv + (vk3 ? (size_t)gk3 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pB0 = Wbase + (size_t)(r0 +  0) * MLA_KV_LORA + c8 * 8;
    const __half* pB1 = Wbase + (size_t)(r0 + 32) * MLA_KV_LORA + c8 * 8;

    uint4 a0 = vk0 ? *reinterpret_cast<const uint4*>(pA0) : z4;
    uint4 a1 = vk1 ? *reinterpret_cast<const uint4*>(pA1) : z4;
    uint4 a2 = vk2 ? *reinterpret_cast<const uint4*>(pA2) : z4;
    uint4 a3 = vk3 ? *reinterpret_cast<const uint4*>(pA3) : z4;
    uint4 b0 = *reinterpret_cast<const uint4*>(pB0);
    uint4 b1 = *reinterpret_cast<const uint4*>(pB1);
    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
    *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
    *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
    hy4_sync_lds();

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

#pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        if (s + 1 < 8) {
            const int kn = (s + 1) * 64;
            a0 = vk0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : z4;
            a1 = vk1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : z4;
            a2 = vk2 ? *reinterpret_cast<const uint4*>(pA2 + kn) : z4;
            a3 = vk3 ? *reinterpret_cast<const uint4*>(pA3 + kn) : z4;
            b0 = *reinterpret_cast<const uint4*>(pB0 + kn);
            b1 = *reinterpret_cast<const uint4*>(pB1 + kn);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            const h8_t A0 = wmma128::ld_h8(&sA[ar0][koff]), A1 = wmma128::ld_h8(&sA[ar1][koff]);
            const h8_t B0 = wmma128::ld_h8(&sB[br0][koff]), B1 = wmma128::ld_h8(&sB[br1][koff]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
        }
        if (s + 1 < 8) {
            hy4_sync_lds();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
            *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
            *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
            hy4_sync_lds();
        }
    }

    __half* dst = (is_v ? V_tile : K_tile) + (size_t)h_loc * NKV * 256;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_base = k0 + 32 * wm + 16 * m + 8 * hi;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = n0 + 32 * wn + 16 * n + l16;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = row_base + r;
                if (row < NKV) dst[(size_t)row * 256 + col] = __float2half(gq::clamp_fp16_safe(acc[m][n][r]));
            }
        }
    }
    if (bx == 0) {
        __half* kdst = K_tile + (size_t)h_loc * NKV * 256 + MLA_NOPE;
        if (vk0) *reinterpret_cast<uint4*>(kdst + (size_t)gk0 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk0 * 64 + c8 * 8);
        if (vk1) *reinterpret_cast<uint4*>(kdst + (size_t)gk1 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk1 * 64 + c8 * 8);
        if (vk2) *reinterpret_cast<uint4*>(kdst + (size_t)gk2 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk2 * 64 + c8 * 8);
        if (vk3) *reinterpret_cast<uint4*>(kdst + (size_t)gk3 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk3 * 64 + c8 * 8);
    }
#else
    (void)c_kv; (void)k_pe; (void)wk; (void)wv; (void)K_tile; (void)V_tile; (void)NKV; (void)h0;
#endif
}

__device__ __forceinline__ void unabs_kv_proj_g11_body(
    const __half* __restrict__ c_kv, const __half* __restrict__ k_pe,
    const __half* __restrict__ wk, const __half* __restrict__ wv,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int NKV, int h0) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int bx = (int)blockIdx.x;
    const int k0 = (int)blockIdx.y * 128;
    const int h_loc = (int)blockIdx.z;
    const int h = h0 + h_loc;
    const bool is_v = (bx >= 3);
    const int n0 = (is_v ? (bx - 3) : bx) * 64;

    __shared__ __align__(16) _Float16 sA[128][64];
    __shared__ __align__(16) _Float16 sB[64][64];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int r0 = tid >> 3, c8 = tid & 7;
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const __half* Wbase = is_v ? (wv + ((size_t)h * MLA_VHEAD + n0) * MLA_KV_LORA)
                               : (wk + ((size_t)h * MLA_NOPE + n0) * MLA_KV_LORA);

    f8_t acc[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = wmma128::f8_zero();

    const int gk0 = k0 + r0, gk1 = gk0 + 32, gk2 = gk0 + 64, gk3 = gk0 + 96;
    const bool vk0 = gk0 < NKV, vk1 = gk1 < NKV, vk2 = gk2 < NKV, vk3 = gk3 < NKV;
    const __half* pA0 = c_kv + (vk0 ? (size_t)gk0 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA1 = c_kv + (vk1 ? (size_t)gk1 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA2 = c_kv + (vk2 ? (size_t)gk2 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pA3 = c_kv + (vk3 ? (size_t)gk3 * MLA_KV_LORA : 0u) + c8 * 8;
    const __half* pB0 = Wbase + (size_t)(r0 +  0) * MLA_KV_LORA + c8 * 8;
    const __half* pB1 = Wbase + (size_t)(r0 + 32) * MLA_KV_LORA + c8 * 8;

    uint4 a0 = vk0 ? *reinterpret_cast<const uint4*>(pA0) : z4;
    uint4 a1 = vk1 ? *reinterpret_cast<const uint4*>(pA1) : z4;
    uint4 a2 = vk2 ? *reinterpret_cast<const uint4*>(pA2) : z4;
    uint4 a3 = vk3 ? *reinterpret_cast<const uint4*>(pA3) : z4;
    uint4 b0 = *reinterpret_cast<const uint4*>(pB0);
    uint4 b1 = *reinterpret_cast<const uint4*>(pB1);
    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
    *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
    *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
    __syncthreads();

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

#pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        if (s + 1 < 8) {
            const int kn = (s + 1) * 64;
            a0 = vk0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : z4;
            a1 = vk1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : z4;
            a2 = vk2 ? *reinterpret_cast<const uint4*>(pA2 + kn) : z4;
            a3 = vk3 ? *reinterpret_cast<const uint4*>(pA3 + kn) : z4;
            b0 = *reinterpret_cast<const uint4*>(pB0 + kn);
            b1 = *reinterpret_cast<const uint4*>(pB1 + kn);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int k0s = ((2 * q + 0) ^ l16_swz) * 8;
            const int k1s = ((2 * q + 1) ^ l16_swz) * 8;
            const h16_t A0 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sA[ar0][k0s]), *reinterpret_cast<const uint4*>(&sA[ar0][k1s]));
            const h16_t A1 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sA[ar1][k0s]), *reinterpret_cast<const uint4*>(&sA[ar1][k1s]));
            const h16_t B0 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sB[br0][k0s]), *reinterpret_cast<const uint4*>(&sB[br0][k1s]));
            const h16_t B1 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sB[br1][k0s]), *reinterpret_cast<const uint4*>(&sB[br1][k1s]));
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B0, acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A0, B1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A1, B1, acc[1][1]);
        }
        if (s + 1 < 8) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a0;
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a1;
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a2;
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a3;
            *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b0;
            *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b1;
            __syncthreads();
        }
    }

    __half* dst = (is_v ? V_tile : K_tile) + (size_t)h_loc * NKV * 256;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = n0 + 32 * wn + 16 * n + l16;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = k0 + 32 * wm + 16 * m + 2 * r + hi;
                if (row < NKV) dst[(size_t)row * 256 + col] = __float2half(gq::clamp_fp16_safe(acc[m][n][r]));
            }
        }
    }
    if (bx == 0) {
        __half* kdst = K_tile + (size_t)h_loc * NKV * 256 + MLA_NOPE;
        if (vk0) *reinterpret_cast<uint4*>(kdst + (size_t)gk0 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk0 * 64 + c8 * 8);
        if (vk1) *reinterpret_cast<uint4*>(kdst + (size_t)gk1 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk1 * 64 + c8 * 8);
        if (vk2) *reinterpret_cast<uint4*>(kdst + (size_t)gk2 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk2 * 64 + c8 * 8);
        if (vk3) *reinterpret_cast<uint4*>(kdst + (size_t)gk3 * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)gk3 * 64 + c8 * 8);
    }
#else
    (void)c_kv; (void)k_pe; (void)wk; (void)wv; (void)K_tile; (void)V_tile; (void)NKV; (void)h0;
#endif
}

__global__ void __launch_bounds__(256, 2) k_unabs_kv_proj_g11_rdna3(
    const __half* __restrict__ c_kv, const __half* __restrict__ k_pe,
    const __half* __restrict__ wk, const __half* __restrict__ wv,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int NKV, int h0) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    unabs_kv_proj_g11_body(c_kv, k_pe, wk, wv, K_tile, V_tile, NKV, h0);
#else
    (void)c_kv; (void)k_pe; (void)wk; (void)wv; (void)K_tile; (void)V_tile; (void)NKV; (void)h0;
#endif
}

__global__ void __launch_bounds__(256, 2) k_unabs_kv_proj_g11_rdna35(
    const __half* __restrict__ c_kv, const __half* __restrict__ k_pe,
    const __half* __restrict__ wk, const __half* __restrict__ wv,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int NKV, int h0) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    unabs_kv_proj_g11_body(c_kv, k_pe, wk, wv, K_tile, V_tile, NKV, h0);
#else
    (void)c_kv; (void)k_pe; (void)wk; (void)wv; (void)K_tile; (void)V_tile; (void)NKV; (void)h0;
#endif
}

// RDNA2 (gfx103x, zero WMMA): BM=64 x BN=64 x BK=32 h2_dot_f32 (v_dot2_f32_f16), 9.2 KiB LDS -> 4 CTAs/WGP!
__global__ void __launch_bounds__(256) k_unabs_kv_proj_rdna2(
    const __half* __restrict__ c_kv, const __half* __restrict__ k_pe,
    const __half* __restrict__ wk, const __half* __restrict__ wv,
    __half* __restrict__ K_tile, __half* __restrict__ V_tile,
    int NKV, int h0) {
#if !defined(__gfx1200__) && !defined(__gfx1201__) && \
    !defined(__gfx1100__) && !defined(__gfx1101__) && !defined(__gfx1102__) && !defined(__gfx1103__) && \
    !defined(__gfx1150__) && !defined(__gfx1151__) && !defined(__gfx1152__) && !defined(__gfx1153__)
    const int bx = (int)blockIdx.x;
    const int k0 = (int)blockIdx.y * 64;
    const int h_loc = (int)blockIdx.z;
    const int h = h0 + h_loc;
    const bool is_v = (bx >= 3);
    const int n0 = (is_v ? (bx - 3) : bx) * 64;

    __shared__ __align__(16) uint32_t sA[64][18];
    __shared__ __align__(16) uint32_t sB[64][18];

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int lr = tid >> 2, lc = (tid & 3) * 4;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half* Wbase = is_v ? (wv + ((size_t)h * MLA_VHEAD + n0) * MLA_KV_LORA)
                               : (wk + ((size_t)h * MLA_NOPE + n0) * MLA_KV_LORA);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    const int gk = k0 + lr;
    const bool vk = gk < NKV;
    for (int s = 0; s < 16; ++s) {
        const int coff = s * 32 + lc * 2;
        *reinterpret_cast<uint4*>(&sA[lr][lc]) = vk ? *reinterpret_cast<const uint4*>(c_kv + (size_t)gk * MLA_KV_LORA + coff) : z4;
        *reinterpret_cast<uint4*>(&sB[lr][lc]) = *reinterpret_cast<const uint4*>(Wbase + (size_t)lr * MLA_KV_LORA + coff);
        __syncthreads();
#pragma unroll
        for (int k2 = 0; k2 < 16; ++k2) {
            uint32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[ty * 4 + i][k2];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[tx + 16 * j][k2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = h2_dot_f32(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    __half* dst = (is_v ? V_tile : K_tile) + (size_t)h_loc * NKV * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = k0 + ty * 4 + i;
        if (row >= NKV) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[(size_t)row * 256 + n0 + tx + 16 * j] = __float2half(gq::clamp_fp16_safe(acc[i][j]));
        }
    }
    if (bx == 0) {
        const int r0 = tid >> 3, c8 = tid & 7;
        __half* kdst = K_tile + (size_t)h_loc * NKV * 256 + MLA_NOPE;
        if (k0 + r0 < NKV)      *reinterpret_cast<uint4*>(kdst + (size_t)(k0 + r0) * 256 + c8 * 8)      = *reinterpret_cast<const uint4*>(k_pe + (size_t)(k0 + r0) * 64 + c8 * 8);
        if (k0 + r0 + 32 < NKV) *reinterpret_cast<uint4*>(kdst + (size_t)(k0 + r0 + 32) * 256 + c8 * 8) = *reinterpret_cast<const uint4*>(k_pe + (size_t)(k0 + r0 + 32) * 64 + c8 * 8);
    }
#else
    (void)c_kv; (void)k_pe; (void)wk; (void)wv; (void)K_tile; (void)V_tile; (void)NKV; (void)h0;
#endif
}

// =================================================================================================
// Stage 5: Zero-Spill Register-Prefetched Unabsorbed FlashAttention-2
//   BQ=32 x BKV=64, D_QK=256, D_V=256, 30.0 KiB LDS -> 2 CTAs/CU!
//   - ZERO local-memory stack spills (__builtin_bit_cast instead of &v0/&v1!)
//   - ZERO redundant 8-elem VGPR arrays (compact ok_mask + in-place S_acc + immediate O rescaling -> ~68 VGPRs!)
//   - Register-prefetched K (Phase A) and V (Phase C) hiding L2/VRAM latency behind WMMAs!
// =================================================================================================

template <int MODE, bool IS_G12>
__device__ __forceinline__ void flash_mla_unabs_wmma_body(
    const __half* __restrict__ Q_unabs,  // [NH][M][256]
    const __half* __restrict__ K_tile,   // [HG][NKV][256]
    const __half* __restrict__ V_tile,   // [HG][NKV][256]
    const float* __restrict__ sinks,     // [NH]
    const float* __restrict__ gate,      // [M][NH*256] or nullptr
    __half* __restrict__ o_h,            // [M][NH*256]
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale,
    const int32_t* __restrict__ blk_groups, const uint32_t* __restrict__ blk_qmasks,
    const int32_t* __restrict__ blk_cnt, int max_G) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int q_blk = (int)blockIdx.x;
    const int h_loc = (int)blockIdx.y;
    const int h = h0 + h_loc;
    const int q0 = q_blk * 32;
    if (q0 >= M) return;

    __shared__ __align__(16) _Float16 sQ[32][256];      // 16,384 B (XOR-swizzled)
    __shared__ __align__(16) union {
        _Float16 sK[64][64];                             //  8,192 B (Q@K^T, XOR-swizzled)
        _Float16 sVt[256][16];                           //  8,192 B (P@V, bit-3 XOR-swizzled)
    } sKV;
    __shared__ __align__(16) _Float16 sP[32][72];       //  4,608 B (16B aligned)
    __shared__ float s_rmax[32][4];                     //    512 B
    __shared__ float s_rsum[32][4];                     //    512 B
    __shared__ int32_t s_kidx[64];                      //    256 B
    __shared__ uint32_t s_qmask[64];                    //    256 B  => Total = 30,720 B (30.0 KiB -> 2 CTAs/CU!)

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wq = wave >> 2, wk = wave & 3;
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto get_dt = [&](int r) -> int {
        return 16 * wq + (IS_G12 ? (8 * hi + r) : (2 * r + hi));
    };

    // Load Q[32][256] once into sQ with XOR swizzle (4 uint4 loads/thread)
    const __half* Qbase = Q_unabs + (size_t)h * M * 256;
    {
        const int r0 = tid >> 5;   // 0..7
        const int c8 = tid & 31;   // 0..31
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r0 + p * 8;
            const int t = q0 + r;
            const int swz = (c8 ^ (r & 7)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r][swz]) =
                (t < M) ? *reinterpret_cast<const uint4*>(Qbase + (size_t)t * 256 + c8 * 8) : z4;
        }
    }
    if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

    const __half* Kbase = K_tile + (size_t)h_loc * NKV * 256;
    const __half* Vbase = V_tile + (size_t)h_loc * NKV * 256;

    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;
    const float sink_val = sinks[h] * LOG2E;
    float m_cur[8], l_cur[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { m_cur[r] = sink_val; l_cur[r] = 1.0f; }

    f8_t O[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) O[n] = wmma128::f8_zero();

    int n_steps = 0;
    int kt_lo = 0;
    if constexpr (MODE == MLA_WINDOW) {
        const int qpos_min = p0 + q0;
        const int qpos_max = p0 + min(M - 1, q0 + 31);
        kt_lo = max(0, qpos_min - window + 1) - k_lo;
        const int kt_hi = min(NKV - 1, qpos_max - k_lo);
        n_steps = (kt_hi >= kt_lo) ? ((kt_hi - kt_lo) / 64 + 1) : 0;
    } else if constexpr (MODE == MLA_CAUSAL) {
        kt_lo = 0;
        const int kt_hi = min(NKV - 1, p0 + min(M - 1, q0 + 31));
        n_steps = (kt_hi >= 0) ? (kt_hi / 64 + 1) : 0;
    } else {
        const int n_ugrp = blk_cnt[q_blk];
        n_steps = (n_ugrp * 4 + 63) / 64;
    }

    const int32_t* bg = (MODE == MLA_LIST) ? (blk_groups + (size_t)q_blk * max_G) : nullptr;
    const uint32_t* bm = (MODE == MLA_LIST) ? (blk_qmasks + (size_t)q_blk * max_G) : nullptr;
    const int n_ugrp = (MODE == MLA_LIST) ? blk_cnt[q_blk] : 0;

    const int kr0 = tid >> 3, kc8 = tid & 7;
    const int k_swz = (kc8 ^ (kr0 & 7)) * 8;
    const int v_kloc = tid >> 4, v_d16 = tid & 15;
    const int v_d0 = v_d16 * 16;
    const int qrow = 16 * wq + l16;
    const int krow = 16 * wk + l16;

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kb = kt_lo + step * 64;
        if (tid < 64) {
            if constexpr (MODE == MLA_LIST) {
                const int ug = (step * 64 + tid) >> 2;
                const int u = tid & 3;
                if (ug < n_ugrp) {
                    const int ki = 4 * bg[ug] + u;
                    s_kidx[tid] = (ki < NKV) ? ki : -1;
                    s_qmask[tid] = bm[ug];
                } else {
                    s_kidx[tid] = -1;
                    s_qmask[tid] = 0u;
                }
            } else {
                const int ki = kb + tid;
                s_kidx[tid] = (ki >= 0 && ki < NKV) ? ki : -1;
                s_qmask[tid] = 0xFFFFFFFFu;
            }
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

        // ---- Phase A: Register-Prefetched S = Q[16][256] @ K[16][256]^T (4 chunks x 64 dims) ----
        f8_t S_acc = wmma128::f8_zero();
        const int ki_a = s_kidx[kr0];
        const int ki_b = s_kidx[kr0 + 32];
        const __half* pKa = Kbase + (ki_a >= 0 ? (size_t)ki_a * 256 : 0u) + kc8 * 8;
        const __half* pKb = Kbase + (ki_b >= 0 ? (size_t)ki_b * 256 : 0u) + kc8 * 8;

        uint4 ka = (ki_a >= 0) ? *reinterpret_cast<const uint4*>(pKa) : z4;
        uint4 kb_r = (ki_b >= 0) ? *reinterpret_cast<const uint4*>(pKb) : z4;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 +  0][k_swz]) = ka;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 32][k_swz]) = kb_r;
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            if (dc + 1 < 4) {
                const int doff = (dc + 1) * 64;
                ka   = (ki_a >= 0) ? *reinterpret_cast<const uint4*>(pKa + doff) : z4;
                kb_r = (ki_b >= 0) ? *reinterpret_cast<const uint4*>(pKb + doff) : z4;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if constexpr (IS_G12) {
                    const int q_koff = ((8 * dc + 2 * q + hi) ^ l16_swz) * 8;
                    const int k_koff = ((2 * q + hi) ^ l16_swz) * 8;
                    const h8_t A = wmma128::ld_h8(&sQ[qrow][q_koff]);
                    const h8_t B = wmma128::ld_h8(&sKV.sK[krow][k_koff]);
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, S_acc);
                } else {
                    const int qk0 = ((8 * dc + 2 * q + 0) ^ l16_swz) * 8;
                    const int qk1 = ((8 * dc + 2 * q + 1) ^ l16_swz) * 8;
                    const int kk0 = ((2 * q + 0) ^ l16_swz) * 8;
                    const int kk1 = ((2 * q + 1) ^ l16_swz) * 8;
                    const h16_t A = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sQ[qrow][qk0]), *reinterpret_cast<const uint4*>(&sQ[qrow][qk1]));
                    const h16_t B = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sKV.sK[krow][kk0]), *reinterpret_cast<const uint4*>(&sKV.sK[krow][kk1]));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, S_acc);
                }
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
            if (dc + 1 < 4) {
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 +  0][k_swz]) = ka;
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 32][k_swz]) = kb_r;
                if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
            }
        }

        // ---- Phase B: Zero-Spill Online Softmax across 4 wk waves (in-place S_acc + compact ok_mask) ----
        const int my_kidx = s_kidx[16 * wk + l16];
        const uint32_t my_qmask = s_qmask[16 * wk + l16];
        const int my_kpos = k_lo + my_kidx;

        uint32_t ok_mask = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            const int qpos = p0 + q0 + dt;
            bool ok = (my_kidx >= 0) && (q0 + dt < M) && (my_kpos <= qpos);
            if constexpr (MODE == MLA_WINDOW) {
                ok = ok && (my_kpos > qpos - window);
            } else if constexpr (MODE == MLA_LIST) {
                ok = ok && (((my_qmask >> dt) & 1u) != 0u);
            }
            if (ok) ok_mask |= (1u << r);
            const float sv = ok ? (S_acc[r] * scale_log2) : -1e30f;
            S_acc[r] = sv;
            float mx = sv;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            if (l16 == 0) s_rmax[dt][wk] = mx;
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            const float tmax = fmaxf(fmaxf(s_rmax[dt][0], s_rmax[dt][1]), fmaxf(s_rmax[dt][2], s_rmax[dt][3]));
            const float nm = fmaxf(m_cur[r], tmax);
            const float cf = exp2f(m_cur[r] - nm);
            const float p = ((ok_mask >> r) & 1u) ? exp2f(S_acc[r] - nm) : 0.0f;
            sP[dt][16 * wk + l16] = (_Float16)p;
            m_cur[r] = nm;
            l_cur[r] *= cf;
#pragma unroll
            for (int n = 0; n < 4; ++n) O[n][r] *= cf;
            float ps = p;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ps += __shfl_xor(ps, o, 32);
            if (l16 == 0) s_rsum[dt][wk] = ps;
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            l_cur[r] += (s_rsum[dt][0] + s_rsum[dt][1]) + (s_rsum[dt][2] + s_rsum[dt][3]);
        }

        // ---- Phase C: Zero-Spill Register-Prefetched O += P[16][64] @ V[64][256] ----
        int vki_cur = s_kidx[v_kloc];
        uint4 v0 = (vki_cur >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vki_cur * 256 + v_d0) : z4;
        uint4 v1 = (vki_cur >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vki_cur * 256 + v_d0 + 8) : z4;

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            // Pure register unpack via __builtin_bit_cast (ZERO stack/scratch spills!)
            const h8_t fv0 = __builtin_bit_cast(h8_t, v0);
            const h8_t fv1 = __builtin_bit_cast(h8_t, v1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d0 = v_d0 + i;
                const int d1 = v_d0 + 8 + i;
                sKV.sVt[d0][v_kloc ^ (((d0 >> 2) & 1) << 3)] = fv0[i];
                sKV.sVt[d1][v_kloc ^ (((d1 >> 2) & 1) << 3)] = fv1[i];
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

            // Prefetch next kk's V slice into registers while WMMAs execute!
            if (kk + 1 < 4) {
                const int vki_nxt = s_kidx[16 * (kk + 1) + v_kloc];
                v0 = (vki_nxt >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vki_nxt * 256 + v_d0) : z4;
                v1 = (vki_nxt >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vki_nxt * 256 + v_d0 + 8) : z4;
            }

            if constexpr (IS_G12) {
                const h8_t A = wmma128::ld_h8(&sP[qrow][16 * kk + hi * 8]);
                const int v_swz = (hi ^ ((l16 >> 2) & 1)) * 8;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int drow = 64 * wk + 16 * n + l16;
                    const h8_t B = wmma128::ld_h8(&sKV.sVt[drow][v_swz]);
                    O[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, O[n]);
                }
            } else {
                const h16_t A = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sP[qrow][16 * kk + 0]),
                                                  *reinterpret_cast<const uint4*>(&sP[qrow][16 * kk + 8]));
                const int vs0 = (0 ^ ((l16 >> 2) & 1)) * 8;
                const int vs1 = (1 ^ ((l16 >> 2) & 1)) * 8;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int drow = 64 * wk + 16 * n + l16;
                    const h16_t B = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sKV.sVt[drow][vs0]),
                                                      *reinterpret_cast<const uint4*>(&sKV.sVt[drow][vs1]));
                    O[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, O[n]);
                }
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
        }
    }

    // ---- Phase D: Normalize + Fused sigmoid(gate) -> o_h[M][NH][256] (coalesced stores!) ----
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int t = q0 + get_dt(r);
        if (t >= M) continue;
        const float inv_l = 1.0f / l_cur[r];
        const size_t base_gi = ((size_t)t * NH + h) * MLA_VHEAD;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = 64 * wk + 16 * n + l16;
            float val = O[n][r] * inv_l;
            if (gate) val *= 1.0f / (1.0f + __expf(-gate[base_gi + d]));
            o_h[base_gi + d] = __float2half(gq::clamp_fp16_safe(val));
        }
    }
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
    (void)blk_groups; (void)blk_qmasks; (void)blk_cnt; (void)max_G;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 2) k_flash_mla_unabs_g12(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale,
    const int32_t* __restrict__ blk_groups, const uint32_t* __restrict__ blk_qmasks,
    const int32_t* __restrict__ blk_cnt, int max_G) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    flash_mla_unabs_wmma_body<MODE, true>(Q_unabs, K_tile, V_tile, sinks, gate, o_h,
        M, NH, p0, h0, k_lo, NKV, window, scale, blk_groups, blk_qmasks, blk_cnt, max_G);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
    (void)blk_groups; (void)blk_qmasks; (void)blk_cnt; (void)max_G;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 2) k_flash_mla_unabs_g11_rdna3(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale,
    const int32_t* __restrict__ blk_groups, const uint32_t* __restrict__ blk_qmasks,
    const int32_t* __restrict__ blk_cnt, int max_G) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    flash_mla_unabs_wmma_body<MODE, false>(Q_unabs, K_tile, V_tile, sinks, gate, o_h,
        M, NH, p0, h0, k_lo, NKV, window, scale, blk_groups, blk_qmasks, blk_cnt, max_G);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
    (void)blk_groups; (void)blk_qmasks; (void)blk_cnt; (void)max_G;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 2) k_flash_mla_unabs_g11_rdna35(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale,
    const int32_t* __restrict__ blk_groups, const uint32_t* __restrict__ blk_qmasks,
    const int32_t* __restrict__ blk_cnt, int max_G) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    flash_mla_unabs_wmma_body<MODE, false>(Q_unabs, K_tile, V_tile, sinks, gate, o_h,
        M, NH, p0, h0, k_lo, NKV, window, scale, blk_groups, blk_qmasks, blk_cnt, max_G);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
    (void)blk_groups; (void)blk_qmasks; (void)blk_cnt; (void)max_G;
#endif
}

// =================================================================================================
// 4B. Wave 5C: BM=64 x BN=64 High-ILP Unabsorbed Flash-MLA (58.5 KiB LDS, 1 CTA/CU -> 256 VGPRs, 0 spills!)
//     - 2x LESS K_tile + V_tile memory reads than BM=32!
//     - 4 wq (16 Q) x 2 wk (32 K = S[0], S[1]): ZERO Phase-A RAW latency stall!
//     - 128-dim sK[64][128] (2 dc chunks vs 4) & 32-key sVt[256][32] (2 kk chunks vs 4) -> 12 barriers/step vs 20!
//     - 1x8 Phase-C WMMA (8x A register reuse per wave!) + 1-cycle exp2f softmax!
// =================================================================================================
template <int MODE, bool IS_G12>
__device__ __forceinline__ void flash_mla_unabs_wmma64_body(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale) {
#if defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    const int q_blk = (int)blockIdx.x;
    const int h_loc = (int)blockIdx.y;
    const int h = h0 + h_loc;
    const int q0 = q_blk * 64;
    if (q0 >= M) return;

    __shared__ __align__(16) _Float16 sQ[64][256];     // 32,768 B (XOR-swizzled)
    __shared__ __align__(16) union {
        _Float16 sK[64][128];                           // 16,384 B (2 dc chunks x 128 dims!)
        _Float16 sVt[256][32];                          // 16,384 B (2 kk chunks x 32 keys!)
    } sKV;
    __shared__ __align__(16) _Float16 sP[64][72];      //  9,216 B
    __shared__ float s_rmax[64][2];                    //    512 B
    __shared__ float s_rsum[64][2];                    //    512 B
    __shared__ int32_t s_kidx[64];                     //    256 B => Total = 59,648 B (58.25 KiB <= 64 KiB!)

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wq = wave >> 1, wk = wave & 1;  // 4 Q-waves (16 Q each = 64) x 2 K/V-waves (32 K = 2 tiles, 128 V = 8 tiles)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;
    const int lswz32 = (l16 >> 1) & 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto get_dt = [&](int r) -> int {
        return 16 * wq + (IS_G12 ? (8 * hi + r) : (2 * r + hi));
    };

    // Load Q[64][256] once into sQ with XOR swizzle (8 uint4 loads/thread)
    const __half* Qbase = Q_unabs + (size_t)h * M * 256;
    {
        const int r0 = tid >> 5, c8 = tid & 31;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = r0 + p * 8;
            const int t = q0 + r;
            const int swz = (c8 ^ (r & 7)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r][swz]) =
                (t < M) ? *reinterpret_cast<const uint4*>(Qbase + (size_t)t * 256 + c8 * 8) : z4;
        }
    }
    if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

    const __half* Kbase = K_tile + (size_t)h_loc * NKV * 256;
    const __half* Vbase = V_tile + (size_t)h_loc * NKV * 256;

    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;
    const float sink_val = sinks[h] * LOG2E;
    float m_cur[8], l_cur[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { m_cur[r] = sink_val; l_cur[r] = 1.0f; }

    f8_t O[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) O[n] = wmma128::f8_zero();

    int n_steps = 0, kt_lo = 0;
    if constexpr (MODE == MLA_WINDOW) {
        const int qpos_min = p0 + q0;
        const int qpos_max = p0 + min(M - 1, q0 + 63);
        kt_lo = max(0, qpos_min - window + 1) - k_lo;
        const int kt_hi = min(NKV - 1, qpos_max - k_lo);
        n_steps = (kt_hi >= kt_lo) ? ((kt_hi - kt_lo) / 64 + 1) : 0;
    } else {
        kt_lo = 0;
        const int kt_hi = min(NKV - 1, p0 + min(M - 1, q0 + 63));
        n_steps = (kt_hi >= 0) ? (kt_hi / 64 + 1) : 0;
    }

    const int kr0 = tid >> 4, kc8 = tid & 15;  // 16 rows x 16 chunks of 8 halfs = 128 dims!
    const int k_swz = (kc8 ^ (kr0 & 7)) * 8;
    const int v_kloc = tid >> 4, v_d16 = tid & 15;  // 16 keys x 16 chunks of 16 dims (2 passes = 32 keys!)
    const int v_d0 = v_d16 * 16;
    const int qrow = 16 * wq + l16;
    const int krow0 = 32 * wk + l16, krow1 = krow0 + 16;

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kb = kt_lo + step * 64;
        if (tid < 64) {
            const int ki = kb + tid;
            s_kidx[tid] = (ki >= 0 && ki < NKV) ? ki : -1;
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

        // ---- Phase A: 2 dc chunks x 128 dims, 2 independent tiles S0, S1 per wave (ZERO RAW stall!) ----
        f8_t S0 = wmma128::f8_zero(), S1 = wmma128::f8_zero();
        const int ki0 = s_kidx[kr0 +  0], ki1 = s_kidx[kr0 + 16];
        const int ki2 = s_kidx[kr0 + 32], ki3 = s_kidx[kr0 + 48];
        const __half* pK0 = Kbase + (ki0 >= 0 ? (size_t)ki0 * 256 : 0u) + kc8 * 8;
        const __half* pK1 = Kbase + (ki1 >= 0 ? (size_t)ki1 * 256 : 0u) + kc8 * 8;
        const __half* pK2 = Kbase + (ki2 >= 0 ? (size_t)ki2 * 256 : 0u) + kc8 * 8;
        const __half* pK3 = Kbase + (ki3 >= 0 ? (size_t)ki3 * 256 : 0u) + kc8 * 8;

        uint4 k0 = (ki0 >= 0) ? *reinterpret_cast<const uint4*>(pK0) : z4;
        uint4 k1 = (ki1 >= 0) ? *reinterpret_cast<const uint4*>(pK1) : z4;
        uint4 k2 = (ki2 >= 0) ? *reinterpret_cast<const uint4*>(pK2) : z4;
        uint4 k3 = (ki3 >= 0) ? *reinterpret_cast<const uint4*>(pK3) : z4;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 +  0][k_swz]) = k0;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 16][k_swz]) = k1;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 32][k_swz]) = k2;
        *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 48][k_swz]) = k3;
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int dc = 0; dc < 2; ++dc) {
            if (dc == 0) {
                k0 = (ki0 >= 0) ? *reinterpret_cast<const uint4*>(pK0 + 128) : z4;
                k1 = (ki1 >= 0) ? *reinterpret_cast<const uint4*>(pK1 + 128) : z4;
                k2 = (ki2 >= 0) ? *reinterpret_cast<const uint4*>(pK2 + 128) : z4;
                k3 = (ki3 >= 0) ? *reinterpret_cast<const uint4*>(pK3 + 128) : z4;
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if constexpr (IS_G12) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const int q_koff = ((16 * dc + 2 * q + hi) ^ l16_swz) * 8;
                    const int k_koff = ((2 * q + hi) ^ l16_swz) * 8;
                    const h8_t A  = wmma128::ld_h8(&sQ[qrow][q_koff]);
                    const h8_t B0 = wmma128::ld_h8(&sKV.sK[krow0][k_koff]);
                    const h8_t B1 = wmma128::ld_h8(&sKV.sK[krow1][k_koff]);
                    S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B0, S0);
                    S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B1, S1);
#endif
                } else {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
                    const int qk0 = ((16 * dc + 2 * q + 0) ^ l16_swz) * 8;
                    const int qk1 = ((16 * dc + 2 * q + 1) ^ l16_swz) * 8;
                    const int kk0 = ((2 * q + 0) ^ l16_swz) * 8;
                    const int kk1 = ((2 * q + 1) ^ l16_swz) * 8;
                    const h16_t A  = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sQ[qrow][qk0]), *reinterpret_cast<const uint4*>(&sQ[qrow][qk1]));
                    const h16_t B0 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sKV.sK[krow0][kk0]), *reinterpret_cast<const uint4*>(&sKV.sK[krow0][kk1]));
                    const h16_t B1 = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sKV.sK[krow1][kk0]), *reinterpret_cast<const uint4*>(&sKV.sK[krow1][kk1]));
                    S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B0, S0);
                    S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B1, S1);
#endif
                }
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
            if (dc == 0) {
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 +  0][k_swz]) = k0;
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 16][k_swz]) = k1;
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 32][k_swz]) = k2;
                *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 48][k_swz]) = k3;
                if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
            }
        }

        // ---- Phase B: Fast 2-wave Online Softmax (exp2f!) ----
        const int my_kidx0 = s_kidx[32 * wk + l16];
        const int my_kidx1 = s_kidx[32 * wk + 16 + l16];
        const int my_kpos0 = k_lo + my_kidx0;
        const int my_kpos1 = k_lo + my_kidx1;

        uint32_t ok_m0 = 0u, ok_m1 = 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            const int qpos = p0 + q0 + dt;
            const bool qv = (q0 + dt < M);
            bool ok0 = (my_kidx0 >= 0) && qv && (my_kpos0 <= qpos);
            bool ok1 = (my_kidx1 >= 0) && qv && (my_kpos1 <= qpos);
            if constexpr (MODE == MLA_WINDOW) {
                ok0 = ok0 && (my_kpos0 > qpos - window);
                ok1 = ok1 && (my_kpos1 > qpos - window);
            }
            if (ok0) ok_m0 |= (1u << r);
            if (ok1) ok_m1 |= (1u << r);
            const float sv0 = ok0 ? (S0[r] * scale_log2) : -1e30f;
            const float sv1 = ok1 ? (S1[r] * scale_log2) : -1e30f;
            S0[r] = sv0;
            S1[r] = sv1;
            float mx = fmaxf(sv0, sv1);
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            if (l16 == 0) s_rmax[dt][wk] = mx;
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            const float tmax = fmaxf(s_rmax[dt][0], s_rmax[dt][1]);
            const float nm = fmaxf(m_cur[r], tmax);
            const float cf = exp2f(m_cur[r] - nm);
            const float p0v = ((ok_m0 >> r) & 1u) ? exp2f(S0[r] - nm) : 0.0f;
            const float p1v = ((ok_m1 >> r) & 1u) ? exp2f(S1[r] - nm) : 0.0f;
            sP[dt][32 * wk +      l16] = (_Float16)p0v;
            sP[dt][32 * wk + 16 + l16] = (_Float16)p1v;
            m_cur[r] = nm;
            l_cur[r] *= cf;
#pragma unroll
            for (int n = 0; n < 8; ++n) O[n][r] *= cf;
            float ps = p0v + p1v;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ps += __shfl_xor(ps, o, 32);
            if (l16 == 0) s_rsum[dt][wk] = ps;
        }
        if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int dt = get_dt(r);
            l_cur[r] += s_rsum[dt][0] + s_rsum[dt][1];
        }

        // ---- Phase C: 2 kk chunks x 32 keys, 1x8 WMMA (8x A reuse, ONLY 4 barriers!) ----
        int vk_a = s_kidx[v_kloc], vk_b = s_kidx[v_kloc + 16];
        uint4 va0 = (vk_a >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_a * 256 + v_d0)     : z4;
        uint4 va1 = (vk_a >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_a * 256 + v_d0 + 8) : z4;
        uint4 vb0 = (vk_b >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_b * 256 + v_d0)     : z4;
        uint4 vb1 = (vk_b >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_b * 256 + v_d0 + 8) : z4;

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const h8_t fa0 = __builtin_bit_cast(h8_t, va0), fa1 = __builtin_bit_cast(h8_t, va1);
            const h8_t fb0 = __builtin_bit_cast(h8_t, vb0), fb1 = __builtin_bit_cast(h8_t, vb1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d0 = v_d0 + i, d1 = d0 + 8;
                const int sw0 = ((d0 >> 1) & 3) << 3;
                const int sw1 = ((d1 >> 1) & 3) << 3;
                sKV.sVt[d0][ v_kloc       ^ sw0] = fa0[i];
                sKV.sVt[d1][ v_kloc       ^ sw1] = fa1[i];
                sKV.sVt[d0][(v_kloc + 16) ^ sw0] = fb0[i];
                sKV.sVt[d1][(v_kloc + 16) ^ sw1] = fb1[i];
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();

            if (kk == 0) {
                vk_a = s_kidx[32 + v_kloc];
                vk_b = s_kidx[48 + v_kloc];
                va0 = (vk_a >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_a * 256 + v_d0)     : z4;
                va1 = (vk_a >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_a * 256 + v_d0 + 8) : z4;
                vb0 = (vk_b >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_b * 256 + v_d0)     : z4;
                vb1 = (vk_b >= 0) ? *reinterpret_cast<const uint4*>(Vbase + (size_t)vk_b * 256 + v_d0 + 8) : z4;
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if constexpr (IS_G12) {
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const h8_t A = wmma128::ld_h8(&sP[qrow][32 * kk + 16 * sub + hi * 8]);
                    const int v_swz = ((2 * sub + hi) ^ lswz32) * 8;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int drow = 128 * wk + 16 * n + l16;
                        const h8_t B = wmma128::ld_h8(&sKV.sVt[drow][v_swz]);
                        O[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A, B, O[n]);
                    }
#endif
                } else {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
                    const h16_t A = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sP[qrow][32 * kk + 16 * sub + 0]),
                                                      *reinterpret_cast<const uint4*>(&sP[qrow][32 * kk + 16 * sub + 8]));
                    const int vs0 = ((2 * sub + 0) ^ lswz32) * 8;
                    const int vs1 = ((2 * sub + 1) ^ lswz32) * 8;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int drow = 128 * wk + 16 * n + l16;
                        const h16_t B = wmma128::pack_h16(*reinterpret_cast<const uint4*>(&sKV.sVt[drow][vs0]),
                                                          *reinterpret_cast<const uint4*>(&sKV.sVt[drow][vs1]));
                        O[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, O[n]);
                    }
#endif
                }
            }
            if constexpr (IS_G12) hy4_sync_lds(); else __syncthreads();
        }
    }

    // ---- Phase D: Normalize + Fused sigmoid(gate) -> o_h[M][NH][256] ----
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int t = q0 + get_dt(r);
        if (t >= M) continue;
        const float inv_l = 1.0f / l_cur[r];
        const size_t base_gi = ((size_t)t * NH + h) * MLA_VHEAD;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int d = 128 * wk + 16 * n + l16;
            float val = O[n][r] * inv_l;
            if (gate) val *= 1.0f / (1.0f + __expf(-gate[base_gi + d]));
            o_h[base_gi + d] = __float2half(gq::clamp_fp16_safe(val));
        }
    }
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 1) k_flash_mla_unabs64_g12(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    flash_mla_unabs_wmma64_body<MODE, true>(Q_unabs, K_tile, V_tile, sinks, gate, o_h, M, NH, p0, h0, k_lo, NKV, window, scale);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 1) k_flash_mla_unabs64_g11_rdna3(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    flash_mla_unabs_wmma64_body<MODE, false>(Q_unabs, K_tile, V_tile, sinks, gate, o_h, M, NH, p0, h0, k_lo, NKV, window, scale);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
#endif
}

template <int MODE>
__global__ void __launch_bounds__(256, 1) k_flash_mla_unabs64_g11_rdna35(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
    flash_mla_unabs_wmma64_body<MODE, false>(Q_unabs, K_tile, V_tile, sinks, gate, o_h, M, NH, p0, h0, k_lo, NKV, window, scale);
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
#endif
}

// =================================================================================================
// Stage 5b: RDNA2 (gfx103x, ZERO WMMA!) Unabsorbed Flash-MLA Prefill (BQ=32 x BKV=64, 29.0 KiB LDS -> 2 CTAs/WGP!)
//   8 waves x 4 queries/wave, 32 lanes = 2 keys/lane in Q@K^T (0 LDS softmax!) and 8 V-dims/lane in P@V!
// =================================================================================================
template <int MODE>
__global__ void __launch_bounds__(256) k_flash_mla_unabs_rdna2(
    const __half* __restrict__ Q_unabs, const __half* __restrict__ K_tile, const __half* __restrict__ V_tile,
    const float* __restrict__ sinks, const float* __restrict__ gate, __half* __restrict__ o_h,
    int M, int NH, int p0, int h0, int k_lo, int NKV, int window, float scale,
    const int32_t* __restrict__ blk_groups, const uint32_t* __restrict__ blk_qmasks,
    const int32_t* __restrict__ blk_cnt, int max_G) {
#if !defined(__gfx1200__) && !defined(__gfx1201__) && \
    !defined(__gfx1100__) && !defined(__gfx1101__) && !defined(__gfx1102__) && !defined(__gfx1103__) && \
    !defined(__gfx1150__) && !defined(__gfx1151__) && !defined(__gfx1152__) && !defined(__gfx1153__)
    const int q_blk = (int)blockIdx.x;
    const int h_loc = (int)blockIdx.y;
    const int h = h0 + h_loc;
    const int q0 = q_blk * 32;
    if (q0 >= M) return;

    __shared__ __align__(16) uint32_t sQ[32][128];   // 16,384 B (as half2)
    __shared__ __align__(16) union {
        uint32_t sK[64][34];                          //  8,704 B (64 keys x 32 half2 + 2 pad)
        uint32_t sV[16][128];                         //  8,192 B (16 keys x 128 half2)
    } sKV;
    __shared__ __align__(16) _Float16 sP[32][64];    //  4,096 B
    __shared__ int32_t s_kidx[64];                   //    256 B
    __shared__ uint32_t s_qmask[64];                 //    256 B  => Total = 29,696 B (29.0 KiB -> 2 CTAs/WGP!)

    const int tid = (int)threadIdx.x;
    const int wq = tid >> 5, lane = tid & 31;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const __half* Qbase = Q_unabs + (size_t)h * M * 256;
    {
        const int r0 = tid >> 5, c8 = tid & 31;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r0 + p * 8;
            const int t = q0 + r;
            *reinterpret_cast<uint4*>(&sQ[r][c8 * 4]) =
                (t < M) ? *reinterpret_cast<const uint4*>(Qbase + (size_t)t * 256 + c8 * 8) : z4;
        }
    }
    __syncthreads();

    const __half* Kbase = K_tile + (size_t)h_loc * NKV * 256;
    const __half* Vbase = V_tile + (size_t)h_loc * NKV * 256;

    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;
    const float sink_val = sinks[h] * LOG2E;
    float m_cur[4], l_cur[4];
    float O[4][8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        m_cur[q] = sink_val;
        l_cur[q] = 1.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O[q][d] = 0.0f;
    }

    int n_steps = 0, kt_lo = 0;
    if constexpr (MODE == MLA_WINDOW) {
        const int qpos_min = p0 + q0;
        const int qpos_max = p0 + min(M - 1, q0 + 31);
        kt_lo = max(0, qpos_min - window + 1) - k_lo;
        const int kt_hi = min(NKV - 1, qpos_max - k_lo);
        n_steps = (kt_hi >= kt_lo) ? ((kt_hi - kt_lo) / 64 + 1) : 0;
    } else if constexpr (MODE == MLA_CAUSAL) {
        kt_lo = 0;
        const int kt_hi = min(NKV - 1, p0 + min(M - 1, q0 + 31));
        n_steps = (kt_hi >= 0) ? (kt_hi / 64 + 1) : 0;
    } else {
        n_steps = (blk_cnt[q_blk] * 4 + 63) / 64;
    }
    const int32_t* bg = (MODE == MLA_LIST) ? (blk_groups + (size_t)q_blk * max_G) : nullptr;
    const uint32_t* bm = (MODE == MLA_LIST) ? (blk_qmasks + (size_t)q_blk * max_G) : nullptr;
    const int n_ugrp = (MODE == MLA_LIST) ? blk_cnt[q_blk] : 0;

    const int kr0 = tid >> 3, kc8 = tid & 7;
    const int v_kloc = tid >> 4, v_d16 = tid & 15;

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int kb = kt_lo + step * 64;
        if (tid < 64) {
            if constexpr (MODE == MLA_LIST) {
                const int ug = (step * 64 + tid) >> 2;
                const int u = tid & 3;
                if (ug < n_ugrp) {
                    const int ki = 4 * bg[ug] + u;
                    s_kidx[tid] = (ki < NKV) ? ki : -1;
                    s_qmask[tid] = bm[ug];
                } else {
                    s_kidx[tid] = -1;
                    s_qmask[tid] = 0u;
                }
            } else {
                const int ki = kb + tid;
                s_kidx[tid] = (ki >= 0 && ki < NKV) ? ki : -1;
            }
        }
        __syncthreads();

        float sc[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) { sc[q][0] = 0.f; sc[q][1] = 0.f; }
        const int ki_a = s_kidx[kr0], ki_b = s_kidx[kr0 + 32];

#pragma unroll 1
        for (int dc = 0; dc < 4; ++dc) {
            const int doff = dc * 64 + kc8 * 8;
            *reinterpret_cast<uint4*>(&sKV.sK[kr0 +  0][kc8 * 4]) = (ki_a >= 0) ? *reinterpret_cast<const uint4*>(Kbase + (size_t)ki_a * 256 + doff) : z4;
            *reinterpret_cast<uint4*>(&sKV.sK[kr0 + 32][kc8 * 4]) = (ki_b >= 0) ? *reinterpret_cast<const uint4*>(Kbase + (size_t)ki_b * 256 + doff) : z4;
            __syncthreads();
#pragma unroll
            for (int k2 = 0; k2 < 32; ++k2) {
                const uint32_t kv0 = sKV.sK[2 * lane + 0][k2];
                const uint32_t kv1 = sKV.sK[2 * lane + 1][k2];
                const int qk = dc * 32 + k2;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t qv = sQ[4 * wq + q][qk];
                    sc[q][0] = h2_dot_f32(qv, kv0, sc[q][0]);
                    sc[q][1] = h2_dot_f32(qv, kv1, sc[q][1]);
                }
            }
            __syncthreads();
        }

        const int ki0 = s_kidx[2 * lane + 0], ki1 = s_kidx[2 * lane + 1];
        const uint32_t qm0 = (MODE == MLA_LIST) ? s_qmask[2 * lane + 0] : 0u;
        const uint32_t qm1 = (MODE == MLA_LIST) ? s_qmask[2 * lane + 1] : 0u;
        const int kp0 = k_lo + ki0, kp1 = k_lo + ki1;

#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const int dt = 4 * wq + q;
            const int qpos = p0 + q0 + dt;
            const bool t_ok = (q0 + dt) < M;
            bool ok0 = t_ok && (ki0 >= 0) && (kp0 <= qpos);
            bool ok1 = t_ok && (ki1 >= 0) && (kp1 <= qpos);
            if constexpr (MODE == MLA_WINDOW) {
                ok0 = ok0 && (kp0 > qpos - window);
                ok1 = ok1 && (kp1 > qpos - window);
            } else if constexpr (MODE == MLA_LIST) {
                ok0 = ok0 && (((qm0 >> dt) & 1u) != 0u);
                ok1 = ok1 && (((qm1 >> dt) & 1u) != 0u);
            }
            const float s0 = ok0 ? (sc[q][0] * scale_log2) : -1e30f;
            const float s1 = ok1 ? (sc[q][1] * scale_log2) : -1e30f;
            float tmax = fmaxf(s0, s1);
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, o, 32));
            const float nm = fmaxf(m_cur[q], tmax);
            const float cf = exp2f(m_cur[q] - nm);
            const float p0v = ok0 ? exp2f(s0 - nm) : 0.f;
            const float p1v = ok1 ? exp2f(s1 - nm) : 0.f;
            sP[dt][2 * lane + 0] = (_Float16)p0v;
            sP[dt][2 * lane + 1] = (_Float16)p1v;
            float psum = p0v + p1v;
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) psum += __shfl_xor(psum, o, 32);
            l_cur[q] = l_cur[q] * cf + psum;
            m_cur[q] = nm;
#pragma unroll
            for (int d = 0; d < 8; ++d) O[q][d] *= cf;
        }
        __syncthreads();

#pragma unroll 1
        for (int kv_sub = 0; kv_sub < 4; ++kv_sub) {
            const int vki = s_kidx[16 * kv_sub + v_kloc];
            const int vc4 = v_d16 * 8;
            if (vki >= 0) {
                *reinterpret_cast<uint4*>(&sKV.sV[v_kloc][vc4 + 0]) = *reinterpret_cast<const uint4*>(Vbase + (size_t)vki * 256 + v_d16 * 16 + 0);
                *reinterpret_cast<uint4*>(&sKV.sV[v_kloc][vc4 + 4]) = *reinterpret_cast<const uint4*>(Vbase + (size_t)vki * 256 + v_d16 * 16 + 8);
            } else {
                *reinterpret_cast<uint4*>(&sKV.sV[v_kloc][vc4 + 0]) = z4;
                *reinterpret_cast<uint4*>(&sKV.sV[v_kloc][vc4 + 4]) = z4;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(&sKV.sV[kk][lane * 4]);
                float vf[8];
                h2_unpack(v4.x, vf[0], vf[1]);
                h2_unpack(v4.y, vf[2], vf[3]);
                h2_unpack(v4.z, vf[4], vf[5]);
                h2_unpack(v4.w, vf[6], vf[7]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float pv = (float)sP[4 * wq + q][16 * kv_sub + kk];
#pragma unroll
                    for (int d = 0; d < 8; ++d) O[q][d] = fmaf(pv, vf[d], O[q][d]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int t = q0 + 4 * wq + q;
        if (t >= M) continue;
        const float inv_l = 1.0f / l_cur[q];
        const size_t base_gi = ((size_t)t * NH + h) * MLA_VHEAD + lane * 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            float val = O[q][d] * inv_l;
            if (gate) val *= 1.0f / (1.0f + exp2f(-gate[base_gi + d] * LOG2E));
            o_h[base_gi + d] = __float2half(gq::clamp_fp16_safe(val));
        }
    }
#else
    (void)Q_unabs; (void)K_tile; (void)V_tile; (void)sinks; (void)gate; (void)o_h;
    (void)M; (void)NH; (void)p0; (void)h0; (void)k_lo; (void)NKV; (void)window; (void)scale;
    (void)blk_groups; (void)blk_qmasks; (void)blk_cnt; (void)max_G;
#endif
}

// =================================================================================================
// Host Eligibility & Zero-Extra-VRAM Dispatchers (Per-Arch Gating: RDNA4 != RDNA3 != RDNA3.5 != RDNA2)
// =================================================================================================
inline bool unabs_flash_mla_env_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_UNABS_FLASH_MLA");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 1;
    }
    return v != 0;
}

inline bool unabs_list_allowed(gq::HipArch arch) {
    static int env_v = -2;
    if (env_v == -2) {
        const char* e = getenv("HY4_UNABS_LIST");
        env_v = e ? (atoi(e) != 0 ? 1 : 0) : -1;
    }
    if (env_v >= 0) return env_v != 0;
    // RDNA2 (zero WMMA): proven 2.06x faster on MLA_LIST (8.37s -> 4.07s).
    // WMMA GPUs: MLA_WINDOW (30 SWA layers) + MLA_CAUSAL; MLA_LIST block-union visits ~2.5x keys vs absorbed.
    return arch == gq::HipArch::Rdna2;
}

struct UnabsLayout {
    int k_lo = 0, NKV = 0, HG = 0, max_G = 0;
    size_t ckv_off = 0, kpe_off = 0, bg_off = 0, bm_off = 0, bc_off = 0;
};

inline bool plan_unabs_flash_mla(int M, int NH, int p0, int mode, int window,
                                 size_t qa_bytes, size_t ctx_bytes, UnabsLayout& out) {
    if (!unabs_flash_mla_env_enabled() || g_mla_force_simple) return false;
    if (M < 128 || (NH != 32 && NH != 64)) return false;
    const gq::HipArch arch = gq::hip_device_arch();
    int k_lo = 0, k_hi = p0 + M - 1;
    if (mode == MLA_WINDOW) {
        k_lo = std::max(0, p0 - window + 1);
    } else if (mode == MLA_CAUSAL) {
        if (p0 + M > 4 * M) return false;
    } else if (mode == MLA_LIST) {
        if (!unabs_list_allowed(arch)) return false;
        if (M < 512 || (p0 + M) > 16384 || (p0 + M) > 4 * M) return false;
    } else {
        return false;
    }
    const int NKV = k_hi - k_lo + 1;
    if (NKV <= 0) return false;
    auto al256 = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
    size_t off = al256((size_t)NH * M * MLA_QHEAD * sizeof(__half));
    out.ckv_off = off; off += al256((size_t)NKV * MLA_KV_LORA * sizeof(__half));
    out.kpe_off = off; off += al256((size_t)NKV * MLA_ROPE * sizeof(__half));
    out.max_G = 0;
    if (mode == MLA_LIST) {
        const int nblk = (M + 31) / 32;
        out.max_G = (p0 + M + 3) >> 2;
        if (out.max_G > 4096) return false;
        out.bg_off = off; off += al256((size_t)nblk * out.max_G * sizeof(int32_t));
        out.bm_off = off; off += al256((size_t)nblk * out.max_G * sizeof(uint32_t));
        out.bc_off = off; off += al256((size_t)nblk * sizeof(int32_t));
    }
    if (off > qa_bytes) return false;
    const size_t per_head_kv_bytes = (size_t)NKV * (MLA_QHEAD + MLA_VHEAD) * sizeof(__half);
    // Strict per-arch L3 / Infinity Cache / MALL tiling so K_tile + V_tile stay hot in L3 between KV-proj & Flash-MLA!
    // RDNA4 (64 MB IC) & RDNA3 (80 MB IC) & RDNA2 (96 MB IC): 48 MiB (HG=8 on both chunk 0 & chunk 1 at 4K!);
    // RDNA3.5 UMA (32 MB MALL): 36 MiB (HG=4 at 8K -> 512 CTAs/launch across 40 CUs, 2x fewer launches!).
    static size_t l3_env_mb = []() {
        const char* e = getenv("HY4_UNABS_L3_MB");
        return e ? (size_t)std::max(8, atoi(e)) : 0u;
    }();
    const size_t l3_budget = l3_env_mb ? (l3_env_mb << 20)
                                       : ((arch == gq::HipArch::Rdna35) ? (36ull << 20) : (48ull << 20));
    const size_t eff_bytes = std::min(ctx_bytes, std::max(l3_budget, per_head_kv_bytes));
    int max_hg = (int)(eff_bytes / per_head_kv_bytes);
    if (max_hg < 1) return false;
    int hg = NH;
    while (hg > max_hg) hg >>= 1;
    if (hg < 1) hg = std::min(NH, max_hg);
    out.k_lo = k_lo;
    out.NKV = NKV;
    out.HG = hg;
    return true;
}

inline void mla_unabs_prep_q(hipStream_t s, const float* q_b, __half* qa_h, int M, int NH, int p0, float theta) {
    hipLaunchKernelGGL(k_pack_q_rope_unabs, dim3(M), dim3(256), 0, s, q_b, qa_h, M, NH, p0, theta);
}

inline void mla_unabs_attend_vup(
    hipStream_t s, __half* qa_h, size_t qa_bytes,
    const __half* cache, const float* sinks,
    const __half* wk_layer, const __half* wv_layer,
    const float* gate, __half* o_h,
    void* ctx_ws, size_t ctx_bytes, const MlaAttnArgs& a) {
    UnabsLayout lay{};
    if (!plan_unabs_flash_mla(a.M, a.NH, a.p0, a.mode, a.window, qa_bytes, ctx_bytes, lay)) {
        fprintf(stderr, "mla_unabs_attend_vup: plan failed unexpectedly\n");
        exit(2);
    }
    gq::hip_turbo_stats().unabs_flash_mla_hits.fetch_add(1, std::memory_order_relaxed);
    uint8_t* qa_b = reinterpret_cast<uint8_t*>(qa_h);
    __half* c_kv = reinterpret_cast<__half*>(qa_b + lay.ckv_off);
    __half* k_pe = reinterpret_cast<__half*>(qa_b + lay.kpe_off);
    int32_t* blk_groups = (a.mode == MLA_LIST) ? reinterpret_cast<int32_t*>(qa_b + lay.bg_off) : nullptr;
    uint32_t* blk_qmasks = (a.mode == MLA_LIST) ? reinterpret_cast<uint32_t*>(qa_b + lay.bm_off) : nullptr;
    int32_t* blk_cnt = (a.mode == MLA_LIST) ? reinterpret_cast<int32_t*>(qa_b + lay.bc_off) : nullptr;

    if (a.kv_q8) hipLaunchKernelGGL((k_pack_ckv<true>),  dim3(lay.NKV), dim3(256), 0, s, cache, c_kv, k_pe, lay.k_lo, lay.NKV, a.ring);
    else         hipLaunchKernelGGL((k_pack_ckv<false>), dim3(lay.NKV), dim3(256), 0, s, cache, c_kv, k_pe, lay.k_lo, lay.NKV, a.ring);

    const int nblk = (a.M + 31) / 32;
    const int nblk64 = (a.M + 63) / 64;
    if (a.mode == MLA_LIST) {
        hipLaunchKernelGGL(k_sparse_block_union, dim3(nblk), dim3(256), 0, s,
                           a.keys, a.nkeys, a.M, a.kmax, lay.max_G, blk_groups, blk_qmasks, blk_cnt);
    }

    const gq::HipArch arch = gq::hip_device_arch();
    const bool use_wmma = gq::gq_wmma_env_enabled() &&
        (arch == gq::HipArch::Rdna4 || arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35);

    for (int h0 = 0; h0 < a.NH; h0 += lay.HG) {
        const int hg = std::min(lay.HG, a.NH - h0);
        __half* K_tile = reinterpret_cast<__half*>(ctx_ws);
        __half* V_tile = K_tile + (size_t)hg * lay.NKV * MLA_QHEAD;

        if (use_wmma && arch == gq::HipArch::Rdna4) {
            hipLaunchKernelGGL(k_unabs_kv_proj_g12, dim3(7, (lay.NKV + 127) / 128, hg), dim3(256), 0, s,
                               c_kv, k_pe, wk_layer, wv_layer, K_tile, V_tile, lay.NKV, h0);
            if (a.mode == MLA_WINDOW)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g12<MLA_WINDOW>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else if (a.mode == MLA_CAUSAL)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g12<MLA_CAUSAL>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else
                hipLaunchKernelGGL((k_flash_mla_unabs_g12<MLA_LIST>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
        } else if (use_wmma && arch == gq::HipArch::Rdna3) {
            hipLaunchKernelGGL(k_unabs_kv_proj_g11_rdna3, dim3(7, (lay.NKV + 127) / 128, hg), dim3(256), 0, s,
                               c_kv, k_pe, wk_layer, wv_layer, K_tile, V_tile, lay.NKV, h0);
            if (a.mode == MLA_WINDOW)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g11_rdna3<MLA_WINDOW>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else if (a.mode == MLA_CAUSAL)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g11_rdna3<MLA_CAUSAL>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else
                hipLaunchKernelGGL((k_flash_mla_unabs_g11_rdna3<MLA_LIST>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
        } else if (use_wmma && arch == gq::HipArch::Rdna35) {
            hipLaunchKernelGGL(k_unabs_kv_proj_g11_rdna35, dim3(7, (lay.NKV + 127) / 128, hg), dim3(256), 0, s,
                               c_kv, k_pe, wk_layer, wv_layer, K_tile, V_tile, lay.NKV, h0);
            if (a.mode == MLA_WINDOW)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g11_rdna35<MLA_WINDOW>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else if (a.mode == MLA_CAUSAL)
                hipLaunchKernelGGL((k_flash_mla_unabs64_g11_rdna35<MLA_CAUSAL>), dim3(nblk64, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale);
            else
                hipLaunchKernelGGL((k_flash_mla_unabs_g11_rdna35<MLA_LIST>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
        } else {
            hipLaunchKernelGGL(k_unabs_kv_proj_rdna2, dim3(7, (lay.NKV + 63) / 64, hg), dim3(256), 0, s,
                               c_kv, k_pe, wk_layer, wv_layer, K_tile, V_tile, lay.NKV, h0);
            if (a.mode == MLA_WINDOW)
                hipLaunchKernelGGL((k_flash_mla_unabs_rdna2<MLA_WINDOW>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
            else if (a.mode == MLA_CAUSAL)
                hipLaunchKernelGGL((k_flash_mla_unabs_rdna2<MLA_CAUSAL>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
            else
                hipLaunchKernelGGL((k_flash_mla_unabs_rdna2<MLA_LIST>), dim3(nblk, hg), dim3(256), 0, s,
                    qa_h, K_tile, V_tile, sinks, gate, o_h, a.M, a.NH, a.p0, h0, lay.k_lo, lay.NKV, a.window, a.scale, blk_groups, blk_qmasks, blk_cnt, lay.max_G);
        }
    }
}

#endif  // !HY4_CUDA

}  // namespace mla_unabs
}  // namespace hipv2
}  // namespace hy4
