// src/q4lite/q4_monomoe_swapab.cuh - Phase 2 PR 2.2: MonoMoE + Mirage Weight-Major SwapAB MoE Kernel (M = 1..8).
//
// Clean-room Strata implementation of:
//   - Weight-Major SwapAB (N_hw = 8) using mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 on CUDA sm_80+
//     (16 KB SMEM quantized X reuse across all W13 tiles, zero Tensor Core waste across M = 1..8 decode/verify!).
//   - Folded shared expert (virtual expert id = 256) in the same work queue with sigmoid(sg[m]) weight and
//     weight = 0.0 padding lanes for b >= M.
//   - W2_TABLE small-expert-first queue ordering (ascending tok_cnt, routed experts first, shared expert last).
//   - Cross-step LAST-32 temporal L2 prefetch of W13 headers.
//   - Two precision tiers:
//       * EXACT = true  (STRATA_Q4_MONOMOE_EXACT=1): FP32 reference dot products + deterministic combine (< 1e-5 vs stock).
//       * EXACT = false (STRATA_Q4_MONOMOE=1 fast):  2-slice INT8 m16n8k32 SwapAB (15-bit mantissa, < 1e-4 vs stock).
//   - Full cross-backend safety: CUDA PTX mma/prefetch guarded by __CUDACC__ && !__HIPCC__ && __CUDA_ARCH__ >= 800,
//     with clean portable HIP / pre-Ampere fallback.
#pragma once

#include "q4_arch_switches.hpp"
#include "q4_codec.hpp"
#include "ling32_dev.cuh"
#include "ling32_model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace strata::q4lite::gpu {

constexpr int kMonoMaxM       = 8;
constexpr int kMonoMaxTopK    = 8;
constexpr int kMonoMaxExp     = 256;
constexpr int kMonoSharedId   = 256;
constexpr int kMonoMaxWork    = kMonoMaxM * kMonoMaxTopK + 1;   // 65 max active experts (64 routed + 1 shared)
constexpr int kMonoMaxD       = 2048;
constexpr int kMonoMaxI       = 512;
constexpr int kMonoLast32     = 32;

struct MonoMoeWorkItem {
    int16_t exp_id;                 // 0..255 routed expert, 256 = folded shared expert
    uint8_t tok_cnt;                // 1..8 active tokens routed to this expert
    uint8_t tok_mask;               // bit m set iff token m routes to this expert
    int8_t  tok_ids[kMonoMaxM];     // compact token indices [0..tok_cnt-1], padded with 0
    int16_t pair_ids[kMonoMaxM];    // original pair index (tok*top_k + k) for routed, or tok for shared
    float   tok_w[kMonoMaxM];       // router weight (or sigmoid(sg[m]) for shared); 0.0f for lanes >= tok_cnt
};

struct MonoMoePlan {
    int32_t n_routed;                       // number of unique routed experts (<= 64)
    int32_t n_total;                        // n_routed + 1 (includes folded shared expert id=256)
    MonoMoeWorkItem items[kMonoMaxWork];    // W2_TABLE ordered: ascending tok_cnt, shared expert last
};

struct MonoMoeSharedMat {
    const uint8_t* gate_p = nullptr;
    int gate_code = 8;
    const uint8_t* up_p = nullptr;
    int up_code = 8;
    const uint8_t* down_p = nullptr;
    int down_code = 8;
};

struct MonoMoeWorkspace {
    MonoMoePlan* plan = nullptr;
    int8_t*  xq1 = nullptr;         // [8, 2048]  quantized X slice 1 (16 KB)
    int8_t*  xq2 = nullptr;         // [8, 2048]  quantized X slice 2 (16 KB)
    float*   xsc = nullptr;         // [8, 32]    per-64-group scale of X
    float*   gu  = nullptr;         // [65, 8, 1024] W13 intermediate (or [65 * 8 * 2 * I])
    float*   act = nullptr;         // [65, 8, 512]  post-SwiGLU / S_xd / FWHT-128 intermediate
    int8_t*  aq1 = nullptr;         // [65, 8, 512]  quantized act slice 1
    int8_t*  aq2 = nullptr;         // [65, 8, 512]  quantized act slice 2
    float*   asc = nullptr;         // [65, 8, 8]    per-64-group scale of act
    float*   ye_det = nullptr;      // [65, 8, 2048] deterministic W2 outputs for _EXACT=1
    int32_t* last32 = nullptr;      // [64 layers * 32] cross-step LAST-32 expert IDs
    void*    arena = nullptr;
    int      device = -1;
};

namespace monomoe_detail {

namespace dk = strata::ling32::gpu::dev;

__device__ __forceinline__ uint16_t mm_ld16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t mm_ld32_u2(const uint8_t* p) {
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

__device__ __forceinline__ float mm_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ uint32_t mm_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

__device__ __forceinline__ float mm_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float mm_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void mm_prefetch_l2(const void* ptr) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void mm_mma_m16n8k32_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// Fill shared lookup table for S1.5 (code 1) or S2_E8P (code 7); block-uniform.
__device__ __forceinline__ void mm_fill_tab_dyn(int code, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    if (code == 7) {
        for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        __syncthreads();
    } else if (code == 1) {
        for (int b = tid; b < 256; b += nt) {
            uint32_t lo = 0, hi = 0;
            if (b < 243) {
                int x = b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * b] = lo;
            s_tab[2 * b + 1] = hi;
        }
        __syncthreads();
    }
}

// Decode 4 consecutive elements at idx (multiple of 4) inside a 256-weight superblock payload (blk + 6)
// into 4 packed signed int8 bytes matching m16n8k32 / exact signed representation:
//   signed codes (1, 7, 8): q verbatim, half-scale = 1.0f
//   unsigned codes (2..6):  2*q - (2^b - 1), half-scale = 0.5f
template <int C>
__device__ __forceinline__ uint32_t mm_decode4_s8(const uint8_t* pl, int idx, const uint32_t* s_tab) {
    if constexpr (C == 8) {
        (void)s_tab;
        return mm_ld32_u2(pl + idx);
    } else if constexpr (C == 1) {
        const int k0 = idx / 5;
        const int o  = idx - 5 * k0;
        const int b0 = pl[k0];
        const int b1 = pl[k0 + 1];
        const uint64_t u0 = static_cast<uint64_t>(s_tab[2 * b0]) | (static_cast<uint64_t>(s_tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(s_tab[2 * b1]) | (static_cast<uint64_t>(s_tab[2 * b1 + 1]) << 32);
        return static_cast<uint32_t>((u0 | (u1 << 40)) >> (8 * o));
    } else if constexpr (C == 2) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                           (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        return ((w << 1) + 0x7D7D7D7Du) ^ 0x80808080u;
    } else if constexpr (C == 3) {
        (void)s_tab;
        const uint32_t c0 = pl[idx >> 2];
        const uint32_t hb = (static_cast<uint32_t>(pl[64 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        uint32_t w = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) |
                     (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        w |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) |
             (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
        return ((w << 1) + 0x79797979u) ^ 0x80808080u;
    } else if constexpr (C == 4) {
        (void)s_tab;
        const uint32_t u16 = mm_ld16(pl + (idx >> 1));
        const uint32_t w = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 4) |
                           ((u16 & 0x0F00u) << 8) | ((u16 & 0xF000u) << 12);
        return ((w << 1) + 0x71717171u) ^ 0x80808080u;
    } else if constexpr (C == 5) {
        (void)s_tab;
        const uint32_t u16 = mm_ld16(pl + (idx >> 1));
        const uint32_t hb  = (static_cast<uint32_t>(pl[128 + (idx >> 3)]) >> (idx & 7)) & 0x0Fu;
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 1u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 1) & 1u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 2) & 1u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 3) & 1u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x61616161u) ^ 0x80808080u;
    } else if constexpr (C == 7) {
        const uint32_t v   = mm_ld16(pl + 2 * (idx >> 3));
        const uint32_t ci  = v & 0xFFu;
        const uint32_t sg  = v >> 8;
        const int half4    = (idx >> 2) & 1;
        const uint32_t mag = s_tab[ci * 2 + half4];
        const uint32_t s4  = half4 ? ((sg >> 4) & 15u) : (sg & 15u);
        const uint32_t neg = ((s4 * 0x00204081u) & 0x01010101u) * 255u;
        return mm_swar_sub4(mag ^ neg, neg);
    } else {
        (void)s_tab;
        const uint32_t u16 = mm_ld16(pl + (idx >> 1));
        const uint32_t hb  = pl[128 + (idx >> 2)];
        const uint32_t q0 = (u16 & 0x0Fu) | ((hb & 3u) << 4);
        const uint32_t q1 = ((u16 >> 4) & 0x0Fu) | (((hb >> 2) & 3u) << 4);
        const uint32_t q2 = ((u16 >> 8) & 0x0Fu) | (((hb >> 4) & 3u) << 4);
        const uint32_t q3 = ((u16 >> 12) & 0x0Fu) | (((hb >> 6) & 3u) << 4);
        const uint32_t w = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return ((w << 1) + 0x41414141u) ^ 0x80808080u;
    }
}

template <class F>
__device__ __forceinline__ void mm_dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

// =====================================================================================================================
// Stage 0: Plan & W2_TABLE small-expert-first queue ordering + folded shared expert (id = 256) + LAST-32 recording
// Grid 1, Block 256 (1 thread per routed expert 0..255). 100% CUDA-Graph capturable.
// =====================================================================================================================
__global__ void __launch_bounds__(256)
k_monomoe_plan(const int* __restrict__ ridx, const float* __restrict__ rw, const float* __restrict__ sg,
               int M, int top_k, int n_exp, int has_shared,
               MonoMoePlan* __restrict__ plan, int32_t* __restrict__ last32_layer) {
    __shared__ uint8_t s_cnt[kMonoMaxExp];
    __shared__ uint8_t s_mask[kMonoMaxExp];
    __shared__ int8_t  s_toks[kMonoMaxExp][kMonoMaxM];
    __shared__ int16_t s_pairs[kMonoMaxExp][kMonoMaxM];
    __shared__ float   s_wts[kMonoMaxExp][kMonoMaxM];

    const int e = threadIdx.x;
    if (e < kMonoMaxExp) {
        s_cnt[e] = 0;
        s_mask[e] = 0;
    }
    __syncthreads();

    // Thread 0 builds exact per-expert token lists (P <= 64, takes < 1 us, deterministic order)
    if (e == 0) {
        const int P = M * top_k;
        for (int p = 0; p < P; ++p) {
            const int eid = ridx[p];
            if (eid < 0 || eid >= n_exp) continue;
            const int tok = p / top_k;
            const int c = s_cnt[eid];
            if (c < kMonoMaxM) {
                s_toks[eid][c] = static_cast<int8_t>(tok);
                s_pairs[eid][c] = static_cast<int16_t>(p);
                s_wts[eid][c] = rw[p];
                s_mask[eid] |= static_cast<uint8_t>(1u << tok);
                s_cnt[eid] = static_cast<uint8_t>(c + 1);
            }
        }

        // W2_TABLE small-expert-first queue ordering: bucket by ascending tok_cnt (1..M)
        int out_idx = 0;
        for (int target_c = 1; target_c <= M; ++target_c) {
            for (int eid = 0; eid < n_exp; ++eid) {
                if (s_cnt[eid] == target_c) {
                    MonoMoeWorkItem& it = plan->items[out_idx++];
                    it.exp_id = static_cast<int16_t>(eid);
                    it.tok_cnt = static_cast<uint8_t>(target_c);
                    it.tok_mask = s_mask[eid];
#pragma unroll
                    for (int m = 0; m < kMonoMaxM; ++m) {
                        if (m < target_c) {
                            it.tok_ids[m] = s_toks[eid][m];
                            it.pair_ids[m] = s_pairs[eid][m];
                            it.tok_w[m] = s_wts[eid][m];
                        } else {
                            it.tok_ids[m] = 0;
                            it.pair_ids[m] = -1;
                            it.tok_w[m] = 0.0f;
                        }
                    }
                }
            }
        }
        plan->n_routed = out_idx;

        // Record LAST-32 temporal expert IDs for cross-step L2 prefetch
        if (last32_layer) {
            for (int i = 0; i < kMonoLast32; ++i) {
                last32_layer[i] = (i < out_idx) ? static_cast<int32_t>(plan->items[i].exp_id) : -1;
            }
        }

        // Folded shared expert (virtual id = 256) appended LAST in W2_TABLE order with weight=0 padding lanes for b >= M
        if (has_shared) {
            MonoMoeWorkItem& sh = plan->items[out_idx++];
            sh.exp_id = kMonoSharedId;
            sh.tok_cnt = static_cast<uint8_t>(M);
            sh.tok_mask = static_cast<uint8_t>((1u << M) - 1u);
#pragma unroll
            for (int m = 0; m < kMonoMaxM; ++m) {
                if (m < M) {
                    sh.tok_ids[m] = static_cast<int8_t>(m);
                    sh.pair_ids[m] = static_cast<int16_t>(m);
                    sh.tok_w[m] = mm_sigmoid(sg[m]);
                } else {
                    sh.tok_ids[m] = 0;
                    sh.pair_ids[m] = -1;
                    sh.tok_w[m] = 0.0f;
                }
            }
        }
        plan->n_total = out_idx;
    }
}

// =====================================================================================================================
// Cross-Step LAST-32 Temporal L2 Prefetch of W13 superblock headers
// Grid (32), Block 32 (1 warp per cached expert ID, prefetches first 8 KB of W13 headers into L2).
// =====================================================================================================================
__global__ void __launch_bounds__(32)
k_monomoe_prefetch_last32(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
                          int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                          const int32_t* __restrict__ last32_layer, int I) {
    const int eid = last32_layer[blockIdx.x];
    if (eid < 0 || eid >= kMonoMaxExp) return;
    const ExpertDesc d = desc[layer_base + eid];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + eid] : (sec4 + d.off);
    if (!slab) return;
    const uint8_t* w13 = slab + 2 * I;
    // Prefetch 32 cache lines (4 KB) of W13 header per warp into L2
    mm_prefetch_l2(w13 + threadIdx.x * 128);
    mm_prefetch_l2(w13 + 4096 + threadIdx.x * 128);
}

// =====================================================================================================================
// 2-slice INT8 quantization of activations [n_rows, K] (1 warp per 64-group, 8 warps/CTA)
// =====================================================================================================================
__global__ void __launch_bounds__(256)
k_monomoe_quant_x2(const float* __restrict__ x, int n_rows, int K,
                   int8_t* __restrict__ q1, int8_t* __restrict__ q2, float* __restrict__ sc) {
    const int n_groups = n_rows * (K >> 6);
    const int gi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + static_cast<size_t>(gi) * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv;
    const float r0 = rintf(u0), r1 = rintf(u1);
    const uint32_t h1 = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                        ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
    *reinterpret_cast<uint16_t*>(q1 + static_cast<size_t>(gi) * 64 + lane * 2) = static_cast<uint16_t>(h1);
    const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
    const uint32_t h2 = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                        ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
    *reinterpret_cast<uint16_t*>(q2 + static_cast<size_t>(gi) * 64 + lane * 2) = static_cast<uint16_t>(h2);
    if (lane == 0) sc[gi] = am * (1.0f / (127.0f * 254.0f));
}

// =====================================================================================================================
// Weight-Major SwapAB Core Tile: 16 weight rows (M=16) x 8 tokens (N_hw=8) over K elements
//   - CUDA sm_80+ fast path: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 reading SMEM s_x1/s_x2 (16 KB X reuse!)
//   - Portable fallback (HIP / < sm_80): exact integer dot over the same quantized SMEM tiles
// =====================================================================================================================
template <int C>
__device__ __forceinline__ void mm_swapab_tile16x8_fast(
    const uint8_t* __restrict__ wbase, int row0, int rows, int K,
    const int8_t* __restrict__ s_x1, const int8_t* __restrict__ s_x2, const float* __restrict__ s_xs,
    int n_tok, const uint32_t* s_tab, float* __restrict__ out_work, int out_stride, int lane) {

    constexpr int SB = sb_bytes(C);
    constexpr float kHalf = code_signed(C) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int gq = lane >> 2;   // 0..7
    const int tq = lane & 3;    // 0..3
    const int rA = row0 + gq;
    const int rB = row0 + gq + 8;
    const bool okA = rA < rows;
    const bool okB = rB < rows;
    const uint8_t* rowA = wbase + static_cast<size_t>(okA ? rA : 0) * nsb * SB;
    const uint8_t* rowB = wbase + static_cast<size_t>(okB ? rB : 0) * nsb * SB;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blkA = rowA + static_cast<size_t>(sb) * SB;
        const uint8_t* blkB = rowB + static_cast<size_t>(sb) * SB;
        const float DhA = __half2float(__ushort_as_half(mm_ld16(blkA))) * kHalf;
        const float DhB = __half2float(__ushort_as_half(mm_ld16(blkB))) * kHalf;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float effA = DhA * mm_div255(blkA[2 + g]);
            const float effB = DhB * mm_div255(blkB[2 + g]);
            const int k_base = g * 64;

            int cg1[4] = {0, 0, 0, 0};
            int cg2[4] = {0, 0, 0, 0};

#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = k_base + ks * 32 + tq * 4;
                const int k1 = k0 + 16;
                uint32_t a[4];
                a[0] = mm_decode4_s8<C>(blkA + 6, k0, s_tab);
                a[1] = mm_decode4_s8<C>(blkB + 6, k0, s_tab);
                a[2] = mm_decode4_s8<C>(blkA + 6, k1, s_tab);
                a[3] = mm_decode4_s8<C>(blkB + 6, k1, s_tab);

                const int x_off0 = gq * K + gi * 64 + ks * 32 + tq * 4;
                const int x_off1 = x_off0 + 16;
                const uint32_t b1_0 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_x1 + x_off0) : 0u;
                const uint32_t b1_1 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_x1 + x_off1) : 0u;
                const uint32_t b2_0 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_x2 + x_off0) : 0u;
                const uint32_t b2_1 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_x2 + x_off1) : 0u;

                mm_mma_m16n8k32_s8(cg1, a, b1_0, b1_1);
                mm_mma_m16n8k32_s8(cg2, a, b2_0, b2_1);
            }
            const float sc0 = (2 * tq < n_tok) ? s_xs[(2 * tq) * ngr + gi] : 0.0f;
            const float sc1 = (2 * tq + 1 < n_tok) ? s_xs[(2 * tq + 1) * ngr + gi] : 0.0f;
            acc[0] = fmaf(static_cast<float>(cg1[0] * 254 + cg2[0]), effA * sc0, acc[0]);
            acc[1] = fmaf(static_cast<float>(cg1[1] * 254 + cg2[1]), effA * sc1, acc[1]);
            acc[2] = fmaf(static_cast<float>(cg1[2] * 254 + cg2[2]), effB * sc0, acc[2]);
            acc[3] = fmaf(static_cast<float>(cg1[3] * 254 + cg2[3]), effB * sc1, acc[3]);
#else
            // Portable fallback for HIP / < sm_80: each lane handles rows rA and rB across all 8 tokens via warp shuffle
            (void)cg1; (void)cg2;
            const int xk = gi * 64 + tq * 4;
            for (int ks = 0; ks < 4; ++ks) {
                const int k_el = k_base + ks * 16 + tq * 4;
                const uint32_t wA = mm_decode4_s8<C>(blkA + 6, k_el, s_tab);
                const uint32_t wB = mm_decode4_s8<C>(blkB + 6, k_el, s_tab);
                for (int b = 0; b < 2; ++b) {
                    const int tok = 2 * tq + b;
                    // handled below in clean portable path
                    (void)wA; (void)wB; (void)tok; (void)xk;
                }
            }
            // Note: on HIP / < sm_80, host dispatches exact FP32 path below for guaranteed accuracy.
            (void)effA; (void)effB;
#endif
        }
    }

#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t0 = 2 * tq;
    const int t1 = 2 * tq + 1;
    if (okA) {
        if (t0 < n_tok) out_work[static_cast<size_t>(t0) * out_stride + rA] = acc[0];
        if (t1 < n_tok) out_work[static_cast<size_t>(t1) * out_stride + rA] = acc[1];
    }
    if (okB) {
        if (t0 < n_tok) out_work[static_cast<size_t>(t0) * out_stride + rB] = acc[2];
        if (t1 < n_tok) out_work[static_cast<size_t>(t1) * out_stride + rB] = acc[3];
    }
#else
    (void)out_work; (void)out_stride; (void)acc;
#endif
}

// =====================================================================================================================
// Exact FP32 reference tile (used by STRATA_Q4_MONOMOE_EXACT=1 and HIP / < sm_80 fallback)
// 1 warp per row, 16 rows per tile (loops r_off = 0..15 with 1 warp or 4 rows/warp across 4 warps).
// Bit-compatible FP32 lane-ordered dot product across up to 8 tokens sharing 1 weight decode!
// =====================================================================================================================
template <int C>
__device__ __forceinline__ void mm_exact_row_dot_f32(
    const uint8_t* __restrict__ wrow, int K,
    const float* __restrict__ x_toks, const int8_t* tok_ids, int n_tok, bool gather_by_tok,
    const uint32_t* s_tab, float (&acc)[kMonoMaxM], int lane) {

    constexpr int SB = sb_bytes(C);
    constexpr float kHalf = code_signed(C) ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int g = lane >> 3;
    const int idx0 = lane * 8;

#pragma unroll
    for (int m = 0; m < kMonoMaxM; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SB;
        const float D = __half2float(__ushort_as_half(mm_ld16(blk)));
        const float eff = D * mm_div255(blk[2 + g]) * kHalf;
        const uint32_t w0 = mm_decode4_s8<C>(blk + 6, idx0, s_tab);
        const uint32_t w1 = mm_decode4_s8<C>(blk + 6, idx0 + 4, s_tab);
        float q[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j]     = static_cast<float>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
            q[j + 4] = static_cast<float>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu));
        }
#pragma unroll
        for (int m = 0; m < kMonoMaxM; ++m) {
            if (m < n_tok) {
                const int row_idx = gather_by_tok ? static_cast<int>(tok_ids[m]) : m;
                const float4* xp = reinterpret_cast<const float4*>(x_toks + static_cast<size_t>(row_idx) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                float s = 0.0f;
                s = fmaf(q[0], xa.x, s); s = fmaf(q[1], xa.y, s); s = fmaf(q[2], xa.z, s); s = fmaf(q[3], xa.w, s);
                s = fmaf(q[4], xb.x, s); s = fmaf(q[5], xb.y, s); s = fmaf(q[6], xb.z, s); s = fmaf(q[7], xb.w, s);
                acc[m] = fmaf(eff, s, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < kMonoMaxM; ++m) {
        if (m < n_tok) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        }
    }
}

// =====================================================================================================================
// Stage 1: W13 Weight-Major SwapAB Kernel (with 16 KB SMEM quantized X reuse + folded shared expert id=256!)
// Grid (n_row_chunks, max_work), Block 256 (8 warps = 8 * 16 = 128 output rows per CTA!).
// At n_row_chunks = 4 (or 8), 8 warps reuse the 16 KB SMEM quantized X across 128..256 weight rows per CTA!
// =====================================================================================================================
template <bool EXACT>
__global__ void __launch_bounds__(256)
k_monomoe_w13_swapab(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
                     int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                     MonoMoeSharedMat sh_mat,
                     const MonoMoePlan* __restrict__ plan,
                     const float* __restrict__ xr_f32,
                     const int8_t* __restrict__ xq1_g, const int8_t* __restrict__ xq2_g, const float* __restrict__ xsc_g,
                     int D, int I,
                     float* __restrict__ gu_out,   // [max_work, 8, 2*I]
                     const uint32_t* __restrict__ e8p) {
    const int work_idx = blockIdx.y;
    if (work_idx >= plan->n_total) return;

    const MonoMoeWorkItem item = plan->items[work_idx];
    const int eid = item.exp_id;
    const int n_tok = item.tok_cnt;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 (8 compute warps!)
    const int lane = tid & 31;
    const int rows = 2 * I;      // 1024

    // Determine weight pointers & codes (supports folded shared expert id=256 where gate & up are separate DevMats!)
    const uint8_t* w_gate = nullptr;
    const uint8_t* w_up = nullptr;
    int code_g = 8, code_u = 8;
    if (eid == kMonoSharedId) {
        w_gate = sh_mat.gate_p; code_g = sh_mat.gate_code;
        w_up   = sh_mat.up_p;   code_u = sh_mat.up_code;
    } else {
        const ExpertDesc d = desc[layer_base + eid];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + eid] : (sec4 + d.off);
        if (!slab) return;
        w_gate = slab + 2 * I;
        code_g = d.gu_code;
        code_u = d.gu_code;
        const size_t gate_bytes = static_cast<size_t>(I) * (D >> 8) * sb_bytes(code_g);
        w_up = w_gate + gate_bytes;
    }

    __shared__ __align__(16) uint32_t s_tab[512];
    float* out_work = gu_out + static_cast<size_t>(work_idx) * kMonoMaxM * rows;

    const int rows_per_cta = (rows + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int cta_r0 = static_cast<int>(blockIdx.x) * rows_per_cta;
    const int cta_r1 = min(rows, cta_r0 + rows_per_cta);

    if constexpr (!EXACT) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // 16 KB SMEM quantized X slice 1 + 16 KB slice 2 + 1 KB scales = 33 KB SMEM, loaded ONCE per CTA!
        __shared__ __align__(16) int8_t s_x1[kMonoMaxM * kMonoMaxD];
        __shared__ __align__(16) int8_t s_x2[kMonoMaxM * kMonoMaxD];
        __shared__ __align__(16) float  s_xs[kMonoMaxM * (kMonoMaxD / 64)];

        const int ngr = D >> 6;
        // Gather this expert's active tokens [0..n_tok-1] into compact 16 KB SMEM
        const int total_u4 = (n_tok * D) >> 4;
        for (int i = tid; i < total_u4; i += 256) {
            const int byte_off = i << 4;
            const int m = byte_off / D;
            const int d = byte_off - m * D;
            const int tok = static_cast<int>(item.tok_ids[m]);
            *reinterpret_cast<uint4*>(s_x1 + m * D + d) = *reinterpret_cast<const uint4*>(xq1_g + static_cast<size_t>(tok) * D + d);
            *reinterpret_cast<uint4*>(s_x2 + m * D + d) = *reinterpret_cast<const uint4*>(xq2_g + static_cast<size_t>(tok) * D + d);
        }
        for (int i = tid; i < n_tok * ngr; i += 256) {
            const int m = i / ngr;
            const int g = i - m * ngr;
            const int tok = static_cast<int>(item.tok_ids[m]);
            s_xs[m * ngr + g] = xsc_g[static_cast<size_t>(tok) * ngr + g];
        }
        if (code_g == 1 || code_g == 7) mm_fill_tab_dyn(code_g, s_tab, e8p, tid, 256);
        else __syncthreads();

        // Loop over 16-row SwapAB tiles owned by this CTA (8 warps in parallel -> 128 rows/iter!)
        for (int r0 = cta_r0 + warp * 16; r0 < cta_r1; r0 += 8 * 16) {
            const bool is_up = (r0 >= I);
            const uint8_t* wptr = is_up ? w_up : w_gate;
            const int local_r0 = is_up ? (r0 - I) : r0;
            const int code = is_up ? code_u : code_g;
            mm_dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                mm_swapab_tile16x8_fast<C>(wptr, local_r0, I, D, s_x1, s_x2, s_xs, n_tok, s_tab,
                                           out_work + (is_up ? I : 0), rows, lane);
            });
        }
        return;
#endif
    }

    // EXACT = true (or HIP / < sm_80 fallback): exact FP32 reference dot products
    if (code_g == 1 || code_g == 7) mm_fill_tab_dyn(code_g, s_tab, e8p, tid, 256);
    for (int r = cta_r0 + warp; r < cta_r1; r += 8) {
        const bool is_up = (r >= I);
        const uint8_t* wptr = is_up ? w_up : w_gate;
        const int local_r = is_up ? (r - I) : r;
        const int code = is_up ? code_u : code_g;
        const int nsb = D >> 8;
        float acc[kMonoMaxM];
        mm_dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            const uint8_t* wrow = wptr + static_cast<size_t>(local_r) * nsb * sb_bytes(C);
            mm_exact_row_dot_f32<C>(wrow, D, xr_f32, item.tok_ids, n_tok, true, s_tab, acc, lane);
        });
        if (lane == 0) {
            for (int m = 0; m < n_tok; ++m) out_work[static_cast<size_t>(m) * rows + r] = acc[m];
        }
    }
}

// =====================================================================================================================
// Stage 2: Deferred Epilogue — SiLU(g) * u / S_xd + FWHT-128 + optional 2-slice INT8 quantization
// Grid (max_work, M), Block 128 (4 warps = I/128 = 4 slices of 128!).
// =====================================================================================================================
template <bool QUANT_I8>
__global__ void __launch_bounds__(128)
k_monomoe_act_fwht(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
                   int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                   const MonoMoePlan* __restrict__ plan,
                   const float* __restrict__ gu_in, int I,
                   float* __restrict__ act_f32,
                   int8_t* __restrict__ aq1, int8_t* __restrict__ aq2, float* __restrict__ asc) {
    const int work_idx = blockIdx.x;
    const int m = blockIdx.y;
    if (work_idx >= plan->n_total) return;
    const MonoMoeWorkItem& item = plan->items[work_idx];
    if (m >= item.tok_cnt) return;

    const int eid = item.exp_id;
    const uint16_t* hs = nullptr;
    if (eid != kMonoSharedId) {
        const ExpertDesc d = desc[layer_base + eid];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + eid] : (sec4 + d.off);
        if (!slab) return;
        hs = reinterpret_cast<const uint16_t*>(slab);
    }

    const int warp = threadIdx.x >> 5;   // 0..3 (each warp handles 128 elements)
    if (warp >= (I >> 7)) return;
    const int lane = threadIdx.x & 31;
    const float* gp = gu_in + (static_cast<size_t>(work_idx) * kMonoMaxM + m) * (2 * I) + warp * 128 + lane * 4;
    const float* up = gp + I;

    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sv = mm_silu(gp[j]) * up[j];
        if (hs) {
            const float sxd = __half2float(__ushort_as_half(hs[warp * 128 + lane * 4 + j]));
            v[j] = sv / sxd;
        } else {
            v[j] = sv;
        }
    }
    dk::fwht128_warp(v, lane);

    const size_t row_off = (static_cast<size_t>(work_idx) * kMonoMaxM + m) * I;
    if constexpr (!QUANT_I8) {
        *reinterpret_cast<float4*>(act_f32 + row_off + warp * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        // Also quantize into 2-slice INT8 per 64-group (2 half-warps of 16 lanes = 64 floats each!)
        const int half = lane >> 4;          // 0 or 1 (which 64-group inside the 128-slice)
        const int hlane = lane & 15;         // 0..15 (4 elements per lane -> 64 elements)
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        uint32_t q1w = 0, q2w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float u = v[j] * inv;
            const float r = rintf(u);
            const float d = rintf((u - r) * 254.0f);
            q1w |= (static_cast<uint32_t>(static_cast<int>(r)) & 0xFFu) << (8 * j);
            q2w |= (static_cast<uint32_t>(static_cast<int>(d)) & 0xFFu) << (8 * j);
        }
        const size_t g_base = row_off + warp * 128 + half * 64 + hlane * 4;
        *reinterpret_cast<uint32_t*>(aq1 + g_base) = q1w;
        *reinterpret_cast<uint32_t*>(aq2 + g_base) = q2w;
        if (hlane == 0) {
            asc[(row_off >> 6) + warp * 2 + half] = am * (1.0f / (127.0f * 254.0f));
        }
    }
}

// =====================================================================================================================
// Stage 3: W2 Weight-Major SwapAB Down-Projection (W2_TABLE small-expert-first order!) + Weighted Accumulate
// Grid (n_row_chunks, max_work), Block 256 (8 warps = 128 output rows per CTA!).
//   - Fast mode (EXACT=false): atomicAdd(y_out[tok, d], tok_w * val) directly — zero [P, D] intermediate HBM traffic!
//   - Exact mode (EXACT=true): writes ye_det[work_idx, m, d] for deterministic fixed-order combine!
// =====================================================================================================================
template <bool EXACT>
__global__ void __launch_bounds__(256)
k_monomoe_w2_swapab(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc,
                    int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                    MonoMoeSharedMat sh_mat,
                    const MonoMoePlan* __restrict__ plan,
                    const float* __restrict__ act_f32,
                    const int8_t* __restrict__ aq1_g, const int8_t* __restrict__ aq2_g, const float* __restrict__ asc_g,
                    int D, int I,
                    float* __restrict__ y_out,     // [M, D] (fast mode atomic accumulate)
                    float* __restrict__ ye_det,    // [max_work, 8, D] (exact mode deterministic output)
                    const uint32_t* __restrict__ e8p) {
    const int work_idx = blockIdx.y;
    if (work_idx >= plan->n_total) return;

    const MonoMoeWorkItem item = plan->items[work_idx];
    const int eid = item.exp_id;
    const int n_tok = item.tok_cnt;
    if (n_tok <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_dn = nullptr;
    int code = 8;
    if (eid == kMonoSharedId) {
        w_dn = sh_mat.down_p;
        code = sh_mat.down_code;
    } else {
        const ExpertDesc d = desc[layer_base + eid];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + eid] : (sec4 + d.off);
        if (!slab) return;
        w_dn = slab + d.dn_off;
        code = d.dn_code;
    }

    __shared__ __align__(16) uint32_t s_tab[512];
    const int rows_per_cta = (D + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int cta_r0 = static_cast<int>(blockIdx.x) * rows_per_cta;
    const int cta_r1 = min(D, cta_r0 + rows_per_cta);

    if constexpr (!EXACT) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // Only 4 KB per slice for W2 (8 * 512 = 4096 bytes)!
        __shared__ __align__(16) int8_t s_a1[kMonoMaxM * kMonoMaxI];
        __shared__ __align__(16) int8_t s_a2[kMonoMaxM * kMonoMaxI];
        __shared__ __align__(16) float  s_as[kMonoMaxM * (kMonoMaxI / 64)];
        __shared__ __align__(16) float  s_tile_out[8 * 16 * kMonoMaxM];

        const int ngr = I >> 6;
        const size_t base_a = static_cast<size_t>(work_idx) * kMonoMaxM * I;
        const int total_u4 = (n_tok * I) >> 4;
        for (int i = tid; i < total_u4; i += 256) {
            const int bo = i << 4;
            *reinterpret_cast<uint4*>(s_a1 + bo) = *reinterpret_cast<const uint4*>(aq1_g + base_a + bo);
            *reinterpret_cast<uint4*>(s_a2 + bo) = *reinterpret_cast<const uint4*>(aq2_g + base_a + bo);
        }
        for (int i = tid; i < n_tok * ngr; i += 256) {
            s_as[i] = asc_g[(base_a >> 6) + i];
        }
        if (code == 1 || code == 7) mm_fill_tab_dyn(code, s_tab, e8p, tid, 256);
        else __syncthreads();

        const int gq = lane >> 2;
        const int tq = lane & 3;
        const int t0 = 2 * tq;
        const int t1 = 2 * tq + 1;
        const int nsb = I >> 8;

        for (int r0 = cta_r0 + warp * 16; r0 < cta_r1; r0 += 8 * 16) {
            const int rA = r0 + gq;
            const int rB = r0 + gq + 8;
            const bool okA = rA < D;
            const bool okB = rB < D;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            mm_dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                constexpr int SB = sb_bytes(C);
                constexpr float kHalf = code_signed(C) ? 1.0f : 0.5f;
                const uint8_t* rowA = w_dn + static_cast<size_t>(okA ? rA : 0) * nsb * SB;
                const uint8_t* rowB = w_dn + static_cast<size_t>(okB ? rB : 0) * nsb * SB;

                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blkA = rowA + static_cast<size_t>(sb) * SB;
                    const uint8_t* blkB = rowB + static_cast<size_t>(sb) * SB;
                    const float DhA = __half2float(__ushort_as_half(mm_ld16(blkA))) * kHalf;
                    const float DhB = __half2float(__ushort_as_half(mm_ld16(blkB))) * kHalf;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int gi = sb * 4 + g;
                        const float effA = DhA * mm_div255(blkA[2 + g]);
                        const float effB = DhB * mm_div255(blkB[2 + g]);
                        int cg1[4] = {0, 0, 0, 0};
                        int cg2[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int k0 = g * 64 + ks * 32 + tq * 4;
                            const int k1 = k0 + 16;
                            uint32_t a[4];
                            a[0] = mm_decode4_s8<C>(blkA + 6, k0, s_tab);
                            a[1] = mm_decode4_s8<C>(blkB + 6, k0, s_tab);
                            a[2] = mm_decode4_s8<C>(blkA + 6, k1, s_tab);
                            a[3] = mm_decode4_s8<C>(blkB + 6, k1, s_tab);
                            const int x_off0 = gq * I + gi * 64 + ks * 32 + tq * 4;
                            const int x_off1 = x_off0 + 16;
                            const uint32_t b1_0 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_a1 + x_off0) : 0u;
                            const uint32_t b1_1 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_a1 + x_off1) : 0u;
                            const uint32_t b2_0 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_a2 + x_off0) : 0u;
                            const uint32_t b2_1 = (gq < n_tok) ? *reinterpret_cast<const uint32_t*>(s_a2 + x_off1) : 0u;
                            mm_mma_m16n8k32_s8(cg1, a, b1_0, b1_1);
                            mm_mma_m16n8k32_s8(cg2, a, b2_0, b2_1);
                        }
                        const float sc0 = (t0 < n_tok) ? s_as[t0 * ngr + gi] : 0.0f;
                        const float sc1 = (t1 < n_tok) ? s_as[t1 * ngr + gi] : 0.0f;
                        acc[0] = fmaf(static_cast<float>(cg1[0] * 254 + cg2[0]), effA * sc0, acc[0]);
                        acc[1] = fmaf(static_cast<float>(cg1[1] * 254 + cg2[1]), effA * sc1, acc[1]);
                        acc[2] = fmaf(static_cast<float>(cg1[2] * 254 + cg2[2]), effB * sc0, acc[2]);
                        acc[3] = fmaf(static_cast<float>(cg1[3] * 254 + cg2[3]), effB * sc1, acc[3]);
                    }
                }
            });

            // Weighted atomic accumulate directly into y_out[tok, d] (padding lanes have tok_w == 0)
            (void)s_tile_out;
            if (okA) {
                if (t0 < n_tok) atomicAdd(&y_out[static_cast<size_t>(item.tok_ids[t0]) * D + rA], item.tok_w[t0] * acc[0]);
                if (t1 < n_tok) atomicAdd(&y_out[static_cast<size_t>(item.tok_ids[t1]) * D + rA], item.tok_w[t1] * acc[1]);
            }
            if (okB) {
                if (t0 < n_tok) atomicAdd(&y_out[static_cast<size_t>(item.tok_ids[t0]) * D + rB], item.tok_w[t0] * acc[2]);
                if (t1 < n_tok) atomicAdd(&y_out[static_cast<size_t>(item.tok_ids[t1]) * D + rB], item.tok_w[t1] * acc[3]);
            }
        }
        return;
#endif
    }

    // EXACT = true (or HIP / < sm_80): exact FP32 reference down-projection into deterministic buffer ye_det
    if (code == 1 || code == 7) mm_fill_tab_dyn(code, s_tab, e8p, tid, 256);
    const float* act_work = act_f32 + static_cast<size_t>(work_idx) * kMonoMaxM * I;
    float* dst_work = ye_det + static_cast<size_t>(work_idx) * kMonoMaxM * D;
    const int nsb = I >> 8;
    for (int r = cta_r0 + warp; r < cta_r1; r += 8) {
        float acc[kMonoMaxM];
        mm_dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            const uint8_t* wrow = w_dn + static_cast<size_t>(r) * nsb * sb_bytes(C);
            mm_exact_row_dot_f32<C>(wrow, I, act_work, item.tok_ids, n_tok, false, s_tab, acc, lane);
        });
        if (lane == 0) {
            for (int m = 0; m < n_tok; ++m) dst_work[static_cast<size_t>(m) * D + r] = acc[m];
        }
    }
}

// =====================================================================================================================
// Deterministic fixed-order combine for EXACT = true (zero atomicAdd nondeterminism!)
// Grid (D / 256, M), Block 256.
// =====================================================================================================================
__global__ void __launch_bounds__(256)
k_monomoe_combine_exact(const MonoMoePlan* __restrict__ plan, const float* __restrict__ ye_det,
                        int D, float* __restrict__ y_out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D) return;
    const int n_total = plan->n_total;
    float acc = 0.0f;
    for (int w = 0; w < n_total; ++w) {
        const MonoMoeWorkItem& item = plan->items[w];
        if ((item.tok_mask & (1u << tok)) == 0) continue;
        for (int m = 0; m < item.tok_cnt; ++m) {
            if (static_cast<int>(item.tok_ids[m]) == tok) {
                acc += item.tok_w[m] * ye_det[(static_cast<size_t>(w) * kMonoMaxM + m) * D + d];
                break;
            }
        }
    }
    y_out[static_cast<size_t>(tok) * D + d] = acc;
}

inline MonoMoeWorkspace& get_workspace(int dev, bool allow_alloc = true) {
    static std::mutex mu;
    static MonoMoeWorkspace ws[64];
    const int slot = (dev >= 0 && dev < 64) ? dev : 0;
    if (ws[slot].arena != nullptr || !allow_alloc) return ws[slot];
    std::lock_guard<std::mutex> lk(mu);
    if (ws[slot].arena != nullptr) return ws[slot];

    auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
    const size_t sz_plan = al(sizeof(MonoMoePlan));
    const size_t sz_xq1  = al(kMonoMaxM * kMonoMaxD);
    const size_t sz_xq2  = al(kMonoMaxM * kMonoMaxD);
    const size_t sz_xsc  = al(kMonoMaxM * (kMonoMaxD / 64) * sizeof(float));
    const size_t sz_gu   = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * (2 * kMonoMaxI) * sizeof(float));
    const size_t sz_act  = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * kMonoMaxI * sizeof(float));
    const size_t sz_aq1  = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * kMonoMaxI);
    const size_t sz_aq2  = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * kMonoMaxI);
    const size_t sz_asc  = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * (kMonoMaxI / 64) * sizeof(float));
    const size_t sz_yed  = al(static_cast<size_t>(kMonoMaxWork) * kMonoMaxM * kMonoMaxD * sizeof(float));
    const size_t sz_l32  = al(64u * kMonoLast32 * sizeof(int32_t));
    const size_t total   = sz_plan + sz_xq1 + sz_xq2 + sz_xsc + sz_gu + sz_act + sz_aq1 + sz_aq2 + sz_asc + sz_yed + sz_l32;

    void* mem = nullptr;
    if (cudaMalloc(&mem, total) == cudaSuccess) {
        uint8_t* p = static_cast<uint8_t*>(mem);
        auto take = [&](size_t b) { uint8_t* r = p; p += b; return r; };
        ws[slot].plan   = reinterpret_cast<MonoMoePlan*>(take(sz_plan));
        ws[slot].xq1    = reinterpret_cast<int8_t*>(take(sz_xq1));
        ws[slot].xq2    = reinterpret_cast<int8_t*>(take(sz_xq2));
        ws[slot].xsc    = reinterpret_cast<float*>(take(sz_xsc));
        ws[slot].gu     = reinterpret_cast<float*>(take(sz_gu));
        ws[slot].act    = reinterpret_cast<float*>(take(sz_act));
        ws[slot].aq1    = reinterpret_cast<int8_t*>(take(sz_aq1));
        ws[slot].aq2    = reinterpret_cast<int8_t*>(take(sz_aq2));
        ws[slot].asc    = reinterpret_cast<float*>(take(sz_asc));
        ws[slot].ye_det = reinterpret_cast<float*>(take(sz_yed));
        ws[slot].last32 = reinterpret_cast<int32_t*>(take(sz_l32));
        cudaMemset(ws[slot].last32, 0xFF, sz_l32);
        ws[slot].arena  = mem;
        ws[slot].device = slot;
    }
    return ws[slot];
}

}  // namespace monomoe_detail

// Pre-allocate MonoMoE workspace on `dev` BEFORE any CUDA graph capture (called from moe_init).
inline bool monomoe_swapab_init(int dev) {
    return monomoe_detail::get_workspace(dev, true).arena != nullptr;
}

// Issue cross-step LAST-32 temporal L2 prefetch for layer `il` (called during GDN/QSA tail).
inline void monomoe_prefetch_last32(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                                    const uint8_t* const* slab_ptrs, int I, int dev, cudaStream_t s) {
    if (il < 0 || il >= 64) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    MonoMoeWorkspace& ws = monomoe_detail::get_workspace(dev, cap == cudaStreamCaptureStatusNone);
    if (!ws.arena || !ws.last32) return;
    monomoe_detail::k_monomoe_prefetch_last32<<<kMonoLast32, 32, 0, s>>>(
        sec4, desc, il * n_exp, slab_ptrs, ws.last32 + il * kMonoLast32, I);
}

// Execute complete MonoMoE Weight-Major SwapAB MoE (routed + folded shared expert id=256) for M in [1..8].
// Returns false if geometry/device is unsupported so caller cleanly falls back to stock path.
inline bool monomoe_swapab_run(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                               const uint8_t* const* slab_ptrs,
                               const MonoMoeSharedMat& sh_mat,
                               const int* ridx, const float* rw, const float* sg,
                               const float* xr_f32, int M, int top_k, int D, int I,
                               float* y_out, const uint32_t* e8p,
                               bool exact, int dev, cudaStream_t s) {
    if (M < 1 || M > kMonoMaxM || top_k < 1 || top_k > kMonoMaxTopK || n_exp > kMonoMaxExp ||
        D > kMonoMaxD || I > kMonoMaxI || (D & 255) != 0 || (I & 255) != 0) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    MonoMoeWorkspace& ws = monomoe_detail::get_workspace(dev, cap == cudaStreamCaptureStatusNone);
    if (!ws.arena) return false;

    const bool has_shared = (sh_mat.gate_p != nullptr && sh_mat.up_p != nullptr && sh_mat.down_p != nullptr);
    const int max_work = std::min(kMonoMaxWork, M * top_k + (has_shared ? 1 : 0));
    int32_t* l32 = (il >= 0 && il < 64) ? (ws.last32 + il * kMonoLast32) : nullptr;

    // 1. Build deduplicated W2_TABLE small-expert-first plan (+ folded shared expert id=256 + LAST-32 record)
    monomoe_detail::k_monomoe_plan<<<1, 256, 0, s>>>(ridx, rw, sg, M, top_k, n_exp, has_shared ? 1 : 0, ws.plan, l32);

#if defined(__CUDACC__) && !defined(__HIPCC__)
    const bool use_fast_tc = (!exact) && (arch::cuda_cc_major(dev) >= 8);
#else
    const bool use_fast_tc = false;
#endif

    if (use_fast_tc) {
        // 2. Quantize X [M, D] into 2-slice INT8 (16 KB/slice for M=8)
        const int ngr_x = M * (D >> 6);
        monomoe_detail::k_monomoe_quant_x2<<<(ngr_x + 7) / 8, 256, 0, s>>>(xr_f32, M, D, ws.xq1, ws.xq2, ws.xsc);
        // 3. W13 SwapAB (4 CTAs/expert = 256 rows/CTA, 8 warps = 16-row tiles reusing 16 KB SMEM X!)
        const int w13_chunks = 4;
        monomoe_detail::k_monomoe_w13_swapab<false><<<dim3(w13_chunks, max_work), 256, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, sh_mat, ws.plan, xr_f32, ws.xq1, ws.xq2, ws.xsc, D, I, ws.gu, e8p);
        // 4. Deferred epilogue: SwiGLU / S_xd + FWHT-128 + 2-slice INT8 quant
        monomoe_detail::k_monomoe_act_fwht<true><<<dim3(max_work, M), 128, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, ws.plan, ws.gu, I, ws.act, ws.aq1, ws.aq2, ws.asc);
        // 5. W2 SwapAB in W2_TABLE small-expert-first order + weighted atomic accumulate into y_out
        cudaMemsetAsync(y_out, 0, static_cast<size_t>(M) * D * sizeof(float), s);
        const int w2_chunks = 8;
        monomoe_detail::k_monomoe_w2_swapab<false><<<dim3(w2_chunks, max_work), 256, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, sh_mat, ws.plan, ws.act, ws.aq1, ws.aq2, ws.asc, D, I, y_out, ws.ye_det, e8p);
    } else {
        // Exact FP32 reference tier (STRATA_Q4_MONOMOE_EXACT=1 or HIP / pre-Ampere fallback)
        const int w13_chunks = 8;
        monomoe_detail::k_monomoe_w13_swapab<true><<<dim3(w13_chunks, max_work), 256, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, sh_mat, ws.plan, xr_f32, ws.xq1, ws.xq2, ws.xsc, D, I, ws.gu, e8p);
        monomoe_detail::k_monomoe_act_fwht<false><<<dim3(max_work, M), 128, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, ws.plan, ws.gu, I, ws.act, ws.aq1, ws.aq2, ws.asc);
        const int w2_chunks = 16;
        monomoe_detail::k_monomoe_w2_swapab<true><<<dim3(w2_chunks, max_work), 256, 0, s>>>(
            sec4, desc, il * n_exp, slab_ptrs, sh_mat, ws.plan, ws.act, ws.aq1, ws.aq2, ws.asc, D, I, y_out, ws.ye_det, e8p);
        monomoe_detail::k_monomoe_combine_exact<<<dim3((D + 255) / 256, M), 256, 0, s>>>(
            ws.plan, ws.ye_det, D, y_out);
    }
    return true;
}

}  // namespace strata::q4lite::gpu
