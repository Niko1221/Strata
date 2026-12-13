// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/q4lite/q4_qsa_r9700.cu - Radeon AI PRO R9700 (gfx1201) 128K-256K Lossless QSA Indexer & Top-K.
#include "q4_qsa_r9700.hpp"
#include "q4_r9700.hpp"

#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::q4lite::gpu {

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
namespace {

namespace K = strata::kernels;

constexpr int kIdxDim   = 128;
constexpr int kIdxHeads = 4;
constexpr int kR        = 4;
constexpr int kTkThreads = 1024;
constexpr int kTkPerMax  = 66;     // 1024 * 66 = 67,584 blocks = 270,336 > 262,144 tokens!

__device__ __forceinline__ uint32_t r97_order_key(float score) {
    const uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ int r97_block_excl_scan(int v, int* s_warp, int& total) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarps = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < nwarps) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < nwarps) s_warp[lane] = z - w;
        if (lane == nwarps - 1) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

// Single-read batched exact QSA block scorer for nq in [2, 16]:
// Reads each pooled key vector pooled[b][0..127] ONCE into registers/LDS and scores ALL nq queries!
// Each wave32 processes 1 block b: lane l holds 4 dims [4l..4l+3] (float4 load!).
// Grid: 256 CTAs (4 CTAs/CU on R9700), Block: 256 (8 waves = 8 blocks/iter).
// LDS: s_q[16][4][128] = 32 KiB -> fits 2 CTAs/CU on RDNA4 (64 KiB LDS/CU)!
// Arithmetic: exact FP32 dot + ReLU per head summed over h=0..3, dead mask -> -1e30f.
__global__ void __launch_bounds__(256) k_r97_qsa_block_scores_n16(
    const float* __restrict__ pooled,
    const float* __restrict__ dead,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int nq,
    int64_t max_blocks,
    float* __restrict__ out) {
    __shared__ float s_q[16][kIdxHeads][kIdxDim];  // 32 KiB
    __shared__ int32_t s_nbid[16];
    __shared__ int32_t s_max_nbid;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid < 16) {
        s_nbid[tid] = (tid < nq) ? steps[tid * K::kStepCount + K::kStepNBid] : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int m = 0;
        for (int q = 0; q < nq; ++q) {
            if (s_nbid[q] > m) m = s_nbid[q];
        }
        s_max_nbid = m;
    }
    __syncthreads();

    const int max_nbid = s_max_nbid;
    // Early-exit CTAs past max_nbid + 1
    if (static_cast<int64_t>(blockIdx.x) * 8 > static_cast<int64_t>(max_nbid)) return;

    // Load all nq * 4 * 128 query floats into LDS via float4
    const int total_f4 = nq * kIdxHeads * (kIdxDim / 4);
    for (int i = tid; i < total_f4; i += 256) {
        const int d4 = i & 31;
        const int hq = i >> 5;
        const int q = hq >> 2;
        const int h = hq & 3;
        *reinterpret_cast<float4*>(&s_q[q][h][d4 * 4]) =
            *reinterpret_cast<const float4*>(q_idx + static_cast<size_t>(i) * 4);
    }
    __syncthreads();

    const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
    for (int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + wave; b <= static_cast<int64_t>(max_nbid); b += stride) {
        // Check if this block is the live tail block (b == n_bid[q]) for any query
        const float dflag = (b < max_nbid) ? dead[b] : 0.0f;
        const bool is_dead = (dflag != 0.0f);
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!is_dead && b < max_nbid) {
            kv = *reinterpret_cast<const float4*>(pooled + b * kIdxDim + lane * 4);
        }
        for (int q = 0; q < nq; ++q) {
            const int nbid = s_nbid[q];
            if (b > nbid) continue;
            if (b == nbid) {
                if (lane == 0) out[static_cast<size_t>(q) * max_blocks + b] = 1.0e30f;
                continue;
            }
            if (is_dead) {
                if (lane == 0) out[static_cast<size_t>(q) * max_blocks + b] = -1.0e30f;
                continue;
            }
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&s_q[q][h][lane * 4]);
                float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                if (dot > 0.0f) score += dot;
            }
            if (lane == 0) out[static_cast<size_t>(q) * max_blocks + b] = score;
        }
    }
}

// Lossless 256K-capable single-CTA radix top-k (1024 threads x kTkPerMax=66 = 270,336 tokens, 0-ULP bit-exact!).
__global__ void __launch_bounds__(kTkThreads) k_r97_block_topk_256k(
    const float* __restrict__ scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    int64_t cap,
    int32_t* __restrict__ ids) {
    constexpr int kHistBanks = 8;
    __shared__ int s_hist[kHistBanks][256];
    __shared__ int s_tot[256];
    __shared__ int s_warp[33];
    __shared__ int s_digit;
    __shared__ int s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv];
    const int64_t n_bid = st[K::kStepNBid];
    const int64_t width = st[K::kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    const int bank = (t >> 5) & (kHistBanks - 1);

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kTkThreads) out[j] = static_cast<int32_t>(j);
        return;
    }

    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + kTkThreads - 1) / kTkThreads;
    const int64_t b0 = static_cast<int64_t>(t) * per;
    const int64_t b1 = (b0 + per < nb) ? (b0 + per) : nb;
    const int cnt = (b1 > b0) ? static_cast<int>(b1 - b0) : 0;
    const int tail_w = static_cast<int>(n_kv - n_bid * kR);
    auto weight = [&](int64_t b) -> int { return b < n_bid ? kR : tail_w; };

    uint32_t k_reg[kTkPerMax];
    const bool cached = (per <= kTkPerMax);
    if (cached) {
        for (int i = 0; i < cnt; ++i) k_reg[i] = r97_order_key(sc[b0 + i]);
    }

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = t; i < kHistBanks * 256; i += kTkThreads) s_hist[i >> 8][i & 255] = 0;
        __syncthreads();

        const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        if (cached) {
            for (int i = 0; i < cnt; ++i) {
                const int64_t b = b0 + i;
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = k_reg[i];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[bank][(k >> shift) & 255], w);
            }
        } else {
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = r97_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[bank][(k >> shift) & 255], w);
            }
        }
        __syncthreads();

        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int bnk = 0; bnk < kHistBanks; ++bnk) sum += s_hist[bnk][t];
            s_tot[t] = sum;
        }
        __syncthreads();

        if (t == 0) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + s_tot[d] >= width) break;
                cum += s_tot[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;

    int gt = 0, eq = 0;
    if (cached) {
        for (int i = 0; i < cnt; ++i) {
            const int w = weight(b0 + i);
            if (w == 0) continue;
            const uint32_t k = k_reg[i];
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    } else {
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = r97_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    }
    int tot_eq = 0;
    const int eq_before = r97_block_excl_scan(eq, s_warp, tot_eq);
    (void)tot_eq;
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + static_cast<int>(my_eq);

    int tot_sel = 0;
    int wpos = r97_block_excl_scan(sel, s_warp, tot_sel);
    (void)tot_sel;
    int64_t eq_left = my_eq;

    if (cached) {
        for (int i = 0; i < cnt; ++i) {
            const int64_t b = b0 + i;
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = k_reg[i];
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kR + c);
            } else if (k == thr && eq_left > 0) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    } else {
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = r97_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kR + c);
            } else if (k == thr && eq_left > 0) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    }
}

}  // namespace
#endif  // STRATA_USE_HIP

bool r9700_qsa_block_scores_n16(const float* pooled, const float* dead, const float* q_idx,
                                const int32_t* steps, int nq, int64_t max_blocks,
                                float* out_scores, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)pooled; (void)dead; (void)q_idx; (void)steps; (void)nq; (void)max_blocks; (void)out_scores; (void)s;
    return false;
#else
    if (nq < 2 || nq > 16 || max_blocks <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !r9700::qsa_batch_on(dev)) return false;
    k_r97_qsa_block_scores_n16<<<256, 256, 0, s>>>(pooled, dead, q_idx, steps, nq, max_blocks, out_scores);
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool r9700_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                               int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void)scores; (void)steps; (void)nq; (void)max_blocks; (void)cap; (void)active_blocks; (void)ids; (void)s;
    return false;
#else
    if (nq <= 0 || max_blocks <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !r9700::qsa_256k_on(dev)) return false;
    const int64_t eff = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (eff > static_cast<int64_t>(kTkThreads) * kTkPerMax) return false;
    k_r97_block_topk_256k<<<static_cast<unsigned>(nq), kTkThreads, 0, s>>>(scores, steps, max_blocks, cap, ids);
    return cudaGetLastError() == cudaSuccess;
#endif
}

}  // namespace strata::q4lite::gpu
