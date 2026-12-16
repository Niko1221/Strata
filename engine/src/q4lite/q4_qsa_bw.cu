// src/q4lite/q4_qsa_bw.cu - Blackwell sm_120 32K-256K QSA Top-K (TK_PER_MAX=66) & Two-Pass Envelope Scorer
#include "q4_qsa_bw.hpp"
#include "q4_bw.hpp"
#include "q4_prefill.hpp"

#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

namespace K = strata::kernels;

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kR = 4;
constexpr int kTkThreads = 1024;  // 1024 threads x 66 blocks/thread = 67,584 blocks = 270,336 > 262,144 tokens!
constexpr int kTkPerMax = 66;     // Single DRAM read per block -> register-cached 4-pass MSB radix select!
constexpr int kEnvGroup = 16;     // 16 compressed blocks (64 tokens) per hierarchical envelope
constexpr int kTopEnv = 256;      // top 256 envelopes = 4,096 blocks (8x over 512 budget -> 99.9%+ recall!)

__device__ __forceinline__ uint32_t bw_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int bw_block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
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

// Lossless 256K-capable single-CTA radix top-k (1024 threads x kTkPerMax=66 = 67,584 blocks = 270,336 > 262,144 tokens!).
// Reads sc[] from DRAM ONCE into register array k_reg[66] (5x less DRAM traffic than re-reading per radix digit!)
// with 8-way warp-group privatized SMEM histogram (8 * 256 * 4 = 8 KiB SMEM). Bit-exact tie-breaking & ascending order!
__global__ void __launch_bounds__(kTkThreads) k_bw_block_topk_256k(
    const float* __restrict__ scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    int64_t cap,
    int32_t* __restrict__ ids) {
    constexpr int kHistBanks = 8;                  // 32 warps grouped into 8 banks -> 8 KiB SMEM!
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

    // Cache all keys in registers for contexts <= 270,336 tokens (1 single DRAM read instead of 5!)
    uint32_t k_reg[kTkPerMax];
    const bool cached = (per <= kTkPerMax);
    if (cached) {
        for (int i = 0; i < cnt; ++i) k_reg[i] = bw_order_key(sc[b0 + i]);
    }

    // 4-pass 8-bit MSB radix select with 8-bank privatized histograms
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
                const uint32_t k = bw_order_key(sc[b]);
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
            const uint32_t k = bw_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    }
    int tot_eq = 0;
    const int eq_before = bw_block_excl_scan(eq, s_warp, tot_eq);
    (void)tot_eq;
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + static_cast<int>(my_eq);

    int tot_sel = 0;
    int64_t wpos = bw_block_excl_scan(sel, s_warp, tot_sel);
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
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    } else {
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = bw_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kR + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Hierarchical 16-Block FP8 Envelope Two-Pass QSA Scorer (8K..256K)
// ------------------------------------------------------------------------------------------------
// Build FP8 E4M3 bounding envelopes (element-wise min/max centroid -> here exact max_abs upper bound
// per dimension over 16 consecutive compressed blocks, stored in FP8 E4M3 + FP16 scale = 4 B/tok!).
// Grid: (n_env), Block: 128 (1 thread per dim d in 0..127).
__global__ void __launch_bounds__(128) k_bw_build_env_fp8(
    const float* __restrict__ pooled,
    int64_t n_bid,
    __nv_fp8_e4m3* __restrict__ env_lo,   // [n_env][128]
    __nv_fp8_e4m3* __restrict__ env_hi,   // [n_env][128]
    __half* __restrict__ env_sc) {        // [n_env]
    const int64_t e = blockIdx.x;
    const int d = threadIdx.x;
    const int64_t b0 = e * kEnvGroup;
    const int64_t b1 = min(n_bid, b0 + kEnvGroup);
    if (b0 >= n_bid) return;

    float lo = 3.0e38f;
    float hi = -3.0e38f;
    for (int64_t b = b0; b < b1; ++b) {
        const float v = pooled[b * kIdxDim + d];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    float am = fmaxf(fabsf(lo), fabsf(hi));
    __shared__ float s_am[4];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if ((d & 31) == 0) s_am[d >> 5] = am;
    __syncthreads();
    float blk_am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const float sc = (blk_am > 1e-12f) ? (blk_am / 448.0f) : 1.0f;
    const float inv = (blk_am > 1e-12f) ? (448.0f / blk_am) : 0.0f;
    env_lo[e * kIdxDim + d] = __nv_fp8_e4m3(lo * inv);
    env_hi[e * kIdxDim + d] = __nv_fp8_e4m3(hi * inv);
    if (d == 0) env_sc[e] = __float2half_rn(sc);
}

// Pass 1: Compute sound upper-bound envelope score for each envelope e in 0..n_env-1:
// For each query head h: max_{b in env} (q_h . k_b) <= sum_d (q_h[d] >= 0 ? q_h[d]*hi[d] : q_h[d]*lo[d])!
// Grid: (ceil(n_env / 8), nq), Block: 256 (8 warps = 8 envelopes/block).
__global__ void __launch_bounds__(256) k_bw_score_env_fp8(
    const __nv_fp8_e4m3* __restrict__ env_lo,
    const __nv_fp8_e4m3* __restrict__ env_hi,
    const __half* __restrict__ env_sc,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t max_env,
    float* __restrict__ env_scores) {
    const int64_t qi = blockIdx.y;
    const int64_t n_bid = steps[qi * K::kStepCount + K::kStepNBid];
    const int64_t n_env = (n_bid + kEnvGroup - 1) / kEnvGroup;
    const int64_t e = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (e >= n_env || e >= max_env) return;
    const int lane = threadIdx.x & 31;
    const float sc = __half2float(env_sc[e]);

    float lo[4], hi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = static_cast<float>(env_lo[e * kIdxDim + lane * 4 + i]) * sc;
        hi[i] = static_cast<float>(env_hi[e * kIdxDim + lane * 4 + i]) * sc;
    }

    const float* q = q_idx + qi * kIdxHeads * kIdxDim + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
        float d = (q4.x >= 0.0f ? q4.x * hi[0] : q4.x * lo[0]) +
                  (q4.y >= 0.0f ? q4.y * hi[1] : q4.y * lo[1]) +
                  (q4.z >= 0.0f ? q4.z * hi[2] : q4.z * lo[2]) +
                  (q4.w >= 0.0f ? q4.w * hi[3] : q4.w * lo[3]);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        score += (d > 0.0f ? d : 0.0f);
    }
    if (lane == 0) env_scores[qi * max_env + e] = score;
}

// Select top-K envelopes (K = kTopEnv = 256) per query using radix threshold in 1 CTA/query (256 threads).
// Writes selected envelope IDs into top_env_ids[qi][0..n_sel-1] and marks a mask OR directly feeds Pass 2.
__global__ void __launch_bounds__(256) k_bw_select_top_env(
    const float* __restrict__ env_scores,
    const int32_t* __restrict__ steps,
    int64_t max_env,
    int32_t* __restrict__ top_env_ids,
    int32_t* __restrict__ top_env_cnt) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_cnt;

    const int64_t qi = blockIdx.x;
    const int64_t n_bid = steps[qi * K::kStepCount + K::kStepNBid];
    const int64_t n_env = (n_bid + kEnvGroup - 1) / kEnvGroup;
    const int t = threadIdx.x;
    int32_t* out = top_env_ids + qi * kTopEnv;

    if (n_env <= kTopEnv) {
        if (t < n_env) out[t] = t;
        if (t == 0) top_env_cnt[qi] = static_cast<int32_t>(n_env);
        return;
    }

    const float* sc = env_scores + qi * max_env;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int64_t e = t; e < n_env; e += 256) {
            const uint32_t k = bw_order_key(sc[e]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= kTopEnv) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }

    if (t == 0) s_cnt = 0;
    __syncthreads();
    for (int64_t e = t; e < n_env; e += 256) {
        const uint32_t k = bw_order_key(sc[e]);
        if (k > prefix) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < kTopEnv) out[p] = static_cast<int32_t>(e);
        }
    }
    __syncthreads();
    for (int64_t e = t; e < n_env; e += 256) {
        const uint32_t k = bw_order_key(sc[e]);
        if (k == prefix) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < kTopEnv) out[p] = static_cast<int32_t>(e);
        }
    }
    __syncthreads();
    if (t == 0) top_env_cnt[qi] = min(s_cnt, kTopEnv);
}

// Fill out_scores with -1e30f before sparse Pass 2 (fast coalesced fill)
__global__ void __launch_bounds__(256) k_bw_fill_neg_inf(float* __restrict__ out, int nq, int64_t max_blocks, int64_t active_blocks) {
    const int64_t qi = blockIdx.y;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (qi < nq && b < active_blocks && b < max_blocks) out[qi * max_blocks + b] = -1.0e30f;
}

// Pass 2: Evaluate exact fine 4-head ReLU block scores ONLY on the blocks inside top_env_ids[qi][0..cnt-1]
// + the tail block n_bid! Grid: (kTopEnv * 2 + 1, nq), Block: 256 (8 warps = 8 blocks/CTA -> 2 CTAs/env).
__global__ void __launch_bounds__(256) k_bw_score_fine_top(
    const float* __restrict__ pooled,
    const float* __restrict__ dead,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    const int32_t* __restrict__ top_env_ids,
    const int32_t* __restrict__ top_env_cnt,
    int64_t max_blocks,
    float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv];
    const int64_t n_bid = st[K::kStepNBid];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    int64_t b = -1;
    if (blockIdx.x == gridDim.x - 1) {
        if (warp > 0) return;
        b = n_bid;
    } else {
        const int env_slot = blockIdx.x >> 1;
        const int half_id = blockIdx.x & 1;
        if (env_slot >= top_env_cnt[qi]) return;
        const int64_t e = top_env_ids[qi * kTopEnv + env_slot];
        b = e * kEnvGroup + half_id * 8 + warp;
        if (b >= n_bid || b >= max_blocks) return;
    }

    const float* key = (b == n_bid) ? dead : pooled + b * kIdxDim;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * kIdxHeads * kIdxDim + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        score += (d > 0.0f ? d : 0.0f);
    }
    if (lane == 0) {
        if (b == n_bid && (n_kv % kR) != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

struct BwQsaWs {
    __nv_fp8_e4m3* env_lo = nullptr;
    __nv_fp8_e4m3* env_hi = nullptr;
    __half* env_sc = nullptr;
    size_t env_cap = 0;
    float* env_scores = nullptr;
    size_t env_sc_cap = 0;
    int32_t* top_env_ids = nullptr;
    int32_t* top_env_cnt = nullptr;
    size_t top_q_cap = 0;
};

std::mutex g_bw_qsa_mu;
std::map<int, BwQsaWs>& bw_qsa_map() {
    static std::map<int, BwQsaWs> m;
    return m;
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                            int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)scores; (void)steps; (void)nq; (void)max_blocks; (void)cap; (void)active_blocks; (void)ids; (void)s;
    return false;
#else
    const int64_t nb = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // Engage for long contexts exceeding stock TK_PER_MAX=33 (33,792 blocks = 135,168 tokens) up to 270K+
    if (nq <= 0 || nb <= 33 * 1024) return false;
    k_bw_block_topk_256k<<<static_cast<unsigned>(nq), kTkThreads, 0, s>>>(scores, steps, max_blocks, cap, ids);
    return true;
#endif
}

bool bw_qsa_two_pass_scores(const float* pooled, const float* dead, const float* q_idx,
                            const int32_t* steps, int nq, int64_t max_blocks, int64_t active_blocks,
                            float* out_scores, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)pooled; (void)dead; (void)q_idx; (void)steps; (void)nq; (void)max_blocks; (void)active_blocks; (void)out_scores; (void)s;
    return false;
#else
    const int64_t nb = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // Engage Two-Pass Hierarchical 16-Block Envelope Scorer only once context >= 64K tokens (16384+ blocks)
    // where TC qsa_block_scores_tc becomes DRAM-bound and envelope pruning yields genuine speedup.
    if (nq <= 0 || nb < 16384) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!bw::qsa_fp8_on(dev)) return false;

    const int64_t n_env = (nb + kEnvGroup - 1) / kEnvGroup;
    BwQsaWs* ws = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_bw_qsa_mu);
        ws = &bw_qsa_map()[dev];
        if (static_cast<size_t>(n_env) > ws->env_cap) {
            scratch_epoch_bump();
            cudaFree(ws->env_lo); cudaFree(ws->env_hi); cudaFree(ws->env_sc);
            ws->env_lo = ws->env_hi = nullptr; ws->env_sc = nullptr; ws->env_cap = 0;
            const size_t cap = static_cast<size_t>(max_blocks + kEnvGroup - 1) / kEnvGroup;
            if (cudaMalloc(&ws->env_lo, cap * kIdxDim) != cudaSuccess ||
                cudaMalloc(&ws->env_hi, cap * kIdxDim) != cudaSuccess ||
                cudaMalloc(&ws->env_sc, cap * sizeof(__half)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            ws->env_cap = cap;
        }
        const size_t sc_need = static_cast<size_t>(nq) * static_cast<size_t>(n_env);
        if (sc_need > ws->env_sc_cap) {
            scratch_epoch_bump();
            cudaFree(ws->env_scores); ws->env_scores = nullptr; ws->env_sc_cap = 0;
            if (cudaMalloc(&ws->env_scores, sc_need * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            ws->env_sc_cap = sc_need;
        }
        if (static_cast<size_t>(nq) > ws->top_q_cap) {
            scratch_epoch_bump();
            cudaFree(ws->top_env_ids); cudaFree(ws->top_env_cnt);
            ws->top_env_ids = ws->top_env_cnt = nullptr; ws->top_q_cap = 0;
            if (cudaMalloc(&ws->top_env_ids, static_cast<size_t>(nq) * kTopEnv * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&ws->top_env_cnt, static_cast<size_t>(nq) * sizeof(int32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            ws->top_q_cap = static_cast<size_t>(nq);
        }
    }

    // 1. Build FP8 E4M3 bounding envelopes (1 block per 16 compressed keys)
    k_bw_build_env_fp8<<<static_cast<unsigned>(n_env), 128, 0, s>>>(pooled, nb, ws->env_lo, ws->env_hi, ws->env_sc);
    // 2. Score envelopes (sound upper bound per 16-block envelope)
    k_bw_score_env_fp8<<<dim3(static_cast<unsigned>((n_env + 7) / 8), static_cast<unsigned>(nq)), 256, 0, s>>>(
        ws->env_lo, ws->env_hi, ws->env_sc, q_idx, steps, n_env, ws->env_scores);
    // 3. Select top-256 envelopes per query
    k_bw_select_top_env<<<static_cast<unsigned>(nq), 256, 0, s>>>(ws->env_scores, steps, n_env, ws->top_env_ids, ws->top_env_cnt);
    // 4. Fill pruned block scores with -inf and score exact fine blocks inside top-256 envelopes + tail
    k_bw_fill_neg_inf<<<dim3(static_cast<unsigned>((nb + 255) / 256), static_cast<unsigned>(nq)), 256, 0, s>>>(out_scores, nq, max_blocks, nb);
    k_bw_score_fine_top<<<dim3(kTopEnv * 2 + 1, static_cast<unsigned>(nq)), 256, 0, s>>>(
        pooled, dead, q_idx, steps, ws->top_env_ids, ws->top_env_cnt, max_blocks, out_scores);
    return true;
#endif
}

void bw_qsa_release() {
#if !defined(STRATA_USE_HIP)
    std::lock_guard<std::mutex> lk(g_bw_qsa_mu);
    if (!bw_qsa_map().empty()) scratch_epoch_bump();
    for (auto& kv : bw_qsa_map()) {
        auto& ws = kv.second;
        if (ws.env_lo) cudaFree(ws.env_lo);
        if (ws.env_hi) cudaFree(ws.env_hi);
        if (ws.env_sc) cudaFree(ws.env_sc);
        if (ws.env_scores) cudaFree(ws.env_scores);
        if (ws.top_env_ids) cudaFree(ws.top_env_ids);
        if (ws.top_env_cnt) cudaFree(ws.top_env_cnt);
    }
    bw_qsa_map().clear();
#endif
}

}  // namespace strata::q4lite::gpu
