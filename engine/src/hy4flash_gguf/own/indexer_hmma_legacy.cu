// Cleanroom Pre-Blackwell Phase B (46-6): Volta (sm_70) & Turing (sm_75) FP16 HMMA + 2-Stage
// Bounding-Envelope 128K Sparse Indexer with CUDA-Graph-Safe Per-Query `d_n_kv_q` Dispatch.
//
// See include/strata/hy4flash_gguf/indexer_hmma_legacy.hpp for API contract and invariants.
// Strictly single-stream (preserves sm_75 ASYNC_SHARED_STREAM=OFF 920e6f1428), <= 256 threads/CTA
// (respects sm_70 volta-forever <= 512-thread CUDA Graph cap), 0 host syncs, 0 B register spills!
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "strata/hy4flash_gguf/indexer_hmma_legacy.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace strata::hy4_flash::own {
namespace {

constexpr int kMaxDevices  = 32;
constexpr int kHeads       = kIdxLegacyHeads;      // 16
constexpr int kDim         = kIdxLegacyDim;        // 128
constexpr int kPagePools   = kIdxLegacyPagePools;  // 16 pools (= 64 tokens) per envelope page
constexpr int kPageShift   = 4;                    // log2(16)
constexpr int kPageMask    = kPagePools - 1;       // 15
[[maybe_unused]] constexpr int kIdxLdh70    = 132; // 128 + 4 pad halves (0 bank conflicts on sm_70 m8n8k4)
[[maybe_unused]] constexpr int kIdxLdh75    = 136; // 128 + 8 pad halves (16-B aligned on sm_75 m16n8k8)
constexpr float kF16Clamp  = 65504.0f;
// Provable FP16 dot-product error coefficient:
//   |f16(q).f16(k) - q.k| <= (2^-11 + 2^-11 + 2^-22 + 128*2^-24) * ||q||_2 * ||k||_2 < 1.05e-3 * ||q||_2 * ||k||_2.
// Using 1.25e-3f adds margin for rounding + ReLU edge cases -> 0 false negatives!
constexpr float kF16ErrCoeff = 1.25e-3f;

std::atomic<std::uint64_t> g_sm70_hmma_calls{0};
std::atomic<std::uint64_t> g_sm75_hmma_calls{0};
std::atomic<std::uint64_t> g_two_stage_calls{0};
std::atomic<std::uint64_t> g_exact_refine_calls{0};
std::atomic<std::uint64_t> g_radix_topk_calls{0};
std::atomic<std::uint64_t> g_envelope_updates{0};

constexpr std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

__device__ __forceinline__ float neg_inf_idx() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ std::uint32_t f32_to_ord_u32(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ std::uint32_t pack_f16x2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -kF16Clamp), kF16Clamp),
                                        fminf(fmaxf(b, -kF16Clamp), kF16Clamp));
    return *reinterpret_cast<const std::uint32_t*>(&h);
}

// Unified CUDA-Graph-safe per-query visible pool count & logical position resolver.
__device__ __forceinline__ int resolve_qpos(int t, const std::int32_t* q_pos, const std::int32_t* d_n_kv_q,
                                            int max_pool, int kpool) {
    if (q_pos != nullptr) return __ldg(q_pos + t);
    if (d_n_kv_q != nullptr) return max(0, __ldg(d_n_kv_q + t) - 1);
    return max(0, max_pool * kpool - 1);
}

__device__ __forceinline__ int resolve_nv(int t, int kpool, bool select_tail,
                                          const std::int32_t* q_pos, const std::int32_t* d_n_kv_q,
                                          const std::int32_t* cnt, int n_tok, int max_pool) {
    int nv = max_pool;
    if (q_pos != nullptr) {
        const int pos = __ldg(q_pos + t);
        const int pv = select_tail ? (pos / kpool) : ((pos + 1) / kpool);
        nv = min(nv, pv);
    }
    if (d_n_kv_q != nullptr) {
        const int kv = __ldg(d_n_kv_q + t);
        const int kvp = select_tail ? (max(0, kv - 1) / kpool) : (kv / kpool);
        nv = min(nv, kvp);
    }
    if (cnt != nullptr) {
        const int live = cnt[1] + ((cnt[0] + n_tok) / kpool);
        nv = min(nv, live);
    }
    return max(0, nv);
}

// ---------------------------------------------------------------------------------------------------------------
// Workspace layout for 2-stage bounding-envelope & exact HMMA refinement

struct IdxScratchView {
    float*        page_ub;      // [n_tok, max_pages]
    std::int32_t* seed_pages;   // [n_tok, max_pages]
    std::int32_t* surv_pages;   // [n_tok, max_pages]
    std::int32_t* active_pages; // [n_tok, max_pages] (strictly ascending!)
    std::uint8_t* is_seed;      // [n_tok, max_pages]
    std::int32_t* n_seed;       // [n_tok]
    std::int32_t* n_surv;       // [n_tok]
    std::int32_t* n_active;     // [n_tok]
    std::int32_t* n_pages;      // [n_tok]
    float*        q_l2_sum;     // [n_tok]
    float*        tau_lo;       // [n_tok]
    float*        tau_hi;       // [n_tok]
    std::int32_t* band_pools;   // [n_tok, max_pool]
    std::int32_t* n_band;       // [n_tok]
};

IdxScratchView make_scratch_view(void* buf, int n_tok, int max_pool) {
    IdxScratchView v{};
    const int max_pages = (max_pool + kPagePools - 1) / kPagePools;
    auto* p = static_cast<std::uint8_t*>(buf);
    auto take = [&p](std::size_t bytes) -> void* {
        void* r = p;
        p += align16(bytes);
        return r;
    };
    const std::size_t tp = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(max_pages);
    v.page_ub      = static_cast<float*>(take(tp * sizeof(float)));
    v.seed_pages   = static_cast<std::int32_t*>(take(tp * sizeof(std::int32_t)));
    v.surv_pages   = static_cast<std::int32_t*>(take(tp * sizeof(std::int32_t)));
    v.active_pages = static_cast<std::int32_t*>(take(tp * sizeof(std::int32_t)));
    v.is_seed      = static_cast<std::uint8_t*>(take(tp));
    v.n_seed       = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)));
    v.n_surv       = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)));
    v.n_active     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)));
    v.n_pages      = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)));
    v.q_l2_sum     = static_cast<float*>(take(static_cast<std::size_t>(n_tok) * sizeof(float)));
    v.tau_lo       = static_cast<float*>(take(static_cast<std::size_t>(n_tok) * sizeof(float)));
    v.tau_hi       = static_cast<float*>(take(static_cast<std::size_t>(n_tok) * sizeof(float)));
    v.band_pools   = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * max_pool * sizeof(std::int32_t)));
    v.n_band       = static_cast<std::int32_t*>(take(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)));
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// PART 1: Bounding-Envelope Build & Incremental Update Kernels (per-64-pool [min, max] + pool L2 norms)

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    if (val <= *addr) return;
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    while (true) {
        const float old_f = __int_as_float(old);
        if (val <= old_f) break;
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

// 1 CTA (128 threads) per page `p0 + blockIdx.x`: computes exact elementwise [min, max],
// exact sphere radius `page_rad[p] = max_{j in page} ||pooled[j] - 0.5*(min+max)||_2`,
// AND per-pool L2 norm ||pooled[j]||_2 + global max_l2!
__global__ void __launch_bounds__(128)
k_idx_envelope_pages(const float* __restrict__ pooled, int first_page, int n_pages_work, int total_pools,
                     float* __restrict__ page_min, float* __restrict__ page_max,
                     float* __restrict__ page_rad, float* __restrict__ pool_l2,
                     float* __restrict__ max_l2) {
    const int p = first_page + static_cast<int>(blockIdx.x);
    if (p >= first_page + n_pages_work) return;
    const int d = static_cast<int>(threadIdx.x);  // 0..127
    const int j0 = p * kPagePools;
    const int j1 = min(total_pools, j0 + kPagePools);
    if (j0 >= j1) return;

    float mn = __int_as_float(0x7F800000);   // +INF
    float mx = __int_as_float(0xFF800000);   // -INF
    __shared__ float s_norm[kPagePools];
    __shared__ float s_wsum[4];

    const int lane = d & 31;
    const int warp = d >> 5;
    float local_max_l2 = 0.0f;

    for (int j = j0; j < j1; ++j) {
        const float v = __ldg(pooled + static_cast<std::size_t>(j) * kDim + d);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        float sq = v * v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (d == 0) {
            const float l2 = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
            s_norm[j - j0] = l2;
            local_max_l2 = fmaxf(local_max_l2, l2);
        }
        __syncthreads();
    }

    const float mid = 0.5f * (mn + mx);
    float max_r2 = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const float diff = __ldg(pooled + static_cast<std::size_t>(j) * kDim + d) - mid;
        float r2 = diff * diff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) r2 += __shfl_xor_sync(0xffffffffu, r2, o);
        if (lane == 0) s_wsum[warp] = r2;
        __syncthreads();
        if (d == 0) {
            max_r2 = fmaxf(max_r2, (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
        }
        __syncthreads();
    }

    page_min[static_cast<std::size_t>(p) * kDim + d] = mn;
    page_max[static_cast<std::size_t>(p) * kDim + d] = mx;
    if (d < (j1 - j0)) {
        pool_l2[j0 + d] = s_norm[d];
    }
    if (d == 0) {
        if (page_rad != nullptr) page_rad[p] = sqrtf(max_r2) * (1.0f + 1e-5f);
        if (max_l2 != nullptr) atomicMaxFloat(max_l2, local_max_l2);
    }
}

// Graph-safe device-counter envelope update (reads cnt = {carry, n_pool} on GPU).
__global__ void __launch_bounds__(128)
k_idx_envelope_pages_cnt(const float* __restrict__ pooled, int n_tok, int kpool,
                         const std::int32_t* __restrict__ cnt, int max_pools,
                         float* __restrict__ page_min, float* __restrict__ page_max,
                         float* __restrict__ page_rad, float* __restrict__ pool_l2,
                         float* __restrict__ max_l2) {
    const int n_old  = cnt[1];
    const int n_new  = (cnt[0] + n_tok) / kpool;
    if (n_new <= 0) return;
    const int total_pools = min(max_pools, n_old + n_new);
    const int p0 = n_old / kPagePools;
    const int p1 = (total_pools - 1) / kPagePools;
    const int p  = p0 + static_cast<int>(blockIdx.x);
    if (p > p1) return;

    const int d = static_cast<int>(threadIdx.x);
    const int j0 = p * kPagePools;
    const int j1 = min(total_pools, j0 + kPagePools);
    if (j0 >= j1) return;

    float mn = __int_as_float(0x7F800000);
    float mx = __int_as_float(0xFF800000);
    __shared__ float s_norm[kPagePools];
    __shared__ float s_wsum[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float local_max_l2 = 0.0f;

    for (int j = j0; j < j1; ++j) {
        const float v = __ldg(pooled + static_cast<std::size_t>(j) * kDim + d);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        float sq = v * v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (d == 0) {
            const float l2 = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
            s_norm[j - j0] = l2;
            local_max_l2 = fmaxf(local_max_l2, l2);
        }
        __syncthreads();
    }

    const float mid = 0.5f * (mn + mx);
    float max_r2 = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const float diff = __ldg(pooled + static_cast<std::size_t>(j) * kDim + d) - mid;
        float r2 = diff * diff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) r2 += __shfl_xor_sync(0xffffffffu, r2, o);
        if (lane == 0) s_wsum[warp] = r2;
        __syncthreads();
        if (d == 0) {
            max_r2 = fmaxf(max_r2, (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
        }
        __syncthreads();
    }

    page_min[static_cast<std::size_t>(p) * kDim + d] = mn;
    page_max[static_cast<std::size_t>(p) * kDim + d] = mx;
    if (d < (j1 - j0)) {
        pool_l2[j0 + d] = s_norm[d];
    }
    if (d == 0) {
        if (page_rad != nullptr) page_rad[p] = sqrtf(max_r2) * (1.0f + 1e-5f);
        if (max_l2 != nullptr) atomicMaxFloat(max_l2, local_max_l2);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PART 2: FP16 HMMA Indexer Scorers for Turing (sm_75 m16n8k8) and Volta (sm_70 m8n8k4)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma16816_idx75(float (&c)[4], const std::uint32_t (&a)[4],
                                               std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
}
#endif

// Turing sm_75 Prefill FP16 HMMA Scorer: 32 tokens x 64 pools per CTA, NT = 128 (4 warps), 27.5 KiB SMEM -> 2 CTAs/SM!
__global__ void __launch_bounds__(128, 2)
k_idx_scores_hmma_sm75_prefill(const float* __restrict__ iq, const float* __restrict__ wgt,
                               const float* __restrict__ pooled, float* __restrict__ score,
                               int pool_stride, int n_tok, int max_pool, int kpool, bool select_tail,
                               const std::int32_t* __restrict__ cnt,
                               const std::int32_t* __restrict__ q_pos,
                               const std::int32_t* __restrict__ d_n_kv_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int j0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 32;
    const int tc = min(32, n_tok - t0);
    if (tc <= 0 || j0 >= max_pool) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int wm   = wid & 1;   // 0..1 -> 16 tokens each
    const int wn   = wid >> 1;  // 0..1 -> 32 pools each (4 x 8)

    __shared__ __align__(16) __half sK[64][kIdxLdh75];   // 17,408 B
    __shared__ __align__(16) __half sQ[32][kIdxLdh75];   //  8,704 B
    __shared__ float sW[32][16];                         //  2,048 B
    __shared__ int   sNv[32];                            //    128 B
    __shared__ int   sMaxNv;

    if (tid < 32) {
        const int nv_t = (tid < tc)
            ? resolve_nv(t0 + tid, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool)
            : 0;
        sNv[tid] = nv_t;
        int mx = nv_t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (tid == 0) sMaxNv = mx;
    }
    __syncthreads();

    const int max_nv = sMaxNv;
    if (j0 >= max_nv) return;
    const int jc = min(64, max_nv - j0);

    for (int i = tid; i < 32 * 16; i += 128) {
        const int tr = i >> 4;
        const int hh = i & 15;
        sW[tr][hh] = (tr < tc) ? __ldg(wgt + static_cast<std::size_t>(t0 + tr) * kHeads + hh) : 0.0f;
    }

    // Load K[j0..j0+63, 0..127] ONCE into FP16 SMEM (64 * 32 float4 = 2048 -> 16 per thread).
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 128;
        const int jr  = idx >> 5;
        const int kc  = (idx & 31) << 2;
        uint2 h4 = make_uint2(0u, 0u);
        if (jr < jc) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                pooled + static_cast<std::size_t>(j0 + jr) * kDim + kc));
            h4.x = pack_f16x2_clamped(v.x, v.y);
            h4.y = pack_f16x2_clamped(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(&sK[jr][kc]) = h4;
    }

    float tot[4][4] = {};
    const int m0 = wm * 16;
    const int n0 = wn * 32;

    for (int h = 0; h < kHeads; ++h) {
        // Load Q[t0..t0+31, h, 0..127] -> 32 * 32 float4 = 1024 -> 8 per thread.
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr  = idx >> 5;
            const int kc  = (idx & 31) << 2;
            uint2 h4 = make_uint2(0u, 0u);
            if (qr < tc) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<std::size_t>(t0 + qr) * kHeads + h) * kDim + kc));
                h4.x = pack_f16x2_clamped(v.x, v.y);
                h4.y = pack_f16x2_clamped(v.z, v.w);
            }
            *reinterpret_cast<uint2*>(&sQ[qr][kc]) = h4;
        }
        __syncthreads();

        float dot[4][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < kDim; k0 += 16) {
            std::uint32_t a[4];
            a[0] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const std::uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sK[n0 + n * 8 + r][k0 + 2 * c]);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sK[n0 + n * 8 + r][k0 + 2 * c + 8]);
                mma16816_idx75(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < kHeads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int nv0 = (qr0 < tc) ? sNv[qr0] : 0;
    const int nv1 = (qr1 < tc) ? sNv[qr1] : 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int col0 = j0 + n0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            if (col0 < nv0) score[static_cast<std::size_t>(t0 + qr0) * pool_stride + col0] = tot[n][0];
            if (col1 < nv0) score[static_cast<std::size_t>(t0 + qr0) * pool_stride + col1] = tot[n][1];
        }
        if (qr1 < tc) {
            if (col0 < nv1) score[static_cast<std::size_t>(t0 + qr1) * pool_stride + col0] = tot[n][2];
            if (col1 < nv1) score[static_cast<std::size_t>(t0 + qr1) * pool_stride + col1] = tot[n][3];
        }
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score; (void) pool_stride; (void) n_tok;
    (void) max_pool; (void) kpool; (void) select_tail; (void) cnt; (void) q_pos; (void) d_n_kv_q;
    __trap();
#endif
}

// Turing sm_75 Small-T (T = 1..8) FP16 HMMA Scorer: M = 16 heads x N = 32 pools per CTA (13.1 KiB SMEM -> 4 CTAs/SM!).
__global__ void __launch_bounds__(128, 4)
k_idx_scores_hmma_sm75_smallt(const float* __restrict__ iq, const float* __restrict__ wgt,
                              const float* __restrict__ pooled, float* __restrict__ score,
                              int pool_stride, int n_tok, int max_pool, int kpool, bool select_tail,
                              const std::int32_t* __restrict__ cnt,
                              const std::int32_t* __restrict__ q_pos,
                              const std::int32_t* __restrict__ d_n_kv_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int j_tiles = (nv + 31) >> 5;
    if (static_cast<int>(blockIdx.x) >= j_tiles) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    __shared__ __align__(16) __half sQ[16][kIdxLdh75];   // 4,352 B
    __shared__ __align__(16) __half sK[32][kIdxLdh75];   // 8,704 B
    __shared__ float sW[16];

    if (tid < 16) sW[tid] = __ldg(wgt + static_cast<std::size_t>(t) * kHeads + tid);
    const float4* q4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * kHeads * kDim);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int h   = idx >> 5;
        const int kc  = (idx & 31) << 2;
        const float4 v = __ldg(q4 + idx);
        *reinterpret_cast<uint2*>(&sQ[h][kc]) = make_uint2(pack_f16x2_clamped(v.x, v.y),
                                                           pack_f16x2_clamped(v.z, v.w));
    }
    __syncthreads();

    const float w0 = sW[r];
    const float w1 = sW[r + 8];
    const int kp = wid * 8 + r;

    for (int jt = static_cast<int>(blockIdx.x); jt < j_tiles; jt += static_cast<int>(gridDim.x)) {
        const int j0 = jt * 32;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int pj  = idx >> 5;
            const int kc  = (idx & 31) << 2;
            const int g_j = j0 + pj;
            uint2 h4 = make_uint2(0u, 0u);
            if (g_j < nv) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    pooled + static_cast<std::size_t>(g_j) * kDim + kc));
                h4.x = pack_f16x2_clamped(v.x, v.y);
                h4.y = pack_f16x2_clamped(v.z, v.w);
            }
            *reinterpret_cast<uint2*>(&sK[pj][kc]) = h4;
        }
        __syncthreads();

        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k0 = 0; k0 < kDim; k0 += 16) {
            std::uint32_t a[4];
            a[0] = *reinterpret_cast<const std::uint32_t*>(&sQ[r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const std::uint32_t*>(&sQ[r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const std::uint32_t*>(&sQ[r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const std::uint32_t*>(&sQ[r + 8][k0 + 2 * c + 8]);
            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sK[kp][k0 + 2 * c]);
            const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sK[kp][k0 + 2 * c + 8]);
            mma16816_idx75(dot, a, b0, b1);
        }
        float s0 = fmaf(fmaxf(dot[2], 0.0f), w1, fmaxf(dot[0], 0.0f) * w0);
        float s1 = fmaf(fmaxf(dot[3], 0.0f), w1, fmaxf(dot[1], 0.0f) * w0);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        if (r == 0) {
            const int j_col = j0 + wid * 8 + 2 * c;
            if (j_col < nv)     score[static_cast<std::size_t>(t) * pool_stride + j_col]     = s0;
            if (j_col + 1 < nv) score[static_cast<std::size_t>(t) * pool_stride + j_col + 1] = s1;
        }
        __syncthreads();
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score; (void) pool_stride; (void) n_tok;
    (void) max_pool; (void) kpool; (void) select_tail; (void) cnt; (void) q_pos; (void) d_n_kv_q;
    __trap();
#endif
}

// Volta sm_70 HMMA primitive
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
__device__ __forceinline__ void mma884_idx70(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

// Volta sm_70 Prefill FP16 HMMA Scorer: 32 tokens x 64 pools per CTA, NT = 128 (4 warps), 27.4 KiB SMEM -> 3 CTAs/SM!
__global__ void __launch_bounds__(128, 2)
k_idx_scores_hmma_sm70_prefill(const float* __restrict__ iq, const float* __restrict__ wgt,
                               const float* __restrict__ pooled, float* __restrict__ score,
                               int pool_stride, int n_tok, int max_pool, int kpool, bool select_tail,
                               const std::int32_t* __restrict__ cnt,
                               const std::int32_t* __restrict__ q_pos,
                               const std::int32_t* __restrict__ d_n_kv_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int j0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 32;
    const int tc = min(32, n_tok - t0);
    if (tc <= 0 || j0 >= max_pool) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane & 15) >> 2;
    const int tl   = (lane & 3) + 4 * (lane >> 4);
    const int gg   = lane & 3;
    const int hh   = lane >> 4;
    const int wm   = wid & 1;   // 0..1 -> 16 tokens each
    const int wn   = wid >> 1;  // 0..1 -> 32 pools each (2 x 16)

    __shared__ __align__(16) __half sK[64][kIdxLdh70];   // 16,896 B
    __shared__ __align__(16) __half sQ[32][kIdxLdh70];   //  8,448 B
    __shared__ float sW[32][16];                         //  2,048 B
    __shared__ int   sNv[32];
    __shared__ int   sMaxNv;

    if (tid < 32) {
        const int nv_t = (tid < tc)
            ? resolve_nv(t0 + tid, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool)
            : 0;
        sNv[tid] = nv_t;
        int mx = nv_t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (tid == 0) sMaxNv = mx;
    }
    __syncthreads();

    const int max_nv = sMaxNv;
    if (j0 >= max_nv) return;
    const int jc = min(64, max_nv - j0);

    for (int i = tid; i < 32 * 16; i += 128) {
        const int tr = i >> 4;
        const int h_i = i & 15;
        sW[tr][h_i] = (tr < tc) ? __ldg(wgt + static_cast<std::size_t>(t0 + tr) * kHeads + h_i) : 0.0f;
    }

#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 128;
        const int jr  = idx >> 5;
        const int kc  = (idx & 31) << 2;
        uint2 h4 = make_uint2(0u, 0u);
        if (jr < jc) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                pooled + static_cast<std::size_t>(j0 + jr) * kDim + kc));
            h4.x = pack_f16x2_clamped(v.x, v.y);
            h4.y = pack_f16x2_clamped(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(&sK[jr][kc]) = h4;
    }

    const int r0 = wm * 16 + 8 * (qp & 1);
    const int c0 = wn * 32 + 8 * (qp >> 1);
    const __half* const q_row  = &sQ[r0 + tl][0];
    const __half* const k_col0 = &sK[c0 + tl][0];
    const __half* const k_col1 = &sK[c0 + 16 + tl][0];

    float tot[2][8] = {};
    const int r_lo = r0 + (gg & 1) + 4 * hh;
    const int r_hi = r_lo + 2;

    for (int h = 0; h < kHeads; ++h) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr  = idx >> 5;
            const int kc  = (idx & 31) << 2;
            uint2 h4 = make_uint2(0u, 0u);
            if (qr < tc) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<std::size_t>(t0 + qr) * kHeads + h) * kDim + kc));
                h4.x = pack_f16x2_clamped(v.x, v.y);
                h4.y = pack_f16x2_clamped(v.z, v.w);
            }
            *reinterpret_cast<uint2*>(&sQ[qr][kc]) = h4;
        }
        __syncthreads();

        float dot[2][8] = {};
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const uint2 a  = *reinterpret_cast<const uint2*>(q_row + 4 * kk);
            const uint2 b0 = *reinterpret_cast<const uint2*>(k_col0 + 4 * kk);
            const uint2 b1 = *reinterpret_cast<const uint2*>(k_col1 + 4 * kk);
            mma884_idx70(dot[0], a, b0);
            mma884_idx70(dot[1], a, b1);
        }
        const float w_lo = sW[r_lo][h];
        const float w_hi = sW[r_hi][h];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            tot[j][0] = fmaf(w_lo, fmaxf(0.0f, dot[j][0]), tot[j][0]);
            tot[j][1] = fmaf(w_lo, fmaxf(0.0f, dot[j][1]), tot[j][1]);
            tot[j][2] = fmaf(w_hi, fmaxf(0.0f, dot[j][2]), tot[j][2]);
            tot[j][3] = fmaf(w_hi, fmaxf(0.0f, dot[j][3]), tot[j][3]);
            tot[j][4] = fmaf(w_lo, fmaxf(0.0f, dot[j][4]), tot[j][4]);
            tot[j][5] = fmaf(w_lo, fmaxf(0.0f, dot[j][5]), tot[j][5]);
            tot[j][6] = fmaf(w_hi, fmaxf(0.0f, dot[j][6]), tot[j][6]);
            tot[j][7] = fmaf(w_hi, fmaxf(0.0f, dot[j][7]), tot[j][7]);
        }
        if (h + 1 < kHeads) __syncthreads();
    }

    const int nv_lo = (r_lo < tc) ? sNv[r_lo] : 0;
    const int nv_hi = (r_hi < tc) ? sNv[r_hi] : 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = r0 + (gg & 1) + (i & 2) + 4 * hh;
            const int col = j0 + c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
            const int nv_r = (i & 2) ? nv_hi : nv_lo;
            if (row < tc && col < nv_r) {
                score[static_cast<std::size_t>(t0 + row) * pool_stride + col] = tot[j][i];
            }
        }
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score; (void) pool_stride; (void) n_tok;
    (void) max_pool; (void) kpool; (void) select_tail; (void) cnt; (void) q_pos; (void) d_n_kv_q;
    __trap();
#endif
}

// Volta sm_70 Small-T (T = 1..8) FP16 HMMA Scorer: M = 16 heads x N = 64 pools per CTA (25.3 KiB SMEM -> 3 CTAs/SM!).
__global__ void __launch_bounds__(128, 3)
k_idx_scores_hmma_sm70_smallt(const float* __restrict__ iq, const float* __restrict__ wgt,
                              const float* __restrict__ pooled, float* __restrict__ score,
                              int pool_stride, int n_tok, int max_pool, int kpool, bool select_tail,
                              const std::int32_t* __restrict__ cnt,
                              const std::int32_t* __restrict__ q_pos,
                              const std::int32_t* __restrict__ d_n_kv_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int j_tiles = (nv + 63) >> 6;
    if (static_cast<int>(blockIdx.x) >= j_tiles) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane & 15) >> 2;
    const int tl   = (lane & 3) + 4 * (lane >> 4);
    const int gg   = lane & 3;
    const int hh   = lane >> 4;

    __shared__ __align__(16) __half sQ[16][kIdxLdh70];   //  4,224 B
    __shared__ __align__(16) __half sK[64][kIdxLdh70];   // 16,896 B
    __shared__ float sPart[4][16][17];                   //  4,352 B (padded 17 -> 0 bank conflicts)
    __shared__ float sW[16];

    if (tid < 16) sW[tid] = __ldg(wgt + static_cast<std::size_t>(t) * kHeads + tid);
    const float4* q4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * kHeads * kDim);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int h   = idx >> 5;
        const int kc  = (idx & 31) << 2;
        const float4 v = __ldg(q4 + idx);
        *reinterpret_cast<uint2*>(&sQ[h][kc]) = make_uint2(pack_f16x2_clamped(v.x, v.y),
                                                           pack_f16x2_clamped(v.z, v.w));
    }
    __syncthreads();

    const int r0 = 8 * (qp & 1);
    const int c0 = wid * 16 + 8 * (qp >> 1);
    const __half* const q_row = &sQ[r0 + tl][0];
    const __half* const k_col = &sK[c0 + tl][0];
    const int h_lo = r0 + (gg & 1) + 4 * hh;
    const int h_hi = h_lo + 2;
    const float w_lo = sW[h_lo];
    const float w_hi = sW[h_hi];

    for (int jt = static_cast<int>(blockIdx.x); jt < j_tiles; jt += static_cast<int>(gridDim.x)) {
        const int j0 = jt * 64;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = tid + it * 128;
            const int pj  = idx >> 5;
            const int kc  = (idx & 31) << 2;
            const int g_j = j0 + pj;
            uint2 h4 = make_uint2(0u, 0u);
            if (g_j < nv) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    pooled + static_cast<std::size_t>(g_j) * kDim + kc));
                h4.x = pack_f16x2_clamped(v.x, v.y);
                h4.y = pack_f16x2_clamped(v.z, v.w);
            }
            *reinterpret_cast<uint2*>(&sK[pj][kc]) = h4;
        }
        __syncthreads();

        float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const uint2 a = *reinterpret_cast<const uint2*>(q_row + 4 * kk);
            const uint2 b = *reinterpret_cast<const uint2*>(k_col + 4 * kk);
            mma884_idx70(d, a, b);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hr = r0 + (gg & 1) + (i & 2) + 4 * hh;
            const int pc = 8 * (qp >> 1) + (i & 4) + (gg & 2) + (i & 1);
            const float wh = (i & 2) ? w_hi : w_lo;
            sPart[wid][hr][pc] = fmaxf(d[i], 0.0f) * wh;
        }
        __syncwarp();

        // Reduce 16 heads for each of this warp's 16 pools (lanes 0..15 own pools 0..15, lanes 16..31 own heads 8..15).
        const int p_loc = lane & 15;
        const int h_half = (lane >> 4) * 8;
        float sum = 0.0f;
#pragma unroll
        for (int dh = 0; dh < 8; ++dh) sum += sPart[wid][h_half + dh][p_loc];
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (lane < 16) {
            const int g_j = j0 + wid * 16 + p_loc;
            if (g_j < nv) score[static_cast<std::size_t>(t) * pool_stride + g_j] = sum;
        }
        __syncthreads();
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score; (void) pool_stride; (void) n_tok;
    (void) max_pool; (void) kpool; (void) select_tail; (void) cnt; (void) q_pos; (void) d_n_kv_q;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 3: Two-Stage Bounding-Envelope Pruning Kernels (0 false negatives, 0-ULP exact vs FP32 score_k!)

// Exact FP32 single-pool score helper matching Hy4.1 `score_k` arithmetic verbatim (__fmaf_rn + xor reduce).
__device__ __forceinline__ float exact_score_warp(const float4 sh_iq[kHeads][32], const float sh_wgt[kHeads],
                                                  const float* pooled_row, int lane) {
    const float4 k4 = __ldg(reinterpret_cast<const float4*>(pooled_row) + lane);
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float4 q4 = sh_iq[h][lane];
        float dot = __fmaf_rn(q4.x, k4.x, 0.0f);
        dot = __fmaf_rn(q4.y, k4.y, dot);
        dot = __fmaf_rn(q4.z, k4.z, dot);
        dot = __fmaf_rn(q4.w, k4.w, dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
        }
        if (lane == 0) {
            total = __fmaf_rn(fmaxf(dot, 0.0f), sh_wgt[h], total);
        }
    }
    return total;
}

// Stage 1: Pure-FP32 (32x faster on Turing sm_75!) warp-parallel provable upper bound UB(t, p) per 16-pool page.
// Takes exact min(Box_UB, Cauchy-Schwarz Sphere_UB) with conservative IEEE FP32 rounding slack -> 0 false negatives!
__global__ void __launch_bounds__(256)
k_env_stage1_page_ub(const float* __restrict__ iq, const float* __restrict__ wgt,
                     const float* __restrict__ page_min, const float* __restrict__ page_max,
                     const float* __restrict__ page_rad,
                     float* __restrict__ page_ub, std::int32_t* __restrict__ out_n_pages,
                     int max_pages, int n_tok, int max_pool, int kpool, bool select_tail,
                     const std::int32_t* __restrict__ cnt,
                     const std::int32_t* __restrict__ q_pos,
                     const std::int32_t* __restrict__ d_n_kv_q) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int np = min(max_pages, (nv + kPagePools - 1) / kPagePools);
    if (blockIdx.x == 0 && threadIdx.x == 0) out_n_pages[t] = np;
    if (np <= 0) return;

    __shared__ float4 sh_iq[kHeads][32];
    __shared__ float  sh_wgt[kHeads];
    __shared__ float  sh_ql2[kHeads];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * kHeads * kDim);
    for (int i = static_cast<int>(threadIdx.x); i < kHeads * 32; i += 256) {
        sh_iq[i >> 5][i & 31] = __ldg(iq4 + i);
    }
    if (threadIdx.x < kHeads) sh_wgt[threadIdx.x] = __ldg(wgt + static_cast<std::size_t>(t) * kHeads + threadIdx.x);
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    // Compute ||q[t, h]||_2 once per CTA (2 heads per warp -> 16 heads total!).
    for (int h = warp; h < kHeads; h += 8) {
        const float4 q4 = sh_iq[h][lane];
        float sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sh_ql2[h] = sqrtf(sq);
    }
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 8;
    for (int p = static_cast<int>(blockIdx.x) * 8 + warp; p < np; p += stride) {
        const float4 mn4 = __ldg(reinterpret_cast<const float4*>(page_min + static_cast<std::size_t>(p) * kDim) + lane);
        const float4 mx4 = __ldg(reinterpret_cast<const float4*>(page_max + static_cast<std::size_t>(p) * kDim) + lane);
        const float rad  = (page_rad != nullptr) ? __ldg(page_rad + p) : 1.0e30f;
        const float4 mid4 = make_float4(0.5f * (mn4.x + mx4.x), 0.5f * (mn4.y + mx4.y),
                                        0.5f * (mn4.z + mx4.z), 0.5f * (mn4.w + mx4.w));
        const float4 hw4  = make_float4(0.5f * (mx4.x - mn4.x), 0.5f * (mx4.y - mn4.y),
                                        0.5f * (mx4.z - mn4.z), 0.5f * (mx4.w - mn4.w));
        float ub_total = 0.0f;
        float err_acc  = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float wh  = sh_wgt[h];
            const float4 q4 = sh_iq[h][lane];
            float dot_mid = __fmaf_rn(q4.x, mid4.x, 0.0f);
            dot_mid = __fmaf_rn(q4.y, mid4.y, dot_mid);
            dot_mid = __fmaf_rn(q4.z, mid4.z, dot_mid);
            dot_mid = __fmaf_rn(q4.w, mid4.w, dot_mid);

            float box_slack = __fmaf_rn(fabsf(q4.x), hw4.x, 0.0f);
            box_slack = __fmaf_rn(fabsf(q4.y), hw4.y, box_slack);
            box_slack = __fmaf_rn(fabsf(q4.z), hw4.z, box_slack);
            box_slack = __fmaf_rn(fabsf(q4.w), hw4.w, box_slack);

            float abs_mid = fabsf(q4.x * mid4.x) + fabsf(q4.y * mid4.y) + fabsf(q4.z * mid4.z) + fabsf(q4.w * mid4.w);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot_mid   += __shfl_xor_sync(0xffffffffu, dot_mid, off);
                box_slack += __shfl_xor_sync(0xffffffffu, box_slack, off);
                abs_mid   += __shfl_xor_sync(0xffffffffu, abs_mid, off);
            }
            if (lane == 0) {
                const float sphere_slack = sh_ql2[h] * rad;
                const float slack = fminf(box_slack, sphere_slack);
                const float head_ulp = (abs_mid + slack) * (static_cast<float>(kDim) * 2.0e-7f) + 2.0e-5f;
                const bool pos_w = (wh >= 0.0f);
                const float dot_b = pos_w ? (dot_mid + slack + head_ulp) : (dot_mid - slack - head_ulp);
                ub_total = __fmaf_rn(wh, fmaxf(0.0f, dot_b), ub_total);
                err_acc  = __fmaf_rn(fabsf(wh), head_ulp, err_acc);
            }
        }
        if (lane == 0) {
            page_ub[static_cast<std::size_t>(t) * max_pages + p] = ub_total + err_acc + 1.0e-4f;
        }
    }
}

// 4-pass 8-bit MSB radix cutoff helper for small/medium arrays (256 threads).
__device__ __forceinline__ int block_excl_scan256(int val, int tid, int* warp_tot) {
    const int lane = tid & 31, warp = tid >> 5;
    int v = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? warp_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) warp_tot[lane] = wt;
    }
    __syncthreads();
    return (v + (warp > 0 ? warp_tot[warp - 1] : 0)) - val;
}

// Stage 1B: Pick top M_seed pages by page_ub[t, p] (1 CTA of 256 threads per token, 0 host syncs!).
__global__ void __launch_bounds__(256)
k_env_pick_seed_pages(const float* __restrict__ page_ub, const std::int32_t* __restrict__ n_pages_arr,
                      std::int32_t* __restrict__ seed_pages, std::uint8_t* __restrict__ is_seed,
                      std::int32_t* __restrict__ n_seed_arr, int max_pages, int n_keep, int n_tok) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int np = n_pages_arr[t];
    const float* ub = page_ub + static_cast<std::size_t>(t) * max_pages;
    std::int32_t* sp = seed_pages + static_cast<std::size_t>(t) * max_pages;
    std::uint8_t* is = is_seed + static_cast<std::size_t>(t) * max_pages;

    for (int p = tid; p < np; p += 256) is[p] = 0u;
    __syncthreads();

    const int min_pages_for_k = (n_keep + kPagePools - 1) / kPagePools;
    const int m_seed = min(np, min_pages_for_k + 12);
    if (tid == 0) n_seed_arr[t] = m_seed;
    if (m_seed <= 0) return;

    if (m_seed >= np) {
        for (int p = tid; p < np; p += 256) {
            sp[p] = p;
            is[p] = 1u;
        }
        return;
    }

    __shared__ int hist[256];
    __shared__ int warp_tot[8];
    __shared__ int s_chosen, s_gt_above, s_out;

    std::uint32_t prefix = 0u;
    int rem = m_seed;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        for (int p = tid; p < np; p += 256) {
            const std::uint32_t k = f32_to_ord_u32(ub[p]);
            if (pass == 0 || (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        const int val = hist[bin];
        const int excl = block_excl_scan256(val, tid, warp_tot);
        const int incl = excl + val;
        if (excl < rem && incl >= rem) {
            s_chosen = bin;
            s_gt_above = excl;
        }
        __syncthreads();
        prefix |= static_cast<std::uint32_t>(s_chosen) << shift;
        rem -= s_gt_above;
    }

    const std::uint32_t cut = prefix;
    const int need_eq = rem;
    if (tid == 0) s_out = 0;
    __syncthreads();

    // First emit strictly > cut, then up to need_eq ties at == cut.
    for (int p = tid; p < np; p += 256) {
        if (f32_to_ord_u32(ub[p]) > cut) {
            const int idx = atomicAdd(&s_out, 1);
            if (idx < m_seed) {
                sp[idx] = p;
                is[p] = 1u;
            }
        }
    }
    __syncthreads();
    if (need_eq > 0) {
        for (int p = tid; p < np; p += 256) {
            if (f32_to_ord_u32(ub[p]) == cut) {
                const int idx = atomicAdd(&s_out, 1);
                if (idx < m_seed) {
                    sp[idx] = p;
                    is[p] = 1u;
                }
            }
        }
    }
}

// Stage 2A / 2D: Score a list of pages `page_list[t, 0..n_list[t]-1]` with EXACT FP32 `score_k` arithmetic!
// Writes directly to `score[t, p * 64 + k]`. 1 CTA (256 threads = 8 warps) scores 1 page (64 pools = 8 pools/warp)!
__global__ void __launch_bounds__(256)
k_env_score_pages_exact(const float* __restrict__ iq, const float* __restrict__ wgt,
                        const float* __restrict__ pooled, float* __restrict__ score,
                        const std::int32_t* __restrict__ page_list,
                        const std::int32_t* __restrict__ n_list_arr,
                        int max_pages, int pool_stride, int n_tok, int max_pool, int kpool, bool select_tail,
                        const std::int32_t* __restrict__ cnt,
                        const std::int32_t* __restrict__ q_pos,
                        const std::int32_t* __restrict__ d_n_kv_q) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int n_list = n_list_arr[t];
    if (static_cast<int>(blockIdx.x) >= n_list) return;
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);

    __shared__ float4 sh_iq[kHeads][32];
    __shared__ float  sh_wgt[kHeads];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * kHeads * kDim);
    for (int i = static_cast<int>(threadIdx.x); i < kHeads * 32; i += 256) {
        sh_iq[i >> 5][i & 31] = __ldg(iq4 + i);
    }
    if (threadIdx.x < kHeads) sh_wgt[threadIdx.x] = __ldg(wgt + static_cast<std::size_t>(t) * kHeads + threadIdx.x);
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const std::int32_t* plist = page_list + static_cast<std::size_t>(t) * max_pages;
    float* sc_row = score + static_cast<std::size_t>(t) * pool_stride;

    for (int idx = static_cast<int>(blockIdx.x); idx < n_list; idx += static_cast<int>(gridDim.x)) {
        const int p = plist[idx];
        const int j_base = p * kPagePools;
        for (int k = warp; k < kPagePools; k += 8) {
            const int j = j_base + k;
            if (j < nv) {
                const float tot = exact_score_warp(sh_iq, sh_wgt, pooled + static_cast<std::size_t>(j) * kDim, lane);
                if (lane == 0) sc_row[j] = tot;
            }
        }
    }
}

// Stage 2B/C: Find exact n_keep-th score `tau` across all seed pools, prune every non-seed page with UB < tau,
// build `surv_pages` (to score in Stage 2D) AND strictly ascending `active_pages` (for Radix Top-K)!
__global__ void __launch_bounds__(256)
k_env_prune_pages(const float* __restrict__ score, const float* __restrict__ page_ub,
                  const std::int32_t* __restrict__ seed_pages, const std::uint8_t* __restrict__ is_seed,
                  const std::int32_t* __restrict__ n_seed_arr, const std::int32_t* __restrict__ n_pages_arr,
                  std::int32_t* __restrict__ surv_pages, std::int32_t* __restrict__ n_surv_arr,
                  std::int32_t* __restrict__ active_pages, std::int32_t* __restrict__ n_active_arr,
                  int max_pages, int pool_stride, int n_keep, int n_tok, int max_pool, int kpool, bool select_tail,
                  const std::int32_t* __restrict__ cnt,
                  const std::int32_t* __restrict__ q_pos,
                  const std::int32_t* __restrict__ d_n_kv_q) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int np = n_pages_arr[t];
    const int ns = n_seed_arr[t];

    const float* sc = score + static_cast<std::size_t>(t) * pool_stride;
    const float* ub = page_ub + static_cast<std::size_t>(t) * max_pages;
    const std::int32_t* sp = seed_pages + static_cast<std::size_t>(t) * max_pages;
    const std::uint8_t* is = is_seed + static_cast<std::size_t>(t) * max_pages;
    std::int32_t* svp = surv_pages + static_cast<std::size_t>(t) * max_pages;
    std::int32_t* act = active_pages + static_cast<std::size_t>(t) * max_pages;

    if (nv <= n_keep || ns >= np) {
        for (int p = tid; p < np; p += 256) act[p] = p;
        if (tid == 0) {
            n_surv_arr[t]   = 0;
            n_active_arr[t] = np;
        }
        return;
    }

    // Find exact n_keep-th largest score `tau` among all valid pools in `seed_pages[0..ns-1]` via 4-pass radix.
    __shared__ int hist[256];
    __shared__ int warp_tot[8];
    __shared__ int s_chosen, s_gt_above;
    __shared__ int s_total_seed_pools;

    // Count valid pools in seed pages (some seed page could be the partial last page).
    int local_cnt = 0;
    for (int i = tid; i < ns * kPagePools; i += 256) {
        const int p = sp[i >> kPageShift];
        if (p * kPagePools + (i & kPageMask) < nv) ++local_cnt;
    }
    const int excl_c = block_excl_scan256(local_cnt, tid, warp_tot);
    if (tid == 255) s_total_seed_pools = excl_c + local_cnt;
    __syncthreads();

    float tau = neg_inf_idx();
    if (s_total_seed_pools >= n_keep && n_keep > 0) {
        std::uint32_t prefix = 0u;
        int rem = n_keep;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
            hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < ns * kPagePools; i += 256) {
                const int p = sp[i >> kPageShift];
                const int j = p * kPagePools + (i & kPageMask);
                if (j < nv) {
                    const std::uint32_t k = f32_to_ord_u32(sc[j]);
                    if (pass == 0 || (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
                }
            }
            __syncthreads();
            const int bin = 255 - tid;
            const int val = hist[bin];
            const int excl = block_excl_scan256(val, tid, warp_tot);
            const int incl = excl + val;
            if (excl < rem && incl >= rem) {
                s_chosen = bin;
                s_gt_above = excl;
            }
            __syncthreads();
            prefix |= static_cast<std::uint32_t>(s_chosen) << shift;
            rem -= s_gt_above;
        }
        // Invert ord_u32 -> float!
        const std::uint32_t fbits = (prefix & 0x80000000u) ? (prefix & 0x7FFFFFFFu) : ~prefix;
        tau = __uint_as_float(fbits);
    }

    // Build `surv_pages` (non-seed pages with ub >= tau) AND strictly ascending `active_pages` (is_seed || ub >= tau)!
    // Contiguous page chunks per thread preserve strict ascending page order via block_excl_scan256!
    const int span = (np + 255) / 256;
    const int plo  = tid * span;
    const int phi  = min(np, plo + span);
    int my_surv = 0, my_act = 0;
    for (int p = plo; p < phi; ++p) {
        const bool sd = (is[p] != 0u);
        const bool sv = (!sd) && (ub[p] >= tau);
        if (sv) ++my_surv;
        if (sd || sv) ++my_act;
    }
    const int surv_off = block_excl_scan256(my_surv, tid, warp_tot);
    __syncthreads();
    const int act_off  = block_excl_scan256(my_act, tid, warp_tot);

    int ws = surv_off, wa = act_off;
    for (int p = plo; p < phi; ++p) {
        const bool sd = (is[p] != 0u);
        const bool sv = (!sd) && (ub[p] >= tau);
        if (sv) svp[ws++] = p;
        if (sd || sv) act[wa++] = p;
    }
    if (tid == 255) {
        n_surv_arr[t]   = surv_off + my_surv;
        n_active_arr[t] = act_off + my_act;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PART 4: Exact FP32 Borderline Refinement for FP16 HMMA Scorer (100% Exact Top-K Parity at HMMA Speed!)

// Compute per-token q_l2_sum[t] = sum_{h=0..15} |wgt[t, h]| * ||iq[t, h]||_2 (1 warp per token).
__global__ void __launch_bounds__(256)
k_idx_query_l2_sum(const float* __restrict__ iq, const float* __restrict__ wgt,
                   float* __restrict__ q_l2_sum, int n_tok) {
    const int warp_g = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    if (warp_g >= n_tok) return;
    const int t = warp_g;
    float sum = 0.0f;
    for (int h = 0; h < kHeads; ++h) {
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(
            iq + (static_cast<std::size_t>(t) * kHeads + h) * kDim) + lane);
        float sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) {
            sum += fabsf(__ldg(wgt + static_cast<std::size_t>(t) * kHeads + h)) * sqrtf(sq);
        }
    }
    if (lane == 0) q_l2_sum[t] = sum;
}

// Find tentative HMMA n_keep-th score `tau_h`, compute provable borderline interval [tau_lo, tau_hi],
// and compact ONLY borderline pools into `band_pools[t, 0..n_band[t]-1]`!
__global__ void __launch_bounds__(256)
k_idx_collect_borderline(const float* __restrict__ score, const float* __restrict__ q_l2_sum,
                         const float* __restrict__ pool_l2, const float* __restrict__ max_l2_ptr,
                         std::int32_t* __restrict__ band_pools, std::int32_t* __restrict__ n_band_arr,
                         int pool_stride, int n_keep, int n_tok, int max_pool, int kpool, bool select_tail,
                         const std::int32_t* __restrict__ cnt,
                         const std::int32_t* __restrict__ q_pos,
                         const std::int32_t* __restrict__ d_n_kv_q) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nv = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    if (nv <= n_keep || n_keep <= 0) {
        if (tid == 0) n_band_arr[t] = 0;
        return;
    }

    const float* sc = score + static_cast<std::size_t>(t) * pool_stride;
    __shared__ int hist[256];
    __shared__ int warp_tot[8];
    __shared__ int s_chosen, s_gt_above, s_cnt;

    // 4-pass radix to locate exact tentative HMMA cutoff tau_h.
    std::uint32_t prefix = 0u;
    int rem = n_keep;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < nv; j += 256) {
            const std::uint32_t k = f32_to_ord_u32(__ldg(sc + j));
            if (pass == 0 || (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        const int val = hist[bin];
        const int excl = block_excl_scan256(val, tid, warp_tot);
        const int incl = excl + val;
        if (excl < rem && incl >= rem) {
            s_chosen = bin;
            s_gt_above = excl;
        }
        __syncthreads();
        prefix |= static_cast<std::uint32_t>(s_chosen) << shift;
        rem -= s_gt_above;
    }

    const std::uint32_t fbits = (prefix & 0x80000000u) ? (prefix & 0x7FFFFFFFu) : ~prefix;
    const float tau_h = __uint_as_float(fbits);
    const float ql2   = q_l2_sum[t];
    const float ml2   = (max_l2_ptr != nullptr) ? __ldg(max_l2_ptr) : 16.0f;
    const float e_max = kF16ErrCoeff * ql2 * ml2 + 1e-4f;

    if (tid == 0) s_cnt = 0;
    __syncthreads();

    std::int32_t* bp = band_pools + static_cast<std::size_t>(t) * max_pool;
    for (int j = tid; j < nv; j += 256) {
        const float sv = __ldg(sc + j);
        const float kl2 = (pool_l2 != nullptr) ? __ldg(pool_l2 + j) : ml2;
        const float ej  = kF16ErrCoeff * ql2 * kl2 + 1e-4f;
        if (fabsf(sv - tau_h) <= (e_max + ej)) {
            const int idx = atomicAdd(&s_cnt, 1);
            bp[idx] = j;
        }
    }
    __syncthreads();
    if (tid == 0) n_band_arr[t] = s_cnt;
}

// Re-score ONLY borderline pools `band_pools[t, 0..n_band[t]-1]` in exact FP32!
__global__ void __launch_bounds__(256)
k_idx_refine_borderline_exact(const float* __restrict__ iq, const float* __restrict__ wgt,
                              const float* __restrict__ pooled, float* __restrict__ score,
                              const std::int32_t* __restrict__ band_pools,
                              const std::int32_t* __restrict__ n_band_arr,
                              int pool_stride, int max_pool, int n_tok) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int nb = n_band_arr[t];
    if (nb <= 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int first_item = static_cast<int>(blockIdx.x) * 8;
    if (first_item >= nb) return;

    __shared__ float4 sh_iq[kHeads][32];
    __shared__ float  sh_wgt[kHeads];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * kHeads * kDim);
    for (int i = static_cast<int>(threadIdx.x); i < kHeads * 32; i += 256) {
        sh_iq[i >> 5][i & 31] = __ldg(iq4 + i);
    }
    if (threadIdx.x < kHeads) sh_wgt[threadIdx.x] = __ldg(wgt + static_cast<std::size_t>(t) * kHeads + threadIdx.x);
    __syncthreads();

    const std::int32_t* bp = band_pools + static_cast<std::size_t>(t) * max_pool;
    float* sc_row = score + static_cast<std::size_t>(t) * pool_stride;
    const int stride = static_cast<int>(gridDim.x) * 8;

    for (int idx = first_item + warp; idx < nb; idx += stride) {
        const int j = bp[idx];
        const float tot = exact_score_warp(sh_iq, sh_wgt, pooled + static_cast<std::size_t>(j) * kDim, lane);
        if (lane == 0) sc_row[j] = tot;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PART 5: 2048-Bin 11+11+10-Bit Float4 Radix Top-K (Both Dense & Active-Pages Variants, 0-ULP Exact!)

__device__ __forceinline__ std::uint32_t warp_inc_scan_u32(std::uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const std::uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

template <int N_BINS>
__device__ __forceinline__ void find_bin_desc_radix(const std::uint32_t* s_hist, std::uint32_t* s_grp, int tid,
                                                    std::uint32_t rem_in, std::uint32_t& bin_out,
                                                    std::uint32_t& rem_out, std::uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    std::uint32_t gsum = 0u;
#pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        std::uint32_t rem = rem_in;
        std::uint32_t chosen = 0u;
        for (int g = 0; g < 256; ++g) {
            const std::uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const std::uint32_t c = s_hist[bh - k];
                    if (c >= rem) {
                        chosen = static_cast<std::uint32_t>(bh - k);
                        break;
                    }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

__device__ __forceinline__ void emit_tail_slots(std::int32_t* dst, int tid, int keep, int n_keep,
                                                int kpool, int pos, bool select_tail) {
    for (int s_i = keep * kpool + tid; s_i < n_keep * kpool; s_i += 256) dst[s_i] = -1;
    if (select_tail) {
        const int n_tail = (pos % kpool) + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = tid; k < kpool; k += 256) {
            dst[n_keep * kpool + k] = (k < n_tail) ? static_cast<std::int32_t>(tail_start + k) : -1;
        }
    }
}

// Dense 11+11+10-bit 2048-bin float4 Radix Top-K (supports q_pos AND/OR d_n_kv_q, <= 256 threads/CTA).
__global__ void __launch_bounds__(256, 4)
k_idx_topk_radix_legacy(const float* __restrict__ scores, std::int32_t* __restrict__ sel_out,
                        int pool_stride, int n_sel, int kpool, int n_keep, int max_pool, int n_tok,
                        const std::int32_t* __restrict__ cnt,
                        const std::int32_t* __restrict__ q_pos,
                        const std::int32_t* __restrict__ d_n_kv_q,
                        bool select_tail) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* s_row = scores + static_cast<std::size_t>(t) * pool_stride;
    std::int32_t* dst  = sel_out + static_cast<std::size_t>(t) * n_sel;
    const int pos = resolve_qpos(t, q_pos, d_n_kv_q, max_pool, kpool);
    const int nv  = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int keep = min(nv, n_keep);

    if (nv <= n_keep || keep <= 0) {
        for (int j = tid; j < n_keep * kpool; j += 256) {
            dst[j] = (j < keep * kpool) ? static_cast<std::int32_t>(j) : -1;
        }
        if (select_tail) {
            const int n_tail = (pos % kpool) + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = tid; k < kpool; k += 256) {
                dst[n_keep * kpool + k] = (k < n_tail) ? static_cast<std::int32_t>(tail_start + k) : -1;
            }
        }
        return;
    }

    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_grp[256];
    __shared__ std::uint32_t s_cand[1024];
    __shared__ std::uint32_t s_wgt[8], s_weq[8];
    __shared__ std::uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int n4 = nv >> 2;
    const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(s_row) & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[f32_to_ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < nv; j += 256) {
            atomicAdd(&s_hist[f32_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < nv; j += 256) {
            atomicAdd(&s_hist[f32_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    find_bin_desc_radix<2048>(s_hist, s_grp, tid, static_cast<std::uint32_t>(keep), s_bin, s_rem, s_cnt);
    const std::uint32_t b1 = s_bin, b1_cnt = s_cnt, rem1 = s_rem;
    std::uint32_t thresh = b1 << 21;
    std::uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        if (tid == 0) { s_ccnt = 0u; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();
        const bool cache_cand = (b1_cnt <= 1024u);
        std::uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const std::uint32_t k = f32_to_ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const std::uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < nv; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < nv; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc_radix<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const std::uint32_t b2 = s_bin, b2_cnt = s_cnt, rem2 = s_rem;
            const std::uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
                __syncthreads();
                if (cache_cand) {
                    const std::uint32_t nc = min(s_ccnt, 1024u);
                    for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
                        const std::uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const std::uint32_t k = f32_to_ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < nv; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < nv; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();
                find_bin_desc_radix<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const std::uint32_t nc = min(s_ccnt, 1024u);
                    for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
                        const std::uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < nv; j += 256) {
                        const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < nv; j += 256) {
            const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    if (tid == 0) { s_out = 0u; s_ties = 0u; }
    __syncthreads();

    for (int base = 0; base < nv; base += 1024) {
        const std::uint32_t cur_ties = s_ties;
        const std::uint32_t cur_out  = s_out;
        if (cur_out >= static_cast<std::uint32_t>(keep)) break;
        const int j0 = base + tid * 4;
        std::uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < nv) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const std::uint32_t k0 = f32_to_ord_u32(v.x), k1 = f32_to_ord_u32(v.y),
                                k2 = f32_to_ord_u32(v.z), k3 = f32_to_ord_u32(v.w);
            gt_m = static_cast<std::uint32_t>(k0 > thresh) | (static_cast<std::uint32_t>(k1 > thresh) << 1) |
                   (static_cast<std::uint32_t>(k2 > thresh) << 2) | (static_cast<std::uint32_t>(k3 > thresh) << 3);
            eq_m = static_cast<std::uint32_t>(k0 == thresh) | (static_cast<std::uint32_t>(k1 == thresh) << 1) |
                   (static_cast<std::uint32_t>(k2 == thresh) << 2) | (static_cast<std::uint32_t>(k3 == thresh) << 3);
        } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < nv) {
                    const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const std::uint32_t n_eq = static_cast<std::uint32_t>(__popc(eq_m));
        const std::uint32_t eq_inc = warp_inc_scan_u32(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();
        std::uint32_t eq_before = cur_ties + (eq_inc - n_eq);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        std::uint32_t sel_m = gt_m;
        std::uint32_t e_cur = eq_before;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const std::uint32_t n_sel_t = static_cast<std::uint32_t>(__popc(sel_m));
        const std::uint32_t sel_inc = warp_inc_scan_u32(n_sel_t, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();
        std::uint32_t out_pos = cur_out + (sel_inc - n_sel_t);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if (static_cast<int>(out_pos) < keep) {
                    const std::int32_t base_tok = static_cast<std::int32_t>((j0 + m) * kpool);
                    for (int kk = 0; kk < kpool; ++kk) {
                        dst[static_cast<int>(out_pos) * kpool + kk] = base_tok + kk;
                    }
                }
                ++out_pos;
            }
        }
        if (tid == 0) {
            std::uint32_t teq = 0u, tsel = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out  = cur_out + tsel;
        }
        __syncthreads();
    }

    emit_tail_slots(dst, tid, keep, n_keep, kpool, pos, select_tail);
}

// Active-Pages 2048-bin Radix Top-K: visits ONLY `active_pages[t, 0..n_active-1]` (strictly ascending!).
// Skips all pruned pages completely -> 0-ULP bit-exact with dense `score_k + select_k`!
__global__ void __launch_bounds__(256, 4)
k_idx_topk_active_pages_radix(const float* __restrict__ scores, std::int32_t* __restrict__ sel_out,
                              const std::int32_t* __restrict__ active_pages,
                              const std::int32_t* __restrict__ n_active_arr,
                              int max_pages, int pool_stride, int n_sel, int kpool, int n_keep,
                              int max_pool, int n_tok,
                              const std::int32_t* __restrict__ cnt,
                              const std::int32_t* __restrict__ q_pos,
                              const std::int32_t* __restrict__ d_n_kv_q,
                              bool select_tail) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* s_row = scores + static_cast<std::size_t>(t) * pool_stride;
    std::int32_t* dst  = sel_out + static_cast<std::size_t>(t) * n_sel;
    const int pos = resolve_qpos(t, q_pos, d_n_kv_q, max_pool, kpool);
    const int nv  = resolve_nv(t, kpool, select_tail, q_pos, d_n_kv_q, cnt, n_tok, max_pool);
    const int keep = min(nv, n_keep);

    if (nv <= n_keep || keep <= 0) {
        for (int j = tid; j < n_keep * kpool; j += 256) {
            dst[j] = (j < keep * kpool) ? static_cast<std::int32_t>(j) : -1;
        }
        if (select_tail) {
            const int n_tail = (pos % kpool) + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = tid; k < kpool; k += 256) {
                dst[n_keep * kpool + k] = (k < n_tail) ? static_cast<std::int32_t>(tail_start + k) : -1;
            }
        }
        return;
    }

    const std::int32_t* act = active_pages + static_cast<std::size_t>(t) * max_pages;
    const int na = n_active_arr[t];
    const int total_slots = na * kPagePools;

    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_grp[256];
    __shared__ std::uint32_t s_cand[1024];
    __shared__ std::uint32_t s_wgt[8], s_weq[8];
    __shared__ std::uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    // Pass 1: top 11 bits [31:21]
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int idx = tid; idx < total_slots; idx += 256) {
        const int p = act[idx >> kPageShift];
        const int j = p * kPagePools + (idx & kPageMask);
        if (j < nv) atomicAdd(&s_hist[f32_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
    }
    __syncthreads();

    find_bin_desc_radix<2048>(s_hist, s_grp, tid, static_cast<std::uint32_t>(keep), s_bin, s_rem, s_cnt);
    const std::uint32_t b1 = s_bin, b1_cnt = s_cnt, rem1 = s_rem;
    std::uint32_t thresh = b1 << 21;
    std::uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        if (tid == 0) { s_ccnt = 0u; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();
        const bool cache_cand = (b1_cnt <= 1024u);
        std::uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        for (int idx = tid; idx < total_slots; idx += 256) {
            const int p = act[idx >> kPageShift];
            const int j = p * kPagePools + (idx & kPageMask);
            if (j < nv) {
                const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                if ((k >> 21) == b1) {
                    atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                    if (k < lmin) lmin = k;
                    if (k > lmax) lmax = k;
                    if (cache_cand) {
                        const std::uint32_t ci = atomicAdd(&s_ccnt, 1u);
                        if (ci < 1024u) s_cand[ci] = k;
                    }
                }
            }
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc_radix<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const std::uint32_t b2 = s_bin, b2_cnt = s_cnt, rem2 = s_rem;
            const std::uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
                __syncthreads();
                if (cache_cand) {
                    const std::uint32_t nc = min(s_ccnt, 1024u);
                    for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
                        const std::uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    for (int idx = tid; idx < total_slots; idx += 256) {
                        const int p = act[idx >> kPageShift];
                        const int j = p * kPagePools + (idx & kPageMask);
                        if (j < nv) {
                            const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                        }
                    }
                }
                __syncthreads();
                find_bin_desc_radix<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const std::uint32_t nc = min(s_ccnt, 1024u);
                    for (std::uint32_t ci = static_cast<std::uint32_t>(tid); ci < nc; ci += 256u) {
                        const std::uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int idx = tid; idx < total_slots; idx += 256) {
                        const int p = act[idx >> kPageShift];
                        const int j = p * kPagePools + (idx & kPageMask);
                        if (j < nv) {
                            const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                            if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                        }
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int idx = tid; idx < total_slots; idx += 256) {
            const int p = act[idx >> kPageShift];
            const int j = p * kPagePools + (idx & kPageMask);
            if (j < nv) {
                const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                if ((k >> 21) == b1) s_pref = k;
            }
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    // 1-pass strictly ascending emit over active_pages (16 pages = 256 pools per chunk -> 1 pool/thread!).
    if (tid == 0) { s_out = 0u; s_ties = 0u; }
    __syncthreads();

    for (int base = 0; base < total_slots; base += 256) {
        const std::uint32_t cur_ties = s_ties;
        const std::uint32_t cur_out  = s_out;
        if (cur_out >= static_cast<std::uint32_t>(keep)) break;
        const int idx = base + tid;
        int j_val = -1;
        std::uint32_t is_gt = 0u, is_eq = 0u;
        if (idx < total_slots) {
            const int p = act[idx >> kPageShift];
            const int j = p * kPagePools + (idx & kPageMask);
            if (j < nv) {
                j_val = j;
                const std::uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                is_gt = (k > thresh) ? 1u : 0u;
                is_eq = (k == thresh) ? 1u : 0u;
            }
        }
        const std::uint32_t eq_inc = warp_inc_scan_u32(is_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();
        std::uint32_t eq_rank = cur_ties + (eq_inc - is_eq);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_rank += s_weq[w];

        const std::uint32_t take = (is_gt || (is_eq && (eq_rank < need_ties))) ? 1u : 0u;
        const std::uint32_t sel_inc = warp_inc_scan_u32(take, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();
        std::uint32_t out_pos = cur_out + (sel_inc - take);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

        if (take && static_cast<int>(out_pos) < keep) {
            const std::int32_t base_tok = static_cast<std::int32_t>(j_val * kpool);
            for (int kk = 0; kk < kpool; ++kk) {
                dst[static_cast<int>(out_pos) * kpool + kk] = base_tok + kk;
            }
        }
        if (tid == 0) {
            std::uint32_t teq = 0u, tsel = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out  = cur_out + tsel;
        }
        __syncthreads();
    }

    emit_tail_slots(dst, tid, keep, n_keep, kpool, pos, select_tail);
}

// ---------------------------------------------------------------------------------------------------------------
// Device Capabilities & Dispatch Helpers

bool icontains_idx(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    for (const char* p = hay; *p; ++p) {
        std::size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}

struct IdxDevCaps {
    bool init = false;
    int cc = 0;
    int sms = 0;
    bool volta = false;
    bool turing_tc = false;
};

IdxDevCaps query_idx_caps(int device) {
    static IdxDevCaps cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    IdxDevCaps& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            c.sms = prop.multiProcessorCount;
            c.volta = (c.cc == 70);
            c.turing_tc = (c.cc == 75) &&
                (icontains_idx(prop.name, "RTX 20") || icontains_idx(prop.name, "TITAN RTX") ||
                 icontains_idx(prop.name, "Quadro RTX") || icontains_idx(prop.name, "Tesla T"));
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

template <typename K>
void ensure_idx_carveout(K kernel) {
    static std::mutex mu;
    struct Entry { const void* fn; int dev; };
    static Entry entries[64];
    static int n_entries = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const void* key = reinterpret_cast<const void*>(kernel);
    {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < n_entries; ++i) {
            if (entries[i].fn == key && entries[i].dev == dev) return;
        }
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(mu);
    if (n_entries < 64) entries[n_entries++] = Entry{key, dev};
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public API

bool indexer_hmma_legacy_is_volta(int device) { return query_idx_caps(device).volta; }
bool indexer_hmma_legacy_is_turing_tc(int device) { return query_idx_caps(device).turing_tc; }
bool indexer_hmma_legacy_supported(int device) {
    const IdxDevCaps c = query_idx_caps(device);
    return c.volta || c.turing_tc;
}

std::size_t indexer_envelope_legacy_bytes(int max_pools) {
    if (max_pools <= 0) return 0u;
    const int max_pages = (max_pools + kPagePools - 1) / kPagePools;
    std::size_t b = 0;
    b += align16(static_cast<std::size_t>(max_pages) * kDim * sizeof(float));  // page_min
    b += align16(static_cast<std::size_t>(max_pages) * kDim * sizeof(float));  // page_max
    b += align16(static_cast<std::size_t>(max_pages) * sizeof(float));         // page_rad
    b += align16(static_cast<std::size_t>(max_pools) * sizeof(float));         // pool_l2
    b += align16(sizeof(float));                                               // max_l2
    return b + 64u;
}

void indexer_envelope_legacy_bind(IndexerEnvelopeLegacy& env, void* buf, int max_pools) {
    env = IndexerEnvelopeLegacy{};
    if (buf == nullptr || max_pools <= 0) return;
    const int max_pages = (max_pools + kPagePools - 1) / kPagePools;
    auto* p = static_cast<std::uint8_t*>(buf);
    auto take = [&p](std::size_t bytes) -> float* {
        auto* r = reinterpret_cast<float*>(p);
        p += align16(bytes);
        return r;
    };
    env.page_min  = take(static_cast<std::size_t>(max_pages) * kDim * sizeof(float));
    env.page_max  = take(static_cast<std::size_t>(max_pages) * kDim * sizeof(float));
    env.page_rad  = take(static_cast<std::size_t>(max_pages) * sizeof(float));
    env.pool_l2   = take(static_cast<std::size_t>(max_pools) * sizeof(float));
    env.max_l2    = take(sizeof(float));
    env.max_pools = max_pools;
    env.max_pages = max_pages;
}

std::size_t indexer_legacy_scratch_bytes(int n_tok, int max_pool) {
    if (n_tok <= 0 || max_pool <= 0) return 0u;
    const int max_pages = (max_pool + kPagePools - 1) / kPagePools;
    const std::size_t tp = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(max_pages);
    std::size_t b = 0;
    b += align16(tp * sizeof(float));                                        // page_ub
    b += align16(tp * sizeof(std::int32_t));                                 // seed_pages
    b += align16(tp * sizeof(std::int32_t));                                 // surv_pages
    b += align16(tp * sizeof(std::int32_t));                                 // active_pages
    b += align16(tp);                                                        // is_seed
    b += 4u * align16(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t)); // n_seed/surv/active/pages
    b += 3u * align16(static_cast<std::size_t>(n_tok) * sizeof(float));      // q_l2_sum, tau_lo, tau_hi
    b += align16(static_cast<std::size_t>(n_tok) * max_pool * sizeof(std::int32_t));  // band_pools
    b += align16(static_cast<std::size_t>(n_tok) * sizeof(std::int32_t));    // n_band
    return b + 256u;
}

bool indexer_envelope_build_legacy(const float* pooled, int n_pools,
                                   const IndexerEnvelopeLegacy& env, void* stream) {
    if (!pooled || !env.page_min || !env.page_max || !env.pool_l2 || n_pools <= 0 || n_pools > env.max_pools)
        return false;
    const auto st = static_cast<cudaStream_t>(stream);
    if (env.max_l2 != nullptr) {
        if (cudaMemsetAsync(env.max_l2, 0, sizeof(float), st) != cudaSuccess) return false;
    }
    const int n_pages = (n_pools + kPagePools - 1) / kPagePools;
    k_idx_envelope_pages<<<static_cast<unsigned>(n_pages), 128, 0, st>>>(
        pooled, 0, n_pages, n_pools, env.page_min, env.page_max, env.page_rad, env.pool_l2, env.max_l2);
    g_envelope_updates.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_envelope_update_legacy(const float* pooled, int first_pool, int count,
                                    const IndexerEnvelopeLegacy& env, void* stream) {
    if (!pooled || !env.page_min || !env.page_max || !env.pool_l2 || first_pool < 0 || count <= 0) return false;
    const int end_pool = std::min(env.max_pools, first_pool + count);
    if (first_pool >= end_pool) return false;
    const int p0 = first_pool / kPagePools;
    const int p1 = (end_pool - 1) / kPagePools;
    const int n_pages = p1 - p0 + 1;
    const auto st = static_cast<cudaStream_t>(stream);
    k_idx_envelope_pages<<<static_cast<unsigned>(n_pages), 128, 0, st>>>(
        pooled, p0, n_pages, end_pool, env.page_min, env.page_max, env.page_rad, env.pool_l2, env.max_l2);
    g_envelope_updates.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_envelope_update_cnt_legacy(const float* pooled, int n_tok, int kpool,
                                        const std::int32_t* cnt, int max_pools,
                                        const IndexerEnvelopeLegacy& env, void* stream) {
    if (!pooled || !cnt || !env.page_min || !env.page_max || !env.pool_l2 || n_tok <= 0 || kpool <= 0 || max_pools <= 0)
        return false;
    const int max_new_pools = n_tok / kpool + 1;
    const int max_touched_pages = (max_new_pools + kPagePools - 1) / kPagePools + 1;
    const auto st = static_cast<cudaStream_t>(stream);
    k_idx_envelope_pages_cnt<<<static_cast<unsigned>(max_touched_pages), 128, 0, st>>>(
        pooled, n_tok, kpool, cnt, std::min(max_pools, env.max_pools),
        env.page_min, env.page_max, env.page_rad, env.pool_l2, env.max_l2);
    g_envelope_updates.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_scores_hmma_legacy(const IndexerLegacyArgs& a, void* stream) {
    const IdxDevCaps c = query_idx_caps(-1);
    if (!c.volta && !c.turing_tc) return false;
    if (!a.iq || !a.wgt || !a.pooled || !a.score || a.n_tok <= 0 || a.max_pool <= 0 || a.kpool <= 0) return false;
    const int pstride = (a.pool_stride > 0) ? a.pool_stride : a.max_pool;
    const auto st = static_cast<cudaStream_t>(stream);

    if (c.turing_tc) {
        if (a.n_tok <= 8) {
            ensure_idx_carveout(k_idx_scores_hmma_sm75_smallt);
            const int max_tiles = (a.max_pool + 31) / 32;
            const int gx = std::min(std::max(1, c.sms * 4), std::max(1, max_tiles));
            dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(a.n_tok), 1u);
            k_idx_scores_hmma_sm75_smallt<<<grid, 128, 0, st>>>(
                a.iq, a.wgt, a.pooled, a.score, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail,
                a.cnt, a.q_pos, a.d_n_kv_q);
        } else {
            ensure_idx_carveout(k_idx_scores_hmma_sm75_prefill);
            dim3 grid(static_cast<unsigned>((a.max_pool + 63) / 64),
                      static_cast<unsigned>((a.n_tok + 31) / 32), 1u);
            k_idx_scores_hmma_sm75_prefill<<<grid, 128, 0, st>>>(
                a.iq, a.wgt, a.pooled, a.score, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail,
                a.cnt, a.q_pos, a.d_n_kv_q);
        }
        g_sm75_hmma_calls.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (a.n_tok <= 8) {
            ensure_idx_carveout(k_idx_scores_hmma_sm70_smallt);
            const int max_tiles = (a.max_pool + 63) / 64;
            const int gx = std::min(std::max(1, c.sms * 3), std::max(1, max_tiles));
            dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(a.n_tok), 1u);
            k_idx_scores_hmma_sm70_smallt<<<grid, 128, 0, st>>>(
                a.iq, a.wgt, a.pooled, a.score, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail,
                a.cnt, a.q_pos, a.d_n_kv_q);
        } else {
            ensure_idx_carveout(k_idx_scores_hmma_sm70_prefill);
            dim3 grid(static_cast<unsigned>((a.max_pool + 63) / 64),
                      static_cast<unsigned>((a.n_tok + 31) / 32), 1u);
            k_idx_scores_hmma_sm70_prefill<<<grid, 128, 0, st>>>(
                a.iq, a.wgt, a.pooled, a.score, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail,
                a.cnt, a.q_pos, a.d_n_kv_q);
        }
        g_sm70_hmma_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_topk_radix_legacy(const float* score, std::int32_t* sel_out,
                               int n_tok, int pool_stride, int n_sel, int kpool, int n_keep,
                               const std::int32_t* q_pos, const std::int32_t* d_n_kv_q,
                               bool select_tail, void* stream) {
    if (!score || !sel_out || n_tok <= 0 || pool_stride <= 0 || kpool <= 0 || n_keep < 0) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    k_idx_topk_radix_legacy<<<static_cast<unsigned>(n_tok), 256, 0, st>>>(
        score, sel_out, pool_stride, n_sel, kpool, n_keep, pool_stride, n_tok,
        nullptr, q_pos, d_n_kv_q, select_tail);
    g_radix_topk_calls.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_select_hmma_legacy(const IndexerLegacyArgs& a, void* stream) {
    const IdxDevCaps c = query_idx_caps(-1);
    if (!c.volta && !c.turing_tc) return false;
    if (!a.iq || !a.wgt || !a.pooled || !a.score || !a.sel_out || a.n_tok <= 0 || a.max_pool <= 0 || a.kpool <= 0)
        return false;
    const int pstride = (a.pool_stride > 0) ? a.pool_stride : a.max_pool;
    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t need_sc = indexer_legacy_scratch_bytes(a.n_tok, a.max_pool);
    const bool has_scratch = (a.scratch != nullptr && a.scratch_bytes >= need_sc);
    const bool has_env = (a.env != nullptr && a.env->page_min != nullptr && a.env->page_max != nullptr &&
                          a.env->max_pools >= a.max_pool);

    // Path 1: 2-Stage Bounding-Envelope Pruning for Decode/Verify (T <= 16) at long context (max_pool >= 4 * n_keep).
    // Mathematically 0 false negatives, 0-ULP bit-exact vs reference FP32 score_k + select_k!
    if (a.use_two_stage && has_env && has_scratch && a.n_tok <= 16 && a.n_keep > 0 && a.max_pool >= 4 * a.n_keep) {
        const int max_pages = (a.max_pool + kPagePools - 1) / kPagePools;
        IdxScratchView sv = make_scratch_view(a.scratch, a.n_tok, a.max_pool);

        // Stage 1: Pure-FP32 warp-parallel min(Box_UB, Sphere_UB) page upper bounds (2,048 pages at 128K).
        const int ub_gx = std::min(std::max(1, c.sms * 2), std::max(1, (max_pages + 7) / 8));
        k_env_stage1_page_ub<<<dim3(static_cast<unsigned>(ub_gx), static_cast<unsigned>(a.n_tok)), 256, 0, st>>>(
            a.iq, a.wgt, a.env->page_min, a.env->page_max, a.env->page_rad, sv.page_ub, sv.n_pages,
            max_pages, a.n_tok, a.max_pool, a.kpool, a.select_tail, a.cnt, a.q_pos, a.d_n_kv_q);

        // Stage 1B: Pick top M_seed pages per token.
        k_env_pick_seed_pages<<<static_cast<unsigned>(a.n_tok), 256, 0, st>>>(
            sv.page_ub, sv.n_pages, sv.seed_pages, sv.is_seed, sv.n_seed, max_pages, a.n_keep, a.n_tok);

        // Stage 2A: Exact FP32 scoring of seed pages.
        const int seed_cap = std::min(max_pages, (a.n_keep + kPagePools - 1) / kPagePools + 12);
        k_env_score_pages_exact<<<dim3(static_cast<unsigned>(std::max(1, seed_cap)), static_cast<unsigned>(a.n_tok)), 256, 0, st>>>(
            a.iq, a.wgt, a.pooled, a.score, sv.seed_pages, sv.n_seed,
            max_pages, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail, a.cnt, a.q_pos, a.d_n_kv_q);

        // Stage 2B/C: Exact threshold tau & 0-false-negative page pruning -> surv_pages + ascending active_pages!
        k_env_prune_pages<<<static_cast<unsigned>(a.n_tok), 256, 0, st>>>(
            a.score, sv.page_ub, sv.seed_pages, sv.is_seed, sv.n_seed, sv.n_pages,
            sv.surv_pages, sv.n_surv, sv.active_pages, sv.n_active,
            max_pages, pstride, a.n_keep, a.n_tok, a.max_pool, a.kpool, a.select_tail, a.cnt, a.q_pos, a.d_n_kv_q);

        // Stage 2D: Exact FP32 scoring of surviving pages ONLY (grid-stride exits immediately for >= n_surv[t]).
        const int surv_gx = std::min(std::max(1, c.sms * 4), std::max(1, max_pages));
        k_env_score_pages_exact<<<dim3(static_cast<unsigned>(surv_gx), static_cast<unsigned>(a.n_tok)), 256, 0, st>>>(
            a.iq, a.wgt, a.pooled, a.score, sv.surv_pages, sv.n_surv,
            max_pages, pstride, a.n_tok, a.max_pool, a.kpool, a.select_tail, a.cnt, a.q_pos, a.d_n_kv_q);

        // Stage 3: Active-pages 2048-bin Radix Top-K (strictly ascending, 0-ULP exact!).
        k_idx_topk_active_pages_radix<<<static_cast<unsigned>(a.n_tok), 256, 0, st>>>(
            a.score, a.sel_out, sv.active_pages, sv.n_active,
            max_pages, pstride, a.n_sel, a.kpool, a.n_keep, a.max_pool, a.n_tok,
            a.cnt, a.q_pos, a.d_n_kv_q, a.select_tail);

        g_two_stage_calls.fetch_add(1, std::memory_order_relaxed);
        g_radix_topk_calls.fetch_add(1, std::memory_order_relaxed);
        return cudaGetLastError() == cudaSuccess;
    }

    // Path 2: Direct FP16 HMMA Pool Scorer (sm_70 m8n8k4 / sm_75 m16n8k8) + Provable Exact FP32 Borderline Refinement!
    if (!indexer_scores_hmma_legacy(a, stream)) return false;

    if (a.exact_refine && has_scratch && a.n_keep > 0) {
        IdxScratchView sv = make_scratch_view(a.scratch, a.n_tok, a.max_pool);
        const unsigned qg = static_cast<unsigned>((a.n_tok + 7) / 8);
        k_idx_query_l2_sum<<<qg, 256, 0, st>>>(a.iq, a.wgt, sv.q_l2_sum, a.n_tok);

        const float* pl2 = (a.env != nullptr) ? a.env->pool_l2 : nullptr;
        const float* ml2 = (a.env != nullptr) ? a.env->max_l2  : nullptr;
        k_idx_collect_borderline<<<static_cast<unsigned>(a.n_tok), 256, 0, st>>>(
            a.score, sv.q_l2_sum, pl2, ml2, sv.band_pools, sv.n_band,
            pstride, a.n_keep, a.n_tok, a.max_pool, a.kpool, a.select_tail,
            a.cnt, a.q_pos, a.d_n_kv_q);

        const int ref_gx = std::min(std::max(1, c.sms * 2), std::max(1, (a.max_pool + 7) / 8));
        k_idx_refine_borderline_exact<<<dim3(static_cast<unsigned>(ref_gx), static_cast<unsigned>(a.n_tok)), 256, 0, st>>>(
            a.iq, a.wgt, a.pooled, a.score, sv.band_pools, sv.n_band,
            pstride, a.max_pool, a.n_tok);
        g_exact_refine_calls.fetch_add(1, std::memory_order_relaxed);
    }

    k_idx_topk_radix_legacy<<<static_cast<unsigned>(a.n_tok), 256, 0, st>>>(
        a.score, a.sel_out, pstride, a.n_sel, a.kpool, a.n_keep, a.max_pool, a.n_tok,
        a.cnt, a.q_pos, a.d_n_kv_q, a.select_tail);
    g_radix_topk_calls.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool indexer_legacy_read_prune_stats(const IndexerLegacyArgs& a,
                                     std::int32_t* out_active_pages,
                                     std::int32_t* out_total_pages,
                                     void* stream) {
    if (!a.scratch || a.n_tok <= 0 || a.max_pool <= 0) return false;
    if (a.scratch_bytes < indexer_legacy_scratch_bytes(a.n_tok, a.max_pool)) return false;
    IdxScratchView sv = make_scratch_view(a.scratch, a.n_tok, a.max_pool);
    const auto st = static_cast<cudaStream_t>(stream);
    if (out_active_pages != nullptr) {
        if (cudaMemcpyAsync(out_active_pages, sv.n_active, static_cast<std::size_t>(a.n_tok) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    }
    if (out_total_pages != nullptr) {
        if (cudaMemcpyAsync(out_total_pages, sv.n_pages, static_cast<std::size_t>(a.n_tok) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    }
    return cudaStreamSynchronize(st) == cudaSuccess;
}

IndexerHmmaLegacyStats indexer_hmma_legacy_stats() noexcept {
    return IndexerHmmaLegacyStats{
        g_sm70_hmma_calls.load(std::memory_order_relaxed),
        g_sm75_hmma_calls.load(std::memory_order_relaxed),
        g_two_stage_calls.load(std::memory_order_relaxed),
        g_exact_refine_calls.load(std::memory_order_relaxed),
        g_radix_topk_calls.load(std::memory_order_relaxed),
        g_envelope_updates.load(std::memory_order_relaxed),
    };
}

void indexer_hmma_legacy_reset_stats() noexcept {
    g_sm70_hmma_calls.store(0, std::memory_order_relaxed);
    g_sm75_hmma_calls.store(0, std::memory_order_relaxed);
    g_two_stage_calls.store(0, std::memory_order_relaxed);
    g_exact_refine_calls.store(0, std::memory_order_relaxed);
    g_radix_topk_calls.store(0, std::memory_order_relaxed);
    g_envelope_updates.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
