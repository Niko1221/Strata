// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair, two fp32 matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"
#include "q4_r9700_pf.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float __ldcg(const float* p) { return __builtin_nontemporal_load(p); }   // HIP has no __ldcg: a cache-global load
#endif

namespace strata::q4lite::gpu {

namespace {
#if defined(STRATA_USE_HIP)
using rt_b8 = short __attribute__((ext_vector_type(8)));
using rt_f8 = float __attribute__((ext_vector_type(8)));

// STRATA_R9700_Q4 (gfx1201): 128-token x 32-row BF16 WMMA GEMM for router (256x2048) & GDN a/b (32x2048)!
// Replaces scalar k_gemv_bf16 / k_gemv_bf16_pair (-45 ms/4K on Ultra.strata!).
// 128 threads = 4 waves (2 M-waves x 2 N-waves), BM=128 (4 tiles/M-wave? No: 256 threads = 8 waves = 4 M-waves x 2 N-waves!)
// sA[128][64] (16 KiB) + sB[32][64] (4 KiB) = 20 KiB LDS -> 3 CTAs/CU, 0 bank conflicts, 0 spills!
template <bool W_F32>
__global__ void __launch_bounds__(256, 2)
k_gemm_bf16_r9700(const void* __restrict__ W_raw, int rows, int D, int N,
                  const float* __restrict__ x, float* __restrict__ out) {
#if defined(__GFX12__)
    constexpr int BM = 128, BN = 32, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK];   // 16,384 B
    __shared__ __align__(16) uint16_t sB[BN][BK];   //  4,096 B
    const int tid = (int) threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;        // 4 M-waves (32 tokens each) x 2 N-waves (16 rows each)
    const int l16 = lane & 15, hi = lane >> 4, l16_swz = l16 & 7;
    const int m0 = (int) blockIdx.y * BM;
    const int n0 = (int) blockIdx.x * BN;

    const int r0 = tid >> 3, c8 = tid & 7;          // 8 threads per row (128B coalesced), 4 M-rows/thread
    const int swz = (c8 ^ (r0 & 7)) * 8;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 16 * wn + l16;

    rt_f8 acc0 = rt_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    rt_f8 acc1 = rt_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto f2bf = [](float f) -> uint16_t {
        uint32_t u = __float_as_uint(f);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    };

#pragma unroll 1
    for (int ks = 0; ks < D; ks += BK) {
        // Load 128x64 FP32 x -> BF16 sA (4 rows/thread, 2 float4/row = 8 elems)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + r0 + i * 32;
            uint16_t bv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (gm < N) {
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t) gm * D + ks + c8 * 8);
                const float4 v0 = xp[0], v1 = xp[1];
                bv[0] = f2bf(v0.x); bv[1] = f2bf(v0.y); bv[2] = f2bf(v0.z); bv[3] = f2bf(v0.w);
                bv[4] = f2bf(v1.x); bv[5] = f2bf(v1.y); bv[6] = f2bf(v1.z); bv[7] = f2bf(v1.w);
            }
            *reinterpret_cast<uint4*>(&sA[r0 + i * 32][swz]) = *reinterpret_cast<const uint4*>(bv);
        }
        // Load 32x64 W (BF16 or FP32->BF16) -> sB
        if constexpr (W_F32) {
            const float* Wf = static_cast<const float*>(W_raw);
            const float4* wp = reinterpret_cast<const float4*>(Wf + (size_t) (n0 + r0) * D + ks + c8 * 8);
            const float4 w0 = wp[0], w1 = wp[1];
            uint16_t wv[8] = {f2bf(w0.x), f2bf(w0.y), f2bf(w0.z), f2bf(w0.w),
                              f2bf(w1.x), f2bf(w1.y), f2bf(w1.z), f2bf(w1.w)};
            *reinterpret_cast<uint4*>(&sB[r0][swz]) = *reinterpret_cast<const uint4*>(wv);
        } else {
            const uint16_t* Wb = static_cast<const uint16_t*>(W_raw);
            const uint4 wv = *reinterpret_cast<const uint4*>(Wb + (size_t) (n0 + r0) * D + ks + c8 * 8);
            *reinterpret_cast<uint4*>(&sB[r0][swz]) = wv;
        }
        __syncthreads();

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            const rt_b8 A0 = *reinterpret_cast<const rt_b8*>(&sA[ar0][koff]);
            const rt_b8 A1 = *reinterpret_cast<const rt_b8*>(&sA[ar1][koff]);
            const rt_b8 B0 = *reinterpret_cast<const rt_b8*>(&sB[br0][koff]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A0, B0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A1, B0, acc1);
        }
        __syncthreads();
    }

    const int col = n0 + 16 * wn + l16;
    if (col < rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm0 = m0 + 32 * wm + 8 * hi + i;
            const int tm1 = tm0 + 16;
            if (tm0 < N) out[(size_t) tm0 * rows + col] = acc0[i];
            if (tm1 < N) out[(size_t) tm1 * rows + col] = acc1[i];
        }
    }
#else
    (void) W_raw; (void) rows; (void) D; (void) N; (void) x; (void) out;
#endif
}
#endif


__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// dot of an fp32 row (D % 128 == 0) with x: lane l reads float4 chunks l, l + 32, ...
__device__ __forceinline__ float row_dot_f32(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {   // STRATA_Q4_D_ROUTER (default on, =0 off): all 16 weight and 16 activation float4 loads in flight before the first use; the same arithmetic in the same order
        float4 a[16], b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { a[k] = reinterpret_cast<const float4*>(w)[lane + 32 * k]; b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k]; }
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i], b = reinterpret_cast<const float4*>(x)[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot_f32(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_f32(sgw, x, D, lane, fast);
        if (lane == 0) *sg = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;
    // Log-space Top-K + minimal expf/fdiv reduction (E <= 256 -> 8 per lane, lowest index wins ties).
    // Since exp(z - m) / Z is strictly monotone in z, when norm_topk != 0 the partition Z cancels identically:
    //   (exp(z_k - m) / Z) / sum_j (exp(z_j - m) / Z) == exp(z_k - m) / sum_j exp(z_j - m),
    // reducing expf calls from E (256) to top_k (8) and FP32 divisions from E + top_k (264) to 1.
    float z[8];
    uint8_t used[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float raw = (i * 32 + lane < E) ? __ldcg(logits + i * 32 + lane) : -INFINITY;
        z[i] = isfinite(raw) ? raw : -FLT_MAX;
    }
    float chosen[16];
    int cidx[16];
    const int k_cap = (top_k < 16) ? top_k : 16;
    if (norm_topk) {
        for (int k = 0; k < k_cap; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && !used[i] && (z[i] > bv || (z[i] == bv && e < bi))) { bv = z[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (mi < 0 || mi >= E) { mi = (k < E) ? k : 0; mv = -FLT_MAX; }
            chosen[k] = mv;
            cidx[k] = mi;
            if ((mi & 31) == lane) { used[mi >> 5] = 1; z[mi >> 5] = -INFINITY; }
        }
        if (lane == 0) {
            const float m = isfinite(chosen[0]) ? chosen[0] : 0.0f;
            float csum = 0.0f;
            for (int k = 0; k < k_cap; ++k) {
                chosen[k] = expf(chosen[k] - m);
                csum += chosen[k];
            }
            const float inv_csum = (csum > 0.0f && isfinite(csum)) ? (1.0f / csum) : (k_cap > 0 ? (1.0f / (float) k_cap) : 0.0f);
            for (int k = 0; k < k_cap; ++k) {
                out_idx[k] = cidx[k];
                out_w[k] = (csum > 0.0f && isfinite(csum)) ? (chosen[k] * inv_csum) : inv_csum;
            }
            *ctr = 0;
        }
    } else {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, z[i]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (!isfinite(m)) m = 0.0f;
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { z[i] = (i * 32 + lane < E) ? expf(z[i] - m) : 0.0f; ssum += z[i]; }
        ssum = warp_sum(ssum);
        for (int k = 0; k < k_cap; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && !used[i] && (z[i] > bv || (z[i] == bv && e < bi))) { bv = z[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (mi < 0 || mi >= E) { mi = (k < E) ? k : 0; mv = 0.0f; }
            chosen[k] = mv;
            cidx[k] = mi;
            if ((mi & 31) == lane) { used[mi >> 5] = 1; z[mi >> 5] = -1.0f; }
        }
        if (lane == 0) {
            const bool ok_s = (ssum > 0.0f && isfinite(ssum));
            const float inv_ssum = ok_s ? (1.0f / ssum) : (E > 0 ? (1.0f / (float) E) : 0.0f);
            for (int k = 0; k < k_cap; ++k) {
                out_idx[k] = cidx[k];
                out_w[k] = ok_s ? (chosen[k] * inv_ssum) : inv_ssum;
            }
            *ctr = 0;
        }
    }
}

// rows_each rows of A then rows_each rows of B (both [rows_each, D] fp32) against the same x; out_a / out_b [rows_each].  grid (2 * rows_each + 7) / 8, 256 threads.
__global__ void __launch_bounds__(256) k_gemv_pair(const float* __restrict__ A, const float* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot_f32((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}

// dot of a BF16 row (D % 256 == 0) with up to NT token rows of x: lane l reads 128-bit uint4 chunks (8 BF16 weights) ONCE and dots across NT tokens
template <int NT>
__device__ __forceinline__ void row_dot_bf16_nt(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int nv, int lane, bool fast, float (&acc)[NT]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (fast && D == 2048 && NT == 1) {
        uint4 a[8];
        float4 b0[8], b1[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] = reinterpret_cast<const uint4*>(w)[lane + 32 * k];
            b0[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k)];
            b1[k] = reinterpret_cast<const float4*>(x)[2 * (lane + 32 * k) + 1];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u[4] = {a[k].x, a[k].y, a[k].z, a[k].w};
            const float xs[8] = {b0[k].x, b0[k].y, b0[k].z, b0[k].w, b1[k].x, b1[k].y, b1[k].z, b1[k].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[0] += __uint_as_float(u[j] << 16) * xs[2 * j] + __uint_as_float(u[j] & 0xFFFF0000u) * xs[2 * j + 1];
            }
        }
        acc[0] = warp_sum(acc[0]);
        return;
    }
    for (int i = lane; i < D / 8; i += 32) {
        const uint4 w4 = reinterpret_cast<const uint4*>(w)[i];
        const uint32_t u[4] = {w4.x, w4.y, w4.z, w4.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j] = __uint_as_float(u[j] << 16);
            wf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nv) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + 2 * i;
                const float4 x0 = xp[0], x1 = xp[1];
                const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[t] += wf[j] * xs[j];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nv) acc[t] = warp_sum(acc[t]);
}

// Multi-token BF16 router: tiles up to NT (1..4) tokens per blockIdx.y so gate [E, D] BF16 is read once per tile.
template <int NT>
__global__ void __launch_bounds__(256) k_router_bf16(const uint16_t* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk, int N,
                                                     float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok0 = blockIdx.y * NT;
    const int nv = min(NT, N - tok0);
    if (nv <= 0) return;
    x += static_cast<size_t>(tok0) * D;
    logits += static_cast<size_t>(tok0) * E;
    sg += tok0;
    out_idx += tok0 * top_k;
    out_w += tok0 * top_k;
    ctr += blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        float v[NT];
        row_dot_bf16_nt<NT>(gate + static_cast<size_t>(row) * D, x, D, nv, lane, fast, v);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) if (t < nv) logits[static_cast<size_t>(t) * E + row] = v[t];
        }
    } else if (warp < nv) {
        const float v = row_dot_f32(sgw, x + static_cast<size_t>(warp) * D, D, lane, fast);
        if (lane == 0) sg[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp < nv) {
        const float* lg_t = logits + static_cast<size_t>(warp) * E;
        int* idx_t = out_idx + warp * top_k;
        float* w_t = out_w + warp * top_k;
        float p[8];
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (i * 32 + lane < E) ? __ldcg(lg_t + i * 32 + lane) : -INFINITY;
            m = fmaxf(m, p[i]);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { p[i] = (i * 32 + lane < E) ? expf(p[i] - m) : 0.0f; ssum += p[i]; }
        ssum = warp_sum(ssum);
#pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p[i] / ssum;
        float chosen[16];
        int cidx[16];
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            chosen[k] = mv;
            cidx[k] = mi;
            csum += mv;
            if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                idx_t[k] = cidx[k];
                w_t[k] = norm_topk ? chosen[k] / csum : chosen[k];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *ctr = 0;
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16_pair(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int rows_each, int D, int N,
                                                        const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    float v[NT];
    row_dot_bf16_nt<NT>((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
        float* dst = (isb ? out_b : out_a) + static_cast<size_t>(tok0) * rows_each + row;
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) dst[static_cast<size_t>(t) * rows_each] = v[t];
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, int N, const float* __restrict__ x, float* __restrict__ out, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int tok0 = blockIdx.y * NT, nv = min(NT, N - tok0);
    if (nv <= 0) return;
    float v[NT];
    row_dot_bf16_nt<NT>(W + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok0) * D, D, nv, lane, fast, v);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) if (t < nv) out[static_cast<size_t>(tok0 + t) * rows + row] = v[t];
    }
}

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32
bool router_fused_ok_halo(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 256; }

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_router<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, logits, sg, idx, w, ctr, fast);
}

void router_fused_bf16(const uint16_t* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    if (N == 1) k_router_bf16<1><<<dim3(E / 8 + 1, 1), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, N, logits, sg, idx, w, ctr, fast);
    else if (N == 2) k_router_bf16<2><<<dim3(E / 8 + 1, 1), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, N, logits, sg, idx, w, ctr, fast);
    else if (N == 3) k_router_bf16<3><<<dim3(E / 8 + 1, 1), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, N, logits, sg, idx, w, ctr, fast);
    else k_router_bf16<4><<<dim3(E / 8 + 1, (N + 3) / 4), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, N, logits, sg, idx, w, ctr, fast);
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 64 && (rows & 31) == 0 && (D & 63) == 0 && r9700_pf_fast() &&
        r9700_pf_env_sub("STRATA_R9700_Q4_PF_ROUTER_WMMA", true)) {
        k_gemm_bf16_r9700<false><<<dim3((unsigned) (rows / 32), (unsigned) ((N + 127) / 128)), 256, 0, s>>>(W, rows, D, N, x, out);
        return;
    }
#endif
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    if (N == 1) k_gemv_bf16<1><<<dim3((rows + 7) / 8, 1), 256, 0, s>>>(W, rows, D, N, x, out, fast);
    else k_gemv_bf16<4><<<dim3((rows + 7) / 8, (N + 3) / 4), 256, 0, s>>>(W, rows, D, N, x, out, fast);
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 64 && (rows_each & 31) == 0 && (D & 63) == 0 && r9700_pf_fast() &&
        r9700_pf_env_sub("STRATA_R9700_Q4_PF_ROUTER_WMMA", true)) {
        const dim3 gr((unsigned) (rows_each / 32), (unsigned) ((N + 127) / 128));
        k_gemm_bf16_r9700<false><<<gr, 256, 0, s>>>(A, rows_each, D, N, x, out_a);
        k_gemm_bf16_r9700<false><<<gr, 256, 0, s>>>(B, rows_each, D, N, x, out_b);
        return;
    }
#endif
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    if (N == 1) k_gemv_bf16_pair<1><<<dim3((2 * rows_each + 7) / 8, 1), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast);
    else k_gemv_bf16_pair<4><<<dim3((2 * rows_each + 7) / 8, (N + 3) / 4), 256, 0, s>>>(A, B, rows_each, D, N, x, out_a, out_b, fast);
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_gemv_pair<<<dim3((2 * rows_each + 7) / 8, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

bool gemv_f32_r9700(const float* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    if (N >= 64 && (rows & 31) == 0 && (D & 63) == 0 && r9700_pf_fast() &&
        r9700_pf_env_sub("STRATA_R9700_Q4_PF_ROUTER_WMMA", true)) {
        k_gemm_bf16_r9700<true><<<dim3((unsigned) (rows / 32), (unsigned) ((N + 127) / 128)), 256, 0, s>>>(W, rows, D, N, x, out);
        return true;
    }
#else
    (void) W; (void) rows; (void) D; (void) x; (void) N; (void) out; (void) s;
#endif
    return false;
}

}  // namespace strata::q4lite::gpu
