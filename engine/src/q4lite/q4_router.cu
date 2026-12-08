// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair, two fp32 matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float __ldcg(const float* p) { return __builtin_nontemporal_load(p); }   // HIP has no __ldcg: a cache-global load
#endif

namespace strata::q4lite::gpu {

namespace {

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
    // softmax over E (E <= 256 -> 8 per lane), then top-k with the lowest index winning ties
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? __ldcg(logits + i * 32 + lane) : -INFINITY;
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
            out_idx[k] = cidx[k];
            out_w[k] = norm_topk ? chosen[k] / csum : chosen[k];
        }
        *ctr = 0;
    }
}

// NT = 2..8 tokens in one grid (E / 8 + 1 blocks): each row of gate and sgw is read ONCE for all NT tokens; warps 0..NT-1 of the last block run softmax + top-k in parallel.
template <int NT>
__global__ void __launch_bounds__(256) k_router_n(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                  float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr) {
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float4* wp = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * D);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 4; i += 32) {
            const float4 a = wp[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) logits[static_cast<size_t>(t) * E + row] = v;
        }
    } else if (warp == 0) {
        const float4* wp = reinterpret_cast<const float4*>(sgw);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 4; i += 32) {
            const float4 a = wp[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) sg[t] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp >= NT) return;
    const int tok = warp;
    const float* ltok = logits + static_cast<size_t>(tok) * E;
    int* oidx = out_idx + tok * top_k;
    float* ow = out_w + tok * top_k;
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? __ldcg(ltok + i * 32 + lane) : -INFINITY;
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
            oidx[k] = cidx[k];
            ow[k] = norm_topk ? chosen[k] / csum : chosen[k];
        }
        if (tok == 0) *ctr = 0;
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

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32
bool router_fused_ok_halo(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 256; }

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    const int ntk = norm_topk ? 1 : 0;
    switch (N) {
    case 2: k_router_n<2><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 3: k_router_n<3><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 4: k_router_n<4><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 5: k_router_n<5><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 6: k_router_n<6><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 7: k_router_n<7><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    case 8: k_router_n<8><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr); return;
    default: k_router<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast); return;
    }
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_gemv_pair<<<dim3((2 * rows_each + 7) / 8, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

}  // namespace strata::q4lite::gpu
