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


// Bit-identical to row_dot_f32 on host-widened BF16 weights: each lane reads uint2 (4 x BF16 = 8 B, half the BW of float4) at the exact same chunk indices lane + 32 * k.
__device__ __forceinline__ float row_dot_bf16(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {
        uint2 a[16];
        float4 b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a[k] = reinterpret_cast<const uint2*>(w)[lane + 32 * k];
            b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k];
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w0 = __uint_as_float((a[k].x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(a[k].x & 0xFFFF0000u);
            const float w2 = __uint_as_float((a[k].y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(a[k].y & 0xFFFF0000u);
            acc += w0 * b[k].x + w1 * b[k].y + w2 * b[k].z + w3 * b[k].w;
        }
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const uint2 a = reinterpret_cast<const uint2*>(w)[i];
        const float4 b = reinterpret_cast<const float4*>(x)[i];
        const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
        acc += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(256) k_router_bf16(const uint16_t* __restrict__ gate, const float* __restrict__ x, const uint16_t* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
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
        const float v = row_dot_bf16(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_bf16(sgw, x, D, lane, fast);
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

__global__ void __launch_bounds__(256) k_gemv_pair_bf16(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot_bf16((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}

template <int NT>
__global__ void __launch_bounds__(128) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * NT;
    if (row >= rows) return;
    const uint16_t* wr = W + static_cast<size_t>(row) * D;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const uint2 a = reinterpret_cast<const uint2*>(wr)[i];
        const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
                acc[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0 && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    }
}

// Row-blocked batch BF16 GEMV matching ling32::gpu::gemv_f32_rows_kernel: shares each float4 activation read across NR rows so prefill chunks (N >= 64) avoid 4x L2 traffic. Bit-identical to k_gemv_bf16.
template <int NT, int NR>
__global__ void __launch_bounds__(128) k_gemv_bf16_rows(const uint16_t* __restrict__ W, int rows, int D, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * NR;
    if (row0 >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    const uint2* wr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) wr[r] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * D);
    for (int i = lane; i < (D >> 2); i += 32) {
        float w0[NR], w1[NR], w2[NR], w3[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint2 a = wr[r][i];
            w0[r] = __uint_as_float((a.x & 0xFFFFu) << 16);
            w1[r] = __uint_as_float(a.x & 0xFFFF0000u);
            w2[r] = __uint_as_float((a.y & 0xFFFFu) << 16);
            w3[r] = __uint_as_float(a.y & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += w0[r] * b.x + w1[r] * b.y + w2[r] * b.z + w3[r] * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[r][t] = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < rows && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row0 + r] = acc[r][t];
        }
}

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32
bool router_fused_ok_halo(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 256; }

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_router<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, logits, sg, idx, w, ctr, fast);
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_gemv_pair<<<dim3((2 * rows_each + 7) / 8, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s) {
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_router_bf16<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, norm_topk ? 1 : 0, logits, sg, idx, w, ctr, fast);
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    if (rows_each <= 0 || N <= 0) return;
    static const bool fast = [] { const char* e = std::getenv("STRATA_Q4_D_ROUTER"); return !(e && e[0] == '0'); }();
    k_gemv_pair_bf16<<<dim3((2 * rows_each + 7) / 8, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    if (N <= 1) k_gemv_bf16<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N <= 4) k_gemv_bf16<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N >= 64 && rows % 4 == 0 && (D & 3) == 0) k_gemv_bf16_rows<8, 4><<<dim3((rows + 15) / 16, (N + 7) / 8), 128, 0, s>>>(W, rows, D, x, N, out);
    else k_gemv_bf16<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(W, rows, D, x, N, out);
}

}  // namespace strata::q4lite::gpu
