// ncx_peer.cu - two-GPU routed experts for ncx (see ncx_peer.hpp)
#include "ncx_peer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <thread>

namespace ncx {

namespace {

#define PCK(x)                                                                                         \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            char b_[512];                                                                              \
            std::snprintf(b_, sizeof b_, "CUDA %s at %s:%d: %s", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            err = b_;                                                                                  \
            return false;                                                                              \
        }                                                                                              \
    } while (0)
#define PCK_FATAL(x)                                                                                   \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "[ncx-peer] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

// Same arithmetic and order as k_expert_combine (ncx_kernels.cu): acc = fma(y[k], w[k], acc) for k = 0..9, rounded to bf16;
// the row of pair (t,k) comes from the peer landing buffer when the peer owns the expert, from this card's rows otherwise.
__global__ void k_combine_peer(const float* __restrict__ y0, const float* __restrict__ yp, const int32_t* __restrict__ ids,
                               const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float* src = own1[ids[p]] ? yp : y0;
            acc = fmaf(src[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

// Staged prefill: combine on GPU1. y1 is GPU1's pair rows (peer + staged experts); y0 is GPU0's
// pair rows for the resident experts, read directly over P2P only where the mask says GPU0 owns the pair.
__global__ void k_combine_stage(const float* __restrict__ y1, const float* __restrict__ y0, const int32_t* __restrict__ ids1,
                                const float* __restrict__ wts1, const uint8_t* __restrict__ own1, int K10,
                                __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const bool local = own1[ids1[p]] != 0;
            const float v = local ? y1[p * 768 + j] : __ldcv(y0 + p * 768 + j);
            acc = fmaf(v, wts1[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

// Vectorized variant: 192 threads each own 4 adjacent columns (float4 loads, 8-byte bf16 stores).
// Keeps the same k=0..K10-1 fmaf order per column, so it is bit-identical to k_combine_stage.
__global__ void k_combine_stage_v4(const float* __restrict__ y1, const float* __restrict__ y0, const int32_t* __restrict__ ids1,
                                   const float* __restrict__ wts1, const uint8_t* __restrict__ own1, int K10,
                                   __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        const bool local = own1[ids1[p]] != 0;
        float4 v;
        if (local) {
            v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        } else {
            asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(y0 + p * 768 + j));
        }
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// Cached-load variant: reads GPU0's pair rows with normal (L1/L2-cached) vector loads instead of ld.global.cv.
__global__ void k_combine_stage_v4_cache(const float* __restrict__ y1, const float* __restrict__ y0, const int32_t* __restrict__ ids1,
                                         const float* __restrict__ wts1, const uint8_t* __restrict__ own1, int K10,
                                         __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        const bool local = own1[ids1[p]] != 0;
        const float4 v = *reinterpret_cast<const float4*>((local ? y1 : y0) + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// DMA-copied variant: y0c is a local GPU1 copy of GPU0's pair-row buffer; every k row is local,
// with the identical k=0..K10-1 fmaf order as k_combine_stage_v4.
__global__ void k_combine_stage_v4_y0copy(const float* __restrict__ y1, const float* __restrict__ y0c,
                                          const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                          const uint8_t* __restrict__ own1, int K10,
                                          __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        const bool local = own1[ids1[p]] != 0;
        const float4 v = *reinterpret_cast<const float4*>((local ? y1 : y0c) + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// Reverse partial path: GPU1 sums its local pair rows and writes the compact float partial into
// the second pair-row slot of each token in GPU0's d_yp0_ buffer. GPU0 then adds its own partial
// (stored in row 0 by k_combine_partial_gpu0_v4) and converts to bf16 locally.
__global__ void k_combine_local_partial_gpu1_v4(const float* __restrict__ y1, float* __restrict__ y0_dst,
                                                const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                                const uint8_t* __restrict__ mask1, int K10) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!mask1[ids1[p]]) continue;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    *reinterpret_cast<float4*>(y0_dst + ((size_t)t * K10 + 1) * 768 + j) = make_float4(a0, a1, a2, a3);
}

__global__ void k_combine_local_partial_gpu1_half_v4(const float* __restrict__ y1, float* __restrict__ y0_dst,
                                                    const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                                    const uint8_t* __restrict__ mask1, int K10) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!mask1[ids1[p]]) continue;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __half2 h0, h1;
    h0.x = __float2half_rn(a0); h0.y = __float2half_rn(a1);
    h1.x = __float2half_rn(a2); h1.y = __float2half_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    __half* dst = reinterpret_cast<__half*>(y0_dst + ((size_t)t * K10 + 1) * 768) + j;
    *reinterpret_cast<uint2*>(dst) = u;
}

__global__ void k_combine_local_partial_gpu1_half2_v4(const float* __restrict__ y1, float* __restrict__ y0_dst,
                                                     const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                                     const uint8_t* __restrict__ mask1, int K10, int T) {
    const int part = threadIdx.x / 192;
    const int lane = threadIdx.x - part * 192;
    const int t = blockIdx.x * 2 + part;
    if (t >= T) return;
    const int j = lane * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!mask1[ids1[p]]) continue;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __half2 h0, h1;
    h0.x = __float2half_rn(a0); h0.y = __float2half_rn(a1);
    h1.x = __float2half_rn(a2); h1.y = __float2half_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    __half* dst = reinterpret_cast<__half*>(y0_dst + ((size_t)t * K10 + 1) * 768) + j;
    *reinterpret_cast<uint2*>(dst) = u;
}

__global__ void k_combine_local_partial_gpu1_half96_v4(const float* __restrict__ y1, float* __restrict__ y0_dst,
                                                      const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                                      const uint8_t* __restrict__ mask1, int K10) {
    const int t = blockIdx.x;
    const int j0 = threadIdx.x * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!mask1[ids1[p]]) continue;
        const float* row = y1 + p * 768;
        const float4 v = *reinterpret_cast<const float4*>(row + j0);
        const float4 u = *reinterpret_cast<const float4*>(row + j0 + 384);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0); a1 = fmaf(v.y, w, a1); a2 = fmaf(v.z, w, a2); a3 = fmaf(v.w, w, a3);
        b0 = fmaf(u.x, w, b0); b1 = fmaf(u.y, w, b1); b2 = fmaf(u.z, w, b2); b3 = fmaf(u.w, w, b3);
    }
    __half2 h0, h1, g0, g1;
    h0.x = __float2half_rn(a0); h0.y = __float2half_rn(a1);
    h1.x = __float2half_rn(a2); h1.y = __float2half_rn(a3);
    g0.x = __float2half_rn(b0); g0.y = __float2half_rn(b1);
    g1.x = __float2half_rn(b2); g1.y = __float2half_rn(b3);
    uint2 o0, o1;
    o0.x = *reinterpret_cast<const uint32_t*>(&h0); o0.y = *reinterpret_cast<const uint32_t*>(&h1);
    o1.x = *reinterpret_cast<const uint32_t*>(&g0); o1.y = *reinterpret_cast<const uint32_t*>(&g1);
    __half* dst = reinterpret_cast<__half*>(y0_dst + ((size_t)t * K10 + 1) * 768) + j0;
    *reinterpret_cast<uint2*>(dst) = o0;
    *reinterpret_cast<uint2*>(dst + 384) = o1;
}

__global__ void k_combine_final_reverse_half_v4(const float* __restrict__ y0,
                                                int K10, __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    const float4 p0 = *reinterpret_cast<const float4*>(y0 + (size_t)t * K10 * 768 + j);
    const __half* src = reinterpret_cast<const __half*>(y0 + ((size_t)t * K10 + 1) * 768) + j;
    const uint2 u = *reinterpret_cast<const uint2*>(src);
    __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(p0.x + f0.x); o0.y = __float2bfloat16_rn(p0.y + f0.y);
    o1.x = __float2bfloat16_rn(p0.z + f1.x); o1.y = __float2bfloat16_rn(p0.w + f1.y);
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&o0);
    o.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = o;
}

__global__ void k_combine_final_reverse_v4(const float* __restrict__ y0,
                                           int K10, __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    const float4 p0 = *reinterpret_cast<const float4*>(y0 + (size_t)t * K10 * 768 + j);
    const float4 p1 = *reinterpret_cast<const float4*>(y0 + ((size_t)t * K10 + 1) * 768 + j);
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(p0.x + p1.x); o0.y = __float2bfloat16_rn(p0.y + p1.y);
    o1.x = __float2bfloat16_rn(p0.z + p1.z); o1.y = __float2bfloat16_rn(p0.w + p1.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// Partial-combine path: GPU0 sums the pair rows it owns into the first pair row of each token
// (compact T*768 float output), so GPU1 reads one partial per token instead of all remote rows.
// k_combine_stage_v4_partial adds GPU1's local terms and the remote partial; arithmetic order is
// local terms then remote partial (one small FP32 rounding deviation from the exact k-order).
__global__ void k_combine_partial_gpu0_v4(float* __restrict__ y0, const int32_t* __restrict__ ids0,
                                          const float* __restrict__ wts0, const uint8_t* __restrict__ rowmask0,
                                          int K10) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (rowmask0[ids0[p]]) continue;  // peer-owned or staged expert: not GPU0's contribution
        const float4 v = *reinterpret_cast<const float4*>(y0 + p * 768 + j);
        const float w = wts0[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    *reinterpret_cast<float4*>(y0 + (size_t)t * K10 * 768 + j) = make_float4(a0, a1, a2, a3);
}

__global__ void k_combine_stage_v4_partial(const float* __restrict__ y1, const float* __restrict__ y0,
                                           const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                           const uint8_t* __restrict__ own1, int K10,
                                           __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!own1[ids1[p]]) continue;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    float4 rem;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(rem.x), "=f"(rem.y), "=f"(rem.z), "=f"(rem.w)
                 : "l"(y0 + (size_t)t * K10 * 768 + j));
    a0 += rem.x; a1 += rem.y; a2 += rem.z; a3 += rem.w;
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

__global__ void k_combine_stage_v4_partial_out(const float* __restrict__ y1, const float* __restrict__ y0,
                                           const int32_t* __restrict__ ids1, const float* __restrict__ wts1,
                                           const uint8_t* __restrict__ own1, int K10,
                                           __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        if (!own1[ids1[p]]) continue;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    float4 rem;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(rem.x), "=f"(rem.y), "=f"(rem.z), "=f"(rem.w)
                 : "l"(y0 + (size_t)t * K10 * 768 + j));
    a0 += rem.x; a1 += rem.y; a2 += rem.z; a3 += rem.w;
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// Local-only variant for NCX_PEER_DIRECT_Y1: GPU0 stores its own pair rows directly into
// xs1_.y (peer memory), so every k row is local and no P2P read is needed in the combine.
__global__ void k_combine_stage_v4_local(const float* __restrict__ y1, const float* __restrict__ wts1,
                                         int K10, __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const int j = threadIdx.x * 4;
    if (j >= 768) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < K10; ++k) {
        const size_t p = (size_t)t * K10 + k;
        const float4 v = *reinterpret_cast<const float4*>(y1 + p * 768 + j);
        const float w = wts1[p];
        a0 = fmaf(v.x, w, a0);
        a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2);
        a3 = fmaf(v.w, w, a3);
    }
    __nv_bfloat162 o0, o1;
    o0.x = __float2bfloat16_rn(a0); o0.y = __float2bfloat16_rn(a1);
    o1.x = __float2bfloat16_rn(a2); o1.y = __float2bfloat16_rn(a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + (size_t)t * 768 + j) = u;
}

// ---- direct mode: mailbox in pinned host memory, flags polled inside kernels ----
struct Mailbox {
    uint32_t in_flag;  uint32_t pad0[31];   // written by the primary: call number whose inputs are ready
    uint32_t out_flag; uint32_t pad1[31];   // written by the peer: call number whose rows are ready
    int32_t ids[8 * 10];
    uint16_t lat[8 * 768];
    float y[8 * 10 * 768];
    unsigned long long dbg[64][8];  // NCX_PEER_TIME: globaltimer stamps per call (seq % 64), see the kernels below
};
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
// .acquire / .release need sm_70+ (PTX ISA); Pascal (sm_6x) falls back to volatile accesses + a system fence (nc-vast2)
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
// primary: publish ids + latent of this call
__global__ void k_pm_send(Mailbox* mb, const uint32_t* c0, const int32_t* ids, const uint16_t* lat, int T) {
    volatile int32_t* mi = mb->ids;
    volatile uint16_t* ml = mb->lat;
    const unsigned long long t0 = gtimer();
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) mi[i] = ids[i];
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_rel(&mb->in_flag, *c0 + 1);
        const unsigned s = (*c0 + 1) & 63;
        mb->dbg[s][0] = t0;
        mb->dbg[s][1] = gtimer();
    }
}
// peer: wait for the inputs of this call and copy them to local buffers
__global__ void k_pm_recv(Mailbox* mb, const uint32_t* c1, int32_t* ids, uint16_t* lat, int T) {
    __shared__ uint32_t want;
    if (threadIdx.x == 0) {
        want = *c1 + 1;
        mb->dbg[want & 63][4] = gtimer();
        while (ld_acq(&mb->in_flag) < want) {}
        __threadfence_system();
        mb->dbg[want & 63][5] = gtimer();
    }
    __syncthreads();
    const volatile int32_t* mi = mb->ids;
    const volatile uint16_t* ml = mb->lat;
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) ids[i] = mi[i];
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) lat[i] = ml[i];
    __syncthreads();
    if (threadIdx.x == 0) mb->dbg[want & 63][6] = gtimer();
}
// peer: publish the rows of the pairs it owns, then the flag; advance the call counter
__global__ void k_pm_store(Mailbox* mb, uint32_t* c1, const ExpDesc* tab, const int32_t* ids, const float* y, int T) {
    volatile float* my = mb->y;
    for (int p = 0; p < T * 10; ++p) {
        if (tab[ids[p]].base == nullptr) continue;
        for (int j = threadIdx.x; j < 768; j += blockDim.x) my[(size_t)p * 768 + j] = y[(size_t)p * 768 + j];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t w = *c1 + 1;
        st_rel(&mb->out_flag, w);
        mb->dbg[w & 63][7] = gtimer();
        *c1 = w;
    }
}
// primary: wait for the peer rows of this call, combine in k order exactly like k_expert_combine
__global__ void k_pm_combine(Mailbox* mb, const uint32_t* c0, const float* __restrict__ y0, const int32_t* __restrict__ ids,
                             const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10, __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) {
        const uint32_t want = *c0 + 1;
        const unsigned long long ts = gtimer();
        while (ld_acq(&mb->out_flag) < want) {}
        __threadfence_system();
        if (blockIdx.x == 0) { mb->dbg[want & 63][2] = ts; mb->dbg[want & 63][3] = gtimer(); }
    }
    __syncthreads();
    const volatile float* my = mb->y;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float v = own1[ids[p]] ? my[p * 768 + j] : y0[p * 768 + j];
            acc = fmaf(v, wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_pm_inc(uint32_t* c) { *c += 1; }

}  // namespace

// ---------------------------------------------------------------------------------------------
// planner
// ---------------------------------------------------------------------------------------------
bool peer_plan_pool(const Pack& pack, uint64_t cap1, PeerPlan& out, std::string& err) {
    out = PeerPlan{};
    out.n_moe = (int)pack.moe_ids.size();
    out.n_exp = pack.n_experts;
    out.owner.resize(pack.experts.size(), 0);
    std::vector<int> order(pack.experts.size());
    std::iota(order.begin(), order.end(), 0);
    const bool balance = std::getenv("NCX_PEER_BALANCE") && std::atoi(std::getenv("NCX_PEER_BALANCE")) != 0;
    // NCX_PEER_COLD=1: give GPU1 the coldest experts per layer so GPU0's hot pool keeps the hottest/most-routed ones.
    // This shifts prefill (and decode) pair traffic toward GPU0 instead of putting the highest p_hit experts on GPU1.
    const bool peer_cold = std::getenv("NCX_PEER_COLD") && std::atoi(std::getenv("NCX_PEER_COLD")) != 0;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    static const bool peer_global_hot = std::getenv("NCX_PEER_GLOBAL_HOT") && std::atoi(std::getenv("NCX_PEER_GLOBAL_HOT")) != 0;
    if (balance && peer_global_hot) {
        // Diagnostic/optimization: use the peer card's byte budget on the globally hottest
        // experts instead of an equal per-layer byte quota. GPU1 has idle compute during
        // prefill, so shifting routed mass toward it reduces the primary card's MoE work.
        for (int g : order) {
            if (out.owner[(size_t)g]) continue;
            const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
            if (bytes > cap1 - out.bytes[1]) continue;
            out.owner[(size_t)g] = 1;
            out.bytes[1] += bytes;
        }
    } else if (balance && out.n_moe > 0 && out.n_exp > 0) {
        const size_t n_exp = (size_t)out.n_exp;
        const bool peer_count = std::getenv("NCX_PEER_COUNT") && std::atoi(std::getenv("NCX_PEER_COUNT")) != 0;
        static const int skip_top_plan = std::getenv("NCX_PEER_SKIP_TOP") ? std::max(0, std::atoi(std::getenv("NCX_PEER_SKIP_TOP"))) : 0;
        std::vector<uint8_t> deny_peer1(skip_top_plan > 0 ? pack.experts.size() : 0, 0);
        std::vector<std::vector<int>> eids_layers((size_t)out.n_moe);
        std::vector<std::vector<uint64_t>> pref_bytes((size_t)out.n_moe);
        for (int m = 0; m < out.n_moe; ++m) {
            auto& eids = eids_layers[(size_t)m];
            eids.resize(n_exp);
            const size_t base = (size_t)m * n_exp;
            for (size_t e = 0; e < n_exp; ++e) eids[e] = (int)(base + e);
            if (peer_cold) std::stable_sort(eids.begin(), eids.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit < pack.experts[(size_t)b].p_hit; });
            else std::stable_sort(eids.begin(), eids.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
            if (peer_count) {
                auto& pf = pref_bytes[(size_t)m];
                pf.resize(n_exp + 1);
                pf[0] = 0;
                for (size_t e = 0; e < n_exp; ++e) {
                    const uint64_t bytes = (pack.experts[(size_t)eids[e]].bytes + 255ull) & ~255ull;
                    pf[e + 1] = pf[e] + bytes;
                }
            }
        }
        if (peer_count) {
            // Count-balanced resident plan: give every layer the same number of resident
            // experts instead of the same bytes. Late layers have larger slabs, so this
            // spends more of the fixed VRAM budget there and less on small early slabs,
            // equalizing the number of active expert kernels GPU1 runs per layer.
            size_t lo = 0, hi = n_exp;
            while (lo < hi) {
                const size_t mid = (lo + hi + 1) / 2;
                uint64_t need = 0; bool fits = true;
                for (int m = 0; m < out.n_moe; ++m) {
                    need += pref_bytes[(size_t)m][mid];
                    if (need > cap1) { fits = false; break; }
                }
                if (fits) lo = mid; else hi = mid - 1;
            }
            const size_t n_sel = lo;
            for (int m = 0; m < out.n_moe; ++m) for (size_t e = 0; e < std::min(n_sel, n_exp); ++e) {
                const int g = eids_layers[(size_t)m][e];
                out.owner[(size_t)g] = 1;
                out.bytes[1] += pref_bytes[(size_t)m][e + 1] - pref_bytes[(size_t)m][e];
            }
            // Spend granularity remainder on the cheapest next expert, at most one extra
            // per layer first so counts stay balanced.
            std::vector<int> nexts;
            for (int m = 0; m < out.n_moe; ++m) if (n_sel < n_exp) nexts.push_back(m);
            std::stable_sort(nexts.begin(), nexts.end(), [&](int a, int b) {
                const uint64_t ba = pref_bytes[(size_t)a][n_sel + 1] - pref_bytes[(size_t)a][n_sel];
                const uint64_t bb = pref_bytes[(size_t)b][n_sel + 1] - pref_bytes[(size_t)b][n_sel];
                return ba < bb;
            });
            for (int m : nexts) {
                const uint64_t bytes = pref_bytes[(size_t)m][n_sel + 1] - pref_bytes[(size_t)m][n_sel];
                if (bytes > cap1 - out.bytes[1]) continue;
                const int g = eids_layers[(size_t)m][n_sel];
                out.owner[(size_t)g] = 1;
                out.bytes[1] += bytes;
            }
            // fill any tiny remainder globally by heat
            auto fill_left = [&](int g) {
                if (out.owner[(size_t)g]) return;
                const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
                if (bytes > cap1 - out.bytes[1]) return;
                out.owner[(size_t)g] = 1;
                out.bytes[1] += bytes;
            };
            if (peer_cold) { for (auto it = order.rbegin(); it != order.rend(); ++it) fill_left(*it); }
            else { for (int g : order) fill_left(g); }
        } else {
        // Give every MoE layer the same byte quota on the peer card (top p_hit experts within each layer),
        // then use any leftover capacity on the globally hottest remaining experts.
        const uint64_t quota = cap1 / (uint64_t)out.n_moe;
        for (int m = 0; m < out.n_moe; ++m) {
            const auto& eids = eids_layers[(size_t)m];
            // NCX_PEER_SKIP_TOP: leave the hottest N experts per MoE layer out of GPU1's
            // selection so GPU0's hot pool takes them instead. GPU1 then fills its byte
            // quota with cooler experts; this shifts prefill compute from GPU1 to GPU0
            // without changing either card's resident byte budget.
            static const int skip_top = std::getenv("NCX_PEER_SKIP_TOP") ? std::max(0, std::atoi(std::getenv("NCX_PEER_SKIP_TOP"))) : 0;
            const size_t skip_n = peer_cold ? 0 : std::min<size_t>((size_t)skip_top, eids.size());
            for (size_t ei = 0; ei < skip_n && !deny_peer1.empty(); ++ei) deny_peer1[(size_t)eids[ei]] = 1;
            uint64_t used_m = 0;
            for (size_t ei = skip_n; ei < eids.size(); ++ei) {
                const int g = eids[ei];
                const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
                if (bytes > quota - used_m || bytes > cap1 - out.bytes[1]) continue;
                out.owner[(size_t)g] = 1;
                out.bytes[1] += bytes;
                used_m += bytes;
            }
        }
        auto fill_left = [&](int g) {
            if (out.owner[(size_t)g]) return;
            if (!deny_peer1.empty() && deny_peer1[(size_t)g]) return;
            const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
            if (bytes > cap1 - out.bytes[1]) return;
            out.owner[(size_t)g] = 1;
            out.bytes[1] += bytes;
        };
        if (peer_cold) { for (auto it = order.rbegin(); it != order.rend(); ++it) fill_left(*it); }
        else { for (int g : order) fill_left(g); }
        }
    } else {
        for (int g : order) {
            const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
            if (bytes > cap1 - out.bytes[1]) continue;
            out.owner[(size_t)g] = 1;
            out.bytes[1] += bytes;
        }
    }
    if (!out.bytes[1]) { err = "no expert fits in the peer VRAM budget"; out.out_of_room = true; return false; }
    return true;
}

bool peer_plan_owner(const Pack& pack, const uint64_t cap[2], double s0, PeerPlan& out, std::string& err) {
    const int n_moe = (int)pack.moe_ids.size(), n_exp = pack.n_experts;
    out.n_moe = n_moe;
    out.n_exp = n_exp;
    if (n_moe <= 0 || n_exp <= 0 || pack.experts.size() != (size_t)n_moe * (size_t)n_exp) { err = "peer plan: bad expert directory"; return false; }
    if (!(s0 > 0.0 && s0 < 1.0)) { err = "peer plan: share must be in (0,1)"; return false; }
    double total = 0;
    for (const auto& x : pack.experts) total += (double)x.bytes;
    if ((double)cap[0] + (double)cap[1] < total) { err = "peer plan: the two cards cannot hold all experts"; out.out_of_room = true; return false; }
    out.owner.assign((size_t)n_moe * n_exp, 0);
    const double w[2] = {s0, 1.0 - s0};
    double used[2] = {0, 0}, heat_sum[2] = {0, 0}, share_acc = 0, worst = 0;
    std::vector<int> order((size_t)n_exp);
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double B = 0, H = 0;
        std::vector<double> heat((size_t)n_exp);
        for (int e = 0; e < n_exp; ++e) { B += ex[e].bytes; heat[(size_t)e] = ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0; H += heat[(size_t)e]; }
        if (H <= 0.0) { for (auto& h : heat) h = 1.0; H = (double)n_exp; }
        const double quota[2] = {(double)cap[0] * B / total, (double)cap[1] * B / total};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (heat[(size_t)a] != heat[(size_t)b]) return heat[(size_t)a] > heat[(size_t)b];
            if (ex[a].bytes != ex[b].bytes) return ex[a].bytes > ex[b].bytes;
            return a < b;
        });
        double lh[2] = {0, 0}, lb[2] = {0, 0};
        for (int e : order) {
            const double b = ex[e].bytes, h = heat[(size_t)e];
            int best = -1;
            double bs = 1e300;
            for (int r = 0; r < 2; ++r) {
                if (lb[r] + b > quota[r] + 1e-6) continue;
                const double sc = (lh[r] + h) / (w[r] * H);
                if (sc < bs) { bs = sc; best = r; }
            }
            if (best < 0) best = (quota[0] - lb[0] >= quota[1] - lb[1]) ? 0 : 1;  // granularity: the card with more room left
            out.owner[(size_t)m * n_exp + e] = (uint8_t)best;
            lh[best] += h;
            lb[best] += b;
        }
        for (int r = 0; r < 2; ++r) { used[r] += lb[r]; heat_sum[r] += lh[r] / H; }
        share_acc += lh[0] / H;
        worst = std::max(worst, std::fabs(lh[0] / H - s0));
    }
    // repair: a card over its global capacity gives its coldest experts to the other one
    for (int r = 0; r < 2; ++r) {
        if (used[r] <= (double)cap[r]) continue;
        std::vector<int> mine;
        for (size_t g = 0; g < pack.experts.size(); ++g) if (out.owner[g] == r) mine.push_back((int)g);
        std::sort(mine.begin(), mine.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit < pack.experts[(size_t)b].p_hit; });
        for (int g : mine) {
            if (used[r] <= (double)cap[r]) break;
            const double b = pack.experts[(size_t)g].bytes;
            if (used[1 - r] + b > (double)cap[1 - r]) continue;
            out.owner[(size_t)g] = (uint8_t)(1 - r);
            used[r] -= b;
            used[1 - r] += b;
        }
        if (used[r] > (double)cap[r]) { err = "peer plan: capacity repair failed"; out.out_of_room = true; return false; }
    }
    out.bytes[0] = (uint64_t)used[0];
    out.bytes[1] = (uint64_t)used[1];
    out.heat[0] = heat_sum[0] / n_moe;
    out.heat[1] = heat_sum[1] / n_moe;
    out.share0 = share_acc / n_moe;
    out.worst_layer_share0_err = worst;
    return true;
}

// ---------------------------------------------------------------------------------------------
// PeerExperts
// ---------------------------------------------------------------------------------------------
PeerExperts::~PeerExperts() {
    if (!inited_) return;
    if (timing_) {  // NCX_PEER_TIME=1 (needs NCX_NO_GRAPH=1): send -> combine time of each layer of the last step
        cudaSetDevice(dev1_);
        cudaDeviceSynchronize();
        cudaSetDevice(dev0_);
        cudaDeviceSynchronize();
        double tot = 0, tot1 = 0;
        for (int s = 0; s < n_moe_; ++s) {
            float ms = 0;
            if (tev_[0][s] && tev_[1][s] && cudaEventElapsedTime(&ms, tev_[0][s], tev_[1][s]) == cudaSuccess) tot += ms;
            float m1 = 0;
            if (tev1_[0][s] && tev1_[1][s]) cudaEventElapsedTime(&m1, tev1_[0][s], tev1_[1][s]);
            tot1 += m1;
            std::fprintf(stderr, "[peer-time] layer %2d send->combine %.3f ms, peer expert kernels %.3f ms\n", s, ms, m1);
        }
        std::fprintf(stderr, "[peer-time] sum %.3f ms, peer expert kernel sum %.3f ms\n", tot, tot1);
        if (mb_) {
            Mailbox* m = (Mailbox*)mb_;
            std::vector<int> ord(64);
            for (int i = 0; i < 64; ++i) ord[(size_t)i] = i;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return m->dbg[a][0] < m->dbg[b][0]; });
            std::fprintf(stderr, "[peer-time] direct handshake, us (GPU0: send, gap send->combine, wait in combine | GPU1: idle before in_flag, recv copy, experts+store | gap to previous send)\n");
            unsigned long long prev = 0;
            for (int i : ord) {
                const unsigned long long* d = (const unsigned long long*)m->dbg[i];
                if (!d[0]) continue;
                std::fprintf(stderr, "[peer-time]  %7.1f %8.1f %8.1f | %8.1f %6.1f %8.1f | %8.1f\n", (d[1] - d[0]) / 1e3, (d[2] - d[1]) / 1e3, (d[3] - d[2]) / 1e3,
                             (d[5] - d[4]) / 1e3, (d[6] - d[5]) / 1e3, (d[7] - d[6]) / 1e3, prev ? (d[0] - prev) / 1e3 : 0.0);
                prev = d[0];
            }
        }
    }
    disable_prefill_stage();
    cudaSetDevice(dev1_);
    cudaStreamSynchronize(s1_);
    cudaFree(d_sec1_); cudaFree(d_tab1_); cudaFree(d_e8p1_); cudaFree(d_ids1_); cudaFree(d_lat1_); cudaFree(d_raw1_);
    cudaFree(xs1_.zp); cudaFree(xs1_.zh); cudaFree(xs1_.h); cudaFree(xs1_.a); cudaFree(xs1_.y);
    cudaFree(xs1_.aq); cudaFree(xs1_.as);
    cudaEventDestroy(ev_out_);
    cudaEventDestroy(ev_prep_);
    cudaEventDestroy(ev_own_);
    cudaStreamDestroy(s1_);
    if (s1o_) cudaStreamDestroy(s1o_);
    if (s1c2_) cudaStreamDestroy(s1c2_);
    if (s1c_) cudaStreamDestroy(s1c_);
    s1o_ = nullptr; s1c_ = nullptr; s1c2_ = nullptr; ev_prep_ = nullptr; ev_own_ = nullptr;
    cudaSetDevice(dev0_);
    cudaFree(d_sec0_); cudaFree(d_tab0_); cudaFree(d_own1_); cudaFree(d_yp0_);
    if (h_disp_) cudaFreeHost(h_disp_);
    if (h_ret_) cudaFreeHost(h_ret_);
    cudaEventDestroy(ev_in_); cudaEventDestroy(ev_yp_); cudaEventDestroy(ev_merge_);
    cudaStreamDestroy(s0c_);
}

static void launch_peer_pairs_chunked(const ExpDesc* tab, const int* ids, int T, float clamp, const uint8_t* e8p,
                                      ExpertScratch& sc, cudaStream_t st) {
    static const int htok = std::getenv("NCX_PEER_H_TOK") ? std::atoi(std::getenv("NCX_PEER_H_TOK")) : 0;
    if (htok <= 0 || T <= htok) {
        launch_expert_pairs(tab, ids, nullptr, T * 10, 10, clamp, e8p, sc, st);
        return;
    }
    for (int tok0 = 0; tok0 < T; tok0 += htok) {
        const int Tc = std::min(htok, T - tok0);
        ExpertScratch cs = sc;
        const size_t toff = (size_t)tok0 * 768;
        if (cs.z) cs.z = cs.z + toff;
        if (cs.zhl) cs.zhl = cs.zhl + toff;
        if (cs.zhraw) cs.zhraw = cs.zhraw + toff;
        cs.y = sc.y + (size_t)tok0 * 10 * 768;
        launch_expert_pairs(tab, ids + (size_t)tok0 * 10, nullptr, Tc * 10, 10, clamp, e8p, cs, st);
    }
}

bool PeerExperts::init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err, bool pool, int super_tmax) {
    dev0_ = dev0;
    dev1_ = dev1;
    tmax_ = tmax;
    cap_tmax_ = std::max(tmax, super_tmax);
    n_exp_ = pack.n_experts;
    n_moe_ = (int)pack.moe_ids.size();
    int ndev = 0;
    PCK(cudaGetDeviceCount(&ndev));
    if (dev1 < 0 || dev1 >= ndev || dev1 == dev0) { err = "peer device " + std::to_string(dev1) + " is not a second visible CUDA device"; return false; }
    int c01 = 0, c10 = 0;
    PCK(cudaDeviceCanAccessPeer(&c01, dev0, dev1));
    PCK(cudaDeviceCanAccessPeer(&c10, dev1, dev0));
    p2p_ = c01 && c10 && !force_staged;
    if (const char* v = std::getenv("NCX_PEER_STAGED")) if (std::atoi(v)) p2p_ = false;
    if (p2p_) {
        PCK(cudaSetDevice(dev0));
        cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        PCK(cudaSetDevice(dev1));
        e = cudaDeviceEnablePeerAccess(dev0, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        cudaGetLastError();
    }
    const int cap = cap_tmax_;
    sz_ids_ = (size_t)cap * 10 * 4;
    sz_lat_ = (size_t)cap * 768 * 2;
    sz_y_ = (size_t)cap * 10 * 768 * 4;
    // ---- peer card ----
    PCK(cudaSetDevice(dev1));
    PCK(cudaFree(0));
    PCK(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking));
    PCK(cudaStreamCreateWithFlags(&s1o_, cudaStreamNonBlocking));
    PCK(cudaStreamCreateWithFlags(&s1c_, cudaStreamNonBlocking));
    PCK(cudaStreamCreateWithFlags(&s1c2_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_out_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_prep_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_own_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_e8p1_, e8p_aug_bytes()));
    {
        std::vector<uint8_t> aug(e8p_aug_bytes());
        e8p_build_aug(aug.data(), pack.e8p);
        PCK(cudaMemcpy(d_e8p1_, aug.data(), aug.size(), cudaMemcpyHostToDevice));
    }
    PCK(cudaMalloc(&d_ids1_, sz_ids_));
    PCK(cudaMalloc(&d_lat1_, sz_lat_));
    PCK(cudaMalloc(&d_raw1_, sz_lat_));
    PCK(cudaMalloc(&xs1_.zp, (size_t)tmax * 768 * 4));
    PCK(cudaMalloc(&xs1_.zh, (size_t)tmax * 768 * 4));
    static const bool share_h = std::getenv("NCX_PEER_SHARE_H") && std::atoi(std::getenv("NCX_PEER_SHARE_H")) != 0;
    static const int htok_env = std::getenv("NCX_PEER_H_TOK") ? std::atoi(std::getenv("NCX_PEER_H_TOK")) : 0;
    const int hcap_tok = (share_h && htok_env > 0) ? std::min(cap, htok_env) : cap;
    PCK(cudaMalloc(&xs1_.h, (size_t)hcap_tok * 10 * 4096 * (share_h ? 2 : 4)));
    xs1_.hh = reinterpret_cast<__half*>(xs1_.h);
    xs1_.ah = share_h ? xs1_.hh : xs1_.hh + (size_t)cap * 10 * 4096;
    xs1_.a = nullptr;  // oldtc FP16 path uses the two half buffers for super-batch prefill
    PCK(cudaMalloc(&xs1_.y, sz_y_));
    (void)pool;
    PCK(cudaMalloc(&xs1_.aq, (size_t)tmax * 10 * 8192));
    PCK(cudaMalloc(&xs1_.as, (size_t)tmax * 10 * 32 * 4));
    // ---- primary ----
    PCK(cudaSetDevice(dev0));
    PCK(cudaStreamCreateWithFlags(&s0c_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_in_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_yp_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_merge_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_yp0_, sz_y_));
    if (!p2p_) {
        PCK(cudaHostAlloc((void**)&h_disp_, sz_ids_ + sz_lat_, cudaHostAllocPortable));
        PCK(cudaHostAlloc((void**)&h_ret_, sz_y_, cudaHostAllocPortable));
    }
    // direct-mode mailbox (pinned, mapped, visible to both cards) and the per-card call counters
    direct_ = !pool;  // pool classification synchronizes the host, so never poll a mailbox
    if (const char* v = std::getenv("NCX_PEER_DIRECT")) if (!std::atoi(v)) direct_ = false;
    if (tmax < kDirectMaxT) direct_ = false;
    timing_ = std::getenv("NCX_PEER_TIME") != nullptr;
    if (direct_) {
        PCK(cudaHostAlloc(&mb_, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(mb_, 0, sizeof(Mailbox));
        PCK(cudaMalloc(&d_c0_, 4));
        PCK(cudaMemset(d_c0_, 0, 4));
        PCK(cudaSetDevice(dev1));
        PCK(cudaMalloc(&d_c1_, 4));
        PCK(cudaMemset(d_c1_, 0, 4));
        PCK(cudaSetDevice(dev0));
    }
    inited_ = true;
    return true;
}

void PeerExperts::begin_token(int T, float clamp) {
    if (!use_direct(T)) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    Mailbox* mb1 = nullptr;
    PCK_FATAL(cudaHostGetDevicePointer((void**)&mb1, mb_, 0));
    cudaGraphExec_t ge = (cudaGraphExec_t)gexec1_[T];
    if (!ge) {
        cudaGraph_t gr = nullptr;
        PCK_FATAL(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal));
        for (int slot = 0; slot < n_moe_; ++slot) {
            k_pm_recv<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_ids1_, (uint16_t*)d_lat1_, T);
            launch_expert_prep(d_lat1_, T, xs1_, s1_);
            { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
              set_expert_rows(T);
              launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
              g_probe = pr_; }
            k_pm_store<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_tab1_ + (size_t)slot * n_exp_, d_ids1_, xs1_.y, T);
        }
        PCK_FATAL(cudaStreamEndCapture(s1_, &gr));
        PCK_FATAL(cudaGraphInstantiate(&ge, gr, 0));
        PCK_FATAL(cudaGraphDestroy(gr));
        gexec1_[T] = (void*)ge;
    }
    PCK_FATAL(cudaGraphLaunch(ge, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

size_t PeerExperts::peer_free_bytes() const {
    size_t fb = 0, tb = 0;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(dev1_);
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(cur);
    return fb;
}

bool PeerExperts::load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err) {
    if (!upload(pack, plan, 0, err)) return false;
    d_tab0_out = d_tab0_;
    return true;
}

bool PeerExperts::load_peer_only(const Pack& pack, const PeerPlan& plan, std::string& err) {
    return upload(pack, plan, 1, err);
}

bool PeerExperts::upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err) {
    const size_t total = pack.experts.size();
    // MXFP4 slabs are the untouched native checkpoint experts: the pack sets flags=3 on every slab but only the S*_K / S2_E8P
    // sides are rotated (same fix as Engine::setup_experts)
    auto fix_flags = [&](const Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    std::vector<int64_t> loff(total, -1);
    uint64_t bytes[2] = {0, 0};
    for (size_t g = 0; g < total; ++g) {
        const int r = plan.owner[g];
        if (r < first_rank) continue;
        loff[g] = (int64_t)bytes[r];
        bytes[r] += (pack.experts[g].bytes + 255u) & ~255u;  // 256-byte aligned slabs
    }
    shard_bytes_[0] = bytes[0];
    shard_bytes_[1] = bytes[1];
    uint8_t* d_sec[2] = {nullptr, nullptr};
    for (int r = first_rank; r < 2; ++r) {
        PCK(cudaSetDevice(r == 0 ? dev0_ : dev1_));
        PCK(cudaMalloc(&d_sec[r], std::max<uint64_t>(bytes[r], 256)));
    }
    d_sec0_ = d_sec[0];
    d_sec1_ = d_sec[1];
    // upload: blocks of ~64 MiB of local bytes per card, read with pread into pinned buffers by 4 threads per card
    struct Blk { int r; size_t first, last; uint64_t lo, hi; };
    std::vector<Blk> blks;
    for (int r = first_rank; r < 2; ++r) {
        size_t first = 0;
        bool open = false;
        uint64_t lo = 0;
        for (size_t g = 0; g < total; ++g) {
            if (plan.owner[g] != r) continue;
            if (!open) { first = g; lo = (uint64_t)loff[g]; open = true; }
            const uint64_t end = (uint64_t)loff[g] + pack.experts[g].bytes;
            if (end - lo >= (64ull << 20)) { blks.push_back({r, first, g, lo, end}); open = false; }
        }
        if (open) {
            size_t lastg = first;
            for (size_t g = first; g < total; ++g) if (plan.owner[g] == r) lastg = g;
            blks.push_back({r, first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
        }
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> th;
    const int NT = 6;
    for (int t = 0; t < NT; ++t)
        th.emplace_back([&, t]() {
            (void)t;
            uint8_t* hb[2] = {nullptr, nullptr};
            cudaStream_t s[2] = {nullptr, nullptr};
            const size_t HB = 192ull << 20;
            for (int r = first_rank; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                if (cudaMallocHost(&hb[r], HB) != cudaSuccess) { failed = true; return; }
                cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking);
            }
            while (!failed) {
                const size_t i = next.fetch_add(1);
                if (i >= blks.size()) break;
                const Blk& b = blks[i];
                if (b.hi - b.lo > HB) { failed = true; break; }
                for (size_t g = b.first; g <= b.last; ++g) {
                    if (plan.owner[g] != b.r) continue;
                    if (!pack.pread_expert(pack.experts[g], hb[b.r] + ((uint64_t)loff[g] - b.lo))) { failed = true; break; }
                }
                if (failed) break;
                cudaSetDevice(b.r == 0 ? dev0_ : dev1_);
                cudaMemcpyAsync(d_sec[b.r] + b.lo, hb[b.r], b.hi - b.lo, cudaMemcpyHostToDevice, s[b.r]);
                cudaStreamSynchronize(s[b.r]);
            }
            for (int r = first_rank; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                cudaStreamDestroy(s[r]);
                cudaFreeHost(hb[r]);
            }
        });
    for (auto& x : th) x.join();
    if (failed) { err = "peer: expert upload failed"; return false; }
    // descriptor tables (index = moe_slot * n_exp + e; nullptr base = owned by the other card)
    std::vector<ExpDesc> tab[2];
    if (!first_rank) tab[0].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    tab[1].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total; ++g) {
        const Expert& x = pack.experts[g];
        const int r = plan.owner[g];
        if (r < first_rank) continue;
        ExpDesc d;
        d.base = d_sec[r] + loff[g];
        d.w2off = x.w2off;
        d.c1 = x.c1;
        d.c2 = x.c2;
        d.flags = fix_flags(x);
        tab[r][g] = d;
    }
    PCK(cudaSetDevice(dev0_));
    if (!first_rank) {
        PCK(cudaMalloc(&d_tab0_, total * sizeof(ExpDesc)));
        PCK(cudaMemcpy(d_tab0_, tab[0].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    }
    PCK(cudaMalloc(&d_own1_, total));
    PCK(cudaMemcpy(d_own1_, plan.owner.data(), total, cudaMemcpyHostToDevice));
    own1_host_.assign(plan.owner.begin(), plan.owner.end());
    total_experts_ = (int)total;
    PCK(cudaSetDevice(dev1_));
    PCK(cudaMalloc(&d_tab1_, total * sizeof(ExpDesc)));
    PCK(cudaMemcpy(d_tab1_, tab[1].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    tab1_host_ = tab[1];
    PCK(cudaSetDevice(dev0_));
    return true;
}

static size_t g_d_stgbuf1_cap = 0;

void PeerExperts::disable_prefill_stage() {
    if (inited_) {
        cudaSetDevice(dev1_);
        if (s1c_) cudaStreamSynchronize(s1c_);
        if (s1c2_) cudaStreamSynchronize(s1c2_);
        if (s1o_) cudaStreamSynchronize(s1o_);
        if (s1_) cudaStreamSynchronize(s1_);
        if (xs1_.h) {
            static const bool share_h = std::getenv("NCX_PEER_SHARE_H") && std::atoi(std::getenv("NCX_PEER_SHARE_H")) != 0;
            xs1_.hh = reinterpret_cast<__half*>(xs1_.h);
            xs1_.ah = share_h ? xs1_.hh : xs1_.hh + (size_t)cap_tmax_ * 10 * 4096;
            xs1_.scratch_id = 0;
            xs1_stg_ = ExpertScratch{};
        }
    }
    // Keep the small bookkeeping objects (tables, row masks, events) across prefills.
    // They total only a few MiB and rebuilding hundreds of events + tables every request
    // costs several ms on the admission path. The 0.75 GiB staging arena itself is still
    // released so decode has GPU1 headroom.
    static const bool keep_stage = std::getenv("NCX_PEER_KEEP_STAGE") && std::atoi(std::getenv("NCX_PEER_KEEP_STAGE")) != 0;
    if (d_stgbuf1_ && !keep_stage) {
        cudaSetDevice(dev1_);
        cudaFree(d_stgbuf1_);
        d_stgbuf1_ = nullptr;
        g_d_stgbuf1_cap = 0;
    }
    if (inited_) cudaSetDevice(dev0_);
    stg_group_bytes_ = 0; stg_nbuf_ = 0; stg_ngroups_ = 0;
    stg_bytes_.clear(); stg_off_.clear(); stg_dep_.clear(); stg_g0_skip_.clear();
    stg_active_ = false; pending_ny_ = 0;
}

bool PeerExperts::alloc_prefill_stage(const std::vector<size_t>& group_bytes, std::string& err) {
    if (!inited_ || !p2p_) { err = "peer staging needs initialized P2P peer"; return false; }
    if (group_bytes.empty()) { err = "invalid prefill staging geometry"; return false; }
    disable_prefill_stage();
    const int ngroups = (int)group_bytes.size();
    stg_ngroups_ = ngroups;
    stg_bytes_.resize((size_t)ngroups);
    size_t max_gb = 0;
    for (int i = 0; i < ngroups; ++i) {
        stg_bytes_[(size_t)i] = (group_bytes[(size_t)i] + 255) & ~(size_t)255;
        max_gb = std::max(max_gb, stg_bytes_[(size_t)i]);
    }
    stg_group_bytes_ = max_gb;
    PCK(cudaSetDevice(dev1_));
    // Allocate the small bookkeeping objects first, then give the staging arena all remaining VRAM
    // (minus a small safety margin). Groups are byte-packed into this arena rather than rounded to max_gb.
    bool ok = true;
    if (!d_wts1_ && cudaMalloc(&d_wts1_, (size_t)cap_tmax_ * 10 * 4) != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
    if (ok && !s1c_ && cudaStreamCreateWithFlags(&s1c_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    if ((int)stg_ev_copy_.size() < ngroups) stg_ev_copy_.resize((size_t)ngroups, nullptr);
    if ((int)stg_ev_copy2_.size() < ngroups) stg_ev_copy2_.resize((size_t)ngroups, nullptr);
    if ((int)stg_ev_done_.size() < ngroups) stg_ev_done_.resize((size_t)ngroups, nullptr);
    for (int i = 0; ok && i < ngroups; ++i) {
        if (!stg_ev_copy_[(size_t)i] && cudaEventCreateWithFlags(&stg_ev_copy_[(size_t)i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!stg_ev_copy2_[(size_t)i] && cudaEventCreateWithFlags(&stg_ev_copy2_[(size_t)i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!stg_ev_done_[(size_t)i] && cudaEventCreateWithFlags(&stg_ev_done_[(size_t)i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    for (int hb = 0; ok && hb < 4; ++hb) {
        if (!stg_ev_host_[hb] && cudaEventCreateWithFlags(&stg_ev_host_[hb], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (ok) {
        const size_t stb = (size_t)ngroups * n_exp_ * sizeof(ExpDesc);
        if (!d_stgtab1_ || stgtab1_cap_ < stb) {
            if (d_stgtab1_) { cudaFree(d_stgtab1_); d_stgtab1_ = nullptr; stgtab1_cap_ = 0; }
            cudaError_t me = cudaMalloc(&d_stgtab1_, stb);
            if (me != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
            else stgtab1_cap_ = stb;
        }
    }
    const bool use_y0copy = std::getenv("NCX_PEER_Y0COPY") && std::atoi(std::getenv("NCX_PEER_Y0COPY")) != 0;
    if (ok && use_y0copy) {
        cudaError_t me = cudaMalloc(&d_y0copy1_, (size_t)cap_tmax_ * 10 * 768 * 4);
        if (me != cudaSuccess) { (void)cudaGetLastError(); ok = false; }
    }
    size_t fb = 0, tb = 0;
    PCK(cudaMemGetInfo(&fb, &tb));
    const size_t margin = (size_t)8 << 20;
    static const bool keep_stage = std::getenv("NCX_PEER_KEEP_STAGE") && std::atoi(std::getenv("NCX_PEER_KEEP_STAGE")) != 0;
    const bool reuse_stage = keep_stage && d_stgbuf1_ && g_d_stgbuf1_cap >= max_gb;
    size_t cap = reuse_stage ? g_d_stgbuf1_cap : (fb > margin ? ((fb - margin) & ~(size_t)255) : 0);
    static const bool zc_ring = std::getenv("NCX_PEER_ZC") && std::atoi(std::getenv("NCX_PEER_ZC")) != 0;
    if (zc_ring && !reuse_stage) cap = std::min(cap, max_gb);
    if (cap < max_gb) {
        err = "GPU" + std::to_string(dev1_) + " prefill staging arena too small (need " + std::to_string((unsigned long long)max_gb) +
              " B, free " + std::to_string((unsigned long long)fb) + " B)";
        disable_prefill_stage();
        PCK(cudaSetDevice(dev0_));
        return false;
    }
    if (!reuse_stage) {
        if (d_stgbuf1_) { cudaSetDevice(dev1_); cudaFree(d_stgbuf1_); d_stgbuf1_ = nullptr; g_d_stgbuf1_cap = 0; cudaSetDevice(dev0_); }
        cudaError_t ce = cudaMalloc(&d_stgbuf1_, cap);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            err = "GPU" + std::to_string(dev1_) + " prefill staging arena cudaMalloc(" + std::to_string((unsigned long long)cap) +
                  " B, free " + std::to_string((unsigned long long)fb) + " B) failed";
            disable_prefill_stage();
            PCK(cudaSetDevice(dev0_));
            return false;
        }
        g_d_stgbuf1_cap = cap;
    }
    // Byte-packed circular placements. A wrapped group waits for every earlier range it overlaps;
    // because staged compute is enqueued in increasing gi order, waiting for the highest such gi suffices.
    stg_off_.assign((size_t)ngroups, 0);
    stg_dep_.assign((size_t)ngroups, -1);
    size_t off = 0;
    for (int i = 0; i < ngroups; ++i) {
        const size_t gb = stg_bytes_[(size_t)i];
        if (off + gb > cap) off = 0;
        stg_off_[(size_t)i] = off;
        int dep = -1;
        for (int j = i - 1; j >= 0; --j) {
            const size_t sj = stg_off_[(size_t)j], ej = sj + stg_bytes_[(size_t)j];
            if (sj < off + gb && off < ej) { dep = j; break; }
        }
        stg_dep_[(size_t)i] = dep;
        off += gb;
    }
    int initial_prefetch = 0, max_live_groups = 0;
    {
        std::vector<uint8_t> live((size_t)ngroups, 0);
        for (int i = 0; i < ngroups; ++i) {
            if (stg_dep_[(size_t)i] < 0) ++initial_prefetch; else break;
        }
        int cur = 0;
        for (int i = 0; i < ngroups; ++i) {
            if (stg_dep_[(size_t)i] >= 0) cur = std::min(cur + 1, i - stg_dep_[(size_t)i]);
            else ++cur;
            max_live_groups = std::max(max_live_groups, cur);
        }
    }
    stg_nbuf_ = std::max(1, max_live_groups);
    std::fprintf(stderr, "[peer-stage] GPU%d staging arena: %.2f GiB, %d groups packed (max %.1f MiB), %d initial prefetch, depth ~%d groups (free before alloc %.2f GiB)\n",
                 dev1_, (double)cap / 1073741824.0, ngroups, max_gb / 1048576.0, initial_prefetch, stg_nbuf_, fb / 1073741824.0);
    if (ok) {
        if (cudaSetDevice(dev0_) != cudaSuccess || cudaEventCreateWithFlags(&ev_g0_, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok && use_y0copy && cudaEventCreateWithFlags(&ev_y0copy_, cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!ok) {
        err = "GPU" + std::to_string(dev1_) + " prefill staging setup failed";
        disable_prefill_stage();
        return false;
    }
    PCK(cudaSetDevice(dev0_));
    return true;
}

bool PeerExperts::upload_prefill_stage_table(const std::vector<ExpDesc>& table, const std::vector<uint8_t>& stage_mask, std::string& err) {
    if (!d_stgbuf1_ || !d_stgtab1_ || stg_ngroups_ <= 0) { err = "prefill staging not allocated"; return false; }
    if ((int)table.size() != stg_ngroups_ * n_exp_) { err = "prefill staging table size mismatch"; return false; }
    if ((int)stage_mask.size() != total_experts_) { err = "prefill staging mask size mismatch"; return false; }
    stg_g0_skip_.assign((size_t)stg_ngroups_, 0);
    int n_g0_groups = 0;
    for (int gi = 0; gi < stg_ngroups_; ++gi) {
        bool any = false;
        for (int e = 0; e < n_exp_; ++e) if (table[(size_t)gi * n_exp_ + (size_t)e].base != nullptr) { any = true; break; }
        if (!any) { stg_g0_skip_[(size_t)gi] = 1; ++n_g0_groups; }
    }
    const int lf_mode_up = std::getenv("NCX_PEER_LAYER_FUSE") ? std::atoi(std::getenv("NCX_PEER_LAYER_FUSE")) : 0;
    if (lf_mode_up != 3) {
        PCK(cudaSetDevice(dev1_));
        PCK(cudaMemcpy(d_stgtab1_, table.data(), table.size() * sizeof(ExpDesc), cudaMemcpyHostToDevice));
        PCK(cudaSetDevice(dev0_));
    }
    static thread_local std::vector<uint8_t> rowmask;
    rowmask.assign((size_t)total_experts_, 0);
    int n_stage = 0, n_both = 0;
    for (int g = 0; g < total_experts_; ++g) {
        const bool own = g < (int)own1_host_.size() && own1_host_[(size_t)g] != 0;
        const bool stg = stage_mask[(size_t)g] != 0;
        if (stg) ++n_stage;
        if (own && stg) ++n_both;
        rowmask[(size_t)g] = (own || stg) ? 1 : 0;
    }
    if ((size_t)total_experts_ > rowmask_bytes_) {
        if (d_rowmask0_) { cudaFree(d_rowmask0_); d_rowmask0_ = nullptr; rowmask_bytes_ = 0; }
        PCK(cudaMalloc(&d_rowmask0_, (size_t)total_experts_));
        rowmask_bytes_ = (size_t)total_experts_;
    }
    PCK(cudaMemcpy(d_rowmask0_, rowmask.data(), rowmask.size(), cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev1_));
    if (!d_rowmask1_ || rowmask1_cap_ < rowmask.size()) {
        if (d_rowmask1_) { cudaFree(d_rowmask1_); d_rowmask1_ = nullptr; rowmask1_cap_ = 0; }
        PCK(cudaMalloc(&d_rowmask1_, rowmask.size()));
        rowmask1_cap_ = rowmask.size();
    }
    PCK(cudaMemcpy(d_rowmask1_, rowmask.data(), rowmask.size(), cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    if (!xs1_.h) { err = "peer staging missing expert scratch"; return false; }
    static const bool share_h = std::getenv("NCX_PEER_SHARE_H") && std::atoi(std::getenv("NCX_PEER_SHARE_H")) != 0;
    __half* base_h = reinterpret_cast<__half*>(xs1_.h);
    const size_t half_elems = (size_t)cap_tmax_ * 10 * 4096;
    xs1_.hh = base_h;
    xs1_.ah = base_h;                    // in-place activation for the own-experts stream
    xs1_.scratch_id = 0;
    xs1_stg_ = xs1_;
    xs1_stg_.hh = share_h ? base_h : (base_h + half_elems);   // share one half buffer when own/staged are serialized
    xs1_stg_.ah = xs1_stg_.hh;
    xs1_stg_.scratch_id = 1;
    stg_active_ = true;
    std::fprintf(stderr, "[peer-stage] GPU%d staging ready: %d groups (%d GPU0 zero-copy), %d buffers x %.1f MiB, %d staged experts (%d overlap own)\n",
                 dev1_, stg_ngroups_, n_g0_groups, stg_nbuf_, stg_group_bytes_ / 1048576.0, n_stage, n_both);
    return true;
}

bool PeerExperts::upload_prefill_layer_table(const std::vector<ExpDesc>& table, const std::vector<int>& group_slot, std::string& err) {
    if (!d_stgbuf1_ || !d_stgtab1_ || stg_ngroups_ <= 0) { err = "prefill staging not allocated"; return false; }
    if ((int)table.size() != stg_ngroups_ * n_exp_) { err = "prefill layer table size mismatch"; return false; }
    if ((int)group_slot.size() != stg_ngroups_) { err = "prefill layer slot size mismatch"; return false; }
    int nmoe = 0;
    for (int x : group_slot) if (x >= 0 && x + 1 > nmoe) nmoe = x + 1;
    if (nmoe <= 0) { err = "prefill layer table empty"; return false; }
    const int lf_mode = std::getenv("NCX_PEER_LAYER_FUSE") ? std::atoi(std::getenv("NCX_PEER_LAYER_FUSE")) : 1;
    const int rows_per = lf_mode == 2 ? 2 : 1;
    static thread_local std::vector<ExpDesc> htab;
    htab.assign((size_t)rows_per * nmoe * n_exp_, ExpDesc{nullptr, 0, 0, 0, 0});
    if (lf_mode == 3) {
        if ((int)tab1_host_.size() < nmoe * n_exp_) { err = "resident peer table missing for layer fuse mode 3"; return false; }
        for (int s = 0; s < nmoe; ++s)
            for (int e = 0; e < n_exp_; ++e)
                htab[(size_t)s * n_exp_ + (size_t)e] = tab1_host_[(size_t)s * n_exp_ + (size_t)e];
    }
    std::vector<int> layer_cnt((size_t)nmoe, 0), layer_seen((size_t)nmoe, 0);
    if (lf_mode == 2) {
        for (int gi = 0; gi < stg_ngroups_; ++gi) {
            if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) continue;
            const int slot = group_slot[(size_t)gi];
            if (slot >= 0) layer_cnt[(size_t)slot] += 1;
        }
    }
    for (int gi = 0; gi < stg_ngroups_; ++gi) {
        if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) continue;
        const int slot = group_slot[(size_t)gi];
        if (slot < 0) continue;
        int half = 0;
        if (lf_mode == 2) {
            const int n = layer_cnt[(size_t)slot];
            const int k = layer_seen[(size_t)slot]++;
            half = (k < (n + 1) / 2) ? 0 : 1;
        }
        const size_t row = (size_t)(half * nmoe + slot);
        for (int e = 0; e < n_exp_; ++e) {
            const ExpDesc& d = table[(size_t)gi * n_exp_ + (size_t)e];
            if (d.base) htab[row * n_exp_ + (size_t)e] = d;
        }
    }
    PCK(cudaSetDevice(dev1_));
    const size_t ltb = htab.size() * sizeof(ExpDesc);
    if (!d_layertab1_ || layertab1_cap_ < ltb) {
        if (d_layertab1_) { cudaFree(d_layertab1_); d_layertab1_ = nullptr; layertab1_cap_ = 0; }
        PCK(cudaMalloc(&d_layertab1_, ltb));
        layertab1_cap_ = ltb;
    }
    PCK(cudaMemcpy(d_layertab1_, htab.data(), ltb, cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    return true;
}

void PeerExperts::prefill_stage_skip(int gi) {
    if (!stg_active_ || gi < 0 || gi >= stg_ngroups_) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    const int dep = stg_dep_[(size_t)gi];
    if (dep >= 0) PCK_FATAL(cudaStreamWaitEvent(s1c_, stg_ev_done_[(size_t)dep], 0));
    PCK_FATAL(cudaEventRecord(stg_ev_copy_[(size_t)gi], s1c_));
    PCK_FATAL(cudaEventRecord(stg_ev_done_[(size_t)gi], s1c_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::prefill_stage_copy(int gi, int count, const uint8_t* const* srcs, const uint32_t* bytes) {
    if (!stg_active_ || gi < 0 || gi >= stg_ngroups_ || count <= 0) return;
    if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) { prefill_stage_skip(gi); return; }
    static const bool zc_copy = std::getenv("NCX_PEER_ZC") && std::atoi(std::getenv("NCX_PEER_ZC")) != 0;
    if (zc_copy) {
        PCK_FATAL(cudaSetDevice(dev1_));
        PCK_FATAL(cudaEventRecord(stg_ev_copy_[(size_t)gi], s1c_));
        PCK_FATAL(cudaSetDevice(dev0_));
        return;
    }
    PCK_FATAL(cudaSetDevice(dev1_));
    const int dep = stg_dep_[(size_t)gi];
    static const bool copy2 = std::getenv("NCX_PEER_COPY2") && std::atoi(std::getenv("NCX_PEER_COPY2")) != 0;
    if (dep >= 0) {
        PCK_FATAL(cudaStreamWaitEvent(s1c_, stg_ev_done_[(size_t)dep], 0));
        if (copy2) PCK_FATAL(cudaStreamWaitEvent(s1c2_, stg_ev_done_[(size_t)dep], 0));
    }
    uint8_t* buf = d_stgbuf1_ + stg_off_[(size_t)gi];
    const size_t group_limit = stg_bytes_[(size_t)gi];
    size_t off = 0;
    static long stg_copy_calls = 0, stg_copy_groups = 0;
    static double stg_copy_bytes = 0.0;
    ++stg_copy_groups;
    for (int j = 0; j < count; ) {
        const size_t ab0 = ((size_t)bytes[j] + 255) & ~(size_t)255;
        if (off + ab0 > group_limit) PCK_FATAL(cudaErrorInvalidValue);
        const uint8_t* src0 = srcs[j];
        size_t span = ab0;
        int j1 = j + 1;
        while (j1 < count) {
            const size_t ab = ((size_t)bytes[j1] + 255) & ~(size_t)255;
            if (srcs[j1] != src0 + span || off + span + ab > group_limit) break;
            span += ab;
            ++j1;
        }
        cudaStream_t cs = (copy2 && (stg_copy_calls & 1)) ? s1c2_ : s1c_;
        PCK_FATAL(cudaMemcpyAsync(buf + off, src0, span, cudaMemcpyHostToDevice, cs));
        ++stg_copy_calls;
        stg_copy_bytes += (double)span;
        off += span;
        j = j1;
    }
    if (gi + 1 == stg_ngroups_) {
        std::fprintf(stderr, "[peer-stage-copy] %ld groups, %ld cudaMemcpyAsync calls, %.0f bytes (%.2f avg MiB/call)%s\n",
                     stg_copy_groups, stg_copy_calls, stg_copy_bytes,
                     stg_copy_calls ? stg_copy_bytes / (double)stg_copy_calls / 1048576.0 : 0.0,
                     copy2 ? " [2 streams]" : "");
        stg_copy_calls = 0; stg_copy_groups = 0; stg_copy_bytes = 0.0;
    }
    if (copy2) {
        PCK_FATAL(cudaEventRecord(stg_ev_copy2_[(size_t)gi], s1c2_));
        PCK_FATAL(cudaStreamWaitEvent(s1c_, stg_ev_copy2_[(size_t)gi], 0));
    }
    PCK_FATAL(cudaEventRecord(stg_ev_copy_[(size_t)gi], s1c_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::prefill_stage_copy_packed(int gi, const void* hostbuf, uint32_t bytes, int hb) {
    if (!stg_active_ || gi < 0 || gi >= stg_ngroups_ || !hostbuf || bytes == 0 || hb < 0 || hb > 3) return;
    if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) { prefill_stage_skip(gi); return; }
    PCK_FATAL(cudaSetDevice(dev1_));
    const int dep = stg_dep_[(size_t)gi];
    if (dep >= 0) PCK_FATAL(cudaStreamWaitEvent(s1c_, stg_ev_done_[(size_t)dep], 0));
    if ((size_t)bytes > stg_bytes_[(size_t)gi]) PCK_FATAL(cudaErrorInvalidValue);
    uint8_t* buf = d_stgbuf1_ + stg_off_[(size_t)gi];
    PCK_FATAL(cudaMemcpyAsync(buf, hostbuf, bytes, cudaMemcpyHostToDevice, s1c_));
    PCK_FATAL(cudaEventRecord(stg_ev_host_[hb], s1c_));
    PCK_FATAL(cudaEventRecord(stg_ev_copy_[(size_t)gi], s1c_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::stage_pack_sync(int hb) {
    if (hb < 0 || hb > 3 || !stg_ev_host_[hb]) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaEventSynchronize(stg_ev_host_[hb]));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::prefill_stage_compute(int gi, int T, float clamp) {
    if (!stg_active_ || gi < 0 || gi >= stg_ngroups_) return;
    if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, stg_ev_copy_[(size_t)gi], 0));
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      launch_peer_pairs_chunked(d_stgtab1_ + (size_t)gi * n_exp_, d_ids1_, T, clamp, d_e8p1_, xs1_stg_, s1_);
      g_probe = pr_; }
    PCK_FATAL(cudaEventRecord(stg_ev_done_[(size_t)gi], s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::prefill_stage_compute_layer(int moe_slot, int g0, int gn, int T, float clamp) {
    if (!stg_active_ || !d_layertab1_ || g0 < 0 || gn <= 0) return;
    const int lf_mode = std::getenv("NCX_PEER_LAYER_FUSE") ? std::atoi(std::getenv("NCX_PEER_LAYER_FUSE")) : 1;
    PCK_FATAL(cudaSetDevice(dev1_));
    std::vector<int> act;
    act.reserve((size_t)gn);
    for (int gi = g0; gi < g0 + gn && gi < stg_ngroups_; ++gi) {
        if (gi < (int)stg_g0_skip_.size() && stg_g0_skip_[(size_t)gi]) continue;
        act.push_back(gi);
    }
    auto run_part = [&](int lo, int hi, int row) {
        if (lo >= hi && lf_mode != 3) return;
        for (int k = lo; k < hi; ++k) PCK_FATAL(cudaStreamWaitEvent(s1_, stg_ev_copy_[(size_t)act[(size_t)k]], 0));
        { auto pr_ = g_probe; g_probe = nullptr;
          set_expert_rows(T);
          launch_peer_pairs_chunked(d_layertab1_ + (size_t)row * n_exp_, d_ids1_, T, clamp, d_e8p1_, xs1_stg_, s1_);
          g_probe = pr_; }
        for (int k = lo; k < hi; ++k) PCK_FATAL(cudaEventRecord(stg_ev_done_[(size_t)act[(size_t)k]], s1_));
    };
    const int nact = (int)act.size();
    if (lf_mode == 2 && nact > 1) {
        const int mid = (nact + 1) / 2;
        run_part(0, mid, moe_slot);
        run_part(mid, nact, n_moe_ + moe_slot);
    } else {
        run_part(0, nact, moe_slot);
    }
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::dispatch(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                           const __half* d_zh0, const __half* d_zhraw0) {
    if (use_direct(T)) {
        dispatch_begin(slot, T, d_ids0, d_lat0, clamp, st0, d_zh0, d_zhraw0);
        return;
    }
    dispatch_begin(slot, T, d_ids0, d_lat0, clamp, st0, d_zh0, d_zhraw0);
    dispatch_end();
}

void PeerExperts::dispatch_begin(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                                 const __half* d_zh0, const __half* d_zhraw0) {
    if (use_direct(T)) {
        xs1_.zhl = nullptr;
        xs1_.zhraw = nullptr;
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_send<<<1, 256, 0, st0>>>(mb0, d_c0_, d_ids0, (const uint16_t*)d_lat0, T);
        if (timing_) { if (!tev_[0][slot]) { cudaEventCreate(&tev_[0][slot]); cudaEventCreate(&tev_[1][slot]); } cudaEventRecord(tev_[0][slot], st0); }
        pending_ny_ = 0;
        return;
    }
    dispatch_prepare(T, d_ids0, d_lat0, clamp, st0, d_zh0, d_zhraw0);
    dispatch_launch_peer(slot, T, clamp);
}

void PeerExperts::dispatch_prepare(int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                                   const __half* d_zh0, const __half* d_zhraw0) {
    (void)clamp;
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2, ny = (size_t)T * 10 * 768 * 4;
    // dev0: hand the inputs over
    if (!p2p_) {
        PCK_FATAL(cudaMemcpyAsync(h_disp_, d_ids0, nid, cudaMemcpyDeviceToHost, st0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_ + sz_ids_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_in_, st0));
    // dev1: wait, receive, prepare the latent; the expert kernels are launched separately
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_in_, 0));
    if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_merge_, 0));  // the landing buffers of the previous layer are consumed
    xs1_.zhl = nullptr;
    xs1_.zhraw = nullptr;
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_));
        PCK_FATAL(cudaMemcpyPeerAsync(d_lat1_, dev1_, d_lat0, dev0_, nlat, s1_));
        // d_zh0 aliases the transformed latent in d_lat0; the same bytes just landed in d_lat1_.
        if (d_zh0) xs1_.zhl = reinterpret_cast<const __half*>(d_lat1_);
        if (d_zhraw0 && d_raw1_) {
            PCK_FATAL(cudaMemcpyPeerAsync(d_raw1_, dev1_, d_zhraw0, dev0_, nlat, s1_));
            xs1_.zhraw = d_raw1_;
        }
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_ids1_, h_disp_, nid, cudaMemcpyHostToDevice, s1_));
        PCK_FATAL(cudaMemcpyAsync(d_lat1_, h_disp_ + sz_ids_, nlat, cudaMemcpyHostToDevice, s1_));
    }
    launch_expert_prep(d_lat1_, T, xs1_, s1_);
    if (stg_active_) {
        xs1_stg_.z = xs1_.z; xs1_stg_.zhl = xs1_.zhl; xs1_stg_.zhraw = xs1_.zhraw; xs1_stg_.y = xs1_.y;
        if (ev_prep_) PCK_FATAL(cudaEventRecord(ev_prep_, s1_));
    }
    pending_ny_ = ny;
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::dispatch_launch_peer(int slot, int T, float clamp) {
    PCK_FATAL(cudaSetDevice(dev1_));
    static const bool split_own = std::getenv("NCX_PEER_SPLIT") && std::atoi(std::getenv("NCX_PEER_SPLIT")) != 0;
    cudaStream_t ost = (split_own && stg_active_ && s1o_) ? s1o_ : s1_;
    if (ost == s1o_) PCK_FATAL(cudaStreamWaitEvent(s1o_, ev_prep_, 0));
    if (timing_) {
        if (!tev1_[0][slot]) { cudaEventCreate(&tev1_[0][slot]); cudaEventCreate(&tev1_[1][slot]); }
        cudaEventRecord(tev1_[0][slot], ost);
    }
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      launch_peer_pairs_chunked(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, T, clamp, d_e8p1_, xs1_, ost);
      g_probe = pr_; }
    if (timing_) cudaEventRecord(tev1_[1][slot], ost);
    if (ost == s1o_) PCK_FATAL(cudaEventRecord(ev_own_, s1o_));
    PCK_FATAL(cudaSetDevice(dev0_));
}

void PeerExperts::dispatch_end() {
    if (!pending_ny_) return;
    const size_t ny = pending_ny_;
    pending_ny_ = 0;
    PCK_FATAL(cudaSetDevice(dev1_));
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_, dev0_, xs1_.y, dev1_, ny, s1_));
    } else {
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_yp_, 0));  // h_ret_ of the previous layer has been uploaded
        PCK_FATAL(cudaMemcpyAsync(h_ret_, xs1_.y, ny, cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_out_, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    if (!p2p_) {  // dev0 copy stream: upload the rows as soon as the peer has sent them
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_merge_, 0));
        PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_out_, 0));
        PCK_FATAL(cudaMemcpyAsync(d_yp0_, h_ret_, ny, cudaMemcpyHostToDevice, s0c_));
        PCK_FATAL(cudaEventRecord(ev_yp_, s0c_));
    }
}

void PeerExperts::prefill_stage_gpu0_ready(cudaStream_t st0) {
    PCK_FATAL(cudaSetDevice(dev0_));
    PCK_FATAL(cudaEventRecord(ev_g0_, st0));
}

void PeerExperts::prefill_partial_gpu0(int T, const int32_t* d_ids0, const float* d_wts0, float* y0, cudaStream_t st0) {
    if (!stg_active_ || !d_rowmask0_ || !y0) return;
    PCK_FATAL(cudaSetDevice(dev0_));
    k_combine_partial_gpu0_v4<<<T, 192, 0, st0>>>(y0, d_ids0, d_wts0, d_rowmask0_, 10);
}

void PeerExperts::prefill_stage_y0copy(int T, const float* y0) {
    if (!stg_active_ || !d_y0copy1_ || !ev_y0copy_ || !y0) return;
    const size_t ny = (size_t)T * 10 * 768 * 4;
    if (ny > sz_y_) PCK_FATAL(cudaErrorInvalidValue);
    PCK_FATAL(cudaSetDevice(dev0_));
    PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_g0_, 0));
    PCK_FATAL(cudaMemcpyPeerAsync(d_y0copy1_, dev1_, y0, dev0_, ny, s0c_));
    PCK_FATAL(cudaEventRecord(ev_y0copy_, s0c_));
}

void PeerExperts::finish_staged(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0,
                                __nv_bfloat16* d_z_out, cudaStream_t st0) {
    (void)d_ids0;
    pending_ny_ = 0;
    const size_t wbytes = (size_t)T * 10 * 4;
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaMemcpyPeerAsync(d_wts1_, dev1_, d_wts0, dev0_, wbytes, s1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_g0_, 0));
    static const bool reverse_partial = std::getenv("NCX_PEER_REVERSE") && std::atoi(std::getenv("NCX_PEER_REVERSE")) != 0;
    if (reverse_partial) {
        static const bool reverse_half = std::getenv("NCX_PEER_REVERSE_HALF") && std::atoi(std::getenv("NCX_PEER_REVERSE_HALF")) != 0;
        static const bool comb2 = std::getenv("NCX_COMBINE_LOCAL2") && std::atoi(std::getenv("NCX_COMBINE_LOCAL2")) != 0;
        static const bool comb96 = std::getenv("NCX_COMBINE_LOCAL96") && std::atoi(std::getenv("NCX_COMBINE_LOCAL96")) != 0;
        if (reverse_half && comb96)
            k_combine_local_partial_gpu1_half96_v4<<<T, 96, 0, s1_>>>(xs1_.y, d_yp0_, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10);
        else if (reverse_half && comb2)
            k_combine_local_partial_gpu1_half2_v4<<<(T + 1) / 2, 384, 0, s1_>>>(xs1_.y, d_yp0_, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, T);
        else if (reverse_half)
            k_combine_local_partial_gpu1_half_v4<<<T, 192, 0, s1_>>>(xs1_.y, d_yp0_, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10);
        else
            k_combine_local_partial_gpu1_v4<<<T, 192, 0, s1_>>>(xs1_.y, d_yp0_, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10);
        PCK_FATAL(cudaEventRecord(ev_out_, s1_));
        PCK_FATAL(cudaSetDevice(dev0_));
        PCK_FATAL(cudaStreamWaitEvent(st0, ev_out_, 0));
        if (reverse_half)
            k_combine_final_reverse_half_v4<<<T, 192, 0, st0>>>(d_yp0_, 10, d_z_out);
        else
            k_combine_final_reverse_v4<<<T, 192, 0, st0>>>(d_yp0_, 10, d_z_out);
        return;
    }
    const bool use_y0copy = d_y0copy1_ && ev_y0copy_;
    if (use_y0copy) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_y0copy_, 0));
    static const bool split_fin = std::getenv("NCX_PEER_SPLIT") && std::atoi(std::getenv("NCX_PEER_SPLIT")) != 0;
    if (split_fin && s1o_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_own_, 0));
    __nv_bfloat16* z1 = reinterpret_cast<__nv_bfloat16*>(xs1_.hh);
    static const bool comb_v4 = std::getenv("NCX_COMBINE_V4") && std::atoi(std::getenv("NCX_COMBINE_V4")) != 0;
    static const bool direct_y1 = std::getenv("NCX_PEER_DIRECT_Y1") && std::atoi(std::getenv("NCX_PEER_DIRECT_Y1")) != 0;
    static const bool comb_cache = std::getenv("NCX_COMBINE_PEER_CACHE") && std::atoi(std::getenv("NCX_COMBINE_PEER_CACHE")) != 0;
    static const bool comb_partial = std::getenv("NCX_PEER_PARTIAL") && std::atoi(std::getenv("NCX_PEER_PARTIAL")) != 0;
    static const bool direct_out = std::getenv("NCX_PEER_DIRECT_OUT") && std::atoi(std::getenv("NCX_PEER_DIRECT_OUT")) != 0;
    if (comb_partial && direct_out) {
        k_combine_stage_v4_partial_out<<<T, 192, 0, s1_>>>(xs1_.y, xs0.y, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, reinterpret_cast<__nv_bfloat16*>(d_yp0_));
        PCK_FATAL(cudaEventRecord(ev_out_, s1_));
        PCK_FATAL(cudaSetDevice(dev0_));
        PCK_FATAL(cudaStreamWaitEvent(st0, ev_out_, 0));
        PCK_FATAL(cudaMemcpyAsync(d_z_out, reinterpret_cast<__nv_bfloat16*>(d_yp0_), (size_t)T * 768 * 2, cudaMemcpyDeviceToDevice, st0));
        return;
    }
    if (comb_partial)
        k_combine_stage_v4_partial<<<T, 192, 0, s1_>>>(xs1_.y, xs0.y, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, z1);
    else if (use_y0copy)
        k_combine_stage_v4_y0copy<<<T, 192, 0, s1_>>>(xs1_.y, d_y0copy1_, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, z1);
    else if (comb_cache)
        k_combine_stage_v4_cache<<<T, 192, 0, s1_>>>(xs1_.y, xs0.y, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, z1);
    else if (direct_y1)
        k_combine_stage_v4_local<<<T, 192, 0, s1_>>>(xs1_.y, d_wts1_, 10, z1);
    else if (comb_v4)
        k_combine_stage_v4<<<T, 192, 0, s1_>>>(xs1_.y, xs0.y, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, z1);
    else
        k_combine_stage<<<T, 256, 0, s1_>>>(xs1_.y, xs0.y, d_ids1_, d_wts1_, d_rowmask1_ + (size_t)slot * n_exp_, 10, z1);
    // land in the plain GPU0 allocation (d_yp0_) so VMM pool memory is never touched by peer traffic
    PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_, dev0_, z1, dev1_, (size_t)T * 768 * 2, s1_));
    PCK_FATAL(cudaEventRecord(ev_out_, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    PCK_FATAL(cudaStreamWaitEvent(st0, ev_out_, 0));
    PCK_FATAL(cudaMemcpyAsync(d_z_out, reinterpret_cast<__nv_bfloat16*>(d_yp0_), (size_t)T * 768 * 2, cudaMemcpyDeviceToDevice, st0));
}

void PeerExperts::run_local(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                            ExpertScratch& xs0, cudaStream_t st0) {
    launch_expert_prep(d_lat0, T, xs0, st0);
    set_expert_rows(T);
    launch_expert_pairs(d_tab0_ + (size_t)slot * n_exp_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
}

void PeerExperts::finish(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                         cudaStream_t st0) {
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_combine<<<T, 256, 0, st0>>>(mb0, d_c0_, xs0.y, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
        k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
        if (timing_ && tev_[1][slot]) cudaEventRecord(tev_[1][slot], st0);
        return;
    }
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_ : ev_yp_, 0));
    const uint8_t* own = (stg_active_ && T > kDirectMaxT && d_rowmask0_) ? d_rowmask0_ : d_own1_;
    k_combine_peer<<<T, 256, 0, st0>>>(xs0.y, d_yp0_, d_ids0, d_wts0, own + (size_t)slot * n_exp_, 10, d_z_out);
    if (timing_) { if (!tev_[1][slot]) cudaEventCreate(&tev_[1][slot]); cudaEventRecord(tev_[1][slot], st0); }
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

}  // namespace ncx
