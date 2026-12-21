#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "strata/kernels/hp_control.hpp"

namespace strata::muse_glimmer {
namespace {
struct JuliettaRoute {
    int id[3];
    float coefficient[3];
};

__device__ float jt_reduce(float value) {
    __shared__ float lanes[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if (!lane) lanes[warp] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? lanes[lane] : 0.f;
    if (!warp)
        for (int offset = 4; offset; offset /= 2)
            value += __shfl_down_sync(0xffffffff, value, offset);
    __syncthreads();
    return value;
}

__global__ void jt_route(const float* h, const float* router, JuliettaRoute* route, bool mix) {
    float score[4];
    for (int e = 0; e < 4; ++e) {
        float value = 0;
        for (int i = threadIdx.x; i < 6656; i += 256) value += h[i] * router[e*6656+i];
        score[e] = jt_reduce(value);
    }
    if (threadIdx.x) return;
    // Mix the four router logits before top-3 selection. Muse has one residual
    // stream, so the shared doubly stochastic map is applied to scores only.
    if (mix) kernels::hp_mix_four_guarded(score);
    int order[] = {0, 1, 2, 3};
    for (int i = 1; i < 4; ++i) {
        int j = i;
        while (j && score[order[j-1]] < score[i]) {
            order[j] = order[j-1];
            --j;
        }
        order[j] = i;
    }
    float sum = 0;
    for (int k = 0; k < 3; ++k) {
        route->id[k] = order[k];
        route->coefficient[k] = expf(score[order[k]] - score[order[0]]);
        sum += route->coefficient[k];
    }
    for (int k = 0; k < 3; ++k) route->coefficient[k] *= 3.f / sum;
}

// MGJQ8001 scores all four Q8 experts. Only the work assignment changes.
// Each lane sees exactly the same 8-byte parts as iq_mmvq<8>, including
// the final partial 256-value tile. We never round the 4992-wide row up.
__device__ __forceinline__ void jt_q8_rank_one(const float* h, const float* router, int* order, bool mix) {
    float score[4];
    for (int e = 0; e < 4; ++e) {
        float value = 0;
        for (int i = threadIdx.x; i < 6656; i += 256) value += h[i] * router[e * 6656 + i];
        score[e] = jt_reduce(value);
    }
    if (threadIdx.x) return;
    if (mix) kernels::hp_mix_four_guarded(score);
    for (int e = 0; e < 4; ++e) {
        int j = e;
        while (j && score[order[j - 1]] < score[e]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = e;
    }
}

__global__ void jt_q8_rank(const float* h, const float* router, int* order, bool mix) {
    jt_q8_rank_one(h, router, order, mix);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
__device__ __forceinline__ int jt_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(c));
    return result;
#else
    for (int j = 0; j < 4; ++j)
        c += static_cast<signed char>(a >> (8 * j)) * static_cast<signed char>(b >> (8 * j));
    return c;
#endif
}

// One CTA per hidden row. Four warps dispatch by rank and commit by
// expert ID. A block is 34 bytes, so a weight vector may be 2-byte aligned.
__device__ __forceinline__ void jt_q8_down_one(const uint16_t* __restrict__ weights,
                                             const uint32_t* __restrict__ x, const int* order,
                                             float* out, int blocks, int rows) {
    __shared__ float values[4];
    const int lane = threadIdx.x;
    const int e = order ? order[threadIdx.y] : int(threadIdx.y);
    const int row = blockIdx.x;
    const auto* w = weights + size_t(e * rows + row) * blocks * 17;
    const auto* v = x + size_t(e) * blocks * 9;
    float sum = 0.f;
    for (int k = lane; k < blocks * 4; k += 32) {
        const int b = k / 4, i = k % 4;
        const auto* q = w + b * 17 + 1 + i * 4;
        const auto* a = v + b * 9 + 1 + i * 2;
        const int p = jt_dp4a(int(q[0] | (uint32_t(q[1]) << 16)), int(a[0]), 0);
        const int dot = jt_dp4a(int(q[2] | (uint32_t(q[3]) << 16)), int(a[1]), p);
        const float dw = __half2float(__ushort_as_half(w[b * 17]));
        const float dx = __half2float(__ushort_as_half(uint16_t(v[b * 9])));
        sum += dw * dx * float(dot);
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (!lane) values[e] = sum;
    __syncthreads();
    if (!lane && !threadIdx.y) {
        double total = 0.;
#pragma unroll
        for (int i = 0; i < 4; ++i) total += 0.25 * double(values[i]);
        out[row] = float(total);
    }
}
__global__ void jt_q8_down(const uint16_t* __restrict__ weights,
                            const uint32_t* __restrict__ x, const int* order,
                            float* out, int blocks, int rows) {
    jt_q8_down_one(weights, x, order, out, blocks, rows);
}
#endif

__device__ float jt_q4(const unsigned char* block, int i) {
    const int group = i / 32;
    const unsigned char* scales = block + 4;
    const int sc = group < 4 ? scales[group] & 63 :
        (scales[group+4] & 15) | ((scales[group-4] >> 6) << 4);
    const int mn = group < 4 ? scales[group+4] & 63 :
        (scales[group+4] >> 4) | ((scales[group] >> 6) << 4);
    const int code = (block[16 + (group/2)*32 + i%32] >> ((group%2)*4)) & 15;
    const auto* factors = reinterpret_cast<const __half*>(block);
    return __half2float(factors[0])*sc*code - __half2float(factors[1])*mn;
}

// Only selected expert rows are read. Padded rows do not enter the dot products.
__global__ void jt_selected(const float* h, const JuliettaRoute* route, const unsigned char* gate,
                            const unsigned char* up, float* activated, bool padded) {
    const int k = blockIdx.x / 5120, i = blockIdx.x % 5120;
    const int e = route->id[k];
    if (e >= 2 && i >= 4864) return;
    const int row = e*5120 + i - (!padded && e == 3 ? 256 : 0);
    float g = 0, u = 0;
    for (int b = 0; b < 26; ++b) {
        const int base = (row*26 + b) * 144;
        const float x = h[b*256 + threadIdx.x];
        g += jt_q4(gate + base, threadIdx.x) * x;
        u += jt_q4(up + base, threadIdx.x) * x;
    }
    g = jt_reduce(g);
    u = jt_reduce(u);
    if (!threadIdx.x) activated[blockIdx.x] = (g / (1.f + expf(-g))) * u * route->coefficient[k];
}

__global__ void jt_output(const float* activated, const JuliettaRoute* route, const float* down, float* fd) {
    float value = 0;
    for (int k = 0; k < 3; ++k) {
        const int e = route->id[k];
        const int base = blockIdx.x*19968 + e*5120 - (e == 3 ? 256 : 0);
        for (int i = threadIdx.x; i < (e < 2 ? 5120 : 4864); i += 256)
            value += down[base+i] * activated[k*5120+i];
    }
    value = jt_reduce(value);
    if (!threadIdx.x) fd[blockIdx.x] = value;
}

inline void jt_forward(const float* h, const float* router, JuliettaRoute* route, const void* gate,
                       const void* up, const float* down, float* activated, float* fd, bool padded) {
    static const bool mix = [] {
        const char* v = std::getenv("STRATA_MUSE_ROUTER_MIX");
        return !v || *v != '0';
    }();
    jt_route<<<1, 256>>>(h, router, route, mix);
    jt_selected<<<3*5120, 256>>>(h, route, static_cast<const unsigned char*>(gate),
                                 static_cast<const unsigned char*>(up), activated, padded);
    jt_output<<<6656, 256>>>(activated, route, down, fd);
}
}  // namespace
}  // namespace strata::muse_glimmer
