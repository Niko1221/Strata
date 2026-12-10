// tools/vision/own/vit_attn_cuda.cuh - the fused attention of the CUDA tower (STRATA_VIT_FA=1, sm75+): scores, online softmax and P*V in one kernel.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace strata_vit {
namespace cuda_attn {

constexpr int kQueries = 128, kKeys = 64, kThreads = 256;

// One 8-wide K slice, also used for a head dimension that is an odd multiple of 8.
__device__ __forceinline__ void mma8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
#endif
}

// fragment layouts: https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Turing accumulates the two K slices of the same 16-wide fragment separately.
    mma8(c, a[0], a[1], b0);
    mma8(c, a[2], a[3], b1);
#endif
}

__device__ __forceinline__ void ldsm(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t) __cvta_generic_to_shared(p)));
#endif
}

__device__ __forceinline__ void ldsm_trans(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t) __cvta_generic_to_shared(p)));
#endif
}

__device__ __forceinline__ uint32_t pair(const uint16_t* p) { return *(const uint32_t*) p; }

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}

// exp2f spends extra instructions on results below 2^-126; as weights of P they would round to zero in F16 anyway
__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__host__ __device__ inline int tiles(int n) { return (n + kQueries - 1) / kQueries; }

// q comes scaled by 1 / sqrt(HD), as in the GEMM path
template <int HD>
__global__ void __launch_bounds__(kThreads, 2) attention(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                       const uint16_t* __restrict__ v, float* __restrict__ out, int n, int b0, int width) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // rows an odd multiple of 16 bytes apart: the eight rows of an ldmatrix fall on different banks
    constexpr int ROW = (HD + 15) / 16 * 16 + 8;
    constexpr float kLog2e = 1.4426950409f;
    __shared__ __align__(16) uint16_t keys[kKeys][ROW];
    __shared__ __align__(16) uint16_t values[kKeys][ROW];
    const int b = b0 + blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, col = 2 * (lane % 4);
    const int qw = b % tiles(n) * kQueries + warp * 16;
    const size_t hoff = (size_t) (b / tiles(n)) * HD;
    uint32_t qa[HD / 16 + 1][4] = {};
#pragma unroll
    for (int d = 0; d < (HD + 15) / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int qi = qw + row + (a % 2) * 8, dim = d * 16 + col + (a / 2) * 8;
            if (qi < n && dim < HD) qa[d][a] = pair(q + (size_t) qi * width + hoff + dim);
        }
    }
    float o[HD / 8][4] = {};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0, 0}, correction[2];
    for (int k0 = 0; k0 < n; k0 += kKeys) {
        __syncthreads();
        for (int i = threadIdx.x; i < kKeys * HD / 8; i += kThreads) {
            const int key = i / (HD / 8), dim = i % (HD / 8) * 8;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + key < n) {
                const size_t g = (size_t) (k0 + key) * width + hoff + dim;
                kk = *(const uint4*) (k + g);
                vv = *(const uint4*) (v + g);
            }
            *(uint4*) &keys[key][dim] = kk;
            *(uint4*) &values[key][dim] = vv;
        }
        __syncthreads();
        float s[kKeys / 8][4] = {};
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
#pragma unroll
            for (int d = 0; d < HD / 16; ++d) {
                uint32_t kb[4];
                ldsm(kb, &keys[j * 8 + lane / 16 * 8 + lane % 8][d * 16 + lane / 8 % 2 * 8]);
                mma(s[j], qa[d], kb[0], kb[1]);
                mma(s[j + 1], qa[d], kb[2], kb[3]);
            }
        }
        if (HD % 16) {
#pragma unroll
            for (int j = 0; j < kKeys / 8; j += 4) {
                uint32_t kb[4];
                ldsm(kb, &keys[j * 8 + lane][HD - 8]);
#pragma unroll
                for (int i = 0; i < 4; ++i) mma8(s[j + i], qa[HD / 16][0], qa[HD / 16][1], kb[i]);
            }
        }
        if (k0 + kKeys > n) {
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) if (k0 + j * 8 + col + e % 2 >= n) s[j][e] = -INFINITY;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) tile_max = fmaxf(tile_max, fmaxf(s[j][2*r], s[j][2*r+1]));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1, 4));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2, 4));
            const float next = fmaxf(mx[r], tile_max), base = next * kLog2e;
            correction[r] = exp2_ftz(mx[r] * kLog2e - base);
            float tile_sum = 0;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[j][2*r+e] = exp2_ftz(fmaf(s[j][2*r+e], kLog2e, -base));
                    tile_sum += s[j][2*r+e];
                }
            }
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1, 4);
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2, 4);
            sum[r] = sum[r] * correction[r] + tile_sum;
            mx[r] = next;
        }
        // the C fragments of two score blocks of 8 keys are the A fragment of 16 keys of P, so P stays in registers
        uint32_t pa[kKeys / 16][4];
#pragma unroll
        for (int t = 0; t < kKeys / 16; ++t) {
            pa[t][0] = pack_half2(s[2*t][0], s[2*t][1]);
            pa[t][1] = pack_half2(s[2*t][2], s[2*t][3]);
            pa[t][2] = pack_half2(s[2*t+1][0], s[2*t+1][1]);
            pa[t][3] = pack_half2(s[2*t+1][2], s[2*t+1][3]);
        }
        // P*V of the tile in fresh accumulators, added to o in float32: the MMA accumulator truncates, so a sum over all keys in it shrinks.
        // ldmatrix .trans reads V, stored by key, as the B fragments of two steps of 16 keys: no transposed copy of V
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) {
            float acc[4] = {};
#pragma unroll
            for (int t = 0; t < kKeys / 16; t += 2) {
                uint32_t vb[4];
                ldsm_trans(vb, &values[t * 16 + lane][d * 8]);
                mma(acc, pa[t], vb[0], vb[1]);
                mma(acc, pa[t + 1], vb[2], vb[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) o[d][e] = fmaf(o[d][e], correction[e / 2], acc[e]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qi = qw + row + r * 8;
        if (qi >= n) continue;
        float* dst = out + (size_t) qi * width + hoff + col;
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) *(float2*) (dst + d * 8) = make_float2(o[d][2*r] / sum[r], o[d][2*r+1] / sum[r]);
    }
#endif
}

using Kernel = void (*)(const uint16_t*, const uint16_t*, const uint16_t*, float*, int, int, int);

inline Kernel kernel_for(int hd) {
    switch (hd) {
        case 8: return attention<8>;
        case 16: return attention<16>;
        case 24: return attention<24>;
        case 32: return attention<32>;
        case 40: return attention<40>;
        case 48: return attention<48>;
        case 56: return attention<56>;
        case 64: return attention<64>;
        case 72: return attention<72>;
        case 80: return attention<80>;
        case 88: return attention<88>;
        case 96: return attention<96>;
    }
    return nullptr;
}

// on the current device.  ptxVersion is the __CUDA_ARCH__ the body was compiled for: below 75 the kernel is empty, also on a newer card
inline bool available(int hd) {
    const Kernel f = kernel_for(hd);
    cudaFuncAttributes a{};
    if (f && cudaFuncGetAttributes(&a, f) == cudaSuccess) return a.ptxVersion >= 75;
    (void) cudaGetLastError();
    return false;
}

// blocks b0 .. b0 + blocks - 1 of the tiles(n) * heads blocks of one attention, head by head
inline void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out, int n, int b0, int blocks, int width, int hd) {
    kernel_for(hd)<<<blocks, kThreads>>>(q, k, v, out, n, b0, width);
}

}  // namespace cuda_attn
}  // namespace strata_vit
