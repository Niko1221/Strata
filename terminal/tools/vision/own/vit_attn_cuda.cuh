// tools/vision/own/vit_attn_cuda.cuh - the fused attention of the CUDA tower (STRATA_VIT_FA=1, sm80+): scores, online softmax and P*V in one kernel.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace strata_vit {
namespace cuda_attn {

constexpr int kQueries = 64, kKeys = 64, kThreads = 128;

// fragment layouts: https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t pair(const uint16_t* p) { return *(const uint32_t*) p; }

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}

// q comes scaled by 1 / sqrt(hd), as in the GEMM path
template <int DP>
__global__ void __launch_bounds__(kThreads) attention(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                                    const uint16_t* __restrict__ v, float* __restrict__ out,
                                                    int n, int q0, int qc, int width, int hd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // + 8: rows stay aligned to 16 bytes, and the eight rows of a fragment read fall on different banks
    constexpr float kLog2e = 1.4426950409f;
    __shared__ __align__(16) uint16_t keys[kKeys][DP + 8];
    __shared__ __align__(16) uint16_t values[kKeys][DP + 8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, col = 2 * (lane % 4);
    const int qw = q0 + blockIdx.x * kQueries + warp * 16;
    const size_t hoff = (size_t) blockIdx.y * hd;
    uint32_t qa[DP / 16][4] = {};
#pragma unroll
    for (int d = 0; d < DP / 16; ++d) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int qi = qw + row + (a % 2) * 8, dim = d * 16 + col + (a / 2) * 8;
            if (qi < q0 + qc && dim < hd) qa[d][a] = pair(q + (size_t) qi * width + hoff + dim);
        }
    }
    float o[DP / 8][4] = {};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0, 0}, correction[2];
    for (int k0 = 0; k0 < n; k0 += kKeys) {
        __syncthreads();
        for (int i = threadIdx.x; i < kKeys * (DP / 8); i += kThreads) {
            const int key = i / (DP / 8), dim = (i % (DP / 8)) * 8;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + key < n && dim < hd) {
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
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int d = 0; d < DP / 16; ++d)
                mma(s[j], qa[d], pair(&keys[j * 8 + row][d * 16 + col]), pair(&keys[j * 8 + row][d * 16 + col + 8]));
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (k0 + j * 8 + col + e % 2 >= n) s[j][e] = -INFINITY;
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) tile_max = fmaxf(tile_max, fmaxf(s[j][2*r], s[j][2*r+1]));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1, 4));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2, 4));
            const float next = fmaxf(mx[r], tile_max), base = next * kLog2e;
            correction[r] = exp2f(mx[r] * kLog2e - base);
            float tile_sum = 0;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[j][2*r+e] = exp2f(fmaf(s[j][2*r+e], kLog2e, -base));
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
        // ldmatrix .trans reads V, stored by key, as the B fragments of P*V: no transposed copy of V
#pragma unroll
        for (int d = 0; d < DP / 8; d += 2) {
            float acc[2][4] = {};
#pragma unroll
            for (int t = 0; t < kKeys / 16; ++t) {
                uint32_t vb[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3])
                             : "r"((uint32_t) __cvta_generic_to_shared(&values[t * 16 + (lane & 15)][(lane >> 4) * 8 + d * 8])));
                mma(acc[0], pa[t], vb[0], vb[1]);
                mma(acc[1], pa[t], vb[2], vb[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[d][e] = fmaf(o[d][e], correction[e / 2], acc[0][e]);
                o[d + 1][e] = fmaf(o[d + 1][e], correction[e / 2], acc[1][e]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qi = qw + row + r * 8;
        if (qi >= q0 + qc) continue;
#pragma unroll
        for (int d = 0; d < DP / 8; ++d) {
#pragma unroll
            for (int e = 0; e < 2; ++e) if (d * 8 < hd) out[(size_t) qi * width + hoff + d * 8 + col + e] = o[d][2*r+e] / sum[r];
        }
    }
#endif
}

using Kernel = void (*)(const uint16_t*, const uint16_t*, const uint16_t*, float*, int, int, int, int, int);

inline Kernel kernel_for(int hd) {
    if (hd % 8 != 0) return nullptr;
    switch ((hd + 15) / 16) {
        case 1: return attention<16>;
        case 2: return attention<32>;
        case 3: return attention<48>;
        case 4: return attention<64>;
        case 5: return attention<80>;
        case 6: return attention<96>;
    }
    return nullptr;
}

// on the current device.  ptxVersion is the __CUDA_ARCH__ the body was compiled for: below 80 the kernel is empty, also on a newer card
inline bool available(int hd) {
    const Kernel f = kernel_for(hd);
    cudaFuncAttributes a{};
    if (f && cudaFuncGetAttributes(&a, f) == cudaSuccess) return a.ptxVersion >= 80;
    (void) cudaGetLastError();
    return false;
}

inline void launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out, int n, int q0, int qc, int width, int hd) {
    kernel_for(hd)<<<dim3((qc + kQueries - 1) / kQueries, width / hd), kThreads>>>(q, k, v, out, n, q0, qc, width, hd);
}

}  // namespace cuda_attn
}  // namespace strata_vit
