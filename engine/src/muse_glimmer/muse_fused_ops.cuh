#pragma once
// Fused elementwise + quantization helpers for Muse-Glimmer CUDA forward.
// Opt-in via STRATA_MUSE_FUSED_OPS=1. Preserves exact per-element rounding
// and reduction order of the separate k_rms_norm / k_swiglu / quantize_q8_1_rows kernels.

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "muse_pdl.cuh"
#include "muse_qk.cuh"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {
namespace {

struct alignas(4) MuseBlockQ8_1 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(MuseBlockQ8_1) == 36);

__device__ __forceinline__ float muse_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float muse_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void muse_q8_1_store(float xi, MuseBlockQ8_1* __restrict__ y, long long i) {
    const float amax = muse_warp_max(fabsf(xi));
    const float sum = muse_warp_sum(xi);
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    const long long ib = i >> 5;
    const int iqs = int(i & 31);
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = kernels::q8_1_ds(d, sum);
}

// Fuses:
//   1) x[row] += rms_norm(aout[row], pa, post_eps)
//   2) h[row]  = rms_norm(x[row], fn, ffn_eps)
// Register-caches aout/x (for n <= 8192) to halve global memory reads while
// preserving the exact block_sum reduction tree and __fmul_rn rounding.
__global__ void __launch_bounds__(256) k_post_norm_add_rms_norm(const float* __restrict__ aout,
                                                                const float* __restrict__ pa,
                                                                float* __restrict__ x,
                                                                const float* __restrict__ fn,
                                                                float* __restrict__ h,
                                                                int n, float post_eps, float ffn_eps) {
    extern __shared__ float sh[];
    const int tid = int(threadIdx.x);
    const size_t off = size_t(blockIdx.x) * n;
    const float* ar = aout + off;
    float* xr = x + off;
    float* hr = h + off;

    if (n <= 8192 && blockDim.x == 256) {
        constexpr int kHeld = 32;
        const int count = (n - tid + 255) >> 8;
        float pav[kHeld], fnv[kHeld];
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int idx = tid + (j << 8);
            pav[j] = (j < count && pa) ? pa[idx] : 1.0f;
            fnv[j] = (j < count && fn) ? fn[idx] : 1.0f;
        }
        muse_pdl_wait();
        float av[kHeld], xv[kHeld];
        float s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) {
                const int idx = tid + (j << 8);
                const float a = ar[idx];
                av[j] = a;
                xv[j] = xr[idx];
                s1 += a * a;
            }
        }
        s1 = block_sum(s1, sh);
        const float r1 = rsqrtf(s1 / float(n) + post_eps);
        float s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) {
                const float v = __fmul_rn(av[j] * r1, pav[j]);
                const float xn = xv[j] + v;
                xv[j] = xn;
                xr[tid + (j << 8)] = xn;
                s2 += xn * xn;
            }
        }
        s2 = block_sum(s2, sh);
        const float r2 = rsqrtf(s2 / float(n) + ffn_eps);
        muse_pdl_trigger();
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) hr[tid + (j << 8)] = __fmul_rn(xv[j] * r2, fnv[j]);
        }
        return;
    }

    muse_pdl_wait();
    float s1 = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) s1 += ar[i] * ar[i];
    s1 = block_sum(s1, sh);
    const float r1 = rsqrtf(s1 / float(n) + post_eps);

    float s2 = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = __fmul_rn(ar[i] * r1, pa ? pa[i] : 1.0f);
        const float xn = xr[i] + v;
        xr[i] = xn;
        s2 += xn * xn;
    }
    s2 = block_sum(s2, sh);
    const float r2 = rsqrtf(s2 / float(n) + ffn_eps);
    muse_pdl_trigger();

    for (int i = tid; i < n; i += blockDim.x)
        hr[i] = __fmul_rn(xr[i] * r2, fn ? fn[i] : 1.0f);
}

// Fuses k_paired_swiglu + quantize_q8_1_rows: reads gate/up from paired buffer
// [row][2][width], computes silu(g) * u in registers with standalone rounding,
// and writes Q8_1 blocks directly to y without touching an FP32 intermediate.
__global__ void k_paired_swiglu_q8_1(const float* __restrict__ gu,
                                     MuseBlockQ8_1* __restrict__ y,
                                     int width, int rows) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long) rows * width;
    if (i >= total) return;
    const int r = int(i / width);
    const int c = int(i - (long long) r * width);
    const float g = gu[(size_t(2 * r) * width) + c];
    const float u = gu[(size_t(2 * r + 1) * width) + c];
    // Standalone rounding prevents contraction into warp_sum's first add.
    const float xi = __fmul_rn(g / (1.0f + expf(-g)), u);
    muse_q8_1_store(xi, y, i);
}

// Fuses k_swiglu + quantize_q8_1_rows for Dense FFN (separate gate and up buffers).
__global__ void k_swiglu_q8_1(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              MuseBlockQ8_1* __restrict__ y,
                              long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = gate[i];
    const float xi = __fmul_rn(g / (1.0f + expf(-g)), up[i]);
    muse_q8_1_store(xi, y, i);
}

// Scales dst by scale (when add == nullptr) or accumulates dst += scale * add (for opt-in Top-K sparse MoE).
__global__ void k_moe_scale_acc(float* __restrict__ dst, const float* __restrict__ add,
                                float scale, long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (add) dst[i] = fmaf(scale, add[i], dst[i]);
    else dst[i] *= scale;
}

}  // namespace
}  // namespace strata::muse_glimmer

#endif  // defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
