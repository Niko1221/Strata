// src/q4lite/q4_hc_bf16_prefill.cuh - Phase 2 PR 2.4: BF16 4-Stream Hyper-Connection Residual for Prefill.
//
// Slashes prefill HC residual HBM traffic by >4x:
//   - Stores 4-stream residual state h_bf16 [N, 8192] in BF16 (16 KiB/tok instead of 32 KiB/tok FP32).
//   - Fuses scatter-inject (h_bf16 += 2*sigmoid(raw_prev/hc)*y_prev) + per-stream RMSNorm + FWHT-128
//     into ONE single pass (k_hc_scatter_norm_fwht_bf16) writing rstd [N, 4] (16 B/tok) + rot [N, 8192],
//     eliminating the entire [N, 8192] FP32 hn write & read!
//   - k_hc_up_mix_bf16 fuses sigmoid(u) * (bf16(h) * rstd * (1 + norm_w)) 4-stream mean collapse -> x [N, 2048].
//   - Strictly OFF in _EXACT=1 mode (keeps FP32 I.h untouched); CUDA sm_80+ guarded with clean HIP fallback.
#pragma once

#include "ling32_dev.cuh"

#include <cuda_runtime.h>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif

#include <cstdint>

namespace strata::q4lite::gpu {

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace hc_bf16_detail {

namespace dk = strata::ling32::gpu::dev;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
#if defined(__HIPCC__)
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
#else
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
#if defined(__HIPCC__)
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
#else
    const __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#endif
}

__device__ __forceinline__ float hcb_sigmoid(float x) {
#if defined(__HIPCC__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__global__ void __launch_bounds__(256)
k_hc_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

__global__ void __launch_bounds__(256)
k_hc_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

// Fused BF16 HC scatter (optional) + per-stream RMSNorm + FWHT-128.
// Grid (hc, N), Block 256 (8 warps = 16 slices of 128 for D = 2048).
// Reads h_bf16 ONCE, optionally adds (2*sigmoid(raw_prev/hc))*y_prev in FP32 and stores back h_bf16,
// records rstd [N, hc], and writes rotated normalized activations to rot [N, hc*D]. Zero hn HBM write!
__global__ void __launch_bounds__(256)
k_hc_scatter_norm_fwht_bf16(uint16_t* __restrict__ h_bf16,
                            const float* __restrict__ y_prev,
                            const float* __restrict__ raw_prev,
                            const float* __restrict__ norm_w,
                            int hc, int D, float eps,
                            float* __restrict__ rstd_out,
                            float* __restrict__ rot_out) {
    __shared__ float sh[8];
    __shared__ float tile[2048];

    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const size_t base = (static_cast<size_t>(t) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool do_scatter = (y_prev != nullptr && raw_prev != nullptr);
    const float wgt = do_scatter ? (2.0f * hcb_sigmoid(raw_prev[static_cast<size_t>(t) * hc + c] / static_cast<float>(hc))) : 0.0f;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float hv = bf16_to_f32(h_bf16[base + d]);
        if (do_scatter) {
            hv = fmaf(y_prev[static_cast<size_t>(t) * D + d], wgt, hv);
            h_bf16[base + d] = f32_to_bf16(hv);
            hv = bf16_to_f32(h_bf16[base + d]);   // match BF16 stored residual for exact rstd/mix consistency
        }
        tile[d] = hv;
        ss = fmaf(hv, hv, ss);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (tid == 0) rstd_out[static_cast<size_t>(t) * hc + c] = r;

    for (int d = tid; d < D; d += 256) {
        tile[d] = tile[d] * r * (1.0f + norm_w[wb + d]);
    }
    __syncthreads();

    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot_out[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

// Fused HC mix reading BF16 h_bf16 + rstd [N, hc] + norm_w directly (zero FP32 hn buffer read!).
// Grid (ceil(D/256), N), Block 256.
__global__ void __launch_bounds__(256)
k_hc_mix_bf16(const float* __restrict__ u,
              const uint16_t* __restrict__ h_bf16,
              const float* __restrict__ norm_w,
              const float* __restrict__ rstd,
              int hc, int D,
              float* __restrict__ x_out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        const float hn = bf16_to_f32(h_bf16[at]) * rstd[static_cast<size_t>(t) * hc + c] * (1.0f + norm_w[static_cast<size_t>(c) * D + d]);
        s = fmaf(hcb_sigmoid(u[at]), hn, s);
    }
    x_out[static_cast<size_t>(t) * D + d] = s / static_cast<float>(hc);
}

// Standalone BF16 inject (used at chunk tail before converting back to FP32).
__global__ void __launch_bounds__(256)
k_hc_inject_bf16(uint16_t* __restrict__ h_bf16,
                 const float* __restrict__ y,
                 const float* __restrict__ raw,
                 int hc, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D) return;
    const float yv = y[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * hcb_sigmoid(raw[static_cast<size_t>(t) * hc + c] / static_cast<float>(hc));
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        h_bf16[at] = f32_to_bf16(fmaf(yv, wgt, bf16_to_f32(h_bf16[at])));
    }
}

}  // namespace hc_bf16_detail

inline void hc_f32_to_bf16(const float* src, uint16_t* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    hc_bf16_detail::k_hc_f32_to_bf16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(src, dst, n);
}

inline void hc_bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n == 0) return;
    hc_bf16_detail::k_hc_bf16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(src, dst, n);
}

inline void hc_scatter_norm_fwht_bf16(uint16_t* h_bf16, const float* y_prev, const float* raw_prev,
                                      const float* norm_w, int hc, int D, float eps, int N,
                                      float* rstd_out, float* rot_out, cudaStream_t s) {
    hc_bf16_detail::k_hc_scatter_norm_fwht_bf16<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(N)), 256, 0, s>>>(
        h_bf16, y_prev, raw_prev, norm_w, hc, D, eps, rstd_out, rot_out);
}

inline void hc_mix_bf16(const float* u, const uint16_t* h_bf16, const float* norm_w, const float* rstd,
                        int hc, int D, int N, float* x_out, cudaStream_t s) {
    hc_bf16_detail::k_hc_mix_bf16<<<dim3(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N)), 256, 0, s>>>(
        u, h_bf16, norm_w, rstd, hc, D, x_out);
}

inline void hc_inject_bf16(uint16_t* h_bf16, const float* y, const float* raw, int hc, int D, int N, cudaStream_t s) {
    hc_bf16_detail::k_hc_inject_bf16<<<dim3(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N)), 256, 0, s>>>(
        h_bf16, y, raw, hc, D);
}
#else
// Portable stubs for HIP / non-CUDA builds (arch::hc_bf16_on() returns false on HIP)
inline void hc_f32_to_bf16(const float*, uint16_t*, size_t, cudaStream_t) {}
inline void hc_bf16_to_f32(const uint16_t*, float*, size_t, cudaStream_t) {}
inline void hc_scatter_norm_fwht_bf16(uint16_t*, const float*, const float*, const float*, int, int, float, int, float*, float*, cudaStream_t) {}
inline void hc_mix_bf16(const float*, const uint16_t*, const float*, const float*, int, int, int, float*, cudaStream_t) {}
inline void hc_inject_bf16(uint16_t*, const float*, const float*, int, int, int, cudaStream_t) {}
#endif

}  // namespace strata::q4lite::gpu
