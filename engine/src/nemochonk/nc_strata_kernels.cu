// engine/src/nemochonk/nc_strata_kernels.cu - High-throughput native CUDA kernels for .strata v3.1 packs
// (FWHT-128 + Q8_1_G64, vectorized S8_K dense GEMV + BF16 dequant, shared-LUT E8P + register-FP4 + S3_K mixed MoE, Draft32K head).
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP) && defined(__CUDACC__)
#include <mma.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::nemochonk {
namespace {

__constant__ uint2 c_nc_e8p_u2[256];

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    uint32_t u = (uint32_t)e << 23;
    return __uint_as_float(u);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

// Carry-free 3-instruction SWAR two's-complement negation of 4 non-negative uint8 magnitudes in [0..127].
__device__ __forceinline__ int swar_apply_signs4(uint32_t mag4, uint32_t sgn4_bits) {
    const uint32_t n = (((sgn4_bits & 15u) * 0x00204081u) & 0x01010101u) * 255u;
    const uint32_t t = mag4 ^ n;
    return (int)(((t & 0x7F7F7F7Fu) + (n & 0x01010101u)) ^ (t & 0x80808080u));
}

__device__ __forceinline__ void load_e8p_shared(uint2 s_e8p[256]) {
    s_e8p[threadIdx.x]       = c_nc_e8p_u2[threadIdx.x];
    s_e8p[threadIdx.x + 128] = c_nc_e8p_u2[threadIdx.x + 128];
    __syncthreads();
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float d_clamped_relu2_strata(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = x;
    if (inv_clamp > 0.0f) {
        const float z = x * inv_clamp;
        float t;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
#else
        t = tanhf(z);
#endif
        c = clamp_scale * t;
    }
    c = __bfloat162float(__float2bfloat16(c));
    return (c > 0.0f) ? __bfloat162float(__float2bfloat16(c * c)) : 0.0f;
}

// Load 8 consecutive bytes from a 2-byte aligned address using 2 or 3 parallel 32-bit LDGs (zero shuffle latency).
__device__ __forceinline__ void ld_s8_8bytes(const uint8_t* p, int& w0, int& w1) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) {
        w0 = (int)__ldg(p32 + 0);
        w1 = (int)__ldg(p32 + 1);
    } else {
        const uint32_t a0 = __ldg(p32 + 0);
        const uint32_t a1 = __ldg(p32 + 1);
        const uint32_t a2 = __ldg(p32 + 2);
#if defined(STRATA_USE_HIP)
        w0 = (int)((a0 >> 16) | (a1 << 16));
        w1 = (int)((a1 >> 16) | (a2 << 16));
#else
        w0 = (int)__funnelshift_r(a0, a1, 16);
        w1 = (int)__funnelshift_r(a1, a2, 16);
#endif
    }
}

__device__ __forceinline__ float ld_fp16_u16_aligned(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

// In-register 128-point normalized Sylvester Hadamard across 1 warp (lane holds [lane, lane+32, lane+64, lane+96]).
__device__ __forceinline__ void warp_fwht128_4(int lane, float& v0, float& v1, float& v2, float& v3) {
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, stride);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, stride);
        const bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    constexpr float kNorm = 0.08838834764831845f;
    {
        const float b0 = (v0 + v2) * kNorm;
        const float b2 = (v0 - v2) * kNorm;
        const float b1 = (v1 + v3) * kNorm;
        const float b3 = (v1 - v3) * kNorm;
        v0 = b0; v1 = b1; v2 = b2; v3 = b3;
    }
}

__device__ __forceinline__ void quantize_half64_to_q8_1(int lane, float a0, float a1, NcBlockQ8_1_G64& dst) {
    const float amax = warp_max32(fmaxf(fabsf(a0), fabsf(a1)));
    const bool live = (amax >= 1e-30f);
    const float d     = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(a0 * inv_d)));
    const int q1 = max(-127, min(127, __float2int_rn(a1 * inv_d)));
    const float s_tot = warp_sum32((float)(q0 + q1) * d);
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

template <typename InT>
__global__ void k_fwht128_quant_q8_1(const InT* __restrict__ x,
                                     NcBlockQ8_1_G64* __restrict__ out,
                                     int n_blocks128,
                                     bool do_fwht128) {
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks128) return;

    const InT* xb = x + (int64_t)blk * 128;
    float v0, v1, v2, v3;
    if constexpr (sizeof(InT) == 2) {
        v0 = __bfloat162float(xb[lane + 0]);
        v1 = __bfloat162float(xb[lane + 32]);
        v2 = __bfloat162float(xb[lane + 64]);
        v3 = __bfloat162float(xb[lane + 96]);
    } else {
        v0 = xb[lane + 0];
        v1 = xb[lane + 32];
        v2 = xb[lane + 64];
        v3 = xb[lane + 96];
    }

    if (do_fwht128) {
        warp_fwht128_4(lane, v0, v1, v2, v3);
    }
    quantize_half64_to_q8_1(lane, v0, v1, out[blk * 2 + 0]);
    quantize_half64_to_q8_1(lane, v2, v3, out[blk * 2 + 1]);
}

// ============================================================================
// S8_K Dense Linear: vectorized aligned LDG + int2 Q8_1 DP4A GEMV (M = 1..6)
// ============================================================================
// 2-row/warp S8_K M=1 GEMV: shares x_q8 L1/reg load across 2 rows and doubles load ILP (0 spills).
template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_s8k_gemv_dp4a_m1_r2(const uint8_t* __restrict__ weights,
                      const NcBlockQ8_1_G64* __restrict__ x_q8,
                      OutT* __restrict__ out,
                      int N, int K) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int n_sb = K >> 8;
    const size_t row_bytes = (size_t)n_sb * 262u;
    const uint8_t* rp0 = weights + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = has1 ? (rp0 + row_bytes) : rp0;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* b0 = rp0 + (size_t)s * 262u;
        const uint8_t* b1 = rp1 + (size_t)s * 262u;
        const float eff0 = ld_fp16_u16_aligned(b0) * ((float)__ldg(b0 + 2 + g) * (1.0f / 255.0f));
        const float eff1 = ld_fp16_u16_aligned(b1) * ((float)__ldg(b1 + 2 + g) * (1.0f / 255.0f));
        int w0a, w0b, w1a, w1b;
        ld_s8_8bytes(b0 + 6 + g * 64 + in_g, w0a, w0b);
        ld_s8_8bytes(b1 + 6 + g * 64 + in_g, w1a, w1b);

        const NcBlockQ8_1_G64* xbp = x_q8 + s * 4 + g;
        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
        const float xd = xbp->d;
        int i0 = STRATA_DP4A(w0a, x8.x, 0);
        i0     = STRATA_DP4A(w0b, x8.y, i0);
        int i1 = STRATA_DP4A(w1a, x8.x, 0);
        i1     = STRATA_DP4A(w1b, x8.y, i1);
        acc0 = fmaf((float)i0, eff0 * xd, acc0);
        acc1 = fmaf((float)i1, eff1 * xd, acc1);
    }

    const float v0 = warp_sum32(acc0);
    const float v1 = warp_sum32(acc1);
    if (lane == 0) {
        if constexpr (sizeof(OutT) == 2) {
            out[row0] = __float2bfloat16(v0);
            if (has1) out[row0 + 1] = __float2bfloat16(v1);
        } else {
            out[row0] = v0;
            if (has1) out[row0 + 1] = v1;
        }
    }
}

// 2-row/warp exact M=2 or M=3 S8_K GEMV (zero m<M predicate branches, shared x_q8 loads across 2 rows).
template <typename OutT, int M_EXACT>
__global__ void __launch_bounds__(128, 4)
k_s8k_gemv_dp4a_m_r2(const uint8_t* __restrict__ weights,
                     const NcBlockQ8_1_G64* __restrict__ x_q8,
                     OutT* __restrict__ out,
                     int N, int K) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int n_sb = K >> 8;
    const int x_stride_g64 = K >> 6;
    const size_t row_bytes = (size_t)n_sb * 262u;
    const uint8_t* rp0 = weights + (size_t)row0 * row_bytes;
    const uint8_t* rp1 = has1 ? (rp0 + row_bytes) : rp0;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;

    float acc0[M_EXACT], acc1[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* b0 = rp0 + (size_t)s * 262u;
        const uint8_t* b1 = rp1 + (size_t)s * 262u;
        const float eff0 = ld_fp16_u16_aligned(b0) * ((float)__ldg(b0 + 2 + g) * (1.0f / 255.0f));
        const float eff1 = ld_fp16_u16_aligned(b1) * ((float)__ldg(b1 + 2 + g) * (1.0f / 255.0f));
        int w0a, w0b, w1a, w1b;
        ld_s8_8bytes(b0 + 6 + g * 64 + in_g, w0a, w0b);
        ld_s8_8bytes(b1 + 6 + g * 64 + in_g, w1a, w1b);

        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            const NcBlockQ8_1_G64* xbp = x_q8 + (int64_t)m * x_stride_g64 + g64_idx;
            const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
            const float xd = xbp->d;
            int i0 = STRATA_DP4A(w0a, x8.x, 0);
            i0     = STRATA_DP4A(w0b, x8.y, i0);
            int i1 = STRATA_DP4A(w1a, x8.x, 0);
            i1     = STRATA_DP4A(w1b, x8.y, i1);
            acc0[m] = fmaf((float)i0, eff0 * xd, acc0[m]);
            acc1[m] = fmaf((float)i1, eff1 * xd, acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        const float v0 = warp_sum32(acc0[m]);
        const float v1 = warp_sum32(acc1[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) {
                out[(int64_t)m * N + row0] = __float2bfloat16(v0);
                if (has1) out[(int64_t)m * N + row0 + 1] = __float2bfloat16(v1);
            } else {
                out[(int64_t)m * N + row0] = v0;
                if (has1) out[(int64_t)m * N + row0 + 1] = v1;
            }
        }
    }
}

template <typename OutT, int M_FIXED>
__global__ void __launch_bounds__(128, 4)
k_s8k_gemv_dp4a_multi(const uint8_t* __restrict__ weights,
                      const NcBlockQ8_1_G64* __restrict__ x_q8,
                      OutT* __restrict__ out,
                      int M, int N, int K) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int n_sb = K >> 8;
    const int x_stride_g64 = K >> 6;
    const uint8_t* row_ptr = weights + (int64_t)row * (int64_t)n_sb * 262;
    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights/lane)

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + (int64_t)s * 262;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        int w4_0, w4_1;
        ld_s8_8bytes(blk + 6 + g * 64 + in_g, w4_0, w4_1);

        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (M_FIXED == 1 || m < M) {
                const NcBlockQ8_1_G64* xbp = x_q8 + (int64_t)m * x_stride_g64 + g64_idx;
                const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                int isum = STRATA_DP4A(w4_0, x8.x, 0);
                isum     = STRATA_DP4A(w4_1, x8.y, isum);
                acc[m] += eff * xbp->d * (float)isum;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (M_FIXED == 1 || m < M) {
            const float v = warp_sum32(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) out[(int64_t)m * N + row] = __float2bfloat16(v);
                else out[(int64_t)m * N + row] = v;
            }
        }
    }
}

__global__ void k_s8k_dequant_fwht128_bf16(const uint8_t* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst,
                                           int N, int K, bool do_fwht128) {
    const int blk128_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int blk128_per_row = K >> 7;
    const int total_blk128 = N * blk128_per_row;
    if (blk128_global >= total_blk128) return;

    const int row = blk128_global / blk128_per_row;
    const int b128 = blk128_global - row * blk128_per_row;
    const int sb_idx = b128 >> 1;
    const int half_sb = b128 & 1;
    const int n_sb = K >> 8;

    const uint8_t* blk = src + ((int64_t)row * n_sb + sb_idx) * 262;
    const float D = ld_fp16_u16_aligned(blk);
    const int g0 = half_sb * 2;
    const int g1 = g0 + 1;
    const float eff0 = D * ((float)__ldg(blk + 2 + g0) * (1.0f / 255.0f));
    const float eff1 = D * ((float)__ldg(blk + 2 + g1) * (1.0f / 255.0f));
    const int8_t* q0 = reinterpret_cast<const int8_t*>(blk + 6 + g0 * 64);
    const int8_t* q1 = reinterpret_cast<const int8_t*>(blk + 6 + g1 * 64);

    float v0 = (float)__ldg(q0 + lane)      * eff0;
    float v1 = (float)__ldg(q0 + lane + 32) * eff0;
    float v2 = (float)__ldg(q1 + lane)      * eff1;
    float v3 = (float)__ldg(q1 + lane + 32) * eff1;

    if (do_fwht128) {
        warp_fwht128_4(lane, v0, v1, v2, v3);
    }

    __nv_bfloat16* out = dst + (int64_t)blk128_global * 128;
    out[lane + 0]  = __float2bfloat16(v0);
    out[lane + 32] = __float2bfloat16(v1);
    out[lane + 64] = __float2bfloat16(v2);
    out[lane + 96] = __float2bfloat16(v3);
}

// ============================================================================
// Register-only FP4 E2M1 + Shared-LUT E8P + S3_K MoE building blocks
// ============================================================================
__device__ __forceinline__ float dot_mxfp4_word8_f32(uint32_t word, const float4 x0, const float4 x1) {
    float s = d_e2m1_2x_reg(word >>  0) * x0.x;
    s = fmaf(d_e2m1_2x_reg(word >>  4), x0.y, s);
    s = fmaf(d_e2m1_2x_reg(word >>  8), x0.z, s);
    s = fmaf(d_e2m1_2x_reg(word >> 12), x0.w, s);
    s = fmaf(d_e2m1_2x_reg(word >> 16), x1.x, s);
    s = fmaf(d_e2m1_2x_reg(word >> 20), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(word >> 24), x1.z, s);
    s = fmaf(d_e2m1_2x_reg(word >> 28), x1.w, s);
    return s;
}

__device__ __forceinline__ float dot_mxfp4_row_warp(const uint8_t* __restrict__ w_packed,
                                                    const uint8_t* __restrict__ w_scales,
                                                    const float* __restrict__ x_f32,
                                                    int K, int lane) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    const float4* xp = reinterpret_cast<const float4*>(x_f32);
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint4 wv = __ldg(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        float bsum = dot_mxfp4_word8_f32(wv.x, xp[b * 8 + 0], xp[b * 8 + 1]);
        bsum      += dot_mxfp4_word8_f32(wv.y, xp[b * 8 + 2], xp[b * 8 + 3]);
        bsum      += dot_mxfp4_word8_f32(wv.z, xp[b * 8 + 4], xp[b * 8 + 5]);
        bsum      += dot_mxfp4_word8_f32(wv.w, xp[b * 8 + 6], xp[b * 8 + 7]);
        acc = fmaf(bsum, sc, acc);
    }
    return warp_sum32(acc);
}

__device__ __forceinline__ float dot_s3k_row_warp(const uint8_t* __restrict__ row_ptr,
                                                  const NcBlockQ8_1_G64* __restrict__ x_q8,
                                                  int K, int lane) {
    const int n_sb = K >> 8;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    float acc = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 102;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        const uint16_t lo16 = __ldg(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
        const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8;
        const uint32_t hb = __ldg(pl + 64 + g * 8 + (in_g >> 3));
        const int w4_0 = (int)((b0 & 3u)        | (((hb >> 0) & 1u) << 2))
                       | ((int)(((b0 >> 2) & 3u) | (((hb >> 1) & 1u) << 2)) << 8)
                       | ((int)(((b0 >> 4) & 3u) | (((hb >> 2) & 1u) << 2)) << 16)
                       | ((int)((b0 >> 6)        | (((hb >> 3) & 1u) << 2)) << 24);
        const int w4_1 = (int)((b1 & 3u)        | (((hb >> 4) & 1u) << 2))
                       | ((int)(((b1 >> 2) & 3u) | (((hb >> 5) & 1u) << 2)) << 8)
                       | ((int)(((b1 >> 4) & 3u) | (((hb >> 6) & 1u) << 2)) << 16)
                       | ((int)((b1 >> 6)        | (((hb >> 7) & 1u) << 2)) << 24);

        const NcBlockQ8_1_G64* xbp = x_q8 + s * 4 + g;
        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
        int isum = STRATA_DP4A(w4_0, x8.x, 0);
        isum     = STRATA_DP4A(w4_1, x8.y, isum);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xbp->d * (float)isum - 3.5f * xbp->s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    return acc;
}

// 2-row simultaneous E8P dot sharing 1 x_q8 load + single-cycle 64-bit LDS.64 codebook lookup (0 bank conflict).
__device__ __forceinline__ void dot_e8p_2rows_warp_smem(const uint8_t* __restrict__ rp0,
                                                        const uint8_t* __restrict__ rp1,
                                                        const NcBlockQ8_1_G64* __restrict__ x_q8,
                                                        const uint2 s_e8p[256],
                                                        int K, int lane,
                                                        float& out0, float& out1) {
    const int n_sb = K >> 8;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* b0 = rp0 + s * 70;
        const uint8_t* b1 = rp1 + s * 70;
        const float eff0 = ld_fp16_u16_aligned(b0) * ((float)__ldg(b0 + 2 + g) * (1.0f / 255.0f));
        const float eff1 = ld_fp16_u16_aligned(b1) * ((float)__ldg(b1 + 2 + g) * (1.0f / 255.0f));
        const uint16_t v0 = __ldg(reinterpret_cast<const uint16_t*>(b0 + 6) + lane);
        const uint16_t v1 = __ldg(reinterpret_cast<const uint16_t*>(b1 + 6) + lane);
        const uint2 m0 = s_e8p[v0 & 0xFFu];
        const uint2 m1 = s_e8p[v1 & 0xFFu];
        const uint32_t sgn0 = v0 >> 8;
        const uint32_t sgn1 = v1 >> 8;
        const int w0a = swar_apply_signs4(m0.x, sgn0);
        const int w0b = swar_apply_signs4(m0.y, sgn0 >> 4);
        const int w1a = swar_apply_signs4(m1.x, sgn1);
        const int w1b = swar_apply_signs4(m1.y, sgn1 >> 4);

        const NcBlockQ8_1_G64* xbp = x_q8 + s * 4 + g;
        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
        const float xd = xbp->d;
        int i0 = STRATA_DP4A(w0a, x8.x, 0);
        i0     = STRATA_DP4A(w0b, x8.y, i0);
        int i1 = STRATA_DP4A(w1a, x8.x, 0);
        i1     = STRATA_DP4A(w1b, x8.y, i1);
        a0 = fmaf((float)i0, eff0 * xd, a0);
        a1 = fmaf((float)i1, eff1 * xd, a1);
    }
    out0 = warp_sum32(a0);
    out1 = warp_sum32(a1);
}

// ============================================================================
// Mixed-Codec MoE Decode (per-task, T == 1) & Grouped Verify (T <= 8)
// 8 rows/block (2 rows/warp): 1 single dot_e8p_2rows_warp_smem call per warp,
// zero serial loop, zero tail-wave idling, 2x amortized x_q8 & s_e8p LDS.64!
// ============================================================================
constexpr int NC_STRATA_W1_ROWS_PER_WARP = 2;
constexpr int NC_STRATA_W1_ROWS_PER_BLK  = 4 * NC_STRATA_W1_ROWS_PER_WARP;  // 8
constexpr int NC_STRATA_W2_ROWS_PER_WARP = 2;
constexpr int NC_STRATA_W2_ROWS_PER_BLK  = 4 * NC_STRATA_W2_ROWS_PER_WARP;  // 8

__global__ void __launch_bounds__(128, 4)
k_strata_moe_w1_tasks(const NcStrataMoeTask* __restrict__ tasks, int n_tasks,
                      const float* __restrict__ latent_f32,
                      const NcBlockQ8_1_G64* __restrict__ latent_q8,
                      float* __restrict__ inter_out,
                      int latent_dim, int inter_dim, float clamp_scale, float inv_clamp) {
    const int task_i = blockIdx.y;
    if (task_i >= n_tasks) return;
    const uint8_t  w1_code = tasks[task_i].w1_code;
    const uint8_t* w1_ptr  = tasks[task_i].w1_ptr;
    const int      tok     = tasks[task_i].tok_idx;

    __shared__ uint2 s_e8p[256];
    if (w1_code == 7) load_e8p_shared(s_e8p);

    const int row0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + (threadIdx.x >> 5) * NC_STRATA_W1_ROWS_PER_WARP;
    const int lane = threadIdx.x & 31;
    if (row0 >= inter_dim) return;

    float* out_base = inter_out + (int64_t)task_i * inter_dim;
    if (w1_code == 7) {
        const int row_b = (latent_dim >> 8) * 70;
        const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)tok * (latent_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; r += 2) {
            const int r0 = row0 + r;
            if (r0 >= inter_dim) break;
            const bool has1 = (r0 + 1 < inter_dim);
            const uint8_t* rp0 = w1_ptr + (int64_t)r0 * row_b;
            const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
            float a0, a1;
            dot_e8p_2rows_warp_smem(rp0, rp1, x_row, s_e8p, latent_dim, lane, a0, a1);
            if (lane == 0) {
                out_base[r0] = d_clamped_relu2_strata(a0, clamp_scale, inv_clamp);
                if (has1) out_base[r0 + 1] = d_clamped_relu2_strata(a1, clamp_scale, inv_clamp);
            }
        }
    } else if (w1_code == 9) {
        const size_t nib_bytes = (size_t)inter_dim * (size_t)(latent_dim >> 1);
        const float* x_row = latent_f32 + (int64_t)tok * latent_dim;
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= inter_dim) break;
            const float acc = dot_mxfp4_row_warp(w1_ptr + (int64_t)row * (latent_dim >> 1),
                                                 w1_ptr + nib_bytes + (int64_t)row * (latent_dim >> 5),
                                                 x_row, latent_dim, lane);
            if (lane == 0) out_base[row] = d_clamped_relu2_strata(acc, clamp_scale, inv_clamp);
        }
    } else {
        const int row_b = (latent_dim >> 8) * 102;
        const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)tok * (latent_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= inter_dim) break;
            const float acc = dot_s3k_row_warp(w1_ptr + (int64_t)row * row_b, x_row, latent_dim, lane);
            if (lane == 0) out_base[row] = d_clamped_relu2_strata(acc, clamp_scale, inv_clamp);
        }
    }
}

__global__ void __launch_bounds__(128, 4)
k_strata_moe_w2_tasks(const NcStrataMoeTask* __restrict__ tasks, int n_tasks,
                      const float* __restrict__ inter_f32,
                      const NcBlockQ8_1_G64* __restrict__ inter_q8,
                      float* __restrict__ latent_accum,
                      int latent_dim, int inter_dim) {
    const int task_i = blockIdx.y;
    if (task_i >= n_tasks) return;
    const uint8_t  w2_code = tasks[task_i].w2_code;
    const uint8_t* w2_ptr  = tasks[task_i].w2_ptr;
    const int      tok     = tasks[task_i].tok_idx;
    const float    wt      = tasks[task_i].weight;

    __shared__ uint2 s_e8p[256];
    if (w2_code == 7) load_e8p_shared(s_e8p);

    const int row0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + (threadIdx.x >> 5) * NC_STRATA_W2_ROWS_PER_WARP;
    const int lane = threadIdx.x & 31;
    if (row0 >= latent_dim) return;

    float* acc_base = latent_accum + (int64_t)tok * latent_dim;
    if (w2_code == 7) {
        const int row_b = (inter_dim >> 8) * 70;
        const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)task_i * (inter_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; r += 2) {
            const int r0 = row0 + r;
            if (r0 >= latent_dim) break;
            const bool has1 = (r0 + 1 < latent_dim);
            const uint8_t* rp0 = w2_ptr + (int64_t)r0 * row_b;
            const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
            float a0, a1;
            dot_e8p_2rows_warp_smem(rp0, rp1, x_row, s_e8p, inter_dim, lane, a0, a1);
            if (lane == 0) {
                atomicAdd(acc_base + r0, a0 * wt);
                if (has1) atomicAdd(acc_base + r0 + 1, a1 * wt);
            }
        }
    } else if (w2_code == 9) {
        const size_t nib_bytes = (size_t)latent_dim * (size_t)(inter_dim >> 1);
        const float* x_row = inter_f32 + (int64_t)task_i * inter_dim;
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= latent_dim) break;
            const float acc = dot_mxfp4_row_warp(w2_ptr + (int64_t)row * (inter_dim >> 1),
                                                 w2_ptr + nib_bytes + (int64_t)row * (inter_dim >> 5),
                                                 x_row, inter_dim, lane);
            if (lane == 0) atomicAdd(acc_base + row, acc * wt);
        }
    } else {
        const int row_b = (inter_dim >> 8) * 102;
        const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)task_i * (inter_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= latent_dim) break;
            const float acc = dot_s3k_row_warp(w2_ptr + (int64_t)row * row_b, x_row, inter_dim, lane);
            if (lane == 0) atomicAdd(acc_base + row, acc * wt);
        }
    }
}

// ============================================================================
// Mixed-Codec MoE Grouped Verify/Prefill (up to 8 tokens sharing 1 expert load!)
// 64 rows/block (16x amortized E8P LUT) + dedicated tc==1 fast path for verify!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
k_strata_moe_w1_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                        const int32_t* __restrict__ tok_ids,
                        const float* __restrict__ latent_f32,
                        const NcBlockQ8_1_G64* __restrict__ latent_q8,
                        float* __restrict__ inter_out,
                        int latent_dim, int inter_dim, float clamp_scale, float inv_clamp) {
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const uint8_t  w1_code   = groups[gi].w1_code;
    const uint8_t* w1_ptr    = groups[gi].w1_ptr;
    const int      tok_start = groups[gi].tok_start;
    const int      tc        = groups[gi].tok_count;

    __shared__ uint2 s_e8p[256];
    __shared__ int s_tidx[8];
    __shared__ float s_acc[4][8];
    if (threadIdx.x < 8) {
        s_tidx[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_ids[tok_start + threadIdx.x] : 0;
    }
    if (w1_code == 7) {
        s_e8p[threadIdx.x]       = c_nc_e8p_u2[threadIdx.x];
        s_e8p[threadIdx.x + 128] = c_nc_e8p_u2[threadIdx.x + 128];
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int row0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + wid * NC_STRATA_W1_ROWS_PER_WARP;
    const int lane = threadIdx.x & 31;

    if (tc == 1) {
        const int tok = s_tidx[0];
        float* out_base = inter_out + (int64_t)tok_start * inter_dim;
        if (w1_code == 7) {
            const int row_b = (latent_dim >> 8) * 70;
            const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)tok * (latent_dim >> 6);
            #pragma unroll 1
            for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; r += 2) {
                const int r0 = row0 + r;
                if (r0 >= inter_dim) break;
                const bool has1 = (r0 + 1 < inter_dim);
                const uint8_t* rp0 = w1_ptr + (int64_t)r0 * row_b;
                const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
                float a0, a1;
                dot_e8p_2rows_warp_smem(rp0, rp1, x_row, s_e8p, latent_dim, lane, a0, a1);
                if (lane == 0) {
                    out_base[r0] = d_clamped_relu2_strata(a0, clamp_scale, inv_clamp);
                    if (has1) out_base[r0 + 1] = d_clamped_relu2_strata(a1, clamp_scale, inv_clamp);
                }
            }
        } else {
            #pragma unroll 1
            for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; ++r) {
                const int row = row0 + r;
                if (row >= inter_dim) break;
                float acc = 0.0f;
                if (w1_code == 9) {
                    const size_t nib_bytes = (size_t)inter_dim * (size_t)(latent_dim >> 1);
                    acc = dot_mxfp4_row_warp(w1_ptr + (int64_t)row * (latent_dim >> 1),
                                             w1_ptr + nib_bytes + (int64_t)row * (latent_dim >> 5),
                                             latent_f32 + (int64_t)tok * latent_dim, latent_dim, lane);
                } else {
                    const int row_b = (latent_dim >> 8) * 102;
                    acc = dot_s3k_row_warp(w1_ptr + (int64_t)row * row_b,
                                           latent_q8 + (int64_t)tok * (latent_dim >> 6), latent_dim, lane);
                }
                if (lane == 0) out_base[row] = d_clamped_relu2_strata(acc, clamp_scale, inv_clamp);
            }
        }
        return;
    }

    if (tc == 2 && w1_code == 7) {
        const int n_sb = latent_dim >> 8;
        const int g64_stride = latent_dim >> 6;
        const int g = lane >> 3;
        const int in_g = (lane & 7) << 3;
        const NcBlockQ8_1_G64* x0 = latent_q8 + (int64_t)s_tidx[0] * g64_stride;
        const NcBlockQ8_1_G64* x1 = latent_q8 + (int64_t)s_tidx[1] * g64_stride;
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= inter_dim) break;
            const uint8_t* row_ptr = w1_ptr + (int64_t)row * n_sb * 70;
            float a0 = 0.0f, a1 = 0.0f;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 70;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint16_t v = __ldg(reinterpret_cast<const uint16_t*>(blk + 6) + lane);
                const uint2 mag = s_e8p[v & 0xFFu];
                const uint32_t sgn = v >> 8;
                const int w4_0 = swar_apply_signs4(mag.x, sgn);
                const int w4_1 = swar_apply_signs4(mag.y, sgn >> 4);
                const NcBlockQ8_1_G64* xb0 = x0 + s * 4 + g;
                const NcBlockQ8_1_G64* xb1 = x1 + s * 4 + g;
                const int2 q0 = *reinterpret_cast<const int2*>(xb0->qs + in_g);
                const int2 q1 = *reinterpret_cast<const int2*>(xb1->qs + in_g);
                int i0 = STRATA_DP4A(w4_1, q0.y, STRATA_DP4A(w4_0, q0.x, 0));
                int i1 = STRATA_DP4A(w4_1, q1.y, STRATA_DP4A(w4_0, q1.x, 0));
                a0 = fmaf((float)i0, eff * xb0->d, a0);
                a1 = fmaf((float)i1, eff * xb1->d, a1);
            }
            a0 = warp_sum32(a0);
            a1 = warp_sum32(a1);
            if (lane == 0) {
                inter_out[(int64_t)(tok_start + 0) * inter_dim + row] = d_clamped_relu2_strata(a0, clamp_scale, inv_clamp);
                inter_out[(int64_t)(tok_start + 1) * inter_dim + row] = d_clamped_relu2_strata(a1, clamp_scale, inv_clamp);
            }
        }
        return;
    }

    #pragma unroll 1
    for (int r = 0; r < NC_STRATA_W1_ROWS_PER_WARP; ++r) {
        const int row = row0 + r;
        if (row >= inter_dim) break;

        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        if (w1_code == 9) {
            const int n_blocks = latent_dim >> 5;
            const size_t nib_bytes = (size_t)inter_dim * (size_t)(latent_dim >> 1);
            const uint4* wp = reinterpret_cast<const uint4*>(w1_ptr + (int64_t)row * (latent_dim >> 1));
            const uint8_t* sp = w1_ptr + nib_bytes + (int64_t)row * n_blocks;
            for (int b = lane; b < n_blocks; b += 32) {
                const uint4 wv = __ldg(wp + b);
                const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(sp + b));
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const float4* xp4 = reinterpret_cast<const float4*>(latent_f32 + (int64_t)s_tidx[m] * latent_dim);
                        float bsum = dot_mxfp4_word8_f32(wv.x, xp4[b * 8 + 0], xp4[b * 8 + 1]);
                        bsum      += dot_mxfp4_word8_f32(wv.y, xp4[b * 8 + 2], xp4[b * 8 + 3]);
                        bsum      += dot_mxfp4_word8_f32(wv.z, xp4[b * 8 + 4], xp4[b * 8 + 5]);
                        bsum      += dot_mxfp4_word8_f32(wv.w, xp4[b * 8 + 6], xp4[b * 8 + 7]);
                        acc[m] = fmaf(bsum, sc, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) acc[m] = warp_sum32(acc[m]);
            }
        } else if (w1_code == 3) {
            const int n_sb = latent_dim >> 8;
            const int g64_stride = latent_dim >> 6;
            const uint8_t* row_ptr = w1_ptr + (int64_t)row * n_sb * 102;
            const int g = lane >> 3;
            const int in_g = (lane & 7) << 3;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 102;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint8_t* pl = blk + 6;
                const uint16_t lo16 = __ldg(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
                const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8;
                const uint32_t hb = __ldg(pl + 64 + g * 8 + (in_g >> 3));
                const int w4_0 = (int)((b0 & 3u)        | (((hb >> 0) & 1u) << 2))
                               | ((int)(((b0 >> 2) & 3u) | (((hb >> 1) & 1u) << 2)) << 8)
                               | ((int)(((b0 >> 4) & 3u) | (((hb >> 2) & 1u) << 2)) << 16)
                               | ((int)((b0 >> 6)        | (((hb >> 3) & 1u) << 2)) << 24);
                const int w4_1 = (int)((b1 & 3u)        | (((hb >> 4) & 1u) << 2))
                               | ((int)(((b1 >> 2) & 3u) | (((hb >> 5) & 1u) << 2)) << 8)
                               | ((int)(((b1 >> 4) & 3u) | (((hb >> 6) & 1u) << 2)) << 16)
                               | ((int)((b1 >> 6)        | (((hb >> 7) & 1u) << 2)) << 24);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const NcBlockQ8_1_G64* xbp = latent_q8 + (int64_t)s_tidx[m] * g64_stride + s * 4 + g;
                        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                        int isum = STRATA_DP4A(w4_0, x8.x, 0);
                        isum     = STRATA_DP4A(w4_1, x8.y, isum);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                        if ((lane & 7) == 0) acc[m] += eff * (xbp->d * (float)isum - 3.5f * xbp->s);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) {
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 8);
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
                }
            }
        } else {
            const int n_sb = latent_dim >> 8;
            const int g64_stride = latent_dim >> 6;
            const uint8_t* row_ptr = w1_ptr + (int64_t)row * n_sb * 70;
            const int g = lane >> 3;
            const int in_g = (lane & 7) << 3;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 70;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint16_t v = __ldg(reinterpret_cast<const uint16_t*>(blk + 6) + lane);
                const uint2 mag = s_e8p[v & 0xFFu];
                const uint32_t sgn = v >> 8;
                const int w4_0 = swar_apply_signs4(mag.x, sgn);
                const int w4_1 = swar_apply_signs4(mag.y, sgn >> 4);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const NcBlockQ8_1_G64* xbp = latent_q8 + (int64_t)s_tidx[m] * g64_stride + s * 4 + g;
                        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                        int isum = STRATA_DP4A(w4_0, x8.x, 0);
                        isum     = STRATA_DP4A(w4_1, x8.y, isum);
                        acc[m] += eff * xbp->d * (float)isum;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) acc[m] = warp_sum32(acc[m]);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) s_acc[wid][m] = acc[m];
        }
        __syncwarp();
        if (lane < tc) {
            inter_out[(int64_t)(tok_start + lane) * inter_dim + row] =
                d_clamped_relu2_strata(s_acc[wid][lane], clamp_scale, inv_clamp);
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128, 4)
k_strata_moe_w2_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                        const int32_t* __restrict__ tok_ids,
                        const float* __restrict__ tok_wts,
                        const float* __restrict__ inter_f32,
                        const NcBlockQ8_1_G64* __restrict__ inter_q8,
                        float* __restrict__ latent_accum,
                        int latent_dim, int inter_dim) {
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const uint8_t  w2_code   = groups[gi].w2_code;
    const uint8_t* w2_ptr    = groups[gi].w2_ptr;
    const int      tok_start = groups[gi].tok_start;
    const int      tc        = groups[gi].tok_count;

    __shared__ uint2 s_e8p[256];
    __shared__ int   s_tidx[8];
    __shared__ float s_twts[8];
    if (threadIdx.x < 8) {
        s_tidx[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_ids[tok_start + threadIdx.x] : 0;
        s_twts[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_wts[tok_start + threadIdx.x] : 0.0f;
    }
    if (w2_code == 7) {
        s_e8p[threadIdx.x]       = c_nc_e8p_u2[threadIdx.x];
        s_e8p[threadIdx.x + 128] = c_nc_e8p_u2[threadIdx.x + 128];
    }
    __syncthreads();

    const int row0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + (threadIdx.x >> 5) * NC_STRATA_W2_ROWS_PER_WARP;
    const int lane = threadIdx.x & 31;

    if (tc == 1) {
        float* acc_base = latent_accum + (int64_t)s_tidx[0] * latent_dim;
        const float wt = s_twts[0];
        if (w2_code == 7) {
            const int row_b = (inter_dim >> 8) * 70;
            const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)tok_start * (inter_dim >> 6);
            #pragma unroll 1
            for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; r += 2) {
                const int r0 = row0 + r;
                if (r0 >= latent_dim) break;
                const bool has1 = (r0 + 1 < latent_dim);
                const uint8_t* rp0 = w2_ptr + (int64_t)r0 * row_b;
                const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
                float a0, a1;
                dot_e8p_2rows_warp_smem(rp0, rp1, x_row, s_e8p, inter_dim, lane, a0, a1);
                if (lane == 0) {
                    atomicAdd(acc_base + r0, a0 * wt);
                    if (has1) atomicAdd(acc_base + r0 + 1, a1 * wt);
                }
            }
        } else {
            #pragma unroll 1
            for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; ++r) {
                const int row = row0 + r;
                if (row >= latent_dim) break;
                float acc = 0.0f;
                if (w2_code == 9) {
                    const size_t nib_bytes = (size_t)latent_dim * (size_t)(inter_dim >> 1);
                    acc = dot_mxfp4_row_warp(w2_ptr + (int64_t)row * (inter_dim >> 1),
                                             w2_ptr + nib_bytes + (int64_t)row * (inter_dim >> 5),
                                             inter_f32 + (int64_t)tok_start * inter_dim, inter_dim, lane);
                } else {
                    const int row_b = (inter_dim >> 8) * 102;
                    acc = dot_s3k_row_warp(w2_ptr + (int64_t)row * row_b,
                                           inter_q8 + (int64_t)tok_start * (inter_dim >> 6), inter_dim, lane);
                }
                if (lane == 0) atomicAdd(acc_base + row, acc * wt);
            }
        }
        return;
    }

    if (tc == 2 && w2_code == 7) {
        const int n_sb = inter_dim >> 8;
        const int g64_stride = inter_dim >> 6;
        const int g = lane >> 3;
        const int in_g = (lane & 7) << 3;
        const NcBlockQ8_1_G64* x0 = inter_q8 + (int64_t)(tok_start + 0) * g64_stride;
        const NcBlockQ8_1_G64* x1 = inter_q8 + (int64_t)(tok_start + 1) * g64_stride;
        float* acc0 = latent_accum + (int64_t)s_tidx[0] * latent_dim;
        float* acc1 = latent_accum + (int64_t)s_tidx[1] * latent_dim;
        const float wt0 = s_twts[0], wt1 = s_twts[1];
        #pragma unroll 1
        for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; ++r) {
            const int row = row0 + r;
            if (row >= latent_dim) break;
            const uint8_t* row_ptr = w2_ptr + (int64_t)row * n_sb * 70;
            float a0 = 0.0f, a1 = 0.0f;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 70;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint16_t v = __ldg(reinterpret_cast<const uint16_t*>(blk + 6) + lane);
                const uint2 mag = s_e8p[v & 0xFFu];
                const uint32_t sgn = v >> 8;
                const int w4_0 = swar_apply_signs4(mag.x, sgn);
                const int w4_1 = swar_apply_signs4(mag.y, sgn >> 4);
                const NcBlockQ8_1_G64* xb0 = x0 + s * 4 + g;
                const NcBlockQ8_1_G64* xb1 = x1 + s * 4 + g;
                const int2 q0 = *reinterpret_cast<const int2*>(xb0->qs + in_g);
                const int2 q1 = *reinterpret_cast<const int2*>(xb1->qs + in_g);
                int i0 = STRATA_DP4A(w4_1, q0.y, STRATA_DP4A(w4_0, q0.x, 0));
                int i1 = STRATA_DP4A(w4_1, q1.y, STRATA_DP4A(w4_0, q1.x, 0));
                a0 = fmaf((float)i0, eff * xb0->d, a0);
                a1 = fmaf((float)i1, eff * xb1->d, a1);
            }
            a0 = warp_sum32(a0);
            a1 = warp_sum32(a1);
            if (lane == 0) {
                atomicAdd(acc0 + row, a0 * wt0);
                atomicAdd(acc1 + row, a1 * wt1);
            }
        }
        return;
    }

    #pragma unroll 1
    for (int r = 0; r < NC_STRATA_W2_ROWS_PER_WARP; ++r) {
        const int row = row0 + r;
        if (row >= latent_dim) break;

        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        if (w2_code == 9) {
            const int n_blocks = inter_dim >> 5;
            const size_t nib_bytes = (size_t)latent_dim * (size_t)(inter_dim >> 1);
            const uint4* wp = reinterpret_cast<const uint4*>(w2_ptr + (int64_t)row * (inter_dim >> 1));
            const uint8_t* sp = w2_ptr + nib_bytes + (int64_t)row * n_blocks;
            for (int b = lane; b < n_blocks; b += 32) {
                const uint4 wv = __ldg(wp + b);
                const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(sp + b));
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const float4* xp4 = reinterpret_cast<const float4*>(inter_f32 + (int64_t)(tok_start + m) * inter_dim);
                        float bsum = dot_mxfp4_word8_f32(wv.x, xp4[b * 8 + 0], xp4[b * 8 + 1]);
                        bsum      += dot_mxfp4_word8_f32(wv.y, xp4[b * 8 + 2], xp4[b * 8 + 3]);
                        bsum      += dot_mxfp4_word8_f32(wv.z, xp4[b * 8 + 4], xp4[b * 8 + 5]);
                        bsum      += dot_mxfp4_word8_f32(wv.w, xp4[b * 8 + 6], xp4[b * 8 + 7]);
                        acc[m] = fmaf(bsum, sc, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) acc[m] = warp_sum32(acc[m]);
            }
        } else if (w2_code == 3) {
            const int n_sb = inter_dim >> 8;
            const int g64_stride = inter_dim >> 6;
            const uint8_t* row_ptr = w2_ptr + (int64_t)row * n_sb * 102;
            const int g = lane >> 3;
            const int in_g = (lane & 7) << 3;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 102;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint8_t* pl = blk + 6;
                const uint16_t lo16 = __ldg(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
                const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8;
                const uint32_t hb = __ldg(pl + 64 + g * 8 + (in_g >> 3));
                const int w4_0 = (int)((b0 & 3u)        | (((hb >> 0) & 1u) << 2))
                               | ((int)(((b0 >> 2) & 3u) | (((hb >> 1) & 1u) << 2)) << 8)
                               | ((int)(((b0 >> 4) & 3u) | (((hb >> 2) & 1u) << 2)) << 16)
                               | ((int)((b0 >> 6)        | (((hb >> 3) & 1u) << 2)) << 24);
                const int w4_1 = (int)((b1 & 3u)        | (((hb >> 4) & 1u) << 2))
                               | ((int)(((b1 >> 2) & 3u) | (((hb >> 5) & 1u) << 2)) << 8)
                               | ((int)(((b1 >> 4) & 3u) | (((hb >> 6) & 1u) << 2)) << 16)
                               | ((int)((b1 >> 6)        | (((hb >> 7) & 1u) << 2)) << 24);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const NcBlockQ8_1_G64* xbp = inter_q8 + (int64_t)(tok_start + m) * g64_stride + s * 4 + g;
                        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                        int isum = STRATA_DP4A(w4_0, x8.x, 0);
                        isum     = STRATA_DP4A(w4_1, x8.y, isum);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                        if ((lane & 7) == 0) acc[m] += eff * (xbp->d * (float)isum - 3.5f * xbp->s);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) {
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 8);
                    acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
                }
            }
        } else {
            const int n_sb = inter_dim >> 8;
            const int g64_stride = inter_dim >> 6;
            const uint8_t* row_ptr = w2_ptr + (int64_t)row * n_sb * 70;
            const int g = lane >> 3;
            const int in_g = (lane & 7) << 3;
            for (int s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row_ptr + s * 70;
                const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
                const uint16_t v = __ldg(reinterpret_cast<const uint16_t*>(blk + 6) + lane);
                const uint2 mag = s_e8p[v & 0xFFu];
                const uint32_t sgn = v >> 8;
                const int w4_0 = swar_apply_signs4(mag.x, sgn);
                const int w4_1 = swar_apply_signs4(mag.y, sgn >> 4);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < tc) {
                        const NcBlockQ8_1_G64* xbp = inter_q8 + (int64_t)(tok_start + m) * g64_stride + s * 4 + g;
                        const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                        int isum = STRATA_DP4A(w4_0, x8.x, 0);
                        isum     = STRATA_DP4A(w4_1, x8.y, isum);
                        acc[m] += eff * xbp->d * (float)isum;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) acc[m] = warp_sum32(acc[m]);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < tc) {
                    atomicAdd(&latent_accum[(int64_t)s_tidx[m] * latent_dim + row], acc[m] * s_twts[m]);
                }
            }
        }
    }
}

// Draft32K MXFP4 shortlist LM head (shared h[K] + register FP4 decode + 64 rows/block -> ~800 GB/s!)
__global__ void __launch_bounds__(128)
k_mxfp4_shortlist_head_m1(const __nv_bfloat16* __restrict__ h,
                          const uint8_t* __restrict__ w_packed,
                          const uint8_t* __restrict__ w_scales,
                          float* __restrict__ logits,
                          int N, int K) {
    __shared__ float s_h[3072];
    const bool use_smem = (K <= 3072);
    if (use_smem) {
        for (int i = threadIdx.x; i < K; i += 128) {
            s_h[i] = __bfloat162float(__ldg(h + i));
        }
        __syncthreads();
    }

    const int row0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
    const int lane = threadIdx.x & 31;
    const int n_blocks = K >> 5;

    for (int r = 0; r < 16; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const uint4* wp = reinterpret_cast<const uint4*>(w_packed + (int64_t)row * (K >> 1));
        const uint8_t* sp = w_scales + (int64_t)row * n_blocks;
        float acc = 0.0f;
        if (use_smem) {
            const float4* hp4 = reinterpret_cast<const float4*>(s_h);
            for (int b = lane; b < n_blocks; b += 32) {
                const uint4 wv = __ldg(wp + b);
                const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(sp + b));
                float bsum = dot_mxfp4_word8_f32(wv.x, hp4[b * 8 + 0], hp4[b * 8 + 1]);
                bsum      += dot_mxfp4_word8_f32(wv.y, hp4[b * 8 + 2], hp4[b * 8 + 3]);
                bsum      += dot_mxfp4_word8_f32(wv.z, hp4[b * 8 + 4], hp4[b * 8 + 5]);
                bsum      += dot_mxfp4_word8_f32(wv.w, hp4[b * 8 + 6], hp4[b * 8 + 7]);
                acc = fmaf(bsum, sc, acc);
            }
        } else {
            for (int b = lane; b < n_blocks; b += 32) {
                const uint4 wv = __ldg(wp + b);
                const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(sp + b));
                const __nv_bfloat16* hp = h + b * 32;
                const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                float bsum = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t word = words[wi];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        bsum = fmaf(d_e2m1_2x_reg(word >> (j * 4)), __bfloat162float(__ldg(hp + wi * 8 + j)), bsum);
                    }
                }
                acc = fmaf(bsum, sc, acc);
            }
        }
        acc = warp_sum32(acc);
        if (lane == 0) logits[row] = acc;
    }
}

__global__ void k_dmtp5_add_bias_bf16(__nv_bfloat16* __restrict__ y,
                                      const __nv_bfloat16* __restrict__ delta,
                                      const float* __restrict__ pos_emb,
                                      int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        y[i] = __float2bfloat16(__bfloat162float(y[i]) + __bfloat162float(delta[i]) + pos_emb[i]);
    }
}

__global__ void k_lookup_i32_scalar(const int32_t* __restrict__ table,
                                    const int32_t* __restrict__ idx_ptr,
                                    int32_t* __restrict__ out_ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_ptr = table[*idx_ptr];
    }
}

// ============================================================================
// Fused BF16 Tensor-Core WMMA Prefill Kernels for .strata (MXFP4, S3_K, S2_E8P)
// Reads each expert's compressed weights ONCE for up to 64 tokens!
// ============================================================================
__global__ void __launch_bounds__(128)
k_strata_f32_to_bf16_and_fwht128(const float* __restrict__ x_f32,
                                 __nv_bfloat16* __restrict__ out_plain,
                                 __nv_bfloat16* __restrict__ out_fwht,
                                 int n_blk128) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= n_blk128) return;
    const int lane = threadIdx.x & 31;
    const float* src = x_f32 + (int64_t)blk * 128;
    float v0 = __ldg(src + lane + 0);
    float v1 = __ldg(src + lane + 32);
    float v2 = __ldg(src + lane + 64);
    float v3 = __ldg(src + lane + 96);
    __nv_bfloat16* dp = out_plain + (int64_t)blk * 128;
    dp[lane + 0]  = __float2bfloat16(v0);
    dp[lane + 32] = __float2bfloat16(v1);
    dp[lane + 64] = __float2bfloat16(v2);
    dp[lane + 96] = __float2bfloat16(v3);
    warp_fwht128_4(lane, v0, v1, v2, v3);
    __nv_bfloat16* df = out_fwht + (int64_t)blk * 128;
    df[lane + 0]  = __float2bfloat16(v0);
    df[lane + 32] = __float2bfloat16(v1);
    df[lane + 64] = __float2bfloat16(v2);
    df[lane + 96] = __float2bfloat16(v3);
}

__global__ void __launch_bounds__(128)
k_strata_bf16_fwht128(const __nv_bfloat16* __restrict__ in_bf16,
                      __nv_bfloat16* __restrict__ out_fwht,
                      int n_blk128) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= n_blk128) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* src = in_bf16 + (int64_t)blk * 128;
    float v0 = __bfloat162float(__ldg(src + lane + 0));
    float v1 = __bfloat162float(__ldg(src + lane + 32));
    float v2 = __bfloat162float(__ldg(src + lane + 64));
    float v3 = __bfloat162float(__ldg(src + lane + 96));
    warp_fwht128_4(lane, v0, v1, v2, v3);
    __nv_bfloat16* df = out_fwht + (int64_t)blk * 128;
    df[lane + 0]  = __float2bfloat16(v0);
    df[lane + 32] = __float2bfloat16(v1);
    df[lane + 64] = __float2bfloat16(v2);
    df[lane + 96] = __float2bfloat16(v3);
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void d_load_strata_w_tile32(
    uint8_t code, const uint8_t* __restrict__ w_ptr,
    const uint2 s_e8p[256], __nv_bfloat16 s_W[32][32],
    int row0, int out_dim, int in_dim, int blk, int tid) {
    const int rr   = tid >> 1;  // 0..31
    const int half = tid & 1;   // 0..1 (16 weights/thread)
    const int gr   = row0 + rr;
    if (gr >= out_dim) {
        *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 0]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
        return;
    }
    if (code == 9) {
        const int n_blocks = in_dim >> 5;
        const size_t nib_bytes = (size_t)out_dim * (size_t)(in_dim >> 1);
        const uint8_t* wp = w_ptr + (int64_t)gr * (in_dim >> 1) + blk * 16 + half * 8;
        const float sc_half = 0.5f * ue8m0_to_f32_dev(__ldg(w_ptr + nib_bytes + (int64_t)gr * n_blocks + blk));
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(wp));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            s_W[rr][half * 16 + 0 + b] = __float2bfloat16(d_e2m1_2x_reg(w2.x >> (b * 4)) * sc_half);
            s_W[rr][half * 16 + 8 + b] = __float2bfloat16(d_e2m1_2x_reg(w2.y >> (b * 4)) * sc_half);
        }
    } else if (code == 3) {
        const int n_sb = in_dim >> 8;
        const int sb   = blk >> 3;
        const int sub  = (blk >> 1) & 3;
        const int in_g = ((blk & 1) << 5) + (half << 4);
        const uint8_t* sblk = w_ptr + ((int64_t)gr * n_sb + sb) * 102;
        const float eff = ld_fp16_u16_aligned(sblk) * ((float)__ldg(sblk + 2 + sub) * (1.0f / 255.0f));
        const uint8_t* pl = sblk + 6;
        const uint16_t* p16_lo = reinterpret_cast<const uint16_t*>(pl + sub * 16 + (in_g >> 2));
        const uint32_t lo32 = (uint32_t)__ldg(p16_lo) | ((uint32_t)__ldg(p16_lo + 1) << 16);
        const uint32_t hi16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(pl + 64 + sub * 8 + (in_g >> 3)));
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t q = ((lo32 >> (j * 2)) & 3u) | (((hi16 >> j) & 1u) << 2);
            s_W[rr][half * 16 + j] = __float2bfloat16(((float)q - 3.5f) * eff);
        }
    } else {
        const int n_sb = in_dim >> 8;
        const int sb   = blk >> 3;
        const int sub  = (blk >> 1) & 3;
        const int l0   = ((blk & 1) << 2) + (half << 1);
        const uint8_t* sblk = w_ptr + ((int64_t)gr * n_sb + sb) * 70;
        const float eff = ld_fp16_u16_aligned(sblk) * ((float)__ldg(sblk + 2 + sub) * (1.0f / 255.0f));
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(sblk + 6) + sub * 8 + l0;
        const uint32_t v0 = __ldg(p16);
        const uint32_t v1 = __ldg(p16 + 1);
        const uint2 m0 = s_e8p[v0 & 0xFFu];
        const uint2 m1 = s_e8p[v1 & 0xFFu];
        const int w0a = swar_apply_signs4(m0.x, v0 >> 8);
        const int w0b = swar_apply_signs4(m0.y, v0 >> 12);
        const int w1a = swar_apply_signs4(m1.x, v1 >> 8);
        const int w1b = swar_apply_signs4(m1.y, v1 >> 12);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_W[rr][half * 16 + 0  + j] = __float2bfloat16((float)(int8_t)((w0a >> (j * 8)) & 0xFF) * eff);
            s_W[rr][half * 16 + 4  + j] = __float2bfloat16((float)(int8_t)((w0b >> (j * 8)) & 0xFF) * eff);
            s_W[rr][half * 16 + 8  + j] = __float2bfloat16((float)(int8_t)((w1a >> (j * 8)) & 0xFF) * eff);
            s_W[rr][half * 16 + 12 + j] = __float2bfloat16((float)(int8_t)((w1b >> (j * 8)) & 0xFF) * eff);
        }
    }
}
#endif

__global__ void __launch_bounds__(64)
k_strata_tc_w1_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                       const int32_t* __restrict__ tok_ids,
                       const __nv_bfloat16* __restrict__ latent_bf16,
                       const __nv_bfloat16* __restrict__ latent_fwht_bf16,
                       __nv_bfloat16* __restrict__ inter_bf16,
                       int latent_dim, int inter_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const uint8_t  w1_code   = groups[gi].w1_code;
    const uint8_t* w1_ptr    = groups[gi].w1_ptr;
    const int      tok_start = groups[gi].tok_start;
    const int      cnt       = groups[gi].tok_count;
    const int      row0      = blockIdx.x * 32;
    const int      tid       = threadIdx.x;
    const int      wid       = tid >> 5;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ uint2 s_e8p[256];
    __shared__ int32_t  s_toks[64];
    if (tid < cnt) s_toks[tid] = tok_ids[tok_start + tid];
    if (w1_code == 7) {
        #pragma unroll
        for (int i = tid; i < 256; i += 64) s_e8p[i] = c_nc_e8p_u2[i];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float         s_C[16][32];

    const __nv_bfloat16* x_src = (w1_code == 9) ? latent_bf16 : latent_fwht_bf16;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = __ldg(reinterpret_cast<const uint4*>(
                        x_src + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            d_load_strata_w_tile32(w1_code, w1_ptr, s_e8p, s_W, row0, inter_dim, latent_dim, blk, tid);
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_bf16[(int64_t)(tok_start + t0 + r) * inter_dim + row0 + c] =
                    __float2bfloat16(d_clamped_relu2_strata(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#else
    (void)groups; (void)n_groups; (void)tok_ids; (void)latent_bf16; (void)latent_fwht_bf16;
    (void)inter_bf16; (void)latent_dim; (void)inter_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(64)
k_strata_tc_w2_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                       const int32_t* __restrict__ tok_ids,
                       const float* __restrict__ tok_wts,
                       const __nv_bfloat16* __restrict__ inter_bf16,
                       const __nv_bfloat16* __restrict__ inter_fwht_bf16,
                       float* __restrict__ latent_accum,
                       int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const uint8_t  w2_code   = groups[gi].w2_code;
    const uint8_t* w2_ptr    = groups[gi].w2_ptr;
    const int      tok_start = groups[gi].tok_start;
    const int      cnt       = groups[gi].tok_count;
    const int      row0      = blockIdx.x * 32;
    const int      tid       = threadIdx.x;
    const int      wid       = tid >> 5;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ uint2 s_e8p[256];
    __shared__ int32_t  s_toks[64];
    __shared__ float    s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = tok_ids[tok_start + tid];
        s_wts[tid]  = tok_wts[tok_start + tid];
    }
    if (w2_code == 7) {
        #pragma unroll
        for (int i = tid; i < 256; i += 64) s_e8p[i] = c_nc_e8p_u2[i];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float         s_C[16][32];

    const __nv_bfloat16* x_src = (w2_code == 9) ? inter_bf16 : inter_fwht_bf16;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = __ldg(reinterpret_cast<const uint4*>(
                        x_src + (int64_t)(tok_start + t0 + r) * inter_dim + blk * 32 + c));
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            d_load_strata_w_tile32(w2_code, w2_ptr, s_e8p, s_W, row0, latent_dim, inter_dim, blk, tid);
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void)groups; (void)n_groups; (void)tok_ids; (void)tok_wts; (void)inter_bf16; (void)inter_fwht_bf16;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

}  // namespace

void nc_strata_upload_e8p_table(const uint8_t* h_table, int dev_id) {
    if (!h_table) return;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(dev_id);
    cudaMemcpyToSymbol(c_nc_e8p_u2, h_table, 2048);
    cudaSetDevice(prev);
}

void nc_fwht128_quant_q8_1_bf16_gpu(const __nv_bfloat16* x, NcBlockQ8_1_G64* out, int T, int K,
                                    cudaStream_t stream, bool do_fwht128) {
    const int n_blk128 = T * (K >> 7);
    const int grid = (n_blk128 + 3) / 4;
    k_fwht128_quant_q8_1<__nv_bfloat16><<<grid, 128, 0, stream>>>(x, out, n_blk128, do_fwht128);
}

void nc_fwht128_quant_q8_1_f32_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K,
                                   cudaStream_t stream, bool do_fwht128) {
    const int n_blk128 = T * (K >> 7);
    const int grid = (n_blk128 + 3) / 4;
    k_fwht128_quant_q8_1<float><<<grid, 128, 0, stream>>>(x, out, n_blk128, do_fwht128);
}

void nc_s8k_dequant_fwht128_bf16_gpu(const uint8_t* src, __nv_bfloat16* dst, int N, int K,
                                     bool do_fwht128, cudaStream_t stream) {
    const int total_blk128 = N * (K >> 7);
    const int grid = (total_blk128 + 3) / 4;
    k_s8k_dequant_fwht128_bf16<<<grid, 128, 0, stream>>>(src, dst, N, K, do_fwht128);
}

void nc_s8k_linear_gpu(cublasHandle_t handle,
                       const __nv_bfloat16* A, const NcLinearWeight& W,
                       __nv_bfloat16* C, int M,
                       __nv_bfloat16* scratch, uint8_t* act_scratch,
                       cudaStream_t stream, size_t scratch_elems) {
    if (M <= 6 && act_scratch != nullptr) {
        auto* x_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
        nc_fwht128_quant_q8_1_bf16_gpu(A, x_q8, M, W.K, stream, W.fwht128);
        if (M == 1 && W.N >= 64) {
            k_s8k_gemv_dp4a_m1_r2<__nv_bfloat16><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 2 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 3 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 3><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else {
            const int blocks = (W.N + 3) / 4;
            if (M == 1)      k_s8k_gemv_dp4a_multi<__nv_bfloat16, 1><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, 1, W.N, W.K);
            else if (M <= 4) k_s8k_gemv_dp4a_multi<__nv_bfloat16, 4><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, M, W.N, W.K);
            else             k_s8k_gemv_dp4a_multi<__nv_bfloat16, 6><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, M, W.N, W.K);
        }
        return;
    }
    const size_t total = (size_t)W.N * (size_t)W.K;
    if (scratch != nullptr && (scratch_elems == 0 || scratch_elems >= total)) {
        nc_s8k_dequant_fwht128_bf16_gpu(W.raw, scratch, W.N, W.K, W.fwht128, stream);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        return;
    }
    auto* x_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
    const int blocks = (W.N + 3) / 4;
    for (int m = 0; m < M; m += 6) {
        const int mc = (M - m < 6) ? (M - m) : 6;
        nc_fwht128_quant_q8_1_bf16_gpu(A + (int64_t)m * W.K, x_q8, mc, W.K, stream, W.fwht128);
        k_s8k_gemv_dp4a_multi<__nv_bfloat16, 6><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C + (int64_t)m * W.N, mc, W.N, W.K);
    }
}

void nc_s8k_linear_f32_gpu(cublasHandle_t handle,
                           const __nv_bfloat16* A, const NcLinearWeight& W,
                           float* C, int M,
                           __nv_bfloat16* scratch, uint8_t* act_scratch,
                           cudaStream_t stream, size_t scratch_elems) {
    if (M <= 6 && act_scratch != nullptr) {
        auto* x_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
        nc_fwht128_quant_q8_1_bf16_gpu(A, x_q8, M, W.K, stream, W.fwht128);
        if (M == 1 && W.N >= 64) {
            k_s8k_gemv_dp4a_m1_r2<float><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 2 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 3 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 3><<<(W.N + 7) / 8, 128, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else {
            const int blocks = (W.N + 3) / 4;
            if (M == 1)      k_s8k_gemv_dp4a_multi<float, 1><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, 1, W.N, W.K);
            else if (M <= 4) k_s8k_gemv_dp4a_multi<float, 4><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, M, W.N, W.K);
            else             k_s8k_gemv_dp4a_multi<float, 6><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C, M, W.N, W.K);
        }
        return;
    }
    const size_t total = (size_t)W.N * (size_t)W.K;
    if (scratch != nullptr && (scratch_elems == 0 || scratch_elems >= total)) {
        nc_s8k_dequant_fwht128_bf16_gpu(W.raw, scratch, W.N, W.K, W.fwht128, stream);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        return;
    }
    auto* x_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
    const int blocks = (W.N + 3) / 4;
    for (int m = 0; m < M; m += 6) {
        const int mc = (M - m < 6) ? (M - m) : 6;
        nc_fwht128_quant_q8_1_bf16_gpu(A + (int64_t)m * W.K, x_q8, mc, W.K, stream, W.fwht128);
        k_s8k_gemv_dp4a_multi<float, 6><<<blocks, 128, 0, stream>>>(W.raw, x_q8, C + (int64_t)m * W.N, mc, W.N, W.K);
    }
}

void nc_strata_moe_tasks_gpu(const NcStrataMoeTask* d_tasks, int n_tasks,
                             const float* latent_f32, const NcBlockQ8_1_G64* latent_q8,
                             float* inter_f32, NcBlockQ8_1_G64* inter_q8,
                             float* latent_accum,
                             int latent_dim, int inter_dim, float clamp_scale,
                             bool any_w2_fwht, cudaStream_t stream) {
    if (n_tasks <= 0) return;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    dim3 g1((inter_dim + NC_STRATA_W1_ROWS_PER_BLK - 1) / NC_STRATA_W1_ROWS_PER_BLK, n_tasks);
    k_strata_moe_w1_tasks<<<g1, 128, 0, stream>>>(
        d_tasks, n_tasks, latent_f32, latent_q8, inter_f32, latent_dim, inter_dim, clamp_scale, inv_clamp);
    if (any_w2_fwht) {
        nc_fwht128_quant_q8_1_f32_gpu(inter_f32, inter_q8, n_tasks, inter_dim, stream);
    }
    dim3 g2((latent_dim + NC_STRATA_W2_ROWS_PER_BLK - 1) / NC_STRATA_W2_ROWS_PER_BLK, n_tasks);
    k_strata_moe_w2_tasks<<<g2, 128, 0, stream>>>(
        d_tasks, n_tasks, inter_f32, inter_q8, latent_accum, latent_dim, inter_dim);
}

void nc_strata_moe_grouped_gpu(const NcStrataMoeGroup* d_groups, int n_groups, int total_tasks,
                               const int32_t* d_tok_ids, const float* d_tok_wts,
                               const float* latent_f32, const NcBlockQ8_1_G64* latent_q8,
                               float* inter_f32, NcBlockQ8_1_G64* inter_q8,
                               float* latent_accum,
                               int latent_dim, int inter_dim, float clamp_scale,
                               bool any_w2_fwht, cudaStream_t stream,
                               int T, __nv_bfloat16* latent_bf16, bool use_tc,
                               bool skip_lat_prep) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
#if defined(STRATA_USE_HIP)
    use_tc = false;
#endif
    if (use_tc && T > 0 && latent_bf16 != nullptr && inter_q8 != nullptr &&
        (latent_dim & 127) == 0 && (inter_dim & 127) == 0) {
        auto* lat_fwht_bf16 = reinterpret_cast<__nv_bfloat16*>(inter_q8);
        if (!skip_lat_prep) {
            const int n_lat_blk = T * (latent_dim >> 7);
            k_strata_f32_to_bf16_and_fwht128<<<(n_lat_blk + 3) / 4, 128, 0, stream>>>(
                latent_f32, latent_bf16, lat_fwht_bf16, n_lat_blk);
        }

        auto* inter_bf16      = reinterpret_cast<__nv_bfloat16*>(inter_f32);
        auto* inter_fwht_bf16 = inter_bf16 + (size_t)total_tasks * (size_t)inter_dim;
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_strata_tc_w1_grouped<<<g1, 64, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, latent_bf16, lat_fwht_bf16, inter_bf16,
            latent_dim, inter_dim, clamp_scale, inv_clamp);
        if (any_w2_fwht) {
            const int n_int_blk = total_tasks * (inter_dim >> 7);
            k_strata_bf16_fwht128<<<(n_int_blk + 3) / 4, 128, 0, stream>>>(
                inter_bf16, inter_fwht_bf16, n_int_blk);
        }
        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_strata_tc_w2_grouped<<<g2, 64, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, d_tok_wts, inter_bf16, inter_fwht_bf16,
            latent_accum, latent_dim, inter_dim);
        return;
    }

    dim3 g1((inter_dim + NC_STRATA_W1_ROWS_PER_BLK - 1) / NC_STRATA_W1_ROWS_PER_BLK, n_groups);
    k_strata_moe_w1_grouped<<<g1, 128, 0, stream>>>(
        d_groups, n_groups, d_tok_ids, latent_f32, latent_q8, inter_f32, latent_dim, inter_dim, clamp_scale, inv_clamp);
    if (any_w2_fwht) {
        nc_fwht128_quant_q8_1_f32_gpu(inter_f32, inter_q8, total_tasks, inter_dim, stream);
    }
    dim3 g2((latent_dim + NC_STRATA_W2_ROWS_PER_BLK - 1) / NC_STRATA_W2_ROWS_PER_BLK, n_groups);
    k_strata_moe_w2_grouped<<<g2, 128, 0, stream>>>(
        d_groups, n_groups, d_tok_ids, d_tok_wts, inter_f32, inter_q8, latent_accum, latent_dim, inter_dim);
}

void nc_mxfp4_shortlist_argmax_gpu(const __nv_bfloat16* h,
                                   const uint8_t* w_packed, const uint8_t* w_scales,
                                   const int32_t* d_ids,
                                   float* d_logits, int N, int K,
                                   int32_t* d_out_id, float* d_out_val,
                                   cudaStream_t stream) {
    k_mxfp4_shortlist_head_m1<<<(N + 63) / 64, 128, 0, stream>>>(h, w_packed, w_scales, d_logits, N, K);
    nc_argmax_f32(d_logits, N, d_out_id, d_out_val, stream);
    k_lookup_i32_scalar<<<1, 1, 0, stream>>>(d_ids, d_out_id, d_out_id);
}

void nc_dmtp5_add_bias_bf16_gpu(__nv_bfloat16* y, const __nv_bfloat16* delta, const float* pos_emb,
                                int H, cudaStream_t stream) {
    k_dmtp5_add_bias_bf16<<<(H + 255) / 256, 256, 0, stream>>>(y, delta, pos_emb, H);
}


}  // namespace strata::nemochonk
