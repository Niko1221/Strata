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

__device__ __forceinline__ uint4 strata_ld_cs_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint2 strata_ld_cs_u2(const uint2* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint2 z;
    asm("ld.global.cs.v2.u32 {%0,%1},[%2];"
        : "=r"(z.x), "=r"(z.y)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

__device__ __forceinline__ uint16_t strata_ld_cs_u16(const uint16_t* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint16_t z;
    asm("ld.global.cs.u16 %0,[%1];" : "=h"(z) : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t strata_prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
    return v;
}
#endif

__device__ __forceinline__ float2 strata_bf162_to_f32x2(uint32_t packed) {
    return make_float2(__uint_as_float(packed << 16), __uint_as_float(packed & 0xffff0000u));
}

__device__ __forceinline__ uint32_t strata_f32x2_to_bf162_bits(float a, float b) {
    const __nv_bfloat16 ba = __float2bfloat16(a);
    const __nv_bfloat16 bb = __float2bfloat16(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return (uint32_t)ra | ((uint32_t)rb << 16);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
[[maybe_unused]] __device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

// Exact 3-instruction prmt.b32 branchless E2M1 -> 2*BF16 LUT dot product with 8 BF16 activations.
__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8_strata(uint32_t packed, uint4 xv) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    float s = 0.0f;
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = packed >> (16 * j);
        const uint32_t k = n & 0x7777u;
        const uint32_t lo = strata_prmt_u32(0x40008000u, 0x4000c080u, k);
        uint32_t hi = strata_prmt_u32(0x40403f00u, 0x41414040u, k);
        const uint32_t sign = strata_prmt_u32(0x80808080u, 0x80808080u, n);
        hi |= (sign << 1) & 0x80808080u;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p = __byte_perm(lo, hi, u ? 0x7362u : 0x5140u);
            const uint32_t b = xw[2 * j + u];
            s = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), s);
            s = fmaf(__uint_as_float(p & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
        }
    }
    return s;
#else
    float2 x0 = strata_bf162_to_f32x2(xv.x);
    float2 x1 = strata_bf162_to_f32x2(xv.y);
    float2 x2 = strata_bf162_to_f32x2(xv.z);
    float2 x3 = strata_bf162_to_f32x2(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
#endif
}

__device__ __forceinline__ void decode4_mxfp4_scaled_strata(uint32_t p16, float sc_half,
                                                            float& w0, float& w1, float& w2, float& w3) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    const uint32_t k0 = p16 & 0x7777u;
    const uint32_t lo0 = strata_prmt_u32(0x40008000u, 0x4000c080u, k0);
    uint32_t hi0 = strata_prmt_u32(0x40403f00u, 0x41414040u, k0);
    hi0 |= (strata_prmt_u32(0x80808080u, 0x80808080u, p16) << 1) & 0x80808080u;
    const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
    const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
    w0 = __uint_as_float(p01 << 16)         * sc_half;
    w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
    w2 = __uint_as_float(p23 << 16)         * sc_half;
    w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
#else
    w0 = d_e2m1_2x_reg(p16)       * sc_half;
    w1 = d_e2m1_2x_reg(p16 >> 4)  * sc_half;
    w2 = d_e2m1_2x_reg(p16 >> 8)  * sc_half;
    w3 = d_e2m1_2x_reg(p16 >> 12) * sc_half;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void decode8_mxfp4_scaled_strata(uint32_t p, float sc_half,
                                                            float& w0, float& w1, float& w2, float& w3,
                                                            float& w4, float& w5, float& w6, float& w7) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    const uint32_t k0 = p & 0x7777u;
    const uint32_t lo0 = strata_prmt_u32(0x40008000u, 0x4000c080u, k0);
    uint32_t hi0 = strata_prmt_u32(0x40403f00u, 0x41414040u, k0);
    hi0 |= (strata_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
    const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
    const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
    const uint32_t n1 = p >> 16;
    const uint32_t k1 = n1 & 0x7777u;
    const uint32_t lo1 = strata_prmt_u32(0x40008000u, 0x4000c080u, k1);
    uint32_t hi1 = strata_prmt_u32(0x40403f00u, 0x41414040u, k1);
    hi1 |= (strata_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
    const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
    const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
    w0 = __uint_as_float(p01 << 16)         * sc_half;
    w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
    w2 = __uint_as_float(p23 << 16)         * sc_half;
    w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
    w4 = __uint_as_float(p45 << 16)         * sc_half;
    w5 = __uint_as_float(p45 & 0xffff0000u) * sc_half;
    w6 = __uint_as_float(p67 << 16)         * sc_half;
    w7 = __uint_as_float(p67 & 0xffff0000u) * sc_half;
#else
    w0 = d_e2m1_2x_reg(p)       * sc_half;
    w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
    w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
    w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
    w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
    w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
    w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
    w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
}

__device__ __forceinline__ float subwarp16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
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

[[maybe_unused]] __device__ __forceinline__ float d_clamped_relu2_strata(float x, float clamp_scale, float inv_clamp) {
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

// Load 8 consecutive bytes from a 2-byte aligned address using 2 or 3 parallel L1-cached 32-bit LDGs (875 GB/s on S8_K).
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

// In-register 128-point normalized Sylvester Hadamard across 1 warp in contiguous layout
// (lane holds [4*lane+0, 4*lane+1, 4*lane+2, 4*lane+3]). Exact same butterfly bit order b0..b6 as warp_fwht128_4.
__device__ __forceinline__ void warp_fwht128_4_contig(int lane, float& y0, float& y1, float& y2, float& y3) {
    {
        const float a0 = y0 + y1, a1 = y0 - y1;
        const float a2 = y2 + y3, a3 = y2 - y3;
        y0 = a0 + a2; y2 = a0 - a2;
        y1 = a1 + a3; y3 = a1 - a3;
    }
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, stride);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, stride);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, stride);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, stride);
        const bool hi = (lane & stride) != 0;
        y0 = hi ? (o0 - y0) : (y0 + o0);
        y1 = hi ? (o1 - y1) : (y1 + o1);
        y2 = hi ? (o2 - y2) : (y2 + o2);
        y3 = hi ? (o3 - y3) : (y3 + o3);
    }
    constexpr float kNorm = 0.08838834764831845f;
    y0 *= kNorm; y1 *= kNorm; y2 *= kNorm; y3 *= kNorm;
}

// Quantize 128 contiguous floats across 1 warp ([4*lane+0..3]) into 2 Q8_1_G64 blocks with coalesced 32-bit stores.
__device__ __forceinline__ void quantize_half64_contig_to_q8_1(int lane, float y0, float y1, float y2, float y3,
                                                               NcBlockQ8_1_G64* dst2) {
    const int half = lane >> 4;
    const int sub  = lane & 15;
    const float amax = subwarp16_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    const bool live = (amax >= 1e-30f);
    const float d     = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * inv_d)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * inv_d)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * inv_d)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * inv_d)));
    const float s_tot = subwarp16_sum((float)(q0 + q1 + q2 + q3) * d);
    const uint32_t packed4 =
        ((uint32_t)(uint8_t)(int8_t)q0)       |
        ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
        ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
        ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(dst2[half].qs)[sub] = packed4;
    if (sub == 0) {
        dst2[half].d = d;
        dst2[half].s = s_tot;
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
    if constexpr (sizeof(InT) == 2) {
        const uint2 b4 = reinterpret_cast<const uint2*>(xb)[lane];
        const float2 v01 = strata_bf162_to_f32x2(b4.x);
        const float2 v23 = strata_bf162_to_f32x2(b4.y);
        float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
        if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out + (int64_t)blk * 2);
    } else {
        const float4 f4 = reinterpret_cast<const float4*>(xb)[lane];
        float y0 = f4.x, y1 = f4.y, y2 = f4.z, y3 = f4.w;
        if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out + (int64_t)blk * 2);
    }
}

// Skip MXFP4 (code==9) experts that never read inter_q8 (saves 35% work on Compact, 85% on Ultra!).
__global__ void __launch_bounds__(128, 4)
k_fwht128_quant_q8_1_tasks(const NcStrataMoeTask* __restrict__ tasks, int n_tasks,
                           const __nv_bfloat16* __restrict__ inter_bf16,
                           NcBlockQ8_1_G64* __restrict__ inter_q8,
                           int blks_per_row) {
    const int task_i = blockIdx.y;
    if (task_i >= n_tasks || tasks[task_i].w2_code == 9) return;
    const int b_local = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b_local >= blks_per_row) return;
    const int blk  = task_i * blks_per_row + b_local;
    const int lane = threadIdx.x & 31;
    const uint2 b4 = reinterpret_cast<const uint2*>(inter_bf16 + (int64_t)blk * 128)[lane];
    const float2 v01 = strata_bf162_to_f32x2(b4.x);
    const float2 v23 = strata_bf162_to_f32x2(b4.y);
    float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
    warp_fwht128_4_contig(lane, y0, y1, y2, y3);
    quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, inter_q8 + (int64_t)blk * 2);
}

__global__ void __launch_bounds__(128, 4)
k_fwht128_quant_q8_1_groups(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                            const __nv_bfloat16* __restrict__ inter_bf16,
                            NcBlockQ8_1_G64* __restrict__ inter_q8,
                            int blks_per_row) {
    const int gi = blockIdx.y;
    if (gi >= n_groups || groups[gi].w2_code == 9) return;
    const int b_local = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b_local >= blks_per_row) return;
    const int tok_start = groups[gi].tok_start;
    const int tc        = groups[gi].tok_count;
    const int lane      = threadIdx.x & 31;
    for (int m = 0; m < tc; ++m) {
        const int blk = (tok_start + m) * blks_per_row + b_local;
        const uint2 b4 = reinterpret_cast<const uint2*>(inter_bf16 + (int64_t)blk * 128)[lane];
        const float2 v01 = strata_bf162_to_f32x2(b4.x);
        const float2 v23 = strata_bf162_to_f32x2(b4.y);
        float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
        warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, inter_q8 + (int64_t)blk * 2);
    }
}

__device__ __forceinline__ float4 strata_ld_cv_f4(const float4* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
#else
    const volatile float* p = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(p[0], p[1], p[2], p[3]);
#endif
}

// Fused BF16 -> FP32 + FWHT128/Q8_1 + optional zeroing of latent_accum + optional mapped host D2H write (bit-exact).
__global__ void __launch_bounds__(128, 4)
k_strata_bf16_to_f32_and_fwht128_q8(const __nv_bfloat16* __restrict__ x,
                                    float* __restrict__ out_f32,
                                    NcBlockQ8_1_G64* __restrict__ out_q8,
                                    float* __restrict__ zero_accum,
                                    float* __restrict__ out_f32_host,
                                    __nv_bfloat16* __restrict__ out_bf16_host,
                                    int n_blocks128,
                                    bool do_fwht128) {
    const int blk  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks128) return;

    const uint2 xb = reinterpret_cast<const uint2*>(x + (int64_t)blk * 128)[lane];
    const float2 v01 = strata_bf162_to_f32x2(xb.x);
    const float2 v23 = strata_bf162_to_f32x2(xb.y);
    const float4 f4 = make_float4(v01.x, v01.y, v23.x, v23.y);
    reinterpret_cast<float4*>(out_f32 + (int64_t)blk * 128)[lane] = f4;
    if (out_f32_host != nullptr) {
        reinterpret_cast<float4*>(out_f32_host + (int64_t)blk * 128)[lane] = f4;
        __threadfence_system();
    } else if (out_bf16_host != nullptr) {
        reinterpret_cast<uint2*>(out_bf16_host + (int64_t)blk * 128)[lane] = xb;
        __threadfence_system();
    }
    if (zero_accum != nullptr) {
        reinterpret_cast<float4*>(zero_accum + (int64_t)blk * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
    if (do_fwht128) {
        warp_fwht128_4_contig(lane, y0, y1, y2, y3);
    }
    quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out_q8 + (int64_t)blk * 2);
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
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 2;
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
        const int2 x8 = __ldg(reinterpret_cast<const int2*>(xbp->qs + in_g));
        const float xd = __ldg(&xbp->d);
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

// 2-row/warp exact M=2..5 S8_K GEMV (zero m<M predicate branches, shared x_q8 loads across 2 rows).
template <typename OutT, int M_EXACT>
__global__ void __launch_bounds__(128, 4)
k_s8k_gemv_dp4a_m_r2(const uint8_t* __restrict__ weights,
                     const NcBlockQ8_1_G64* __restrict__ x_q8,
                     OutT* __restrict__ out,
                     int N, int K) {
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 2;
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
            const int2 x8 = __ldg(reinterpret_cast<const int2*>(xbp->qs + in_g));
            const float xd = __ldg(&xbp->d);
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
// Branchless prmt.b32 FP4 E2M1 (BF16, 8-lane) + 16-lane Shared-LUT E8P + S3_K MoE
// ============================================================================
__device__ __forceinline__ __nv_bfloat16 d_clamped_relu2_strata_bf16(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return __float2bfloat16(0.0f);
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
    return (c > 0.0f) ? __float2bfloat16(c * c) : __float2bfloat16(0.0f);
}

__device__ __forceinline__ float dot_mxfp4_row_subwarp8_bf16(const uint8_t* __restrict__ w_packed,
                                                             const uint8_t* __restrict__ w_scales,
                                                             const __nv_bfloat16* __restrict__ x_bf16,
                                                             int K, int sub_lane) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    const uint4* xp = reinterpret_cast<const uint4*>(x_bf16);
    float acc = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 8) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint4* xblk = xp + (b << 2);
        float bsum = dot8_mxfp4_2x_bf16x8_strata(wv.x, __ldg(xblk + 0))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.y, __ldg(xblk + 1))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.z, __ldg(xblk + 2))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.w, __ldg(xblk + 3));
        acc = fmaf(bsum, sc, acc);
    }
    return subwarp8_sum(acc);
}

// Decode 4 MXFP4 weights at a time and dot against TC BF16 activations (halves live weight+act regs -> 0 spills, higher occ!).
template <int TC>
__device__ __forceinline__ void dot_mxfp4_grouped_subwarp8_bf16(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    int K, int sub_lane, float out_acc[TC]) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 8) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff2 = ((b << 2) + u) << 1;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float w0, w1, w2, w3;
                decode4_mxfp4_scaled_strata(h ? (ww[u] >> 16) : ww[u], sc, w0, w1, w2, w3);
                #pragma unroll
                for (int m = 0; m < TC; ++m) {
                    const int ti = tok_stride_is_linear ? (tok_start + m) : tok_idx[m];
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_base + (int64_t)ti * K) + xoff2 + h);
                    const float2 x0 = strata_bf162_to_f32x2(xv.x);
                    const float2 x1 = strata_bf162_to_f32x2(xv.y);
                    out_acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y, out_acc[m]))));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = subwarp8_sum(out_acc[m]);
}

__device__ __forceinline__ void dot_mxfp4_grouped_subwarp8_bf16_chunk4(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    int m0, int rem, int K, int sub_lane, float out_acc[4]) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    #pragma unroll
    for (int m = 0; m < 4; ++m) out_acc[m] = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 8) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff2 = ((b << 2) + u) << 1;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float w0, w1, w2, w3;
                decode4_mxfp4_scaled_strata(h ? (ww[u] >> 16) : ww[u], sc, w0, w1, w2, w3);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < rem) {
                        const int ti = tok_stride_is_linear ? (tok_start + m0 + m) : tok_idx[m0 + m];
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_base + (int64_t)ti * K) + xoff2 + h);
                        const float2 x0 = strata_bf162_to_f32x2(xv.x);
                        const float2 x1 = strata_bf162_to_f32x2(xv.y);
                        out_acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y, out_acc[m]))));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < rem) out_acc[m] = subwarp8_sum(out_acc[m]);
    }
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
        const uint16_t lo16 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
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

// 16-lane/row, 2-row simultaneous E8P dot: 16 weights/lane, 8-byte aligned int2 x_q8 loads shared across 2 rows,
// streaming .cs weight loads, 4-shuffle reduction, 16 rows/block (2x amortized s_e8p SMEM load).
__device__ __forceinline__ void dot_e8p_2rows_subwarp16_smem(const uint8_t* __restrict__ rp0,
                                                             const uint8_t* __restrict__ rp1,
                                                             const NcBlockQ8_1_G64* __restrict__ x_q8,
                                                             const uint2 s_e8p[256],
                                                             int K, int sub_lane,
                                                             float& out0, float& out1) {
    const int n_sb = K >> 8;
    const int g    = sub_lane >> 2;
    const int in_g = (sub_lane & 3) << 4;
    const int k0   = sub_lane << 1;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* b0 = rp0 + s * 70;
        const uint8_t* b1 = rp1 + s * 70;
        const float eff0 = ld_fp16_u16_aligned(b0) * ((float)__ldg(b0 + 2 + g) * (1.0f / 255.0f));
        const float eff1 = ld_fp16_u16_aligned(b1) * ((float)__ldg(b1 + 2 + g) * (1.0f / 255.0f));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(b0 + 6) + k0;
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(b1 + 6) + k0;
        const uint16_t v0a = strata_ld_cs_u16(p0 + 0);
        const uint16_t v0b = strata_ld_cs_u16(p0 + 1);
        const uint16_t v1a = strata_ld_cs_u16(p1 + 0);
        const uint16_t v1b = strata_ld_cs_u16(p1 + 1);

        const NcBlockQ8_1_G64* xbp = x_q8 + s * 4 + g;
        const int2 x_lo = *reinterpret_cast<const int2*>(xbp->qs + in_g);
        const int2 x_hi = *reinterpret_cast<const int2*>(xbp->qs + in_g + 8);
        const float xd = xbp->d;

        const uint2 m0a = s_e8p[v0a & 0xFFu];
        const uint2 m0b = s_e8p[v0b & 0xFFu];
        int i0 = STRATA_DP4A(swar_apply_signs4(m0a.x, v0a >> 8),  x_lo.x, 0);
        i0     = STRATA_DP4A(swar_apply_signs4(m0a.y, v0a >> 12), x_lo.y, i0);
        i0     = STRATA_DP4A(swar_apply_signs4(m0b.x, v0b >> 8),  x_hi.x, i0);
        i0     = STRATA_DP4A(swar_apply_signs4(m0b.y, v0b >> 12), x_hi.y, i0);
        a0 = fmaf((float)i0, eff0 * xd, a0);

        const uint2 m1a = s_e8p[v1a & 0xFFu];
        const uint2 m1b = s_e8p[v1b & 0xFFu];
        int i1 = STRATA_DP4A(swar_apply_signs4(m1a.x, v1a >> 8),  x_lo.x, 0);
        i1     = STRATA_DP4A(swar_apply_signs4(m1a.y, v1a >> 12), x_lo.y, i1);
        i1     = STRATA_DP4A(swar_apply_signs4(m1b.x, v1b >> 8),  x_hi.x, i1);
        i1     = STRATA_DP4A(swar_apply_signs4(m1b.y, v1b >> 12), x_hi.y, i1);
        a1 = fmaf((float)i1, eff1 * xd, a1);
    }
    out0 = subwarp16_sum(a0);
    out1 = subwarp16_sum(a1);
}

// 1-row-at-a-time E8P grouped dot (keeps x_q8 in L1, cuts live weight regs in half -> 2x occupancy in DMTP5!).
template <int TC>
__device__ __forceinline__ void dot_e8p_grouped_subwarp16_smem(
    const uint8_t* __restrict__ rp,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    const uint2 s_e8p[256], int K, int sub_lane, float out_acc[TC]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = sub_lane >> 2;
    const int in_g = (sub_lane & 3) << 4;
    const int k0   = sub_lane << 1;
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = rp + s * 70;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 6) + k0;
        const uint16_t va = strata_ld_cs_u16(p16 + 0);
        const uint16_t vb = strata_ld_cs_u16(p16 + 1);
        const uint2 ma = s_e8p[va & 0xFFu];
        const uint2 mb = s_e8p[vb & 0xFFu];
        const int w0 = swar_apply_signs4(ma.x, va >> 8);
        const int w1 = swar_apply_signs4(ma.y, va >> 12);
        const int w2 = swar_apply_signs4(mb.x, vb >> 8);
        const int w3 = swar_apply_signs4(mb.y, vb >> 12);
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < TC; ++m) {
            const int ti = tok_stride_is_linear ? (tok_start + m) : tok_idx[m];
            const NcBlockQ8_1_G64* xbp = x_base + (int64_t)ti * g64_stride + g64_idx;
            const int2 x_lo = *reinterpret_cast<const int2*>(xbp->qs + in_g);
            const int2 x_hi = *reinterpret_cast<const int2*>(xbp->qs + in_g + 8);
            int isum = STRATA_DP4A(w0, x_lo.x, 0);
            isum     = STRATA_DP4A(w1, x_lo.y, isum);
            isum     = STRATA_DP4A(w2, x_hi.x, isum);
            isum     = STRATA_DP4A(w3, x_hi.y, isum);
            out_acc[m] = fmaf((float)isum, eff * xbp->d, out_acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = subwarp16_sum(out_acc[m]);
}

template <int TC>
__device__ __forceinline__ void dot_s3k_grouped_warp(
    const uint8_t* __restrict__ row_ptr,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    int K, int lane, float out_acc[TC]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 102;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        const uint16_t lo16 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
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
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < TC; ++m) {
            const int ti = tok_stride_is_linear ? (tok_start + m) : tok_idx[m];
            const NcBlockQ8_1_G64* xbp = x_base + (int64_t)ti * g64_stride + g64_idx;
            const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
            int isum = STRATA_DP4A(w4_0, x8.x, 0);
            isum     = STRATA_DP4A(w4_1, x8.y, isum);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            if ((lane & 7) == 0) out_acc[m] += eff * (xbp->d * (float)isum - 3.5f * xbp->s);
        }
    }
    #pragma unroll
    for (int m = 0; m < TC; ++m) {
        out_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[m], 8);
        out_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[m], 16);
    }
}

__device__ __forceinline__ void dot_e8p_grouped_subwarp16_smem_chunk4(
    const uint8_t* __restrict__ row_ptr,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    int m0, int rem, const uint2 s_e8p[256], int K, int sub_lane, float out_acc[4]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = sub_lane >> 2;
    const int in_g = (sub_lane & 3) << 4;
    const int k0   = sub_lane << 1;
    #pragma unroll
    for (int m = 0; m < 4; ++m) out_acc[m] = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 70;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 6) + k0;
        const uint16_t va = strata_ld_cs_u16(p16 + 0);
        const uint16_t vb = strata_ld_cs_u16(p16 + 1);
        const uint2 ma = s_e8p[va & 0xFFu];
        const uint2 mb = s_e8p[vb & 0xFFu];
        const int w0 = swar_apply_signs4(ma.x, va >> 8);
        const int w1 = swar_apply_signs4(ma.y, va >> 12);
        const int w2 = swar_apply_signs4(mb.x, vb >> 8);
        const int w3 = swar_apply_signs4(mb.y, vb >> 12);
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < rem) {
                const int ti = tok_stride_is_linear ? (tok_start + m0 + m) : tok_idx[m0 + m];
                const NcBlockQ8_1_G64* xbp = x_base + (int64_t)ti * g64_stride + g64_idx;
                const int2 x_lo = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                const int2 x_hi = *reinterpret_cast<const int2*>(xbp->qs + in_g + 8);
                int isum = STRATA_DP4A(w0, x_lo.x, 0);
                isum     = STRATA_DP4A(w1, x_lo.y, isum);
                isum     = STRATA_DP4A(w2, x_hi.x, isum);
                isum     = STRATA_DP4A(w3, x_hi.y, isum);
                out_acc[m] = fmaf((float)isum, eff * xbp->d, out_acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < rem) out_acc[m] = subwarp16_sum(out_acc[m]);
    }
}

__device__ __forceinline__ void dot_s3k_grouped_warp_chunk4(
    const uint8_t* __restrict__ row_ptr,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    const int* __restrict__ tok_idx, int tok_stride_is_linear, int tok_start,
    int m0, int rem, int K, int lane, float out_acc[4]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    #pragma unroll
    for (int m = 0; m < 4; ++m) out_acc[m] = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 102;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        const uint16_t lo16 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(pl + g * 16 + (in_g >> 2)));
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
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < rem) {
                const int ti = tok_stride_is_linear ? (tok_start + m0 + m) : tok_idx[m0 + m];
                const NcBlockQ8_1_G64* xbp = x_base + (int64_t)ti * g64_stride + g64_idx;
                const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                int isum = STRATA_DP4A(w4_0, x8.x, 0);
                isum     = STRATA_DP4A(w4_1, x8.y, isum);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                if ((lane & 7) == 0) out_acc[m] += eff * (xbp->d * (float)isum - 3.5f * xbp->s);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < rem) {
            out_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[m], 8);
            out_acc[m] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[m], 16);
        }
    }
}

// 16-lane/row MXFP4 helpers for wide-K W2 (inter_dim=4096 -> 128 blocks / 16 = 8 exact iters, 8 rows/blk -> 2x grid parallelism!)
__device__ __forceinline__ float dot_mxfp4_row_subwarp16_bf16(const uint8_t* __restrict__ w_packed,
                                                              const uint8_t* __restrict__ w_scales,
                                                              const __nv_bfloat16* __restrict__ x_bf16,
                                                              int K, int sub_lane) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    const uint4* xp = reinterpret_cast<const uint4*>(x_bf16);
    float acc = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 16) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint4* xblk = xp + (b << 2);
        float bsum = dot8_mxfp4_2x_bf16x8_strata(wv.x, __ldg(xblk + 0))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.y, __ldg(xblk + 1))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.z, __ldg(xblk + 2))
                   + dot8_mxfp4_2x_bf16x8_strata(wv.w, __ldg(xblk + 3));
        acc = fmaf(bsum, sc, acc);
    }
    return subwarp16_sum(acc);
}

template <int TC>
__device__ __forceinline__ void dot_mxfp4_grouped_subwarp16_bf16(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x_base,
    int tok_start, int K, int sub_lane, float out_acc[TC]) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 16) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff2 = ((b << 2) + u) << 1;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float w0, w1, w2, w3;
                decode4_mxfp4_scaled_strata(h ? (ww[u] >> 16) : ww[u], sc, w0, w1, w2, w3);
                #pragma unroll
                for (int m = 0; m < TC; ++m) {
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_base + (int64_t)(tok_start + m) * K) + xoff2 + h);
                    const float2 x0 = strata_bf162_to_f32x2(xv.x);
                    const float2 x1 = strata_bf162_to_f32x2(xv.y);
                    out_acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y, out_acc[m]))));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < TC; ++m) out_acc[m] = subwarp16_sum(out_acc[m]);
}

__device__ __forceinline__ void dot_mxfp4_grouped_subwarp16_bf16_chunk4(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x_base,
    int tok_start, int m0, int rem, int K, int sub_lane, float out_acc[4]) {
    const int n_blocks = K >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w_packed);
    #pragma unroll
    for (int m = 0; m < 4; ++m) out_acc[m] = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 16) {
        const uint4 wv = strata_ld_cs_u4(wp + b);
        const float sc = 0.5f * ue8m0_to_f32_dev(__ldg(w_scales + b));
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff2 = ((b << 2) + u) << 1;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float w0, w1, w2, w3;
                decode4_mxfp4_scaled_strata(h ? (ww[u] >> 16) : ww[u], sc, w0, w1, w2, w3);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < rem) {
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_base + (int64_t)(tok_start + m0 + m) * K) + xoff2 + h);
                        const float2 x0 = strata_bf162_to_f32x2(xv.x);
                        const float2 x1 = strata_bf162_to_f32x2(xv.y);
                        out_acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y, out_acc[m]))));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < rem) out_acc[m] = subwarp16_sum(out_acc[m]);
    }
}

// 32-lane/row, 2-row/warp E8P helpers for wide-K W2 (inter_dim=4096 -> 16 sb, 8 rows/blk -> 2x blocks, half serial LDS/SWAR!)
__device__ __forceinline__ void dot_e8p_2rows_warp32_smem(const uint8_t* __restrict__ rp0,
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
        const uint16_t v0 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(b0 + 6) + lane);
        const uint16_t v1 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(b1 + 6) + lane);
        const uint2 m0 = s_e8p[v0 & 0xFFu];
        const uint2 m1 = s_e8p[v1 & 0xFFu];
        const uint32_t sgn0 = v0 >> 8;
        const uint32_t sgn1 = v1 >> 8;
        const int w0a = swar_apply_signs4(m0.x, sgn0);
        const int w0b = swar_apply_signs4(m0.y, sgn0 >> 4);
        const int w1a = swar_apply_signs4(m1.x, sgn1);
        const int w1b = swar_apply_signs4(m1.y, sgn1 >> 4);
        const NcBlockQ8_1_G64* xbp = x_q8 + s * 4 + g;
        const int2 x8 = __ldg(reinterpret_cast<const int2*>(xbp->qs + in_g));
        const float xd = __ldg(&xbp->d);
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

// 2-row/warp E8P grouped dot for wide-K W2 (K=4096): shares inter_q8 L2 reads across 2 rows while staying <= 80 regs!
template <int TC>
__device__ __forceinline__ void dot_e8p_2rows_grouped_warp32_smem(
    const uint8_t* __restrict__ rp0,
    const uint8_t* __restrict__ rp1,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    int tok_start, const uint2 s_e8p[256], int K, int lane, float out0[TC], float out1[TC]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    #pragma unroll
    for (int m = 0; m < TC; ++m) { out0[m] = 0.0f; out1[m] = 0.0f; }
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* b0 = rp0 + s * 70;
        const uint8_t* b1 = rp1 + s * 70;
        const float eff0 = ld_fp16_u16_aligned(b0) * ((float)__ldg(b0 + 2 + g) * (1.0f / 255.0f));
        const float eff1 = ld_fp16_u16_aligned(b1) * ((float)__ldg(b1 + 2 + g) * (1.0f / 255.0f));
        const uint16_t v0 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(b0 + 6) + lane);
        const uint16_t v1 = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(b1 + 6) + lane);
        const uint2 m0 = s_e8p[v0 & 0xFFu];
        const uint2 m1 = s_e8p[v1 & 0xFFu];
        const uint32_t sgn0 = v0 >> 8;
        const uint32_t sgn1 = v1 >> 8;
        const int w0a = swar_apply_signs4(m0.x, sgn0);
        const int w0b = swar_apply_signs4(m0.y, sgn0 >> 4);
        const int w1a = swar_apply_signs4(m1.x, sgn1);
        const int w1b = swar_apply_signs4(m1.y, sgn1 >> 4);
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < TC; ++m) {
            const NcBlockQ8_1_G64* xbp = x_base + (int64_t)(tok_start + m) * g64_stride + g64_idx;
            const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
            const float xd = xbp->d;
            int i0 = STRATA_DP4A(w0a, x8.x, 0);
            i0     = STRATA_DP4A(w0b, x8.y, i0);
            int i1 = STRATA_DP4A(w1a, x8.x, 0);
            i1     = STRATA_DP4A(w1b, x8.y, i1);
            out0[m] = fmaf((float)i0, eff0 * xd, out0[m]);
            out1[m] = fmaf((float)i1, eff1 * xd, out1[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < TC; ++m) {
        out0[m] = warp_sum32(out0[m]);
        out1[m] = warp_sum32(out1[m]);
    }
}

__device__ __forceinline__ void dot_e8p_grouped_warp32_smem_chunk4(
    const uint8_t* __restrict__ row_ptr,
    const NcBlockQ8_1_G64* __restrict__ x_base,
    int tok_start, int m0, int rem, const uint2 s_e8p[256], int K, int lane, float out_acc[4]) {
    const int n_sb = K >> 8;
    const int g64_stride = K >> 6;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) << 3;
    #pragma unroll
    for (int m = 0; m < 4; ++m) out_acc[m] = 0.0f;
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * 70;
        const float eff = ld_fp16_u16_aligned(blk) * ((float)__ldg(blk + 2 + g) * (1.0f / 255.0f));
        const uint16_t v = strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(blk + 6) + lane);
        const uint2 mag = s_e8p[v & 0xFFu];
        const uint32_t sgn = v >> 8;
        const int w0 = swar_apply_signs4(mag.x, sgn);
        const int w1 = swar_apply_signs4(mag.y, sgn >> 4);
        const int g64_idx = s * 4 + g;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < rem) {
                const NcBlockQ8_1_G64* xbp = x_base + (int64_t)(tok_start + m0 + m) * g64_stride + g64_idx;
                const int2 x8 = *reinterpret_cast<const int2*>(xbp->qs + in_g);
                int isum = STRATA_DP4A(w0, x8.x, 0);
                isum     = STRATA_DP4A(w1, x8.y, isum);
                out_acc[m] = fmaf((float)isum, eff * xbp->d, out_acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < rem) out_acc[m] = warp_sum32(out_acc[m]);
    }
}

// ============================================================================
// Mixed-Codec MoE Decode (per-task, T == 1) & Grouped Verify (T <= 8)
// Shape-matched block geometry for NemoChonk (latent=768, inter=4096):
//   - W1 (N=4096, K=768):  16 rows/blk (256 blks/task; MXFP4 8-lane, E8P 16-lane, S3_K 32-lane)
//   - W2 (N=768,  K=4096):  8 rows/blk ( 96 blks/task; MXFP4 16-lane, E8P 32-lane 2r/w, S3_K 32-lane 2r/w)
// ============================================================================
constexpr int NC_STRATA_W1_ROWS_PER_BLK = 16;
constexpr int NC_STRATA_W2_ROWS_PER_BLK = 8;

__global__ void __launch_bounds__(128, 4)
k_strata_moe_w1_tasks(const NcStrataMoeTask* __restrict__ tasks, int n_tasks,
                      const __nv_bfloat16* __restrict__ latent_bf16,
                      const NcBlockQ8_1_G64* __restrict__ latent_q8,
                      __nv_bfloat16* __restrict__ inter_bf16,
                      int latent_dim, int inter_dim, float clamp_scale, float inv_clamp) {
    const int task_i = blockIdx.y;
    if (task_i >= n_tasks) return;
    const uint8_t  w1_code = tasks[task_i].w1_code;
    const uint8_t* w1_ptr  = tasks[task_i].w1_ptr;
    const int      tok     = tasks[task_i].tok_idx;

    __shared__ uint2 s_e8p[256];
    if (w1_code == 7) load_e8p_shared(s_e8p);

    __nv_bfloat16* out_base = inter_bf16 + (int64_t)task_i * inter_dim;
    if (w1_code == 9) {
        const int sub_wid  = threadIdx.x >> 3;
        const int sub_lane = threadIdx.x & 7;
        const int row = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + sub_wid;
        if (row >= inter_dim) return;
        const size_t nib_bytes = (size_t)inter_dim * (size_t)(latent_dim >> 1);
        const float acc = dot_mxfp4_row_subwarp8_bf16(
            w1_ptr + (int64_t)row * (latent_dim >> 1),
            w1_ptr + nib_bytes + (int64_t)row * (latent_dim >> 5),
            latent_bf16 + (int64_t)tok * latent_dim, latent_dim, sub_lane);
        if (sub_lane == 0) out_base[row] = d_clamped_relu2_strata_bf16(acc, clamp_scale, inv_clamp);
    } else if (w1_code == 7) {
        const int sub_wid  = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int r0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + sub_wid * 2;
        if (r0 >= inter_dim) return;
        const bool has1 = (r0 + 1 < inter_dim);
        const int row_b = (latent_dim >> 8) * 70;
        const uint8_t* rp0 = w1_ptr + (int64_t)r0 * row_b;
        const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
        const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)tok * (latent_dim >> 6);
        float a0, a1;
        dot_e8p_2rows_subwarp16_smem(rp0, rp1, x_row, s_e8p, latent_dim, sub_lane, a0, a1);
        if (sub_lane == 0) {
            out_base[r0] = d_clamped_relu2_strata_bf16(a0, clamp_scale, inv_clamp);
            if (has1) out_base[r0 + 1] = d_clamped_relu2_strata_bf16(a1, clamp_scale, inv_clamp);
        }
    } else {
        const int row0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + (threadIdx.x >> 5) * 4;
        const int lane = threadIdx.x & 31;
        const int row_b = (latent_dim >> 8) * 102;
        const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)tok * (latent_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            if (row >= inter_dim) break;
            const float acc = dot_s3k_row_warp(w1_ptr + (int64_t)row * row_b, x_row, latent_dim, lane);
            if (lane == 0) out_base[row] = d_clamped_relu2_strata_bf16(acc, clamp_scale, inv_clamp);
        }
    }
}

__global__ void __launch_bounds__(128, 4)
k_strata_moe_w2_tasks(const NcStrataMoeTask* __restrict__ tasks, int n_tasks,
                      const __nv_bfloat16* __restrict__ inter_bf16,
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

    float* acc_base = latent_accum + (int64_t)tok * latent_dim;
    if (w2_code == 9) {
        const int sub_wid  = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int row = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + sub_wid;
        if (row >= latent_dim) return;
        const size_t nib_bytes = (size_t)latent_dim * (size_t)(inter_dim >> 1);
        const float acc = dot_mxfp4_row_subwarp16_bf16(
            w2_ptr + (int64_t)row * (inter_dim >> 1),
            w2_ptr + nib_bytes + (int64_t)row * (inter_dim >> 5),
            inter_bf16 + (int64_t)task_i * inter_dim, inter_dim, sub_lane);
        if (sub_lane == 0) atomicAdd(acc_base + row, acc * wt);
    } else if (w2_code == 7) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + wid * 2;
        if (r0 >= latent_dim) return;
        const bool has1 = (r0 + 1 < latent_dim);
        const int row_b = (inter_dim >> 8) * 70;
        const uint8_t* rp0 = w2_ptr + (int64_t)r0 * row_b;
        const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
        const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)task_i * (inter_dim >> 6);
        float a0, a1;
        dot_e8p_2rows_warp32_smem(rp0, rp1, x_row, s_e8p, inter_dim, lane, a0, a1);
        if (lane == 0) {
            atomicAdd(acc_base + r0, a0 * wt);
            if (has1) atomicAdd(acc_base + r0 + 1, a1 * wt);
        }
    } else {
        const int row0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + (threadIdx.x >> 5) * 2;
        const int lane = threadIdx.x & 31;
        const int row_b = (inter_dim >> 8) * 102;
        const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)task_i * (inter_dim >> 6);
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row >= latent_dim) break;
            const float acc = dot_s3k_row_warp(w2_ptr + (int64_t)row * row_b, x_row, inter_dim, lane);
            if (lane == 0) atomicAdd(acc_base + row, acc * wt);
        }
    }
}

// ============================================================================
// Mixed-Codec MoE Grouped Verify/Prefill (T <= 8): MAX_TC-specialized low-reg fast paths
// Zero acc[8], zero s_acc SMEM, zero __syncwarp(), 0 spills across all 6 CUDA SMs!
// ============================================================================
template <int MAX_TC>
__global__ void __launch_bounds__(128, 6)
k_strata_moe_w1_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                        const int32_t* __restrict__ tok_ids,
                        const __nv_bfloat16* __restrict__ latent_bf16,
                        const NcBlockQ8_1_G64* __restrict__ latent_q8,
                        __nv_bfloat16* __restrict__ inter_bf16,
                        int latent_dim, int inter_dim, float clamp_scale, float inv_clamp) {
    const int gi = blockIdx.y;
    if (gi >= n_groups) return;
    const uint8_t  w1_code   = groups[gi].w1_code;
    const uint8_t* w1_ptr    = groups[gi].w1_ptr;
    const int      tok_start = groups[gi].tok_start;
    const int      tc        = groups[gi].tok_count;

    __shared__ uint2 s_e8p[256];
    __shared__ int   s_tidx[8];
    const bool need_smem = (w1_code == 7) || (tc > 1);
    if (need_smem) {
        if (threadIdx.x < 8) {
            s_tidx[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_ids[tok_start + threadIdx.x] : 0;
        }
        if (w1_code == 7) {
            s_e8p[threadIdx.x]       = c_nc_e8p_u2[threadIdx.x];
            s_e8p[threadIdx.x + 128] = c_nc_e8p_u2[threadIdx.x + 128];
        }
        __syncthreads();
    }

    if (w1_code == 9) {
        const int sub_wid  = threadIdx.x >> 3;
        const int sub_lane = threadIdx.x & 7;
        const int row = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + sub_wid;
        if (row >= inter_dim) return;
        const size_t nib_bytes = (size_t)inter_dim * (size_t)(latent_dim >> 1);
        const uint8_t* wp = w1_ptr + (int64_t)row * (latent_dim >> 1);
        const uint8_t* sp = w1_ptr + nib_bytes + (int64_t)row * (latent_dim >> 5);
        if (tc == 1) {
            const int ti0 = __ldg(tok_ids + tok_start);
            const float a = dot_mxfp4_row_subwarp8_bf16(wp, sp, latent_bf16 + (int64_t)ti0 * latent_dim, latent_dim, sub_lane);
            if (sub_lane == 0) inter_bf16[(int64_t)tok_start * inter_dim + row] = d_clamped_relu2_strata_bf16(a, clamp_scale, inv_clamp);
        } else if (tc == 2) {
            float a[2];
            dot_mxfp4_grouped_subwarp8_bf16<2>(wp, sp, latent_bf16, s_tidx, 0, tok_start, latent_dim, sub_lane, a);
            if (sub_lane == 0) {
                inter_bf16[(int64_t)(tok_start + 0) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[0], clamp_scale, inv_clamp);
                inter_bf16[(int64_t)(tok_start + 1) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[1], clamp_scale, inv_clamp);
            }
        } else if (tc == 3) {
            float a[3];
            dot_mxfp4_grouped_subwarp8_bf16<3>(wp, sp, latent_bf16, s_tidx, 0, tok_start, latent_dim, sub_lane, a);
            if (sub_lane == 0) {
                #pragma unroll
                for (int m = 0; m < 3; ++m)
                    inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
            }
        } else if constexpr (MAX_TC >= 4) {
            if (tc == 4) {
                float a[4];
                dot_mxfp4_grouped_subwarp8_bf16<4>(wp, sp, latent_bf16, s_tidx, 0, tok_start, latent_dim, sub_lane, a);
                if (sub_lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m)
                        inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                }
            } else if constexpr (MAX_TC > 4) {
                for (int m0 = 0; m0 < tc; m0 += 4) {
                    const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                    float a[4];
                    dot_mxfp4_grouped_subwarp8_bf16_chunk4(wp, sp, latent_bf16, s_tidx, 0, tok_start, m0, rem, latent_dim, sub_lane, a);
                    if (sub_lane == 0) {
                        for (int m = 0; m < rem; ++m)
                            inter_bf16[(int64_t)(tok_start + m0 + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                    }
                }
            }
        }
        return;
    }

    if (w1_code == 7) {
        const int sub_wid  = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int r0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + sub_wid * 2;
        if (r0 >= inter_dim) return;
        const int row_b = (latent_dim >> 8) * 70;
        const bool has1 = (r0 + 1 < inter_dim);
        if (tc == 1) {
            const uint8_t* rp0 = w1_ptr + (int64_t)r0 * row_b;
            const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
            const NcBlockQ8_1_G64* x_row = latent_q8 + (int64_t)s_tidx[0] * (latent_dim >> 6);
            float a0, a1;
            dot_e8p_2rows_subwarp16_smem(rp0, rp1, x_row, s_e8p, latent_dim, sub_lane, a0, a1);
            if (sub_lane == 0) {
                inter_bf16[(int64_t)tok_start * inter_dim + r0] = d_clamped_relu2_strata_bf16(a0, clamp_scale, inv_clamp);
                if (has1) inter_bf16[(int64_t)tok_start * inter_dim + r0 + 1] = d_clamped_relu2_strata_bf16(a1, clamp_scale, inv_clamp);
            }
        } else {
            #pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const int row = r0 + r;
                if (row >= inter_dim) break;
                const uint8_t* rp = w1_ptr + (int64_t)row * row_b;
                if (tc == 2) {
                    float a[2];
                    dot_e8p_grouped_subwarp16_smem<2>(rp, latent_q8, s_tidx, 0, tok_start, s_e8p, latent_dim, sub_lane, a);
                    if (sub_lane == 0) {
                        inter_bf16[(int64_t)(tok_start + 0) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[0], clamp_scale, inv_clamp);
                        inter_bf16[(int64_t)(tok_start + 1) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[1], clamp_scale, inv_clamp);
                    }
                } else if (tc == 3) {
                    float a[3];
                    dot_e8p_grouped_subwarp16_smem<3>(rp, latent_q8, s_tidx, 0, tok_start, s_e8p, latent_dim, sub_lane, a);
                    if (sub_lane == 0) {
                        #pragma unroll
                        for (int m = 0; m < 3; ++m)
                            inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                    }
                } else if constexpr (MAX_TC >= 4) {
                    if (tc == 4) {
                        float a[4];
                        dot_e8p_grouped_subwarp16_smem<4>(rp, latent_q8, s_tidx, 0, tok_start, s_e8p, latent_dim, sub_lane, a);
                        if (sub_lane == 0) {
                            #pragma unroll
                            for (int m = 0; m < 4; ++m)
                                inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                        }
                    } else if constexpr (MAX_TC > 4) {
                        for (int m0 = 0; m0 < tc; m0 += 4) {
                            const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                            float a[4];
                            dot_e8p_grouped_subwarp16_smem_chunk4(rp, latent_q8, s_tidx, 0, tok_start, m0, rem, s_e8p, latent_dim, sub_lane, a);
                            if (sub_lane == 0) {
                                for (int m = 0; m < rem; ++m)
                                    inter_bf16[(int64_t)(tok_start + m0 + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // S3_K (code 3): 4 rows/warp = 16 rows/block
    const int row0 = blockIdx.x * NC_STRATA_W1_ROWS_PER_BLK + (threadIdx.x >> 5) * 4;
    const int lane = threadIdx.x & 31;
    const int row_b = (latent_dim >> 8) * 102;
    const int ti0 = (tc == 1) ? __ldg(tok_ids + tok_start) : 0;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= inter_dim) break;
        const uint8_t* rp = w1_ptr + (int64_t)row * row_b;
        if (tc == 1) {
            const float acc = dot_s3k_row_warp(rp, latent_q8 + (int64_t)ti0 * (latent_dim >> 6), latent_dim, lane);
            if (lane == 0) inter_bf16[(int64_t)tok_start * inter_dim + row] = d_clamped_relu2_strata_bf16(acc, clamp_scale, inv_clamp);
        } else if (tc == 2) {
            float a[2];
            dot_s3k_grouped_warp<2>(rp, latent_q8, s_tidx, 0, tok_start, latent_dim, lane, a);
            if (lane == 0) {
                inter_bf16[(int64_t)(tok_start + 0) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[0], clamp_scale, inv_clamp);
                inter_bf16[(int64_t)(tok_start + 1) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[1], clamp_scale, inv_clamp);
            }
        } else if (tc == 3) {
            float a[3];
            dot_s3k_grouped_warp<3>(rp, latent_q8, s_tidx, 0, tok_start, latent_dim, lane, a);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < 3; ++m)
                    inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
            }
        } else if constexpr (MAX_TC >= 4) {
            if (tc == 4) {
                float a[4];
                dot_s3k_grouped_warp<4>(rp, latent_q8, s_tidx, 0, tok_start, latent_dim, lane, a);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m)
                        inter_bf16[(int64_t)(tok_start + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                }
            } else if constexpr (MAX_TC > 4) {
                for (int m0 = 0; m0 < tc; m0 += 4) {
                    const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                    float a[4];
                    dot_s3k_grouped_warp_chunk4(rp, latent_q8, s_tidx, 0, tok_start, m0, rem, latent_dim, lane, a);
                    if (lane == 0) {
                        for (int m = 0; m < rem; ++m)
                            inter_bf16[(int64_t)(tok_start + m0 + m) * inter_dim + row] = d_clamped_relu2_strata_bf16(a[m], clamp_scale, inv_clamp);
                    }
                }
            }
        }
    }
}

template <int MAX_TC>
__global__ void __launch_bounds__(128, 6)
k_strata_moe_w2_grouped(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                        const int32_t* __restrict__ tok_ids,
                        const float* __restrict__ tok_wts,
                        const __nv_bfloat16* __restrict__ inter_bf16,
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
    const bool need_smem = (w2_code == 7) || (tc > 1);
    if (need_smem) {
        if (threadIdx.x < 8) {
            s_tidx[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_ids[tok_start + threadIdx.x] : 0;
            s_twts[threadIdx.x] = ((int)threadIdx.x < tc) ? tok_wts[tok_start + threadIdx.x] : 0.0f;
        }
        if (w2_code == 7) {
            s_e8p[threadIdx.x]       = c_nc_e8p_u2[threadIdx.x];
            s_e8p[threadIdx.x + 128] = c_nc_e8p_u2[threadIdx.x + 128];
        }
        __syncthreads();
    }

    if (w2_code == 9) {
        const int sub_wid  = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int row = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + sub_wid;
        if (row >= latent_dim) return;
        const size_t nib_bytes = (size_t)latent_dim * (size_t)(inter_dim >> 1);
        const uint8_t* wp = w2_ptr + (int64_t)row * (inter_dim >> 1);
        const uint8_t* sp = w2_ptr + nib_bytes + (int64_t)row * (inter_dim >> 5);
        if (tc == 1) {
            const float a = dot_mxfp4_row_subwarp16_bf16(wp, sp, inter_bf16 + (int64_t)tok_start * inter_dim, inter_dim, sub_lane);
            if (sub_lane == 0) {
                const int ti0 = __ldg(tok_ids + tok_start);
                const float wt0 = __ldg(tok_wts + tok_start);
                atomicAdd(&latent_accum[(int64_t)ti0 * latent_dim + row], a * wt0);
            }
        } else if (tc == 2) {
            float a[2];
            dot_mxfp4_grouped_subwarp16_bf16<2>(wp, sp, inter_bf16, tok_start, inter_dim, sub_lane, a);
            if (sub_lane == 0) {
                atomicAdd(&latent_accum[(int64_t)s_tidx[0] * latent_dim + row], a[0] * s_twts[0]);
                atomicAdd(&latent_accum[(int64_t)s_tidx[1] * latent_dim + row], a[1] * s_twts[1]);
            }
        } else if (tc == 3) {
            float a[3];
            dot_mxfp4_grouped_subwarp16_bf16<3>(wp, sp, inter_bf16, tok_start, inter_dim, sub_lane, a);
            if (sub_lane == 0) {
                #pragma unroll
                for (int m = 0; m < 3; ++m)
                    atomicAdd(&latent_accum[(int64_t)s_tidx[m] * latent_dim + row], a[m] * s_twts[m]);
            }
        } else if constexpr (MAX_TC >= 4) {
            if (tc == 4) {
                float a[4];
                dot_mxfp4_grouped_subwarp16_bf16<4>(wp, sp, inter_bf16, tok_start, inter_dim, sub_lane, a);
                if (sub_lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m)
                        atomicAdd(&latent_accum[(int64_t)s_tidx[m] * latent_dim + row], a[m] * s_twts[m]);
                }
            } else if constexpr (MAX_TC > 4) {
                for (int m0 = 0; m0 < tc; m0 += 4) {
                    const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                    float a[4];
                    dot_mxfp4_grouped_subwarp16_bf16_chunk4(wp, sp, inter_bf16, tok_start, m0, rem, inter_dim, sub_lane, a);
                    if (sub_lane == 0) {
                        for (int m = 0; m < rem; ++m)
                            atomicAdd(&latent_accum[(int64_t)s_tidx[m0 + m] * latent_dim + row], a[m] * s_twts[m0 + m]);
                    }
                }
            }
        }
        return;
    }

    if (w2_code == 7) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + wid * 2;
        if (r0 >= latent_dim) return;
        const int row_b = (inter_dim >> 8) * 70;
        const bool has1 = (r0 + 1 < latent_dim);
        const uint8_t* rp0 = w2_ptr + (int64_t)r0 * row_b;
        const uint8_t* rp1 = has1 ? (rp0 + row_b) : rp0;
        if (tc == 1) {
            const NcBlockQ8_1_G64* x_row = inter_q8 + (int64_t)tok_start * (inter_dim >> 6);
            float a0, a1;
            dot_e8p_2rows_warp32_smem(rp0, rp1, x_row, s_e8p, inter_dim, lane, a0, a1);
            if (lane == 0) {
                float* acc_base = latent_accum + (int64_t)s_tidx[0] * latent_dim;
                atomicAdd(acc_base + r0, a0 * s_twts[0]);
                if (has1) atomicAdd(acc_base + r0 + 1, a1 * s_twts[0]);
            }
        } else if (tc == 2) {
            float a0[2], a1[2];
            dot_e8p_2rows_grouped_warp32_smem<2>(rp0, rp1, inter_q8, tok_start, s_e8p, inter_dim, lane, a0, a1);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float* acc_base = latent_accum + (int64_t)s_tidx[m] * latent_dim;
                    atomicAdd(acc_base + r0, a0[m] * s_twts[m]);
                    if (has1) atomicAdd(acc_base + r0 + 1, a1[m] * s_twts[m]);
                }
            }
        } else if (tc == 3) {
            float a0[3], a1[3];
            dot_e8p_2rows_grouped_warp32_smem<3>(rp0, rp1, inter_q8, tok_start, s_e8p, inter_dim, lane, a0, a1);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float* acc_base = latent_accum + (int64_t)s_tidx[m] * latent_dim;
                    atomicAdd(acc_base + r0, a0[m] * s_twts[m]);
                    if (has1) atomicAdd(acc_base + r0 + 1, a1[m] * s_twts[m]);
                }
            }
        } else if constexpr (MAX_TC >= 4) {
            if (tc == 4) {
                float a0[4], a1[4];
                dot_e8p_2rows_grouped_warp32_smem<4>(rp0, rp1, inter_q8, tok_start, s_e8p, inter_dim, lane, a0, a1);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float* acc_base = latent_accum + (int64_t)s_tidx[m] * latent_dim;
                        atomicAdd(acc_base + r0, a0[m] * s_twts[m]);
                        if (has1) atomicAdd(acc_base + r0 + 1, a1[m] * s_twts[m]);
                    }
                }
            } else if constexpr (MAX_TC > 4) {
                #pragma unroll 1
                for (int r = 0; r < 2; ++r) {
                    const int row = r0 + r;
                    if (row >= latent_dim) break;
                    const uint8_t* rp = w2_ptr + (int64_t)row * row_b;
                    for (int m0 = 0; m0 < tc; m0 += 4) {
                        const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                        float a[4];
                        dot_e8p_grouped_warp32_smem_chunk4(rp, inter_q8, tok_start, m0, rem, s_e8p, inter_dim, lane, a);
                        if (lane == 0) {
                            for (int m = 0; m < rem; ++m)
                                atomicAdd(&latent_accum[(int64_t)s_tidx[m0 + m] * latent_dim + row], a[m] * s_twts[m0 + m]);
                        }
                    }
                }
            }
        }
        return;
    }

    // S3_K (code 3): 2 rows/warp = 8 rows/block
    const int row0 = blockIdx.x * NC_STRATA_W2_ROWS_PER_BLK + (threadIdx.x >> 5) * 2;
    const int lane = threadIdx.x & 31;
    const int row_b = (inter_dim >> 8) * 102;
    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        const int row = row0 + r;
        if (row >= latent_dim) break;
        const uint8_t* rp = w2_ptr + (int64_t)row * row_b;
        if (tc == 1) {
            const float acc = dot_s3k_row_warp(rp, inter_q8 + (int64_t)tok_start * (inter_dim >> 6), inter_dim, lane);
            if (lane == 0) {
                const int ti0 = __ldg(tok_ids + tok_start);
                const float wt0 = __ldg(tok_wts + tok_start);
                atomicAdd(&latent_accum[(int64_t)ti0 * latent_dim + row], acc * wt0);
            }
        } else if (tc == 2) {
            float a[2];
            dot_s3k_grouped_warp<2>(rp, inter_q8, s_tidx, 1, tok_start, inter_dim, lane, a);
            if (lane == 0) {
                atomicAdd(&latent_accum[(int64_t)s_tidx[0] * latent_dim + row], a[0] * s_twts[0]);
                atomicAdd(&latent_accum[(int64_t)s_tidx[1] * latent_dim + row], a[1] * s_twts[1]);
            }
        } else if (tc == 3) {
            float a[3];
            dot_s3k_grouped_warp<3>(rp, inter_q8, s_tidx, 1, tok_start, inter_dim, lane, a);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < 3; ++m)
                    atomicAdd(&latent_accum[(int64_t)s_tidx[m] * latent_dim + row], a[m] * s_twts[m]);
            }
        } else if constexpr (MAX_TC >= 4) {
            if (tc == 4) {
                float a[4];
                dot_s3k_grouped_warp<4>(rp, inter_q8, s_tidx, 1, tok_start, inter_dim, lane, a);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < 4; ++m)
                        atomicAdd(&latent_accum[(int64_t)s_tidx[m] * latent_dim + row], a[m] * s_twts[m]);
                }
            } else if constexpr (MAX_TC > 4) {
                for (int m0 = 0; m0 < tc; m0 += 4) {
                    const int rem = (tc - m0 < 4) ? (tc - m0) : 4;
                    float a[4];
                    dot_s3k_grouped_warp_chunk4(rp, inter_q8, s_tidx, 1, tok_start, m0, rem, inter_dim, lane, a);
                    if (lane == 0) {
                        for (int m = 0; m < rem; ++m)
                            atomicAdd(&latent_accum[(int64_t)s_tidx[m0 + m] * latent_dim + row], a[m] * s_twts[m0 + m]);
                    }
                }
            }
        }
    }
}

// Draft32K MXFP4 shortlist LM head: 6 KiB BF16 SMEM (2x occupancy) + 8-lane subwarps + 2-row simultaneous SMEM sharing + prmt.b32 + streaming .cs loads!
__global__ void __launch_bounds__(128)
k_mxfp4_shortlist_head_m1(const __nv_bfloat16* __restrict__ h,
                          const uint8_t* __restrict__ w_packed,
                          const uint8_t* __restrict__ w_scales,
                          float* __restrict__ logits,
                          int N, int K) {
    __shared__ uint4 s_h4[3072 / 8];
    const bool use_smem = (K <= 3072 && (K & 31) == 0);
    if (use_smem) {
        const int n4 = K >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h);
        for (int i = threadIdx.x; i < n4; i += 128) {
            s_h4[i] = __ldg(h4 + i);
        }
        __syncthreads();
    }

    const int sub_wid  = threadIdx.x >> 3;  // 0..15
    const int sub_lane = threadIdx.x & 7;   // 0..7
    const int row0     = blockIdx.x * 64 + sub_wid * 4;
    const int n_blocks = K >> 5;
    const uint4* hp4   = use_smem ? s_h4 : reinterpret_cast<const uint4*>(h);

    #pragma unroll 1
    for (int r = 0; r < 4; r += 2) {
        const int r0 = row0 + r;
        if (r0 >= N) break;
        const bool has1 = (r0 + 1 < N);
        const uint4* wp0 = reinterpret_cast<const uint4*>(w_packed + (int64_t)r0 * (K >> 1));
        const uint4* wp1 = has1 ? reinterpret_cast<const uint4*>(w_packed + (int64_t)(r0 + 1) * (K >> 1)) : wp0;
        const uint8_t* sp0 = w_scales + (int64_t)r0 * n_blocks;
        const uint8_t* sp1 = has1 ? (sp0 + n_blocks) : sp0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = sub_lane; b < n_blocks; b += 8) {
            const uint4 wv0 = strata_ld_cs_u4(wp0 + b);
            const uint4 wv1 = strata_ld_cs_u4(wp1 + b);
            const float sc0 = 0.5f * ue8m0_to_f32_dev(__ldg(sp0 + b));
            const float sc1 = 0.5f * ue8m0_to_f32_dev(__ldg(sp1 + b));
            const uint4 x0 = hp4[(b << 2) + 0];
            const uint4 x1 = hp4[(b << 2) + 1];
            const uint4 x2 = hp4[(b << 2) + 2];
            const uint4 x3 = hp4[(b << 2) + 3];
            const float b0 = dot8_mxfp4_2x_bf16x8_strata(wv0.x, x0)
                           + dot8_mxfp4_2x_bf16x8_strata(wv0.y, x1)
                           + dot8_mxfp4_2x_bf16x8_strata(wv0.z, x2)
                           + dot8_mxfp4_2x_bf16x8_strata(wv0.w, x3);
            const float b1 = dot8_mxfp4_2x_bf16x8_strata(wv1.x, x0)
                           + dot8_mxfp4_2x_bf16x8_strata(wv1.y, x1)
                           + dot8_mxfp4_2x_bf16x8_strata(wv1.z, x2)
                           + dot8_mxfp4_2x_bf16x8_strata(wv1.w, x3);
            acc0 = fmaf(b0, sc0, acc0);
            acc1 = fmaf(b1, sc1, acc1);
        }
        acc0 = subwarp8_sum(acc0);
        acc1 = subwarp8_sum(acc1);
        if (sub_lane == 0) {
            logits[r0] = acc0;
            if (has1) logits[r0 + 1] = acc1;
        }
    }
}

__global__ void k_strata_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__device__ __forceinline__ uint32_t strata_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t strata_ld_acquire_sys_u64(const volatile uint64_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint64_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void strata_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#elif !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
    __threadfence_system();
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint64_t strata_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return (uint64_t)clock64() * 2ULL;
#else
    return 0ULL;
#endif
}

// Fused Peer-Wait + Add + RMSNorm(f32->bf16) + Optional FWHT128/Q8_1 (4 kernels -> 1 kernel, bit-exact!).
// Specialized for L == 1024 (8 warps x 128 elems/warp = 256 threads, keeps x0..x3 in registers, 0 global reload!).
__global__ void __launch_bounds__(256, 4)
k_strata_wait_add_rmsnorm_q8(
    const volatile uint32_t* __restrict__ d_flag_dev, uint32_t want_val,
    const float* __restrict__ latent_accum,
    const float* __restrict__ peer_out,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    NcBlockQ8_1_G64* __restrict__ out_q8,
    bool do_fwht128,
    int L, float eps,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_peer_skip;
    if (tid == 0) {
        s_peer_skip = 0u;
        const bool packed_pair = (d_flag_dev != nullptr) &&
                                 (d_timed_out == (const uint32_t*)d_flag_dev + 1) &&
                                 ((((uintptr_t)d_flag_dev) & 7u) == 0u);
        if (packed_pair) {
            uint64_t pair = strata_ld_acquire_sys_u64(reinterpret_cast<const volatile uint64_t*>(d_flag_dev));
            if ((uint32_t)(pair >> 32) != 0u) {
                s_peer_skip = 1u;
            } else {
                if ((uint32_t)pair < want_val) {
                    const uint64_t t0 = strata_globaltimer_ns();
                    uint64_t iters = 0;
                    constexpr uint64_t kMaxSpinIters = 100000000ULL;
                    while ((uint32_t)pair < want_val) {
                        if (d_abort_dev && strata_ld_acquire_sys_u32(d_abort_dev) != 0u) {
                            strata_st_release_sys_u32(d_timed_out, 2u);
                            s_peer_skip = 1u;
                            break;
                        }
                        if (timeout_ns > 0ULL) {
                            const uint64_t now = strata_globaltimer_ns();
                            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                                strata_st_release_sys_u32(d_timed_out, 1u);
                                s_peer_skip = 1u;
                                break;
                            }
                        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(64);
#endif
                        pair = strata_ld_acquire_sys_u64(reinterpret_cast<const volatile uint64_t*>(d_flag_dev));
                        if ((uint32_t)(pair >> 32) != 0u) {
                            s_peer_skip = 1u;
                            break;
                        }
                    }
                }
                __threadfence_system();
            }
        } else if (d_timed_out && strata_ld_acquire_sys_u32(d_timed_out) != 0u) {
            s_peer_skip = 1u;
        } else if (d_flag_dev != nullptr) {
            const uint64_t t0 = strata_globaltimer_ns();
            uint64_t iters = 0;
            constexpr uint64_t kMaxSpinIters = 100000000ULL;
            while (strata_ld_acquire_sys_u32(d_flag_dev) < want_val) {
                if (d_abort_dev && strata_ld_acquire_sys_u32(d_abort_dev) != 0u) {
                    if (d_timed_out) strata_st_release_sys_u32(d_timed_out, 2u);
                    s_peer_skip = 1u;
                    break;
                }
                if (timeout_ns > 0ULL) {
                    const uint64_t now = strata_globaltimer_ns();
                    if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                        if (d_timed_out) strata_st_release_sys_u32(d_timed_out, 1u);
                        s_peer_skip = 1u;
                        break;
                    }
                }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(64);
#endif
            }
            __threadfence_system();
            if (!s_peer_skip && d_timed_out && strata_ld_acquire_sys_u32(d_timed_out) != 0u) s_peer_skip = 1u;
        }
    }
    __syncthreads();

    __shared__ float s_warp[8];
    const float* a_row = latent_accum + (int64_t)t * L;
    const float* p_row = (peer_out && !s_peer_skip) ? (peer_out + (int64_t)t * L) : nullptr;
    __nv_bfloat16* dst = out_bf16 + (int64_t)t * L;

    if (L <= 1024 && (L & 127) == 0) {
        const int n_w = L >> 7;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sumsq = 0.0f;
        if (wid < n_w) {
            const int base = wid * 128;
            xv = reinterpret_cast<const float4*>(a_row + base)[lane];
            if (p_row != nullptr) {
                const float4 pv = strata_ld_cv_f4(reinterpret_cast<const float4*>(p_row + base) + lane);
                xv.x += pv.x;
                xv.y += pv.y;
                xv.z += pv.z;
                xv.w += pv.w;
            }
            sumsq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        }
        sumsq = warp_sum32(sumsq);
        if (lane == 0) s_warp[wid] = sumsq;
        __syncthreads();
        float tot = (tid < n_w) ? s_warp[tid] : 0.0f;
        if (wid == 0) {
            tot = warp_sum32(tot);
            if (tid == 0) s_warp[0] = rsqrtf(tot / (float)L + eps);
        }
        __syncthreads();
        const float inv_rms = s_warp[0];

        if (wid < n_w) {
            const int base = wid * 128;
            const uint2 nw = reinterpret_cast<const uint2*>(norm_w + base)[lane];
            const float2 w01 = strata_bf162_to_f32x2(nw.x);
            const float2 w23 = strata_bf162_to_f32x2(nw.y);
            uint2 ob;
            ob.x = strata_f32x2_to_bf162_bits(xv.x * inv_rms * w01.x, xv.y * inv_rms * w01.y);
            ob.y = strata_f32x2_to_bf162_bits(xv.z * inv_rms * w23.x, xv.w * inv_rms * w23.y);
            reinterpret_cast<uint2*>(dst + base)[lane] = ob;

            if (out_q8 != nullptr) {
                const float2 y01 = strata_bf162_to_f32x2(ob.x);
                const float2 y23 = strata_bf162_to_f32x2(ob.y);
                float y0 = y01.x, y1 = y01.y, y2 = y23.x, y3 = y23.y;
                if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
                quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out_q8 + (int64_t)(t * n_w + wid) * 2);
            }
        }
        return;
    }

    // General L (multiple of 128)
    float sumsq = 0.0f;
    for (int h = tid; h < L; h += 256) {
        float x = a_row[h];
        if (p_row != nullptr) x += p_row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_sum32(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) {
        tot = warp_sum32(tot);
        if (tid == 0) s_warp[0] = rsqrtf(tot / (float)L + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const int n_blk128 = L >> 7;
    for (int b128 = wid; b128 < n_blk128; b128 += 8) {
        const int base = b128 * 128;
        float x0 = a_row[base + lane + 0]  + (p_row ? p_row[base + lane + 0]  : 0.0f);
        float x1 = a_row[base + lane + 32] + (p_row ? p_row[base + lane + 32] : 0.0f);
        float x2 = a_row[base + lane + 64] + (p_row ? p_row[base + lane + 64] : 0.0f);
        float x3 = a_row[base + lane + 96] + (p_row ? p_row[base + lane + 96] : 0.0f);
        const __nv_bfloat16 b0 = __float2bfloat16(x0 * inv_rms * __bfloat162float(norm_w[base + lane + 0]));
        const __nv_bfloat16 b1 = __float2bfloat16(x1 * inv_rms * __bfloat162float(norm_w[base + lane + 32]));
        const __nv_bfloat16 b2 = __float2bfloat16(x2 * inv_rms * __bfloat162float(norm_w[base + lane + 64]));
        const __nv_bfloat16 b3 = __float2bfloat16(x3 * inv_rms * __bfloat162float(norm_w[base + lane + 96]));
        dst[base + lane + 0]  = b0;
        dst[base + lane + 32] = b1;
        dst[base + lane + 64] = b2;
        dst[base + lane + 96] = b3;
        if (out_q8 != nullptr) {
            float v0 = __bfloat162float(b0);
            float v1 = __bfloat162float(b1);
            float v2 = __bfloat162float(b2);
            float v3 = __bfloat162float(b3);
            if (do_fwht128) warp_fwht128_4(lane, v0, v1, v2, v3);
            const int blk = t * n_blk128 + b128;
            quantize_half64_to_q8_1(lane, v0, v1, out_q8[blk * 2 + 0]);
            quantize_half64_to_q8_1(lane, v2, v3, out_q8[blk * 2 + 1]);
        }
    }
}

__device__ __forceinline__ float strata_bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// Fused WideResidual(R=3) Read + RMSNorm(f32->bf16) + Optional FWHT128/Q8_1 (2 kernels -> 1 kernel, bit-exact).
// Warp wid owns whole 128-element chunks b128 = wid + k*8 so FWHT128+Q8_1 runs completely in registers with 0 global reload.
template <int MAX_ITERS>
__global__ void __launch_bounds__(256, 2)
k_strata_wide_read_rmsnorm_q8(const float* __restrict__ streams,
                              const float* __restrict__ read_param,
                              const __nv_bfloat16* __restrict__ norm_w,
                              __nv_bfloat16* __restrict__ out_bf16,
                              NcBlockQ8_1_G64* __restrict__ out_q8,
                              bool do_fwht128,
                              int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const int n_blk128 = H >> 7;
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : (1.0f / (1.0f + expf(-read_param[0])));
    const float f1 = prebaked ? read_param[1] : (1.0f / (1.0f + expf(-read_param[1])));
    const float f2 = prebaked ? read_param[2] : (1.0f / (1.0f + expf(-read_param[2])));

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[MAX_ITERS];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int b128 = wid + k * 8;
        if (b128 < n_blk128) {
            const int i = b128 * 32 + lane;
            const float4 a = st0[i];
            const float4 b = st1[i];
            const float4 c = st2[i];
            float4 m;
            m.x = strata_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = strata_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = strata_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = strata_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_sum32(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) {
        tot = warp_sum32(tot);
        if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out_bf16 + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int b128 = wid + k * 8;
        if (b128 < n_blk128) {
            const int i = b128 * 32 + lane;
            const uint2 wbits = nw4[i];
            const float2 w01 = strata_bf162_to_f32x2(wbits.x);
            const float2 w23 = strata_bf162_to_f32x2(wbits.y);
            const float4 m = xr[k];
            uint2 ob;
            ob.x = strata_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = strata_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_q8 != nullptr) {
                const float2 y01 = strata_bf162_to_f32x2(ob.x);
                const float2 y23 = strata_bf162_to_f32x2(ob.y);
                float y0 = y01.x, y1 = y01.y, y2 = y23.x, y3 = y23.y;
                if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
                quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out_q8 + (int64_t)(t * n_blk128 + b128) * 2);
            }
        }
    }
}

__device__ __forceinline__ float d_clamped_relu2_fp32_strata(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    const float c = (inv_clamp > 0.0f) ? (clamp_scale * tanhf(x * inv_clamp)) : x;
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// Fused ClampedReLU2(bf16 in-place) + Optional FWHT128/Q8_1 (2 kernels -> 1 vectorized 0-barrier warp kernel, bit-exact).
__global__ void __launch_bounds__(128, 4)
k_strata_clamped_relu2_q8(__nv_bfloat16* __restrict__ x,
                          NcBlockQ8_1_G64* __restrict__ out_q8,
                          bool do_fwht128,
                          int n_blk128_tot,
                          float clamp_scale, float inv_clamp) {
    const int b128 = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b128 >= n_blk128_tot) return;
    const int lane = threadIdx.x & 31;
    uint2* xp = reinterpret_cast<uint2*>(x + (int64_t)b128 * 128);
    const uint2 xb = xp[lane];
    const float2 v01 = strata_bf162_to_f32x2(xb.x);
    const float2 v23 = strata_bf162_to_f32x2(xb.y);
    uint2 ob;
    ob.x = strata_f32x2_to_bf162_bits(d_clamped_relu2_fp32_strata(v01.x, clamp_scale, inv_clamp),
                                       d_clamped_relu2_fp32_strata(v01.y, clamp_scale, inv_clamp));
    ob.y = strata_f32x2_to_bf162_bits(d_clamped_relu2_fp32_strata(v23.x, clamp_scale, inv_clamp),
                                       d_clamped_relu2_fp32_strata(v23.y, clamp_scale, inv_clamp));
    xp[lane] = ob;
    if (out_q8 != nullptr) {
        const float2 y01 = strata_bf162_to_f32x2(ob.x);
        const float2 y23 = strata_bf162_to_f32x2(ob.y);
        float y0 = y01.x, y1 = y01.y, y2 = y23.x, y3 = y23.y;
        if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out_q8 + (int64_t)b128 * 2);
    }
}

// Fused GDP Gated-RMSNorm(dv=64, 2 heads/warp) + Optional FWHT128/Q8_1 (2 kernels -> 1 0-barrier warp kernel, bit-exact).
__global__ void __launch_bounds__(128, 4)
k_strata_gdp_o_norm_gated_q8(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ z,
                             const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ out_bf16,
                             NcBlockQ8_1_G64* __restrict__ out_q8,
                             bool do_fwht128,
                             int total_blk128, int n_heads, float eps) {
    const int b128 = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b128 >= total_blk128) return;
    const int lane = threadIdx.x & 31;
    const int n_pairs = n_heads >> 1;
    const int t = b128 / n_pairs;
    const int pair = b128 - t * n_pairs;
    const int half = lane >> 4;
    const int sub  = lane & 15;
    const int h = pair * 2 + half;

    const int64_t row_off = ((int64_t)t * n_heads + h) * 64;
    const int64_t w_off   = (int64_t)h * 64;
    const uint2 xb = reinterpret_cast<const uint2*>(x + row_off)[sub];
    const uint2 zb = reinterpret_cast<const uint2*>(z + row_off)[sub];
    const uint2 wb = reinterpret_cast<const uint2*>(w + w_off)[sub];
    const float2 x01 = strata_bf162_to_f32x2(xb.x);
    const float2 x23 = strata_bf162_to_f32x2(xb.y);
    const float2 z01 = strata_bf162_to_f32x2(zb.x);
    const float2 z23 = strata_bf162_to_f32x2(zb.y);
    const float2 w01 = strata_bf162_to_f32x2(wb.x);
    const float2 w23 = strata_bf162_to_f32x2(wb.y);

    const float g0 = x01.x * (z01.x / (1.0f + expf(-z01.x)));
    const float g1 = x01.y * (z01.y / (1.0f + expf(-z01.y)));
    const float g2 = x23.x * (z23.x / (1.0f + expf(-z23.x)));
    const float g3 = x23.y * (z23.y / (1.0f + expf(-z23.y)));
    const float sumsq = subwarp16_sum(fmaf(g0, g0, fmaf(g1, g1, fmaf(g2, g2, g3 * g3))));
    const float inv_rms = rsqrtf(sumsq * (1.0f / 64.0f) + eps);

    uint2 ob;
    ob.x = strata_f32x2_to_bf162_bits(g0 * inv_rms * w01.x, g1 * inv_rms * w01.y);
    ob.y = strata_f32x2_to_bf162_bits(g2 * inv_rms * w23.x, g3 * inv_rms * w23.y);
    reinterpret_cast<uint2*>(out_bf16 + row_off)[sub] = ob;

    if (out_q8 != nullptr) {
        const float2 y01 = strata_bf162_to_f32x2(ob.x);
        const float2 y23 = strata_bf162_to_f32x2(ob.y);
        float y0 = y01.x, y1 = y01.y, y2 = y23.x, y3 = y23.y;
        if (do_fwht128) warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        quantize_half64_contig_to_q8_1(lane, y0, y1, y2, y3, out_q8 + (int64_t)b128 * 2);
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
    const uint2 b4 = reinterpret_cast<const uint2*>(in_bf16 + (int64_t)blk * 128)[lane];
    const float2 v01 = strata_bf162_to_f32x2(b4.x);
    const float2 v23 = strata_bf162_to_f32x2(b4.y);
    float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
    warp_fwht128_4_contig(lane, y0, y1, y2, y3);
    uint2 ob;
    ob.x = strata_f32x2_to_bf162_bits(y0, y1);
    ob.y = strata_f32x2_to_bf162_bits(y2, y3);
    reinterpret_cast<uint2*>(out_fwht + (int64_t)blk * 128)[lane] = ob;
}

// Skip MXFP4 (w2_code==9) groups in TC prefill intermediate FWHT (saves 35% on Compact, 85% on Ultra!).
__global__ void __launch_bounds__(128)
k_strata_bf16_fwht128_groups(const NcStrataMoeGroup* __restrict__ groups, int n_groups,
                             const __nv_bfloat16* __restrict__ inter_bf16,
                             __nv_bfloat16* __restrict__ inter_fwht_bf16,
                             int blks_per_row) {
    const int gi = blockIdx.y;
    if (gi >= n_groups || groups[gi].w2_code == 9) return;
    const int b_local = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b_local >= blks_per_row) return;
    const int tok_start = groups[gi].tok_start;
    const int tc        = groups[gi].tok_count;
    const int lane      = threadIdx.x & 31;
    for (int m = 0; m < tc; ++m) {
        const int blk = (tok_start + m) * blks_per_row + b_local;
        const uint2 b4 = reinterpret_cast<const uint2*>(inter_bf16 + (int64_t)blk * 128)[lane];
        const float2 v01 = strata_bf162_to_f32x2(b4.x);
        const float2 v23 = strata_bf162_to_f32x2(b4.y);
        float y0 = v01.x, y1 = v01.y, y2 = v23.x, y3 = v23.y;
        warp_fwht128_4_contig(lane, y0, y1, y2, y3);
        uint2 ob;
        ob.x = strata_f32x2_to_bf162_bits(y0, y1);
        ob.y = strata_f32x2_to_bf162_bits(y2, y3);
        reinterpret_cast<uint2*>(inter_fwht_bf16 + (int64_t)blk * 128)[lane] = ob;
    }
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint4 pack_bf16x8_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
    const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f0, f1));
    const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f2, f3));
    const __nv_bfloat162 p2 = __float22bfloat162_rn(make_float2(f4, f5));
    const __nv_bfloat162 p3 = __float22bfloat162_rn(make_float2(f6, f7));
    uint4 out;
    memcpy(&out.x, &p0, 4);
    memcpy(&out.y, &p1, 4);
    memcpy(&out.z, &p2, 4);
    memcpy(&out.w, &p3, 4);
    return out;
}

// Coalesced K_TILE=64 weight-tile loader (64 rows x 64 cols, 4 contiguous threads/row x 32 rows x 2 passes):
// MXFP4 reads 32B/row = 1 exact DRAM sector; E8P & S3_K match 1 exact 64-weight sub-group (2x fewer header loads!).
__device__ __forceinline__ void d_load_strata_w_tile64_k64(
    uint8_t code, const uint8_t* __restrict__ w_ptr,
    const uint2 s_e8p[256], __nv_bfloat16 s_W[64][72],
    int row0, int out_dim, int in_dim, int blk64, int tid) {
    const int rr_base = tid >> 2;  // 0..31 (32 rows/pass)
    const int q       = tid & 3;   // 0..3  (16 weights/thread -> 64 contiguous weights/row)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int rr = pass * 32 + rr_base;
        const int gr = row0 + rr;
        uint4* dst0 = reinterpret_cast<uint4*>(&s_W[rr][q * 16 + 0]);
        uint4* dst1 = reinterpret_cast<uint4*>(&s_W[rr][q * 16 + 8]);
        if (gr >= out_dim) {
            *dst0 = make_uint4(0, 0, 0, 0);
            *dst1 = make_uint4(0, 0, 0, 0);
            continue;
        }
        if (code == 9) {
            const int n_blocks = in_dim >> 5;
            const int blk32 = (blk64 << 1) + (q >> 1);
            const size_t nib_bytes = (size_t)out_dim * (size_t)(in_dim >> 1);
            const uint8_t* wp = w_ptr + (int64_t)gr * (in_dim >> 1) + blk64 * 32 + q * 8;
            const float sc_half = 0.5f * ue8m0_to_f32_dev(__ldg(w_ptr + nib_bytes + (int64_t)gr * n_blocks + blk32));
            const uint2 w2 = strata_ld_cs_u2(reinterpret_cast<const uint2*>(wp));
            float a0, a1, a2, a3, a4, a5, a6, a7;
            decode8_mxfp4_scaled_strata(w2.x, sc_half, a0, a1, a2, a3, a4, a5, a6, a7);
            *dst0 = pack_bf16x8_u4(a0, a1, a2, a3, a4, a5, a6, a7);
            decode8_mxfp4_scaled_strata(w2.y, sc_half, a0, a1, a2, a3, a4, a5, a6, a7);
            *dst1 = pack_bf16x8_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        } else if (code == 3) {
            const int n_sb = in_dim >> 8;
            const int sb   = blk64 >> 2;
            const int sub  = blk64 & 3;
            const int in_g = q << 4;
            const uint8_t* sblk = w_ptr + ((int64_t)gr * n_sb + sb) * 102;
            const float eff = ld_fp16_u16_aligned(sblk) * ((float)__ldg(sblk + 2 + sub) * (1.0f / 255.0f));
            const uint8_t* pl = sblk + 6;
            const uint16_t* p16_lo = reinterpret_cast<const uint16_t*>(pl + sub * 16 + (in_g >> 2));
            const uint32_t lo32 = (uint32_t)strata_ld_cs_u16(p16_lo) | ((uint32_t)strata_ld_cs_u16(p16_lo + 1) << 16);
            const uint32_t hi16 = (uint32_t)strata_ld_cs_u16(reinterpret_cast<const uint16_t*>(pl + 64 + sub * 8 + (in_g >> 3)));
            auto dec3 = [&](int j) -> float {
                const uint32_t val = ((lo32 >> (j * 2)) & 3u) | (((hi16 >> j) & 1u) << 2);
                return ((float)val - 3.5f) * eff;
            };
            *dst0 = pack_bf16x8_u4(dec3(0), dec3(1), dec3(2), dec3(3), dec3(4), dec3(5), dec3(6), dec3(7));
            *dst1 = pack_bf16x8_u4(dec3(8), dec3(9), dec3(10), dec3(11), dec3(12), dec3(13), dec3(14), dec3(15));
        } else {
            const int n_sb = in_dim >> 8;
            const int sb   = blk64 >> 2;
            const int sub  = blk64 & 3;
            const int l0   = q << 1;
            const uint8_t* sblk = w_ptr + ((int64_t)gr * n_sb + sb) * 70;
            const float eff = ld_fp16_u16_aligned(sblk) * ((float)__ldg(sblk + 2 + sub) * (1.0f / 255.0f));
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(sblk + 6) + sub * 8 + l0;
            const uint32_t v0 = strata_ld_cs_u16(p16);
            const uint32_t v1 = strata_ld_cs_u16(p16 + 1);
            const uint2 m0 = s_e8p[v0 & 0xFFu];
            const uint2 m1 = s_e8p[v1 & 0xFFu];
            const int w0a = swar_apply_signs4(m0.x, v0 >> 8);
            const int w0b = swar_apply_signs4(m0.y, v0 >> 12);
            const int w1a = swar_apply_signs4(m1.x, v1 >> 8);
            const int w1b = swar_apply_signs4(m1.y, v1 >> 12);
            auto b8 = [&](int w, int j) -> float { return (float)(int8_t)((w >> (j * 8)) & 0xFF) * eff; };
            *dst0 = pack_bf16x8_u4(b8(w0a, 0), b8(w0a, 1), b8(w0a, 2), b8(w0a, 3),
                                   b8(w0b, 0), b8(w0b, 1), b8(w0b, 2), b8(w0b, 3));
            *dst1 = pack_bf16x8_u4(b8(w1a, 0), b8(w1a, 1), b8(w1a, 2), b8(w1a, 3),
                                   b8(w1b, 0), b8(w1b, 1), b8(w1b, 2), b8(w1b, 3));
        }
    }
}
#endif

// Super-Hybrid BF16 WMMA TC prefill: 128 thr (64 rows/blk) + coalesced K_TILE=64 (half barriers, full DRAM sectors)
// + full 4-tile weight reuse across up to 64 tokens (scalar c0..c3 register accumulators -> 0 local spills across all 6 SMs!).
__global__ void __launch_bounds__(128, 4)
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
    const int      row0      = blockIdx.x * 64;
    const int      tid       = threadIdx.x;
    const int      wid       = tid >> 5;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ uint2   s_e8p[256];
    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = tok_ids[tok_start + tid];
    if (w1_code == 7) {
        s_e8p[tid]       = c_nc_e8p_u2[tid];
        s_e8p[tid + 128] = c_nc_e8p_u2[tid + 128];
    }
    __syncthreads();

    __shared__ alignas(16) union {
        struct {
            __nv_bfloat16 A[64][72];
            __nv_bfloat16 W[64][72];
        } ab;
        float C[16][64];
    } smem;

    const __nv_bfloat16* x_src = (w1_code == 9) ? latent_bf16 : latent_fwht_bf16;
    const int n_blocks64 = latent_dim >> 6;
    const int n_tiles    = (cnt + 15) >> 4; // 1..4
    const int ar = tid >> 3;                // 0..15 (16 rows)
    const int ac = (tid & 7) << 3;          // 0,8,..,56 (8 threads = 128B full cache line per row!)

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    nvcuda::wmma::fill_fragment(c0, 0.0f);
    if (n_tiles > 1) nvcuda::wmma::fill_fragment(c1, 0.0f);
    if (n_tiles > 2) nvcuda::wmma::fill_fragment(c2, 0.0f);
    if (n_tiles > 3) nvcuda::wmma::fill_fragment(c3, 0.0f);

    for (int blk64 = 0; blk64 < n_blocks64; ++blk64) {
        d_load_strata_w_tile64_k64(w1_code, w1_ptr, s_e8p, smem.ab.W, row0, inter_dim, latent_dim, blk64, tid);
        for (int s = 0; s < n_tiles; ++s) {
            const int ti = s * 16 + ar;
            if (ti < cnt) {
                *reinterpret_cast<uint4*>(&smem.ab.A[ti][ac]) = __ldg(reinterpret_cast<const uint4*>(
                    x_src + (int64_t)s_toks[ti] * latent_dim + blk64 * 64 + ac));
            } else {
                *reinterpret_cast<uint4*>(&smem.ab.A[ti][ac]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            nvcuda::wmma::load_matrix_sync(b, &smem.ab.W[wid * 16][kk], 72);
            nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[0][kk], 72);
            nvcuda::wmma::mma_sync(c0, a, b, c0);
            if (n_tiles > 1) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[16][kk], 72);
                nvcuda::wmma::mma_sync(c1, a, b, c1);
            }
            if (n_tiles > 2) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[32][kk], 72);
                nvcuda::wmma::mma_sync(c2, a, b, c2);
            }
            if (n_tiles > 3) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[48][kk], 72);
                nvcuda::wmma::mma_sync(c3, a, b, c3);
            }
        }
        __syncthreads();
    }

    for (int s = 0; s < n_tiles; ++s) {
        const int t0 = s * 16;
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        if (s == 0)      nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c0, 64, nvcuda::wmma::mem_row_major);
        else if (s == 1) nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c1, 64, nvcuda::wmma::mem_row_major);
        else if (s == 2) nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c2, 64, nvcuda::wmma::mem_row_major);
        else             nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c3, 64, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            if (row0 + c < inter_dim) {
                inter_bf16[(int64_t)(tok_start + t0 + r) * inter_dim + row0 + c] =
                    d_clamped_relu2_strata_bf16(smem.C[r][c], clamp_scale, inv_clamp);
            }
        }
        __syncthreads();
    }
#else
    (void)groups; (void)n_groups; (void)tok_ids; (void)latent_bf16; (void)latent_fwht_bf16;
    (void)inter_bf16; (void)latent_dim; (void)inter_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(128, 4)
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
    const int      row0      = blockIdx.x * 64;
    const int      tid       = threadIdx.x;
    const int      wid       = tid >> 5;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ uint2   s_e8p[256];
    __shared__ int32_t s_toks[64];
    __shared__ float   s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = tok_ids[tok_start + tid];
        s_wts[tid]  = tok_wts[tok_start + tid];
    }
    if (w2_code == 7) {
        s_e8p[tid]       = c_nc_e8p_u2[tid];
        s_e8p[tid + 128] = c_nc_e8p_u2[tid + 128];
    }
    __syncthreads();

    __shared__ alignas(16) union {
        struct {
            __nv_bfloat16 A[64][72];
            __nv_bfloat16 W[64][72];
        } ab;
        float C[16][64];
    } smem;

    const __nv_bfloat16* x_src = (w2_code == 9) ? inter_bf16 : inter_fwht_bf16;
    const int n_blocks64 = inter_dim >> 6;
    const int n_tiles    = (cnt + 15) >> 4; // 1..4
    const int ar = tid >> 3;
    const int ac = (tid & 7) << 3;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    nvcuda::wmma::fill_fragment(c0, 0.0f);
    if (n_tiles > 1) nvcuda::wmma::fill_fragment(c1, 0.0f);
    if (n_tiles > 2) nvcuda::wmma::fill_fragment(c2, 0.0f);
    if (n_tiles > 3) nvcuda::wmma::fill_fragment(c3, 0.0f);

    for (int blk64 = 0; blk64 < n_blocks64; ++blk64) {
        d_load_strata_w_tile64_k64(w2_code, w2_ptr, s_e8p, smem.ab.W, row0, latent_dim, inter_dim, blk64, tid);
        for (int s = 0; s < n_tiles; ++s) {
            const int ti = s * 16 + ar;
            if (ti < cnt) {
                *reinterpret_cast<uint4*>(&smem.ab.A[ti][ac]) = __ldg(reinterpret_cast<const uint4*>(
                    x_src + (int64_t)(tok_start + ti) * inter_dim + blk64 * 64 + ac));
            } else {
                *reinterpret_cast<uint4*>(&smem.ab.A[ti][ac]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            nvcuda::wmma::load_matrix_sync(b, &smem.ab.W[wid * 16][kk], 72);
            nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[0][kk], 72);
            nvcuda::wmma::mma_sync(c0, a, b, c0);
            if (n_tiles > 1) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[16][kk], 72);
                nvcuda::wmma::mma_sync(c1, a, b, c1);
            }
            if (n_tiles > 2) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[32][kk], 72);
                nvcuda::wmma::mma_sync(c2, a, b, c2);
            }
            if (n_tiles > 3) {
                nvcuda::wmma::load_matrix_sync(a, &smem.ab.A[48][kk], 72);
                nvcuda::wmma::mma_sync(c3, a, b, c3);
            }
        }
        __syncthreads();
    }

    for (int s = 0; s < n_tiles; ++s) {
        const int t0 = s * 16;
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        if (s == 0)      nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c0, 64, nvcuda::wmma::mem_row_major);
        else if (s == 1) nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c1, 64, nvcuda::wmma::mem_row_major);
        else if (s == 2) nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c2, 64, nvcuda::wmma::mem_row_major);
        else             nvcuda::wmma::store_matrix_sync(&smem.C[0][wid * 16], c3, 64, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * smem.C[r][c]);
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

void nc_strata_bf16_to_f32_and_fwht128_q8_gpu(const __nv_bfloat16* x, float* out_f32, NcBlockQ8_1_G64* out_q8,
                                              int T, int K, cudaStream_t stream, bool do_fwht128,
                                              float* zero_accum, float* out_f32_host,
                                              __nv_bfloat16* out_bf16_host) {
    const int n_blk128 = T * (K >> 7);
    const int grid = (n_blk128 + 3) / 4;
    k_strata_bf16_to_f32_and_fwht128_q8<<<grid, 128, 0, stream>>>(
        x, out_f32, out_q8, zero_accum, out_f32_host, out_bf16_host, n_blk128, do_fwht128);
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
                       cudaStream_t stream, size_t scratch_elems,
                       const uint8_t* pre_q8) {
    if (M <= 6 && (pre_q8 != nullptr || act_scratch != nullptr)) {
        const NcBlockQ8_1_G64* x_q8 = nullptr;
        if (pre_q8 != nullptr) {
            x_q8 = reinterpret_cast<const NcBlockQ8_1_G64*>(pre_q8);
        } else {
            auto* dst_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
            nc_fwht128_quant_q8_1_bf16_gpu(A, dst_q8, M, W.K, stream, W.fwht128);
            x_q8 = dst_q8;
        }
        const int r2_warps = (W.N <= 4096) ? 2 : 4;
        const int r2_rows  = r2_warps * 2;
        const int r2_blks  = (W.N + r2_rows - 1) / r2_rows;
        const int r2_thrs  = r2_warps * 32;
        if (M == 1 && W.N >= 64) {
            k_s8k_gemv_dp4a_m1_r2<__nv_bfloat16><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 2 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 2><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 3 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 3><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 4 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 4><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 5 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<__nv_bfloat16, 5><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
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
                           cudaStream_t stream, size_t scratch_elems,
                           const uint8_t* pre_q8) {
    if (M <= 6 && (pre_q8 != nullptr || act_scratch != nullptr)) {
        const NcBlockQ8_1_G64* x_q8 = nullptr;
        if (pre_q8 != nullptr) {
            x_q8 = reinterpret_cast<const NcBlockQ8_1_G64*>(pre_q8);
        } else {
            auto* dst_q8 = reinterpret_cast<NcBlockQ8_1_G64*>(act_scratch);
            nc_fwht128_quant_q8_1_bf16_gpu(A, dst_q8, M, W.K, stream, W.fwht128);
            x_q8 = dst_q8;
        }
        const int r2_warps = (W.N <= 4096) ? 2 : 4;
        const int r2_rows  = r2_warps * 2;
        const int r2_blks  = (W.N + r2_rows - 1) / r2_rows;
        const int r2_thrs  = r2_warps * 32;
        if (M == 1 && W.N >= 64) {
            k_s8k_gemv_dp4a_m1_r2<float><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 2 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 2><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 3 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 3><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 4 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 4><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
        } else if (M == 5 && W.N >= 64) {
            k_s8k_gemv_dp4a_m_r2<float, 5><<<r2_blks, r2_thrs, 0, stream>>>(W.raw, x_q8, C, W.N, W.K);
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
                             bool any_w2_fwht, cudaStream_t stream,
                             const __nv_bfloat16* latent_bf16) {
    (void)latent_f32;
    if (n_tasks <= 0 || latent_bf16 == nullptr) return;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(inter_f32);
    dim3 g1((inter_dim + NC_STRATA_W1_ROWS_PER_BLK - 1) / NC_STRATA_W1_ROWS_PER_BLK, n_tasks);
    k_strata_moe_w1_tasks<<<g1, 128, 0, stream>>>(
        d_tasks, n_tasks, latent_bf16, latent_q8, inter_bf16, latent_dim, inter_dim, clamp_scale, inv_clamp);
    if (any_w2_fwht) {
        const int blks_per_row = inter_dim >> 7;
        dim3 gq((blks_per_row + 3) / 4, n_tasks);
        k_fwht128_quant_q8_1_tasks<<<gq, 128, 0, stream>>>(d_tasks, n_tasks, inter_bf16, inter_q8, blks_per_row);
    }
    dim3 g2((latent_dim + NC_STRATA_W2_ROWS_PER_BLK - 1) / NC_STRATA_W2_ROWS_PER_BLK, n_tasks);
    k_strata_moe_w2_tasks<<<g2, 128, 0, stream>>>(
        d_tasks, n_tasks, inter_bf16, inter_q8, latent_accum, latent_dim, inter_dim);
}

void nc_strata_moe_grouped_gpu(const NcStrataMoeGroup* d_groups, int n_groups, int total_tasks,
                               const int32_t* d_tok_ids, const float* d_tok_wts,
                               const float* latent_f32, const NcBlockQ8_1_G64* latent_q8,
                               float* inter_f32, NcBlockQ8_1_G64* inter_q8,
                               float* latent_accum,
                               int latent_dim, int inter_dim, float clamp_scale,
                               bool any_w2_fwht, cudaStream_t stream,
                               int T, __nv_bfloat16* latent_bf16, bool use_tc,
                               bool skip_lat_prep, bool latent_bf16_ready) {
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
            if (latent_bf16_ready) {
                k_strata_bf16_fwht128<<<(n_lat_blk + 3) / 4, 128, 0, stream>>>(
                    latent_bf16, lat_fwht_bf16, n_lat_blk);
            } else {
                k_strata_f32_to_bf16_and_fwht128<<<(n_lat_blk + 3) / 4, 128, 0, stream>>>(
                    latent_f32, latent_bf16, lat_fwht_bf16, n_lat_blk);
            }
        }

        auto* inter_bf16      = reinterpret_cast<__nv_bfloat16*>(inter_f32);
        auto* inter_fwht_bf16 = inter_bf16 + (size_t)total_tasks * (size_t)inter_dim;
#if !defined(STRATA_USE_HIP)
        {
            static uint32_t s_tc_carveout_mask = 0u;
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 32 &&
                ((s_tc_carveout_mask & (1u << cur_dev)) == 0u)) {
                (void)cudaFuncSetAttribute(k_strata_tc_w1_grouped, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void)cudaFuncSetAttribute(k_strata_tc_w2_grouped, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void)cudaGetLastError();
                s_tc_carveout_mask |= (1u << cur_dev);
            }
        }
#endif
        dim3 g1((inter_dim + 63) / 64, n_groups);
        k_strata_tc_w1_grouped<<<g1, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, latent_bf16, lat_fwht_bf16, inter_bf16,
            latent_dim, inter_dim, clamp_scale, inv_clamp);
        if (any_w2_fwht) {
            const int blks_per_row = inter_dim >> 7;
            dim3 gq((blks_per_row + 3) / 4, n_groups);
            k_strata_bf16_fwht128_groups<<<gq, 128, 0, stream>>>(
                d_groups, n_groups, inter_bf16, inter_fwht_bf16, blks_per_row);
        }
        dim3 g2((latent_dim + 63) / 64, n_groups);
        k_strata_tc_w2_grouped<<<g2, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, d_tok_wts, inter_bf16, inter_fwht_bf16,
            latent_accum, latent_dim, inter_dim);
        return;
    }

    if (latent_bf16 == nullptr) return;
    if (!latent_bf16_ready && !skip_lat_prep && T > 0 && latent_f32 != nullptr) {
        const int64_t n_lat = (int64_t)T * (int64_t)latent_dim;
        k_strata_f32_to_bf16<<<(int)((n_lat + 255) / 256), 256, 0, stream>>>(latent_f32, latent_bf16, n_lat);
    }
    auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(inter_f32);
    dim3 g1((inter_dim + NC_STRATA_W1_ROWS_PER_BLK - 1) / NC_STRATA_W1_ROWS_PER_BLK, n_groups);
    dim3 g2((latent_dim + NC_STRATA_W2_ROWS_PER_BLK - 1) / NC_STRATA_W2_ROWS_PER_BLK, n_groups);
    const int blks_per_row = inter_dim >> 7;
    dim3 gq((blks_per_row + 3) / 4, n_groups);
    if (T > 0 && T <= 3) {
        k_strata_moe_w1_grouped<3><<<g1, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, latent_bf16, latent_q8, inter_bf16, latent_dim, inter_dim, clamp_scale, inv_clamp);
        if (any_w2_fwht) k_fwht128_quant_q8_1_groups<<<gq, 128, 0, stream>>>(d_groups, n_groups, inter_bf16, inter_q8, blks_per_row);
        k_strata_moe_w2_grouped<3><<<g2, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, d_tok_wts, inter_bf16, inter_q8, latent_accum, latent_dim, inter_dim);
    } else if (T == 4) {
        k_strata_moe_w1_grouped<4><<<g1, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, latent_bf16, latent_q8, inter_bf16, latent_dim, inter_dim, clamp_scale, inv_clamp);
        if (any_w2_fwht) k_fwht128_quant_q8_1_groups<<<gq, 128, 0, stream>>>(d_groups, n_groups, inter_bf16, inter_q8, blks_per_row);
        k_strata_moe_w2_grouped<4><<<g2, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, d_tok_wts, inter_bf16, inter_q8, latent_accum, latent_dim, inter_dim);
    } else {
        k_strata_moe_w1_grouped<8><<<g1, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, latent_bf16, latent_q8, inter_bf16, latent_dim, inter_dim, clamp_scale, inv_clamp);
        if (any_w2_fwht) k_fwht128_quant_q8_1_groups<<<gq, 128, 0, stream>>>(d_groups, n_groups, inter_bf16, inter_q8, blks_per_row);
        k_strata_moe_w2_grouped<8><<<g2, 128, 0, stream>>>(
            d_groups, n_groups, d_tok_ids, d_tok_wts, inter_bf16, inter_q8, latent_accum, latent_dim, inter_dim);
    }
}

void nc_strata_wait_add_rmsnorm_q8_gpu(
    const volatile uint32_t* d_flag_dev, uint32_t want_val,
    const float* latent_accum, const float* peer_out,
    const __nv_bfloat16* norm_w, __nv_bfloat16* out_bf16,
    NcBlockQ8_1_G64* out_q8, bool do_fwht128,
    int T, int L, float eps, cudaStream_t stream,
    const volatile uint32_t* d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* d_timed_out) {
    if (T <= 0 || L <= 0) return;
    k_strata_wait_add_rmsnorm_q8<<<T, 256, 0, stream>>>(
        d_flag_dev, want_val, latent_accum, peer_out, norm_w, out_bf16,
        out_q8, do_fwht128, L, eps, d_abort_dev, timeout_ns, d_timed_out);
}

void nc_strata_wide_read_rmsnorm_q8_gpu(
    const float* streams, const float* read_param,
    const __nv_bfloat16* norm_w, __nv_bfloat16* out_bf16,
    NcBlockQ8_1_G64* out_q8, bool do_fwht128,
    int T, int H, float eps, bool prebaked, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    if (H <= 3072) {
        k_strata_wide_read_rmsnorm_q8<3><<<T, 256, 0, stream>>>(
            streams, read_param, norm_w, out_bf16, out_q8, do_fwht128, H, eps, prebaked);
    } else {
        k_strata_wide_read_rmsnorm_q8<6><<<T, 256, 0, stream>>>(
            streams, read_param, norm_w, out_bf16, out_q8, do_fwht128, H, eps, prebaked);
    }
}

void nc_strata_clamped_relu2_q8_gpu(
    __nv_bfloat16* x, NcBlockQ8_1_G64* out_q8, bool do_fwht128,
    int T, int K, float clamp_scale, cudaStream_t stream) {
    if (T <= 0 || K <= 0) return;
    const int n_blk128_tot = T * (K >> 7);
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    k_strata_clamped_relu2_q8<<<(n_blk128_tot + 3) / 4, 128, 0, stream>>>(
        x, out_q8, do_fwht128, n_blk128_tot, clamp_scale, inv_clamp);
}

void nc_strata_gdp_o_norm_gated_q8_gpu(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out_bf16, NcBlockQ8_1_G64* out_q8, bool do_fwht128,
    int T, int n_heads, float eps, cudaStream_t stream) {
    if (T <= 0 || n_heads <= 0) return;
    const int total_blk128 = T * (n_heads >> 1);
    k_strata_gdp_o_norm_gated_q8<<<(total_blk128 + 3) / 4, 128, 0, stream>>>(
        x, z, w, out_bf16, out_q8, do_fwht128, total_blk128, n_heads, eps);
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
