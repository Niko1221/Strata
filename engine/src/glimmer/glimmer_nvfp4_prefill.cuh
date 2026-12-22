#pragma once
// engine/src/glimmer/glimmer_nvfp4_prefill.cuh
// Clean-room MIT Blackwell (sm_120a / sm_121a) cuBLASLt NVFP4 (CUDA_R_4F_E2M1, VEC16_UE4M3)
// full-matrix / tiled dense prefill and batched decode GEMM.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// - Fast FP32 [T, K] -> contiguous E2M1 [T_pad, K/2] + swizzled 128x4 VEC16_UE4M3 activation quantizer
//   with optional CUDA-Graph-safe dynamic global scale (zero-touch early exit when amax in [0.25, 2400]).
// - Zero-loss native GGUF NVFP4 (qtype 40) split-half -> contiguous E2M1 + swizzled UE4M3 bit-permute repacker.
// - Direct all-24-GGUF -> NVFP4 tile dequantizer (0 register spills on sm_120a, zero FP16/BF16 temp).
// - Single-buffer full-matrix shot when N fits in total pool (~75 MiB for 19968x6656), with automatic
//   double-buffered ping-pong fallback for larger shapes (e.g. lm_head).

#include "nc_iq_tables.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#include <cuda_fp4.h>
#define GLIMMER_NVFP4LT_HAS_TOOLKIT 1
#else
#define GLIMMER_NVFP4LT_HAS_TOOLKIT 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace strata::glimmer::nvfp4lt {

// Fixed power-of-2 prescale applied to non-NVFP4 (qtype != 40) weights before UE4M3 encoding:
// keeps typical transformer weight blocks (amax_16 in [0.0015, 42.0]) squarely in normal UE4M3
// without an extra amax pass; exact reciprocal (1/64) folds cleanly into cuBLASLt alpha.
inline constexpr float kGenericWeightScale = 64.0f;

inline bool available(int sm_major, int sm_minor) noexcept {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    return (sm_major == 12) && (sm_minor == 0 || sm_minor == 1);
#else
    (void)sm_major;
    (void)sm_minor;
    return false;
#endif
}

inline float weight_alpha_for_qtype(int qtype, float nvfp4_scale) noexcept {
    return (qtype == 40) ? nvfp4_scale : (1.0f / kGenericWeightScale);
}

inline size_t act_fp4_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0 || (max_K & 31) != 0) return 0u;
    const int t_pad = (max_T + 15) & ~15;
    return static_cast<size_t>(t_pad) * static_cast<size_t>(max_K >> 1);
}

inline size_t act_sf_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0 || (max_K & 31) != 0) return 0u;
    const int t_pad = (max_T + 15) & ~15;
    const int rows_pad = (t_pad + 127) & ~127;
    const int kb16_pad = ((max_K >> 4) + 3) & ~3;
    return static_cast<size_t>(rows_pad) * static_cast<size_t>(kb16_pad);
}

namespace detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && GLIMMER_NVFP4LT_HAS_TOOLKIT
#define GLIMMER_NVFP4LT_DEV 1
#else
#define GLIMMER_NVFP4LT_DEV 0
#endif

__host__ __device__ __forceinline__ size_t align256(size_t n) noexcept {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __device__ __forceinline__ size_t row_bytes_for_qtype(int qtype, int K) noexcept {
    if (K <= 0) return 0u;
    switch (qtype) {
        case 0:  return static_cast<size_t>(K) * 4u;
        case 1:  return static_cast<size_t>(K) * 2u;
        case 30: return static_cast<size_t>(K) * 2u;
        case 2:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;   // Q4_0
        case 3:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 20u;   // Q4_1
        case 6:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 22u;   // Q5_0
        case 7:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 24u;   // Q5_1
        case 8:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 34u;   // Q8_0
        case 10: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 84u;   // Q2_K
        case 11: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;  // Q3_K
        case 12: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 144u;  // Q4_K
        case 13: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 176u;  // Q5_K
        case 14: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 210u;  // Q6_K
        case 16: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 66u;   // IQ2_XXS
        case 17: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 74u;   // IQ2_XS
        case 18: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 98u;   // IQ3_XXS
        case 19: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 50u;   // IQ1_S
        case 20: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;   // IQ4_NL
        case 21: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;  // IQ3_S
        case 22: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 82u;   // IQ2_S
        case 23: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;  // IQ4_XS
        case 29: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 56u;   // IQ1_M
        case 39: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 17u;   // MXFP4
        case 40: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 36u;   // NVFP4
        case 42: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 18u;   // Q2_0
        default: return 0u;
    }
}

// Blackwell cuBLASLt 128x4 scale factor tile swizzle (identical for VEC32_UE8M0 and VEC16_UE4M3).
__device__ __forceinline__ size_t sf_swizzle_off(int r, int kb, int kb_pad) {
    const int rt = r >> 7;
    const int rm = r & 127;
    const int kt = kb >> 2;
    const int rk = kb & 3;
    const int outer_m = rm & 31;
    const int inner_m = rm >> 5;
    return (static_cast<size_t>(rt) * static_cast<size_t>(kb_pad >> 2) + static_cast<size_t>(kt)) * 512u +
           static_cast<size_t>(outer_m) * 16u + static_cast<size_t>(inner_m) * 4u + static_cast<size_t>(rk);
}

__device__ __forceinline__ uint16_t ld_u16_u(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_u(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint32_t ld_u32_fast(const uint8_t* p, bool aligned4) {
    return aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(p)) : ld_u32_u(p);
}

__device__ __forceinline__ uint2 ld_u64_fast(const uint8_t* p, bool aligned8) {
    if (aligned8) {
        return __ldg(reinterpret_cast<const uint2*>(p));
    }
    return make_uint2(ld_u32_u(p), ld_u32_u(p + 4));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_u(p)));
}

__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void decode_k4_sc_mn(int idx, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (idx < 4) {
        sc = static_cast<uint8_t>(__ldg(sc12 + idx) & 63u);
        mn = static_cast<uint8_t>(__ldg(sc12 + idx + 4) & 63u);
    } else {
        const uint8_t lo = __ldg(sc12 + idx + 4);
        sc = static_cast<uint8_t>((lo & 0x0Fu) | ((__ldg(sc12 + idx - 4) >> 6) << 4));
        mn = static_cast<uint8_t>((lo >> 4) | ((__ldg(sc12 + idx) >> 6) << 4));
    }
}

// Compact low 4-bit nibbles from each of the 4 bytes of x -> packed uint16 (n0 | n1<<4 | n2<<8 | n3<<12).
__device__ __forceinline__ uint32_t compact_lo4(uint32_t x) {
    x &= 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    return (x | (x >> 8)) & 0x0000FFFFu;
}

#if GLIMMER_NVFP4LT_DEV

__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f) || !isfinite(x)) {
        decoded_scale = 0.0f;
        return 0u;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = static_cast<float>(fp8);
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}

__device__ __forceinline__ uint32_t pack8_f32_to_e2m1_u32(const float (&v)[8], float inv) {
    const uint32_t b0 = pack_e2m1x2(v[0] * inv, v[1] * inv);
    const uint32_t b1 = pack_e2m1x2(v[2] * inv, v[3] * inv);
    const uint32_t b2 = pack_e2m1x2(v[4] * inv, v[5] * inv);
    const uint32_t b3 = pack_e2m1x2(v[6] * inv, v[7] * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

#endif // GLIMMER_NVFP4LT_DEV

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
#if GLIMMER_NVFP4LT_DEV
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
#else
    (void)p;
#endif
}

// Vectorized FP32 global amax reduction (float4 fast path, CUDA Graph safe).
__global__ void __launch_bounds__(256) k_amax_f32_vec4(
    const float* __restrict__ x, int64_t n, bool aligned16, uint32_t* __restrict__ d_amax_u32) {
#if GLIMMER_NVFP4LT_DEV
    const int tid = static_cast<int>(threadIdx.x);
    float local_max = 0.0f;
    if (aligned16 && ((n & 3) == 0)) {
        const int64_t n4 = n >> 2;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n4; i += stride) {
            const float4 v = __ldg(x4 + i);
            const float a0 = isfinite(v.x) ? fabsf(v.x) : 0.0f;
            const float a1 = isfinite(v.y) ? fabsf(v.y) : 0.0f;
            const float a2 = isfinite(v.z) ? fabsf(v.z) : 0.0f;
            const float a3 = isfinite(v.w) ? fabsf(v.w) : 0.0f;
            local_max = fmaxf(local_max, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
        }
    } else {
        const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
            const float v = __ldg(x + i);
            if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
#else
    (void)x; (void)n; (void)aligned16; (void)d_amax_u32;
#endif
}

// Early-exit device-scaled FP32 output multiplier: touches ZERO bytes of Y when *d_scale == 1.0f!
__global__ void __launch_bounds__(256) k_scale_f32_dev_fast(
    float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
#if GLIMMER_NVFP4LT_DEV
    const float s = __ldg(d_scale);
    if (s == 1.0f) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    if (((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) && ((n & 3) == 0)) {
        const int64_t n4 = n >> 2;
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n4; i += stride) {
            float4 v = y4[i];
            v.x *= s; v.y *= s; v.z *= s; v.w *= s;
            y4[i] = v;
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
            y[i] *= s;
        }
    }
#else
    (void)y; (void)n; (void)d_scale;
#endif
}

// FP32 [T, K] -> contiguous E2M1 [T_pad, K/2] + swizzled 128x4 VEC16_UE4M3 [rows_pad, kb16_pad].
// 2 threads per 16-element sub-block (8 floats -> STG.32), 128 sub-blocks per CTA.
// Padded UE4M3 scale factor bytes are set to 0x00 (exact 0.0f; note 0x7F is NaN in E4M3FN!).
__global__ void __launch_bounds__(256) k_quant_f32_to_nvfp4_lt(
    const float* __restrict__ x_f32, int T, int rows_fp4, int rows_pad,
    int K, int nb16, int kb16_pad, bool aligned16,
    const uint32_t* __restrict__ d_amax_u32, float* __restrict__ d_act_scale,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    float g_act = 1.0f;
    if (d_amax_u32 != nullptr && d_act_scale != nullptr) {
        const float amax_g = __uint_as_float(__ldg(d_amax_u32));
        if (amax_g > 2400.0f) {
            g_act = amax_g * (1.0f / 2400.0f);
        } else if (amax_g > 0.0f && amax_g < 0.25f) {
            g_act = fmaxf(amax_g * (1.0f / 256.0f), 1e-12f);
        }
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            *d_act_scale = g_act;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 1; // 0..127 blocks of 16 elements per CTA
    const int sub = tid & 1;         // 0..1: 8 contiguous elements per thread
    const int kb16 = static_cast<int>(blockIdx.y) * 128 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb16 >= kb16_pad) return;

    if (r >= T || kb16 >= nb16) {
        if (r < rows_fp4 && kb16 < nb16) {
            *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                                         static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u) = 0u;
        }
        if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = 0x00u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K) +
                        static_cast<size_t>(kb16) * 16u + static_cast<size_t>(sub) * 8u;
    float v[8];
    if (aligned16) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(x_f32 + base));
        const float4 b = __ldg(reinterpret_cast<const float4*>(x_f32 + base + 4));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(x_f32 + base + i);
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = isfinite(v[i]) ? v[i] : 0.0f;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float s_sub = 0.0f;
    const float ratio = (amax > 0.0f) ? (amax / (6.0f * g_act)) : 0.0f;
    const uint8_t ue4m3 = encode_ue4m3(ratio, s_sub);
    const float denom = g_act * s_sub;
    const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;

    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                           static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u;
    *reinterpret_cast<uint32_t*>(out_fp4 + out_off) = pack8_f32_to_e2m1_u32(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = ue4m3;
#else
    (void)x_f32; (void)T; (void)rows_fp4; (void)rows_pad; (void)K; (void)nb16; (void)kb16_pad;
    (void)aligned16; (void)d_amax_u32; (void)d_act_scale; (void)out_fp4; (void)out_sf;
#endif
}

// Zero-loss native GGUF NVFP4 (qtype 40, 36B / 64 elems) -> cuBLASLt contiguous E2M1 + swizzled UE4M3.
// Pure bit-permute: 1 thread per 16-element sub-block (2x LDG.32 -> 1x STG.64 + 1B SF), zero FP32 math.
__global__ void __launch_bounds__(256) k_repack_nvfp4_to_lt(
    const uint8_t* __restrict__ w, size_t row_bytes, int rows, int rows_pad,
    int K, int nb16, int kb16_pad, bool aligned4,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    const int kb16 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb16 >= kb16_pad) return;

    if (r >= rows || kb16 >= nb16) {
        out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = 0x00u;
        return;
    }

    const int b64 = kb16 >> 2;
    const int s = kb16 & 3;
    const uint8_t* blk = w + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b64) * 36u;
    const uint8_t sc_raw = __ldg(blk + s) & 0x7Fu;
    const uint8_t sc_clean = (sc_raw == 0x7Fu) ? 0x00u : sc_raw;

    const uint8_t* qp = blk + 4u + s * 8;
    const uint32_t w0 = ld_u32_fast(qp, aligned4);
    const uint32_t w1 = ld_u32_fast(qp + 4, aligned4);

    // GGUF split-half byte i = (e[i+8] << 4) | e[i]  ->  cuBLASLt contiguous byte j = (e[2*j+1] << 4) | e[2*j].
    const uint32_t out0 = compact_lo4(w0) | (compact_lo4(w1) << 16);
    const uint32_t out1 = compact_lo4(w0 >> 4) | (compact_lo4(w1 >> 4) << 16);

    *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                              static_cast<size_t>(kb16) * 8u) = make_uint2(out0, out1);
    out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = sc_clean;
#else
    (void)w; (void)row_bytes; (void)rows; (void)rows_pad; (void)K; (void)nb16; (void)kb16_pad;
    (void)aligned4; (void)out_fp4; (void)out_sf;
#endif
}

#if GLIMMER_NVFP4LT_DEV

template <int QTYPE>
__device__ __forceinline__ void dequant_generic_v8(
    const uint8_t* row_ptr, int kb32, int sub32,
    bool aligned4, bool aligned8, bool aligned16, float (&v)[8]) {
    namespace iq = strata::nemochonk::iq;
    if constexpr (QTYPE == 0) { // F32
        const float* p = reinterpret_cast<const float*>(row_ptr) + static_cast<size_t>(kb32) * 32u + sub32 * 8;
        if (aligned16) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(p));
            const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __ldg(p + j);
        }
    } else if constexpr (QTYPE == 1) { // F16
        const uint8_t* p = row_ptr + (static_cast<size_t>(kb32) * 32u + sub32 * 8) * 2u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = ld_u32_fast(p + j * 4, aligned4);
            v[2 * j]     = __half2float(__ushort_as_half(static_cast<uint16_t>(h & 0xFFFFu)));
            v[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(h >> 16)));
        }
    } else if constexpr (QTYPE == 30) { // BF16
        const uint8_t* p = row_ptr + (static_cast<size_t>(kb32) * 32u + sub32 * 8) * 2u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = ld_u32_fast(p + j * 4, aligned4);
            v[2 * j]     = __uint_as_float((h & 0xFFFFu) << 16);
            v[2 * j + 1] = __uint_as_float(h & 0xFFFF0000u);
        }
    } else if constexpr (QTYPE == 2) { // Q4_0 (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 18u;
        const float d = ld_f16_f32(blk);
        const bool hi = (sub32 >= 2);
        const uint8_t* qp = blk + 2u + (sub32 & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(static_cast<int>((q0 >> (8 * j)) & 0x0Fu) - 8);
            v[j + 4] = d * static_cast<float>(static_cast<int>((q1 >> (8 * j)) & 0x0Fu) - 8);
        }
    } else if constexpr (QTYPE == 3) { // Q4_1 (20B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 20u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float m = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const bool hi = (sub32 >= 2);
        const uint8_t* qp = blk + 4u + (sub32 & 1) * 8;
        uint32_t q0 = ld_u32_fast(qp, aligned4);
        uint32_t q1 = ld_u32_fast(qp + 4, aligned4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = fmaf(d, static_cast<float>((q0 >> (8 * j)) & 0x0Fu), m);
            v[j + 4] = fmaf(d, static_cast<float>((q1 >> (8 * j)) & 0x0Fu), m);
        }
    } else if constexpr (QTYPE == 6) { // Q5_0 (22B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 22u;
        const float d = ld_f16_f32(blk);
        const uint32_t qh = ld_u32_u(blk + 2u);
        const bool hi = (sub32 >= 2);
        const int off = (sub32 & 1) * 8;
        uint32_t q0 = ld_u32_u(blk + 6u + off);
        uint32_t q1 = ld_u32_u(blk + 6u + off + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
        const uint32_t qh_sub = qh >> (off + (hi ? 16 : 0));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i0 = static_cast<int>(((q0 >> (8 * j)) & 0x0Fu) | (((qh_sub >> j) & 1u) << 4)) - 16;
            const int i1 = static_cast<int>(((q1 >> (8 * j)) & 0x0Fu) | (((qh_sub >> (j + 4)) & 1u) << 4)) - 16;
            v[j]     = d * static_cast<float>(i0);
            v[j + 4] = d * static_cast<float>(i1);
        }
    } else if constexpr (QTYPE == 7) { // Q5_1 (24B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 24u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float m = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t qh = ld_u32_fast(blk + 4u, aligned4);
        const bool hi = (sub32 >= 2);
        const int off = (sub32 & 1) * 8;
        const uint2 q = ld_u64_fast(blk + 8u + off, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
        const uint32_t qh_sub = qh >> (off + (hi ? 16 : 0));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t i0 = ((q0 >> (8 * j)) & 0x0Fu) | (((qh_sub >> j) & 1u) << 4);
            const uint32_t i1 = ((q1 >> (8 * j)) & 0x0Fu) | (((qh_sub >> (j + 4)) & 1u) << 4);
            v[j]     = fmaf(d, static_cast<float>(i0), m);
            v[j + 4] = fmaf(d, static_cast<float>(i1), m);
        }
    } else if constexpr (QTYPE == 8) { // Q8_0 (34B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 34u;
        const float d = ld_f16_f32(blk);
        const uint8_t* qp = blk + 2u + sub32 * 8;
        const uint32_t q0 = ld_u32_u(qp);
        const uint32_t q1 = ld_u32_u(qp + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(static_cast<int8_t>((q0 >> (8 * j)) & 0xFFu));
            v[j + 4] = d * static_cast<float>(static_cast<int8_t>((q1 >> (8 * j)) & 0xFFu));
        }
    } else if constexpr (QTYPE == 20) { // IQ4_NL (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 18u;
        const float d = ld_f16_f32(blk);
        const bool hi = (sub32 >= 2);
        const uint8_t* qp = blk + 2u + (sub32 & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(iq::c_kvalues_iq4nl[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = d * static_cast<float>(iq::c_kvalues_iq4nl[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 39) { // MXFP4 (17B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb32) * 17u;
        const float d = e8m0_half_dev(__ldg(blk));
        const bool hi = (sub32 >= 2);
        const uint8_t* qp = blk + 1u + (sub32 & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 42) { // Q2_0 (18B / 64)
        const int b64 = kb32 >> 1;
        const int half32 = kb32 & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 18u;
        const float d = ld_f16_f32(blk);
        const uint16_t b01 = ld_u16_u(blk + 2u + half32 * 8 + sub32 * 2);
        const uint32_t b0 = b01 & 0xFFu;
        const uint32_t b1 = b01 >> 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(static_cast<int>((b0 >> (2 * j)) & 3u) - 1);
            v[j + 4] = d * static_cast<float>(static_cast<int>((b1 >> (2 * j)) & 3u) - 1);
        }
    } else if constexpr (QTYPE == 10) { // Q2_K (84B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int n = ib >> 2;
        const int sh = (ib & 3) * 2;
        const int hf = sub32 >> 1;
        const int sub8 = sub32 & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 84u;
        const uint32_t dm = ld_u32_fast(blk + 80u, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint8_t scb = __ldg(blk + (2 * ib + hf));
        const float dl = d * static_cast<float>(scb & 0x0Fu);
        const float ml = dmin * static_cast<float>(scb >> 4);
        const uint8_t* qp = blk + 16u + 32 * n + 16 * hf + 8 * sub8;
        const uint32_t q0 = ld_u32_fast(qp, aligned4) >> sh;
        const uint32_t q1 = ld_u32_fast(qp + 4, aligned4) >> sh;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = fmaf(dl, static_cast<float>((q0 >> (8 * j)) & 3u), -ml);
            v[j + 4] = fmaf(dl, static_cast<float>((q1 >> (8 * j)) & 3u), -ml);
        }
    } else if constexpr (QTYPE == 11) { // Q3_K (110B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int n = ib >> 2;
        const int s = ib & 3;
        const int hf = sub32 >> 1;
        const int off = sub32 * 8;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 110u;
        const int t = 8 * n + 2 * s + hf;
        const uint8_t sb_lo = __ldg(blk + 96u + (t & 7));
        const uint8_t sb_hi = __ldg(blk + 104u + (t & 3));
        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
        const int sc = (lo4 | (hi2 << 4)) - 32;
        const float dl = ld_f16_f32(blk + 108u) * static_cast<float>(sc);
        const int hm_bit = 4 * n + s;
        const int q_sh = 2 * s;
        const uint32_t q0 = ld_u32_u(blk + 32u + 32 * n + off) >> q_sh;
        const uint32_t q1 = ld_u32_u(blk + 32u + 32 * n + off + 4) >> q_sh;
        const uint32_t h0 = ld_u32_u(blk + off) >> hm_bit;
        const uint32_t h1 = ld_u32_u(blk + off + 4) >> hm_bit;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo0 = static_cast<int>((q0 >> (8 * j)) & 3u);
            const int lo1 = static_cast<int>((q1 >> (8 * j)) & 3u);
            v[j]     = dl * static_cast<float>(((h0 >> (8 * j)) & 1u) ? lo0 : (lo0 - 4));
            v[j + 4] = dl * static_cast<float>(((h1 >> (8 * j)) & 1u) ? lo1 : (lo1 - 4));
        }
    } else if constexpr (QTYPE == 12) { // Q4_K (144B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 144u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        uint8_t sc_u = 0, mn_u = 0;
        decode_k4_sc_mn(ib, blk + 4u, sc_u, mn_u);
        const float dl = d * static_cast<float>(sc_u);
        const float ml = dmin * static_cast<float>(mn_u);
        const int pair = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const uint2 q = ld_u64_fast(blk + 16u + 32 * pair + sub32 * 8, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = fmaf(dl, static_cast<float>((q0 >> (8 * j)) & 0x0Fu), -ml);
            v[j + 4] = fmaf(dl, static_cast<float>((q1 >> (8 * j)) & 0x0Fu), -ml);
        }
    } else if constexpr (QTYPE == 13) { // Q5_K (176B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 176u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        uint8_t sc_u = 0, mn_u = 0;
        decode_k4_sc_mn(ib, blk + 4u, sc_u, mn_u);
        const float dl = d * static_cast<float>(sc_u);
        const float ml = dmin * static_cast<float>(mn_u);
        const int pair = ib >> 1;
        const bool hi = (ib & 1) != 0;
        const uint2 q = ld_u64_fast(blk + 48u + 32 * pair + sub32 * 8, aligned8);
        const uint2 h = ld_u64_fast(blk + 16u + sub32 * 8, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
        const uint32_t h0 = h.x >> ib;
        const uint32_t h1 = h.y >> ib;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t i0 = ((q0 >> (8 * j)) & 0x0Fu) | (((h0 >> (8 * j)) & 1u) << 4);
            const uint32_t i1 = ((q1 >> (8 * j)) & 0x0Fu) | (((h1 >> (8 * j)) & 1u) << 4);
            v[j]     = fmaf(dl, static_cast<float>(i0), -ml);
            v[j + 4] = fmaf(dl, static_cast<float>(i1), -ml);
        }
    } else if constexpr (QTYPE == 14) { // Q6_K (210B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int n = ib >> 2;
        const int q = ib & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 210u;
        const float d_sup = ld_f16_f32(blk + 208u);
        const int8_t sc_v = static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + (sub32 >> 1)));
        const float ds = d_sup * static_cast<float>(sc_v);
        const uint8_t* ql = blk + 64 * n + 32 * (q & 1) + sub32 * 8;
        const uint8_t* qh = blk + 128 + 32 * n + sub32 * 8;
        const int lo_sh = (q < 2) ? 0 : 4;
        const int hi_sh = 2 * q;
        const uint32_t ql0 = ld_u32_u(ql) >> lo_sh;
        const uint32_t ql1 = ld_u32_u(ql + 4) >> lo_sh;
        const uint32_t qh0 = ld_u32_u(qh) >> hi_sh;
        const uint32_t qh1 = ld_u32_u(qh + 4) >> hi_sh;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i0 = static_cast<int>(((ql0 >> (8 * j)) & 0x0Fu) | (((qh0 >> (8 * j)) & 3u) << 4)) - 32;
            const int i1 = static_cast<int>(((ql1 >> (8 * j)) & 0x0Fu) | (((qh1 >> (8 * j)) & 3u) << 4)) - 32;
            v[j]     = ds * static_cast<float>(i0);
            v[j + 4] = ds * static_cast<float>(i1);
        }
    } else if constexpr (QTYPE == 16) { // IQ2_XXS (66B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 66u;
        const float d = ld_f16_f32(blk);
        const uint32_t aux0 = ld_u32_u(blk + 2u + ib * 8);
        const uint32_t aux1 = ld_u32_u(blk + 6u + ib * 8);
        const float sc = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
        const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = sc * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            v[j] = ((signs >> j) & 1u) ? -val : val;
        }
    } else if constexpr (QTYPE == 17) { // IQ2_XS (74B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 74u;
        const float d = ld_f16_f32(blk);
        const uint16_t q16 = ld_u16_u(blk + 2u + (ib * 4 + l) * 2);
        const uint8_t scb = __ldg(blk + 66u + ib);
        const float sc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
        const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = sc * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            v[j] = ((signs >> j) & 1u) ? -val : val;
        }
    } else if constexpr (QTYPE == 18) { // IQ3_XXS (98B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 98u;
        const float d = ld_f16_f32(blk);
        const uint16_t gi = ld_u16_u(blk + 2u + ib * 8 + 2 * l);
        const uint32_t g0 = iq::c_iq3xxs_grid[gi & 0xFFu];
        const uint32_t g1 = iq::c_iq3xxs_grid[gi >> 8];
        const uint32_t aux1 = ld_u32_u(blk + 66u + ib * 4);
        const float sc = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.5f;
        const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = sc * static_cast<float>((g0 >> (8 * j)) & 0xFFu);
            const float m1 = sc * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            v[j]     = ((signs >> j) & 1u)       ? -m0 : m0;
            v[j + 4] = ((signs >> (j + 4)) & 1u) ? -m1 : m1;
        }
    } else if constexpr (QTYPE == 19) { // IQ1_S (50B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 50u;
        const float d = ld_f16_f32(blk);
        const uint16_t qhv = ld_u16_u(blk + 34u + ib * 2);
        const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
        const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gidx = static_cast<uint32_t>(__ldg(blk + 2u + ib * 4 + l)) |
                              ((static_cast<uint32_t>(qhv >> (3 * l)) & 7u) << 8);
        const uint64_t gp = iq::c_iq1s_grid[gidx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t qv = static_cast<int8_t>((gp >> (8 * j)) & 0xFFu);
            v[j] = dl * (static_cast<float>(qv) + delta);
        }
    } else if constexpr (QTYPE == 21) { // IQ3_S (110B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 110u;
        const float d = ld_f16_f32(blk);
        const uint8_t qh = __ldg(blk + 66u + ib);
        const uint16_t gi = ld_u16_u(blk + 2u + ib * 8 + 2 * l);
        const uint32_t i0 = (static_cast<uint32_t>(gi) & 0xFFu) |
                            (((static_cast<uint32_t>(qh) >> (2 * l)) & 1u) << 8);
        const uint32_t i1 = (static_cast<uint32_t>(gi) >> 8) |
                            (((static_cast<uint32_t>(qh) >> (2 * l + 1)) & 1u) << 8);
        const uint32_t g0 = iq::c_iq3s_grid[i0];
        const uint32_t g1 = iq::c_iq3s_grid[i1];
        const uint8_t sbyte = __ldg(blk + 74u + ib * 4 + l);
        const uint8_t scb = __ldg(blk + 106u + (ib >> 1));
        const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        const float sc = d * (1.0f + 2.0f * static_cast<float>(sc4));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m0 = sc * static_cast<float>((g0 >> (8 * j)) & 0xFFu);
            const float m1 = sc * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            v[j]     = ((sbyte >> j) & 1u)       ? -m0 : m0;
            v[j + 4] = ((sbyte >> (j + 4)) & 1u) ? -m1 : m1;
        }
    } else if constexpr (QTYPE == 22) { // IQ2_S (82B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 82u;
        const float d = ld_f16_f32(blk);
        const uint8_t q0 = __ldg(blk + 2u + ib * 4 + l);
        const uint8_t qh = __ldg(blk + 66u + ib);
        const uint32_t gidx = static_cast<uint32_t>(q0) | (((static_cast<uint32_t>(qh) >> (2 * l)) & 3u) << 8);
        const uint64_t grid = iq::c_iq2s_grid[gidx];
        const uint8_t sbyte = __ldg(blk + 34u + ib * 4 + l);
        const uint8_t scb = __ldg(blk + 74u + ib);
        const float sc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = sc * static_cast<float>((grid >> (8 * j)) & 0xFFu);
            v[j] = ((sbyte >> j) & 1u) ? -val : val;
        }
    } else if constexpr (QTYPE == 23) { // IQ4_XS (136B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 136u;
        const uint32_t d_sh = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(d_sh & 0xFFFFu)));
        const uint16_t sh = static_cast<uint16_t>(d_sh >> 16);
        const uint8_t sl_b = __ldg(blk + 4u + (ib >> 1));
        const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float sc = d * static_cast<float>(ls - 32);
        const bool hi = (sub32 >= 2);
        const uint2 q = ld_u64_fast(blk + 8u + ib * 16 + (sub32 & 1) * 8, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = sc * static_cast<float>(iq::c_kvalues_iq4nl[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = sc * static_cast<float>(iq::c_kvalues_iq4nl[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 29) { // IQ1_M (56B / 256)
        const int sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const int l = sub32;
        const int hf = l >> 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 56u;
        const uint2 sc64 = ld_u64_fast(blk + 48u, aligned8);
        const uint16_t sc0 = static_cast<uint16_t>(sc64.x & 0xFFFFu);
        const uint16_t sc1 = static_cast<uint16_t>(sc64.x >> 16);
        const uint16_t sc2 = static_cast<uint16_t>(sc64.y & 0xFFFFu);
        const uint16_t sc3 = static_cast<uint16_t>(sc64.y >> 16);
        const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                         ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(scale_u16));
        const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const uint16_t sc_ib = static_cast<uint16_t>(sc_pair >> (6 * (ib & 1)));
        const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
        const float dl = d * static_cast<float>(2 * sc3b + 1);
        const uint8_t qhb = __ldg(blk + 32u + 2 * ib + hf);
        const uint8_t qsb = __ldg(blk + 4 * ib + l);
        const uint32_t gidx = static_cast<uint32_t>(qsb) |
                              ((static_cast<uint32_t>(qhb) << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const uint64_t gp = iq::c_iq1s_grid[gidx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t qv = static_cast<int8_t>((gp >> (8 * j)) & 0xFFu);
            v[j] = dl * (static_cast<float>(qv) + delta);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    }
}

#endif // GLIMMER_NVFP4LT_DEV

// Unified 2-threads-per-16-element direct GGUF -> cuBLASLt NVFP4 kernel covering all non-NVFP4 formats.
// Prescales weights by kGenericWeightScale (64.0f) so typical transformer weights land in normal UE4M3.
template <int QTYPE>
__global__ void __launch_bounds__(256) k_dequant_generic_to_nvfp4_lt(
    const uint8_t* __restrict__ w, size_t row_bytes, int rows, int rows_pad,
    int K, int nb16, int kb16_pad, bool aligned4, bool aligned8, bool aligned16,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 1; // 0..127 blocks of 16 elements per CTA
    const int sub = tid & 1;         // 0..1: 8 contiguous elements per thread
    const int kb16 = static_cast<int>(blockIdx.y) * 128 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb16 >= kb16_pad) return;

    if (r >= rows || kb16 >= nb16) {
        if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = 0x00u;
        return;
    }

    const int kb32 = kb16 >> 1;
    const int sub32 = ((kb16 & 1) << 1) | sub;
    const uint8_t* row_ptr = w + static_cast<size_t>(r) * row_bytes;
    float v[8];
    dequant_generic_v8<QTYPE>(row_ptr, kb32, sub32, aligned4, aligned8, aligned16, v);

    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = isfinite(v[j]) ? (v[j] * kGenericWeightScale) : 0.0f;
        v[j] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float s_sub = 0.0f;
    const uint8_t ue4m3 = encode_ue4m3(amax * (1.0f / 6.0f), s_sub);
    const float inv = (s_sub > 0.0f && isfinite(s_sub)) ? (1.0f / s_sub) : 0.0f;

    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                           static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u;
    *reinterpret_cast<uint32_t*>(out_fp4 + out_off) = pack8_f32_to_e2m1_u32(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = ue4m3;
#else
    (void)w; (void)row_bytes; (void)rows; (void)rows_pad; (void)K; (void)nb16; (void)kb16_pad;
    (void)aligned4; (void)aligned8; (void)aligned16; (void)out_fp4; (void)out_sf;
#endif
}

// Opt-in 0-ULP bit-exact fast variant of k_dequant_generic_to_nvfp4_lt:
// - Halves encode_ue4m3 + FP32 1.0f / s_sub divisions (computed on sub == 0, broadcast to sub == 1).
// - Coalesces 4 consecutive swizzled UE4M3 scale-factor bytes (rk = 0..3) into 1 aligned uint32_t store.
// - Zero early returns before full-mask warp shuffles so partial tail warps stay divergence-safe.
template <int QTYPE>
__global__ void __launch_bounds__(256) k_dequant_generic_to_nvfp4_lt_fast(
    const uint8_t* __restrict__ w, size_t row_bytes, int rows, int rows_pad,
    int K, int nb16, int kb16_pad, bool aligned4, bool aligned8, bool aligned16,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 1; // 0..127 blocks of 16 elements per CTA
    const int sub = tid & 1;         // 0..1: 8 contiguous elements per thread
    const int kb16 = static_cast<int>(blockIdx.y) * 128 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    const bool in_bounds = (r < rows_pad) && (kb16 < kb16_pad);
    const bool valid = (r < rows) && (kb16 < nb16);

    float v[8];
    float amax = 0.0f;
    if (valid) {
        const int kb32 = kb16 >> 1;
        const int sub32 = ((kb16 & 1) << 1) | sub;
        const uint8_t* row_ptr = w + static_cast<size_t>(r) * row_bytes;
        dequant_generic_v8<QTYPE>(row_ptr, kb32, sub32, aligned4, aligned8, aligned16, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x = isfinite(v[j]) ? (v[j] * kGenericWeightScale) : 0.0f;
            v[j] = x;
            amax = fmaxf(amax, fabsf(x));
        }
    }

    // All 32 lanes participate in every warp shuffle (never early-return before shuffles).
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t ue4m3 = 0x00u;
    float inv = 0.0f;
    if (valid && sub == 0) {
        float s_sub = 0.0f;
        ue4m3 = encode_ue4m3(amax * (1.0f / 6.0f), s_sub);
        inv = (s_sub > 0.0f && isfinite(s_sub)) ? (1.0f / s_sub) : 0.0f;
    }
    const float inv_peer = __shfl_xor_sync(0xffffffffu, inv, 1);
    if (sub == 1) inv = inv_peer;

    if (valid) {
        const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                               static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u;
        *reinterpret_cast<uint32_t*>(out_fp4 + out_off) = pack8_f32_to_e2m1_u32(v, inv);
    }

    // Pack rk = 0,1,2,3 from sub == 0 lanes (grp_base + {0,2,4,6}) into one aligned uint32_t store.
    // blockIdx.y * 128 and kb16_pad are multiples of 4, and out_sf is 16B-aligned, so at
    // (lane & 7) == 0, kb16 is a multiple of 4 and sf_swizzle_off(r, kb16, kb16_pad) is 4B-aligned
    // with all 4 bytes contiguous and strictly in bounds whenever in_bounds holds.
    const int lane = tid & 31;
    const int grp_base = lane & ~7;
    const uint32_t sf_u32 = static_cast<uint32_t>(ue4m3);
    const uint32_t s1 = __shfl_sync(0xffffffffu, sf_u32, grp_base + 2);
    const uint32_t s2 = __shfl_sync(0xffffffffu, sf_u32, grp_base + 4);
    const uint32_t s3 = __shfl_sync(0xffffffffu, sf_u32, grp_base + 6);
    if (in_bounds && ((lane & 7) == 0)) {
        const uint32_t packed_sf = sf_u32 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(out_sf + sf_swizzle_off(r, kb16, kb16_pad)) = packed_sf;
    }
#else
    (void)w; (void)row_bytes; (void)rows; (void)rows_pad; (void)K; (void)nb16; (void)kb16_pad;
    (void)aligned4; (void)aligned8; (void)aligned16; (void)out_fp4; (void)out_sf;
#endif
}

// Repack T_rem (1..15) rows of swizzled UE4M3 scale factors starting at r_off into a fresh 128-row SF block.
// Padded rows use 0x00u (exact 0.0f in UE4M3; 0x7Fu is NaN!).
__global__ void __launch_bounds__(256) k_copy_sf_tail(
    const uint8_t* __restrict__ src_sf, uint8_t* __restrict__ dst_sf,
    int r_off, int t_rem, int kb16_pad) {
#if GLIMMER_NVFP4LT_DEV
    const int total = 128 * kb16_pad;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); idx < total; idx += stride) {
        const int r = idx / kb16_pad;
        const int kb = idx - r * kb16_pad;
        const uint8_t val = (r < t_rem) ? src_sf[sf_swizzle_off(r_off + r, kb, kb16_pad)] : static_cast<uint8_t>(0x00u);
        dst_sf[sf_swizzle_off(r, kb, kb16_pad)] = val;
    }
#else
    (void)src_sf; (void)dst_sf; (void)r_off; (void)t_rem; (void)kb16_pad;
#endif
}

// Scatter-copy T_rem (1..15) rows of tile_n outputs from contiguous tail_y[16, tile_n] -> y_dst[T_rem, ldc].
__global__ void __launch_bounds__(256) k_copy_tail_rows(
    const float* __restrict__ src, float* __restrict__ dst,
    int rows, int tile_n, int ldc) {
#if GLIMMER_NVFP4LT_DEV
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows || col >= tile_n) return;
    dst[static_cast<size_t>(r) * static_cast<size_t>(ldc) + static_cast<size_t>(col)] =
        src[static_cast<size_t>(r) * static_cast<size_t>(tile_n) + static_cast<size_t>(col)];
#else
    (void)src; (void)dst; (void)rows; (void)tile_n; (void)ldc;
#endif
}

// Self-contained Q8_1 block layout (matches strata::glimmer::kernels::Q81BlockRaw).
struct __align__(4) Q81BlockLt {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockLt) == 36, "Q81BlockLt must be 36 bytes");

#if GLIMMER_NVFP4LT_DEV

__device__ __forceinline__ float nvfp4_ue4m3_half_lt(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

// Branchless 2-PRMT + LOP3 unpack of 4 E2M1 nibbles packed in low 4 bits of each byte [n0, n1, n2, n3]
// -> doubled signed int8 {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}.
__device__ __forceinline__ uint32_t unpack_e2m1x2_4_nib(uint32_t u) {
    const uint32_t m = u & 0x07070707u;
    const uint32_t t = (m | (m >> 4)) & 0x00770077u;
    const uint32_t sel = t | (t >> 8);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t mask = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~mask) | (neg & mask);
}

__device__ __forceinline__ uint32_t ld_cs_u32_lt(const void* ptr) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2_lt(const void* ptr) {
    uint2 z;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(z.x), "=r"(z.y) : "l"(ptr));
    return z;
}

__device__ __forceinline__ int dp4a_s8_lt(int a, int b, int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ float q81_clamp_lt(float v) {
    return isfinite(v) ? v : 0.0f;
}

__device__ __forceinline__ void q81_write_warp_lt(float v, int lane, Q81BlockLt* dst_blk) {
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        float div_r = 0.0f;
        asm("div.full.f32 %0, %1, %2;" : "=f"(div_r) : "f"(amax), "f"(127.0f));
        d = q81_clamp_lt(div_r);
        if (amax != 0.0f && d != 0.0f) {
            asm("div.full.f32 %0, %1, %2;" : "=f"(inv_d) : "f"(1.0f), "f"(d));
        }
    }
    inv_d = __shfl_sync(0xffffffffu, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(v * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst_blk->qs[lane] = q;
    if (lane == 0) {
        dst_blk->ds = __halves2half2(__float2half(d), __float2half(q81_clamp_lt(sum)));
    }
}

#endif // GLIMMER_NVFP4LT_DEV

// Single-pass fused SwiGLU -> cuBLASLt NVFP4 (contiguous E2M1 + swizzled 128x4 VEC16_UE4M3).
// Eliminates k_swiglu_inplace + k_zero_u32 + k_amax_f32_vec4 + k_quant_f32_to_nvfp4_lt + k_scale_f32_dev_fast!
__global__ void __launch_bounds__(256) k_swiglu_quant_nvfp4_lt(
    const float* __restrict__ gate, const float* __restrict__ up,
    int T, int rows_fp4, int rows_pad, int K, int nb16, int kb16_pad, bool aligned16,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 1; // 0..127 blocks of 16 elements
    const int sub = tid & 1;         // 0..1: 8 contiguous elements per thread
    const int kb16 = static_cast<int>(blockIdx.y) * 128 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb16 >= kb16_pad) return;

    if (r >= T || kb16 >= nb16) {
        if (r < rows_fp4 && kb16 < nb16) {
            *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                                         static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u) = 0u;
        }
        if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = 0x00u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K) +
                        static_cast<size_t>(kb16) * 16u + static_cast<size_t>(sub) * 8u;
    float g[8], u[8];
    if (aligned16) {
        const float4 ga = __ldg(reinterpret_cast<const float4*>(gate + base));
        const float4 gb = __ldg(reinterpret_cast<const float4*>(gate + base + 4));
        const float4 ua = __ldg(reinterpret_cast<const float4*>(up + base));
        const float4 ub = __ldg(reinterpret_cast<const float4*>(up + base + 4));
        g[0] = ga.x; g[1] = ga.y; g[2] = ga.z; g[3] = ga.w;
        g[4] = gb.x; g[5] = gb.y; g[6] = gb.z; g[7] = gb.w;
        u[0] = ua.x; u[1] = ua.y; u[2] = ua.z; u[3] = ua.w;
        u[4] = ub.x; u[5] = ub.y; u[6] = ub.z; u[7] = ub.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g[i] = __ldg(gate + base + i);
            u[i] = __ldg(up + base + i);
        }
    }

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gv = g[i];
        const float val = (gv / (1.0f + expf(-gv))) * u[i];
        const float x = isfinite(val) ? val : 0.0f;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float s_sub = 0.0f;
    const float ratio = (amax > 0.0f) ? (amax * (1.0f / 6.0f)) : 0.0f;
    const uint8_t ue4m3 = encode_ue4m3(ratio, s_sub);
    const float inv = (s_sub > 0.0f && isfinite(s_sub)) ? (1.0f / s_sub) : 0.0f;

    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                           static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u;
    *reinterpret_cast<uint32_t*>(out_fp4 + out_off) = pack8_f32_to_e2m1_u32(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = ue4m3;
#else
    (void)gate; (void)up; (void)T; (void)rows_fp4; (void)rows_pad; (void)K;
    (void)nb16; (void)kb16_pad; (void)aligned16; (void)out_fp4; (void)out_sf;
#endif
}

// Single-pass fused attn_out * sigmoid(attn_gate) -> cuBLASLt NVFP4.
__global__ void __launch_bounds__(256) k_attn_gate_quant_nvfp4_lt(
    const float* __restrict__ attn_out, const float* __restrict__ attn_gate,
    int T, int rows_fp4, int rows_pad, int K, int nb16, int kb16_pad, bool aligned16,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
#if GLIMMER_NVFP4LT_DEV
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 1;
    const int sub = tid & 1;
    const int kb16 = static_cast<int>(blockIdx.y) * 128 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb16 >= kb16_pad) return;

    if (r >= T || kb16 >= nb16) {
        if (r < rows_fp4 && kb16 < nb16) {
            *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                                         static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u) = 0u;
        }
        if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = 0x00u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K) +
                        static_cast<size_t>(kb16) * 16u + static_cast<size_t>(sub) * 8u;
    float a[8], g[8];
    if (aligned16) {
        const float4 aa = __ldg(reinterpret_cast<const float4*>(attn_out + base));
        const float4 ab = __ldg(reinterpret_cast<const float4*>(attn_out + base + 4));
        const float4 ga = __ldg(reinterpret_cast<const float4*>(attn_gate + base));
        const float4 gb = __ldg(reinterpret_cast<const float4*>(attn_gate + base + 4));
        a[0] = aa.x; a[1] = aa.y; a[2] = aa.z; a[3] = aa.w;
        a[4] = ab.x; a[5] = ab.y; a[6] = ab.z; a[7] = ab.w;
        g[0] = ga.x; g[1] = ga.y; g[2] = ga.z; g[3] = ga.w;
        g[4] = gb.x; g[5] = gb.y; g[6] = gb.z; g[7] = gb.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(attn_out + base + i);
            g[i] = __ldg(attn_gate + base + i);
        }
    }

    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float val = a[i] * (1.0f / (1.0f + expf(-g[i])));
        const float x = isfinite(val) ? val : 0.0f;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float s_sub = 0.0f;
    const float ratio = (amax > 0.0f) ? (amax * (1.0f / 6.0f)) : 0.0f;
    const uint8_t ue4m3 = encode_ue4m3(ratio, s_sub);
    const float inv = (s_sub > 0.0f && isfinite(s_sub)) ? (1.0f / s_sub) : 0.0f;

    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K >> 1) +
                           static_cast<size_t>(kb16) * 8u + static_cast<size_t>(sub) * 4u;
    *reinterpret_cast<uint32_t*>(out_fp4 + out_off) = pack8_f32_to_e2m1_u32(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb16, kb16_pad)] = ue4m3;
#else
    (void)attn_out; (void)attn_gate; (void)T; (void)rows_fp4; (void)rows_pad; (void)K;
    (void)nb16; (void)kb16_pad; (void)aligned16; (void)out_fp4; (void)out_sf;
#endif
}

// Pre-repacked Blackwell NVFP4 (contiguous E2M1 [N, K/2] + 128x4 swizzled UE4M3) Q8_1 DP4A GEMV.
// Exact bit-for-bit mathematical parity with q81_dot_nvfp4:
//   - 4 adjacent lanes (s = lane & 3) load 4 contiguous 8B uint2 FP4 sub-blocks (= 32B/64 elems)
//     and 1 aligned uint32_t containing all 4 UE4M3 scales for the 64-element block.
//   - Fuses nvfp4_scale directly into final FP32 store (zero extra k_scale_f32 launch).
template <int NC, int R, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_gemv_prepacked_nvfp4_q8_1(
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ w_sf,
    int kb16_pad, const Q81BlockLt* __restrict__ xq, float* __restrict__ y_f32,
    int K, int N, int nc_actual, float nvfp4_scale) {
#if GLIMMER_NVFP4LT_DEV
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * WARPS + warp) * R;
    if (row0 >= N) return;

    const int s = lane & 3;
    const int hf = s >> 1;
    const int sub = s & 1;
    const int bl = lane >> 2;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    }

#pragma unroll 2
    for (int b64 = bl; b64 < nb64; b64 += 8) {
        const size_t fp4_col = static_cast<size_t>(b64) * 32u + static_cast<size_t>(s) * 8u;
        uint32_t w0[R], w1[R], w2[R], w3[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = row0 + r;
            if (rr < N) {
                const uint2 p = ld_cs_u2_lt(w_fp4 + static_cast<size_t>(rr) * row_fp4_bytes + fp4_col);
                const uint32_t sc_u32 = ld_cs_u32_lt(w_sf + sf_swizzle_off(rr, b64 * 4, kb16_pad));
                dw[r] = nvfp4_ue4m3_half_lt(static_cast<uint8_t>((sc_u32 >> (8 * s)) & 0xFFu));

                const uint32_t e0 = p.x & 0x0F0F0F0Fu;
                const uint32_t o0 = (p.x >> 4) & 0x0F0F0F0Fu;
                w0[r] = unpack_e2m1x2_4_nib(__byte_perm(e0, o0, 0x5140u));
                w1[r] = unpack_e2m1x2_4_nib(__byte_perm(e0, o0, 0x7362u));

                const uint32_t e1 = p.y & 0x0F0F0F0Fu;
                const uint32_t o1 = (p.y >> 4) & 0x0F0F0F0Fu;
                w2[r] = unpack_e2m1x2_4_nib(__byte_perm(e1, o1, 0x5140u));
                w3[r] = unpack_e2m1x2_4_nib(__byte_perm(e1, o1, 0x7362u));
            } else {
                dw[r] = 0.0f;
                w0[r] = 0u; w1[r] = 0u; w2[r] = 0u; w3[r] = 0u;
            }
        }
        const int blk = 2 * b64 + hf;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_actual) {
                const Q81BlockLt* xb = xq + static_cast<size_t>(j) * static_cast<size_t>(nb32) + blk;
                const float da = __low2float(__ldg(&xb->ds));
                const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * sub;
                const int a0 = __ldg(qa + 0);
                const int a1 = __ldg(qa + 1);
                const int a2 = __ldg(qa + 2);
                const int a3 = __ldg(qa + 3);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = dp4a_s8_lt(static_cast<int>(w0[r]), a0, 0);
                    isum = dp4a_s8_lt(static_cast<int>(w1[r]), a1, isum);
                    isum = dp4a_s8_lt(static_cast<int>(w2[r]), a2, isum);
                    isum = dp4a_s8_lt(static_cast<int>(w3[r]), a3, isum);
                    acc[r][j] = fmaf(static_cast<float>(isum), dw[r] * da, acc[r][j]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = row0 + r;
        if (rr >= N) continue;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_actual) {
                float v = acc[r][j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0) {
                    y_f32[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(rr)] = v * nvfp4_scale;
                }
            }
        }
    }
#else
    (void)w_fp4; (void)w_sf; (void)kb16_pad; (void)xq; (void)y_f32;
    (void)K; (void)N; (void)nc_actual; (void)nvfp4_scale;
#endif
}

// Fused pre-repacked Blackwell NVFP4 FFN (gate + up + SwiGLU -> direct Q8_1) for T = 1..3.
// 1 CTA = 32 output channels (1 full Q8_1 block), 8 warps = 4 passes of 8 rows.
template <int NC>
__global__ void __launch_bounds__(256) k_gemv_prepacked_nvfp4_swiglu_to_q8_1(
    const uint8_t* __restrict__ g_fp4, const uint8_t* __restrict__ g_sf, int g_kb16_pad, float g_scale,
    const uint8_t* __restrict__ u_fp4, const uint8_t* __restrict__ u_sf, int u_kb16_pad, float u_scale,
    const Q81BlockLt* __restrict__ xq, float* __restrict__ out_act, Q81BlockLt* __restrict__ out_q8,
    int K, int N, int nc_actual) {
#if GLIMMER_NVFP4LT_DEV
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_base = static_cast<int>(blockIdx.x) * 32;
    if (row_base >= N) return;

    const int s = lane & 3;
    const int hf = s >> 1;
    const int sub = s & 1;
    const int bl = lane >> 2;
    const int nb64 = K >> 6;
    const int nb32 = K >> 5;
    const int out_nb32 = N >> 5;
    const size_t row_fp4_bytes = static_cast<size_t>(K >> 1);

    __shared__ float s_v[NC][32];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int r_local = pass * 8 + warp;
        const int rr = row_base + r_local;
        float acc_g[NC];
        float acc_u[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            acc_g[j] = 0.0f;
            acc_u[j] = 0.0f;
        }
        if (rr < N) {
#pragma unroll 1
            for (int b64 = bl; b64 < nb64; b64 += 8) {
                const size_t fp4_col = static_cast<size_t>(b64) * 32u + static_cast<size_t>(s) * 8u;
                const uint2 pg = ld_cs_u2_lt(g_fp4 + static_cast<size_t>(rr) * row_fp4_bytes + fp4_col);
                const uint32_t scg_u32 = ld_cs_u32_lt(g_sf + sf_swizzle_off(rr, b64 * 4, g_kb16_pad));
                const float dg = nvfp4_ue4m3_half_lt(static_cast<uint8_t>((scg_u32 >> (8 * s)) & 0xFFu));

                const uint2 pu = ld_cs_u2_lt(u_fp4 + static_cast<size_t>(rr) * row_fp4_bytes + fp4_col);
                const uint32_t scu_u32 = ld_cs_u32_lt(u_sf + sf_swizzle_off(rr, b64 * 4, u_kb16_pad));
                const float du = nvfp4_ue4m3_half_lt(static_cast<uint8_t>((scu_u32 >> (8 * s)) & 0xFFu));

                const uint32_t ge0 = pg.x & 0x0F0F0F0Fu, go0 = (pg.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t gw0 = unpack_e2m1x2_4_nib(__byte_perm(ge0, go0, 0x5140u));
                const uint32_t gw1 = unpack_e2m1x2_4_nib(__byte_perm(ge0, go0, 0x7362u));
                const uint32_t ge1 = pg.y & 0x0F0F0F0Fu, go1 = (pg.y >> 4) & 0x0F0F0F0Fu;
                const uint32_t gw2 = unpack_e2m1x2_4_nib(__byte_perm(ge1, go1, 0x5140u));
                const uint32_t gw3 = unpack_e2m1x2_4_nib(__byte_perm(ge1, go1, 0x7362u));

                const uint32_t ue0 = pu.x & 0x0F0F0F0Fu, uo0 = (pu.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t uw0 = unpack_e2m1x2_4_nib(__byte_perm(ue0, uo0, 0x5140u));
                const uint32_t uw1 = unpack_e2m1x2_4_nib(__byte_perm(ue0, uo0, 0x7362u));
                const uint32_t ue1 = pu.y & 0x0F0F0F0Fu, uo1 = (pu.y >> 4) & 0x0F0F0F0Fu;
                const uint32_t uw2 = unpack_e2m1x2_4_nib(__byte_perm(ue1, uo1, 0x5140u));
                const uint32_t uw3 = unpack_e2m1x2_4_nib(__byte_perm(ue1, uo1, 0x7362u));

                const int blk = 2 * b64 + hf;
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc_actual) {
                        const Q81BlockLt* xb = xq + static_cast<size_t>(j) * static_cast<size_t>(nb32) + blk;
                        const float da = __low2float(__ldg(&xb->ds));
                        const int* qa = reinterpret_cast<const int*>(xb->qs) + 4 * sub;
                        const int a0 = __ldg(qa + 0);
                        const int a1 = __ldg(qa + 1);
                        const int a2 = __ldg(qa + 2);
                        const int a3 = __ldg(qa + 3);
                        int ig = dp4a_s8_lt(static_cast<int>(gw0), a0, 0);
                        ig = dp4a_s8_lt(static_cast<int>(gw1), a1, ig);
                        ig = dp4a_s8_lt(static_cast<int>(gw2), a2, ig);
                        ig = dp4a_s8_lt(static_cast<int>(gw3), a3, ig);
                        int iu = dp4a_s8_lt(static_cast<int>(uw0), a0, 0);
                        iu = dp4a_s8_lt(static_cast<int>(uw1), a1, iu);
                        iu = dp4a_s8_lt(static_cast<int>(uw2), a2, iu);
                        iu = dp4a_s8_lt(static_cast<int>(uw3), a3, iu);
                        acc_g[j] = fmaf(static_cast<float>(ig), dg * da, acc_g[j]);
                        acc_u[j] = fmaf(static_cast<float>(iu), du * da, acc_u[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_actual) {
                float vg = acc_g[j];
                float vu = acc_u[j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vg += __shfl_xor_sync(0xffffffffu, vg, off);
                    vu += __shfl_xor_sync(0xffffffffu, vu, off);
                }
                if (lane == 0) {
                    float val = 0.0f;
                    if (rr < N) {
                        const float gv = vg * g_scale;
                        const float uv = vu * u_scale;
                        val = (gv / (1.0f + expf(-gv))) * uv;
                        if (!isfinite(val)) val = 0.0f;
                        if (out_act != nullptr) {
                            out_act[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(rr)] = val;
                        }
                    }
                    s_v[j][r_local] = val;
                }
            } else if (lane == 0) {
                s_v[j][r_local] = 0.0f;
            }
        }
    }

    if (out_q8 != nullptr && (N & 31) == 0) {
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc_actual) {
                    Q81BlockLt* dst_blk = out_q8 + static_cast<size_t>(j) * static_cast<size_t>(out_nb32) +
                                          static_cast<size_t>(blockIdx.x);
                    q81_write_warp_lt(s_v[j][lane], lane, dst_blk);
                }
            }
        }
    }
#else
    (void)g_fp4; (void)g_sf; (void)g_kb16_pad; (void)g_scale;
    (void)u_fp4; (void)u_sf; (void)u_kb16_pad; (void)u_scale;
    (void)xq; (void)out_act; (void)out_q8; (void)K; (void)N; (void)nc_actual;
#endif
}

#undef GLIMMER_NVFP4LT_DEV

} // namespace detail

inline size_t weight_panel_bytes_needed(int N, int K, bool include_tail_scratch = false) noexcept {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return 0u;
    const int kb16_pad = ((K >> 4) + 3) & ~3;
    const size_t fp4_b = detail::align256(static_cast<size_t>(N) * static_cast<size_t>(K >> 1));
    const size_t sf_b = detail::align256(static_cast<size_t>((N + 127) & ~127) * static_cast<size_t>(kb16_pad));
    size_t total = fp4_b + sf_b;
    if (include_tail_scratch) {
        total += detail::align256(128u * static_cast<size_t>(kb16_pad));
        total += detail::align256(16u * static_cast<size_t>(N) * sizeof(float));
    }
    return total;
}

// Per-device RAII cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) plan cache keyed by (T_pad, tile_N, K, ldc).
struct NvFp4PlanCache {
    struct CachedPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lW = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        size_t req_ws_bytes = 0u;
        bool ok = false;
    };

    struct Key {
        int T_pad = 0;
        int tile_n = 0;
        int K = 0;
        int ldc = 0;
        bool operator==(const Key& o) const noexcept {
            return T_pad == o.T_pad && tile_n == o.tile_n && K == o.K && ldc == o.ldc;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            size_t h = static_cast<size_t>(k.T_pad) * 2654435761u;
            h ^= static_cast<size_t>(k.tile_n) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.K) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.ldc) * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };

    std::unordered_map<Key, CachedPlan, KeyHash> plans;

    NvFp4PlanCache() = default;
    NvFp4PlanCache(const NvFp4PlanCache&) = delete;
    NvFp4PlanCache& operator=(const NvFp4PlanCache&) = delete;

    void clear() {
        for (auto& kv : plans) {
            if (kv.second.lY) cublasLtMatrixLayoutDestroy(kv.second.lY);
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lW) cublasLtMatrixLayoutDestroy(kv.second.lW);
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
    }

    ~NvFp4PlanCache() { clear(); }

    bool run_matmul(cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
                    const uint8_t* w_fp4, const uint8_t* w_sf,
                    const uint8_t* a_fp4, const uint8_t* a_sf,
                    float* y_f32, int T_pad, int tile_n, int K, int ldc,
                    float alpha, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
        if (!lt || !w_fp4 || !w_sf || !a_fp4 || !a_sf || !y_f32) return false;
        if (T_pad <= 0 || tile_n <= 0 || K < 32 || ldc < tile_n) return false;
        if ((T_pad & 15) != 0 || (tile_n & 15) != 0 || (K & 31) != 0 || (ldc & 3) != 0) return false;

        const Key key{T_pad, tile_n, K, ldc};
        auto it = plans.find(key);
        if (it == plans.end()) {
            CachedPlan plan{};
            const cublasOperation_t opT = CUBLAS_OP_T;
            const cublasOperation_t opN = CUBLAS_OP_N;
            const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            const void* pSA = w_sf;
            const void* pSB = a_sf;

            cublasStatus_t st = cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pSA, sizeof(pSA));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB));

            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_4F_E2M1, K, tile_n, K);
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_4F_E2M1, K, T_pad, K);
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatrixLayoutCreate(&plan.lY, CUDA_R_32F, tile_n, T_pad, ldc);

            if (st == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
                    cublasLtMatmulHeuristicResult_t hrs[4]{};
                    int nres = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(
                            lt, plan.desc, plan.lW, plan.lA, plan.lY, plan.lY,
                            pref, 4, hrs, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (hrs[i].state == CUBLAS_STATUS_SUCCESS && hrs[i].workspaceSize <= lt_ws_bytes) {
                                plan.algo = hrs[i].algo;
                                plan.req_ws_bytes = hrs[i].workspaceSize;
                                plan.ok = true;
                                break;
                            }
                        }
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
            if (!plan.ok) {
                if (plan.lY) { cublasLtMatrixLayoutDestroy(plan.lY); plan.lY = nullptr; }
                if (plan.lA) { cublasLtMatrixLayoutDestroy(plan.lA); plan.lA = nullptr; }
                if (plan.lW) { cublasLtMatrixLayoutDestroy(plan.lW); plan.lW = nullptr; }
                if (plan.desc) { cublasLtMatmulDescDestroy(plan.desc); plan.desc = nullptr; }
            }
            it = plans.emplace(key, plan).first;
        }

        const CachedPlan& plan = it->second;
        if (!plan.ok || lt_ws_bytes < plan.req_ws_bytes) return false;

        const void* pSA = w_sf;
        const void* pSB = a_sf;
        if (cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pSA, sizeof(pSA)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB)) !=
                CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        const float beta = 0.0f;
        return cublasLtMatmul(lt, plan.desc, &alpha, w_fp4, plan.lW, a_fp4, plan.lA, &beta,
                              y_f32, plan.lY, y_f32, plan.lY, &plan.algo, lt_ws, lt_ws_bytes, stream) ==
               CUBLAS_STATUS_SUCCESS;
#else
        (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)w_fp4; (void)w_sf; (void)a_fp4; (void)a_sf;
        (void)y_f32; (void)T_pad; (void)tile_n; (void)K; (void)ldc; (void)alpha; (void)stream;
        return false;
#endif
    }
};

inline bool quant_f32_to_nvfp4_lt(const float* x_f32, int T, int K,
                                  uint8_t* out_fp4, uint8_t* out_sf, cudaStream_t stream,
                                  uint32_t* d_amax_u32 = nullptr, float* d_act_scale = nullptr) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!x_f32 || !out_fp4 || !out_sf || T <= 0 || K < 32 || (K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_sf) & 15u) != 0u) {
        return false;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u);
    const bool use_dyn_scale = (d_amax_u32 != nullptr && d_act_scale != nullptr);
    if (use_dyn_scale) {
        const int64_t total_x = static_cast<int64_t>(T) * static_cast<int64_t>(K);
        const int64_t items = (aligned16 && ((total_x & 3) == 0)) ? (total_x >> 2) : total_x;
        const unsigned red_blks = static_cast<unsigned>((std::min<int64_t>)(256, (items + 255) / 256));
        detail::k_zero_u32<<<1, 1, 0, stream>>>(d_amax_u32);
        detail::k_amax_f32_vec4<<<red_blks > 0u ? red_blks : 1u, 256, 0, stream>>>(
            x_f32, total_x, aligned16, d_amax_u32);
    }

    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int rows_fp4 = (T + 15) & ~15;
    const int rows_pad = (rows_fp4 + 127) & ~127;
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb16_pad + 127) / 128));
    detail::k_quant_f32_to_nvfp4_lt<<<grid, 256, 0, stream>>>(
        x_f32, T, rows_fp4, rows_pad, K, nb16, kb16_pad, aligned16,
        use_dyn_scale ? d_amax_u32 : nullptr,
        use_dyn_scale ? d_act_scale : nullptr,
        out_fp4, out_sf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)x_f32; (void)T; (void)K; (void)out_fp4; (void)out_sf; (void)stream;
    (void)d_amax_u32; (void)d_act_scale;
    return false;
#endif
}

inline bool repack_nvfp4_tile_to_lt(const void* raw_w, int row0, int tile_n, int K,
                                    uint8_t* out_fp4, uint8_t* out_sf, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!raw_w || !out_fp4 || !out_sf || row0 < 0 || tile_n <= 0 || K < 64 || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_sf) & 15u) != 0u) {
        return false;
    }
    const size_t rb = detail::row_bytes_for_qtype(40, K);
    const uint8_t* src = static_cast<const uint8_t*>(raw_w) + static_cast<size_t>(row0) * rb;
    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int rows_pad = (tile_n + 127) & ~127;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) && ((rb & 3u) == 0u);
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb16_pad + 255) / 256));
    detail::k_repack_nvfp4_to_lt<<<grid, 256, 0, stream>>>(
        src, rb, tile_n, rows_pad, K, nb16, kb16_pad, aligned4, out_fp4, out_sf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)raw_w; (void)row0; (void)tile_n; (void)K; (void)out_fp4; (void)out_sf; (void)stream;
    return false;
#endif
}

inline bool dequant_tile_to_nvfp4_lt(int qtype, const void* raw_w, int row0, int tile_n, int K,
                                     uint8_t* out_fp4, uint8_t* out_sf, cudaStream_t stream,
                                     bool fast_deq = false) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!raw_w || !out_fp4 || !out_sf || row0 < 0 || tile_n <= 0 || K < 32 || (K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_sf) & 15u) != 0u) {
        return false;
    }
    if (qtype == 40) {
        return repack_nvfp4_tile_to_lt(raw_w, row0, tile_n, K, out_fp4, out_sf, stream);
    }
    const size_t rb = detail::row_bytes_for_qtype(qtype, K);
    if (rb == 0u) return false;

    const uint8_t* src = static_cast<const uint8_t*>(raw_w) + static_cast<size_t>(row0) * rb;
    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int rows_pad = (tile_n + 127) & ~127;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) && ((rb & 3u) == 0u);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) && ((rb & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((rb & 15u) == 0u);
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb16_pad + 127) / 128));

#define GLIMMER_NVFP4LT_DEQ_CASE(QT) \
    case QT: \
        if (fast_deq) { \
            detail::k_dequant_generic_to_nvfp4_lt_fast<QT><<<grid, 256, 0, stream>>>( \
                src, rb, tile_n, rows_pad, K, nb16, kb16_pad, aligned4, aligned8, aligned16, out_fp4, out_sf); \
        } else { \
            detail::k_dequant_generic_to_nvfp4_lt<QT><<<grid, 256, 0, stream>>>( \
                src, rb, tile_n, rows_pad, K, nb16, kb16_pad, aligned4, aligned8, aligned16, out_fp4, out_sf); \
        } \
        return cudaGetLastError() == cudaSuccess

    switch (qtype) {
        GLIMMER_NVFP4LT_DEQ_CASE(0);
        GLIMMER_NVFP4LT_DEQ_CASE(1);
        GLIMMER_NVFP4LT_DEQ_CASE(2);
        GLIMMER_NVFP4LT_DEQ_CASE(3);
        GLIMMER_NVFP4LT_DEQ_CASE(6);
        GLIMMER_NVFP4LT_DEQ_CASE(7);
        GLIMMER_NVFP4LT_DEQ_CASE(8);
        GLIMMER_NVFP4LT_DEQ_CASE(10);
        GLIMMER_NVFP4LT_DEQ_CASE(11);
        GLIMMER_NVFP4LT_DEQ_CASE(12);
        GLIMMER_NVFP4LT_DEQ_CASE(13);
        GLIMMER_NVFP4LT_DEQ_CASE(14);
        GLIMMER_NVFP4LT_DEQ_CASE(16);
        GLIMMER_NVFP4LT_DEQ_CASE(17);
        GLIMMER_NVFP4LT_DEQ_CASE(18);
        GLIMMER_NVFP4LT_DEQ_CASE(19);
        GLIMMER_NVFP4LT_DEQ_CASE(20);
        GLIMMER_NVFP4LT_DEQ_CASE(21);
        GLIMMER_NVFP4LT_DEQ_CASE(22);
        GLIMMER_NVFP4LT_DEQ_CASE(23);
        GLIMMER_NVFP4LT_DEQ_CASE(29);
        GLIMMER_NVFP4LT_DEQ_CASE(30);
        GLIMMER_NVFP4LT_DEQ_CASE(39);
        GLIMMER_NVFP4LT_DEQ_CASE(42);
        default:
            return false;
    }
#undef GLIMMER_NVFP4LT_DEQ_CASE
#else
    (void)qtype; (void)raw_w; (void)row0; (void)tile_n; (void)K; (void)out_fp4; (void)out_sf; (void)stream;
    (void)fast_deq;
    return false;
#endif
}

inline bool run_tiled_gemm(NvFp4PlanCache& cache, cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
                           int qtype, const void* raw_w, float nvfp4_scale,
                           const uint8_t* a_fp4, const uint8_t* a_sf,
                           float* y_f32, int T, int N, int K,
                           uint8_t* tile_pool, size_t panel_bytes, cudaStream_t stream,
                           const float* d_act_scale = nullptr,
                           size_t total_pool_bytes = 0u,
                           bool fast_deq = false) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!lt || !raw_w || !a_fp4 || !a_sf || !y_f32 || !tile_pool) return false;
    if (T <= 0 || N <= 0 || K < 32 || (N & 15) != 0 || (K & 31) != 0) return false;
    if (detail::row_bytes_for_qtype(qtype, K) == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(tile_pool) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_sf) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 15u) != 0u) {
        return false;
    }

    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int T_al = T & ~15;
    const int T_rem = T - T_al;
    const bool need_sf_repack = (T_rem > 0) && ((T_al & 127) != 0);
    const size_t tsf_bytes = need_sf_repack ? detail::align256(128u * static_cast<size_t>(kb16_pad)) : 0u;

    const size_t eff_total_bytes = ((total_pool_bytes > 0u) ? total_pool_bytes : (2u * panel_bytes)) &
                                   ~static_cast<size_t>(255u);
    const size_t eff_panel_bytes = (eff_total_bytes >> 1) & ~static_cast<size_t>(255u);

    auto fits_budget = [&](int rows, size_t budget) -> bool {
        if (rows < 16 || (rows & 15) != 0) return false;
        const size_t fp4_b = detail::align256(static_cast<size_t>(rows) * static_cast<size_t>(K >> 1));
        const size_t sf_b = detail::align256(static_cast<size_t>((rows + 127) & ~127) * static_cast<size_t>(kb16_pad));
        const size_t ty_b = (T_rem > 0) ? detail::align256(16u * static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return (fp4_b + sf_b + tsf_bytes + ty_b) <= budget;
    };

    // Single-buffer full-matrix shot when the entire matrix fits in eff_total_bytes (zero ping-pong split!).
    int max_tile_rows = 0;
    bool single_shot = false;
    if (fits_budget(N, eff_total_bytes)) {
        max_tile_rows = N;
        single_shot = true;
    } else {
        const size_t per_row_est = static_cast<size_t>(K >> 1) + static_cast<size_t>(kb16_pad) +
                                   (T_rem > 0 ? 16u * sizeof(float) : 0u);
        const size_t usable = (eff_panel_bytes > tsf_bytes + 1024u) ? (eff_panel_bytes - tsf_bytes - 1024u) : 0u;
        max_tile_rows = (per_row_est > 0u) ? static_cast<int>(usable / per_row_est) : 0;
        if (max_tile_rows >= N) {
            max_tile_rows = N;
        } else if (max_tile_rows >= 128) {
            max_tile_rows &= ~127;
        } else {
            max_tile_rows &= ~15;
        }
        while (max_tile_rows >= 16 && !fits_budget(max_tile_rows, eff_panel_bytes)) {
            max_tile_rows = (max_tile_rows > 128) ? ((max_tile_rows - 128) & ~127) : (max_tile_rows - 16);
        }
    }
    if (max_tile_rows < 16) return false;

    const float alpha = weight_alpha_for_qtype(qtype, nvfp4_scale);

    // For T % 16 != 0 and T_al % 128 == 0, row T_al aligns to a 128-row SF tile boundary directly in a_sf.
    const uint8_t* direct_tail_sf =
        (T_rem > 0 && !need_sf_repack)
            ? (a_sf + static_cast<size_t>(T_al >> 7) * static_cast<size_t>(kb16_pad >> 2) * 512u)
            : nullptr;

    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
        const int tile_n = (std::min)(max_tile_rows, N - row0);
        uint8_t* panel = single_shot ? tile_pool : (tile_pool + static_cast<size_t>(ti & 1) * eff_panel_bytes);
        const size_t fp4_b = detail::align256(static_cast<size_t>(tile_n) * static_cast<size_t>(K >> 1));
        const size_t sf_b = detail::align256(static_cast<size_t>((tile_n + 127) & ~127) * static_cast<size_t>(kb16_pad));
        uint8_t* w_fp4 = panel;
        uint8_t* w_sf = panel + fp4_b;

        if (!dequant_tile_to_nvfp4_lt(qtype, raw_w, row0, tile_n, K, w_fp4, w_sf, stream, fast_deq)) {
            return false;
        }
        if (T_al > 0) {
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4, w_sf, a_fp4, a_sf,
                                  y_f32 + row0, T_al, tile_n, K, N, alpha, stream)) {
                return false;
            }
        }
        if (T_rem > 0) {
            uint8_t* tail_sf = nullptr;
            uint8_t* tail_y_raw = w_sf + sf_b;
            if (need_sf_repack) {
                tail_sf = w_sf + sf_b;
                tail_y_raw = tail_sf + tsf_bytes;
                const int sf_total = 128 * kb16_pad;
                const unsigned sf_blks = static_cast<unsigned>((std::min)(32, (sf_total + 255) / 256));
                detail::k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                    a_sf, tail_sf, T_al, T_rem, kb16_pad);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            const uint8_t* eff_tail_sf = need_sf_repack ? tail_sf : direct_tail_sf;
            float* tail_y = reinterpret_cast<float*>(tail_y_raw);
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4, w_sf,
                                  a_fp4 + static_cast<size_t>(T_al) * static_cast<size_t>(K >> 1),
                                  eff_tail_sf, tail_y, 16, tile_n, K, tile_n, alpha, stream)) {
                return false;
            }
            const dim3 tgrid(static_cast<unsigned>((tile_n + 255) / 256), static_cast<unsigned>(T_rem));
            detail::k_copy_tail_rows<<<tgrid, 256, 0, stream>>>(
                tail_y, y_f32 + static_cast<size_t>(T_al) * static_cast<size_t>(N) + row0, T_rem, tile_n, N);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (d_act_scale != nullptr) {
        const int64_t total_y = static_cast<int64_t>(T) * static_cast<int64_t>(N);
        const int64_t items = (((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u) && ((total_y & 3) == 0))
                                  ? (total_y >> 2)
                                  : total_y;
        const unsigned sc_blks = static_cast<unsigned>((std::min<int64_t>)(256, (items + 255) / 256));
        detail::k_scale_f32_dev_fast<<<sc_blks > 0u ? sc_blks : 1u, 256, 0, stream>>>(
            y_f32, total_y, d_act_scale);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
#else
    (void)cache; (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)qtype; (void)raw_w; (void)nvfp4_scale;
    (void)a_fp4; (void)a_sf; (void)y_f32; (void)T; (void)N; (void)K; (void)tile_pool; (void)panel_bytes;
    (void)stream; (void)d_act_scale; (void)total_pool_bytes; (void)fast_deq;
    return false;
#endif
}

// Single-pass fused SwiGLU(gate, up) -> cuBLASLt NVFP4 activations (d_act_scale = nullptr).
inline bool launch_swiglu_quant_nvfp4_lt(const float* gate, const float* up, int T, int K,
                                         uint8_t* out_fp4, uint8_t* out_sf, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!gate || !up || !out_fp4 || !out_sf || T <= 0 || K < 32 || (K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_sf) & 15u) != 0u) {
        return false;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int rows_fp4 = (T + 15) & ~15;
    const int rows_pad = (rows_fp4 + 127) & ~127;
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb16_pad + 127) / 128));
    detail::k_swiglu_quant_nvfp4_lt<<<grid, 256, 0, stream>>>(
        gate, up, T, rows_fp4, rows_pad, K, nb16, kb16_pad, aligned16, out_fp4, out_sf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)gate; (void)up; (void)T; (void)K; (void)out_fp4; (void)out_sf; (void)stream;
    return false;
#endif
}

// Single-pass fused attn_out * sigmoid(attn_gate) -> cuBLASLt NVFP4 activations (d_act_scale = nullptr).
inline bool launch_attn_gate_quant_nvfp4_lt(const float* attn_out, const float* attn_gate, int T, int K,
                                            uint8_t* out_fp4, uint8_t* out_sf, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!attn_out || !attn_gate || !out_fp4 || !out_sf || T <= 0 || K < 32 || (K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_sf) & 15u) != 0u) {
        return false;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(attn_out) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(attn_gate) & 15u) == 0u);
    const int nb16 = K >> 4;
    const int kb16_pad = (nb16 + 3) & ~3;
    const int rows_fp4 = (T + 15) & ~15;
    const int rows_pad = (rows_fp4 + 127) & ~127;
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb16_pad + 127) / 128));
    detail::k_attn_gate_quant_nvfp4_lt<<<grid, 256, 0, stream>>>(
        attn_out, attn_gate, T, rows_fp4, rows_pad, K, nb16, kb16_pad, aligned16, out_fp4, out_sf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)attn_out; (void)attn_gate; (void)T; (void)K; (void)out_fp4; (void)out_sf; (void)stream;
    return false;
#endif
}

// Direct zero-repack Blackwell cuBLASLt NVFP4 GEMM on load-time pre-repacked (w_fp4, w_sf).
// Handles T >= 16, T = 4..15 (T_al == 0, direct_tail_sf == a_sf), and arbitrary T % 16 != 0 tails.
inline bool run_prepacked_gemm(NvFp4PlanCache& cache, cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
                               const uint8_t* w_fp4, const uint8_t* w_sf, int kb16_pad_in, float nvfp4_scale,
                               const uint8_t* a_fp4, const uint8_t* a_sf,
                               float* y_f32, int T, int N, int K,
                               uint8_t* tail_scratch, size_t tail_scratch_bytes, cudaStream_t stream,
                               const float* d_act_scale = nullptr) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!lt || !w_fp4 || !w_sf || !a_fp4 || !a_sf || !y_f32) return false;
    if (T <= 0 || N <= 0 || K < 64 || (N & 15) != 0 || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_sf) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_fp4) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_sf) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 15u) != 0u) {
        return false;
    }

    const int nb16 = K >> 4;
    const int kb16_pad = (kb16_pad_in > 0) ? kb16_pad_in : ((nb16 + 3) & ~3);
    const int T_al = T & ~15;
    const int T_rem = T - T_al;

    if (T_al > 0) {
        if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4, w_sf, a_fp4, a_sf,
                              y_f32, T_al, N, K, N, nvfp4_scale, stream)) {
            return false;
        }
    }

    if (T_rem > 0) {
        if (!tail_scratch || (reinterpret_cast<uintptr_t>(tail_scratch) & 15u) != 0u) return false;
        const bool need_sf_repack = ((T_al & 127) != 0);
        const size_t tsf_bytes = need_sf_repack ? detail::align256(128u * static_cast<size_t>(kb16_pad)) : 0u;
        const uint8_t* eff_tail_sf = nullptr;
        uint8_t* tail_y_raw = tail_scratch;
        if (need_sf_repack) {
            if (tail_scratch_bytes < tsf_bytes + 4096u) return false;
            detail::k_copy_sf_tail<<<static_cast<unsigned>((std::min)(32, (128 * kb16_pad + 255) / 256)), 256, 0, stream>>>(
                a_sf, tail_scratch, T_al, T_rem, kb16_pad);
            if (cudaGetLastError() != cudaSuccess) return false;
            eff_tail_sf = tail_scratch;
            tail_y_raw = tail_scratch + tsf_bytes;
        } else {
            eff_tail_sf = a_sf + static_cast<size_t>(T_al >> 7) * static_cast<size_t>(kb16_pad >> 2) * 512u;
        }
        const size_t rem_bytes = (tail_scratch_bytes > tsf_bytes) ? (tail_scratch_bytes - tsf_bytes) : 0u;
        const uint8_t* a_tail = a_fp4 + static_cast<size_t>(T_al) * static_cast<size_t>(K >> 1);
        float* y_tail_dst = y_f32 + static_cast<size_t>(T_al) * static_cast<size_t>(N);

        int max_tile_n = static_cast<int>(rem_bytes / (16u * sizeof(float)));
        if (max_tile_n >= N) {
            max_tile_n = N;
        } else {
            max_tile_n &= ~127; // Keep row0 128-aligned so prepacked w_sf tile offset is exact!
        }
        if (max_tile_n < 16) return false;

        float* tail_y = reinterpret_cast<float*>(tail_y_raw);
        for (int row0 = 0; row0 < N; row0 += max_tile_n) {
            const int tile_n = (std::min)(max_tile_n, N - row0);
            const uint8_t* w_fp4_t = w_fp4 + static_cast<size_t>(row0) * static_cast<size_t>(K >> 1);
            const uint8_t* w_sf_t = w_sf + static_cast<size_t>(row0 >> 7) * static_cast<size_t>(kb16_pad >> 2) * 512u;
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4_t, w_sf_t, a_tail, eff_tail_sf,
                                  tail_y, 16, tile_n, K, tile_n, nvfp4_scale, stream)) {
                return false;
            }
            const dim3 tgrid(static_cast<unsigned>((tile_n + 255) / 256), static_cast<unsigned>(T_rem));
            detail::k_copy_tail_rows<<<tgrid, 256, 0, stream>>>(
                tail_y, y_tail_dst + row0, T_rem, tile_n, N);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (d_act_scale != nullptr) {
        const int64_t total_y = static_cast<int64_t>(T) * static_cast<int64_t>(N);
        const int64_t items = (((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u) && ((total_y & 3) == 0))
                                  ? (total_y >> 2)
                                  : total_y;
        const unsigned sc_blks = static_cast<unsigned>((std::min<int64_t>)(256, (items + 255) / 256));
        detail::k_scale_f32_dev_fast<<<sc_blks > 0u ? sc_blks : 1u, 256, 0, stream>>>(
            y_f32, total_y, d_act_scale);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
#else
    (void)cache; (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)w_fp4; (void)w_sf; (void)kb16_pad_in;
    (void)nvfp4_scale; (void)a_fp4; (void)a_sf; (void)y_f32; (void)T; (void)N; (void)K;
    (void)tail_scratch; (void)tail_scratch_bytes; (void)stream; (void)d_act_scale;
    return false;
#endif
}

// Launch pre-repacked Blackwell NVFP4 Q8_1 DP4A GEMV for T = 1..7 (all shapes).
inline bool launch_gemv_prepacked_q8_1(const uint8_t* w_fp4, const uint8_t* w_sf, int kb16_pad,
                                       const void* q8_1_act, float* y_f32, int K, int N, int T,
                                       float nvfp4_scale, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!w_fp4 || !w_sf || !q8_1_act || !y_f32 || K < 64 || (K & 63) != 0 || N <= 0 || T <= 0 || T > 7) {
        return false;
    }
    const auto* xq = reinterpret_cast<const detail::Q81BlockLt*>(q8_1_act);
    const int nb32 = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int nc = (std::min)(4, T - t0);
        const detail::Q81BlockLt* xq_off = xq + static_cast<size_t>(t0) * static_cast<size_t>(nb32);
        float* y_off = y_f32 + static_cast<size_t>(t0) * static_cast<size_t>(N);
        if (N <= 1024) {
            constexpr int kR = 1, kW = 4;
            const unsigned grid = static_cast<unsigned>((N + kR * kW - 1) / (kR * kW));
            switch (nc) {
                case 1: detail::k_gemv_prepacked_nvfp4_q8_1<1, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 1, nvfp4_scale); break;
                case 2: detail::k_gemv_prepacked_nvfp4_q8_1<2, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 2, nvfp4_scale); break;
                case 3: detail::k_gemv_prepacked_nvfp4_q8_1<3, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 3, nvfp4_scale); break;
                default: detail::k_gemv_prepacked_nvfp4_q8_1<4, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, nc, nvfp4_scale); break;
            }
        } else {
            constexpr int kR = 2, kW = 8;
            const unsigned grid = static_cast<unsigned>((N + kR * kW - 1) / (kR * kW));
            switch (nc) {
                case 1: detail::k_gemv_prepacked_nvfp4_q8_1<1, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 1, nvfp4_scale); break;
                case 2: detail::k_gemv_prepacked_nvfp4_q8_1<2, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 2, nvfp4_scale); break;
                case 3: detail::k_gemv_prepacked_nvfp4_q8_1<3, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, 3, nvfp4_scale); break;
                default: detail::k_gemv_prepacked_nvfp4_q8_1<4, kR, kW><<<grid, kW * 32, 0, stream>>>(w_fp4, w_sf, kb16_pad, xq_off, y_off, K, N, nc, nvfp4_scale); break;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)w_fp4; (void)w_sf; (void)kb16_pad; (void)q8_1_act; (void)y_f32;
    (void)K; (void)N; (void)T; (void)nvfp4_scale; (void)stream;
    return false;
#endif
}

// Launch fused pre-repacked Blackwell NVFP4 FFN (gate + up + SwiGLU -> Q8_1) for T = 1..3.
inline bool launch_gemv_prepacked_swiglu_to_q8_1(
    const uint8_t* g_fp4, const uint8_t* g_sf, int g_kb16_pad, float g_scale,
    const uint8_t* u_fp4, const uint8_t* u_sf, int u_kb16_pad, float u_scale,
    const void* q8_1_act, float* out_act, void* out_q8_1,
    int K, int N, int T, cudaStream_t stream) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!g_fp4 || !g_sf || !u_fp4 || !u_sf || !q8_1_act || K < 64 || (K & 63) != 0 || N <= 0 || T <= 0 || T > 3) {
        return false;
    }
    if (!out_act && !out_q8_1) return false;
    if (out_q8_1 != nullptr && (N & 31) != 0) return false;
    const auto* xq = reinterpret_cast<const detail::Q81BlockLt*>(q8_1_act);
    auto* oq = reinterpret_cast<detail::Q81BlockLt*>(out_q8_1);
    const unsigned grid = static_cast<unsigned>((N + 31) / 32);
    switch (T) {
        case 1:
            detail::k_gemv_prepacked_nvfp4_swiglu_to_q8_1<1><<<grid, 256, 0, stream>>>(
                g_fp4, g_sf, g_kb16_pad, g_scale, u_fp4, u_sf, u_kb16_pad, u_scale,
                xq, out_act, oq, K, N, 1);
            break;
        case 2:
            detail::k_gemv_prepacked_nvfp4_swiglu_to_q8_1<2><<<grid, 256, 0, stream>>>(
                g_fp4, g_sf, g_kb16_pad, g_scale, u_fp4, u_sf, u_kb16_pad, u_scale,
                xq, out_act, oq, K, N, 2);
            break;
        case 3:
            detail::k_gemv_prepacked_nvfp4_swiglu_to_q8_1<3><<<grid, 256, 0, stream>>>(
                g_fp4, g_sf, g_kb16_pad, g_scale, u_fp4, u_sf, u_kb16_pad, u_scale,
                xq, out_act, oq, K, N, 3);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void)g_fp4; (void)g_sf; (void)g_kb16_pad; (void)g_scale;
    (void)u_fp4; (void)u_sf; (void)u_kb16_pad; (void)u_scale;
    (void)q8_1_act; (void)out_act; (void)out_q8_1; (void)K; (void)N; (void)T; (void)stream;
    return false;
#endif
}

} // namespace strata::glimmer::nvfp4lt
