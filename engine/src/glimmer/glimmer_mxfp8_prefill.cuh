#pragma once
// engine/src/glimmer/glimmer_mxfp8_prefill.cuh
// Clean-room MIT Blackwell (sm_120a / sm_121a) cuBLASLt MXFP8 (VEC32_UE8M0) tiled dense prefill.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// - Single-kernel FP32 [T, K] -> E4M3 + swizzled UE8M0 per-32 activation quantizer (zero extra amax/scale passes).
// - Single-kernel direct GGUF tile dequant -> E4M3 + swizzled UE8M0 covering all 24 GGUF formats (zero FP16/BF16 temp).
// - Double-buffered tiled cuBLASLt MXFP8 GEMM into Y[T, N] with nvfp4_scale folded into alpha (zero post-GEMM pass).

#include "nc_iq_tables.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#define GLIMMER_MXFP8_HAS_TOOLKIT 1
#else
#define GLIMMER_MXFP8_HAS_TOOLKIT 0
#endif

namespace strata::glimmer::mxfp8 {

inline bool available(int sm_major, int sm_minor) noexcept {
#if GLIMMER_MXFP8_HAS_TOOLKIT
    return (sm_major == 12) && (sm_minor == 0 || sm_minor == 1);
#else
    (void)sm_major;
    (void)sm_minor;
    return false;
#endif
}

inline size_t act_fp8_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0) return 0u;
    const int t_pad = (max_T + 15) & ~15;
    return static_cast<size_t>(t_pad) * static_cast<size_t>(max_K);
}

inline size_t act_sf_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0 || (max_K & 31) != 0) return 0u;
    const int t_pad = (max_T + 15) & ~15;
    const int rows_pad = (t_pad + 127) & ~127;
    const int kb_pad = ((max_K >> 5) + 3) & ~3;
    return static_cast<size_t>(rows_pad) * static_cast<size_t>(kb_pad);
}

namespace detail {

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

__device__ __forceinline__ void amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f && isfinite(amax)) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = static_cast<uint8_t>(e + 127);
        inv = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}

__device__ __forceinline__ void split_scale_ue8m0(float scale, uint8_t& ue8m0, float& m_d) {
    const float a = fabsf(scale);
    const uint32_t u = __float_as_uint(a);
    const uint32_t exp_b = (u >> 23) & 0xFFu;
    if (exp_b == 0u || exp_b == 255u) {
        ue8m0 = 1u;
        m_d = 0.0f;
        return;
    }
    ue8m0 = static_cast<uint8_t>(exp_b);
    const uint32_t sign_bit = __float_as_uint(scale) & 0x80000000u;
    m_d = __uint_as_float(sign_bit | (u & 0x007FFFFFu) | 0x3F800000u);
}

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return __nv_fp8x2_e4m3(make_float2(a, b)).__x;
#endif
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

__device__ __forceinline__ float ue4m3_half_dev(uint8_t x) {
    if ((x & 0x7Fu) == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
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

__device__ __forceinline__ uint2 pack8_f32_to_e4m3(const float (&v)[8], float inv) {
    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv, v[1] * inv);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv, v[3] * inv);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv, v[5] * inv);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv, v[7] * inv);
    return make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                      static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

// Single-kernel FP32 [T, K] -> E4M3 [T_pad, K] + swizzled UE8M0 [rows_pad, kb_pad].
// 4 threads per 32-element block (8 floats -> STG.64), 2D grid (rows_pad, ceil(kb_pad / 64)).
__global__ void __launch_bounds__(256) k_quant_f32_to_mxfp8(
    const float* __restrict__ x_f32, int T, int rows_fp8, int rows_pad,
    int K, int nb, int kb_pad, bool aligned16,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 2; // 0..63 blocks of 32 elements per CTA
    const int sub = tid & 3;         // 0..3: 8 elements per thread
    const int kb = static_cast<int>(blockIdx.y) * 64 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= T || kb >= nb) {
        if (r < rows_fp8 && kb < nb) {
            *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(r) * static_cast<size_t>(K) +
                                      static_cast<size_t>(kb) * 32u + static_cast<size_t>(sub) * 8u) =
                make_uint2(0u, 0u);
        }
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K) +
                        static_cast<size_t>(kb) * 32u + static_cast<size_t>(sub) * 8u;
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
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);

    *reinterpret_cast<uint2*>(out_fp8 + base) = pack8_f32_to_e4m3(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Fast direct Q8_0 (34B / 32 elems) -> MXFP8 (zero warp reduction via exact exponent split).
__global__ void __launch_bounds__(256) k_dequant_q8_0_to_mxfp8(
    const uint8_t* __restrict__ w, int rows, int rows_pad, int K, int nb, int kb_pad,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 2;
    const int sub = tid & 3;
    const int kb = static_cast<int>(blockIdx.y) * 64 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= rows || kb >= nb) {
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const uint8_t* blk = w + (static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(kb)) * 34u;
    const float d = ld_f16_f32(blk);
    uint8_t ue8m0 = 1u;
    float m_d = 0.0f;
    split_scale_ue8m0(d, ue8m0, m_d);

    const uint8_t* qp = blk + 2 + sub * 8;
    const uint32_t q0 = ld_u32_u(qp);
    const uint32_t q1 = ld_u32_u(qp + 4);
    const uint16_t p0 = cvt_e4m3x2_f32(m_d * static_cast<float>(static_cast<int8_t>(q0 & 0xFFu)),
                                       m_d * static_cast<float>(static_cast<int8_t>((q0 >> 8) & 0xFFu)));
    const uint16_t p1 = cvt_e4m3x2_f32(m_d * static_cast<float>(static_cast<int8_t>((q0 >> 16) & 0xFFu)),
                                       m_d * static_cast<float>(static_cast<int8_t>((q0 >> 24) & 0xFFu)));
    const uint16_t p2 = cvt_e4m3x2_f32(m_d * static_cast<float>(static_cast<int8_t>(q1 & 0xFFu)),
                                       m_d * static_cast<float>(static_cast<int8_t>((q1 >> 8) & 0xFFu)));
    const uint16_t p3 = cvt_e4m3x2_f32(m_d * static_cast<float>(static_cast<int8_t>((q1 >> 16) & 0xFFu)),
                                       m_d * static_cast<float>(static_cast<int8_t>((q1 >> 24) & 0xFFu)));
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(r) * static_cast<size_t>(K) +
                              static_cast<size_t>(kb) * 32u + static_cast<size_t>(sub) * 8u) =
        make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Unified 4-threads-per-32-element fused dequant -> MXFP8 kernel covering all remaining 23 GGUF formats.
// Vectorized 32b/64b/128b loads, zero intermediate FP16/BF16 buffer, exact per-32 UE8M0, 0 register spills.
template <int QTYPE>
__global__ void __launch_bounds__(256) k_dequant_generic_to_mxfp8(
    const uint8_t* __restrict__ w, size_t row_bytes, int rows, int rows_pad,
    int K, int nb, int kb_pad, bool aligned4, bool aligned8, bool aligned16,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf) {
    namespace iq = strata::nemochonk::iq;
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_in_cta = tid >> 2; // 0..63 blocks of 32 elements per CTA
    const int sub = tid & 3;         // 0..3: 8 contiguous elements per thread
    const int kb = static_cast<int>(blockIdx.y) * 64 + blk_in_cta;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= rows || kb >= nb) {
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const uint8_t* row_ptr = w + static_cast<size_t>(r) * row_bytes;
    float v[8];

    if constexpr (QTYPE == 0) { // F32
        const float* p = reinterpret_cast<const float*>(row_ptr) + static_cast<size_t>(kb) * 32u + sub * 8;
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
        const uint8_t* p = row_ptr + (static_cast<size_t>(kb) * 32u + sub * 8) * 2u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = ld_u32_fast(p + j * 4, aligned4);
            v[2 * j]     = __half2float(__ushort_as_half(static_cast<uint16_t>(h & 0xFFFFu)));
            v[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(h >> 16)));
        }
    } else if constexpr (QTYPE == 30) { // BF16
        const uint8_t* p = row_ptr + (static_cast<size_t>(kb) * 32u + sub * 8) * 2u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = ld_u32_fast(p + j * 4, aligned4);
            v[2 * j]     = __uint_as_float((h & 0xFFFFu) << 16);
            v[2 * j + 1] = __uint_as_float(h & 0xFFFF0000u);
        }
    } else if constexpr (QTYPE == 2) { // Q4_0 (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 18u;
        const float d = ld_f16_f32(blk);
        const bool hi = (sub >= 2);
        const uint8_t* qp = blk + 2u + (sub & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(static_cast<int>((q0 >> (8 * j)) & 0x0Fu) - 8);
            v[j + 4] = d * static_cast<float>(static_cast<int>((q1 >> (8 * j)) & 0x0Fu) - 8);
        }
    } else if constexpr (QTYPE == 3) { // Q4_1 (20B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 20u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float m = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const bool hi = (sub >= 2);
        const uint8_t* qp = blk + 4u + (sub & 1) * 8;
        uint32_t q0 = ld_u32_fast(qp, aligned4);
        uint32_t q1 = ld_u32_fast(qp + 4, aligned4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = fmaf(d, static_cast<float>((q0 >> (8 * j)) & 0x0Fu), m);
            v[j + 4] = fmaf(d, static_cast<float>((q1 >> (8 * j)) & 0x0Fu), m);
        }
    } else if constexpr (QTYPE == 6) { // Q5_0 (22B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 22u;
        const float d = ld_f16_f32(blk);
        const uint32_t qh = ld_u32_u(blk + 2u);
        const bool hi = (sub >= 2);
        const int off = (sub & 1) * 8;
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
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 24u;
        const uint32_t dm = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float m = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t qh = ld_u32_fast(blk + 4u, aligned4);
        const bool hi = (sub >= 2);
        const int off = (sub & 1) * 8;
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
    } else if constexpr (QTYPE == 20) { // IQ4_NL (18B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 18u;
        const float d = ld_f16_f32(blk);
        const bool hi = (sub >= 2);
        const uint8_t* qp = blk + 2u + (sub & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(iq::c_kvalues_iq4nl[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = d * static_cast<float>(iq::c_kvalues_iq4nl[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 39) { // MXFP4 (17B / 32)
        const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * 17u;
        const float d = e8m0_half_dev(__ldg(blk));
        const bool hi = (sub >= 2);
        const uint8_t* qp = blk + 1u + (sub & 1) * 8;
        uint32_t q0 = ld_u32_u(qp);
        uint32_t q1 = ld_u32_u(qp + 4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 40) { // NVFP4 (36B / 64)
        const int b64 = kb >> 1;
        const int half32 = kb & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 36u;
        const int s = half32 * 2 + (sub >> 1); // sub-block 0..3
        const bool hi = (sub & 1) != 0;
        const float d = ue4m3_half_dev(__ldg(blk + s));
        const uint8_t* qp = blk + 4u + s * 8;
        uint32_t q0 = ld_u32_fast(qp, aligned4);
        uint32_t q1 = ld_u32_fast(qp + 4, aligned4);
        if (hi) { q0 >>= 4; q1 >>= 4; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = d * static_cast<float>(iq::c_kvalues_mxfp4x2[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 42) { // Q2_0 (18B / 64)
        const int b64 = kb >> 1;
        const int half32 = kb & 1;
        const uint8_t* blk = row_ptr + static_cast<size_t>(b64) * 18u;
        const float d = ld_f16_f32(blk);
        const uint16_t b01 = ld_u16_u(blk + 2u + half32 * 8 + sub * 2);
        const uint32_t b0 = b01 & 0xFFu;
        const uint32_t b1 = b01 >> 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = d * static_cast<float>(static_cast<int>((b0 >> (2 * j)) & 3u) - 1);
            v[j + 4] = d * static_cast<float>(static_cast<int>((b1 >> (2 * j)) & 3u) - 1);
        }
    } else if constexpr (QTYPE == 10) { // Q2_K (84B / 256)
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int n = ib >> 2;
        const int sh = (ib & 3) * 2;
        const int hf = sub >> 1;
        const int sub8 = sub & 1;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int n = ib >> 2;
        const int s = ib & 3;
        const int hf = sub >> 1;
        const int off = sub * 8;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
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
        const uint2 q = ld_u64_fast(blk + 16u + 32 * pair + sub * 8, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = fmaf(dl, static_cast<float>((q0 >> (8 * j)) & 0x0Fu), -ml);
            v[j + 4] = fmaf(dl, static_cast<float>((q1 >> (8 * j)) & 0x0Fu), -ml);
        }
    } else if constexpr (QTYPE == 13) { // Q5_K (176B / 256)
        const int sb = kb >> 3;
        const int ib = kb & 7;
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
        const uint2 q = ld_u64_fast(blk + 48u + 32 * pair + sub * 8, aligned8);
        const uint2 h = ld_u64_fast(blk + 16u + sub * 8, aligned8);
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int n = ib >> 2;
        const int q = ib & 3;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 210u;
        const float d_sup = ld_f16_f32(blk + 208u);
        const int8_t sc_v = static_cast<int8_t>(__ldg(blk + 192u + 8 * n + 2 * q + (sub >> 1)));
        const float ds = d_sup * static_cast<float>(sc_v);
        const uint8_t* ql = blk + 64 * n + 32 * (q & 1) + sub * 8;
        const uint8_t* qh = blk + 128 + 32 * n + sub * 8;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 136u;
        const uint32_t d_sh = ld_u32_fast(blk, aligned4);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(d_sh & 0xFFFFu)));
        const uint16_t sh = static_cast<uint16_t>(d_sh >> 16);
        const uint8_t sl_b = __ldg(blk + 4u + (ib >> 1));
        const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float sc = d * static_cast<float>(ls - 32);
        const bool hi = (sub >= 2);
        const uint2 q = ld_u64_fast(blk + 8u + ib * 16 + (sub & 1) * 8, aligned8);
        const uint32_t q0 = hi ? (q.x >> 4) : q.x;
        const uint32_t q1 = hi ? (q.y >> 4) : q.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]     = sc * static_cast<float>(iq::c_kvalues_iq4nl[(q0 >> (8 * j)) & 0x0Fu]);
            v[j + 4] = sc * static_cast<float>(iq::c_kvalues_iq4nl[(q1 >> (8 * j)) & 0x0Fu]);
        }
    } else if constexpr (QTYPE == 29) { // IQ1_M (56B / 256)
        const int sb = kb >> 3;
        const int ib = kb & 7;
        const int l = sub;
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

    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);

    const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(K) +
                           static_cast<size_t>(kb) * 32u + static_cast<size_t>(sub) * 8u;
    *reinterpret_cast<uint2*>(out_fp8 + out_off) = pack8_f32_to_e4m3(v, inv);
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Repack T_rem (1..15) rows of swizzled UE8M0 scale factors starting at r_off into a fresh 128-row SF block.
__global__ void __launch_bounds__(256) k_copy_sf_tail(
    const uint8_t* __restrict__ src_sf, uint8_t* __restrict__ dst_sf,
    int r_off, int t_rem, int kb_pad) {
    const int total = 128 * kb_pad;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); idx < total; idx += stride) {
        const int r = idx / kb_pad;
        const int kb = idx - r * kb_pad;
        const uint8_t val = (r < t_rem) ? src_sf[sf_swizzle_off(r_off + r, kb, kb_pad)] : static_cast<uint8_t>(0x7Fu);
        dst_sf[sf_swizzle_off(r, kb, kb_pad)] = val;
    }
}

// Scatter-copy T_rem (1..15) rows of tile_n outputs from contiguous tail_y[16, tile_n] -> y_dst[T_rem, ldc].
__global__ void __launch_bounds__(256) k_copy_tail_rows(
    const float* __restrict__ src, float* __restrict__ dst,
    int rows, int tile_n, int ldc) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows || col >= tile_n) return;
    dst[static_cast<size_t>(r) * static_cast<size_t>(ldc) + static_cast<size_t>(col)] =
        src[static_cast<size_t>(r) * static_cast<size_t>(tile_n) + static_cast<size_t>(col)];
}

} // namespace detail

inline size_t weight_panel_bytes_needed(int N, int K, bool include_tail_scratch = false) noexcept {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return 0u;
    const int kb_pad = ((K >> 5) + 3) & ~3;
    const size_t fp8_b = detail::align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t sf_b = detail::align256(static_cast<size_t>((N + 127) & ~127) * static_cast<size_t>(kb_pad));
    size_t total = fp8_b + sf_b;
    if (include_tail_scratch) {
        total += detail::align256(128u * static_cast<size_t>(kb_pad));
        total += detail::align256(16u * static_cast<size_t>(N) * sizeof(float));
    }
    return total;
}

// Per-device RAII cuBLASLt MXFP8 (VEC32_UE8M0) plan cache keyed by (T_pad, tile_N, K, ldc).
struct MxFp8PlanCache {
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

    MxFp8PlanCache() = default;
    MxFp8PlanCache(const MxFp8PlanCache&) = delete;
    MxFp8PlanCache& operator=(const MxFp8PlanCache&) = delete;

    void clear() {
        for (auto& kv : plans) {
            if (kv.second.lY) cublasLtMatrixLayoutDestroy(kv.second.lY);
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lW) cublasLtMatrixLayoutDestroy(kv.second.lW);
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
    }

    ~MxFp8PlanCache() { clear(); }

    bool run_matmul(cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
                    const uint8_t* w_fp8, const uint8_t* w_sf,
                    const uint8_t* a_fp8, const uint8_t* a_sf,
                    float* y_f32, int T_pad, int tile_n, int K, int ldc,
                    float alpha, cudaStream_t stream) {
#if GLIMMER_MXFP8_HAS_TOOLKIT
        if (!lt || !w_fp8 || !w_sf || !a_fp8 || !a_sf || !y_f32) return false;
        if (T_pad <= 0 || tile_n <= 0 || K <= 0 || ldc < tile_n) return false;
        if ((T_pad & 15) != 0 || (tile_n & 15) != 0 || (K & 31) != 0 || (ldc & 3) != 0) return false;

        const Key key{T_pad, tile_n, K, ldc};
        auto it = plans.find(key);
        if (it == plans.end()) {
            CachedPlan plan{};
            const cublasOperation_t opT = CUBLAS_OP_T;
            const cublasOperation_t opN = CUBLAS_OP_N;
            const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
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
                st = cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_8F_E4M3, K, tile_n, K);
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, T_pad, K);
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
        return cublasLtMatmul(lt, plan.desc, &alpha, w_fp8, plan.lW, a_fp8, plan.lA, &beta,
                              y_f32, plan.lY, y_f32, plan.lY, &plan.algo, lt_ws, lt_ws_bytes, stream) ==
               CUBLAS_STATUS_SUCCESS;
#else
        (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)w_fp8; (void)w_sf; (void)a_fp8; (void)a_sf;
        (void)y_f32; (void)T_pad; (void)tile_n; (void)K; (void)ldc; (void)alpha; (void)stream;
        return false;
#endif
    }
};

inline void quant_f32_to_mxfp8(const float* x_f32, int T, int K,
                               uint8_t* out_fp8, uint8_t* out_sf, cudaStream_t stream) {
#if GLIMMER_MXFP8_HAS_TOOLKIT
    if (!x_f32 || !out_fp8 || !out_sf || T <= 0 || K <= 0 || (K & 31) != 0) return;
    const int nb = K >> 5;
    const int kb_pad = (nb + 3) & ~3;
    const int rows_fp8 = (T + 15) & ~15;
    const int rows_pad = (rows_fp8 + 127) & ~127;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u);
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb_pad + 63) / 64));
    detail::k_quant_f32_to_mxfp8<<<grid, 256, 0, stream>>>(
        x_f32, T, rows_fp8, rows_pad, K, nb, kb_pad, aligned16, out_fp8, out_sf);
#else
    (void)x_f32; (void)T; (void)K; (void)out_fp8; (void)out_sf; (void)stream;
#endif
}

inline bool dequant_tile_to_mxfp8(int qtype, const void* raw_w, int row0, int tile_n, int K,
                                  uint8_t* out_fp8, uint8_t* out_sf, cudaStream_t stream) {
#if GLIMMER_MXFP8_HAS_TOOLKIT
    if (!raw_w || !out_fp8 || !out_sf || row0 < 0 || tile_n <= 0 || K <= 0 || (K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out_fp8) & 7u) != 0u) return false;
    const size_t rb = detail::row_bytes_for_qtype(qtype, K);
    if (rb == 0u) return false;

    const uint8_t* src = static_cast<const uint8_t*>(raw_w) + static_cast<size_t>(row0) * rb;
    const int nb = K >> 5;
    const int kb_pad = (nb + 3) & ~3;
    const int rows_pad = (tile_n + 127) & ~127;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) && ((rb & 3u) == 0u);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) && ((rb & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((rb & 15u) == 0u);
    const dim3 grid(static_cast<unsigned>(rows_pad), static_cast<unsigned>((kb_pad + 63) / 64));

#define GLIMMER_MXFP8_DEQ_CASE(QT) \
    case QT: \
        detail::k_dequant_generic_to_mxfp8<QT><<<grid, 256, 0, stream>>>( \
            src, rb, tile_n, rows_pad, K, nb, kb_pad, aligned4, aligned8, aligned16, out_fp8, out_sf); \
        return cudaGetLastError() == cudaSuccess

    switch (qtype) {
        case 8:
            detail::k_dequant_q8_0_to_mxfp8<<<grid, 256, 0, stream>>>(
                src, tile_n, rows_pad, K, nb, kb_pad, out_fp8, out_sf);
            return cudaGetLastError() == cudaSuccess;
        GLIMMER_MXFP8_DEQ_CASE(0);
        GLIMMER_MXFP8_DEQ_CASE(1);
        GLIMMER_MXFP8_DEQ_CASE(2);
        GLIMMER_MXFP8_DEQ_CASE(3);
        GLIMMER_MXFP8_DEQ_CASE(6);
        GLIMMER_MXFP8_DEQ_CASE(7);
        GLIMMER_MXFP8_DEQ_CASE(10);
        GLIMMER_MXFP8_DEQ_CASE(11);
        GLIMMER_MXFP8_DEQ_CASE(12);
        GLIMMER_MXFP8_DEQ_CASE(13);
        GLIMMER_MXFP8_DEQ_CASE(14);
        GLIMMER_MXFP8_DEQ_CASE(16);
        GLIMMER_MXFP8_DEQ_CASE(17);
        GLIMMER_MXFP8_DEQ_CASE(18);
        GLIMMER_MXFP8_DEQ_CASE(19);
        GLIMMER_MXFP8_DEQ_CASE(20);
        GLIMMER_MXFP8_DEQ_CASE(21);
        GLIMMER_MXFP8_DEQ_CASE(22);
        GLIMMER_MXFP8_DEQ_CASE(23);
        GLIMMER_MXFP8_DEQ_CASE(29);
        GLIMMER_MXFP8_DEQ_CASE(30);
        GLIMMER_MXFP8_DEQ_CASE(39);
        GLIMMER_MXFP8_DEQ_CASE(40);
        GLIMMER_MXFP8_DEQ_CASE(42);
        default:
            return false;
    }
#undef GLIMMER_MXFP8_DEQ_CASE
#else
    (void)qtype; (void)raw_w; (void)row0; (void)tile_n; (void)K; (void)out_fp8; (void)out_sf; (void)stream;
    return false;
#endif
}

inline bool run_tiled_gemm(MxFp8PlanCache& cache, cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
                           int qtype, const void* raw_w, float nvfp4_scale,
                           const uint8_t* a_fp8, const uint8_t* a_sf,
                           float* y_f32, int T, int N, int K,
                           uint8_t* tile_pool, size_t panel_bytes, cudaStream_t stream,
                           size_t total_pool_bytes = 0u) {
#if GLIMMER_MXFP8_HAS_TOOLKIT
    if (!lt || !raw_w || !a_fp8 || !a_sf || !y_f32 || !tile_pool) return false;
    if (T <= 0 || N <= 0 || K < 32 || (N & 15) != 0 || (K & 31) != 0) return false;
    if (detail::row_bytes_for_qtype(qtype, K) == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(tile_pool) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_fp8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_sf) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32) & 15u) != 0u) {
        return false;
    }

    const int nb = K >> 5;
    const int kb_pad = (nb + 3) & ~3;
    const int T_al = T & ~15;
    const int T_rem = T - T_al;
    const bool need_sf_repack = (T_rem > 0) && ((T_al & 127) != 0);
    const size_t tsf_bytes = need_sf_repack ? detail::align256(128u * static_cast<size_t>(kb_pad)) : 0u;

    const size_t eff_total_bytes = ((total_pool_bytes > 0u) ? total_pool_bytes : (2u * panel_bytes)) &
                                   ~static_cast<size_t>(255u);
    const size_t eff_panel_bytes = (eff_total_bytes >> 1) & ~static_cast<size_t>(255u);

    auto fits_budget = [&](int rows, size_t budget) -> bool {
        if (rows < 16 || (rows & 15) != 0) return false;
        const size_t fp8_b = detail::align256(static_cast<size_t>(rows) * static_cast<size_t>(K));
        const size_t sf_b = detail::align256(static_cast<size_t>((rows + 127) & ~127) * static_cast<size_t>(kb_pad));
        const size_t ty_b = (T_rem > 0) ? detail::align256(16u * static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return (fp8_b + sf_b + tsf_bytes + ty_b) <= budget;
    };

    // Single-buffer full-matrix shot when the entire matrix fits in eff_total_bytes (cuts VRAM pool in half!).
    int max_tile_rows = 0;
    bool single_shot = false;
    if (fits_budget(N, eff_total_bytes)) {
        max_tile_rows = N;
        single_shot = true;
    } else {
        const size_t per_row_est = static_cast<size_t>(K) + static_cast<size_t>(kb_pad) +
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

    const float alpha = (qtype == 40) ? nvfp4_scale : 1.0f;

    // For T % 16 != 0 and T_al % 128 == 0, row T_al aligns to a 128-row SF tile boundary directly in a_sf.
    const uint8_t* direct_tail_sf =
        (T_rem > 0 && !need_sf_repack)
            ? (a_sf + static_cast<size_t>(T_al >> 7) * static_cast<size_t>(kb_pad >> 2) * 512u)
            : nullptr;

    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
        const int tile_n = (std::min)(max_tile_rows, N - row0);
        uint8_t* panel = single_shot ? tile_pool : (tile_pool + static_cast<size_t>(ti & 1) * eff_panel_bytes);
        const size_t fp8_b = detail::align256(static_cast<size_t>(tile_n) * static_cast<size_t>(K));
        const size_t sf_b = detail::align256(static_cast<size_t>((tile_n + 127) & ~127) * static_cast<size_t>(kb_pad));
        uint8_t* w_fp8 = panel;
        uint8_t* w_sf = panel + fp8_b;

        if (!dequant_tile_to_mxfp8(qtype, raw_w, row0, tile_n, K, w_fp8, w_sf, stream)) {
            return false;
        }
        if (T_al > 0) {
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp8, w_sf, a_fp8, a_sf,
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
                const int sf_total = 128 * kb_pad;
                const unsigned sf_blks = static_cast<unsigned>((std::min)(32, (sf_total + 255) / 256));
                detail::k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                    a_sf, tail_sf, T_al, T_rem, kb_pad);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            const uint8_t* eff_tail_sf = need_sf_repack ? tail_sf : direct_tail_sf;
            float* tail_y = reinterpret_cast<float*>(tail_y_raw);
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp8, w_sf,
                                  a_fp8 + static_cast<size_t>(T_al) * static_cast<size_t>(K),
                                  eff_tail_sf, tail_y, 16, tile_n, K, tile_n, alpha, stream)) {
                return false;
            }
            const dim3 tgrid(static_cast<unsigned>((tile_n + 255) / 256), static_cast<unsigned>(T_rem));
            detail::k_copy_tail_rows<<<tgrid, 256, 0, stream>>>(
                tail_y, y_f32 + static_cast<size_t>(T_al) * static_cast<size_t>(N) + row0, T_rem, tile_n, N);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
#else
    (void)cache; (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)qtype; (void)raw_w; (void)nvfp4_scale;
    (void)a_fp8; (void)a_sf; (void)y_f32; (void)T; (void)N; (void)K; (void)tile_pool; (void)panel_bytes;
    (void)stream; (void)total_pool_bytes;
    return false;
#endif
}

} // namespace strata::glimmer::mxfp8
