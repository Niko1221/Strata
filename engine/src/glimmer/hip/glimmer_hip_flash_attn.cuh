#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB, 30.5 KiB for the RDNA4 16-row kernel (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4), NVFP4 (5) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else if constexpr (KV_FMT == 4) {
        // Q4_1: per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    } else {
        return 0.0f; // NVFP4 uses vectorized load_kv_vec4/load_kv_vec4_h2
    }
}

// Vectorized 4-element KV dequantizer (#11277; d0 must be a multiple of 4 in 0..124).
template <int KV_FMT>
__device__ __forceinline__ void load_kv_vec4(
    const void* __restrict__ cache, int64_t slot, int kv_h, int d0, int n_kv, float4& out) {
    constexpr int D = 128;
    const int elem0 = kv_h * D + d0;
    if constexpr (KV_FMT == 0) {
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + elem0;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        out = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(row + elem0));
        const int grp = elem0 >> 5;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2))));
        out = make_float4(
            static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * sc,
            static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * sc);
    } else if constexpr (KV_FMT == 4) {
        // Q4_1: 20 B per 32-elem block (__half2 dm + uint32_t qs[4], 4-byte aligned!)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 5;
        const int loc = elem0 & 31;
        const uint8_t* blk = row + grp * 20;
        const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_u));
        const int w_idx = (loc & 15) >> 2;
        const uint32_t qword = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
        const uint32_t q = (loc >= 16) ? (qword >> 4) : qword;
        out = make_float4(
            fmaf(static_cast<float>((q      ) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >>  8) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >> 16) & 0xFu), dm.x, dm.y),
            fmaf(static_cast<float>((q >> 24) & 0xFu), dm.x, dm.y));
    } else if constexpr (KV_FMT == 5) {
        // NVFP4: 9 B per 16-elem block (byte 0: E4M3FN scale, bytes 1..8: 16 E2M1 nibbles)
        const int stride = (n_kv * D / 16) * 9;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 4;
        const int loc = elem0 & 15;
        const uint8_t* blk = row + grp * 9;
        const uint32_t u = static_cast<uint32_t>(__ldg(blk) & 0x7Fu);
        const uint32_t exp = (u >> 3) & 0xFu;
        const uint32_t man = u & 0x7u;
        const float half_s = 0.5f * ((exp == 0u)
            ? (static_cast<float>(man) * (1.0f / 512.0f))
            : __uint_as_float(((exp + 120u) << 23) | (man << 20)));
        const uint8_t b0 = __ldg(blk + 1 + (loc >> 1));
        const uint8_t b1 = __ldg(blk + 2 + (loc >> 1));
        auto deq = [&](uint32_t nib) -> float {
            const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
            const float v = static_cast<float>(mag2) * half_s;
            return (nib & 8u) ? -v : v;
        };
        out = make_float4(deq(b0 & 0xFu), deq(b0 >> 4), deq(b1 & 0xFu), deq(b1 >> 4));
    } else {
        out = make_float4(
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 0, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 1, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 2, n_kv),
            load_kv_elem<KV_FMT>(cache, slot, kv_h, d0 + 3, n_kv));
    }
}

// Direct packed FP16 (uint2 = 4 x _Float16) KV dequantizer for FP16/Q8_0/Q4_1/NVFP4 (#11277).
using fa_h2_t = _Float16 __attribute__((ext_vector_type(2)));

template <int KV_FMT>
__device__ __forceinline__ uint2 load_kv_vec4_h2(
    const void* __restrict__ cache, int64_t slot, int kv_h, int d0, int n_kv) {
    constexpr int D = 128;
    const int elem0 = kv_h * D + d0;
    if constexpr (KV_FMT == 0) {
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + elem0;
        return __ldg(reinterpret_cast<const uint2*>(p));
    } else if constexpr (KV_FMT == 1) {
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const uint32_t u4 = __ldg(reinterpret_cast<const uint32_t*>(row + elem0)) ^ 0x80808080u;
        const int grp = elem0 >> 5;
        const _Float16 sc = __builtin_bit_cast(_Float16, __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2)));
        const fa_h2_t sc2 = {sc, sc};
        const fa_h2_t off = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
        const fa_h2_t h0 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, u4, 0x07010700u)) + off) * sc2;
        const fa_h2_t h1 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, u4, 0x07030702u)) + off) * sc2;
        return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    } else if constexpr (KV_FMT == 4) {
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem0 >> 5;
        const int loc = elem0 & 31;
        const uint8_t* blk = row + grp * 20;
        const uint32_t dm_u = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const fa_h2_t dm = __builtin_bit_cast(fa_h2_t, dm_u);
        const fa_h2_t sc2 = {dm[0], dm[0]};
        const fa_h2_t mn2 = {dm[1], dm[1]};
        const fa_h2_t off = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};
        const int w_idx = (loc & 15) >> 2;
        const uint32_t qword = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + w_idx);
        const uint32_t q = ((loc >= 16) ? (qword >> 4) : qword) & 0x0F0F0F0Fu;
        const fa_h2_t h0 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, q, 0x07010700u)) + off) * sc2 + mn2;
        const fa_h2_t h1 = (__builtin_bit_cast(fa_h2_t, __builtin_amdgcn_perm(0x64646464u, q, 0x07030702u)) + off) * sc2 + mn2;
        return make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    } else {
        float4 vf;
        load_kv_vec4<KV_FMT>(cache, slot, kv_h, d0, n_kv, vf);
        const __half2 h0 = __floats2half2_rn(vf.x, vf.y);
        const __half2 h1 = __floats2half2_rn(vf.z, vf.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__device__ __forceinline__ void store_kv_tile_h2(
    _Float16 (&s_k)[16][136], _Float16 (&s_vt)[128][24],
    int kt, int d0, uint2 ku, uint2 vu) {
    *reinterpret_cast<uint2*>(&s_k[kt][d0]) = ku;
    const fa_h2_t vh0 = __builtin_bit_cast(fa_h2_t, vu.x);
    const fa_h2_t vh1 = __builtin_bit_cast(fa_h2_t, vu.y);
    s_vt[d0 + 0][kt] = vh0[0];
    s_vt[d0 + 1][kt] = vh0[1];
    s_vt[d0 + 2][kt] = vh1[0];
    s_vt[d0 + 3][kt] = vh1[1];
}

// Loads 8 KV elements into LDS for the RDNA4 16-row prefill kernel (#11625).
template <int FMT>
__device__ __forceinline__ void load_kv_vec8(
    const void* __restrict__ cache, int slot, int kv_h, int grp, int sub, int n_kv,
    int kt, _Float16 (&s_k)[32][136], _Float16 (&s_vt)[128][40], bool is_k) {
    constexpr int D = 128;
    const int d_grp = grp * 32;
    if constexpr (FMT == 4) {
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* blk = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride + (kv_h * 4 + grp) * 20;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const float sc = __half2float(__ushort_as_half(dm & 0xFFFFu));
        const float mn = __half2float(__ushort_as_half(dm >> 16));
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4 + sub * 4));
        const int d_lo = d_grp + sub * 4;
        const int d_hi = d_lo + 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qb = (q4 >> (j * 8)) & 0xFFu;
            const _Float16 vlo = static_cast<_Float16>(static_cast<float>(qb & 0x0Fu) * sc + mn);
            const _Float16 vhi = static_cast<_Float16>(static_cast<float>(qb >> 4) * sc + mn);
            if (is_k) {
                s_k[kt][d_lo + j] = vlo;
                s_k[kt][d_hi + j] = vhi;
            } else {
                s_vt[d_lo + j][kt] = vlo;
                s_vt[d_hi + j][kt] = vhi;
            }
        }
    } else if constexpr (FMT == 1) {
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const float sc = __half2float(__ushort_as_half(
            __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + (kv_h * 4 + grp) * 2))));
        const int d0 = d_grp + sub * 8;
        const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(row + kv_h * D + d0));
        const uint32_t words[2] = {q8.x, q8.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t q = static_cast<int8_t>((words[w] >> (j * 8)) & 0xFFu);
                const _Float16 v = static_cast<_Float16>(static_cast<float>(q) * sc);
                if (is_k) s_k[kt][d0 + w * 4 + j] = v;
                else      s_vt[d0 + w * 4 + j][kt] = v;
            }
        }
    } else {
        static_assert(FMT == 0, "Q5_0 / Q4_0 / NVFP4 use the 4-row kernel");
        const int d0 = d_grp + sub * 8;
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + kv_h * D + d0;
        const uint4 h8 = __ldg(reinterpret_cast<const uint4*>(p));
        const uint32_t words[4] = {h8.x, h8.y, h8.z, h8.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (words[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
            const _Float16 v = static_cast<_Float16>(__half2float(__ushort_as_half(bits)));
            if (is_k) s_k[kt][d0 + j] = v;
            else      s_vt[d0 + j][kt] = v;
        }
    }
}

// 16-query global attention tile for RDNA4 prefill (#11625): 4x fewer KV reads, bit-identical to 4-row kernel.
//   Grid: ((T + 15) / 16, n_kv), Block: 512 threads (16 waves), Static LDS: 30.5 KiB.
template <int KV_FMT>
__global__ void __launch_bounds__(512) k_hip_flash_prefill_gqa16_wmma_q16(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_IS_GFX12
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_BATCH = 32;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    __shared__ alignas(16) _Float16 s_k[K_BATCH][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_BATCH + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][16 + 8];

    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int max_k_row4  = pos0 + min(T - 1, (row | 3));

    const int ld_kt  = tid >> 4;
    const int ld_grp = (tid >> 2) & 3;
    const int ld_sub = tid & 3;

    for (int k0 = 0; k0 <= max_k_block; k0 += K_BATCH) {
        const int kp = k0 + ld_kt;
        if (kp <= max_k_block) {
            const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
            load_kv_vec8<KV_FMT>(cache_k, slot, kv_h, ld_grp, ld_sub, n_kv, ld_kt, s_k, s_vt, true);
            load_kv_vec8<KV_FMT>(cache_v, slot, kv_h, ld_grp, ld_sub, n_kv, ld_kt, s_k, s_vt, false);
        } else {
            const int d0 = ld_grp * 32 + ld_sub * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[ld_kt][d0 + j]  = static_cast<_Float16>(0.0f);
                s_vt[d0 + j][ld_kt] = static_cast<_Float16>(0.0f);
            }
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kt_off = ks * 16;
            const int k_cur  = k0 + kt_off;
            if (row_ok && k_cur <= my_abs) {
                f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const f16_frag_t kf = WmmaF16::load_frag(&s_k[kt_off + l16][dk * 16 + k_sub]);
                    s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
                }

                const int kp_lane = k_cur + l16;
                const bool k_valid = kp_lane <= my_abs;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                    const float sc = k_valid ? s_vec[i] : -1e30f;
                    const float tile_m = dpp16_max(sc);
                    const float new_m  = fmaxf(m_max[i], tile_m);
                    const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                    const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    if (alpha != 1.0f) {
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                    }
                    l_sum[i] = l_sum[i] * alpha + tile_l;
                    m_max[i] = new_m;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                }

                asm volatile("s_wait_dscnt 0x0" ::: "memory");
                __builtin_amdgcn_wave_barrier();

                const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
                if (k_cur + 15 <= max_k_row4) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][kt_off + k_sub]);
                        o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
                    }
                } else {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][kt_off + k_sub]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (k_cur + k_sub + j > max_k_row4) vf[j] = static_cast<_Float16>(0.0f);
                        }
                        o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
                    }
                }
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

// Wave32 FP16 WMMA FlashAttention-2 Prefill:
//   Grid: ((T + 3) / 4, n_kv), Block: 128 threads (4 waves = 4 query tokens x 16 Q heads each).
//   Static LDS: s_k[16][136] (4.35 KiB) + s_vt[128][24] (6.14 KiB) + s_p[4][16][24] (3.07 KiB) = 13.6 KiB!
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // Shared KV tiles + per-wave probability staging (13.6 KiB total LDS << 64 KiB!)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] into FP16 WMMA fragments (8 fragments per lane, zero LDS!)
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    // Online softmax state for the 8 heads owned by this lane half (h = wmma_d_row(i, hi)).
    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];  // 8 tiles of 16 output dims -> full 128 head_dim!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        if constexpr (KV_FMT == 4) {
            // Q4_1 (#11276): 1 thread per (kt, 32-elem block) per cache (6 loads vs 96).
            const int kt = tid >> 3;        // 0..15
            const int blk_idx = tid & 7;    // 0..3 K, 4..7 V
            const int b = blk_idx & 3;
            const int kp = k0 + kt;
            const void* cache = (blk_idx < 4) ? cache_k : cache_v;
            if (kp <= max_k_block) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                const uint8_t* row = static_cast<const uint8_t*>(cache) +
                                     static_cast<size_t>(slot) * (static_cast<size_t>(n_kv) * 80u);
                const uint8_t* blk = row + static_cast<size_t>(kv_h * 4 + b) * 20u;
                const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
                const uint32_t words[4] = {
                    __ldg(reinterpret_cast<const uint32_t*>(blk + 4)),
                    __ldg(reinterpret_cast<const uint32_t*>(blk + 8)),
                    __ldg(reinterpret_cast<const uint32_t*>(blk + 12)),
                    __ldg(reinterpret_cast<const uint32_t*>(blk + 16))
                };
#pragma unroll
                for (int loc = 0; loc < 32; ++loc) {
                    const uint32_t byte = (words[(loc & 15) >> 2] >> (((loc & 15) & 3) << 3)) & 0xFFu;
                    const int nib = (loc < 16) ? static_cast<int>(byte & 0x0Fu) : static_cast<int>(byte >> 4);
                    const _Float16 v = static_cast<_Float16>(static_cast<float>(nib) * sc + mn);
                    if (blk_idx < 4) s_k[kt][b * 32 + loc]  = v;
                    else             s_vt[b * 32 + loc][kt] = v;
                }
            } else {
#pragma unroll
                for (int loc = 0; loc < 32; ++loc) {
                    if (blk_idx < 4) s_k[kt][b * 32 + loc]  = static_cast<_Float16>(0.0f);
                    else             s_vt[b * 32 + loc][kt] = static_cast<_Float16>(0.0f);
                }
            }
        } else if constexpr (KV_FMT == 0) {
            // FP16 (#11276): uint4 (8 halves) per (kt, d-chunk), K & V together.
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int kt = idx >> 4;
                const int d0 = (idx & 15) << 3;
                const int kp = k0 + kt;
                if (kp <= max_k_block) {
                    const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                    const uint4 vk = *reinterpret_cast<const uint4*>(
                        static_cast<const __half*>(cache_k) +
                        static_cast<size_t>(slot) * (static_cast<size_t>(n_kv) * D) +
                        static_cast<size_t>(kv_h * D + d0));
                    *reinterpret_cast<uint4*>(&s_k[kt][d0]) = vk;
                    const uint4 vv = *reinterpret_cast<const uint4*>(
                        static_cast<const __half*>(cache_v) +
                        static_cast<size_t>(slot) * (static_cast<size_t>(n_kv) * D) +
                        static_cast<size_t>(kv_h * D + d0));
                    const _Float16* vhalves = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_vt[d0 + j][kt] = vhalves[j];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_k[kt][d0 + j]  = static_cast<_Float16>(0.0f);
                        s_vt[d0 + j][kt] = static_cast<_Float16>(0.0f);
                    }
                }
            }
        } else if constexpr (KV_FMT == 1 || KV_FMT == 5) {
            // Vectorized 4-elem packed FP16 loads for Q8_0 and NVFP4 (4x fewer loads!).
            const int d0 = lane << 2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kt = wave + i * 4;
                const int kp = k0 + kt;
                uint2 ku = make_uint2(0u, 0u);
                uint2 vu = make_uint2(0u, 0u);
                if (kp <= max_k_block) {
                    const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                    ku = load_kv_vec4_h2<KV_FMT>(cache_k, slot, kv_h, d0, n_kv);
                    vu = load_kv_vec4_h2<KV_FMT>(cache_v, slot, kv_h, d0, n_kv);
                }
                store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
            }
        } else {
            // Cooperatively load K_TILE x 128 K and transposed V into LDS (128 threads -> 16 elems/thread).
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int idx = tid + i * 128;  // 0..2047
                const int kt = idx >> 7;        // 0..15
                const int d  = idx & 127;       // 0..127
                const int kp = k0 + kt;
                if (kp <= max_k_block) {
                    const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                    s_k[kt][d]  = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d, n_kv));
                    s_vt[d][kt] = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d, n_kv));
                } else {
                    s_k[kt][d]  = static_cast<_Float16>(0.0f);
                    s_vt[d][kt] = static_cast<_Float16>(0.0f);
                }
            }
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP online softmax -> stage P into s_p[wave][h][l16]
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                const float new_m  = fmaxf(m_max[i], tile_m);
                const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
                // Rescale previous output accumulators only when m_max actually moved (alpha != 1).
                if (alpha != 1.0f) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        o_acc[dt][i] *= alpha;
                    }
                }
                l_sum[i] = l_sum[i] * alpha + tile_l;
                m_max[i] = new_m;
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P[h, 0..15] * V[0..15, d]
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

// Wave32 FP16 WMMA Split-KV GQA-16 Decode/Verify Attention (Stage 1, T = 2..16, head_dim=128; #11277).
// Pairs with existing launch_gqa_split_reduce (natural-log part_m, unnormalized part_l & part_o).
// Grid: ((T + 3) / 4, n_kv, num_splits), Block: 128 (4 waves = 4 query rows x 16 GQA heads each).
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_split_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits, int split_stride) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;
    const int sp = static_cast<int>(blockIdx.z);
    const int sp_stride = (split_stride > 0) ? split_stride : num_splits;

    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int n_pos_tile = max(0, max_k_block - min_k_block + 1);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = min_k_block + sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, max_k_block + 1);

    if (sp_start >= sp_end) {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
                part_m[ml_off] = -INFINITY;
                part_l[ml_off] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -INFINITY;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int my_k_start = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    for (int k0 = sp_start; k0 < sp_end; k0 += K_TILE) {
        const int d0 = lane << 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kt = wave + i * 4;
            const int kp = k0 + kt;
            uint2 ku = make_uint2(0u, 0u);
            uint2 vu = make_uint2(0u, 0u);
            if (kp < sp_end) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                ku = load_kv_vec4_h2<KV_FMT>(cache_k, slot, kv_h, d0, n_kv);
                vu = load_kv_vec4_h2<KV_FMT>(cache_v, slot, kv_h, d0, n_kv);
            }
            store_kv_tile_h2(s_k, s_vt, kt, d0, ku, vu);
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs && (k0 + K_TILE - 1) >= my_k_start) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane < sp_end) && (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -INFINITY;
                const float tile_m = dpp16_max(sc);
                if (tile_m > -INFINITY) {
                    if (tile_m > m_max[i]) {
                        const float alpha = (m_max[i] > -INFINITY) ? exp2f(m_max[i] - tile_m) : 0.0f;
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                        l_sum[i] *= alpha;
                        m_max[i] = tile_m;
                    }
                    const float p_val  = k_valid ? exp2f(sc - m_max[i]) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    l_sum[i] += tile_l;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                } else {
                    s_p[wave][h][l16] = static_cast<_Float16>(0.0f);
                }
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml_off = (static_cast<size_t>(row) * n_head + (h_base + h)) * sp_stride + sp;
            const bool has_mass = (l_sum[i] > 0.0f);
            if (l16 == 0) {
                part_m[ml_off] = has_mass ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml_off] = has_mass ? l_sum[i] : 0.0f;
            }
            float* out_r = part_o + ml_off * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = has_mass ? o_acc[dt][i] : 0.0f;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)sw_mask; (void)scale; (void)num_splits; (void)split_stride;
#endif
}

}  // namespace detail

// Dispatch Wave32 FP16 WMMA Split-KV GQA-16 Decode/Verify Attention (Stage 1, T = 1..16; #11277).
inline bool launch_flash_split_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits, hipStream_t stream,
    int split_stride = 0) {
    if (!q || !cache_k || !cache_v || !part_o || !part_m || !part_l || !d_pos) return false;
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        T < 1 || num_splits <= 0 || num_splits > 64 ||
        (split_stride > 0 && split_stride < num_splits)) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv), static_cast<unsigned>(num_splits));
    bool ok = false;
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_split_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        case 1:
            detail::k_hip_flash_split_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        case 2:
            detail::k_hip_flash_split_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        case 3:
            detail::k_hip_flash_split_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        case 4:
            detail::k_hip_flash_split_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        case 5:
            detail::k_hip_flash_split_gqa16_wmma<5><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, split_stride);
            ok = (hipGetLastError() == hipSuccess);
            break;
        default:
            return false;
    }
    if (ok) strata::glimmer::hip_wmma::dispatch_stats().wmma_split_kv.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream) {
    if (!q || !cache_k || !cache_v || !out || !d_pos) return false;
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    // Global layers on RDNA4 (#11625): 16-row tile cuts KV reads 4x while staying bit-identical.
    if (T >= 256 && sw_win == 0 && strata::glimmer::hip_wmma::device_is_rdna4()) {
        const dim3 grid16(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(n_kv));
        bool ok16 = false;
        switch (kv_fmt) {
            case 0:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<0><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                ok16 = (hipGetLastError() == hipSuccess);
                break;
            case 1:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<1><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                ok16 = (hipGetLastError() == hipSuccess);
                break;
            case 4:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<4><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                ok16 = (hipGetLastError() == hipSuccess);
                break;
            default:
                break;
        }
        if (ok16) {
            strata::glimmer::hip_wmma::dispatch_stats().wmma_q16_prefill.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_prefill_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_prefill_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_prefill_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_prefill_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_prefill_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 5:
            detail::k_hip_flash_prefill_gqa16_wmma<5><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

}  // namespace strata::glimmer::hip_fa
