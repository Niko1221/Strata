#pragma once
// engine/src/glimmer/glimmer_pascal_sm61.cuh
// Clean-room MIT Pascal (sm_61 GTX 10-series / TITAN Xp / Tesla P40, and sm_60 Tesla P100)
// quantized decode, verify, and INT8 DP4A prefill kernels for Muse-Glimmer 1.5.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Architecture (v2 — tuned on live Tesla P40 sm_61 silicon):
//   - Q4_K (T=1): QFN zero-SMEM 4-row/warp (16 rows/CTA) DP4A register-tiled GEMV (zero __syncthreads,
//     0 spills); Q4_K T>=2 delegates cleanly to glimmer_dp4a_t16.cuh / glimmer_dp4a_pp.cuh.
//   - Q8_0, Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS (T=1..95, sliced in blocks of <=16 tokens):
//     16-row/CTA (8 lanes/row, 4 rows/warp) double-buffered int4-SMEM DP4A GEMV/verify/short-prefill:
//       * Only ONE __syncthreads() per 256-element super-block (ping-pong double-buffered SMEM).
//       * Bank-conflict-free LDS.128 (int4) activation reads reused 16x across 16 rows/CTA.
//       * SMEM codebook staging (1-8 KiB) + double-buffered x tile (<= 9.2 KiB) << 48 KiB Pascal limit.
//       * Exact zero-I2F 0x4B400000u magic-bias int32->float conversion.
//   - sm_61-only (hardware __dp4a, 47 TOPS on P40) per-row-scaled INT8 cublasGemmEx prefill for T >= 96
//     (strictly excluded on sm_60 P100 which uses native 21-TFLOPS FP16 instead).

#include "nc_iq_tables.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace strata::glimmer::pascal61 {

// Strict per-architecture separation: Pascal sm_61 (hardware __dp4a) != Pascal sm_60 (HFMA2) != Volta+.
inline bool is_pascal(int sm_major, int sm_minor) noexcept {
    (void)sm_minor;
    return sm_major == 6;
}

inline bool is_pascal_sm61(int sm_major, int sm_minor) noexcept {
    return sm_major == 6 && sm_minor >= 1;
}

inline bool is_pascal_sm60(int sm_major, int sm_minor) noexcept {
    return sm_major == 6 && sm_minor == 0;
}

inline bool pascal_dp4a_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_PASCAL_DP4A");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool pascal_i8_prefill_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_PASCAL_I8_PREFILL");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool supports_dp4a_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8:  // Q8_0
        case 12: // Q4_K (T=1 fast zero-SMEM; T>=2 handled by glimmer_dp4a_t16.cuh)
        case 14: // Q6_K
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 21: // IQ3_S
        case 22: // IQ2_S
            return true;
        default:
            return false;
    }
}

// Formats accelerated across T=1..95 (short prefill + verify + decode) via 16-row/CTA double-buffered DP4A.
inline bool supports_wide_dp4a_qtype(int qtype) noexcept {
    switch (qtype) {
        case 8:  // Q8_0
        case 14: // Q6_K
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
        case 21: // IQ3_S
        case 22: // IQ2_S
            return true;
        default:
            return false;
    }
}

namespace detail {

struct __align__(4) Q81BlockP61 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockP61) == 36, "Q81BlockP61 must be 36 bytes");

__device__ __forceinline__ int32_t dp4a_p61(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + int32_t(a0) * int32_t(b0) + int32_t(a1) * int32_t(b1) +
           int32_t(a2) * int32_t(b2) + int32_t(a3) * int32_t(b3);
#endif
}

__device__ __forceinline__ float i2f_magic_p61(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ float warp_sum_p61(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_sum_p61(float v) {
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off, 8);
    }
    return v;
}

__device__ __forceinline__ uint16_t ld_u16_ua(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_ua(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint32_t apply_sign4_p61(uint32_t g, uint32_t s4) {
    const uint32_t neg_mask = (((s4 & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return __vsub4(g ^ neg_mask, neg_mask);
}

__device__ __forceinline__ uint32_t bias32_bytes_p61(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (x & 0x1F1F1F1Fu) | (mk * 7u);
}

// Cooperative producer for ping-pong double-buffered int4 Q8_1 super-block (Tokens <= 16 -> <= 128 threads).
template <int Tokens>
__device__ __forceinline__ void stage_x_pingpong(
    const Q81BlockP61* __restrict__ x_q81, int k_sb, int nb, int T, int tid, int slot,
    int4 (&tile)[2][2][Tokens][8], float (&s_dx)[2][Tokens][8]) {
    if (tid < Tokens * 8) {
        const int t = tid >> 3;
        const int sb_p = tid & 7;
        if (t < T) {
            const Q81BlockP61& xb = x_q81[static_cast<size_t>(t) * nb + k_sb * 8 + sb_p];
            s_dx[slot][t][sb_p] = __low2float(__ldg(&xb.ds));
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
            tile[0][slot][t][sb_p] = make_int4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            tile[1][slot][t][sb_p] = make_int4(__ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7));
        } else {
            s_dx[slot][t][sb_p] = 0.0f;
            tile[0][slot][t][sb_p] = make_int4(0, 0, 0, 0);
            tile[1][slot][t][sb_p] = make_int4(0, 0, 0, 0);
        }
    }
}

// ---- 1. Q4_K Zero-SMEM Register-Tiled 4-row/warp (16 rows/CTA) DP4A Kernel (T=1..4) ----
// Direct port of QFN strata_pascal_dp4a.cuh: ZERO SMEM, ZERO __syncthreads(), 0 spills.
template <int NC>
__global__ void __launch_bounds__(128)
k_pascal_q4k_reg4x(const uint8_t* __restrict__ w_q4k,
                   const Q81BlockP61* __restrict__ x_q81,
                   float* __restrict__ y_f32,
                   int K, int N, int T) {
    constexpr int kR = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * kR;
    if (row0 >= N) return;

    const int nsb  = K >> 8;
    const int nb   = K >> 5;
    const int isb  = lane >> 2;  // 0..7
    const int seg  = lane & 3;   // 0..3
    const int pair = isb >> 1;   // 0..3
    const bool hi_nib = (isb & 1) != 0;

    float acc[kR][NC];
#pragma unroll
    for (int r = 0; r < kR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        const int xb_idx = sb * 8 + isb;
        int32_t x0[NC], x1[NC];
        float dx[NC], sx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < T) {
                const Q81BlockP61& xb = x_q81[static_cast<size_t>(c) * nb + xb_idx];
                const float2 ds = __half22float2(__ldg(&xb.ds));
                dx[c] = ds.x;
                sx[c] = ds.y;
                const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
                x0[c] = __ldg(xp + seg * 2);
                x1[c] = __ldg(xp + seg * 2 + 1);
            } else {
                dx[c] = 0.0f; sx[c] = 0.0f; x0[c] = 0; x1[c] = 0;
            }
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int gr = row0 + r;
            if (gr >= N) break;
            const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nsb + sb) * 144u;
            const float d    = __half2float(__ushort_as_half(ld_u16_ua(blk)));
            const float dmin = __half2float(__ushort_as_half(ld_u16_ua(blk + 2)));
            const uint8_t* sc = blk + 4;
            uint32_t sc_u, mn_u;
            if (isb < 4) {
                sc_u = __ldg(sc + isb) & 63u;
                mn_u = __ldg(sc + isb + 4) & 63u;
            } else {
                sc_u = (__ldg(sc + isb + 4) & 0xFu) | ((__ldg(sc + isb - 4) >> 6) << 4);
                mn_u = (__ldg(sc + isb + 4) >> 4)   | ((__ldg(sc + isb) >> 6) << 4);
            }
            const float eff_d = d * static_cast<float>(sc_u);
            const float eff_m = dmin * static_cast<float>(mn_u);
            const uint8_t* qp = blk + 16 + pair * 32 + seg * 8;
            const uint32_t raw0 = ld_u32_ua(qp);
            const uint32_t raw1 = ld_u32_ua(qp + 4);
            const int32_t q0 = static_cast<int32_t>(hi_nib ? ((raw0 >> 4) & 0x0F0F0F0Fu) : (raw0 & 0x0F0F0F0Fu));
            const int32_t q1 = static_cast<int32_t>(hi_nib ? ((raw1 >> 4) & 0x0F0F0F0Fu) : (raw1 & 0x0F0F0F0Fu));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int32_t dot = dp4a_p61(q0, x0[c], 0);
                dot = dp4a_p61(q1, x1[c], dot);
                acc[r][c] = fmaf(eff_d * dx[c], i2f_magic_p61(dot), acc[r][c]);
                if (seg == 0) acc[r][c] = fmaf(-eff_m, sx[c], acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const int gr = row0 + r;
        if (gr >= N) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = warp_sum_p61(acc[r][c]);
            if (lane == 0 && c < T) y_f32[static_cast<size_t>(c) * N + gr] = sum;
        }
    }
}

// ---- 2. Q8_0 (qtype 8, 34 B / 32 elems) 16-Row/CTA Double-Buffered int4-SMEM DP4A Kernel ----
template <int Tokens>
__global__ void __launch_bounds__(128)
k_pascal_q80_16r(const uint8_t* __restrict__ w_q80,
                 const Q81BlockP61* __restrict__ x_q81,
                 float* __restrict__ y_f32,
                 int K, int N, int T) {
    __shared__ int4  tile[2][2][Tokens][8];
    __shared__ float s_dx[2][Tokens][8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int sb   = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    const bool valid = (row < N);
    const int nb   = K >> 5;
    const int nsb  = nb >> 3;

    float sums[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) sums[t] = 0.0f;

#pragma unroll 1
    for (int k = 0; k < nsb; ++k) {
        const int slot = k & 1;
        stage_x_pingpong<Tokens>(x_q81, k, nb, T, tid, slot, tile, s_dx);

        float dw = 0.0f;
        int32_t wv[8] = {};
        if (valid) {
            const uint8_t* blk = w_q80 + (static_cast<size_t>(row) * nb + k * 8 + sb) * 34u;
            dw = __half2float(__ushort_as_half(ld_u16_ua(blk)));
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] = static_cast<int32_t>(ld_u32_ua(blk + 2 + i * 4));
        }
        __syncthreads();

        if (valid) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int4 lo = tile[0][slot][t][sb];
                const int4 hi = tile[1][slot][t][sb];
                int32_t dot = dp4a_p61(wv[0], lo.x, 0);
                dot = dp4a_p61(wv[1], lo.y, dot);
                dot = dp4a_p61(wv[2], lo.z, dot);
                dot = dp4a_p61(wv[3], lo.w, dot);
                dot = dp4a_p61(wv[4], hi.x, dot);
                dot = dp4a_p61(wv[5], hi.y, dot);
                dot = dp4a_p61(wv[6], hi.z, dot);
                dot = dp4a_p61(wv[7], hi.w, dot);
                sums[t] = fmaf(dw * s_dx[slot][t][sb], i2f_magic_p61(dot), sums[t]);
            }
        }
    }

    // Handle tail blocks when (nb & 7) != 0 (e.g. K = 1664 = 52*32).
    const int tail_b0 = nsb * 8;
    const int tail_nb = nb - tail_b0;
    if (tail_nb > 0 && valid && sb < tail_nb) {
        const int blk_idx = tail_b0 + sb;
        const uint8_t* blk = w_q80 + (static_cast<size_t>(row) * nb + blk_idx) * 34u;
        const float dw = __half2float(__ushort_as_half(ld_u16_ua(blk)));
        int32_t wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = static_cast<int32_t>(ld_u32_ua(blk + 2 + i * 4));
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t < T) {
                const Q81BlockP61& xb = x_q81[static_cast<size_t>(t) * nb + blk_idx];
                const float dx = __low2float(__ldg(&xb.ds));
                const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
                int32_t dot = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = dp4a_p61(wv[i], __ldg(xp + i), dot);
                sums[t] = fmaf(dw * dx, i2f_magic_p61(dot), sums[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float sum = subwarp8_sum_p61(sums[t]);
        if (sb == 0 && valid && t < T) y_f32[static_cast<size_t>(t) * N + row] = sum;
    }
}

// ---- 3. Q6_K (qtype 14, 210 B / 256 elems) 16-Row/CTA Double-Buffered int4-SMEM DP4A Kernel ----
template <int Tokens>
__global__ void __launch_bounds__(128)
k_pascal_q6k_16r(const uint8_t* __restrict__ w_q6k,
                 const Q81BlockP61* __restrict__ x_q81,
                 float* __restrict__ y_f32,
                 int K, int N, int T) {
    __shared__ int4  tile[2][2][Tokens][8];
    __shared__ float s_dx[2][Tokens][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int sb  = tid & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    const bool valid = (row < N);
    const int nsb = K >> 8;
    const int nb  = K >> 5;

    const int half_id   = sb >> 2;
    const int q_in_half = sb & 3;
    const int ql_rel    = half_id * 64 + ((q_in_half & 1) ? 32 : 0);
    const int ql_shift  = (q_in_half >= 2) ? 4 : 0;
    const int qh_rel    = 128 + half_id * 32;
    const int qh_shift  = q_in_half * 2;

    float sums[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) sums[t] = 0.0f;

#pragma unroll 1
    for (int k = 0; k < nsb; ++k) {
        const int slot = k & 1;
        stage_x_pingpong<Tokens>(x_q81, k, nb, T, tid, slot, tile, s_dx);

        float sc_lo = 0.0f, sc_hi = 0.0f;
        int32_t wv[8] = {};
        if (valid) {
            const uint8_t* blk = w_q6k + (static_cast<size_t>(row) * nsb + k) * 210u;
            const float d = __half2float(__ushort_as_half(ld_u16_ua(blk + 208)));
            sc_lo = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192 + sb * 2)));
            sc_hi = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + 192 + sb * 2 + 1)));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ql4 = (ld_u32_ua(blk + ql_rel + i * 4) >> ql_shift) & 0x0F0F0F0Fu;
                const uint32_t qh4 = ((ld_u32_ua(blk + qh_rel + i * 4) >> qh_shift) & 0x03030303u) << 4;
                wv[i] = static_cast<int32_t>(bias32_bytes_p61(ql4 | qh4));
            }
        }
        __syncthreads();

        if (valid) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int4 lo = tile[0][slot][t][sb];
                const int4 hi = tile[1][slot][t][sb];
                const float dx = s_dx[slot][t][sb];
                int32_t dot_lo = dp4a_p61(wv[0], lo.x, 0);
                dot_lo = dp4a_p61(wv[1], lo.y, dot_lo);
                dot_lo = dp4a_p61(wv[2], lo.z, dot_lo);
                dot_lo = dp4a_p61(wv[3], lo.w, dot_lo);
                int32_t dot_hi = dp4a_p61(wv[4], hi.x, 0);
                dot_hi = dp4a_p61(wv[5], hi.y, dot_hi);
                dot_hi = dp4a_p61(wv[6], hi.z, dot_hi);
                dot_hi = dp4a_p61(wv[7], hi.w, dot_hi);
                sums[t] = fmaf(sc_lo * dx, i2f_magic_p61(dot_lo),
                               fmaf(sc_hi * dx, i2f_magic_p61(dot_hi), sums[t]));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float sum = subwarp8_sum_p61(sums[t]);
        if (sb == 0 && valid && t < T) y_f32[static_cast<size_t>(t) * N + row] = sum;
    }
}

// ---- 4. IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS 16-Row/CTA Double-Buffered int4-SMEM DP4A Kernel ----
// Codebook staged once per CTA in SMEM (1-8 KiB) + double-buffered int4 x tile (<= 9.2 KiB) << 48 KiB.
enum IqKindP61 : int { kP61_IQ3S = 0, kP61_IQ3XXS = 1, kP61_IQ2S = 2, kP61_IQ2XS = 3 };

template <int KIND>
struct IqBookTraitsP61;

template <> struct IqBookTraitsP61<kP61_IQ3S>   { static constexpr int kBytes = 110; static constexpr int kU32 = 512;  static constexpr bool kTwoScale = false; };
template <> struct IqBookTraitsP61<kP61_IQ3XXS> { static constexpr int kBytes = 98;  static constexpr int kU32 = 256;  static constexpr bool kTwoScale = false; };
template <> struct IqBookTraitsP61<kP61_IQ2S>   { static constexpr int kBytes = 82;  static constexpr int kU32 = 2048; static constexpr bool kTwoScale = true;  };
template <> struct IqBookTraitsP61<kP61_IQ2XS>  { static constexpr int kBytes = 74;  static constexpr int kU32 = 1024; static constexpr bool kTwoScale = true;  };

template <int KIND, int Tokens>
__global__ void __launch_bounds__(128)
k_pascal_iq_16r(const uint8_t* __restrict__ w_iq,
                const Q81BlockP61* __restrict__ x_q81,
                float* __restrict__ y_f32,
                int K, int N, int T) {
    using Tr = IqBookTraitsP61<KIND>;
    __shared__ uint32_t s_grid[Tr::kU32];
    __shared__ int4     tile[2][2][Tokens][8];
    __shared__ float    s_dx[2][Tokens][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int sb  = tid & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);
    const bool valid = (row < N);
    const int nsb = K >> 8;
    const int nb  = K >> 5;

    // Stage codebook once per CTA (1-8 KiB).
    if constexpr (KIND == kP61_IQ3S) {
        const uint32_t* g = strata::nemochonk::iq::c_iq3s_grid;
        for (int i = tid; i < 512; i += 128) s_grid[i] = __ldg(g + i);
    } else if constexpr (KIND == kP61_IQ3XXS) {
        const uint32_t* g = strata::nemochonk::iq::c_iq3xxs_grid;
        for (int i = tid; i < 256; i += 128) s_grid[i] = __ldg(g + i);
    } else if constexpr (KIND == kP61_IQ2S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2s_grid);
        for (int i = tid; i < 2048; i += 128) s_grid[i] = __ldg(g + i);
    } else {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(strata::nemochonk::iq::c_iq2xs_grid);
        for (int i = tid; i < 1024; i += 128) s_grid[i] = __ldg(g + i);
    }
    __syncthreads();

    float sums[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) sums[t] = 0.0f;

#pragma unroll 1
    for (int k = 0; k < nsb; ++k) {
        const int slot = k & 1;
        stage_x_pingpong<Tokens>(x_q81, k, nb, T, tid, slot, tile, s_dx);

        float sc_lo = 0.0f, sc_hi = 0.0f;
        int32_t wv[8] = {};
        if (valid) {
            const uint8_t* blk = w_iq + (static_cast<size_t>(row) * nsb + k) * static_cast<size_t>(Tr::kBytes);
            const float d = __half2float(__ushort_as_half(ld_u16_ua(blk)));

            if constexpr (KIND == kP61_IQ3S) {
                const uint8_t sc_byte = __ldg(blk + 106 + (sb >> 1));
                const uint32_t sc_nib = (sb & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu);
                sc_lo = d * static_cast<float>(1u + 2u * sc_nib);
                const uint32_t qh_byte = __ldg(blk + 66 + sb);
                const uint32_t signs4  = ld_u32_ua(blk + 74 + sb * 4);
                const uint32_t qs0     = ld_u32_ua(blk + 2 + sb * 8);
                const uint32_t qs1     = ld_u32_ua(blk + 6 + sb * 8);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t idx0 = ((qs0 >> (i * 8)) & 0xFFu) | (((qh_byte >> i) & 1u) << 8);
                    const uint32_t idx1 = ((qs1 >> (i * 8)) & 0xFFu) | (((qh_byte >> (i + 4)) & 1u) << 8);
                    wv[i]     = static_cast<int32_t>(apply_sign4_p61(s_grid[idx0], (signs4 >> (i * 4)) & 0xFu));
                    wv[i + 4] = static_cast<int32_t>(apply_sign4_p61(s_grid[idx1], (signs4 >> ((i + 4) * 4)) & 0xFu));
                }
            } else if constexpr (KIND == kP61_IQ3XXS) {
                const uint32_t aux = ld_u32_ua(blk + 66 + sb * 4);
                sc_lo = d * (0.25f * static_cast<float>(2u * (aux >> 28) + 1u));
                const uint32_t qs0 = ld_u32_ua(blk + 2 + sb * 8);
                const uint32_t qs1 = ld_u32_ua(blk + 6 + sb * 8);
#pragma unroll
                for (int seg = 0; seg < 4; ++seg) {
                    const uint32_t ks = __ldg(strata::nemochonk::iq::c_ksigns_iq2xs + ((aux >> (7 * seg)) & 127u));
                    const uint32_t qpair = (seg < 2) ? (qs0 >> (seg * 16)) : (qs1 >> ((seg - 2) * 16));
                    wv[seg * 2 + 0] = static_cast<int32_t>(apply_sign4_p61(s_grid[qpair & 0xFFu], ks & 0xFu));
                    wv[seg * 2 + 1] = static_cast<int32_t>(apply_sign4_p61(s_grid[(qpair >> 8) & 0xFFu], ks >> 4));
                }
            } else if constexpr (KIND == kP61_IQ2S) {
                const uint8_t sc_byte = __ldg(blk + 74 + sb);
                sc_lo = d * (0.125f * static_cast<float>(2u * (sc_byte & 0xFu) + 1u));
                sc_hi = d * (0.125f * static_cast<float>(2u * (sc_byte >> 4) + 1u));
                const uint32_t qh_byte = __ldg(blk + 66 + sb);
                const uint32_t qs4     = ld_u32_ua(blk + 2 + sb * 4);
                const uint32_t sn4     = ld_u32_ua(blk + 34 + sb * 4);
#pragma unroll
                for (int seg = 0; seg < 4; ++seg) {
                    const uint32_t qidx = ((qs4 >> (seg * 8)) & 0xFFu) | (((qh_byte >> (seg * 2)) & 3u) << 8);
                    const uint32_t sn   = (sn4 >> (seg * 8)) & 0xFFu;
                    wv[seg * 2 + 0] = static_cast<int32_t>(apply_sign4_p61(s_grid[qidx * 2 + 0], sn & 0xFu));
                    wv[seg * 2 + 1] = static_cast<int32_t>(apply_sign4_p61(s_grid[qidx * 2 + 1], sn >> 4));
                }
            } else {  // kP61_IQ2XS
                const uint8_t sc_byte = __ldg(blk + 66 + sb);
                sc_lo = d * (0.125f * static_cast<float>(2u * (sc_byte & 0xFu) + 1u));
                sc_hi = d * (0.125f * static_cast<float>(2u * (sc_byte >> 4) + 1u));
#pragma unroll
                for (int seg = 0; seg < 4; ++seg) {
                    const uint16_t q16 = ld_u16_ua(blk + 2 + (sb * 4 + seg) * 2);
                    const uint32_t gidx = static_cast<uint32_t>(q16 & 511u);
                    const uint32_t ks = __ldg(strata::nemochonk::iq::c_ksigns_iq2xs + (q16 >> 9));
                    wv[seg * 2 + 0] = static_cast<int32_t>(apply_sign4_p61(s_grid[gidx * 2 + 0], ks & 0xFu));
                    wv[seg * 2 + 1] = static_cast<int32_t>(apply_sign4_p61(s_grid[gidx * 2 + 1], ks >> 4));
                }
            }
        }
        __syncthreads();

        if (valid) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int4 lo = tile[0][slot][t][sb];
                const int4 hi = tile[1][slot][t][sb];
                const float dx = s_dx[slot][t][sb];
                if constexpr (Tr::kTwoScale) {
                    int32_t dot_lo = dp4a_p61(wv[0], lo.x, 0);
                    dot_lo = dp4a_p61(wv[1], lo.y, dot_lo);
                    dot_lo = dp4a_p61(wv[2], lo.z, dot_lo);
                    dot_lo = dp4a_p61(wv[3], lo.w, dot_lo);
                    int32_t dot_hi = dp4a_p61(wv[4], hi.x, 0);
                    dot_hi = dp4a_p61(wv[5], hi.y, dot_hi);
                    dot_hi = dp4a_p61(wv[6], hi.z, dot_hi);
                    dot_hi = dp4a_p61(wv[7], hi.w, dot_hi);
                    sums[t] = fmaf(sc_lo * dx, i2f_magic_p61(dot_lo),
                                   fmaf(sc_hi * dx, i2f_magic_p61(dot_hi), sums[t]));
                } else {
                    int32_t dot = dp4a_p61(wv[0], lo.x, 0);
                    dot = dp4a_p61(wv[1], lo.y, dot);
                    dot = dp4a_p61(wv[2], lo.z, dot);
                    dot = dp4a_p61(wv[3], lo.w, dot);
                    dot = dp4a_p61(wv[4], hi.x, dot);
                    dot = dp4a_p61(wv[5], hi.y, dot);
                    dot = dp4a_p61(wv[6], hi.z, dot);
                    dot = dp4a_p61(wv[7], hi.w, dot);
                    sums[t] = fmaf(sc_lo * dx, i2f_magic_p61(dot), sums[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float sum = subwarp8_sum_p61(sums[t]);
        if (sb == 0 && valid && t < T) y_f32[static_cast<size_t>(t) * N + row] = sum;
    }
}

// ---- 5. Pascal sm_61 47-TOPS INT8 DP4A Prefill Helper Kernels ----

__global__ void __launch_bounds__(256)
k_p61_f32_to_i8_rowscale(const float* __restrict__ src, int8_t* __restrict__ dst,
                         float* __restrict__ row_scale, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* sr = src + static_cast<size_t>(r) * K;
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = __ldg(sr + c);
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    __shared__ float s_max[8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();
    const float gmax = s_max[0];
    const float scale = (gmax > 1e-30f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) row_scale[r] = scale;
    int8_t* dr = dst + static_cast<size_t>(r) * K;
    for (int c = tid; c < K; c += 256) {
        const float v = __ldg(sr + c);
        int q = isfinite(v) ? __float2int_rn(v * inv) : 0;
        q = max(-127, min(127, q));
        dr[c] = static_cast<int8_t>(q);
    }
}

__global__ void __launch_bounds__(256)
k_p61_f16_to_i8_rowscale(const __half* __restrict__ src, int8_t* __restrict__ dst,
                         float* __restrict__ row_scale, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __half* sr = src + static_cast<size_t>(r) * K;
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = __half2float(__ldg(sr + c));
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    __shared__ float s_max[8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();
    const float gmax = s_max[0];
    const float scale = (gmax > 1e-30f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) row_scale[r] = scale;
    int8_t* dr = dst + static_cast<size_t>(r) * K;
    for (int c = tid; c < K; c += 256) {
        const float v = __half2float(__ldg(sr + c));
        int q = isfinite(v) ? __float2int_rn(v * inv) : 0;
        q = max(-127, min(127, q));
        dr[c] = static_cast<int8_t>(q);
    }
}

__global__ void __launch_bounds__(256)
k_p61_i32_to_f32_scale_inplace(float* __restrict__ y,
                               const float* __restrict__ s_w,
                               const float* __restrict__ s_x,
                               float nvfp4_scale,
                               int tile_n, int T, int N, int row0) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = T * tile_n;
    if (idx >= total) return;
    const int tok = idx / tile_n;
    const int r   = idx - tok * tile_n;
    const size_t pos = static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r);
    const int32_t acc = reinterpret_cast<const int32_t*>(y)[pos];
    y[pos] = static_cast<float>(acc) * (__ldg(s_w + r) * __ldg(s_x + tok) * nvfp4_scale);
}

template <int Tokens>
inline void launch_16r_slice(int qtype, const uint8_t* w, const Q81BlockP61* x,
                             float* y, int K, int N, int T, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    switch (qtype) {
        case 8:  k_pascal_q80_16r<Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        case 14: k_pascal_q6k_16r<Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        case 21: k_pascal_iq_16r<kP61_IQ3S, Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        case 18: k_pascal_iq_16r<kP61_IQ3XXS, Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        case 22: k_pascal_iq_16r<kP61_IQ2S, Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        case 17: k_pascal_iq_16r<kP61_IQ2XS, Tokens><<<grid, 128, 0, s>>>(w, x, y, K, N, T); break;
        default: break;
    }
}

}  // namespace detail

// ---- Public Pascal Decode, Verify & Short-Prefill Launcher ----
// - Q4_K (qtype 12): T=1..4 zero-SMEM register-tiled (caller routes Q4_K T>=2 to glimmer_dp4a_t16.cuh).
// - Q8_0, Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS: T=1..95 via 16-row/CTA double-buffered int4-SMEM DP4A
//   (sliced in <=16-token strips for T=17..95 so short prefill avoids full-weight FP16 DRAM dequant!).
inline bool launch_pascal_dp4a_proj(int qtype, const void* w_ptr, const void* x_q8_1,
                                    float* y_f32, int K, int N, int T, cudaStream_t s) {
    if (!w_ptr || !x_q8_1 || !y_f32 || K <= 0 || N <= 0 || T < 1) return false;
    const auto* w = static_cast<const uint8_t*>(w_ptr);
    const auto* x = static_cast<const detail::Q81BlockP61*>(x_q8_1);

    if (qtype == 12) {
        if ((K & 255) != 0 || T > 16) return false;
        const unsigned grid = static_cast<unsigned>((N + 15) / 16);
        const int nb = K >> 5;
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int tc = std::min(4, T - t0);
            const auto* xt = x + static_cast<size_t>(t0) * nb;
            float* yt = y_f32 + static_cast<size_t>(t0) * N;
            if (tc == 1)      detail::k_pascal_q4k_reg4x<1><<<grid, 128, 0, s>>>(w, xt, yt, K, N, 1);
            else if (tc == 2) detail::k_pascal_q4k_reg4x<2><<<grid, 128, 0, s>>>(w, xt, yt, K, N, 2);
            else if (tc == 3) detail::k_pascal_q4k_reg4x<3><<<grid, 128, 0, s>>>(w, xt, yt, K, N, 3);
            else              detail::k_pascal_q4k_reg4x<4><<<grid, 128, 0, s>>>(w, xt, yt, K, N, 4);
        }
        return true;
    }

    if (!supports_wide_dp4a_qtype(qtype) || T > 96) return false;
    if (qtype == 8) {
        if ((K & 31) != 0) return false;
    } else {
        if ((K & 255) != 0) return false;
    }

    const int nb = K >> 5;
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        const auto* xt = x + static_cast<size_t>(t0) * nb;
        float* yt = y_f32 + static_cast<size_t>(t0) * N;
        if (tc == 1)      detail::launch_16r_slice<1>(qtype, w, xt, yt, K, N, 1, s);
        else if (tc == 2) detail::launch_16r_slice<2>(qtype, w, xt, yt, K, N, 2, s);
        else if (tc <= 4) detail::launch_16r_slice<4>(qtype, w, xt, yt, K, N, tc, s);
        else if (tc <= 8) detail::launch_16r_slice<8>(qtype, w, xt, yt, K, N, tc, s);
        else              detail::launch_16r_slice<16>(qtype, w, xt, yt, K, N, tc, s);
    }
    return true;
}

// ---- Public Pascal sm_61 47-TOPS INT8 DP4A Prefill (T >= 96, all quantized formats) ----
// Uses tile_deq_buf split into [panel_f16 | panel_i8] and lt_ws for [s_x(T) | s_w(tile_n)].
inline bool run_pascal_sm61_i8_prefill(
    cublasHandle_t cublas, int qtype, const void* w_ptr, float nvfp4_scale,
    const float* x_f32, int8_t* x_i8, bool& x_i8_ready,
    float* y_f32, int T, int N, int K,
    uint8_t* tile_deq_buf, size_t tile_deq_pool_bytes,
    void* scale_ws, size_t scale_ws_bytes,
    cudaStream_t stream) {
    if (!cublas || !w_ptr || !x_f32 || !x_i8 || !y_f32 || !tile_deq_buf || !scale_ws) return false;
    if (T < 17 || T > 16384 || (K & 3) != 0 || (N & 3) != 0) return false;
    if (scale_ws_bytes < (16384u + 32768u) * sizeof(float)) return false;

    auto* s_x = reinterpret_cast<float*>(scale_ws);
    auto* s_w = s_x + 16384;
    if (!x_i8_ready) {
        detail::k_p61_f32_to_i8_rowscale<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            x_f32, x_i8, s_x, T, K);
        if (cudaGetLastError() != cudaSuccess) return false;
        x_i8_ready = true;
    }

    const size_t f16_cap_bytes = ((tile_deq_pool_bytes * 2u) / 3u) & ~static_cast<size_t>(255u);
    const size_t i8_cap_bytes  = (tile_deq_pool_bytes - f16_cap_bytes) & ~static_cast<size_t>(255u);
    int max_tile_rows = static_cast<int>(std::min<size_t>(
        (f16_cap_bytes / sizeof(__half)) / static_cast<size_t>(K),
        i8_cap_bytes / static_cast<size_t>(K)));
    if (max_tile_rows >= 64) max_tile_rows &= ~63;
    else if (max_tile_rows >= 16) max_tile_rows &= ~15;
    max_tile_rows = std::min(max_tile_rows, 32768);
    if (max_tile_rows < 16) return false;

    auto* panel_f16 = reinterpret_cast<__half*>(tile_deq_buf);
    auto* panel_i8  = reinterpret_cast<int8_t*>(tile_deq_buf + f16_cap_bytes);
    const int32_t alpha_i32 = 1;
    const int32_t beta_i32  = 0;

    for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
        const int tile_n = std::min(max_tile_rows, N - row0);
        if (!strata::glimmer::glimmer_dequant_tile_fp16(qtype, w_ptr, panel_f16, row0, tile_n, K, stream)) {
            return false;
        }
        detail::k_p61_f16_to_i8_rowscale<<<static_cast<unsigned>(tile_n), 256, 0, stream>>>(
            panel_f16, panel_i8, s_w, tile_n, K);
        if (cudaGetLastError() != cudaSuccess) return false;

        const cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tile_n, T, K, &alpha_i32,
            panel_i8, CUDA_R_8I, K,
            x_i8, CUDA_R_8I, K,
            &beta_i32, reinterpret_cast<int32_t*>(y_f32 + row0), CUDA_R_32I, N,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return false;

        const int total = T * tile_n;
        detail::k_p61_i32_to_f32_scale_inplace<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            y_f32, s_w, s_x, nvfp4_scale, tile_n, T, N, row0);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

}  // namespace strata::glimmer::pascal61
