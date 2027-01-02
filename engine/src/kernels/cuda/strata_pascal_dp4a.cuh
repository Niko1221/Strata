// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_pascal_dp4a.cuh
// Cleanroom Strata-native Pascal (sm_60 / sm_61) 4x DP4A register-tiled quantized decode & prefill kernels.
//
// Targets Tesla P40 / GTX 1080 Ti (sm_61 hardware __dp4a) and Tesla P100 (sm_60 software vmad via STRATA_DP4A):
//   - Uses Strata's Q81Block (half2 ds; int8_t qs[32]), STRATA_DP4A, and exact zero-I2F 0x4B400000 bias conversion.
//   - 4-row x 4-column register tiling amortizes activation loads across 4 output rows per warp and weight loads
//     across up to 4 verify/prefill token columns simultaneously, with zero local arrays and zero register spills.
//   - 100% cleanroom: zero third-party types, zero copied codebook arrays.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include "strata/kernels/dp4a.hpp"
#include <cuda_fp16.h>
#include <cstdint>

namespace strata::kernels::pascal_dp4a {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Strata Q81Block layout");

__device__ __forceinline__ float i2f_magic(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ float warp_sum_p(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// 4-row x NC-column DP4A Q8_0 kernel (1 warp = 4 output rows, 4 warps = 16 rows/CTA).
// Each lane handles 1 of 32 blocks per step (or strided across nb blocks), 8 DP4A ops per block.
template <int NC>
__global__ void __launch_bounds__(128)
k_pascal_q80_dp4a_4x(const uint8_t* __restrict__ w_q80,
                     const Q81Block* __restrict__ x_q81,
                     float* __restrict__ y_f32,
                     int n_in, int n_out) {
    constexpr int kR = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * kR;
    if (row0 >= n_out) return;
    const int nb = n_in >> 5;

    float acc[kR][NC];
#pragma unroll
    for (int r = 0; r < kR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        int32_t xq[NC][8];
        float dx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block& xb = x_q81[static_cast<size_t>(c) * nb + b];
            dx[c] = __low2float(xb.ds);
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
#pragma unroll
            for (int i = 0; i < 8; ++i) xq[c][i] = xp[i];
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int gr = row0 + r;
            if (gr >= n_out) break;
            const uint8_t* blk = w_q80 + (static_cast<size_t>(gr) * nb + b) * 34u;
            const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float dw = __half2float(__ushort_as_half(db));
            int32_t wv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] = static_cast<int32_t>(ld_u32_unaligned(blk + 2 + i * 4));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int32_t s = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = STRATA_DP4A(wv[i], xq[c][i], s);
                acc[r][c] = fmaf(dw * dx[c], i2f_magic(s), acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const int gr = row0 + r;
        if (gr >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = warp_sum_p(acc[r][c]);
            if (lane == 0) y_f32[static_cast<size_t>(c) * n_out + gr] = sum;
        }
    }
}

// 4-row x NC-column DP4A Q4_K kernel for Pascal (sm_60 / sm_61):
// Each 256-element Q4_K superblock = 144 B ({half2 dm, uint8 scales[12], uint8 qs[128]}).
// 32 lanes cooperate across each superblock: sub-block sb = lane >> 2 (0..7), q4 = lane & 3 (8 elems/lane).
template <int NC>
__global__ void __launch_bounds__(128)
k_pascal_q4k_dp4a_4x(const uint8_t* __restrict__ w_q4k,
                     const Q81Block* __restrict__ x_q81,
                     float* __restrict__ y_f32,
                     int n_in, int n_out) {
    constexpr int kR = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * kR;
    if (row0 >= n_out) return;
    const int nsb = n_in >> 8;
    const int nb = n_in >> 5;
    const int isb = lane >> 2;   // 0..7 (32-elem sub-block within 256-elem superblock)
    const int seg = lane & 3;    // 0..3 (8-elem segment within 32-elem sub-block)
    const int pair = isb >> 1;   // 0..3 (64-elem nibble pair in qs)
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
            const Q81Block& xb = x_q81[static_cast<size_t>(c) * nb + xb_idx];
            const float2 ds = __half22float2(xb.ds);
            dx[c] = ds.x;
            sx[c] = ds.y;
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
            x0[c] = xp[seg * 2 + 0];
            x1[c] = xp[seg * 2 + 1];
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int gr = row0 + r;
            if (gr >= n_out) break;
            const uint8_t* blk = w_q4k + (static_cast<size_t>(gr) * nsb + sb) * 144u;
            const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const uint16_t m_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const float d = __half2float(__ushort_as_half(d_bits));
            const float dmin = __half2float(__ushort_as_half(m_bits));
            const uint8_t* sc = blk + 4;
            uint32_t sc_u, mn_u;
            if (isb < 4) {
                sc_u = sc[isb] & 63u;
                mn_u = sc[isb + 4] & 63u;
            } else {
                sc_u = (sc[isb + 4] & 0xFu) | ((sc[isb - 4] >> 6) << 4);
                mn_u = (sc[isb + 4] >> 4) | ((sc[isb] >> 6) << 4);
            }
            const float eff_d = d * static_cast<float>(sc_u);
            const float eff_m = dmin * static_cast<float>(mn_u);
            const uint8_t* qp = blk + 16 + pair * 32 + seg * 8;
            const uint32_t raw0 = ld_u32_unaligned(qp);
            const uint32_t raw1 = ld_u32_unaligned(qp + 4);
            const int32_t q0 = static_cast<int32_t>(hi_nib ? ((raw0 >> 4) & 0x0F0F0F0Fu) : (raw0 & 0x0F0F0F0Fu));
            const int32_t q1 = static_cast<int32_t>(hi_nib ? ((raw1 >> 4) & 0x0F0F0F0Fu) : (raw1 & 0x0F0F0F0Fu));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int32_t dot = STRATA_DP4A(q0, x0[c], 0);
                dot = STRATA_DP4A(q1, x1[c], dot);
                acc[r][c] = fmaf(eff_d * dx[c], i2f_magic(dot), acc[r][c]);
                if (seg == 0) acc[r][c] = fmaf(-eff_m, sx[c], acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const int gr = row0 + r;
        if (gr >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = warp_sum_p(acc[r][c]);
            if (lane == 0) y_f32[static_cast<size_t>(c) * n_out + gr] = sum;
        }
    }
}

inline bool pascal_dp4a_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PASCAL_DP4A");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return env != 0;
}

inline bool launch_pascal_q80(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, cudaStream_t s) {
    if (!pascal_dp4a_enabled() || ncols < 1 || ncols > 4 || (n_in & 31) != 0 || n_out <= 0) return false;
    const unsigned grid = static_cast<unsigned>((n_out + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (ncols) {
        case 1: k_pascal_q80_dp4a_4x<1><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 2: k_pascal_q80_dp4a_4x<2><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 3: k_pascal_q80_dp4a_4x<3><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 4: k_pascal_q80_dp4a_4x<4><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        default: return false;
    }
}

inline bool launch_pascal_q4k(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, cudaStream_t s) {
    if (!pascal_dp4a_enabled() || ncols < 1 || ncols > 4 || (n_in & 255) != 0 || n_out <= 0) return false;
    const unsigned grid = static_cast<unsigned>((n_out + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (ncols) {
        case 1: k_pascal_q4k_dp4a_4x<1><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 2: k_pascal_q4k_dp4a_4x<2><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 3: k_pascal_q4k_dp4a_4x<3><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 4: k_pascal_q4k_dp4a_4x<4><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        default: return false;
    }
}

}  // namespace strata::kernels::pascal_dp4a

#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
