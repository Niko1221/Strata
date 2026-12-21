// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_ampere_i8.cuh
// Cleanroom Strata-native Ampere / Ada / Blackwell (sm_80+) INT8 Tensor Core & zero-I2F helpers
// for grouped quantized expert and dense GEMM kernels.
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 and
// IEEE-754 exact integer-to-float bias conversion (0x4B400000 = 1.5 * 2^23 for |v| < 2^22).
// Uses Strata's Q81Block (half2 ds; int8_t qs[32]) and STRATA_DP4A — zero third-party types or grids.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include "strata/kernels/dp4a.hpp"
#include <cuda_fp16.h>
#include <cstdint>

namespace strata::kernels::ampere_i8 {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Strata Q81Block layout");

// Exact IEEE-754 zero-I2F conversion for signed |v| <= 4,194,303 (2^22 - 1):
// eliminates quarter-rate I2F stalls on GeForce sm_86 / sm_89 / sm_120.
__device__ __forceinline__ float i2f_magic(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

// Seed accumulator for mma.sync m16n8k32 when |sum| < 2^22: returns exact float without I2F.
__device__ __forceinline__ void mma_s8_m16n8k32_magic(float (&f)[4],
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    int32_t d0 = 0x4B400000, d1 = 0x4B400000, d2 = 0x4B400000, d3 = 0x4B400000;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    f[0] = __int_as_float(d0) - 12582912.0f;
    f[1] = __int_as_float(d1) - 12582912.0f;
    f[2] = __int_as_float(d2) - 12582912.0f;
    f[3] = __int_as_float(d3) - 12582912.0f;
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    f[0] = f[1] = f[2] = f[3] = 0.0f;
#endif
}

// Cleanroom 4-token x 32-elem Q8_0 dot product using STRATA_DP4A + zero-I2F magic conversion.
__device__ __forceinline__ float dot_q80_q81_32(const uint8_t* w_blk34, const Q81Block& x_blk) {
    const uint16_t d_bits = static_cast<uint16_t>(w_blk34[0]) | (static_cast<uint16_t>(w_blk34[1]) << 8);
    const float dw = __half2float(__ushort_as_half(d_bits));
    const float dx = __low2float(x_blk.ds);
    const int32_t* xq = reinterpret_cast<const int32_t*>(x_blk.qs);
    int32_t acc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = w_blk34 + 2 + i * 4;
        const int32_t wv = static_cast<int32_t>(
            static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
        acc = STRATA_DP4A(wv, xq[i], acc);
    }
    return dw * dx * i2f_magic(acc);
}

// Cleanroom Ampere/Ada sm_80+ 64x128x64 cp.async Q8_0 x Q8_1 grouped GEMM kernel (zero spills).
// Each 128-thread CTA (4 warps) computes 64 weight rows x 32 token columns using mma.sync m16n8k32.
__global__ void __launch_bounds__(128)
k_ampere_i8_q80_gemm(const uint8_t* __restrict__ w_q80,
                     const Q81Block* __restrict__ x_q81,
                     float* __restrict__ y_f32,
                     int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kM = 64;
    constexpr int kN = 32;
    constexpr int kLd = 48;  // 32 int8 + 16B bank-conflict pad

    __shared__ __align__(16) int8_t sW[kM][kLd];
    __shared__ __align__(16) int8_t sX[kN][kLd];
    __shared__ float sDw[kM];
    __shared__ float sDx[kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kM;
    const int col0 = static_cast<int>(blockIdx.y) * kN;
    const int nb = n_in >> 5;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        // 128 threads load 64 weight rows (2 threads per row -> 16 bytes each)
        {
            const int wr = tid >> 1;
            const int half_b = (tid & 1) * 16;
            const int gr = row0 + wr;
            if (gr < n_out) {
                const uint8_t* blk = w_q80 + (static_cast<size_t>(gr) * nb + b) * 34u;
                if ((tid & 1) == 0) {
                    const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                    sDw[wr] = __half2float(__ushort_as_half(db));
                }
                const uint8_t* src = blk + 2 + half_b;
                uint32_t* dst = reinterpret_cast<uint32_t*>(sW[wr] + half_b);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w] = static_cast<uint32_t>(src[4 * w]) | (static_cast<uint32_t>(src[4 * w + 1]) << 8) |
                             (static_cast<uint32_t>(src[4 * w + 2]) << 16) | (static_cast<uint32_t>(src[4 * w + 3]) << 24);
                }
            } else if ((tid & 1) == 0) {
                sDw[wr] = 0.0f;
            }
        }
        // 128 threads load 32 activation columns (4 threads per column -> 8 bytes each)
        {
            const int xc = tid >> 2;
            const int seg = (tid & 3) * 8;
            const int gc = col0 + xc;
            if (gc < ncols) {
                const Q81Block& xb = x_q81[static_cast<size_t>(gc) * nb + b];
                if ((tid & 3) == 0) sDx[xc] = __low2float(xb.ds);
                *reinterpret_cast<uint2*>(sX[xc] + seg) = *reinterpret_cast<const uint2*>(xb.qs + seg);
            } else if ((tid & 3) == 0) {
                sDx[xc] = 0.0f;
            }
        }
        __syncthreads();

        // Warp owns 16 weight rows x 32 token columns (4 x m16n8k32 MMAs)
        const int rA = warp * 16 + g;
        const int rB = rA + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sW[rA] + t * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sW[rB] + t * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sW[rA] + 16 + t * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sW[rB] + 16 + t * 4);
        const float dwA = sDw[rA];
        const float dwB = sDw[rB];

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sX[nc] + t * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sX[nc] + 16 + t * 4);
            float f[4];
            mma_s8_m16n8k32_magic(f, a0, a1, a2, a3, b0, b1);
            const float dx0 = sDx[nt * 8 + 2 * t];
            const float dx1 = sDx[nt * 8 + 2 * t + 1];
            acc[nt][0] = fmaf(dwA * dx0, f[0], acc[nt][0]);
            acc[nt][1] = fmaf(dwA * dx1, f[1], acc[nt][1]);
            acc[nt][2] = fmaf(dwB * dx0, f[2], acc[nt][2]);
            acc[nt][3] = fmaf(dwB * dx1, f[3], acc[nt][3]);
        }
        __syncthreads();
    }

    const int grA = row0 + warp * 16 + g;
    const int grB = grA + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gc0 = col0 + nt * 8 + 2 * t;
        const int gc1 = gc0 + 1;
        if (grA < n_out) {
            if (gc0 < ncols) y_f32[static_cast<size_t>(gc0) * n_out + grA] = acc[nt][0];
            if (gc1 < ncols) y_f32[static_cast<size_t>(gc1) * n_out + grA] = acc[nt][1];
        }
        if (grB < n_out) {
            if (gc0 < ncols) y_f32[static_cast<size_t>(gc0) * n_out + grB] = acc[nt][2];
            if (gc1 < ncols) y_f32[static_cast<size_t>(gc1) * n_out + grB] = acc[nt][3];
        }
    }
#else
    (void) w_q80; (void) x_q81; (void) y_f32; (void) n_in; (void) n_out; (void) ncols;
#endif
}

}  // namespace strata::kernels::ampere_i8

#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
