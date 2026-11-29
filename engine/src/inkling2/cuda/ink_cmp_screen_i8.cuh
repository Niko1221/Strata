// engine/src/inkling2/cuda/ink_cmp_screen_i8.cuh - opt-in sm_80 int8 vocabulary screen of DFlash 2 (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: int8 vocabulary screen of DFlash 2: C[r*vt+v] = sum_k W[v][k]*H[r][k], exact int32.
// Replaces cublasGemmEx(CUDA_R_8I), which reaches ~330 GB/s on a CMP 170HX (sm_80) at these shapes.
// One warp = 16 vocabulary rows, mma.m16n8k32.s8; K permuted the same way for A and B
// (each lane reads 16 contiguous bytes per row -> 64 contiguous bytes per row and per 64-wide K block).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ink::cmpscr {

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// KS warps share K for the same 16 rows; reduction in shared memory. CTA = 4 row groups x KS K slices.
template <int NTN, int KS, int UN>
__global__ void __launch_bounds__(32 * 4 * KS) k_screen_i8_ks(const int8_t* __restrict__ W, const int8_t* __restrict__ H, int32_t* __restrict__ C, int vt, int R, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    __shared__ int red[4][KS][NTN * 4][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rg = warp % 4, ks = warp / 4;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = (blockIdx.x * 4 + rg) * 16;
    const int rlo = min(row0 + g, vt - 1), rhi = min(row0 + g + 8, vt - 1);
    const int nkb = K / 64, kper = (nkb + KS - 1) / KS, kb0 = ks * kper, kb1 = min(nkb, kb0 + kper);
    const int8_t* wlo = W + (size_t)rlo * K + t * 16;
    const int8_t* whi = W + (size_t)rhi * K + t * 16;
    int acc[NTN][4] = {};
    if (row0 < vt) {
#pragma unroll UN
        for (int kb = kb0; kb < kb1; ++kb) {
            uint4 lo = ldg_stream(wlo + kb * 64), hi = ldg_stream(whi + kb * 64);
#pragma unroll
            for (int n = 0; n < NTN; ++n) {
                const int r = n * 8 + g;
                uint4 bb = r < R ? __ldg(reinterpret_cast<const uint4*>(H + (size_t)r * K + t * 16 + kb * 64)) : make_uint4(0, 0, 0, 0);
                mma_s8(acc[n], lo.x, hi.x, lo.y, hi.y, bb.x, bb.y);
                mma_s8(acc[n], lo.z, hi.z, lo.w, hi.w, bb.z, bb.w);
            }
        }
    }
    if (KS > 1) {
#pragma unroll
        for (int n = 0; n < NTN; ++n) for (int j = 0; j < 4; ++j) red[rg][ks][n * 4 + j][lane] = acc[n][j];
        __syncthreads();
        if (ks != 0) return;
#pragma unroll
        for (int n = 0; n < NTN; ++n) for (int j = 0; j < 4; ++j) { int s = 0; for (int q = 0; q < KS; ++q) s += red[rg][q][n * 4 + j][lane]; acc[n][j] = s; }
    }
    if (row0 >= vt) return;
    const int vlo = row0 + g, vhi = row0 + g + 8;
#pragma unroll
    for (int n = 0; n < NTN; ++n) {
        const int c0 = n * 8 + t * 2;
        if (c0 < R) { if (vlo < vt) C[(size_t)c0 * vt + vlo] = acc[n][0]; if (vhi < vt) C[(size_t)c0 * vt + vhi] = acc[n][2]; }
        if (c0 + 1 < R) { if (vlo < vt) C[(size_t)(c0 + 1) * vt + vlo] = acc[n][1]; if (vhi < vt) C[(size_t)(c0 + 1) * vt + vhi] = acc[n][3]; }
    }
#endif
}
}  // namespace strata::ink::cmpscr
