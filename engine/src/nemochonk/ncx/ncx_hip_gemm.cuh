// ncx_hip_gemm.cuh - Cleanroom AMD HIP prefill GEMM for S8_K and S4_K trunk matrices (ncx/hip-multiarch).
// Included by ncx_kernels.cu after ncx_qsub_trunk.cuh (inside namespace ncx).
//
// Architectures:
//   * RDNA4 (gfx1200/1201): Native Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12),
//     128x128x64 (kLdsStride=72, kGrpM=8 L2 swizzle, __builtin_amdgcn_s_setprio(1/0)), plus 64x64x64 & 16x64x64 tiles.
//   * RDNA3 / RDNA3.5 (gfx1100/1101/1102/1150/1151): Native Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32),
//     128x128x64 (kLdsStride=80 zero bank conflicts on ds_read_b128, kGrpM=8 L2 swizzle), plus 64x64x64 & 16x64x64 tiles.
//   * RDNA2 (gfx1030/1031/1032): Zero-spill double-buffered LDS 64x64x32 GEMM using __builtin_amdgcn_fdot2 (v_dot2_f32_f16),
//     4x4 FP32 register tile per thread (16 accumulators, #pragma unroll 1/2).
//
// Supports both S8_K (int8 + per-64 float scale) and S4_K (packed 4-bit nibbles + fp16 D + u8x4 sub-scales) directly
// without expanding weights to BF16 scratch, and fuses optional clamped relu^2 + FWHT128 into the activation prep.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HIP_HAVE_I8_WMMA 1
#endif

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
#define NCX_HIP_HAVE_FDOT2 1
#endif

namespace hipgemm {

using v2i32 = int32_t __attribute__((ext_vector_type(2)));
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));
using v2f16 = _Float16 __attribute__((ext_vector_type(2)));

// ------------------------------------------------------------------------------------------------
// Activation prep for INT8 WMMA: BF16 [M, K] -> optional relu^2 -> optional FWHT128 -> symmetric int8 [M, K] + float scale [M, K/128]
// 1 warp (32 threads) per 128-element chunk -> zero shared memory, zero block barriers.
// ------------------------------------------------------------------------------------------------
template <bool ACT>
__global__ void __launch_bounds__(32) k_hip_xq_i8(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale,
    int8_t* __restrict__ ah, float* __restrict__ asc) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, sc, wh, wl);
    *reinterpret_cast<uint32_t*>(ah + (size_t)m * K + ch * 128 + lane * 4) = wh;
    if (lane == 0) asc[(size_t)m * (K >> 7) + ch] = sc;
}

// Activation prep for RDNA2 fdot2: BF16 [M, K] -> optional relu^2 -> optional FWHT128 -> _Float16 [M, K]
template <bool ACT>
__global__ void __launch_bounds__(32) k_hip_xh_f16(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale,
    _Float16* __restrict__ xh) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    _Float16* dst = xh + (size_t)m * K + ch * 128 + lane * 4;
    dst[0] = (_Float16)v[0];
    dst[1] = (_Float16)v[1];
    dst[2] = (_Float16)v[2];
    dst[3] = (_Float16)v[3];
}

// ------------------------------------------------------------------------------------------------
// Tile prefetch / store helpers for 128x64 and 64x64 int8 tiles (S8_K direct or S4_K nibble unpack)
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void prefetch_a_128(
    uint4& v0, uint4& v1, const int8_t* __restrict__ src, int m0, int M, int k0, int K, int tid) {
    const int c0 = tid, c1 = 256 + tid;
    const int r0 = c0 >> 2, lk0 = (c0 & 3) * 16;
    const int r1 = c1 >> 2, lk1 = (c1 & 3) * 16;
    v0 = (m0 + r0 < M) ? *reinterpret_cast<const uint4*>(src + (size_t)(m0 + r0) * K + k0 + lk0) : make_uint4(0, 0, 0, 0);
    v1 = (m0 + r1 < M) ? *reinterpret_cast<const uint4*>(src + (size_t)(m0 + r1) * K + k0 + lk1) : make_uint4(0, 0, 0, 0);
}

template <int Stride>
__device__ __forceinline__ void store_tile_128(int8_t (&dst)[128][Stride], uint4 v0, uint4 v1, int tid) {
    const int c0 = tid, c1 = 256 + tid;
    *reinterpret_cast<uint4*>(&dst[c0 >> 2][(c0 & 3) * 16]) = v0;
    *reinterpret_cast<uint4*>(&dst[c1 >> 2][(c1 & 3) * 16]) = v1;
}

template <int CODE>
__device__ __forceinline__ void prefetch_w_128(
    uint4& v0, uint4& v1, const void* __restrict__ w_raw, int n0, int N, int k0, int K, int tid) {
    if constexpr (CODE == DC_S8) {
        const auto* q = static_cast<const int8_t*>(w_raw);
        const int c0 = tid, c1 = 256 + tid;
        const int r0 = c0 >> 2, lk0 = (c0 & 3) * 16;
        const int r1 = c1 >> 2, lk1 = (c1 & 3) * 16;
        v0 = (n0 + r0 < N) ? *reinterpret_cast<const uint4*>(q + (size_t)(n0 + r0) * K + k0 + lk0) : make_uint4(0, 0, 0, 0);
        v1 = (n0 + r1 < N) ? *reinterpret_cast<const uint4*>(q + (size_t)(n0 + r1) * K + k0 + lk1) : make_uint4(0, 0, 0, 0);
    } else {  // DC_S4: 256 threads load 128 rows x 32 packed bytes = 1 uint4 per thread (row = tid >> 1, half = tid & 1)
        const auto* q4 = static_cast<const uint8_t*>(w_raw);
        const int r = tid >> 1, h = tid & 1;
        v0 = (n0 + r < N) ? *reinterpret_cast<const uint4*>(q4 + (size_t)(n0 + r) * (K >> 1) + (k0 >> 1) + h * 16) : make_uint4(0, 0, 0, 0);
        v1 = make_uint4(0, 0, 0, 0);
    }
}

template <int CODE, int Stride>
__device__ __forceinline__ void store_w_128(int8_t (&dst)[128][Stride], uint4 v0, uint4 v1, int tid) {
    if constexpr (CODE == DC_S8) {
        store_tile_128<Stride>(dst, v0, v1, tid);
    } else {
        const int r = tid >> 1, h = tid & 1;
        const uint4 u0 = make_uint4((uint32_t)qsub::s4_unpack4_lo(v0.x), (uint32_t)qsub::s4_unpack4_hi(v0.x),
                                    (uint32_t)qsub::s4_unpack4_lo(v0.y), (uint32_t)qsub::s4_unpack4_hi(v0.y));
        const uint4 u1 = make_uint4((uint32_t)qsub::s4_unpack4_lo(v0.z), (uint32_t)qsub::s4_unpack4_hi(v0.z),
                                    (uint32_t)qsub::s4_unpack4_lo(v0.w), (uint32_t)qsub::s4_unpack4_hi(v0.w));
        *reinterpret_cast<uint4*>(&dst[r][h * 32 + 0]) = u0;
        *reinterpret_cast<uint4*>(&dst[r][h * 32 + 16]) = u1;
    }
}

template <int CODE>
__device__ __forceinline__ float load_w_scale(
    const float* __restrict__ sc, const uint16_t* __restrict__ sd, const uint32_t* __restrict__ su,
    int row, int N, int kb, int K) {
    if (row >= N) return 0.f;
    if constexpr (CODE == DC_S8) {
        return sc[(size_t)row * (K >> 6) + kb];
    } else {
        const size_t sbi = (size_t)row * (K >> 8) + (kb >> 2);
        return qsub::sk_half_eff(sd[sbi], su[sbi], kb & 3);
    }
}

// ------------------------------------------------------------------------------------------------
// 1. Native Wave32 INT8 WMMA 128x128x64 GEMM (RDNA4 gfx120x & RDNA3/3.5 gfx11xx)
//    256 threads = 8 warps (4x2), each warp computes 32x64 (2x4 WMMA).
//    Exact per-64 weight scale rescaling after every BK=64 tile (4 WMMA k-steps of 16).
// ------------------------------------------------------------------------------------------------
template <int CODE, typename OutT>
__global__ void __launch_bounds__(256) k_gemm_i8_wmma_128(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ a, const float* __restrict__ a_sc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_HIP_HAVE_I8_WMMA)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..3 (32 rows of M per warp)
    const int wn = warp & 1;   // 0..1 (64 cols of N per warp)

    // L2-friendly swizzle: kGrpM = 8 M-tiles grouped before advancing N
    constexpr int kGrpM = 8;
    const int n_grid = (int)gridDim.x;
    const int m_grid = (int)gridDim.y;
    const int lin = (int)blockIdx.y * n_grid + (int)blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin % grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * 128;
    const int n0 = (in_grp / m_in_grp) * 128;

#if defined(__GFX11__)
    constexpr int kLdsStride = 80;  // 20 LDS banks: zero bank conflicts on ds_read_b128 (v4i32), 20 KiB total
#else
    constexpr int kLdsStride = 72;  // gfx12: ds_read_b64 (v2i32), 18 KiB total
#endif
    alignas(16) __shared__ int8_t sa[128][kLdsStride];
    alignas(16) __shared__ int8_t sw[128][kLdsStride];
    __shared__ float s_asc[128];
    __shared__ float s_wsc[128];

    float facc[2][4][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][nj][i] = 0.f;

    const int l_row = lane & 15;
#if defined(__GFX12__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int ldsx = K >> 7;

    uint4 pa0, pa1, pw0, pw1;
    prefetch_a_128(pa0, pa1, a, m0, M, 0, K, tid);
    prefetch_w_128<CODE>(pw0, pw1, w_raw, n0, N, 0, K, tid);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = k0 >> 6;
        store_tile_128<kLdsStride>(sa, pa0, pa1, tid);
        store_w_128<CODE, kLdsStride>(sw, pw0, pw1, tid);
        if (tid < 128) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (kb >> 1)] : 0.f;
        } else {
            const int gn = n0 + (tid - 128);
            s_wsc[tid - 128] = load_w_scale<CODE>(w_sc, w_sd, w_su, gn, N, kb, K);
        }
        __syncthreads();

        const int knext = k0 + 64;
        if (knext < K) {
            prefetch_a_128(pa0, pa1, a, m0, M, knext, K, tid);
            prefetch_w_128<CODE>(pw0, pw1, w_raw, n0, N, knext, K, tid);
        }

        v8i32 itile[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) itile[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__GFX12__)
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 16 + l_row][ks + l_hk]);
            const v2i32 b2 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 32 + l_row][ks + l_hk]);
            const v2i32 b3 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 48 + l_row][ks + l_hk]);

            __builtin_amdgcn_s_setprio(1);
            itile[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, itile[0][0], false);
            itile[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, itile[0][1], false);
            itile[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b2, itile[0][2], false);
            itile[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b3, itile[0][3], false);
            itile[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, itile[1][0], false);
            itile[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, itile[1][1], false);
            itile[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b2, itile[1][2], false);
            itile[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b3, itile[1][3], false);
            __builtin_amdgcn_s_setprio(0);
        }
#else
        #pragma unroll 2
        for (int ks = 0; ks < 64; ks += 16) {
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
            const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 0  + l_row][ks]);
            const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 16 + l_row][ks]);
            const v4i32 b2 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 32 + l_row][ks]);
            const v4i32 b3 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 48 + l_row][ks]);

            itile[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, itile[0][0], false);
            itile[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, itile[0][1], false);
            itile[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b2, itile[0][2], false);
            itile[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b3, itile[0][3], false);
            itile[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, itile[1][0], false);
            itile[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, itile[1][1], false);
            itile[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b2, itile[1][2], false);
            itile[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b3, itile[1][3], false);
        }
#endif

        float ws[4];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) ws[nj] = s_wsc[wn * 64 + nj * 16 + l_row];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
                const int tm = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                const int tm = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                const float as = s_asc[tm];
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    facc[mi][nj][i] = fmaf((float)itile[mi][nj][i], as * ws[nj], facc[mi][nj][i]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
            const int t = m0 + wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
            const int t = m0 + wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
            if (t >= M) continue;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int r = n0 + wn * 64 + nj * 16 + l_row;
                if (r < N) y[(size_t)t * N + r] = cvt_out<OutT>(facc[mi][nj][i]);
            }
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 2. Native Wave32 INT8 WMMA 64x64x64 GEMM (medium M: 17..127 or small grids)
//    128 threads = 4 warps (2x2), each warp computes 32x32 (2x2 WMMA).
// ------------------------------------------------------------------------------------------------
template <int CODE, typename OutT>
__global__ void __launch_bounds__(128) k_gemm_i8_wmma_64(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ a, const float* __restrict__ a_sc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_HIP_HAVE_I8_WMMA)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..1 (32 rows of M)
    const int wn = warp & 1;   // 0..1 (32 cols of N)

    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;

#if defined(__GFX11__)
    constexpr int kLdsStride = 80;
#else
    constexpr int kLdsStride = 72;
#endif
    alignas(16) __shared__ int8_t sa[64][kLdsStride];
    alignas(16) __shared__ int8_t sw[64][kLdsStride];
    __shared__ float s_asc[64];
    __shared__ float s_wsc[64];

    float facc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][nj][i] = 0.f;

    const int l_row = lane & 15;
#if defined(__GFX12__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int ldsx = K >> 7;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = k0 >> 6;
        // 128 threads load 64x64 bytes of A = 2 x uint4 per thread
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ch = p * 128 + tid;
            const int lr = ch >> 2, lk = (ch & 3) * 16;
            const int gm = m0 + lr;
            *reinterpret_cast<uint4*>(&sa[lr][lk]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(a + (size_t)gm * K + k0 + lk)
                : make_uint4(0, 0, 0, 0);
        }
        if constexpr (CODE == DC_S8) {
            const auto* q = static_cast<const int8_t*>(w_raw);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ch = p * 128 + tid;
                const int lr = ch >> 2, lk = (ch & 3) * 16;
                const int gn = n0 + lr;
                *reinterpret_cast<uint4*>(&sw[lr][lk]) = (gn < N)
                    ? *reinterpret_cast<const uint4*>(q + (size_t)gn * K + k0 + lk)
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            const auto* q4 = static_cast<const uint8_t*>(w_raw);
            const int r = tid >> 1, h = tid & 1;
            const int gn = n0 + r;
            const uint4 v = (gn < N) ? *reinterpret_cast<const uint4*>(q4 + (size_t)gn * (K >> 1) + (k0 >> 1) + h * 16) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sw[r][h * 32 + 0]) = make_uint4(
                (uint32_t)qsub::s4_unpack4_lo(v.x), (uint32_t)qsub::s4_unpack4_hi(v.x),
                (uint32_t)qsub::s4_unpack4_lo(v.y), (uint32_t)qsub::s4_unpack4_hi(v.y));
            *reinterpret_cast<uint4*>(&sw[r][h * 32 + 16]) = make_uint4(
                (uint32_t)qsub::s4_unpack4_lo(v.z), (uint32_t)qsub::s4_unpack4_hi(v.z),
                (uint32_t)qsub::s4_unpack4_lo(v.w), (uint32_t)qsub::s4_unpack4_hi(v.w));
        }
        if (tid < 64) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (kb >> 1)] : 0.f;
        } else {
            const int gn = n0 + (tid - 64);
            s_wsc[tid - 64] = load_w_scale<CODE>(w_sc, w_sd, w_su, gn, N, kb, K);
        }
        __syncthreads();

        v8i32 itile[2][2] = {
            {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}},
            {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}}
        };
#if defined(__GFX12__)
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
            __builtin_amdgcn_s_setprio(1);
            itile[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, itile[0][0], false);
            itile[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, itile[0][1], false);
            itile[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, itile[1][0], false);
            itile[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, itile[1][1], false);
            __builtin_amdgcn_s_setprio(0);
        }
#else
        #pragma unroll 2
        for (int ks = 0; ks < 64; ks += 16) {
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
            const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 0  + l_row][ks]);
            const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 16 + l_row][ks]);
            itile[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, itile[0][0], false);
            itile[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, itile[0][1], false);
            itile[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, itile[1][0], false);
            itile[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, itile[1][1], false);
        }
#endif
        const float ws0 = s_wsc[wn * 32 + 0  + l_row];
        const float ws1 = s_wsc[wn * 32 + 16 + l_row];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
                const int tm = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
                const int tm = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
                const float as = s_asc[tm];
                facc[mi][0][i] = fmaf((float)itile[mi][0][i], as * ws0, facc[mi][0][i]);
                facc[mi][1][i] = fmaf((float)itile[mi][1][i], as * ws1, facc[mi][1][i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
            const int t = m0 + wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
#else
            const int t = m0 + wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
#endif
            if (t >= M) continue;
            const int r0 = n0 + wn * 32 + l_row;
            const int r1 = r0 + 16;
            if (r0 < N) y[(size_t)t * N + r0] = cvt_out<OutT>(facc[mi][0][i]);
            if (r1 < N) y[(size_t)t * N + r1] = cvt_out<OutT>(facc[mi][1][i]);
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 3. Native Wave32 INT8 WMMA 16x64x64 GEMM (small M: 9..16)
//    128 threads = 4 warps (1x4), each warp computes 16x16.
// ------------------------------------------------------------------------------------------------
template <int CODE, typename OutT>
__global__ void __launch_bounds__(128) k_gemm_i8_wmma_16x64(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ a, const float* __restrict__ a_sc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_HIP_HAVE_I8_WMMA)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = (int)blockIdx.y * 16;
    const int n0 = (int)blockIdx.x * 64;

#if defined(__GFX11__)
    constexpr int kLdsStride = 80;
#else
    constexpr int kLdsStride = 72;
#endif
    alignas(16) __shared__ int8_t sa[16][kLdsStride];
    alignas(16) __shared__ int8_t sw[64][kLdsStride];
    __shared__ float s_asc[16];
    __shared__ float s_wsc[64];

    float facc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int l_row = lane & 15;
#if defined(__GFX12__)
    const int l_hk = (lane >> 4) * 8;
#endif
    const int ldsx = K >> 7;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        const int kb = k0 >> 6;
        if (tid < 64) {
            const int lr = tid >> 2, lk = (tid & 3) * 16;
            const int gm = m0 + lr;
            *reinterpret_cast<uint4*>(&sa[lr][lk]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(a + (size_t)gm * K + k0 + lk)
                : make_uint4(0, 0, 0, 0);
        }
        if constexpr (CODE == DC_S8) {
            const auto* q = static_cast<const int8_t*>(w_raw);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ch = p * 128 + tid;
                const int lr = ch >> 2, lk = (ch & 3) * 16;
                const int gn = n0 + lr;
                *reinterpret_cast<uint4*>(&sw[lr][lk]) = (gn < N)
                    ? *reinterpret_cast<const uint4*>(q + (size_t)gn * K + k0 + lk)
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            const auto* q4 = static_cast<const uint8_t*>(w_raw);
            const int r = tid >> 1, h = tid & 1;
            const int gn = n0 + r;
            const uint4 v = (gn < N) ? *reinterpret_cast<const uint4*>(q4 + (size_t)gn * (K >> 1) + (k0 >> 1) + h * 16) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sw[r][h * 32 + 0]) = make_uint4(
                (uint32_t)qsub::s4_unpack4_lo(v.x), (uint32_t)qsub::s4_unpack4_hi(v.x),
                (uint32_t)qsub::s4_unpack4_lo(v.y), (uint32_t)qsub::s4_unpack4_hi(v.y));
            *reinterpret_cast<uint4*>(&sw[r][h * 32 + 16]) = make_uint4(
                (uint32_t)qsub::s4_unpack4_lo(v.z), (uint32_t)qsub::s4_unpack4_hi(v.z),
                (uint32_t)qsub::s4_unpack4_lo(v.w), (uint32_t)qsub::s4_unpack4_hi(v.w));
        }
        if (tid < 16) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (kb >> 1)] : 0.f;
        } else if (tid >= 64) {
            const int gn = n0 + (tid - 64);
            s_wsc[tid - 64] = load_w_scale<CODE>(w_sc, w_sd, w_su, gn, N, kb, K);
        }
        __syncthreads();

        v8i32 itile = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[warp * 16 + l_row][ks + l_hk]);
            itile = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, itile, false);
        }
#else
        #pragma unroll 2
        for (int ks = 0; ks < 64; ks += 16) {
            const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[l_row][ks]);
            const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[warp * 16 + l_row][ks]);
            itile = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, itile, false);
        }
#endif
        const float ws = s_wsc[warp * 16 + l_row];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
            const int tm = (lane >> 4) * 8 + i;
#else
            const int tm = (lane >> 4) + 2 * i;
#endif
            facc[i] = fmaf((float)itile[i], s_asc[tm] * ws, facc[i]);
        }
        __syncthreads();
    }

    const int r = n0 + warp * 16 + l_row;
    if (r >= N) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__GFX12__)
        const int t = m0 + (lane >> 4) * 8 + i;
#else
        const int t = m0 + (lane >> 4) + 2 * i;
#endif
        if (t < M) y[(size_t)t * N + r] = cvt_out<OutT>(facc[i]);
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 4. RDNA2 (gfx1030/1031/1032) Zero-Spill Double-Buffered LDS 64x64x32 GEMM using v_dot2_f32_f16
//    256 threads (16x16), 4x4 FP32 register tile per thread (16 VGPR accumulators -> zero spills!).
//    Transposed [2][16][68] v2f16 LDS (17.4 KiB total) -> conflict-free ds_read_b128.
// ------------------------------------------------------------------------------------------------
template <int CODE, typename OutT>
__global__ void __launch_bounds__(256, 2) k_gemm_fdot2_64_r2(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const _Float16* __restrict__ xh, int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_HIP_HAVE_FDOT2)
    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;   // 0..15 (rows 4*tm .. 4*tm+3)
    const int tn = tid & 15;   // 0..15 (cols 4*tn .. 4*tn+3)
    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;

    alignas(16) __shared__ uint32_t sa[2][16][68];
    alignas(16) __shared__ uint32_t sw[2][16][68];

    const int lr = tid >> 2;        // 0..63
    const int lc = (tid & 3) * 8;   // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;  // 0, 4, 8, 12

    auto load_a = [&](int k0) -> uint4 {
        const int gm = m0 + lr;
        return (gm < M) ? *reinterpret_cast<const uint4*>(xh + (size_t)gm * K + k0 + lc) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](uint4 v, uint32_t (&s)[16][68]) {
        s[kp0 + 0][lr] = v.x;
        s[kp0 + 1][lr] = v.y;
        s[kp0 + 2][lr] = v.z;
        s[kp0 + 3][lr] = v.w;
    };
    auto load_w_unpack = [&](int k0, uint32_t (&u)[4]) {
        const int gn = n0 + lr;
        if (gn >= N) { u[0] = u[1] = u[2] = u[3] = 0u; return; }
        const float e = load_w_scale<CODE>(w_sc, w_sd, w_su, gn, N, k0 >> 6, K);
        uint32_t w0, w1;
        if constexpr (CODE == DC_S8) {
            const uint2 q2 = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(w_raw) + (size_t)gn * K + k0 + lc);
            w0 = q2.x; w1 = q2.y;
        } else {
            const uint32_t p = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(w_raw) + (size_t)gn * (K >> 1) + ((k0 + lc) >> 1));
            w0 = (uint32_t)qsub::s4_unpack4_lo(p);
            w1 = (uint32_t)qsub::s4_unpack4_hi(p);
        }
        const int8_t* b0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* b1 = reinterpret_cast<const int8_t*>(&w1);
        auto pack2 = [e](int8_t x0, int8_t x1) -> uint32_t {
            v2f16 h = {(_Float16)((float)x0 * e), (_Float16)((float)x1 * e)};
            uint32_t out;
            __builtin_memcpy(&out, &h, 4);
            return out;
        };
        u[0] = pack2(b0[0], b0[1]);
        u[1] = pack2(b0[2], b0[3]);
        u[2] = pack2(b1[0], b1[1]);
        u[3] = pack2(b1[2], b1[3]);
    };
    auto store_w = [&](const uint32_t (&u)[4], uint32_t (&s)[16][68]) {
        s[kp0 + 0][lr] = u[0];
        s[kp0 + 1][lr] = u[1];
        s[kp0 + 2][lr] = u[2];
        s[kp0 + 3][lr] = u[3];
    };

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    if (K > 0) {
        uint4 va_nxt = load_a(0);
        uint32_t vw_nxt[4];
        load_w_unpack(0, vw_nxt);
        store_a(va_nxt, sa[0]);
        store_w(vw_nxt, sw[0]);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va_nxt = load_a(k0 + 32);
                load_w_unpack(k0 + 32, vw_nxt);
            }
            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][kp][tm * 4]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][kp][tn * 4]);
                v2f16 va[4], vb[4];
                __builtin_memcpy(va, &a4, 16);
                __builtin_memcpy(vb, &b4, 16);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] = __builtin_amdgcn_fdot2(va[i], vb[j], acc[i][j], false);
            }
            if (has_nxt) {
                store_a(va_nxt, sa[buf ^ 1]);
                store_w(vw_nxt, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + tm * 4 + i;
        if (t >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = n0 + tn * 4 + j;
            if (r < N) y[(size_t)t * N + r] = cvt_out<OutT>(acc[i][j]);
        }
    }
#endif
}


// ------------------------------------------------------------------------------------------------
// 4b. RDNA2 (gfx1030/1031/1032) Zero-Spill Double-Buffered LDS 64x64x64 GEMM using v_dot4_i32_i8 (sdot4)
//     256 threads (16x16), 4x4 register tile per thread (16 FP32 + 16 INT32 accumulators -> zero spills!).
//     2x raw MAC throughput vs fdot2 (4 MACs/instr vs 2), half K iterations, zero weight FP16 conversion,
//     and kGrpM=8 L2/Infinity-Cache swizzle.
// ------------------------------------------------------------------------------------------------
template <int CODE, typename OutT>
__global__ void __launch_bounds__(256, 2) k_gemm_sdot4_64_r2(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ a, const float* __restrict__ a_sc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(NCX_HIP_HAVE_FDOT2)
    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;   // 0..15 (rows 4*tm .. 4*tm+3)
    const int tn = tid & 15;   // 0..15 (cols 4*tn .. 4*tn+3)

    // L2 / Infinity-Cache friendly swizzle (kGrpM = 8 M-tiles before advancing N)
    constexpr int kGrpM = 8;
    const int n_grid = (int)gridDim.x;
    const int m_grid = (int)gridDim.y;
    const int lin = (int)blockIdx.y * n_grid + (int)blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin % grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * 64;
    const int n0 = (in_grp / m_in_grp) * 64;

    alignas(16) __shared__ uint32_t sa[2][16][68];   // 8.5 KiB: [buf][k_word][m] -> zero-conflict ds_read_b128
    alignas(16) __shared__ uint32_t sw[2][16][68];   // 8.5 KiB: [buf][k_word][n] -> zero-conflict ds_read_b128
    alignas(16) __shared__ float s_asc[2][64];
    alignas(16) __shared__ float s_wsc[2][64];

    const int lr = tid >> 2;         // 0..63
    const int lc = (tid & 3) * 16;   // 0, 16, 32, 48 bytes
    const int kp0 = (tid & 3) * 4;   // 0, 4, 8, 12 uint32 words
    const int ldsx = K >> 7;

    auto load_a = [&](int k0) -> uint4 {
        const int gm = m0 + lr;
        return (gm < M) ? *reinterpret_cast<const uint4*>(a + (size_t)gm * K + k0 + lc) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_tile = [&](uint4 v, uint32_t (&s)[16][68]) {
        s[kp0 + 0][lr] = v.x;
        s[kp0 + 1][lr] = v.y;
        s[kp0 + 2][lr] = v.z;
        s[kp0 + 3][lr] = v.w;
    };
    auto load_w = [&](int k0) -> uint4 {
        const int gn = n0 + lr;
        if (gn >= N) return make_uint4(0u, 0u, 0u, 0u);
        if constexpr (CODE == DC_S8) {
            return *reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w_raw) + (size_t)gn * K + k0 + lc);
        } else {
            const uint2 p = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(w_raw) + (size_t)gn * (K >> 1) + ((k0 + lc) >> 1));
            return make_uint4((uint32_t)qsub::s4_unpack4_lo(p.x), (uint32_t)qsub::s4_unpack4_hi(p.x),
                              (uint32_t)qsub::s4_unpack4_lo(p.y), (uint32_t)qsub::s4_unpack4_hi(p.y));
        }
    };
    auto load_sc = [&](int k0) -> float {
        if (tid < 64) {
            const int gm = m0 + tid;
            return (gm < M) ? a_sc[(size_t)gm * ldsx + (k0 >> 7)] : 0.f;
        } else if (tid < 128) {
            const int gn = n0 + (tid - 64);
            return load_w_scale<CODE>(w_sc, w_sd, w_su, gn, N, k0 >> 6, K);
        }
        return 0.f;
    };
    auto store_sc = [&](float v, int b) {
        if (tid < 64) s_asc[b][tid] = v;
        else if (tid < 128) s_wsc[b][tid - 64] = v;
    };

    float facc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) facc[i][j] = 0.f;

    if (K > 0) {
        uint4 va_nxt = load_a(0);
        uint4 vw_nxt = load_w(0);
        float sc_nxt = load_sc(0);
        store_tile(va_nxt, sa[0]);
        store_tile(vw_nxt, sw[0]);
        store_sc(sc_nxt, 0);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 64, buf ^= 1) {
            const bool has_nxt = (k0 + 64 < K);
            if (has_nxt) {
                va_nxt = load_a(k0 + 64);
                vw_nxt = load_w(k0 + 64);
                sc_nxt = load_sc(k0 + 64);
            }
            int32_t iacc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[i][j] = 0;

            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][kp][tm * 4]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][kp][tn * 4]);
                const int va[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
                const int vb[4] = {(int)b4.x, (int)b4.y, (int)b4.z, (int)b4.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        iacc[i][j] = __dp4a(va[i], vb[j], iacc[i][j]);
            }
            const float4 as4 = *reinterpret_cast<const float4*>(&s_asc[buf][tm * 4]);
            const float4 ws4 = *reinterpret_cast<const float4*>(&s_wsc[buf][tn * 4]);
            const float as[4] = {as4.x, as4.y, as4.z, as4.w};
            const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    facc[i][j] = fmaf((float)iacc[i][j], as[i] * ws[j], facc[i][j]);

            if (has_nxt) {
                store_tile(va_nxt, sa[buf ^ 1]);
                store_tile(vw_nxt, sw[buf ^ 1]);
                store_sc(sc_nxt, buf ^ 1);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + tm * 4 + i;
        if (t >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = n0 + tn * 4 + j;
            if (r < N) y[(size_t)t * N + r] = cvt_out<OutT>(facc[i][j]);
        }
    }
#endif
}

// Per-device persistent workspace for HIP trunk prefill GEMM (multi-GPU safe for #12376)
struct HipGemmWs {
    int8_t* ah = nullptr;
    float* asc = nullptr;
    _Float16* xh = nullptr;
    size_t ah_cap = 0, asc_cap = 0, xh_cap = 0;
};
static HipGemmWs g_gemm_ws[16];
static int g_gemm_wmma_on = 0;  // controlled by arch table / NCX_WMMA_GEMM
static int g_r2_gemm_i8 = 0;
static int g_hip_arch_gen[16] = {};  // per-device: 12 = RDNA4, 11 = RDNA3/3.5, 10 = RDNA2

static int hip_arch_gen() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    const int idx = dev & 15;
    if (g_hip_arch_gen[idx] != 0) return g_hip_arch_gen[idx];
    cudaDeviceProp p{};
    int gval = -1;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        const std::string g = p.gcnArchName;
        if (g.rfind("gfx120", 0) == 0) gval = 12;
        else if (g.rfind("gfx11", 0) == 0) gval = 11;
        else if (g.rfind("gfx1030", 0) == 0 || g.rfind("gfx1031", 0) == 0 || g.rfind("gfx1032", 0) == 0) gval = 10;
    }
    g_hip_arch_gen[idx] = gval;
    return gval;
}

template <int CODE, typename OutT>
static bool launch_hip_gemm_impl(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float clamp_scale, OutT* y, cudaStream_t st) {
    if (!g_gemm_wmma_on || M <= 8 || (K % 128) != 0 || (N % 16) != 0) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    auto& ws = g_gemm_ws[dev & 15];
    const int gen = hip_arch_gen();
    if (gen == 12 || gen == 11) {
        const size_t need_a = (size_t)M * K;
        const size_t need_s = (size_t)M * (K >> 7) * sizeof(float);
        if (need_a > ws.ah_cap || need_s > ws.asc_cap) {
            if (ws.ah) cudaFree(ws.ah);
            if (ws.asc) cudaFree(ws.asc);
            ws.ah = nullptr; ws.asc = nullptr; ws.ah_cap = ws.asc_cap = 0;
            if (cudaMalloc(&ws.ah, need_a) != cudaSuccess || cudaMalloc(&ws.asc, need_s) != cudaSuccess) {
                (void)cudaGetLastError();
                if (ws.ah) { cudaFree(ws.ah); ws.ah = nullptr; }
                if (ws.asc) { cudaFree(ws.asc); ws.asc = nullptr; }
                return false;
            }
            ws.ah_cap = need_a; ws.asc_cap = need_s;
        }
        if (act) k_hip_xq_i8<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.ah, ws.asc);
        else k_hip_xq_i8<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.ah, ws.asc);

        if (M <= 16) {
            dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 15) / 16));
            k_gemm_i8_wmma_16x64<CODE, OutT><<<grid, 128, 0, st>>>(w_raw, w_sc, w_sd, w_su, ws.ah, ws.asc, M, N, K, y);
        } else if (M >= 128 && N >= 128 && (((N + 127) / 128) * ((M + 127) / 128) >= 64)) {
            dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 127) / 128));
            k_gemm_i8_wmma_128<CODE, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, ws.ah, ws.asc, M, N, K, y);
        } else {
            dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
            k_gemm_i8_wmma_64<CODE, OutT><<<grid, 128, 0, st>>>(w_raw, w_sc, w_sd, w_su, ws.ah, ws.asc, M, N, K, y);
        }
        return true;
    }
    if (gen == 10) {
        if (g_r2_gemm_i8 != 0) {
            const size_t need_a = (size_t)M * K;
            const size_t need_s = (size_t)M * (K >> 7) * sizeof(float);
            if (need_a > ws.ah_cap || need_s > ws.asc_cap) {
                if (ws.ah) cudaFree(ws.ah);
                if (ws.asc) cudaFree(ws.asc);
                ws.ah = nullptr; ws.asc = nullptr; ws.ah_cap = ws.asc_cap = 0;
                if (cudaMalloc(&ws.ah, need_a) != cudaSuccess || cudaMalloc(&ws.asc, need_s) != cudaSuccess) {
                    (void)cudaGetLastError();
                    if (ws.ah) { cudaFree(ws.ah); ws.ah = nullptr; }
                    if (ws.asc) { cudaFree(ws.asc); ws.asc = nullptr; }
                    return false;
                }
                ws.ah_cap = need_a; ws.asc_cap = need_s;
            }
            if (act) k_hip_xq_i8<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.ah, ws.asc);
            else k_hip_xq_i8<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.ah, ws.asc);
            dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
            k_gemm_sdot4_64_r2<CODE, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, ws.ah, ws.asc, M, N, K, y);
            return true;
        }
        const size_t need_h = (size_t)M * K * sizeof(_Float16);
        if (need_h > ws.xh_cap) {
            if (ws.xh) cudaFree(ws.xh);
            ws.xh = nullptr; ws.xh_cap = 0;
            if (cudaMalloc(&ws.xh, need_h) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            ws.xh_cap = need_h;
        }
        if (act) k_hip_xh_f16<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.xh);
        else k_hip_xh_f16<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, clamp_scale, ws.xh);
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        k_gemm_fdot2_64_r2<CODE, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, ws.xh, M, N, K, y);
        return true;
    }
    return false;
}

}  // namespace hipgemm

void set_gemm_wmma(bool on) { hipgemm::g_gemm_wmma_on = on ? 1 : 0; }
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st) {
    return hipgemm::launch_hip_gemm_impl<DC_S8, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, false, 0.f, y, st);
}
bool launch_gemm_q8_wmma_act_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, __nv_bfloat16* y, cudaStream_t st) {
    return hipgemm::launch_hip_gemm_impl<DC_S8, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, true, cs, y, st);
}
bool launch_gemm_q4_wmma_bf16(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
    return hipgemm::launch_hip_gemm_impl<DC_S4, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
bool launch_gemm_q8_wmma_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st) {
    return hipgemm::launch_hip_gemm_impl<DC_S8, float>(q, sc, nullptr, nullptr, x, M, N, K, fwht, false, 0.f, y, st);
}
bool launch_gemm_q4_wmma_f32(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st) {
    return hipgemm::launch_hip_gemm_impl<DC_S4, float>(raw, nullptr, sd, su, x, M, N, K, fwht, false, 0.f, y, st);
}
