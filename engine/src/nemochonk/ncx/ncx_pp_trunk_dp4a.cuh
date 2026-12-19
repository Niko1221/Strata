// Opt-in S8_K prefill on CUDA and HIP wave32. Included inside ncx after ncx_pp_trunk.cuh.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace ppdp4a {

#if !defined(STRATA_USE_HIP)
using pptrunk::k_pp_xq;
#else
// ncx_pp_trunk.cuh is CUDA-only. Use the same warp helpers and plane layout on HIP.
template <bool X16, bool ACT>
__global__ void k_pp_xq(const __nv_bfloat16* x, int M, int K, int fwht, float cs, int8_t* ah, int8_t* al, float* xs) {
    const int lane = threadIdx.x & 31;
    const size_t group = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (group >= (size_t)M * (K / 128)) return;
    const size_t off = group * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(x[off + i]);
        v[i] = ACT ? act_relu2(f, cs) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float s;
    uint32_t hi, lo;
    sm86q::quant128<X16>(v, s, hi, lo);
    *reinterpret_cast<uint32_t*>(ah + off) = hi;
    if (X16) *reinterpret_cast<uint32_t*>(al + off) = lo;
    if (lane == 0) xs[group] = s;
}
#endif

// Four lanes load one 64-byte row. Transpose into [K/4][row] for broadcast
// reads. Two pad words move the four lanes' stores to banks 0, 8, 16 and 24.
constexpr int STRIDE = 66;
__device__ __forceinline__ void stage(int tile[][STRIDE], const int8_t* src, int row, int rows, int K, int k, int tid) {
    const int r = tid >> 2, p = (tid & 3) * 4;
    int4 v = make_int4(0, 0, 0, 0);
    if (row + r < rows) v = *reinterpret_cast<const int4*>(src + (size_t)(row + r) * K + k + 4 * p);
    tile[p][r] = v.x;
    tile[p + 1][r] = v.y;
    tile[p + 2][r] = v.z;
    tile[p + 3][r] = v.w;
}

template <bool X16, typename OutT>
__global__ void __launch_bounds__(256) k_pp_gemm_dp4a(const int8_t* ah, const int8_t* al, const float* xs,
                                                      const int8_t* q, const float* sc, int M, int N, int K, OutT* y) {
    constexpr int planes = X16 ? 2 : 1;
    __shared__ int a[planes][16][STRIDE], b[16][STRIDE];
    __shared__ float sx[64], sw[64];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k = 0; k < K; k += 64) {
        stage(a[0], ah, m0, M, K, k, tid);
        if (X16) stage(a[1], al, m0, M, K, k, tid);
        stage(b, q, n0, N, K, k, tid);
        if (tid < 64) {
            sx[tid] = m0 + tid < M ? xs[(size_t)(m0 + tid) * (K / 128) + k / 128] : 0.f;
            sw[tid] = n0 + tid < N ? sc[(size_t)(n0 + tid) * (K / 64) + k / 64] : 0.f;
        }
        __syncthreads();

        // One signed dot per 64-column scale group. Fold hi * 256 into
        // the same 16 sums before adding lo. Even 64 * 32512 * 128 fits.
        int dot[4][4] = {};
        #pragma unroll
        for (int plane = 0; plane < planes; ++plane) {
            if (plane) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] *= 256;
            }
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dot[i][j] = __dp4a(a[plane][p][ty + i * 16], b[p][tx + j * 16], dot[i][j]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = fmaf((float)dot[i][j], sx[ty + i * 16] * sw[tx + j * 16], acc[i][j]);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + ty + i * 16, n = n0 + tx + j * 16;
            if (m < M && n < N) y[(size_t)m * N + n] = cvt_out<OutT>(acc[i][j]);
        }
}

template <bool X16, typename OutT>
static void launch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                   OutT* y, void* scratch, cudaStream_t st) {
    const size_t elems = (size_t)M * K;
    auto* ah = static_cast<int8_t*>(scratch);
    auto* al = X16 ? ah + elems : nullptr;
    auto* xs = reinterpret_cast<float*>(ah + elems * (X16 ? 2 : 1));
    const unsigned blocks = (unsigned)((elems / 128 + 7) / 8);
    if (act) k_pp_xq<X16, true><<<blocks, 256, 0, st>>>(x, M, K, fwht, cs, ah, al, xs);
    else k_pp_xq<X16, false><<<blocks, 256, 0, st>>>(x, M, K, fwht, cs, ah, al, xs);
    const dim3 grid((N + 63) / 64, (M + 63) / 64);
    k_pp_gemm_dp4a<X16><<<grid, dim3(16, 16), 0, st>>>(ah, al, xs, q, sc, M, N, K, y);
}

}  // namespace ppdp4a

void launch_pp_dp4a_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                              __nv_bfloat16* y, bool x16, void* scratch, cudaStream_t st) {
    if (x16) ppdp4a::launch<true>(q, sc, x, M, N, K, fwht, act, cs, y, scratch, st);
    else ppdp4a::launch<false>(q, sc, x, M, N, K, fwht, act, cs, y, scratch, st);
}

void launch_pp_dp4a_gemm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht,
                             float* y, bool x16, void* scratch, cudaStream_t st) {
    if (x16) ppdp4a::launch<true>(q, sc, x, M, N, K, fwht, false, 0.f, y, scratch, st);
    else ppdp4a::launch<false>(q, sc, x, M, N, K, fwht, false, 0.f, y, scratch, st);
}
