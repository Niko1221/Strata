// sk_cmp_cuda.hip.h - opt-in (STRATA_HY4_CMP=1, compute capability 8.0) tensor-core decode GEMV: linear_h_gemv / linear_h_multi for S8_K / S4_K weights
//
// y[m][n] = sum_k W[n][k] x[m][k], 1 <= M <= 16, K % 256 == 0. The skfast GEMV spends ~8 FP32-pipe instructions per weight (decode, half -> float of weight
// and activation, FFMA); on a CMP 170HX that is ~3x slower than reading the weights. Here a block is a 16-row tile (sk_cmp_core_cuda.hip.h), B = tokens
// 0..7 (M <= 8) or 0..15 (two B tiles sharing A), and the NW warps of a block (4 / 8 / 16, chosen from N and K only) split K by sub-group with one
// shared-memory reduction at the end. Per (token, row) the sums do not depend on M: verify windows match the one-token decode bit for bit.
#pragma once
#include "sk_cmp_core_cuda.hip.h"

namespace hy4 {
namespace skd {

// MT = 8 (M <= 8) or 16 (M <= 16); NW warps split K by 64-weight sub-groups. Block = 16 rows from 16 * bidx.
template <int FMT, int MT, int NW>
__device__ __forceinline__ void cmp_gemv_body(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M, int bidx) {
    constexpr int SB = cmp_sb_bytes(FMT);
    constexpr int NB = MT / 8;  // B tiles (8 tokens each)
    __shared__ float red[(NW - 1) * 32 * 4 * NB];
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3;
    const int row0 = bidx * 16;
    const int ra = row0 + g, rb = row0 + g + 8;
    const int nsb = K >> 8;
    const uint8_t* pa = W + (size_t)(ra < N ? ra : N - 1) * nsb * SB;
    const uint8_t* pb = W + (size_t)(rb < N ? rb : N - 1) * nsb * SB;
    const __half* xh[NB];
    bool live[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int t = g + 8 * j;
        live[j] = t < M;
        xh[j] = X + (size_t)(t < M ? t : 0) * K;
    }
    float acc[NB][4];
    cmp_tile_dot<FMT, NB, NW>(pa, pb, K >> 6, xh, live, acc);
    if (!cmp_tile_reduce<NB, NW>(acc, red)) return;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int t0 = 8 * j + 2 * c, t1 = t0 + 1;
        if (ra < N) {
            if (t0 < M) Y[(size_t)t0 * N + ra] = acc[j][0];
            if (t1 < M) Y[(size_t)t1 * N + ra] = acc[j][1];
        }
        if (rb < N) {
            if (t0 < M) Y[(size_t)t0 * N + rb] = acc[j][2];
            if (t1 < M) Y[(size_t)t1 * N + rb] = acc[j][3];
        }
    }
}

constexpr int CMP_GEMV_RT = 1024;  // resident threads per SM the GEMV kernels are compiled for (<= 64 registers)
template <int FMT, int MT, int NW>
__global__ void __launch_bounds__(NW * 32, CMP_GEMV_RT / (NW * 32)) k_cmp_gemv(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    cmp_gemv_body<FMT, MT, NW>(W, N, K, X, Y, M, blockIdx.x);
#else
    __trap();
#endif
}

template <int FMT, int MT, int NW>
__global__ void __launch_bounds__(NW * 32, CMP_GEMV_RT / (NW * 32)) k_cmp_gemv_multi(const LinJob* __restrict__ jobs, int njobs, int K, const __half* __restrict__ X, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int j = 0;
    while (j + 1 < njobs && (int)blockIdx.x >= jobs[j + 1].blk0) ++j;
    const LinJob jb = jobs[j];
    cmp_gemv_body<FMT, MT, NW>(jb.W, jb.N, K, X, jb.Y, M, (int)blockIdx.x - jb.blk0);
#else
    __trap();
#endif
}

// warps per block from the shape only (never from M: the per-row sums must not depend on M): enough warps in flight on ~80 SMs, at most one per sub-group
inline int cmp_nw(int blocks, int K) {
    int nw = 4;
    while (nw < 16 && blocks * nw < 1536 && 2 * nw <= (K >> 6)) nw *= 2;
    return nw;
}

template <int FMT, int MT>
inline void cmp_launch(hipStream_t s, int nw, const uint8_t* W, int N, int K, const __half* X, float* Y, int M) {
    const dim3 grid((N + 15) / 16);
    if (nw == 16) hipLaunchKernelGGL((k_cmp_gemv<FMT, MT, 16>), grid, dim3(512), 0, s, W, N, K, X, Y, M);
    else if (nw == 8) hipLaunchKernelGGL((k_cmp_gemv<FMT, MT, 8>), grid, dim3(256), 0, s, W, N, K, X, Y, M);
    else hipLaunchKernelGGL((k_cmp_gemv<FMT, MT, 4>), grid, dim3(128), 0, s, W, N, K, X, Y, M);
}

template <int FMT>
inline void cmp_multi_launch(hipStream_t s, const LinMulti& d, const __half* X, int M) {
    const int nw = cmp_nw(d.total_blocks_cmp, d.K);
    const dim3 grid(d.total_blocks_cmp);
#define HY4_CMPM(MT, NW) hipLaunchKernelGGL((k_cmp_gemv_multi<FMT, MT, NW>), grid, dim3(NW * 32), 0, s, d.d_jobs_cmp, d.njobs, d.K, X, M)
    if (M <= 8) {
        if (nw == 16) HY4_CMPM(8, 16); else if (nw == 8) HY4_CMPM(8, 8); else HY4_CMPM(8, 4);
    } else {
        if (nw == 16) HY4_CMPM(16, 16); else if (nw == 8) HY4_CMPM(16, 8); else HY4_CMPM(16, 4);
    }
#undef HY4_CMPM
}

inline bool cmp_fmt_ok(int fmt) { return fmt == FMT_S8 || fmt == FMT_S4; }
// experts: every gate/up and down code of the model must be one of S4/S5/S6/S8 (the loader clears the flag otherwise)
inline bool& cmp_moe_codes_ok() { static bool v = true; return v; }
inline void cmp_moe_note_codes(int gu, int dn) {
    auto ok = [](int f) { return f == FMT_S4 || f == FMT_S5 || f == FMT_S6 || f == FMT_S8; };
    if (!ok(gu) || !ok(dn)) cmp_moe_codes_ok() = false;
}

// true when the CMP path took the call
inline bool linear_h_gemv_cmp(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M) {
    if (!cmp_tc_on() || !cmp_fmt_ok(fmt) || M < 1 || M > 16 || (K & 255) != 0) return false;
    const uint8_t* w = (const uint8_t*)W;
    const int tiles = (N + 15) / 16;
    const int nw = cmp_nw(tiles, K);
    if (fmt == FMT_S8) {
        if (M <= 8) cmp_launch<FMT_S8, 8>(s, nw, w, N, K, X, Y, M);
        else cmp_launch<FMT_S8, 16>(s, nw, w, N, K, X, Y, M);
    } else {
        if (M <= 8) cmp_launch<FMT_S4, 8>(s, nw, w, N, K, X, Y, M);
        else cmp_launch<FMT_S4, 16>(s, nw, w, N, K, X, Y, M);
    }
    return true;
}

inline bool linear_h_multi_cmp(hipStream_t s, const LinMulti& d, const __half* X, int M) {
    if (!d.d_jobs_cmp || M < 1 || M > 16) return false;
    if (d.fmt == FMT_S8) cmp_multi_launch<FMT_S8>(s, d, X, M);
    else cmp_multi_launch<FMT_S4>(s, d, X, M);
    return true;
}

}  // namespace skd
}  // namespace hy4
