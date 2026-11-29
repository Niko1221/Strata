// engine/src/inkling2/cuda/ink_cmp_ctrl.cuh - opt-in sm_80 controller down-projection kernels (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: controller "down" projections for small M: RB rank rows per CTA (instead of 1), the inputs loaded once per iteration and
// reused for the RB rows; the same fmaf chain per thread and the same reduction tree as block_sum -> bit-identical results.
#pragma once
#include <cstdlib>
namespace strata { namespace ink { namespace cmpctrl {
// sum of 8 warp partials in the exact order of block_sum (warp_sum xor 16..1 over [v0..v7, 0...])
__device__ __forceinline__ float sum8_tree(const float* v) {
    const float a0 = v[0] + v[4], a1 = v[1] + v[5], a2 = v[2] + v[6], a3 = v[3] + v[7];
    return (a0 + a2) + (a1 + a3);
}
template <int MAX_M, int RB>
__global__ void __launch_bounds__(256) k_ctrl_down_rb(const float* __restrict__ cat3, const float* __restrict__ wd0, const float* __restrict__ wd1,
                                                      const float* __restrict__ wd2, float* __restrict__ gate3, int M, int D2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    const int r0 = blockIdx.x * RB, c = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D2_4 = D2 >> 2;
    const float* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* cat = cat3 + (size_t)c * M * D2;
    float acc[RB][MAX_M];
#pragma unroll
    for (int b = 0; b < RB; ++b)
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[b][m] = 0.f;
    for (int i = tid; i < D2_4; i += 256) {
        float4 x[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) x[m] = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
#pragma unroll
        for (int b = 0; b < RB; ++b) {
            const float4 w = reinterpret_cast<const float4*>(wd + (size_t)(r0 + b) * D2)[i];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) if (m < M) {
                acc[b][m] = fmaf(w.x, x[m].x, acc[b][m]); acc[b][m] = fmaf(w.y, x[m].y, acc[b][m]);
                acc[b][m] = fmaf(w.z, x[m].z, acc[b][m]); acc[b][m] = fmaf(w.w, x[m].w, acc[b][m]);
            }
        }
    }
    __shared__ float s[RB * MAX_M][8];
#pragma unroll
    for (int b = 0; b < RB; ++b)
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) if (m < M) {
            float v = acc[b][m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) s[b * MAX_M + m][warp] = v;
        }
    __syncthreads();
    if (tid < RB * MAX_M) {
        const int b = tid / MAX_M, m = tid % MAX_M;
        if (m < M) gate3[((size_t)c * M + m) * kInkGateRank + r0 + b] = sum8_tree(s[tid]) + 0.0f;
    }
#endif
}
// nc = 1 (ctrl_down: wd0 only) or 3; rb = rank rows per CTA (0 = automatic); returns false where the original kernel is faster
template <int RB> inline void launch_rb(cudaStream_t st, int nc, const float* cat, const float* wd0, const float* wd1, const float* wd2, float* gate, int M, int D2) {
    const dim3 g(kInkGateRank / RB, nc);
    if (M == 1) k_ctrl_down_rb<1, RB><<<g, 256, 0, st>>>(cat, wd0, wd1, wd2, gate, M, D2);
    else if (M <= 4) k_ctrl_down_rb<4, RB><<<g, 256, 0, st>>>(cat, wd0, wd1, wd2, gate, M, D2);
    else if (M <= 8) k_ctrl_down_rb<8, RB><<<g, 256, 0, st>>>(cat, wd0, wd1, wd2, gate, M, D2);
    else k_ctrl_down_rb<16, (RB > 2 ? 2 : RB)><<<dim3(kInkGateRank / (RB > 2 ? 2 : RB), nc), 256, 0, st>>>(cat, wd0, wd1, wd2, gate, M, D2);
}
inline bool down(cudaStream_t st, int nc, const float* cat, const float* wd0, const float* wd1, const float* wd2, float* gate, int M, int D2, int rb = 0) {
    if (M < 1 || M > 16 || (D2 & 3)) return false;
    if (rb == 0) rb = (nc == 3) ? 2 : (M >= 4 ? 2 : 0);   // CMP 170HX: rb 2 x1.04-1.38 (3 controllers), x1.06-1.28 (1 controller, M >= 4); rb 4 never faster
    if (rb == 4) launch_rb<4>(st, nc, cat, wd0, wd1, wd2, gate, M, D2);
    else if (rb == 2) launch_rb<2>(st, nc, cat, wd0, wd1, wd2, gate, M, D2);
    else return false;
    return true;
}
}}}
