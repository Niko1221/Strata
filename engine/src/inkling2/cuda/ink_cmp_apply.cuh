// engine/src/inkling2/cuda/ink_cmp_apply.cuh - opt-in sm_80 controller apply and relative-bias table kernels (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: ctrl_apply / ctrl_3x_apply with the output of token m written by lane m (tanhf and loads in parallel instead of lane 0 in series),
// and rel_table split into 4 CTAs per (head, token). The same operations in the same order -> bit-identical results.
#pragma once
#include <cstdlib>
namespace strata { namespace ink { namespace cmpapply {
template <int MAX_M>
__device__ __forceinline__ void apply_row(const float* __restrict__ cur, const float* __restrict__ msg, const float (*s_gate)[kInkGateRank],
                                          const float* __restrict__ w_gain, const float* __restrict__ w_forget, float* __restrict__ out,
                                          int M, int D, int d, int lg) {
    const float4 wg = reinterpret_cast<const float4*>(w_gain + (size_t)d * kInkGateRank)[lg];
    const float4 wf = reinterpret_cast<const float4*>(w_forget + (size_t)d * kInkGateRank)[lg];
    const bool own = lg < M;
    const size_t idx = (size_t)lg * D + d;
    const float cv = own ? cur[idx] : 0.f, mv = own ? msg[idx] : 0.f;
    float myg = 0.f, myf = 0.f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 g4 = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = wg.x * g4.x + wg.y * g4.y + wg.z * g4.z + wg.w * g4.w;
            float af = wf.x * g4.x + wf.y * g4.y + wf.z * g4.z + wf.w * g4.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == m) { myg = ag; myf = af; }
        }
    }
    if (own) out[idx] = (1.0f - tanhf(myf)) * cv + tanhf(myg) * mv;
}
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ctrl_apply(const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ gate,
                                                    const float* __restrict__ w_gain, const float* __restrict__ w_forget, float* __restrict__ out, int M, int D) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();
    const int d = blockIdx.x * 16 + (tid >> 4);
    if (d >= D) return;
    apply_row<MAX_M>(cur, msg, s_gate, w_gain, w_forget, out, M, D, d, tid & 15);
#endif
}
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ctrl_3x_apply(const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                                                       const float* __restrict__ msgs, const float* __restrict__ gate3,
                                                       const float* __restrict__ wg0, const float* __restrict__ wg1, const float* __restrict__ wg2,
                                                       const float* __restrict__ wf0, const float* __restrict__ wf1, const float* __restrict__ wf2,
                                                       float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2, int M, int D) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    const int c = blockIdx.y;
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    const float* gate = gate3 + (size_t)c * M * kInkGateRank;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();
    const int d = blockIdx.x * 16 + (tid >> 4);
    if (d >= D) return;
    apply_row<MAX_M>(c == 0 ? cur0 : (c == 1 ? cur1 : cur2), msgs + (size_t)c * M * D, s_gate, c == 0 ? wg0 : (c == 1 ? wg1 : wg2),
                     c == 0 ? wf0 : (c == 1 ? wf1 : wf2), c == 0 ? out0 : (c == 1 ? out1 : out2), M, D, d, tid & 15);
#endif
}
// rel_table[m, h, d]: the same fmaf as k_ink_rel_table, grid (24, M, 4)
__global__ void __launch_bounds__(256) k_rel_table4(const float* __restrict__ r, const float* __restrict__ rel_proj, float* __restrict__ table, int M) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    const int h = blockIdx.x, m = blockIdx.y, q = blockIdx.z;
    __shared__ float sr[kInkDRel];
    if (threadIdx.x < kInkDRel) sr[threadIdx.x] = r[((size_t)m * kInkHeads + h) * kInkDRel + threadIdx.x];
    __syncthreads();
    float* dst = table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const int d = q * 256 + threadIdx.x;
    if (d < kInkRelExtent) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kInkDRel; ++c) acc = fmaf(sr[c], rel_proj[(size_t)c * kInkRelExtent + d], acc);
        dst[d] = acc;
    }
    if (q == 0 && threadIdx.x == 0) dst[kInkRelExtent] = 0.0f;
#endif
}
inline bool apply(cudaStream_t st, const float* cur, const float* msg, const float* gate, const float* wg, const float* wf, float* out, int M, int D) {
    if (M < 1 || M > 16) return false;
    const unsigned g = (unsigned)(D / 16);
    if (M == 1) k_ctrl_apply<1><<<g, 256, 0, st>>>(cur, msg, gate, wg, wf, out, M, D);
    else if (M <= 4) k_ctrl_apply<4><<<g, 256, 0, st>>>(cur, msg, gate, wg, wf, out, M, D);
    else if (M <= 8) k_ctrl_apply<8><<<g, 256, 0, st>>>(cur, msg, gate, wg, wf, out, M, D);
    else k_ctrl_apply<16><<<g, 256, 0, st>>>(cur, msg, gate, wg, wf, out, M, D);
    return true;
}
inline bool apply3(cudaStream_t st, const float* c0, const float* c1, const float* c2, const float* msgs, const float* gate3,
                   const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2,
                   float* o0, float* o1, float* o2, int M, int D) {
    if (M < 1 || M > 16) return false;
    const dim3 g(D / 16, 3);
    if (M == 1) k_ctrl_3x_apply<1><<<g, 256, 0, st>>>(c0, c1, c2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, o0, o1, o2, M, D);
    else if (M <= 4) k_ctrl_3x_apply<4><<<g, 256, 0, st>>>(c0, c1, c2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, o0, o1, o2, M, D);
    else if (M <= 8) k_ctrl_3x_apply<8><<<g, 256, 0, st>>>(c0, c1, c2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, o0, o1, o2, M, D);
    else k_ctrl_3x_apply<16><<<g, 256, 0, st>>>(c0, c1, c2, msgs, gate3, wg0, wg1, wg2, wf0, wf1, wf2, o0, o1, o2, M, D);
    return true;
}
inline bool rel_table(cudaStream_t st, const float* r, const float* rp, float* table, int M) {
    if (M < 1 || M > 4) return false;   // CMP 170HX: x1.28-1.40 for M <= 4, even at 8, slower at 16
    k_rel_table4<<<dim3(kInkHeads, M, (kInkRelExtent + 255) / 256), 256, 0, st>>>(r, rp, table, M);
    return true;
}
}}}
