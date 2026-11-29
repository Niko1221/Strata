// engine/src/inkling2/cuda/ink_cmp_resmix.cuh - opt-in sm_80 attention-residual depth mix for small M (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: attn_res_mix for small M: one CTA per token, D/4 threads (one float4 per thread and state),
// every state loaded into registers up front, grouped reductions (2 barriers + 1 with the RMSNorm).
#pragma once
#include <cstdlib>
namespace strata { namespace ink {
template <int NQ>
__global__ void __launch_bounds__(576) k_ink_attn_res_mix_cmp(DepthStatePtrs states, const float* __restrict__ queries, float* __restrict__ out,
                                                              int M, int D, const float* __restrict__ nw0, const float* __restrict__ nw1,
                                                              const float* __restrict__ nw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    const int S = states.count, D4 = D >> 2;
    const bool act = tid < D4;
    __shared__ float s_red[18][8 * (1 + NQ)];
    __shared__ float s_tot[8 * (1 + NQ)];
    __shared__ float s_prob[NQ][8];
    __shared__ float s_nrm[18][NQ];
    __shared__ float s_inv[NQ];
    float4 sv[8], qv[NQ];
#pragma unroll
    for (int s = 0; s < 8; ++s) sv[s] = (s < S && act) ? reinterpret_cast<const float4*>(states.p[s] + (size_t)m * D)[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int q = 0; q < NQ; ++q) qv[q] = act ? reinterpret_cast<const float4*>(queries + (size_t)q * D)[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < S) {
            float v[1 + NQ];
            v[0] = sv[s].x * sv[s].x + sv[s].y * sv[s].y + sv[s].z * sv[s].z + sv[s].w * sv[s].w;
#pragma unroll
            for (int q = 0; q < NQ; ++q) v[1 + q] = sv[s].x * qv[q].x + sv[s].y * qv[q].y + sv[s].z * qv[q].z + sv[s].w * qv[q].w;
#pragma unroll
            for (int j = 0; j <= NQ; ++j) {
                float x = v[j];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
                if (lane == 0) s_red[warp][s * (1 + NQ) + j] = x;
            }
        }
    }
    __syncthreads();
    if (tid < S * (1 + NQ)) { float x = 0.f; for (int w = 0; w < nwarp; ++w) x += s_red[w][tid]; s_tot[tid] = x; }
    __syncthreads();
    if (tid < NQ) {
        const int q = tid;
        const float isd = rsqrtf((float)D);
        float sc[8], inv[8], mx = -1e30f;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) {
            inv[s] = rsqrtf(s_tot[s * (1 + NQ)] / (float)D + kInkRmsEps);
            sc[s] = s_tot[s * (1 + NQ) + 1 + q] * inv[s] * isd; mx = fmaxf(mx, sc[s]); }
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
        const float is = 1.0f / sum;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) s_prob[q][s] = sc[s] * is * inv[s];
    }
    __syncthreads();
    float4 a[NQ];
    bool anynw = false;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        a[q] = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s < S) { const float w = s_prob[q][s];
            a[q].x = fmaf(w, sv[s].x, a[q].x); a[q].y = fmaf(w, sv[s].y, a[q].y); a[q].z = fmaf(w, sv[s].z, a[q].z); a[q].w = fmaf(w, sv[s].w, a[q].w); }
        const float* nw = q == 0 ? nw0 : (q == 1 ? nw1 : nw2);
        if (nw) anynw = true;
        float x = nw ? a[q].x * a[q].x + a[q].y * a[q].y + a[q].z * a[q].z + a[q].w * a[q].w : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0) s_nrm[warp][q] = x;
    }
    if (anynw) {
        __syncthreads();
        if (tid < NQ) { float x = 0.f; for (int w = 0; w < nwarp; ++w) x += s_nrm[w][tid]; s_inv[tid] = rsqrtf(x / (float)D + kInkRmsEps); }
        __syncthreads();
    }
    if (!act) return;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float* nw = q == 0 ? nw0 : (q == 1 ? nw1 : nw2);
        float4 r = a[q];
        if (nw) { const float iv = s_inv[q]; const float4 wv = reinterpret_cast<const float4*>(nw)[tid];
            r = make_float4(r.x * iv * wv.x, r.y * iv * wv.y, r.z * iv * wv.z, r.w * iv * wv.w); }
        reinterpret_cast<float4*>(out + ((size_t)q * M + m) * D)[tid] = r;
    }
#endif
}
// true when launched; otherwise the caller keeps the original kernel
inline bool attn_res_mix_cmp(const DepthStatePtrs& st, const float* q, float* out, int nq, int M, int D, cudaStream_t s,
                             const float* nw0 = nullptr, const float* nw1 = nullptr, const float* nw2 = nullptr) {
    if ((D & 3) || D / 4 > 576 || st.count > 8 || M > 64) return false;
    const int th = ((D / 4 + 31) / 32) * 32;
    if (nq == 1) k_ink_attn_res_mix_cmp<1><<<M, th, 0, s>>>(st, q, out, M, D, nw0, nw1, nw2);
    else if (nq == 3) k_ink_attn_res_mix_cmp<3><<<M, th, 0, s>>>(st, q, out, M, D, nw0, nw1, nw2);
    else return false;
    return true;
}
inline bool attn_res_mix_cmp_s(cudaStream_t s, const DepthStatePtrs& st, const float* q, float* out, int nq, int M, int D,
                               const float* nw0 = nullptr, const float* nw1 = nullptr, const float* nw2 = nullptr) {
    return attn_res_mix_cmp(st, q, out, nq, M, D, s, nw0, nw1, nw2);
}
}}
