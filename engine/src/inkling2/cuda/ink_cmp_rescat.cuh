// engine/src/inkling2/cuda/ink_cmp_rescat.cuh - opt-in sm_80 depth-mix + concat RMS kernels for small M (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Versions CMP (sm_80, petits M) de k_ink_attn_res_3x_cat_rms et k_ink_mlp_res_cat_rms :
// D/4 threads per CTA, one float4 per thread and state, states in registers, softmax on one warp.
#pragma once
#include <cstdlib>
namespace strata { namespace ink { namespace cmpres {
constexpr int kMaxW = 18;
__device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float wmax(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
__device__ __forceinline__ float sq4(float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
__device__ __forceinline__ float4 sc4(float4 v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
// mix of the states ds with query q for row m; returns the thread's float4
__device__ __forceinline__ float4 mix_reg(const DepthStatePtrs& ds, const float* __restrict__ q, int m, int D, bool act,
                                          float (*sred)[16], float* sprob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5, S = ds.count;
    const float4 qv = act ? reinterpret_cast<const float4*>(q)[tid] : make_float4(0, 0, 0, 0);
    float4 sv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sv[s] = (s < S && act) ? reinterpret_cast<const float4*>(ds.p[s] + (size_t)m * D)[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < S) {
        float ss = wsum(sv[s].x * sv[s].x + sv[s].y * sv[s].y + sv[s].z * sv[s].z + sv[s].w * sv[s].w);
        float dt = wsum(sv[s].x * qv.x + sv[s].y * qv.y + sv[s].z * qv.z + sv[s].w * qv.w);
        if (lane == 0) { sred[warp][2 * s] = ss; sred[warp][2 * s + 1] = dt; }
    }
    __syncthreads();
    if (warp == 0) {
        float ss = 0.f, dt = 0.f;
        if (lane < S) for (int w = 0; w < nwarp; ++w) { ss += sred[w][2 * lane]; dt += sred[w][2 * lane + 1]; }
        const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
        const float sc = lane < S ? dt * inv * rsqrtf((float)D) : -1e30f;
        const float mx = wmax(sc);
        const float e = lane < S ? expf(sc - mx) : 0.f;
        const float sum = wsum(e);
        if (lane < S) sprob[lane] = e / sum * inv;
    }
    __syncthreads();
    float4 a = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < S) { const float w = sprob[s];
        a.x = fmaf(w, sv[s].x, a.x); a.y = fmaf(w, sv[s].y, a.y); a.z = fmaf(w, sv[s].z, a.z); a.w = fmaf(w, sv[s].w, a.w); }
    return a;
}
// sum of two scalars over the block
__device__ __forceinline__ float2 bsum2(float x, float y, float (*sred)[16], float* stot) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    x = wsum(x); y = wsum(y);
    if (lane == 0) { sred[warp][0] = x; sred[warp][1] = y; }
    __syncthreads();
    if (tid < 2) { float t = 0.f; for (int w = 0; w < nwarp; ++w) t += sred[w][tid]; stot[tid] = t; }
    __syncthreads();
    return make_float2(stot[0], stot[1]);
}


// two independent mixes (A: states a / qa, B: states b / qb) with a single pair of barriers; warp 0 -> A, warp 1 -> B
__device__ __forceinline__ void mix_reg2(const DepthStatePtrs& da, const float* __restrict__ qa, const DepthStatePtrs& db, const float* __restrict__ qb,
                                         bool doB, int m, int D, bool act, float (*sred)[32], float* sprob, float4& oa, float4& ob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5, SA = da.count, SB = doB ? db.count : 0;
    const float4 qva = act ? reinterpret_cast<const float4*>(qa)[tid] : make_float4(0, 0, 0, 0);
    const float4 qvb = (act && doB) ? reinterpret_cast<const float4*>(qb)[tid] : make_float4(0, 0, 0, 0);
    float4 sa[8], sb[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sa[s] = (s < SA && act) ? reinterpret_cast<const float4*>(da.p[s] + (size_t)m * D)[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) sb[s] = (s < SB && act) ? reinterpret_cast<const float4*>(db.p[s] + (size_t)m * D)[tid] : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < SA) {
        float ss = wsum(sq4(sa[s])), dt = wsum(sa[s].x * qva.x + sa[s].y * qva.y + sa[s].z * qva.z + sa[s].w * qva.w);
        if (lane == 0) { sred[warp][2 * s] = ss; sred[warp][2 * s + 1] = dt; } }
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < SB) {
        float ss = wsum(sq4(sb[s])), dt = wsum(sb[s].x * qvb.x + sb[s].y * qvb.y + sb[s].z * qvb.z + sb[s].w * qvb.w);
        if (lane == 0) { sred[warp][16 + 2 * s] = ss; sred[warp][16 + 2 * s + 1] = dt; } }
    __syncthreads();
    if (warp < 2) {
        const int S = warp == 0 ? SA : SB, base = warp * 16;
        float ss = 0.f, dt = 0.f;
        if (lane < S) for (int w = 0; w < nwarp; ++w) { ss += sred[w][base + 2 * lane]; dt += sred[w][base + 2 * lane + 1]; }
        const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
        const float sc = lane < S ? dt * inv * rsqrtf((float)D) : -1e30f;
        const float mx = wmax(sc);
        const float e = lane < S ? expf(sc - mx) : 0.f;
        const float sum = wsum(e);
        if (lane < S) sprob[warp * 8 + lane] = e / sum * inv;
    }
    __syncthreads();
    oa = make_float4(0, 0, 0, 0); ob = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < SA) { const float w = sprob[s];
        oa.x = fmaf(w, sa[s].x, oa.x); oa.y = fmaf(w, sa[s].y, oa.y); oa.z = fmaf(w, sa[s].z, oa.z); oa.w = fmaf(w, sa[s].w, oa.w); }
#pragma unroll
    for (int s = 0; s < 8; ++s) if (s < SB) { const float w = sprob[8 + s];
        ob.x = fmaf(w, sb[s].x, ob.x); ob.y = fmaf(w, sb[s].y, ob.y); ob.z = fmaf(w, sb[s].z, ob.z); ob.w = fmaf(w, sb[s].w, ob.w); }
}

__global__ void __launch_bounds__(576) k_attn_res_3x_cat_rms(DepthStatePtrs stp, const float* __restrict__ q_res, bool is_swa, DepthStatePtrs bst,
                                                             const float* __restrict__ q_msg, float* __restrict__ mixed_out, float* __restrict__ msgs_out,
                                                             float* __restrict__ cat3_out, int M, int D) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    __shared__ float sred[kMaxW][16];
    __shared__ float sred2[kMaxW][32];
    __shared__ float sprob16[16], stot[2];
    const int m = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const bool act = tid < (D >> 2);
    float4 am, ac;
    mix_reg2(bst, q_msg + (size_t)c * D, stp, q_res + (size_t)(is_swa ? 0 : c) * D, c != 3, m, D, act, sred2, sprob16, am, ac);
    if (act) reinterpret_cast<float4*>(msgs_out + ((size_t)c * M + m) * D)[tid] = am;
    if (c == 3) return;
    if (act) reinterpret_cast<float4*>(mixed_out + ((size_t)c * M + m) * D)[tid] = ac;
    if (cat3_out) {
        const float2 t = bsum2(act ? sq4(ac) : 0.f, act ? sq4(am) : 0.f, sred, stot);
        if (!act) return;
        float* dst = cat3_out + ((size_t)c * M + m) * (2 * D);
        reinterpret_cast<float4*>(dst)[tid] = sc4(ac, rsqrtf(t.x / (float)D + kInkRmsEps));
        reinterpret_cast<float4*>(dst + D)[tid] = sc4(am, rsqrtf(t.y / (float)D + kInkRmsEps));
    }
#endif
}
__global__ void __launch_bounds__(576) k_mlp_res_cat_rms(DepthStatePtrs stp, const float* __restrict__ q_mlp, const float* __restrict__ msg_m,
                                                         float* __restrict__ moe_in_out, float* __restrict__ cat_out, int M, int D) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    __shared__ float sred[kMaxW][16];
    __shared__ float sprob[8], stot[2];
    const int m = blockIdx.x, tid = threadIdx.x;
    const bool act = tid < (D >> 2);
    const float4 mv = act ? reinterpret_cast<const float4*>(msg_m + (size_t)m * D)[tid] : make_float4(0, 0, 0, 0);
    const float4 ac = mix_reg(stp, q_mlp, m, D, act, sred, sprob);
    if (act) reinterpret_cast<float4*>(moe_in_out + (size_t)m * D)[tid] = ac;
    const float2 t = bsum2(act ? sq4(ac) : 0.f, act ? sq4(mv) : 0.f, sred, stot);
    if (!act) return;
    reinterpret_cast<float4*>(cat_out + (size_t)m * (2 * D))[tid] = sc4(ac, rsqrtf(t.x / (float)D + kInkRmsEps));
    reinterpret_cast<float4*>(cat_out + (size_t)m * (2 * D) + D)[tid] = sc4(mv, rsqrtf(t.y / (float)D + kInkRmsEps));
#endif
}
inline bool ok(int D, int S1, int S2, int M) { return (D & 3) == 0 && D / 4 <= 32 * kMaxW && S1 <= 8 && S2 <= 8 && M <= 64; }
inline int th(int D) { return ((D / 4 + 31) / 32) * 32; }
inline bool res_3x(cudaStream_t st, const DepthStatePtrs& stp, const float* q_res, bool is_swa, const DepthStatePtrs& bst, const float* q_msg,
                   float* mixed, float* msgs, float* cat3, int M, int D) {
    if (!ok(D, stp.count, bst.count, M) || M > 16) return false;
    k_attn_res_3x_cat_rms<<<dim3(M, 4), th(D), 0, st>>>(stp, q_res, is_swa, bst, q_msg, mixed, msgs, cat3, M, D);
    return true;
}
inline bool mlp_res(cudaStream_t st, const DepthStatePtrs& stp, const float* q, const float* msg, float* moe_in, float* cat, int M, int D) {
    if (!ok(D, stp.count, 0, M)) return false;
    k_mlp_res_cat_rms<<<M, th(D), 0, st>>>(stp, q, msg, moe_in, cat, M, D);
    return true;
}
}}}
