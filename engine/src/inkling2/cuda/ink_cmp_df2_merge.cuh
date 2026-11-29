// engine/src/inkling2/cuda/ink_cmp_df2_merge.cuh - opt-in sm_80 top-16 merge of the DFlash 2 screen (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: k_df2_top16_merge with the O(n^2) rank of the n = 16 x chunks candidates replaced by a per-warp top-16 then the rank of the 256 finalists. Same output.
#pragma once
#include <cstdlib>
namespace strata { namespace ink { namespace df2 {
__global__ void __launch_bounds__(512) k_df2_top16_merge_cmp(const float2* __restrict__ part, const float2* __restrict__ part_lse,
                                                         int n_chunks, int V, float cap, int32_t* __restrict__ cand_out,
                                                         float* __restrict__ tail_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)   // sm_80 kernel (STRATA_INK_CMP): never launched below sm_80
    __trap();
#else
    INK_PDL_WAIT();
    __shared__ float all_v[64 * kTopK];
    __shared__ int all_id[64 * kTopK];
    __shared__ float win_v[kTopK];
    __shared__ float m_all_sh, l_all_sh;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = blockIdx.x;
    const int n_cand = n_chunks * kTopK;
    const float2* src = part + (size_t)r * 64 * kTopK;
    int id0, id1;
    float v0, v1;
    auto load_slot = [&](int idx, float& vo, int& io) {
        if (idx < n_cand) {
            const float2 pr = src[idx];
            const int id = __float_as_int(pr.y);
            if (id >= 0 && id < V) { vo = pr.x; io = id; } else { vo = -INFINITY; io = 0x7fffffff; }
            all_v[idx] = vo;
            all_id[idx] = io;
        } else {
            vo = -INFINITY;
            io = 0x7fffffff;
        }
    };
    load_slot(tid, v0, id0);
    load_slot(tid + 512, v1, id1);
    if (warp == 15) {
        const float2* lr = part_lse + (size_t)r * 64;
        const int c0 = lane, c1 = lane + 32;
        const float2 p0 = c0 < n_chunks ? lr[c0] : make_float2(-INFINITY, 0.0f);
        const float2 p1 = c1 < n_chunks ? lr[c1] : make_float2(-INFINITY, 0.0f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.0f;
        if (isfinite(m_all)) {
            if (c0 < n_chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < n_chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) { m_all_sh = m_all; l_all_sh = l_all; }
    }
    __syncthreads();
    __shared__ float f_v[16 * kTopK];
    __shared__ int f_id[16 * kTopK], f_j[16 * kTopK];
    {   // the warp's top-16 over its P candidates (at most 2 per lane)
        const int P = (n_cand + 15) / 16;
        float cv[2]; int ci[2], cj[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int loc = lane + 32 * t, j = warp * P + loc;
            const bool ok = loc < P && j < n_cand;
            cv[t] = ok ? all_v[j] : -INFINITY; ci[t] = ok ? all_id[j] : 0x7fffffff; cj[t] = ok ? j : 0x7fffffff;
        }
        for (int k = 0; k < kTopK; ++k) {
            const bool s1 = df2_strict(cv[1], ci[1], cj[1], cv[0], ci[0], cj[0]);
            float bv = s1 ? cv[1] : cv[0]; int bi = s1 ? ci[1] : ci[0], bj = s1 ? cj[1] : cj[0];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o), oj = __shfl_xor_sync(0xffffffffu, bj, o);
                if (df2_strict(ov, oi, oj, bv, bi, bj)) { bv = ov; bi = oi; bj = oj; }
            }
            if (lane == 0) { f_v[warp * kTopK + k] = bv; f_id[warp * kTopK + k] = bi; f_j[warp * kTopK + k] = bj; }
#pragma unroll
            for (int t = 0; t < 2; ++t) if (cj[t] == bj) { cv[t] = -INFINITY; ci[t] = 0x7fffffff; cj[t] = 0x7fffffff; }
        }
    }
    __syncthreads();
    int32_t* out = cand_out + (size_t)r * 2 * kTopK;
    if (tid < 16 * kTopK) {
        const float mv = f_v[tid]; const int mi = f_id[tid], mj = f_j[tid];
        int rk = 0;
        for (int q = 0; q < 16 * kTopK; ++q) if (df2_strict(f_v[q], f_id[q], f_j[q], mv, mi, mj)) ++rk;
        if (rk < kTopK && mj < n_cand) { out[rk] = mi; out[kTopK + rk] = __float_as_int(mv); win_v[rk] = mv; }
    }
    __syncthreads();
    if (warp == 0) {
        const float m_all = m_all_sh;
        const float u = lane < kTopK ? win_v[lane] : -INFINITY;
        const float term = (isfinite(u) && isfinite(m_all)) ? __expf(df2_softcap(u, cap) - m_all) : 0.0f;
        const float s16 = warp_sum(term);
        if (lane == 0) {
            tail_out[2 * r] = m_all;
            tail_out[2 * r + 1] = fmaxf(0.0f, l_all_sh - s16);
        }
    }
#endif
}
}}}
