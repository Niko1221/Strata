// ncx_dsa_prefill.cuh - Cleanroom Milestone 3 DSA Prefill:
//   1. Fast deterministic 11+11+10-bit radix Top-K (k_topk_det_fast):
//      - 2048-bin Pass 1 with float4 coalesced loads + 256-thread parallel bin scan.
//      - In-SMEM candidate cache (<= 1024) + instant min==max tie short-circuit -> eliminates extra DRAM passes!
//      - 4-elem/thread ordered emit with 8x fewer __syncthreads() -> 100% deterministic ascending output through 512K, zero k_sort_topk_rows!
//   2. Whole-Row Prefill MQA (WHOLE_ROW=true, zero split-KV merge launch):
//      - sm_80+ CUDA: 4-warp D-split TC MQA (k_mqa_prefill_tc_w4): 128 threads/token, 32 acc regs/thread, 21 KiB SMEM -> 4 CTAs/SM = 8x higher occupancy!
//      - Portable HIP / sm<80 fallback: 16-warp shared-KV whole-row MQA (zero split-KV merge launch).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cstdlib>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <mma.h>
#endif

namespace ncx {
namespace dsapp {

__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
#if defined(STRATA_USE_HIP)
        const uint32_t n = __shfl_up(v, off, 32);
#else
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
#endif
        if (lane >= off) v += n;
    }
    return v;
}

// Warp sum of one uint32 per lane (full mask; caller keeps the warp converged).
__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Hand-rolled grid-wide barrier for the multi-block top-k (all G*T blocks must be resident).
// `counter` must be zeroed by the host before the launch; each barrier bumps the same monotonic
// counter and spins until it reaches phase * total. Writers __threadfence() before arriving.
__device__ __forceinline__ void ncx_grid_barrier(uint32_t* counter, uint32_t total, uint32_t phase) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1u);
        const volatile uint32_t* vp = counter;
        const uint32_t target = phase * total;
        while (*vp < target) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
            __nanosleep(32);
#endif
        }
        __threadfence();
    }
    __syncthreads();
}

// (a two-pass contiguous emit and warp-aggregated histogram atomics were both tried in
//  k_topk_det_fast and both lost: strided float4 reads are coalesced, per-thread contiguous
//  ranges are not; and __match_any_sync costs more than the plain shared atomicAdd saves.)

// Parallel 256-thread descending scan over N_BINS (1024 or 2048) histogram bins in SMEM.
template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                              uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

// Deterministic 11+11+10-bit radix Top-K: exact ascending index order, lowest-index tie-breaking, works up to 512K+.
// 1 block of 256 threads per query row; 17 KiB SMEM -> 4+ CTAs/SM.
__global__ void __launch_bounds__(256, 4) k_topk_det_fast(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];  // cached ordered keys for boundary bin when count <= 1024
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    // ---- Pass 1: 11 bits [31:21] (2048 bins), vectorized float4 loads ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1 = s_rem;
    uint32_t thresh = b1 << 21;
    uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        // ---- Pass 2: 11 bits [20:10] (2048 bins) + candidate cache (if b1_cnt <= 1024) + min/max short-circuit ----
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
        if (tid == 0) { s_ccnt = 0; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2 = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2 = s_rem;
            const uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
                __syncthreads();

                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();

                find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += 256) {
                        const uint32_t k = ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    // ---- Ordered Deterministic Emit: 1024 elements/chunk (4 per thread, 2 __syncthreads()/chunk!) ----
    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();

    for (int base = 0; base < kv_len; base += 1024) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();

        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();

        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

// ============================================================================================
// k_topk_det_fast_mb — multi-block variant of the exact 11+11+10-bit radix Top-K for SMALL T
// (decode / speculative verify). The single-block k_topk_det_fast runs ONE 256-thread block per
// row: ~8 warps of memory-level parallelism streaming a 534k*4B row 3-5 times, which is why
// dsa_topk measured 5.9-7.5 ms/token @534k depth (43-47% of the decode token) while dsa_mqa is
// 1.6%. Here G=16 blocks split each row and every scan runs parallel across the GPU; the phases
// are separated by a hand-rolled grid barrier (all G*T blocks resident at once -> T <= 4 only,
// caller gates pos_start >= topk so every row has kv_len > topk). Output is bitwise identical to
// k_topk_det_fast: same exact threshold, same ascending index order, same lowest-index tie rule
// (integer histograms/prefix sums are order-independent, so block scheduling cannot change them).
// Scratch: 4 rows * 5184 uint32 + 1 barrier counter (host zeroes the counter before each launch).
//   row layout: [0,2048) hist1  [2048,4096) hist2 (11-bit bins!)  [4096,5120) hist3
//               [5120,5136) gt[16]  [5136,5152) eq[16]  [5152,5168) state
// ============================================================================================
#define NCX_TOPK_MB_G 16
#define NCX_TOPK_MB_ROW_WORDS 5184
#define NCX_TOPK_MB_ROWS 4
#if !defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(256, 4) k_topk_det_fast_mb(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk,
    uint32_t* __restrict__ scratch, int Trows) {
    const int g = blockIdx.x;                       // slice index 0..G-1
    const int t = blockIdx.y;                       // query row
    const int G = gridDim.x;
    const uint32_t total = (uint32_t)(G * Trows);   // blocks in each grid barrier
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t* row_w = scratch + (size_t)t * NCX_TOPK_MB_ROW_WORDS;
    uint32_t* h1 = row_w;
    uint32_t* h2 = row_w + 2048;                    // 2048 bins: pass 2 is 11 bits [20:10]!
    uint32_t* h3 = row_w + 4096;
    uint32_t* gt_arr = row_w + 5120;
    uint32_t* eq_arr = row_w + 5136;
    uint32_t* stw = row_w + 5152;                   // [0] b1 [1] rem1 [2] cnt1 [3] b2 [4] rem2 [5] cnt2
                                                    // [6] b3 [7] rem3 [8] pref2 [9] thresh [10] need_ties
    uint32_t* counter = scratch + (size_t)NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;
    const float* s_row = scores + (size_t)t * stride;
    const int s0 = (int)((int64_t)kv_len * g / G);
    const int s1 = (int)((int64_t)kv_len * (g + 1) / G);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_out, s_ties, s_lim;

    // ---- phase 0: row g==0 zeroes this row's scratch ----
    if (g == 0) {
        for (int i = tid; i < NCX_TOPK_MB_ROW_WORDS; i += 256) row_w[i] = 0;
    }
    ncx_grid_barrier(counter, total, 1u);

    // ---- pass 1: bits [31:21] histogram of this slice ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h1[b], c); }
    ncx_grid_barrier(counter, total, 2u);

    // ---- pick bin 1 (g==0) ----
    if (g == 0) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = h1[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, bin, rem, cnt);
        if (tid == 0) { stw[0] = bin; stw[1] = rem; stw[2] = cnt; }
    }
    ncx_grid_barrier(counter, total, 3u);
    const uint32_t b1 = stw[0], rem1 = stw[1];

    // ---- pass 2: 11 bits [20:10] over keys with top-11 == b1 (2048 bins!) ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h2[b], c); }
    ncx_grid_barrier(counter, total, 4u);
    if (g == 0) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = h2[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<2048>(s_hist, s_grp, tid, rem1, bin, rem, cnt);
        if (tid == 0) { stw[3] = bin; stw[4] = rem; stw[5] = cnt; stw[8] = (b1 << 21) | (bin << 10); }
    }
    ncx_grid_barrier(counter, total, 5u);
    const uint32_t pref2 = stw[8], rem2 = stw[4];

    // ---- pass 3: low 10 bits over keys with top-22 == pref2 ----
    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();
    for (int b = tid; b < 1024; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h3[b], c); }
    ncx_grid_barrier(counter, total, 6u);
    if (g == 0) {
        for (int b = tid; b < 1024; b += 256) s_hist[b] = h3[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<1024>(s_hist, s_grp, tid, rem2, bin, rem, cnt);
        if (tid == 0) { stw[6] = bin; stw[7] = rem; stw[9] = pref2 | bin; stw[10] = rem; }
    }
    ncx_grid_barrier(counter, total, 7u);
    const uint32_t thresh = stw[9], need_ties = stw[10];

    // ---- count phase: per-slice gt / eq ----
    uint32_t lgt = 0, leq = 0;
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if (k > thresh) ++lgt;
        else if (k == thresh) ++leq;
    }
    lgt = warp_sum_u32(lgt);
    leq = warp_sum_u32(leq);
    if (lane == 0) { s_wgt[warp] = lgt; s_weq[warp] = leq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t sg_ = 0, se_ = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sg_ += s_wgt[w]; se_ += s_weq[w]; }
        gt_arr[g] = sg_;
        eq_arr[g] = se_;
    }
    ncx_grid_barrier(counter, total, 8u);

    // ---- each block computes its own output offset + global eq rank before its slice ----
    if (tid == 0) {
        uint32_t eq_before = 0, out_before = 0;
        for (int hh = 0; hh < g; ++hh) {
            const uint32_t eh = eq_arr[hh];
            uint32_t acc = 0;
            if (eq_before < need_ties) {
                const uint32_t room = need_ties - eq_before;
                acc = (eh < room) ? eh : room;
            }
            eq_before += eh;
            out_before += gt_arr[hh] + acc;
        }
        uint32_t acc_g = 0;
        if (eq_before < need_ties) {
            const uint32_t room = need_ties - eq_before;
            acc_g = (eq_arr[g] < room) ? eq_arr[g] : room;
        }
        s_out = out_before;
        s_ties = eq_before;
        s_lim = out_before + gt_arr[g] + acc_g;
    }
    __syncthreads();

    // ---- emit this slice (same chunked ordered logic as k_topk_det_fast) ----
    uint32_t cur_ties = s_ties, cur_out = s_out;
    const uint32_t lim = s_lim;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);   // row t>0 is 16B-aligned only if stride % 4 == 0!
    const int base_lo = s0 & ~3;                    // 4-aligned so the bulk float4 loads stay aligned
    for (int base = base_lo; base < s1; base += 1024) {
        if (cur_out >= lim) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 >= s0 && j0 + 3 < s1) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int j = j0 + m;
                if (j >= s0 && j < s1) {
                    const uint32_t k = ord_u32(__ldg(s_row + j));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();
        uint32_t eq_before_c = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before_c += s_weq[w];
        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before_c;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();
        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
        cur_ties = s_ties;
        cur_out = s_out;
    }
}
#endif

// ============================================================================================
// k_topk_det_fast_nt<NT> — same exact 11+11+10-bit radix Top-K as k_topk_det_fast, bitwise same
// selection (32-bit threshold, ascending index order, lowest-index tie rule), but parameterised
// on the block size. Why: the 256-thread kernel is per-block latency-bound at long ctx (8 warps
// streaming a 534k*4B row 3-5 times ~ 0.73 ms/row), and PREFILL (T=2048 rows) can never use the
// grid-barrier multi-block kernel (no co-residency), so pack more warps into the block instead:
// NT=512/1024 -> 16/32 warps of memory-level parallelism, launched as <<<T, NT>>>.
// Always runs all 3 passes (no short-circuit shortcuts) and uses a parallel block-scan find_bin
// so the tid==0 serial bin search never becomes the bottleneck at 1024 threads.
// Selected by env NCX_TOPK_NT=512|1024 (default: original 256-thread k_topk_det_fast).
// ============================================================================================
template <int NT>
__device__ __forceinline__ uint32_t ncx_block_excl_scan(uint32_t v, uint32_t* s_wsum, uint32_t* s_wpre,
                                                         int lane, int warp) {
    constexpr int NW = NT / 32;
    const uint32_t inc = warp_inc_scan(v, lane);
    if (lane == 31) s_wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const uint32_t wv = (lane < NW) ? s_wsum[lane] : 0u;
        const uint32_t winc = warp_inc_scan(wv, lane);
        if (lane < NW) s_wpre[lane] = winc - wv;
    }
    __syncthreads();
    return s_wpre[warp] + (inc - v);
}

// Parallel descending bin search: every thread owns BPT consecutive bins; the one whose group
// contains rem_in walks its BPT bins and writes bin/rem/cnt into shared.
template <int N_BINS, int NT>
__device__ __forceinline__ void find_bin_nt(const uint32_t* s_hist, uint32_t* s_wsum, uint32_t* s_wpre,
                                            int tid, int lane, int warp, uint32_t rem_in,
                                            uint32_t* out_bin, uint32_t* out_rem, uint32_t* out_cnt) {
    constexpr int BPT = N_BINS / NT;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    const uint32_t pre = ncx_block_excl_scan<NT>(gsum, s_wsum, s_wpre, lane, warp);
    if (gsum > 0u && pre < rem_in && rem_in <= pre + gsum) {
        uint32_t rem = rem_in - pre;
        uint32_t chosen = (uint32_t)b_hi;
        #pragma unroll
        for (int k = 0; k < BPT; ++k) {
            const uint32_t c = s_hist[b_hi - k];
            if (c >= rem) { chosen = (uint32_t)(b_hi - k); break; }
            rem -= c;
        }
        *out_bin = chosen;
        *out_rem = rem;
        *out_cnt = s_hist[chosen];
    }
}

#if !defined(STRATA_USE_HIP)
template <int NT>
__global__ void k_topk_det_fast_nt(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int NW = NT / 32;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += NT) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[NW], s_wpre[NW];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_ties, s_out;
    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);

    // ---- pass 1: bits [31:21] ----
    for (int b = tid; b < 2048; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<2048, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, (uint32_t)topk, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t b1 = s_bin, rem1 = s_rem;

    // ---- pass 2: 11 bits [20:10] over keys with top-11 == b1 (2048 bins) ----
    for (int b = tid; b < 2048; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            if ((k0 >> 21) == b1) atomicAdd(&s_hist[(k0 >> 10) & 0x7FFu], 1u);
            if ((k1 >> 21) == b1) atomicAdd(&s_hist[(k1 >> 10) & 0x7FFu], 1u);
            if ((k2 >> 21) == b1) atomicAdd(&s_hist[(k2 >> 10) & 0x7FFu], 1u);
            if ((k3 >> 21) == b1) atomicAdd(&s_hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<2048, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, rem1, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t b2 = s_bin, rem2 = s_rem;
    const uint32_t pref2 = (b1 << 21) | (b2 << 10);

    // ---- pass 3: low 10 bits over keys with top-22 == pref2 ----
    for (int b = tid; b < 1024; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            if ((k0 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k0 & 0x3FFu], 1u);
            if ((k1 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k1 & 0x3FFu], 1u);
            if ((k2 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k2 & 0x3FFu], 1u);
            if ((k3 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k3 & 0x3FFu], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<1024, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, rem2, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t thresh = pref2 | s_bin, need_ties = s_rem;

    // ---- ordered deterministic emit, 4*NT elements/chunk (same rules as k_topk_det_fast) ----
    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();
    for (int base = 0; base < kv_len; base += NT * 4) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_wsum[warp] = eq_inc;
        __syncthreads();
        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) eq_before += s_wsum[w];
        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wpre[warp] = sel_inc;
        __syncthreads();
        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) out_pos += s_wpre[w];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) { teq += s_wsum[w]; tsel += s_wpre[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}
#endif

#if !defined(STRATA_USE_HIP)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using Mqa16 = __nv_bfloat16;
__device__ __forceinline__ Mqa16 mqa_f2(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float mqa_2f(Mqa16 x) { return __bfloat162float(x); }
__device__ __forceinline__ uint32_t mqa_pack16(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x)) |
           ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(y)) << 16);
}
__device__ __forceinline__ uint32_t mqa_load_q2(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
#else
using Mqa16 = __half;
__device__ __forceinline__ Mqa16 mqa_f2(float x) { return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float mqa_2f(Mqa16 x) { return __half2float(x); }
__device__ __forceinline__ uint32_t mqa_pack16(float x, float y) {
    return (uint32_t)__half_as_ushort(mqa_f2(x)) | ((uint32_t)__half_as_ushort(mqa_f2(y)) << 16);
}
__device__ __forceinline__ uint32_t mqa_load_q2(const __nv_bfloat16* p) {
    return mqa_pack16(__bfloat162float(p[0]), __bfloat162float(p[1]));
}
#endif

__device__ __forceinline__ void mqa_mma_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)x; (void)a; (void)b0; (void)b1;
#endif
}

// High-throughput 64x64 4-warp BF16 mma.sync DSA indexer score kernel (sm_80+).
// 1 CTA (128 threads = 4 warps) computes a 64(Q) x 64(K) tile across all idx_heads (<=8) in registers:
//   - Loads K[64, 128] ONCE into SMEM (2x-4x less K DRAM bandwidth vs 32x32 WMMA).
//   - Accumulates sum_h w_h * relu(q_h . k) purely in registers (zero s_dot/s_tot SMEM round-trips!).
//   - Uses cp.async.cg 16-byte transfers. SMEM = 34.8 KiB -> 2+ CTAs/SM.
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_fast(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;  // 128 + 8 bf16 padding -> bank-conflict-free uint32 loads
    const int j0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];

    if (tid < 64) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+63, 0..127] ONCE via cp.async (64 * 16 = 1024 16B vectors = 8 per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)(j0 + min(jr, max(jc - 1, 0))) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(jr < jc ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int lim0 = pos_start + t0 + qr0;
    const int lim1 = pos_start + t0 + qr1;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = j0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            if (col0 <= lim0) scores[(size_t)(t0 + qr0) * score_stride + col0] = tot[n][0];
            if (col1 <= lim0) scores[(size_t)(t0 + qr0) * score_stride + col1] = tot[n][1];
        }
        if (qr1 < tc) {
            if (col0 <= lim1) scores[(size_t)(t0 + qr1) * score_stride + col0] = tot[n][2];
            if (col1 <= lim1) scores[(size_t)(t0 + qr1) * score_stride + col1] = tot[n][3];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t mqa_pack_bf16(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x)) |
           ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(y)) << 16);
}

// Whole-Row 4-Warp D-Split TC MQA Prefill (WHOLE_ROW=true, zero split-KV merge launch, sm_75+ with BF16/Q8_0/Q4_0 KV).
// KvFmt: 0 = BF16, 1 = Q8_0 (272 B/tok), 2 = Q4_0 (144 B/tok).
// 1 CTA (128 threads = 4 warps) per token (all 16 Q heads); 21 KiB SMEM -> 3 CTAs/SM on sm_75 (64 KiB carveout), 4 CTAs/SM on sm_80+.
template <bool Sparse, int KvFmt>
__global__ void __launch_bounds__(128, 4) k_mqa_prefill_tc_w4(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int STRIDE = 264;
    __shared__ __align__(16) Mqa16 sm_k[16][STRIDE];
    __shared__ __align__(16) Mqa16 sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][16];

    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;
    const int q_base = tok * H;
    const int kv_len = Sparse ? top : (pos + tok + 1);
    const int32_t* sp_row = Sparse ? (idx + (size_t)tok * top) : nullptr;

    uint32_t qreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_base + ks * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qreg[ks][j] = mqa_load_q2(
                q + (size_t)(q_base + r + (j & 1) * 8) * 256 + d0 + 2 * c + (j >> 1) * 8);
        }
    }

    auto stage_kv = [&](int offset, Mqa16 (&dst)[16][STRIDE], const void* src_raw) {
        if constexpr (KvFmt == 0) {
            const __nv_bfloat16* src_base = reinterpret_cast<const __nv_bfloat16*>(src_raw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = tid + it * 128;
                const int row = j >> 5;
                const int col8 = (j & 31) * 8;
                const int i = offset + row;
                const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&dst[row][col8]);
                const __nv_bfloat16* src = src_base + (size_t)max(p, 0) * 256 + col8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(p < 0 ? 0 : 16));
            }
            asm volatile("cp.async.commit_group;");
#else
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = tid + it * 128;
                const int row = j >> 5;
                const int col8 = (j & 31) * 8;
                const int i = offset + row;
                const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
                if (p >= 0) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(src_base + (size_t)p * 256 + col8);
                    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
                    Mqa16 tmp[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = mqa_f2(__bfloat162float(bp[e]));
                    *reinterpret_cast<uint4*>(&dst[row][col8]) = *reinterpret_cast<const uint4*>(tmp);
                } else {
                    *reinterpret_cast<uint4*>(&dst[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#endif
        } else if constexpr (KvFmt == 1) {
            // Q8_0: 16 rows x 8 blocks of 32 elems = 128 blocks -> 1 block per thread
            const int row = tid >> 3;
            const int blk = tid & 7;
            const int i = offset + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            Mqa16* out_row = &dst[row][blk * 32];
            if (p >= 0) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(src_raw) + (size_t)p * 272u + (size_t)blk * 34u;
                const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    Mqa16 tmp[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = mqa_f2(sc * (float)qs[g * 8 + e]);
                    *reinterpret_cast<uint4*>(out_row + g * 8) = *reinterpret_cast<const uint4*>(tmp);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(out_row + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            // Q4_0: 16 rows x 8 blocks of 32 elems = 128 blocks -> 1 block per thread
            const int row = tid >> 3;
            const int blk = tid & 7;
            const int i = offset + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            Mqa16* out_row = &dst[row][blk * 32];
            if (p >= 0) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(src_raw) + (size_t)p * 144u + (size_t)blk * 18u;
                const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
                const uint8_t* qs = bp + 2;
                Mqa16 lo_arr[16], hi_arr[16];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const uint8_t b = qs[e];
                    lo_arr[e] = mqa_f2(sc * (float)((int)(b & 0xFu) - 8));
                    hi_arr[e] = mqa_f2(sc * (float)((int)(b >> 4) - 8));
                }
                *reinterpret_cast<uint4*>(out_row + 0)  = *reinterpret_cast<const uint4*>(lo_arr + 0);
                *reinterpret_cast<uint4*>(out_row + 8)  = *reinterpret_cast<const uint4*>(lo_arr + 8);
                *reinterpret_cast<uint4*>(out_row + 16) = *reinterpret_cast<const uint4*>(hi_arr + 0);
                *reinterpret_cast<uint4*>(out_row + 24) = *reinterpret_cast<const uint4*>(hi_arr + 8);
            } else {
                #pragma unroll
                for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(out_row + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[8][4] = {};
    float m[2] = {-3.402823466e+38f, -3.402823466e+38f};
    float s[2] = {0.0f, 0.0f};

    stage_kv(0, sm_k, k);
    for (int tile = 0; tile < kv_len; tile += 16) {
        stage_kv(tile, sm_v, v);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        __syncthreads();

        float zp[2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_base + ks * 16;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_k[r + j * 8][d0 + 2 * c]);
                mqa_mma_bf16(zp[j], qreg[ks], kp[0], kp[4]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;
            float zv[4];
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const int p = tile + col;
                const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
                float val = sm_qk[0][qh][col] + sm_qk[1][qh][col] + sm_qk[2][qh][col] + sm_qk[3][qh][col];
                val = ok ? (val * 0.0625f) : -3.402823466e+38f;
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = (zv[j * 2] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2] - mx);
                float y = (zv[j * 2 + 1] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
                den += x + y;
                hi[j * 2 + u] = mqa_pack16(x, y);
                lo[j * 2 + u] = mqa_pack16(
                    x - mqa_2f(mqa_f2(x)),
                    y - mqa_2f(mqa_f2(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        if (tile + 16 < kv_len) {
            stage_kv(tile + 16, sm_k, k);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm_v[lane & 15][d_base + j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            mqa_mma_bf16(acc[j], hi, v0, v1);
            mqa_mma_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = q_base + r + (i >> 1) * 8;
            const size_t d = (size_t)th * 256 + d_base + j * 8 + c * 2 + (i & 1);
            const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
            o[d] = __float2bfloat16_rn(y);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
#else  // STRATA_USE_HIP

// Wave32 BF16 WMMA helpers for RDNA3/3.5 (gfx11*) and RDNA4 (gfx12*).
typedef __bf16 dsa_b16 __attribute__((ext_vector_type(16)));
typedef __bf16 dsa_b8  __attribute__((ext_vector_type(8)));
typedef float  dsa_f8  __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
#define NCX_DSA_HAS_WMMA 12
__device__ __forceinline__ dsa_b8 dsa_load_b8(const uint16_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    dsa_b8 r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b8 a, dsa_b8 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return hi * 8 + i; }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define NCX_DSA_HAS_WMMA 11
__device__ __forceinline__ dsa_b16 dsa_load_b16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(dsa_b16, w);
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b16 a, dsa_b16 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return 2 * i + hi; }
#else
#define NCX_DSA_HAS_WMMA 0
#endif

inline int dsa_hip_arch_gen() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    const int idx = dev & 15;
    static int gens[16] = {};
    if (gens[idx] != 0) return gens[idx] > 0 ? gens[idx] : 0;
    hipDeviceProp_t prop{};
    int gval = -1;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.gcnArchName) {
        const char* g = prop.gcnArchName;
        if (g[0] == 'g' && g[1] == 'f' && g[2] == 'x') {
            if (g[3] == '1' && g[4] == '2') gval = 12;
            else if (g[3] == '1' && g[4] == '1') gval = 11;
            else if (g[3] == '1' && g[4] == '0') gval = 10;
        }
    }
    gens[idx] = gval;
    return gval > 0 ? gval : 0;
}

// High-throughput 32(Q) x 64(K) 4-warp Wave32 BF16 WMMA DSA indexer score kernel (gfx11 & gfx12).
// - 2 Q-warps x 2 K-warps (128 threads/CTA): 100% warp utilization even at dyn_tile == 32!
// - Loads K[64, 128] ONCE into LDS and reuses across all idx_heads (4x) and 32 Q rows.
// - Grid ordering: blockIdx.x = Q-tile, blockIdx.y = K-tile so concurrent CUs share the same K-tile in L2/MALL!
// - LDS = 27.1 KiB -> 2 CTAs/CU; ~48 VGPRs/thread -> 0 spills.
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;   // 0..1 (16 Q rows each)
    const int wk = wid & 1;    // 0..1 (32 K cols each = 2 x 16)
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+63, 0..127] ONCE into LDS (64 * 16 = 1024 uint4 = 8 per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint4 v = (jr < jc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int h = 0; h < idx_heads; ++h) {
        // Load Q_h[t0..t0+31, 0..127] (32 * 16 = 512 uint4 = 4 per thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();

        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int col0 = j0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = scores + (size_t)(t0 + qr) * score_stride;
            if (col0 <= lim) srow[col0] = tot0[i];
            if (col1 <= lim) srow[col1] = tot1[i];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// Whole-Row 4-Warp D-Split Wave32 BF16 WMMA MQA Prefill (gfx11 & gfx12, hi+lo softmax precision).
// 1 CTA (128 threads = 4 warps) per token (all 16 Q heads, D = 256 -> 64 dims/warp = 4 WMMA tiles).
// LDS ~ 21.7 KiB -> 3 CTAs/CU (= 12 waves/CU). Zero split-KV merge launch.
template <bool Sparse>
__global__ void __launch_bounds__(128, 3) k_mqa_prefill_hip_wmma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int STRIDE = 264;
    __shared__ __align__(16) uint16_t sm_k[16][STRIDE];
    __shared__ __align__(16) uint16_t sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][17];
#if NCX_DSA_HAS_WMMA == 11
    __shared__ __align__(16) uint16_t sm_p_hi[16][16];
    __shared__ __align__(16) uint16_t sm_p_lo[16][16];
#endif
    __shared__ float sm_m[16];
    __shared__ float sm_s[16];
    __shared__ float sm_sc[16];

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int d_base = wid * 64;
    const int q_base = tok * H;
    const int kv_len = Sparse ? top : (pos + tok + 1);
    const int32_t* sp_row = Sparse ? (idx + (size_t)tok * top) : nullptr;

    if (tid < 16) {
        sm_m[tid] = -3.402823466e+38f;
        sm_s[tid] = 0.0f;
    }

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q + (size_t)(q_base + l16) * 256 + d_base);
#if NCX_DSA_HAS_WMMA == 12
    dsa_b8 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b8(q_ptr + ks * 16 + hi * 8);
#else
    dsa_b16 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b16(q_ptr + ks * 16);
#endif

    dsa_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = dsa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int tile = 0; tile < kv_len; tile += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 128;
            const int row = j >> 5;
            const int col8 = (j & 31) * 8;
            const int i = tile + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            *reinterpret_cast<uint4*>(&sm_k[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(k + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(v + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // QK^T via wmma(A = K[16 kv, 64 d], B = Q[16 head, 64 d]) -> zp[i] = dot(kv = wmma_row(hi, i), head = l16)
        dsa_f8 zp = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if NCX_DSA_HAS_WMMA == 12
            const dsa_b8 kf = dsa_load_b8(&sm_k[l16][d_base + ks * 16 + hi * 8]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#else
            const dsa_b16 kf = dsa_load_b16(&sm_k[l16][d_base + ks * 16]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_qk[wid][l16][dsa_wmma_row(hi, i)] = zp[i];
        }
        __syncthreads();

        // Online softmax per head h = l16 (1 single xor-16 shuffle combines hi=0 and hi=1!)
        float zv[8];
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kv = dsa_wmma_row(hi, i);
            const int p = tile + kv;
            const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
            const float val = sm_qk[0][l16][kv] + sm_qk[1][l16][kv] + sm_qk[2][l16][kv] + sm_qk[3][l16][kv];
            zv[i] = ok ? (val * 0.0625f) : -3.402823466e+38f;
            mx = fmaxf(mx, zv[i]);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float prev_m = sm_m[l16];
        const float new_m = fmaxf(prev_m, mx);
        const float sc = (prev_m <= -3.0e38f) ? 0.0f : __expf(prev_m - new_m);
        float ex[8];
        float den = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ex[i] = (zv[i] <= -3.0e38f) ? 0.0f : __expf(zv[i] - new_m);
            den += ex[i];
        }
        den += __shfl_xor(den, 16, 32);
        if (wid == 0 && hi == 0) {
            sm_m[l16] = new_m;
            sm_s[l16] = fmaf(sm_s[l16], sc, den);
            sm_sc[l16] = sc;
        }

#if NCX_DSA_HAS_WMMA == 12
        // On gfx12, lane (hi, l16) ALREADY holds ex[0..7] = P[head = l16, kv = 8*hi + (0..7)] -> exact A fragment!
        uint16_t phi_u[8], plo_u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 b_hi = __float2bfloat16_rn(ex[i]);
            const __nv_bfloat16 b_lo = __float2bfloat16_rn(ex[i] - __bfloat162float(b_hi));
            phi_u[i] = __bfloat16_as_ushort(b_hi);
            plo_u[i] = __bfloat16_as_ushort(b_lo);
        }
        dsa_b8 p_hi, p_lo;
        __builtin_memcpy(&p_hi, phi_u, 16);
        __builtin_memcpy(&p_lo, plo_u, 16);
#else
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kv = 2 * i + hi;
                const __nv_bfloat16 b_hi = __float2bfloat16_rn(ex[i]);
                const __nv_bfloat16 b_lo = __float2bfloat16_rn(ex[i] - __bfloat162float(b_hi));
                sm_p_hi[l16][kv] = __bfloat16_as_ushort(b_hi);
                sm_p_lo[l16][kv] = __bfloat16_as_ushort(b_lo);
            }
        }
#endif
        __syncthreads();

        float sc_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc_r[i] = sm_sc[dsa_wmma_row(hi, i)];

#if NCX_DSA_HAS_WMMA == 11
        const dsa_b16 p_hi = dsa_load_b16(&sm_p_hi[l16][0]);
        const dsa_b16 p_lo = dsa_load_b16(&sm_p_lo[l16][0]);
#endif
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_col = d_base + j * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= sc_r[i];
#if NCX_DSA_HAS_WMMA == 12
            uint16_t vu[8];
            #pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) vu[k_i] = sm_v[hi * 8 + k_i][d_col];
            dsa_b8 vf;
            __builtin_memcpy(&vf, vu, 16);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#else
            uint16_t vu[16];
            #pragma unroll
            for (int k_i = 0; k_i < 16; ++k_i) vu[k_i] = sm_v[k_i][d_col];
            dsa_b16 vf;
            __builtin_memcpy(&vf, vu, 32);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = dsa_wmma_row(hi, i);
        const float inv_s = (sm_s[h] > 0.0f) ? (1.0f / sm_s[h]) : 0.0f;
        __nv_bfloat16* orow = o + (size_t)(q_base + h) * 256 + d_base + l16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            orow[j * 16] = __float2bfloat16_rn(acc[j][i] * inv_s);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
#endif  // !STRATA_USE_HIP

// Portable Whole-Row Prefill MQA (WHOLE_ROW=true, zero split-KV merge launch) for HIP and sm < 80.
__global__ void __launch_bounds__(512, 2) k_mqa_prefill_whole_row_portable(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, __nv_bfloat16* __restrict__ out,
    int pos_start, int n_heads) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int th = t * n_heads + wid;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (size_t)t * topk) : nullptr;

    __shared__ __align__(16) uint4 s_k[8][32];
    __shared__ __align__(16) uint4 s_v[8][32];

    const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)th * 256 + lane * 8);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * 0.0625f;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a[8] = {};

    const int is_v = tid >> 8;
    const int ld_tk = (tid >> 5) & 7;
    const int ld_d8 = tid & 31;

    for (int base = 0; base < kv_len; base += 8) {
        const int cnt = min(8, kv_len - base);
        int kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? sp_row[base + ld_tk] : (base + ld_tk);
        if (kv_pos >= 0) {
            if (!is_v) s_k[ld_tk][ld_d8] = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv_pos * 256 + ld_d8 * 8);
            else s_v[ld_tk][ld_d8] = *reinterpret_cast<const uint4*>(v_cache + (size_t)kv_pos * 256 + ld_d8 * 8);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sp_row ? sp_row[base + tk] : (base + tk);
            if (p < 0) continue;
            const uint4 kb = s_k[tk][lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kb);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], __bfloat162float(kp[i]), dot);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float nm = fmaxf(m_max, dot);
            const float alpha = (m_max <= -3.0e38f) ? 0.0f : expf(m_max - nm);
            const float pr = expf(dot - nm);

            const uint4 vb = s_v[tk][lane];
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vb);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], alpha, pr * __bfloat162float(vp[i]));
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16 ob[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(a[i] * inv_l);
    *reinterpret_cast<uint4*>(out + (size_t)th * 256 + lane * 8) = *reinterpret_cast<const uint4*>(ob);
}

// Multi-token decode/verify window DSA indexer scorer (2 <= T <= 8, idx_dim=128, idx_heads=4; #11642).
// Reads each idx_k_cache[j] row ONCE across all T tokens in the window (2x-8x less DRAM traffic at 64K-1M context).
// A key takes 16 threads x 8 values, as in k_dsa_indexer_scores_vec (T = 1): the same sums in the same order, and half the
// threads and one shuffle less per dot product than 32 x 4, which cost more than the saved reads at T = 2..4 on sm_86.
template <int TW>
__global__ void __launch_bounds__(128, 4) k_dsa_indexer_scores_window(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, float w_scale) {
    __shared__ uint4 sQ[TW][4][16];  // 8 bf16 a vector, 128 values a head
    __shared__ float sW[TW][4];

    const int tid = threadIdx.x;
    const int key = tid >> 4;    // 0..7: the block's 8 keys
    const int lane = tid & 15;   // 16 lanes x 8 values

    for (int i = tid; i < T * 64; i += 128)
        sQ[i >> 6][(i >> 4) & 3][i & 15] = __ldg(reinterpret_cast<const uint4*>(q_idx) + i);
    if (tid < T * 4) sW[tid >> 2][tid & 3] = __bfloat162float(w_idx[tid]) * w_scale;
    __syncthreads();

    const int j = static_cast<int>(blockIdx.x) * 8 + key;
    const bool valid = j < pos_start + T;  // two keys share a warp: a thread past the end still takes part in the shuffles
    const uint4 kv = valid ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (size_t)j * 128) + lane) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv);
    float k[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) k[i] = __bfloat162float(kp[i]);

    #pragma unroll
    for (int t = 0; t < TW; ++t) {
        if (t >= T) break;
        float acc = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint4 qv = sQ[t][h][lane];
            const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
            float d = __bfloat162float(qp[0]) * k[0] + __bfloat162float(qp[1]) * k[1]
                    + __bfloat162float(qp[2]) * k[2] + __bfloat162float(qp[3]) * k[3]
                    + __bfloat162float(qp[4]) * k[4] + __bfloat162float(qp[5]) * k[5]
                    + __bfloat162float(qp[6]) * k[6] + __bfloat162float(qp[7]) * k[7];
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            acc = fmaf(sW[t][h], fmaxf(0.0f, d), acc);
        }
        if (lane == 0 && j <= pos_start + t) scores[(size_t)t * score_stride + j] = acc;
    }
}

#if !defined(STRATA_USE_HIP)
// ---- #12075 Exact Stride-8 Filtered Deep-Context 64x64 mma.sync Indexer + Ordered Top-K (CUDA sm_80+) ----
// Stage 1: Score every 8th key (j = 0, 8, 16, ...) into coarse_scores[t, c] (8x less compute & score memory;
// expected Stage-2 candidates = 8 * 2048 = 16,384 << cand_cap = 32,768 -> 0% overflow across 512-row batches!).
__global__ void __launch_bounds__(128, 2) k_dsa_coarse_scores_cuda(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ coarse_scores,
    int pos_start, int T, int n_coarse, int max_kv, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;
    const int c0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || c0 >= n_coarse) return;
    const int cc = min(64, n_coarse - c0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];

    if (tid < 64) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int key_pos = (c0 + jr) * 8;
        const bool ok = (jr < cc) && (key_pos < max_kv);
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)min(key_pos, max(max_kv - 1, 0)) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(ok ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int lim0 = pos_start + t0 + qr0;
    const int lim1 = pos_start + t0 + qr1;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = c0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            float* srow = coarse_scores + (size_t)(t0 + qr0) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 8 <= lim0) ? tot[n][0] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 8 <= lim0) ? tot[n][1] : -3.402823466e+38f;
        }
        if (qr1 < tc) {
            float* srow = coarse_scores + (size_t)(t0 + qr1) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 8 <= lim1) ? tot[n][2] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 8 <= lim1) ? tot[n][3] : -3.402823466e+38f;
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)coarse_scores;
    (void)pos_start; (void)T; (void)n_coarse; (void)max_kv; (void)idx_heads; (void)w_scale;
#endif
}

// Stage 2 (CUDA sm_80+): Exact 64x64 mma.sync scan (identical math to k_dsa_indexer_scores_fast) emitting ONLY
// keys with ord_u32(score) >= tau_ord[t] into compact (cand_idx, cand_ord) lists. Keeps 64x64 TC scoring active through 1M+
// while eliminating 98%+ of score-matrix DRAM traffic!
__global__ void __launch_bounds__(128, 2) k_dsa_scores_filter_cuda(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ tau_ord,
    uint32_t* __restrict__ cand_idx,
    uint32_t* __restrict__ cand_ord,
    uint32_t* __restrict__ cand_cnts,
    int cand_cap, int pos_start, int T, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;
    const int j0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];
    __shared__ uint32_t sTau[64];

    if (tid < 64) {
        sTau[tid] = (tid < tc) ? tau_ord[t0 + tid] : 0xFFFFFFFFu;
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)(j0 + min(jr, max(jc - 1, 0))) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(jr < jc ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int row0 = t0 + qr0;
    const int row1 = t0 + qr1;
    const int lim0 = pos_start + row0;
    const int lim1 = pos_start + row1;
    const uint32_t tau0 = (qr0 < tc) ? sTau[qr0] : 0xFFFFFFFFu;
    const uint32_t tau1 = (qr1 < tc) ? sTau[qr1] : 0xFFFFFFFFu;
    auto emit_cand = [&](int row_i, int col, int lim, uint32_t tau, float score) {
        if (col > lim) return;
        const uint32_t ov = ord_u32(score);
        if (ov >= tau) {
            const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
            if ((int)p < cand_cap) {
                cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col;
                cand_ord[(size_t)row_i * cand_cap + p] = ov;
            }
        }
    };
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = j0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            emit_cand(row0, col0, lim0, tau0, tot[n][0]);
            emit_cand(row0, col1, lim0, tau0, tot[n][1]);
        }
        if (qr1 < tc) {
            emit_cand(row1, col0, lim1, tau1, tot[n][2]);
            emit_cand(row1, col1, lim1, tau1, tot[n][3]);
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)tau_ord;
    (void)cand_idx; (void)cand_ord; (void)cand_cnts; (void)cand_cap;
    (void)pos_start; (void)T; (void)idx_heads; (void)w_scale;
#endif
}
#endif  // !STRATA_USE_HIP

#if defined(STRATA_USE_HIP)
// ---- #11642 Exact Stride-16 Filtered Deep-Context WMMA Indexer + Ordered Top-K (gfx11 & gfx12) ----
// Stage 1: Score every 16th key (j = 0, 16, 32, ...) into coarse_scores[t, c] (16x less work).
__global__ void __launch_bounds__(128, 2) k_dsa_coarse_scores_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ coarse_scores,
    int pos_start, int T, int n_coarse, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int c0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || c0 >= n_coarse) return;
    const int cc = min(64, n_coarse - c0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;
    const int wk = wid & 1;
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int key_pos = (c0 + jr) * 16;
        const uint4 v = (jr < cc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)key_pos * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();
        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    const int col0 = c0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = coarse_scores + (size_t)(t0 + qr) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 16 <= lim) ? tot0[i] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 16 <= lim) ? tot1[i] : -3.402823466e+38f;
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)coarse_scores;
    (void)pos_start; (void)T; (void)n_coarse; (void)idx_heads; (void)w_scale;
#endif
}

// Stage 2: Full WMMA score scan emitting ONLY keys with ord_u32(score) >= tau_ord[t] into compact candidate lists.
// Eliminates writing 98%+ of the score matrix to DRAM at 128K-1M context!
__global__ void __launch_bounds__(128, 2) k_dsa_scores_filter_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ tau_ord,
    uint32_t* __restrict__ cand_idx,
    uint32_t* __restrict__ cand_ord,
    uint32_t* __restrict__ cand_cnts,
    int cand_cap, int pos_start, int T, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;
    const int wk = wid & 1;
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];
    __shared__ uint32_t sTau[32];

    if (tid < 32) {
        sTau[tid] = (tid < tc) ? tau_ord[t0 + tid] : 0xFFFFFFFFu;
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint4 v = (jr < jc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();
        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int col0 = j0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int row_i = t0 + qr;
            const int lim = pos_start + row_i;
            const uint32_t tau = sTau[qr];
            const uint32_t o0 = ord_u32(tot0[i]);
            const uint32_t o1 = ord_u32(tot1[i]);
            if (col0 <= lim && o0 >= tau) {
                const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
                if ((int)p < cand_cap) {
                    cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col0;
                    cand_ord[(size_t)row_i * cand_cap + p] = o0;
                }
            }
            if (col1 <= lim && o1 >= tau) {
                const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
                if ((int)p < cand_cap) {
                    cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col1;
                    cand_ord[(size_t)row_i * cand_cap + p] = o1;
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)tau_ord;
    (void)cand_idx; (void)cand_ord; (void)cand_cnts; (void)cand_cap;
    (void)pos_start; (void)T; (void)idx_heads; (void)w_scale;
#endif
}
#endif  // STRATA_USE_HIP

// Stage 1b (portable CUDA + HIP): Exact 11+11+10-bit radix lower bound tau[t] = topk-th largest coarse score.
__global__ void __launch_bounds__(256) k_dsa_coarse_bound(
    const float* __restrict__ coarse_scores, int n_coarse, int coarse_stride, int pos_start, int topk,
    uint32_t* __restrict__ tau_ord_out, uint32_t* __restrict__ cand_cnts) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int valid = min(n_coarse, (pos_start + t) / coarse_stride + 1);
    if (tid == 0) cand_cnts[t] = 0u;
    if (valid <= topk) {
        if (tid == 0) tau_ord_out[t] = 0u;
        return;
    }
    const float* row = coarse_scores + (size_t)t * n_coarse;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < valid; i += 256) atomicAdd(&s_hist[ord_u32(row[i]) >> 21], 1u);
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    uint32_t pref = s_bin << 21;
    uint32_t rem = s_rem;
    if (s_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < valid; i += 256) {
            const uint32_t o = ord_u32(row[i]);
            if ((o & 0xFFE00000u) == pref) atomicAdd(&s_hist[(o >> 10) & 2047u], 1u);
        }
        __syncthreads();
        find_bin_desc<2048>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
        pref |= (s_bin << 10);
        rem = s_rem;
        if (s_cnt > 1u) {
            for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
            __syncthreads();
            for (int i = tid; i < valid; i += 256) {
                const uint32_t o = ord_u32(row[i]);
                if ((o & 0xFFFFFC00u) == pref) atomicAdd(&s_hist[o & 1023u], 1u);
            }
            __syncthreads();
            find_bin_desc<1024>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
            pref |= s_bin;
        }
    }
    if (tid == 0) tau_ord_out[t] = pref;
}

// Stage 3 (portable CUDA + HIP): Extract exact top-K from compact filtered candidates.
// If cnt > cand_cap (or on CUDA if exact boundary tie exceeds topk, so tie-breaking stays 100% bit-exact),
// sets overflow_flag so caller cleanly falls back to dense radix top-k.
__global__ void __launch_bounds__(256) k_dsa_topk_from_cands(
    const uint32_t* __restrict__ cand_idx,
    const uint32_t* __restrict__ cand_ord,
    const uint32_t* __restrict__ cand_cnts,
    int cand_cap, int topk,
    int32_t* __restrict__ topk_out,
    uint32_t* __restrict__ overflow_flag) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const uint32_t n = cand_cnts[t];
    if ((int)n > cand_cap || (int)n < topk) {
        if (tid == 0) atomicOr(overflow_flag, 1u);
        return;
    }
    const uint32_t* ci = cand_idx + (size_t)t * cand_cap;
    const uint32_t* co = cand_ord + (size_t)t * cand_cap;
    int32_t* out = topk_out + (size_t)t * topk;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_wcnt;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) atomicAdd(&s_hist[co[i] >> 21], 1u);
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    uint32_t pref = s_bin << 21;
    uint32_t rem = s_rem;
    if (s_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
            const uint32_t o = co[i];
            if ((o & 0xFFE00000u) == pref) atomicAdd(&s_hist[(o >> 10) & 2047u], 1u);
        }
        __syncthreads();
        find_bin_desc<2048>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
        pref |= (s_bin << 10);
        rem = s_rem;
        if (s_cnt > 1u) {
            for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
            __syncthreads();
            for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
                const uint32_t o = co[i];
                if ((o & 0xFFFFFC00u) == pref) atomicAdd(&s_hist[o & 1023u], 1u);
            }
            __syncthreads();
            find_bin_desc<1024>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
            pref |= s_bin;
        }
    }
    const uint32_t thresh = pref;
    if (tid == 0) s_wcnt = 0u;
    __syncthreads();
    // Emit strictly above threshold first
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
        if (co[i] > thresh) {
            const uint32_t p = atomicAdd(&s_wcnt, 1u);
            if ((int)p < topk) out[p] = (int32_t)ci[i];
        }
    }
    __syncthreads();
    // Emit exact threshold ties (on CUDA, if total > topk trigger dense fallback for exact lowest-index tie-breaking)
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
        if (co[i] == thresh) {
            const uint32_t p = atomicAdd(&s_wcnt, 1u);
            if ((int)p < topk) out[p] = (int32_t)ci[i];
        }
    }
    __syncthreads();
#if !defined(STRATA_USE_HIP)
    if ((int)s_wcnt != topk) {
        if (tid == 0) atomicOr(overflow_flag, 1u);
        return;
    }
#endif
    // Bitonic sort out[0..topk-1] in ascending key order (topk == 2048 -> 8 elems/thread in SMEM)
    if (topk == 2048) {
        // Reuse s_hist[0..2047] as int32_t sort buffer in SMEM (8 KiB)
        for (int i = tid; i < 2048; i += 256) s_hist[i] = (uint32_t)out[i];
        __syncthreads();
        for (int k = 2; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < 1024; i += 256) {
                    const int ix = ((i & ~(j - 1)) << 1) | (i & (j - 1));
                    const int iy = ix ^ j;
                    const bool asc = ((ix & k) == 0);
                    const int32_t a = (int32_t)s_hist[ix], b = (int32_t)s_hist[iy];
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_hist[ix] = (uint32_t)b;
                        s_hist[iy] = (uint32_t)a;
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 2048; i += 256) out[i] = (int32_t)s_hist[i];
    }
}

struct DsaFilterBuf {
    uint32_t* tau = nullptr;
    uint32_t* cnts = nullptr;
    uint32_t* ovf = nullptr;
    uint32_t* h_ovf = nullptr;
    int cap_t = 0;
    bool ensure(int T) {
        if (T <= cap_t && tau && cnts && ovf && h_ovf) return true;
        if (tau) cudaFree(tau);
        if (cnts) cudaFree(cnts);
        if (ovf) cudaFree(ovf);
        if (h_ovf) cudaFreeHost(h_ovf);
        tau = cnts = ovf = h_ovf = nullptr;
        cap_t = 0;
        const int want = std::max(T, 512);
        if (cudaMalloc(&tau, (size_t)want * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&cnts, (size_t)want * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ovf, sizeof(uint32_t)) != cudaSuccess ||
            cudaMallocHost(&h_ovf, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cap_t = want;
        return true;
    }
};
static DsaFilterBuf g_dsa_flt_devs[16];
inline DsaFilterBuf& cur_dsa_flt() {
    int dev = 0;
#if defined(STRATA_USE_HIP)
    (void)hipGetDevice(&dev);
#else
    (void)cudaGetDevice(&dev);
#endif
    return g_dsa_flt_devs[dev & 15];
}


// RDNA2 (gfx103x) 32x64 packed-FP16 fdot2 DSA Prefill Indexer (#11928: 3.33x vs portable, 100% top-2048 overlap, 0 B extra VRAM)
__global__ void __launch_bounds__(256, 2) k_dsa_idx_scores_fdot2_r2(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
    using h2_t = __fp16 __attribute__((ext_vector_type(2)));
    auto clamp_f16 = [](float v) -> __fp16 { return static_cast<__fp16>(fminf(fmaxf(v, -65504.0f), 65504.0f)); };
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    __shared__ __align__(16) h2_t sK[64][68];
    __shared__ __align__(16) h2_t sQ[64][36];
    __shared__ float sW[32][8];

    const int tid = threadIdx.x;
    const int tq = tid & 15;
    const int tk = tid >> 4;

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        if (jr < jc) {
            const uint4 v = *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                h2_t p = {clamp_f16(__bfloat162float(bp[c * 2])),
                          clamp_f16(__bfloat162float(bp[c * 2 + 1]))};
                sK[(kc >> 1) + c][jr] = p;
            }
        } else {
            const h2_t z = {static_cast<__fp16>(0.0f), static_cast<__fp16>(0.0f)};
            #pragma unroll
            for (int c = 0; c < 4; ++c) sK[(kc >> 1) + c][jr] = z;
        }
    }

    float tot[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) tot[i][j] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            if (qr < tc) {
                const uint4 v = *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc);
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    h2_t p = {clamp_f16(__bfloat162float(bp[c * 2])),
                              clamp_f16(__bfloat162float(bp[c * 2 + 1]))};
                    sQ[(kc >> 1) + c][qr] = p;
                }
            } else {
                const h2_t z = {static_cast<__fp16>(0.0f), static_cast<__fp16>(0.0f)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) sQ[(kc >> 1) + c][qr] = z;
            }
        }
        __syncthreads();

        float d[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) d[i][j] = 0.0f;

        #pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            const h2_t q0 = sQ[k][tq * 2 + 0];
            const h2_t q1 = sQ[k][tq * 2 + 1];
            const h2_t k0 = sK[k][tk * 4 + 0];
            const h2_t k1 = sK[k][tk * 4 + 1];
            const h2_t k2 = sK[k][tk * 4 + 2];
            const h2_t k3 = sK[k][tk * 4 + 3];
            d[0][0] = __builtin_amdgcn_fdot2(q0, k0, d[0][0], false);
            d[0][1] = __builtin_amdgcn_fdot2(q0, k1, d[0][1], false);
            d[0][2] = __builtin_amdgcn_fdot2(q0, k2, d[0][2], false);
            d[0][3] = __builtin_amdgcn_fdot2(q0, k3, d[0][3], false);
            d[1][0] = __builtin_amdgcn_fdot2(q1, k0, d[1][0], false);
            d[1][1] = __builtin_amdgcn_fdot2(q1, k1, d[1][1], false);
            d[1][2] = __builtin_amdgcn_fdot2(q1, k2, d[1][2], false);
            d[1][3] = __builtin_amdgcn_fdot2(q1, k3, d[1][3], false);
        }

        const float w0 = sW[tq * 2 + 0][h];
        const float w1 = sW[tq * 2 + 1][h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tot[0][j] = fmaf(w0, fmaxf(0.0f, d[0][j]), tot[0][j]);
            tot[1][j] = fmaf(w1, fmaxf(0.0f, d[1][j]), tot[1][j]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qr = tq * 2 + i;
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = scores + (size_t)(t0 + qr) * score_stride;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = j0 + tk * 4 + j;
                if (col <= lim) srow[col] = tot[i][j];
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// Whole-Row Prefill MQA for Q8_0 KV cache (HD=256, #11928: +16.1% 16K prefill on RDNA3, +29.5% on RDNA4)
__global__ void __launch_bounds__(512, 2) k_mqa_prefill_whole_row_q8(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, __nv_bfloat16* __restrict__ out,
    int pos_start, int n_heads) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int th = t * n_heads + wid;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (size_t)t * topk) : nullptr;

    __shared__ __align__(16) int2 s_kq[8][32];
    __shared__ float s_ksc[8][8];
    __shared__ __align__(16) float s_v[8][256];

    const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)th * 256 + lane * 8);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * 0.0625f;

    float qm = fmaxf(fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
                     fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
    qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
    qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
    const float q_sc = (qm > 0.0f) ? (qm * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qm > 0.0f) ? (127.0f / qm) : 0.0f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i0 = max(-127, min(127, __float2int_rn(qv[k] * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(qv[k + 4] * q_inv)));
        qp0 |= (static_cast<uint32_t>(i0 & 0xFF) << (8 * k));
        qp1 |= (static_cast<uint32_t>(i1 & 0xFF) << (8 * k));
    }
    const int2 q_i8 = make_int2(static_cast<int>(qp0), static_cast<int>(qp1));
    const int lane_blk = lane >> 2;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a[8] = {};

    const int is_v = tid >> 8;
    const int ld_tk = (tid >> 5) & 7;
    const int ld_d8 = tid & 31;
    const int blk = ld_d8 >> 2;
    const int sub = ld_d8 & 3;

    for (int base = 0; base < kv_len; base += 8) {
        const int cnt = min(8, kv_len - base);
        int kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? sp_row[base + ld_tk] : (base + ld_tk);
        if (kv_pos >= 0) {
            const uint8_t* src_blk = (is_v ? v_cache : k_cache) + (size_t)kv_pos * 272u + (size_t)blk * 34u;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(src_blk);
            const float d = __half2float(__ushort_as_half(d_bits));
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(src_blk + 2 + sub * 8);
            const uint16_t u0 = qp16[0], u1 = qp16[1], u2 = qp16[2], u3 = qp16[3];
            if (!is_v) {
                const uint32_t k0 = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                const uint32_t k1 = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
                s_kq[ld_tk][ld_d8] = make_int2(static_cast<int>(k0), static_cast<int>(k1));
                if (sub == 0) s_ksc[ld_tk][blk] = d;
            } else {
                float* dst = s_v[ld_tk] + ld_d8 * 8;
                dst[0] = d * static_cast<float>(static_cast<int8_t>(u0 & 0xFFu));
                dst[1] = d * static_cast<float>(static_cast<int8_t>(u0 >> 8));
                dst[2] = d * static_cast<float>(static_cast<int8_t>(u1 & 0xFFu));
                dst[3] = d * static_cast<float>(static_cast<int8_t>(u1 >> 8));
                dst[4] = d * static_cast<float>(static_cast<int8_t>(u2 & 0xFFu));
                dst[5] = d * static_cast<float>(static_cast<int8_t>(u2 >> 8));
                dst[6] = d * static_cast<float>(static_cast<int8_t>(u3 & 0xFFu));
                dst[7] = d * static_cast<float>(static_cast<int8_t>(u3 >> 8));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sp_row ? sp_row[base + tk] : (base + tk);
            if (p < 0) continue;
            const int2 kq = s_kq[tk][lane];
            int idot = __dp4a(q_i8.x, kq.x, 0);
            idot = __dp4a(q_i8.y, kq.y, idot);
            float dot = (q_sc * s_ksc[tk][lane_blk]) * static_cast<float>(idot);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x161, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x162, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x164, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x168, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(dot), 0x76543210, 0xfedcba98, false, false));
#else
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
#endif
            const float nm = fmaxf(m_max, dot);
            const float alpha = (m_max <= -3.0e38f) ? 0.0f : exp2f((m_max - nm) * 1.4426950408889634f);
            const float pr = exp2f((dot - nm) * 1.4426950408889634f);

            const float4 v0 = *reinterpret_cast<const float4*>(&s_v[tk][lane * 8 + 0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_v[tk][lane * 8 + 4]);
            a[0] = fmaf(a[0], alpha, pr * v0.x);
            a[1] = fmaf(a[1], alpha, pr * v0.y);
            a[2] = fmaf(a[2], alpha, pr * v0.z);
            a[3] = fmaf(a[3], alpha, pr * v0.w);
            a[4] = fmaf(a[4], alpha, pr * v1.x);
            a[5] = fmaf(a[5], alpha, pr * v1.y);
            a[6] = fmaf(a[6], alpha, pr * v1.z);
            a[7] = fmaf(a[7], alpha, pr * v1.w);
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16 ob[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(a[i] * inv_l);
    *reinterpret_cast<uint4*>(out + (size_t)th * 256 + lane * 8) = *reinterpret_cast<const uint4*>(ob);
}

static bool launch_mqa_prefill_whole_row_q8_impl(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                                                 const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                                 int pos_start, int T, int n_heads, cudaStream_t st) {
    if (T <= 8 || n_heads != 16) return false;
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "[ncx] HIP whole-row sdot4 Q8_0 MQA prefill active\n");
    }
    k_mqa_prefill_whole_row_q8<<<T, 512, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads);
    return true;
}

static bool launch_dsa_indexer_topk_filtered_impl(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
    float* score_scratch, size_t score_scratch_elems, int32_t* topk_out,
    int pos_start, int T, int idx_heads, int idx_dim, int topk, int sm_ver, cudaStream_t st) {
    static const int flt_env = std::getenv("NCX_DSA_FILTER") ? std::atoi(std::getenv("NCX_DSA_FILTER")) : 1;
    const int max_kv = pos_start + T;
#if defined(STRATA_USE_HIP)
    constexpr int COARSE_STRIDE = 16;
    const int min_kv = 65536;
#else
    constexpr int COARSE_STRIDE = 8;  // expected Stage-2 candidates = 8 * 2048 = 16,384 << cand_cap = 32,768 (0% overflow!)
    const int min_kv = 131072;
#endif
    const int n_coarse = (max_kv + COARSE_STRIDE - 1) / COARSE_STRIDE;
    if (!flt_env || idx_dim != 128 || idx_heads <= 0 || idx_heads > 8 || topk != 2048 || max_kv < min_kv || n_coarse <= topk) {
        return false;
    }
#if defined(STRATA_USE_HIP)
    (void)sm_ver;
    if (dsa_hip_arch_gen() < 11 || T < 16) return false;
#else
    if (sm_ver < 80 || T < 32) return false;
#endif
    // Reuse score_scratch: cand_cap pairs of (uint32_t idx, uint32_t ord) per query row = 2 * cand_cap uint32_t/row
    const int cand_cap = (int)std::min<size_t>(32768u, score_scratch_elems / (size_t)(2 * T));
#if defined(STRATA_USE_HIP)
    if (cand_cap < 8192 || (size_t)T * (size_t)n_coarse > score_scratch_elems) return false;
#else
    if (cand_cap < 24576 || (size_t)T * (size_t)n_coarse > score_scratch_elems) return false;
#endif
    auto& flt = cur_dsa_flt();
    if (!flt.ensure(T)) return false;

    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if defined(STRATA_USE_HIP)
    k_dsa_coarse_scores_hip_wmma<<<dim3((T + 31) / 32, (n_coarse + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, n_coarse, idx_heads, w_scale);
#else
    k_dsa_coarse_scores_cuda<<<dim3((n_coarse + 63) / 64, (T + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, n_coarse, max_kv, idx_heads, w_scale);
#endif
    k_dsa_coarse_bound<<<T, 256, 0, st>>>(score_scratch, n_coarse, COARSE_STRIDE, pos_start, topk, flt.tau, flt.cnts);
    uint32_t* cand_idx = reinterpret_cast<uint32_t*>(score_scratch);
    uint32_t* cand_ord = cand_idx + (size_t)T * (size_t)cand_cap;
#if defined(STRATA_USE_HIP)
    k_dsa_scores_filter_hip_wmma<<<dim3((T + 31) / 32, (max_kv + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, flt.tau, cand_idx, cand_ord, flt.cnts,
        cand_cap, pos_start, T, idx_heads, w_scale);
#else
    k_dsa_scores_filter_cuda<<<dim3((max_kv + 63) / 64, (T + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, flt.tau, cand_idx, cand_ord, flt.cnts,
        cand_cap, pos_start, T, idx_heads, w_scale);
#endif
    cudaMemsetAsync(flt.ovf, 0, sizeof(uint32_t), st);
    k_dsa_topk_from_cands<<<T, 256, 0, st>>>(cand_idx, cand_ord, flt.cnts, cand_cap, topk, topk_out, flt.ovf);
    cudaMemcpyAsync(flt.h_ovf, flt.ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (*flt.h_ovf) == 0u;
}

#if !defined(STRATA_USE_HIP)
// sm_70 whole-row MQA on the FP16 tensor cores (wmma 16x16x16, FP32 accumulate): the 16 query heads of a token are one 16-row tile,
// keys in tiles of 16 with a per-tile online softmax; K/V rows bf16 -> FP16 (saturating) in shared memory; O (16 x 256) in FP32 registers.
namespace mqa70 {
constexpr int KT = 16;
constexpr int LDH = 256 + 8;
constexpr int LDS = 16 + 4;
constexpr int LDP = 16 + 8;
constexpr int LDO = 256 + 4;
constexpr int SM_Q = 16 * LDH * 2;
constexpr int SM_K = KT * LDH * 2;
constexpr int SM_V = KT * LDH * 2;
constexpr int SM_S = 4 * 16 * LDS * 4;
constexpr int SM_P = 16 * LDP * 2;
constexpr int SM_O = 16 * LDO * 4;
constexpr int SMEM = SM_Q + SM_K + SM_V + SM_S + SM_P + SM_O;

__device__ __forceinline__ void bf8_to_h8(const uint4& raw, float scale, __half* dst) {
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    __align__(16) __half hv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(b[i]) * scale, -65504.f), 65504.f));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(hv);
}
}  // namespace mqa70

template <bool SPARSE>
__global__ void __launch_bounds__(128, 2) k_mqa_prefill_wmma_v70(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, __nv_bfloat16* __restrict__ out, int pos_start) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start;
#else
    using namespace nvcuda;
    using namespace mqa70;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sQ = reinterpret_cast<__half*>(smem_raw);
    __half* sK = reinterpret_cast<__half*>(smem_raw + SM_Q);
    __half* sV = reinterpret_cast<__half*>(smem_raw + SM_Q + SM_K);
    float* sS = reinterpret_cast<float*>(smem_raw + SM_Q + SM_K + SM_V);
    __half* sP = reinterpret_cast<__half*>(smem_raw + SM_Q + SM_K + SM_V + SM_S);
    float* sO = reinterpret_cast<float*>(smem_raw + SM_Q + SM_K + SM_V + SM_S + SM_P);
    __shared__ int s_ok[KT];
    __shared__ float s_alpha[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int kv_len = SPARSE ? topk : (pos_start + t + 1);
    const int32_t* sp_row = SPARSE ? (sparse_idx + (size_t)t * topk) : nullptr;

    for (int i = tid; i < 16 * 32; i += 128) {
        const int r = i >> 5, c = (i & 31) * 8;
        bf8_to_h8(*reinterpret_cast<const uint4*>(q + ((size_t)t * 16 + r) * 256 + c), 0.0625f, sQ + r * LDH + c);
    }
    const int orow = tid >> 3, oc0 = (tid & 7) * 32, k0 = (tid & 7) * 2;
    float o[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = 0.f;
    float m_run = -INFINITY, l_run = 0.f;

    uint4 kraw[4], vraw[4];
    bool okr[4];
    auto fetch = [&](int base) {
        const int cnt = min(KT, kv_len - base);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 128 * k;
            const int kr = i >> 5, c = (i & 31) * 8;
            int p = -1;
            if (kr < cnt) p = SPARSE ? sp_row[base + kr] : (base + kr);
            okr[k] = p >= 0;
            kraw[k] = make_uint4(0u, 0u, 0u, 0u);
            vraw[k] = make_uint4(0u, 0u, 0u, 0u);
            if (p >= 0) {
                kraw[k] = *reinterpret_cast<const uint4*>(k_cache + (size_t)p * 256 + c);
                vraw[k] = *reinterpret_cast<const uint4*>(v_cache + (size_t)p * 256 + c);
            }
        }
    };
    fetch(0);
    for (int base = 0; base < kv_len; base += KT) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 128 * k;
            const int kr = i >> 5, c = (i & 31) * 8;
            bf8_to_h8(kraw[k], 1.0f, sK + kr * LDH + c);
            bf8_to_h8(vraw[k], 1.0f, sV + kr * LDH + c);
            if (c == 0) s_ok[kr] = okr[k];
        }
        __syncthreads();
        if (base + KT < kv_len) fetch(base + KT);
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sQ + warp * 64 + ks, LDH);
                wmma::load_matrix_sync(fb, sK + warp * 64 + ks, LDH);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(sS + warp * 16 * LDS, acc, LDS, wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = k0 + j;
                const float x = ((sS[orow * LDS + k] + sS[16 * LDS + orow * LDS + k]) + sS[32 * LDS + orow * LDS + k]) + sS[48 * LDS + orow * LDS + k];
                sv[j] = s_ok[k] ? x : -INFINITY;
            }
            float mx = fmaxf(sv[0], sv[1]);
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float m_new = fmaxf(m_run, mx);
            const float p0 = (sv[0] == -INFINITY) ? 0.f : expf(sv[0] - m_new);
            const float p1 = (sv[1] == -INFINITY) ? 0.f : expf(sv[1] - m_new);
            const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
            float ps = p0 + p1;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            l_run = fmaf(l_run, alpha, ps);
            m_run = m_new;
            sP[orow * LDP + k0] = __float2half_rn(p0);
            sP[orow * LDP + k0 + 1] = __float2half_rn(p1);
            if ((tid & 7) == 0) s_alpha[orow] = alpha;
        }
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, sP, LDP);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.f);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, sV + warp * 64 + n * 16, LDH);
                wmma::mma_sync(acc, fp, fv, acc);
                wmma::store_matrix_sync(sO + warp * 64 + n * 16, acc, LDO, wmma::mem_row_major);
            }
        }
        __syncthreads();
        {
            const float al = s_alpha[orow];
            const float* pv = sO + orow * LDO + oc0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) o[j] = fmaf(o[j], al, pv[j]);
        }
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)t * 16 + orow) * 256 + oc0;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        __align__(16) __nv_bfloat16 ob[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[j + i] * inv_l);
        *reinterpret_cast<uint4*>(op + j) = *reinterpret_cast<const uint4*>(ob);
    }
#endif
}

// sm_70 lightning-indexer scores on the FP16 tensor cores: 32 query tokens x 32 keys per block (the tiling of the sm_80 BF16 kernel),
// bf16 -> FP16 (saturating) in shared memory, FP32 accumulation; total = sum_h w_h * relu(q_h . k) in head order.
__global__ void __launch_bounds__(64, 8) k_dsa_indexer_scores_wmma_v70(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx, const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores, int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#else
    using namespace nvcuda;
    constexpr int LD = 128 + 8;
    const int j0 = blockIdx.x * 32;
    const int t0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __align__(32) __half s_Q[32 * LD];
    __shared__ __align__(32) __half s_K[32 * LD];
    __shared__ float s_W[32][8];
    __shared__ __align__(32) float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) s_tot[idx >> 5][idx & 31] = 0.0f;
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc) ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale) : 0.0f;
        }
    }
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4, kc = (idx & 15) << 3;
        const uint4 raw = (jr < jc) ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc) : make_uint4(0u, 0u, 0u, 0u);
        mqa70::bf8_to_h8(raw, 1.0f, s_K + jr * LD + kc);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4, kc = (idx & 15) << 3;
            const uint4 raw = (qr < tc) ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc) : make_uint4(0u, 0u, 0u, 0u);
            mqa70::bf8_to_h8(raw, 1.0f, s_Q + qr * LD + kc);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
            wmma::load_matrix_sync(a, s_Q + wid * 16 * LD + k0, LD);
            wmma::load_matrix_sync(b0, s_K + k0, LD);
            wmma::load_matrix_sync(b1, s_K + 16 * LD + k0, LD);
            wmma::mma_sync(c0, a, b0, c0);
            wmma::mma_sync(c1, a, b1, c1);
        }
        wmma::store_matrix_sync(&s_dot[wid * 16][0], c0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5, jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }
    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5, jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) scores[(size_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
    }
#endif
}
#endif  // !STRATA_USE_HIP

#if defined(STRATA_USE_HIP)
#include "ncx_hip_dsa_wmma.cuh"
#endif

static bool launch_dsa_indexer_scores_fast_impl(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                                const __nv_bfloat16* idx_k_cache, float* scores,
                                                int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
    // Shared-key window scorer for T = 2..8 verify windows (CUDA + HIP, #11642): reads idx_k_cache ONCE!
    static const bool win_on = !std::getenv("NCX_IDX_WIN") || std::atoi(std::getenv("NCX_IDX_WIN")) != 0;
    if (win_on && T >= 2 && T <= 8 && idx_dim == 128 && idx_heads == 4) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        const int grid = (max_kv + 7) / 8;
        if (T <= 2)      k_dsa_indexer_scores_window<2><<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        else if (T <= 4) k_dsa_indexer_scores_window<4><<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        else             k_dsa_indexer_scores_window<8><<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        return true;
    }
#if !defined(STRATA_USE_HIP)
    if (sm_ver >= 80 && T >= 32 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((max_kv + 63) / 64, (T + 63) / 64);
        k_dsa_indexer_scores_fast<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
    static const bool v70_env = !std::getenv("NCX_IDX_V70") || std::atoi(std::getenv("NCX_IDX_V70")) != 0;
    if (v70_env && sm_ver == 70 && T >= 32 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        k_dsa_indexer_scores_wmma_v70<<<dim3((max_kv + 31) / 32, (T + 31) / 32), 64, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv,
                                                                                                idx_heads, w_scale);
        return true;
    }
#else
    (void)sm_ver;
    static const int dsa_wmma = std::getenv("NCX_DSA_WMMA") ? std::atoi(std::getenv("NCX_DSA_WMMA")) : 1;
    if (dsa_wmma != 0 && dsa_hip_arch_gen() == 12 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        if (T >= 32) {
            dim3 grid((T + 63) / 64, (max_kv + 63) / 64);
            k_dsa_indexer_scores_gfx12<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
            return true;
        } else if (T >= 1 && idx_heads == 8) {
            dim3 grid((max_kv + 127) / 128, (T + 1) / 2);
            k_dsa_indexer_scores_smallt_gfx12<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
            return true;
        }
    }
    if (dsa_hip_arch_gen() >= 11 && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((T + 31) / 32, (max_kv + 63) / 64);
        k_dsa_indexer_scores_hip_wmma<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
    if (dsa_hip_arch_gen() == 10 && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        static bool logged_r2 = false;
        if (!logged_r2) {
            logged_r2 = true;
            std::fprintf(stderr, "[ncx] RDNA2 fdot2 DSA prefill indexer active (32x64 LDS)\n");
        }
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((T + 31) / 32, (max_kv + 63) / 64);
        k_dsa_idx_scores_fdot2_r2<<<grid, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
#endif
    return false;
}

static void launch_topk_det_fast_impl(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    // NCX_TOPK_NT=512|1024: wider single-block kernel (more warps of MLP per row; helps PREFILL,
    // where the multi-block grid-barrier kernel cannot run because T=2048 rows cannot co-reside).
    static const int nt = []() {
        const char* e = getenv("NCX_TOPK_NT");
        return e ? atoi(e) : 0;
    }();
    if (nt == 512) {
        k_topk_det_fast_nt<512><<<T, 512, 0, st>>>(scores, stride, topk_out, pos_start, topk);
        return;
    }
    if (nt == 1024) {
        k_topk_det_fast_nt<1024><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start, topk);
        return;
    }
#endif
    k_topk_det_fast<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}

// Multi-block top-k (see k_topk_det_fast_mb): G x T grid + hand-rolled grid barrier.
// Only valid for T <= NCX_TOPK_MB_ROWS and pos_start >= topk (every row kv_len > topk).
// Returns false if the scratch alloc failed or the request is out of range -> caller uses the
// single-block kernel.
static bool launch_topk_det_fast_mb_impl(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    if (T < 1 || T > NCX_TOPK_MB_ROWS || pos_start < topk) return false;
    static uint32_t* scratch = nullptr;
    if (!scratch) {
        if (cudaMalloc(&scratch, sizeof(uint32_t) * (size_t)(NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS + 64)) != cudaSuccess) {
            scratch = nullptr;
            return false;
        }
    }
    uint32_t* counter = scratch + (size_t)NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS;
    if (cudaMemsetAsync(counter, 0, sizeof(uint32_t), st) != cudaSuccess) return false;
    dim3 grid(NCX_TOPK_MB_G, T);
    k_topk_det_fast_mb<<<grid, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch, T);
    return true;
#else
    (void)scores; (void)stride; (void)topk_out; (void)pos_start; (void)T; (void)topk; (void)st;
    return false;
#endif
}


#if !defined(STRATA_USE_HIP)
// Split-KV + 16-slot shared staging variant for sm_75 (NCX_MQA_SPLIT: 0 = legacy portable kernel, 2 or 4 splits).
// Each split walks a contiguous slice of the sparse topk list in ascending order with the same online-softmax
// recurrence as k_mqa_prefill_whole_row_portable; a tiny merge kernel combines the per-split partials.
__global__ void __launch_bounds__(512, 2) k_mqa_prefill_split_partial(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, float* __restrict__ pa, float2* __restrict__ pml,
    int pos_start, int n_heads, int T, int S) {
    const int t = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int lo = (int)((long long)kv_len * part / S);
    const int hi = (int)((long long)kv_len * (part + 1) / S);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (size_t)t * topk) : nullptr;

    __shared__ __align__(16) uint4 s_k[16][32];
    __shared__ __align__(16) uint4 s_v[16][32];
    __shared__ int s_pos[16];

    const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)(t * n_heads + wid) * 256 + lane * 8);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * 0.0625f;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a[8] = {};

    for (int base = lo; base < hi; base += 16) {
        const int cnt = min(16, hi - base);
        if (tid < 16) {
            int p = -1;
            if (tid < cnt) p = sp_row ? sp_row[base + tid] : (base + tid);
            s_pos[tid] = p;
        }
        if (tid < cnt * 32) {
            const int row = tid >> 5, d8 = tid & 31;
            const int p = sp_row ? sp_row[base + row] : (base + row);
            if (p >= 0) s_k[row][d8] = *reinterpret_cast<const uint4*>(k_cache + (size_t)p * 256 + d8 * 8);
        }
        for (int idx = tid; idx < cnt * 32; idx += 512) {
            const int row = idx >> 5, d8 = idx & 31;
            const int p = sp_row ? sp_row[base + row] : (base + row);
            if (p >= 0) s_v[row][d8] = *reinterpret_cast<const uint4*>(v_cache + (size_t)p * 256 + d8 * 8);
        }
        __syncthreads();

        #pragma unroll 2
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = s_pos[tk];
            if (p < 0) continue;
            const uint4 kb = s_k[tk][lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kb);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], __bfloat162float(kp[i]), dot);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float nm = fmaxf(m_max, dot);
            const float alpha = (m_max <= -3.0e38f) ? 0.0f : expf(m_max - nm);
            const float pr = expf(dot - nm);

            const uint4 vb = s_v[tk][lane];
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vb);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], alpha, pr * __bfloat162float(vp[i]));
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = nm;
        }
        __syncthreads();
    }

    const size_t pidx = (size_t)(part * T + t) * n_heads + wid;
    float* my_a = pa + ((size_t)(part * T + t) * n_heads + wid) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) my_a[i] = a[i];
    if (lane == 0) pml[pidx] = make_float2(m_max, l_sum);
}

__global__ void k_mqa_prefill_split_merge(
    const float* __restrict__ pa, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int T, int n_heads, int S) {
    const int th = blockIdx.x;
    const int t = th / n_heads;
    const int h = th - t * n_heads;
    const int tid = threadIdx.x;
    __shared__ float sc[8];
    __shared__ float s_m[8], s_l[8];
    if (tid < S) {
        const float2 ml = pml[(size_t)(tid * T + t) * n_heads + h];
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
    }
    __syncthreads();
    if (tid == 0) {
        float M = -3.402823466e+38f;
        for (int i = 0; i < S; ++i) if (s_m[i] > M) M = s_m[i];
        float ltot = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float a = (s_m[i] <= -3.0e38f) ? 0.0f : expf(s_m[i] - M);
            sc[i] = a;
            ltot += s_l[i] * a;
        }
        const float inv = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
        for (int i = 0; i < S; ++i) sc[i] *= inv;
    }
    __syncthreads();
    float acc = 0.0f;
    for (int i = 0; i < S; ++i) acc += pa[(size_t)((i * T + t) * n_heads + h) * 256 + tid] * sc[i];
    out[(size_t)th * 256 + tid] = __float2bfloat16_rn(acc);
}
#endif  // !STRATA_USE_HIP

static bool launch_mqa_prefill_whole_row_impl(const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
                                              const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                              int pos_start, int T, int n_heads, int sm_ver, int kv_fmt, cudaStream_t st) {
    if (T <= 8 || n_heads != 16) return false;
#if !defined(STRATA_USE_HIP)
    static const bool tc75_ok = !std::getenv("NCX_MQA_TC75") || std::atoi(std::getenv("NCX_MQA_TC75")) != 0;
    if (sm_ver >= 75 && (sm_ver != 75 || tc75_ok)) {
        static bool s_carve = false;
        if (!s_carve && sm_ver == 75) {
            s_carve = true;
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (kv_fmt == 0) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  0><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 0><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
        if (kv_fmt == 1) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  1><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 1><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
        if (kv_fmt == 2) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  2><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 2><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
    static const bool v70_env = !std::getenv("NCX_MQA_V70") || std::atoi(std::getenv("NCX_MQA_V70")) != 0;
    if (sm_ver == 70 && kv_fmt == 0 && v70_env) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_wmma_v70<true><<<T, 128, mqa70::SMEM, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start);
        } else {
            k_mqa_prefill_wmma_v70<false><<<T, 128, mqa70::SMEM, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start);
        }
        return true;
    }
#else
    (void)sm_ver;
    if (kv_fmt != 0) return false;
    static const int dsa_wmma = std::getenv("NCX_DSA_WMMA") ? std::atoi(std::getenv("NCX_DSA_WMMA")) : 1;
    if (dsa_wmma != 0 && dsa_hip_arch_gen() == 12) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_tc_w4_gfx12<true><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            return true;
        } else {
            k_mqa_prefill_tc_w4_gfx12<false><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
    static const bool mqa_wmma = !std::getenv("NCX_MQA_WMMA") || std::atoi(std::getenv("NCX_MQA_WMMA")) != 0;
    if (mqa_wmma && dsa_hip_arch_gen() >= 11) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_hip_wmma<true><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            return true;
        } else {
            k_mqa_prefill_hip_wmma<false><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
#endif
    if (kv_fmt != 0) return false;
#if !defined(STRATA_USE_HIP)
    if (sm_ver == 75) {
        static int mqa_split = -1;
        if (mqa_split < 0) {
            mqa_split = 2;
            if (std::getenv("NCX_MQA_SPLIT")) mqa_split = std::atoi(std::getenv("NCX_MQA_SPLIT"));
            if (mqa_split > 8) mqa_split = 8;
        }
        if (mqa_split > 1 && topk >= 512) {
            static float* s_pa = nullptr;
            static float2* s_pml = nullptr;
            static size_t s_cap = 0;
            const size_t need_a = (size_t)mqa_split * T * n_heads * 256;
            const size_t need_ml = (size_t)mqa_split * T * n_heads;
            if (need_a > s_cap || !s_pa) {
                if (s_pa) { cudaFree(s_pa); s_pa = nullptr; }
                if (s_pml) { cudaFree(s_pml); s_pml = nullptr; }
                s_cap = 0;
                if (cudaMalloc(&s_pa, need_a * sizeof(float)) != cudaSuccess) return false;
                if (cudaMalloc(&s_pml, need_ml * sizeof(float2)) != cudaSuccess) { cudaFree(s_pa); s_pa = nullptr; return false; }
                s_cap = need_a;
            }
            dim3 g(T, mqa_split);
            k_mqa_prefill_split_partial<<<g, 512, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, s_pa, s_pml, pos_start, n_heads, T, mqa_split);
            k_mqa_prefill_split_merge<<<T * n_heads, 256, 0, st>>>(s_pa, s_pml, out, T, n_heads, mqa_split);
            return true;
        }
    }
#endif
    k_mqa_prefill_whole_row_portable<<<T, 512, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads);
    return true;
}


#if !defined(STRATA_USE_HIP)
// ---------------------------------------------------------------------------
// build38: dense causal MQA prefill fast path (used with cuBLAS fp16 GEMMs).
// Softmax rows: one block per (token, head) row, 256 threads, kv <= 4096 (<=16 elems/thread).
__global__ void k_mqa_dense_kv_conv(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                    __half* __restrict__ kh, __half* __restrict__ vh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        kh[i] = __float2half_rn(__bfloat162float(k[i]));
        vh[i] = __float2half_rn(__bfloat162float(v[i]));
    }
}

__global__ void k_mqa_dense_q_half(const __nv_bfloat16* __restrict__ q, __half* __restrict__ qh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) qh[i] = __float2half_rn(__bfloat162float(q[i]) * 0.0625f);
}

__global__ void k_mqa_dense_mask_scatter(const int32_t* __restrict__ sparse, int t0, int nc, int topk, int kv,
                                         uint8_t* __restrict__ mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * topk) return;
    const int tl = idx / topk;
    const int j = idx - tl * topk;
    const int p = sparse[(size_t)(t0 + tl) * topk + j];
    if (p >= 0 && p < kv) mask[(size_t)tl * kv + p] = 1;
}

__global__ void __launch_bounds__(256, 4) k_mqa_dense_softmax(const float* __restrict__ S, int kv,
                                                              const uint8_t* __restrict__ mask, int t0, int pos_start,
                                                              int n_heads, __half* __restrict__ P) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int tl = m / n_heads;
    const int t = t0 + tl;
    const int valid = min(kv, pos_start + t + 1);
    const uint8_t* mk = mask ? (mask + (size_t)tl * kv) : nullptr;
    const float* srow = S + (size_t)m * kv;
    __shared__ float sred[8];
    float vals[16];
    float mx = -3.402823466e+38f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int j = tid + k * 256;
        float s = -3.402823466e+38f;
        if (j < kv) {
            if (j < valid && (!mk || mk[j])) s = srow[j];
        }
        vals[k] = s;
        mx = fmaxf(mx, s);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) sred[tid >> 5] = mx;
    __syncthreads();
    mx = sred[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sred[w]);
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float s = vals[k];
        const float e = (s > -3.0e38f) ? expf(s - mx) : 0.0f;
        vals[k] = e;
        sum += e;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();
    if ((tid & 31) == 0) sred[tid >> 5] = sum;
    __syncthreads();
    sum = sred[0];
    for (int w = 1; w < 8; ++w) sum += sred[w];
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    __half* prow = P + (size_t)m * kv;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int j = tid + k * 256;
        if (j < kv) prow[j] = (vals[k] > 0.0f) ? __float2half_rn(vals[k] * inv) : __float2half_rn(0.0f);
    }
}

__global__ void k_mqa_dense_out_bf16(const float* __restrict__ o, __nv_bfloat16* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(o[i]);
}
#endif  // !STRATA_USE_HIP

}  // namespace dsapp
}  // namespace ncx
