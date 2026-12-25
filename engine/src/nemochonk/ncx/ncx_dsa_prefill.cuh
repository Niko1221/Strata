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

// Parallel 256-thread descending scan over N_BINS (1024 or 2048) histogram bins in SMEM.
template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                              uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    if (tid < 256) {
        const int b_hi = (N_BINS - 1) - tid * BPT;
        uint32_t gsum = 0;
        #pragma unroll
        for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
        s_grp[tid] = gsum;
    }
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
template <int BS>
__global__ void __launch_bounds__(BS) k_topk_det_fast(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += BS) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];  // cached ordered keys for boundary bin when count <= 1024
    __shared__ uint32_t s_wgt[BS / 32], s_weq[BS / 32];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    // ---- Pass 1: 11 bits [31:21] (2048 bins), vectorized float4 loads ----
    for (int b = tid; b < 2048; b += BS) s_hist[b] = 0;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += BS) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += BS) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += BS) {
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
        for (int b = tid; b < 2048; b += BS) s_hist[b] = 0;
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
            for (int j4 = tid; j4 < n4; j4 += BS) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += BS) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += BS) proc_p2(__ldg(s_row + j));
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
                for (int b = tid; b < 1024; b += BS) s_hist[b] = 0;
                __syncthreads();

                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += (uint32_t)BS) {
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
                        for (int j4 = tid; j4 < n4; j4 += BS) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += BS) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += BS) proc_p3(__ldg(s_row + j));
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
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += (uint32_t)BS) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += BS) {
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
        for (int j = tid; j < kv_len; j += BS) {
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

    for (int base = 0; base < kv_len; base += 4 * BS) {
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
        for (int w = 0; w < BS / 32; ++w) if (w < warp) eq_before += s_weq[w];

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
        for (int w = 0; w < BS / 32; ++w) if (w < warp) out_pos += s_wgt[w];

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
            for (int w = 0; w < BS / 32; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void mqa_mma_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

// Whole-Row 4-Warp D-Split TC MQA Prefill (WHOLE_ROW=true, zero split-KV merge launch, sm_80+).
// 1 CTA (128 threads = 4 warps) per token (all 16 Q heads).
// Each warp owns D/4 = 64 output dims (8 m16n8 tiles = 32 float acc regs vs 128 in 1-warp TC!).
// SMEM: sm_k[16][264] + sm_v[16][264] + sm_qk[4][16][16] = 21 KiB -> 4 CTAs/SM = 16 warps/SM (8x higher occupancy!).
template <bool Sparse>
__global__ void __launch_bounds__(128, 4) k_mqa_prefill_tc_w4(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int STRIDE = 264;
    __shared__ __align__(16) __nv_bfloat16 sm_k[16][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sm_v[16][STRIDE];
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
            qreg[ks][j] = *reinterpret_cast<const uint32_t*>(
                q + (size_t)(q_base + r + (j & 1) * 8) * 256 + d0 + 2 * c + (j >> 1) * 8);
        }
    }

    auto stage_kv = [&](int offset, __nv_bfloat16 (&dst)[16][STRIDE], const __nv_bfloat16* src_base) {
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
    };

    float acc[8][4] = {};
    float m[2] = {-3.402823466e+38f, -3.402823466e+38f};
    float s[2] = {0.0f, 0.0f};

    stage_kv(0, sm_k, k);
    for (int tile = 0; tile < kv_len; tile += 16) {
        stage_kv(tile, sm_v, v);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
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
                hi[j * 2 + u] = mqa_pack_bf16(x, y);
                lo[j * 2 + u] = mqa_pack_bf16(
                    x - __bfloat162float(__float2bfloat16_rn(x)),
                    y - __bfloat162float(__float2bfloat16_rn(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        if (tile + 16 < kv_len) {
            stage_kv(tile + 16, sm_k, k);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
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
    asm volatile("cp.async.wait_group 0;" ::: "memory");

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

static bool launch_dsa_indexer_scores_fast_impl(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                                const __nv_bfloat16* idx_k_cache, float* scores,
                                                int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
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
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)idx_heads; (void)idx_dim; (void)sm_ver; (void)st;
#endif
    return false;
}

static void launch_topk_det_fast_impl(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    if (T <= 8) k_topk_det_fast<1024><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start, topk);
    else k_topk_det_fast<256><<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}

static bool launch_mqa_prefill_whole_row_impl(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                              const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                              int pos_start, int T, int n_heads, int sm_ver, cudaStream_t st) {
    if (T <= 8 || n_heads != 16) return false;
#if !defined(STRATA_USE_HIP)
    if (sm_ver >= 80) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_tc_w4<true><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            return true;
        } else {
            k_mqa_prefill_tc_w4<false><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
    static const bool v70_env = !std::getenv("NCX_MQA_V70") || std::atoi(std::getenv("NCX_MQA_V70")) != 0;
    if (sm_ver == 70 && v70_env) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_wmma_v70<true><<<T, 128, mqa70::SMEM, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start);
        } else {
            k_mqa_prefill_wmma_v70<false><<<T, 128, mqa70::SMEM, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start);
        }
        return true;
    }
#else
    (void)sm_ver;
#endif
    k_mqa_prefill_whole_row_portable<<<T, 512, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads);
    return true;
}

}  // namespace dsapp
}  // namespace ncx
