// engine/src/inkling2/hip/ink_hip_mapped_attn.hip.h
// Opt-in MappedAttention (Ye et al., arXiv:2612.30315, Sec. 3.3) for Inkling-2-Mini HIP global decode attention.
// Zero-calibration, zero-KV-movement online semantic virtual paging over 4-token blocks (up to 4 blocks = 16 tokens/page)
// with GQA-shared FP8 page scoring, 3-pass IEEE-754 radix top-K virtual-page selection, and GQA-shared sparse FlashDecode.
// Strictly opt-in under STRATA_INK_MAPPED_ATTN (default OFF -> nullptr, zero VRAM, zero kernel changes, bit-exact to stock).
// Compiles cleanly across RDNA2/RDNA3/RDNA3.5/RDNA4 (zero WMMA intrinsics required).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_common.hip.h"
#include "ink_hip_mapped_attn_cfg.hpp"
#include "ink_hip_ops.hip.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::inkling2::hip::mapped_attn {

using strata::hip_uma::GpuBuffer;
using strata::hip_uma::alloc_gpu_buffer;
using strata::hip_uma::free_gpu_buffer;

static constexpr int kMaxVisitsPerLaunch = 16;
static constexpr int kMaxAdmitJobs       = 64;

struct VisitAdmitArgs {
    const int32_t* page_table[kMaxVisitsPerLaunch];
    int            max_pages_per_slot[kMaxVisitsPerLaunch];
    const void*    k_pool[kMaxVisitsPerLaunch];
    const float*   k_scales[kMaxVisitsPerLaunch];
    uint8_t*       page_k_fp8[kMaxVisitsPerLaunch];
    float*         page_k_scale[kMaxVisitsPerLaunch];
    int4*          page_blks[kMaxVisitsPerLaunch];
    float*         page_log_n[kMaxVisitsPerLaunch];
    int32_t*       seg_page_cnt[kMaxVisitsPerLaunch];
};

struct AdmitJob {
    int32_t slot;
    int32_t seg;
    int32_t target_blk;
};

struct AdmitJobBatch {
    AdmitJob jobs[kMaxAdmitJobs];
};

// =================================================================================================
// Helper: Load 4 consecutive FP32 dims (d0..d0+3) of a single key token from Strata's paged KV pool
// =================================================================================================
template <bool FP8_KV>
__device__ __forceinline__ float4 load_paged_k4(
    const int32_t* __restrict__ pt_row,
    const void* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    int kp, int elems, int kv_off) {
    const int phys = pt_row[kp >> 6];
    const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(kp & 63);
    const size_t base = tok_base * static_cast<size_t>(elems) + static_cast<size_t>(kv_off);
    if constexpr (FP8_KV) {
        const float ks = k_scales ? k_scales[tok_base] : 1.0f;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
        float k0, k1, k2, k3;
        e4m3fn_x4_to_f32(kw, ks, k0, k1, k2, k3);
        return make_float4(k0, k1, k2, k3);
    } else {
        const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
        float k0, k1, k2, k3;
        h2_unpack(kw.x, k0, k1);
        h2_unpack(kw.y, k2, k3);
        return make_float4(k0, k1, k2, k3);
    }
}

// =================================================================================================
// Kernel 1 (device body + single/batched entry points): Segment-Parallel GPU Online Page Admission
// Block: 128 (4 waves x 32 lanes; lane owns 4 dims of head_dim=128)
// Each workgroup admits 4-token blocks [seg_b0 .. seg_b1) for one (visit, slot, kv_head, segment)
// into up to kMaxPagesPerSeg virtual pages (each up to 4 blocks = 16 tokens), storing FP8 page keys
// + scales, int4 block IDs (-1 sentinel for unused lanes), and float page_log_n.
// =================================================================================================
template <bool FP8_KV, bool CONTIGUOUS>
__device__ __forceinline__ void admit_segment_body(
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    int slot, int kvh, int seg,
    int n_kv_heads,
    int b_remote_start,
    int b_remote_end,
    int cap_segs,
    uint8_t* __restrict__ page_k_fp8,
    float* __restrict__ page_k_scale,
    int4* __restrict__ page_blks,
    float* __restrict__ page_log_n,
    int32_t* __restrict__ seg_page_cnt) {
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> dims [lane*4 .. lane*4+3]
    const int d0   = lane * 4;

    const int seg_b0 = b_remote_start + seg * kSegBlks;
    const int seg_b1 = min(b_remote_end, seg_b0 + kSegBlks);
    const size_t seg_page_base = (static_cast<size_t>(kvh) * static_cast<size_t>(cap_segs) + static_cast<size_t>(seg)) *
                                 static_cast<size_t>(kMaxPagesPerSeg);
    const int elems = n_kv_heads * kHeadDim;
    const int kv_off = kvh * kHeadDim + d0;
    const int32_t* pt_row = page_table + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);

    if (seg_b0 >= seg_b1) {
        if (tid == 0) seg_page_cnt[static_cast<size_t>(kvh) * cap_segs + seg] = 0;
        return;
    }

    if constexpr (CONTIGUOUS) {
        // Contiguous 16-token (4-block) baseline for head-to-head dilution comparison
        const int nb = seg_b1 - seg_b0;
        const int n_pages = (nb + kMaxBlksPerPage - 1) / kMaxBlksPerPage;
        for (int p = wave; p < n_pages; p += 4) {
            const int c = min(kMaxBlksPerPage, nb - p * kMaxBlksPerPage);
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            int4 blks = make_int4(-1, -1, -1, -1);
            for (int m = 0; m < c; ++m) {
                const int b = seg_b0 + p * kMaxBlksPerPage + m;
                if (m == 0) blks.x = b;
                else if (m == 1) blks.y = b;
                else if (m == 2) blks.z = b;
                else blks.w = b;
                for (int t = 0; t < kBlockToks; ++t) {
                    const float4 kv = load_paged_k4<FP8_KV>(pt_row, k_pool, k_scales, b * kBlockToks + t, elems, kv_off);
                    acc.x += kv.x; acc.y += kv.y; acc.z += kv.z; acc.w += kv.w;
                }
            }
            const float inv = 1.0f / static_cast<float>(c * kBlockToks);
            acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
            float amax = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
            amax = wave32_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float isc = 1.0f / sc;
            const uint32_t packed =
                static_cast<uint32_t>(f32_to_e4m3fn(acc.x * isc)) |
                (static_cast<uint32_t>(f32_to_e4m3fn(acc.y * isc)) << 8) |
                (static_cast<uint32_t>(f32_to_e4m3fn(acc.z * isc)) << 16) |
                (static_cast<uint32_t>(f32_to_e4m3fn(acc.w * isc)) << 24);
            const size_t gp = seg_page_base + static_cast<size_t>(p);
            *reinterpret_cast<uint32_t*>(page_k_fp8 + gp * kHeadDim + d0) = packed;
            if (lane == 0) {
                page_k_scale[gp] = sc;
                page_blks[gp]    = blks;
                page_log_n[gp]   = logf(static_cast<float>(c * kBlockToks));
            }
        }
        if (tid == 0) seg_page_cnt[static_cast<size_t>(kvh) * cap_segs + seg] = n_pages;
        return;
    }

    // Semantic MappedAttention Sec. 3.3 online admission (LDS = ~34.5 KiB)
    __shared__ alignas(16) half_t s_cnorm[kWOpen][kHeadDim]; // 16,384 B: normalized open-page centroids
    __shared__ alignas(16) half_t s_ksum[kWOpen][kHeadDim];  // 16,384 B: accumulated unnormalized K sum per open page
    __shared__ float   s_clen[kWOpen];                       //    256 B: ||c_sum|| so c_sum = c_norm * c_len
    __shared__ int32_t s_pidx[kWOpen];                       //    256 B: segment-local page index
    __shared__ int32_t s_first[kWOpen];                      //    256 B: earliest block id in page
    __shared__ int32_t s_touch[kWOpen];                      //    256 B: most recent block id in page
    __shared__ int32_t s_cnt[kWOpen];                        //    256 B: blocks currently in page (1..4)
    __shared__ int4    s_blks[kWOpen];                       //  1,024 B: block ids of open pages
    __shared__ float   s_wbest_u[4];
    __shared__ int32_t s_wbest_s[4];
    __shared__ int32_t s_n_open;
    __shared__ int32_t s_n_pages;
    __shared__ int32_t s_prev_page;
    __shared__ int32_t s_act_slot;
    __shared__ int32_t s_act_mode; // 0 = merge into s_act_slot, 1 = open new at s_act_slot (evict first if needed)
    __shared__ int32_t s_flush_slot;
    __shared__ int32_t s_lost_cap; // tracks (4 - cnt) capacity lost to early LRU evictions; guarantees s_n_pages < kMaxPagesPerSeg

    if (tid == 0) {
        s_n_open = 0;
        s_n_pages = 0;
        s_prev_page = -1;
        s_lost_cap = 0;
    }
    __syncthreads();

    auto flush_open_slot_wave0 = [&](int slot_i) {
        const int p_local = s_pidx[slot_i];
        const int cnt = s_cnt[slot_i];
        const float inv_c = 1.0f / static_cast<float>(cnt);
        const uint2 kw = *reinterpret_cast<const uint2*>(&s_ksum[slot_i][d0]);
        float k0, k1, k2, k3;
        h2_unpack(kw.x, k0, k1);
        h2_unpack(kw.y, k2, k3);
        k0 *= inv_c; k1 *= inv_c; k2 *= inv_c; k3 *= inv_c;
        float amax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        amax = wave32_max(amax);
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float isc = 1.0f / sc;
        const uint32_t packed =
            static_cast<uint32_t>(f32_to_e4m3fn(k0 * isc)) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k1 * isc)) << 8) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k2 * isc)) << 16) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k3 * isc)) << 24);
        const size_t gp = seg_page_base + static_cast<size_t>(p_local);
        *reinterpret_cast<uint32_t*>(page_k_fp8 + gp * kHeadDim + d0) = packed;
        if (lane == 0) {
            page_k_scale[gp] = sc;
            page_blks[gp]    = s_blks[slot_i];
            page_log_n[gp]   = logf(static_cast<float>(cnt * kBlockToks));
        }
    };

    float4 run_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int b_seen = 0;

    for (int b = seg_b0; b < seg_b1; ++b) {
        float4 kb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int t = 0; t < kBlockToks; ++t) {
            const float4 kt = load_paged_k4<FP8_KV>(pt_row, k_pool, k_scales, b * kBlockToks + t, elems, kv_off);
            kb.x += kt.x; kb.y += kt.y; kb.z += kt.z; kb.w += kt.w;
        }
        kb.x *= 0.25f; kb.y *= 0.25f; kb.z *= 0.25f; kb.w *= 0.25f;

        const float inv_den = 1.0f / (kN0 + static_cast<float>(b_seen));
        float4 zb = make_float4(
            kb.x - run_sum.x * inv_den,
            kb.y - run_sum.y * inv_den,
            kb.z - run_sum.z * inv_den,
            kb.w - run_sum.w * inv_den);
        run_sum.x += kb.x; run_sum.y += kb.y; run_sum.z += kb.z; run_sum.w += kb.w;
        ++b_seen;

        const float n2 = wave32_sum(zb.x * zb.x + zb.y * zb.y + zb.z * zb.z + zb.w * zb.w);
        const float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
        zb.x *= inv_n; zb.y *= inv_n; zb.z *= inv_n; zb.w *= inv_n;

        const int n_open = s_n_open;
        const int prev_p = s_prev_page;
        float local_best_u = -1e30f;
        int   local_best_s = -1;
        for (int s = wave; s < n_open; s += 4) {
            const uint2 cw = *reinterpret_cast<const uint2*>(&s_cnorm[s][d0]);
            float c0, c1, c2, c3;
            h2_unpack(cw.x, c0, c1);
            h2_unpack(cw.y, c2, c3);
            const float dot = wave32_sum(fmaf(zb.x, c0, fmaf(zb.y, c1, fmaf(zb.z, c2, zb.w * c3))));
            const float delta_tok = static_cast<float>((b - s_first[s]) * kBlockToks);
            const float span_cost = kAlpha * logf(1.0f + 0.5f * delta_tok) * kInvLnTheta;
            const float cont = (s_pidx[s] == prev_p) ? kGamma : 0.0f;
            const float u = dot + cont - span_cost;
            if (u > local_best_u || (u == local_best_u && s < local_best_s)) {
                local_best_u = u;
                local_best_s = s;
            }
        }
        if (lane == 0) {
            s_wbest_u[wave] = local_best_u;
            s_wbest_s[wave] = local_best_s;
        }
        __syncthreads();

        if (tid == 0) {
            float best_u = -1e30f;
            int   best_s = -1;
            for (int w = 0; w < 4; ++w) {
                if (s_wbest_s[w] >= 0 && (s_wbest_u[w] > best_u || (s_wbest_u[w] == best_u && s_wbest_s[w] < best_s))) {
                    best_u = s_wbest_u[w];
                    best_s = s_wbest_s[w];
                }
            }
            const float thresh = (n_open >= kWOpen) ? kTauLow : kTau;
            const bool evict_blocked = (n_open >= kWOpen) && (s_lost_cap + (kMaxBlksPerPage - 1) > kEvictCapBudget);
            const bool force_merge = (best_s >= 0) && (s_n_pages >= kMaxPagesPerSeg || evict_blocked);
            s_flush_slot = -1;
            if (best_s >= 0 && (best_u >= thresh || force_merge)) {
                s_act_mode = 0;
                s_act_slot = best_s;
                const int c = s_cnt[best_s];
                int4 bl = s_blks[best_s];
                if (c == 1) bl.y = b;
                else if (c == 2) bl.z = b;
                else bl.w = b;
                s_blks[best_s]  = bl;
                s_cnt[best_s]   = c + 1;
                s_touch[best_s] = b;
                s_prev_page     = s_pidx[best_s];
                if (c + 1 >= kMaxBlksPerPage) {
                    s_flush_slot = best_s;
                }
            } else {
                s_act_mode = 1;
                int target = n_open;
                if (n_open >= kWOpen) {
                    int lru = 0;
                    int lru_t = s_touch[0];
                    for (int s = 1; s < n_open; ++s) {
                        if (s_touch[s] < lru_t) { lru_t = s_touch[s]; lru = s; }
                    }
                    s_lost_cap += (kMaxBlksPerPage - s_cnt[lru]);
                    s_flush_slot = lru;
                    target = lru;
                } else {
                    s_n_open = n_open + 1;
                }
                s_act_slot = target;
            }
        }
        __syncthreads();

        if (wave == 0) {
            const int slot_i = s_act_slot;
            if (s_act_mode == 0) {
                const uint2 kw = *reinterpret_cast<const uint2*>(&s_ksum[slot_i][d0]);
                float k0, k1, k2, k3;
                h2_unpack(kw.x, k0, k1);
                h2_unpack(kw.y, k2, k3);
                k0 += kb.x; k1 += kb.y; k2 += kb.z; k3 += kb.w;
                *reinterpret_cast<uint2*>(&s_ksum[slot_i][d0]) = make_uint2(h2_pack(k0, k1), h2_pack(k2, k3));

                if (s_flush_slot == slot_i) {
                    flush_open_slot_wave0(slot_i);
                    const int last = s_n_open - 1;
                    if (slot_i != last) {
                        *reinterpret_cast<uint2*>(&s_cnorm[slot_i][d0]) = *reinterpret_cast<const uint2*>(&s_cnorm[last][d0]);
                        *reinterpret_cast<uint2*>(&s_ksum[slot_i][d0])  = *reinterpret_cast<const uint2*>(&s_ksum[last][d0]);
                        if (lane == 0) {
                            s_clen[slot_i]  = s_clen[last];
                            s_pidx[slot_i]  = s_pidx[last];
                            s_first[slot_i] = s_first[last];
                            s_touch[slot_i] = s_touch[last];
                            s_cnt[slot_i]   = s_cnt[last];
                            s_blks[slot_i]  = s_blks[last];
                        }
                    }
                    if (lane == 0) s_n_open = last;
                } else {
                    const float cl = s_clen[slot_i];
                    const uint2 cw = *reinterpret_cast<const uint2*>(&s_cnorm[slot_i][d0]);
                    float c0, c1, c2, c3;
                    h2_unpack(cw.x, c0, c1);
                    h2_unpack(cw.y, c2, c3);
                    c0 = fmaf(c0, cl, zb.x);
                    c1 = fmaf(c1, cl, zb.y);
                    c2 = fmaf(c2, cl, zb.z);
                    c3 = fmaf(c3, cl, zb.w);
                    const float cn2 = wave32_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
                    const float new_len = sqrtf(cn2);
                    const float inv_cn = (new_len > 1e-12f) ? (1.0f / new_len) : 0.0f;
                    *reinterpret_cast<uint2*>(&s_cnorm[slot_i][d0]) = make_uint2(h2_pack(c0 * inv_cn, c1 * inv_cn),
                                                                                 h2_pack(c2 * inv_cn, c3 * inv_cn));
                    if (lane == 0) s_clen[slot_i] = new_len;
                }
            } else {
                if (s_flush_slot >= 0) {
                    flush_open_slot_wave0(s_flush_slot);
                }
                *reinterpret_cast<uint2*>(&s_cnorm[slot_i][d0]) = make_uint2(h2_pack(zb.x, zb.y), h2_pack(zb.z, zb.w));
                *reinterpret_cast<uint2*>(&s_ksum[slot_i][d0])  = make_uint2(h2_pack(kb.x, kb.y), h2_pack(kb.z, kb.w));
                if (lane == 0) {
                    const int new_p = s_n_pages++;
                    s_clen[slot_i]  = 1.0f;
                    s_pidx[slot_i]  = new_p;
                    s_first[slot_i] = b;
                    s_touch[slot_i] = b;
                    s_cnt[slot_i]   = 1;
                    s_blks[slot_i]  = make_int4(b, -1, -1, -1);
                    s_prev_page     = new_p;
                }
            }
        }
        __syncthreads();
    }

    const int rem_open = s_n_open;
    for (int s = wave; s < rem_open; s += 4) {
        const int p_local = s_pidx[s];
        const int cnt = s_cnt[s];
        const float inv_c = 1.0f / static_cast<float>(cnt);
        const uint2 kw = *reinterpret_cast<const uint2*>(&s_ksum[s][d0]);
        float k0, k1, k2, k3;
        h2_unpack(kw.x, k0, k1);
        h2_unpack(kw.y, k2, k3);
        k0 *= inv_c; k1 *= inv_c; k2 *= inv_c; k3 *= inv_c;
        float amax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        amax = wave32_max(amax);
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float isc = 1.0f / sc;
        const uint32_t packed =
            static_cast<uint32_t>(f32_to_e4m3fn(k0 * isc)) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k1 * isc)) << 8) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k2 * isc)) << 16) |
            (static_cast<uint32_t>(f32_to_e4m3fn(k3 * isc)) << 24);
        const size_t gp = seg_page_base + static_cast<size_t>(p_local);
        *reinterpret_cast<uint32_t*>(page_k_fp8 + gp * kHeadDim + d0) = packed;
        if (lane == 0) {
            page_k_scale[gp] = sc;
            page_blks[gp]    = s_blks[s];
            page_log_n[gp]   = logf(static_cast<float>(cnt * kBlockToks));
        }
    }
    if (tid == 0) seg_page_cnt[static_cast<size_t>(kvh) * cap_segs + seg] = s_n_pages;
}

template <bool FP8_KV, bool CONTIGUOUS = false>
__global__ void __launch_bounds__(128) k_ma_admit_segment(
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    int slot, int n_kv_heads, int b_remote_start, int b_remote_end, int seg_start, int cap_segs,
    uint8_t* __restrict__ page_k_fp8,
    float* __restrict__ page_k_scale,
    int4* __restrict__ page_blks,
    float* __restrict__ page_log_n,
    int32_t* __restrict__ seg_page_cnt) {
    const int kvh = blockIdx.x;
    const int seg = seg_start + blockIdx.y;
    if (kvh >= n_kv_heads || seg >= cap_segs) return;
    admit_segment_body<FP8_KV, CONTIGUOUS>(
        page_table, max_pages_per_slot, k_pool, k_scales,
        slot, kvh, seg, n_kv_heads, b_remote_start, b_remote_end, cap_segs,
        page_k_fp8, page_k_scale, page_blks, page_log_n, seg_page_cnt);
}

// Multi-visit, multi-slot, multi-segment fused admission kernel:
// Grid: (n_kv_heads, n_jobs, n_visits) -> saturates all CUs in 1 launch instead of B * n_global_visits serial launches!
template <bool FP8_KV, bool CONTIGUOUS = false>
__global__ void __launch_bounds__(128) k_ma_admit_batch(
    VisitAdmitArgs vargs,
    AdmitJobBatch jobs,
    int n_kv_heads, int n_jobs, int n_visits, int b_remote_start, int cap_segs) {
    const int kvh = blockIdx.x;
    const int ji  = blockIdx.y;
    const int vi  = blockIdx.z;
    if (kvh >= n_kv_heads || ji >= n_jobs || vi >= n_visits) return;
    const AdmitJob job = jobs.jobs[ji];
    if (job.seg >= cap_segs) return;
    const size_t slot_page_off = static_cast<size_t>(job.slot) * n_kv_heads * cap_segs * kMaxPagesPerSeg;
    const size_t slot_cnt_off  = static_cast<size_t>(job.slot) * n_kv_heads * cap_segs;
    admit_segment_body<FP8_KV, CONTIGUOUS>(
        vargs.page_table[vi], vargs.max_pages_per_slot[vi],
        vargs.k_pool[vi], vargs.k_scales[vi],
        job.slot, kvh, job.seg, n_kv_heads, b_remote_start, job.target_blk, cap_segs,
        vargs.page_k_fp8[vi]   + slot_page_off * kHeadDim,
        vargs.page_k_scale[vi] + slot_page_off,
        vargs.page_blks[vi]    + slot_page_off,
        vargs.page_log_n[vi]   + slot_page_off,
        vargs.seg_page_cnt[vi] + slot_cnt_off);
}

// =================================================================================================
// Kernel 2: Fused GQA-Group Virtual Page Scorer (loads Q ONCE per wave across 4 pages!)
// Grid: ((P_slots + 15) / 16, n_kv_heads, B), Block: 128 (4 waves x 4 pages/wave = 16 pages/WG)
// =================================================================================================
template <int GQA>
__global__ void __launch_bounds__(128) k_ma_score_pages_gqa(
    const float* __restrict__ Q,                  // [B, n_q_heads, 128]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ pos_arr,          // [B]
    const int32_t* __restrict__ slot_n_segs,      // [max_slots] active admitted segments
    const uint8_t* __restrict__ page_k_fp8_all,   // [max_slots, n_kv, cap_segs, kMaxPagesPerSeg, 128]
    const float* __restrict__ page_k_scale_all,   // [max_slots, n_kv, cap_segs, kMaxPagesPerSeg]
    const float* __restrict__ page_log_n_all,     // [max_slots, n_kv, cap_segs, kMaxPagesPerSeg]
    const int32_t* __restrict__ seg_page_cnt_all, // [max_slots, n_kv, cap_segs]
    float* __restrict__ logits_out,               // [B, n_q_heads, p_stride]
    int B, int n_q_heads, int n_kv_heads, int cap_segs, int p_stride, int min_ctx) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh  = blockIdx.y;
    const int b    = blockIdx.z;
    if (kvh >= n_kv_heads || b >= B) return;

    const int slot = slot_ids[b];
    const int qp   = pos_arr[b];
    const int active_segs = slot_n_segs[slot];
    if (qp < min_ctx || active_segs <= 0) return;

    const int active_slots = active_segs * kMaxPagesPerSeg;
    const int base_p = blockIdx.x * 16 + wave;
    if (base_p >= active_slots) return;

    const int d0 = lane * 4;
    const float scale = rsqrtf(128.0f);
    float4 q_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * kHeadDim + d0);
        q_reg[g] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    }

    const size_t slot_kvh_seg_base = (static_cast<size_t>(slot) * n_kv_heads + kvh) * cap_segs;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int p_slot = base_p + it * 4;
        if (p_slot >= active_slots) break;

        const int seg = p_slot / kMaxPagesPerSeg;
        const int local_p = p_slot - seg * kMaxPagesPerSeg;
        const int seg_cnt = seg_page_cnt_all[slot_kvh_seg_base + seg];

        if (local_p >= seg_cnt) {
            if (lane == 0) {
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    logits_out[(static_cast<size_t>(b) * n_q_heads + kvh * GQA + g) * p_stride + p_slot] = -1e30f;
                }
            }
            continue;
        }

        const size_t gp = (slot_kvh_seg_base + seg) * kMaxPagesPerSeg + local_p;
        const float ks = page_k_scale_all[gp];
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(page_k_fp8_all + gp * kHeadDim + d0);
        float k0, k1, k2, k3;
        e4m3fn_x4_to_f32(kw, ks, k0, k1, k2, k3);
        const float log_n = page_log_n_all[gp];

#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float dot = wave32_sum(fmaf(q_reg[g].x, k0, fmaf(q_reg[g].y, k1, fmaf(q_reg[g].z, k2, q_reg[g].w * k3))));
            if (lane == 0) {
                logits_out[(static_cast<size_t>(b) * n_q_heads + kvh * GQA + g) * p_stride + p_slot] = dot + log_n;
            }
        }
    }
}

// =================================================================================================
// Kernel 3: Single-Pass 3-Stage IEEE-754 Radix Top-K Virtual Page Selector (arXiv:2612.30315 Eq. 4)
// Wave32-fused GQA softmax + O(P) radix top-K + parallel wave-0 page-block expansion.
// Grid: (n_kv_heads, B), Block: 256 (8 waves)
// =================================================================================================
template <int GQA>
__global__ void __launch_bounds__(256) k_ma_select_top_pages(
    const float* __restrict__ logits,             // [B, n_q_heads, p_stride]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ pos_arr,          // [B]
    const int32_t* __restrict__ slot_n_segs,      // [max_slots]
    const int4* __restrict__ page_blks_all,       // [max_slots, n_kv, cap_segs, kMaxPagesPerSeg]
    const int32_t* __restrict__ seg_page_cnt_all, // [max_slots, n_kv, cap_segs]
    float* __restrict__ avg_prob_buf,             // [B, n_kv_heads, p_stride]
    int32_t* __restrict__ sel_blks,               // [B, n_kv_heads, kMaxTopPages * kMaxBlksPerPage]
    int32_t* __restrict__ sel_count,              // [B, n_kv_heads]
    int B, int n_q_heads, int n_kv_heads, int cap_segs, int p_stride, int top_pages, int min_ctx) {
    const int kvh  = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (kvh >= n_kv_heads || b >= B) return;

    const int slot = slot_ids[b];
    const int qp   = pos_arr[b];
    const int active_segs = slot_n_segs[slot];
    if (qp < min_ctx || active_segs <= 0) {
        if (tid == 0) sel_count[static_cast<size_t>(b) * n_kv_heads + kvh] = 0;
        return;
    }

    const int P_slots = active_segs * kMaxPagesPerSeg;
    float* ap = avg_prob_buf + (static_cast<size_t>(b) * n_kv_heads + kvh) * p_stride;
    const int32_t* seg_cnts = seg_page_cnt_all + (static_cast<size_t>(slot) * n_kv_heads + kvh) * cap_segs;

    __shared__ float    s_wred[8][GQA];
    __shared__ float    s_gmax[GQA];
    __shared__ float    s_inv[GQA];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_picked[kMaxTopPages];
    __shared__ int4     s_picked_blks[kMaxTopPages];
    __shared__ uint32_t s_picked_cnt;
    __shared__ uint32_t s_valid_pages;
    __shared__ uint32_t s_split_bin;
    __shared__ uint32_t s_pmask;
    __shared__ uint32_t s_pval;

    const float* lg_row[GQA];
    float mx[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        lg_row[g] = logits + (static_cast<size_t>(b) * n_q_heads + kvh * GQA + g) * p_stride;
        mx[g] = -1e30f;
    }

    // Pass 1a: fused GQA max over all valid page slots (only 2 barriers total!)
    for (int p = tid; p < P_slots; p += 256) {
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            mx[g] = fmaxf(mx[g], lg_row[g][p]);
        }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float wmx = wave32_max(mx[g]);
        if (lane == 0) s_wred[wave][g] = wmx;
    }
    __syncthreads();
    if (tid < GQA) {
        float gm = s_wred[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_wred[w][tid]);
        s_gmax[tid] = gm;
    }
    __syncthreads();

    // Pass 1b: fused GQA softmax denominators (only 2 barriers total!)
    float sm[GQA];
    float gm_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        sm[g] = 0.0f;
        gm_reg[g] = s_gmax[g];
    }
    for (int p = tid; p < P_slots; p += 256) {
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float v = lg_row[g][p];
            if (v > -1e25f) sm[g] += __expf(v - gm_reg[g]);
        }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float wsm = wave32_sum(sm[g]);
        if (lane == 0) s_wred[wave][g] = wsm;
    }
    __syncthreads();
    if (tid < GQA) {
        float gs = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gs += s_wred[w][tid];
        s_inv[tid] = 1.0f / (gs + 1e-30f);
    }
    if (tid == 0) {
        s_valid_pages = 0;
        s_picked_cnt = 0;
        s_pmask = 0u;
        s_pval = 0u;
    }
    __syncthreads();

    // Pass 2: compute GQA-averaged probability for valid pages (-1.0f sentinel for padding slots)
    float inv_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) inv_reg[g] = s_inv[g];

    uint32_t local_valid = 0;
    for (int p = tid; p < P_slots; p += 256) {
        const int seg = p / kMaxPagesPerSeg;
        const int lp  = p - seg * kMaxPagesPerSeg;
        if (lp < seg_cnts[seg]) {
            float acc = 0.0f;
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                acc += __expf(lg_row[g][p] - gm_reg[g]) * inv_reg[g];
            }
            ap[p] = acc; // >= 0.0f
            ++local_valid;
        } else {
            ap[p] = -1.0f;
        }
    }
    atomicAdd(&s_valid_pages, local_valid);
    __syncthreads();

    const uint32_t k_need = min(static_cast<uint32_t>(top_pages), s_valid_pages);
    if (k_need == 0) {
        if (tid == 0) sel_count[static_cast<size_t>(b) * n_kv_heads + kvh] = 0;
        return;
    }

    if (s_valid_pages <= static_cast<uint32_t>(top_pages)) {
        for (int p = tid; p < P_slots; p += 256) {
            if (ap[p] >= 0.0f) {
                const uint32_t idx = atomicAdd(&s_picked_cnt, 1u);
                if (idx < k_need) s_picked[idx] = static_cast<uint32_t>(p);
            }
        }
        __syncthreads();
    } else {
        // 3-pass 8-bit IEEE-754 radix bucket top-K (bits 24..31, 16..23, 8..15)
        for (int shift = 24; shift >= 8; shift -= 8) {
            s_hist[tid] = 0;
            __syncthreads();
            const uint32_t pmask = s_pmask;
            const uint32_t pval  = s_pval;
            for (int p = tid; p < P_slots; p += 256) {
                const float val = ap[p];
                if (val >= 0.0f) {
                    const uint32_t bits = __float_as_uint(val);
                    if ((bits & pmask) == pval) {
                        atomicAdd(&s_hist[(bits >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                const uint32_t rem = k_need - s_picked_cnt;
                uint32_t cum = 0;
                uint32_t sb = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    const uint32_t c = s_hist[bin];
                    if (cum + c >= rem) {
                        sb = static_cast<uint32_t>(bin);
                        break;
                    }
                    cum += c;
                }
                s_split_bin = sb;
            }
            __syncthreads();
            const uint32_t split_bin = s_split_bin;
            for (int p = tid; p < P_slots; p += 256) {
                const float val = ap[p];
                if (val >= 0.0f) {
                    const uint32_t bits = __float_as_uint(val);
                    if ((bits & pmask) == pval) {
                        if (((bits >> shift) & 0xFFu) > split_bin) {
                            const uint32_t idx = atomicAdd(&s_picked_cnt, 1u);
                            if (idx < k_need) s_picked[idx] = static_cast<uint32_t>(p);
                        }
                    }
                }
            }
            __syncthreads();
            if (s_picked_cnt >= k_need) break;
            if (tid == 0) {
                s_pmask |= (0xFFu << shift);
                s_pval  |= (split_bin << shift);
            }
            __syncthreads();
        }
        // Resolve equal radix prefixes by page number, independent of wave scheduling.
        if (tid == 0 && s_picked_cnt < k_need) {
            for (int p = 0; p < P_slots && s_picked_cnt < k_need; ++p) {
                const float val = ap[p];
                if (val >= 0.0f && (__float_as_uint(val) & s_pmask) == s_pval)
                    s_picked[s_picked_cnt++] = static_cast<uint32_t>(p);
            }
        }
        __syncthreads();
    }

    // Parallel gather of selected virtual page int4 block lists into LDS, then compact output
    const int n_pg = min(static_cast<int>(s_picked_cnt), static_cast<int>(k_need));
    const int4* blks_base = page_blks_all +
        (static_cast<size_t>(slot) * n_kv_heads + kvh) * static_cast<size_t>(cap_segs) * kMaxPagesPerSeg;
    for (int i = tid; i < n_pg; i += 256) {
        // Atomic reservations order pages differently across runs. Rank the
        // unique IDs before FlashDecode so its floating-point fold is stable.
        const uint32_t page = s_picked[i];
        int rank = 0;
        for (int j = 0; j < n_pg; ++j) rank += s_picked[j] < page;
        s_picked_blks[rank] = blks_base[page];
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* out_b = sel_blks + (static_cast<size_t>(b) * n_kv_heads + kvh) * (kMaxTopPages * kMaxBlksPerPage);
        int out_n = 0;
        const int max_out = top_pages * kMaxBlksPerPage;
        for (int i = 0; i < n_pg; ++i) {
            const int4 vp = s_picked_blks[i];
            if (vp.x >= 0 && out_n < max_out) out_b[out_n++] = vp.x;
            if (vp.y >= 0 && out_n < max_out) out_b[out_n++] = vp.y;
            if (vp.z >= 0 && out_n < max_out) out_b[out_n++] = vp.z;
            if (vp.w >= 0 && out_n < max_out) out_b[out_n++] = vp.w;
        }
        sel_count[static_cast<size_t>(b) * n_kv_heads + kvh] = out_n;
    }
}

// =================================================================================================
// Kernel 4: GQA-Shared Sparse FlashDecode Split-KV (Stage 1)
// Reads each selected K/V token ONCE for all GQA (3 or 4) query heads!
// Exact Sink [0..n_sink) + Selected Remote 4-token blocks + Exact Local [rem_end..cur_pos] (with rel_bias).
// Falls back cleanly to exact dense [0..cur_pos] per row if cur_pos < min_ctx or rem_end <= n_sink.
// Grid: (n_kv_heads, B, KSPLITS), Block: 256 (8 waves)
// =================================================================================================
template <bool FP8_KV, int GQA, int KSPLITS>
__global__ void __launch_bounds__(256) k_ma_flash_decode_part(
    const float* __restrict__ Q,                  // [B, n_q_heads, 128]
    const float* __restrict__ rel_bias,           // [B, n_q_heads, max_rel]
    const float* __restrict__ sink_logit,         // [B, n_q_heads]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ pos_arr,          // [B]
    const int32_t* __restrict__ page_table,       // [max_slots, max_pages_per_slot]
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ slot_rem_end_tok, // [max_slots] exact remote boundary (multiple of 4)
    const int32_t* __restrict__ sel_blks,         // [B, n_kv_heads, kMaxTopPages * kMaxBlksPerPage]
    const int32_t* __restrict__ sel_count,        // [B, n_kv_heads]
    float* __restrict__ part_out,                 // [B, n_kv_heads, KSPLITS, GQA, 130]
    int B, int n_q_heads, int n_kv_heads, int max_rel, int n_sink, int min_ctx) {
    const int kvh  = blockIdx.x;
    const int b    = blockIdx.y;
    const int sp   = blockIdx.z;
    if (kvh >= n_kv_heads || b >= B || sp >= KSPLITS) return;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    const int slot = slot_ids[b];
    const int qp   = pos_arr[b];
    const int rem_end = slot_rem_end_tok[slot];
    const int n_rem_blks = sel_count[static_cast<size_t>(b) * n_kv_heads + kvh];
    const bool sparse_row = (qp >= min_ctx && rem_end > n_sink && rem_end <= qp + 1 && n_rem_blks > 0);

    const int n_rem_toks   = sparse_row ? (n_rem_blks * kBlockToks) : 0;
    const int n_local_toks = sparse_row ? (qp - rem_end + 1) : (qp + 1);
    const int total_sel    = sparse_row ? (n_sink + n_rem_toks + n_local_toks) : (qp + 1);

    const int chunk  = (total_sel + KSPLITS - 1) / KSPLITS;
    const int sp_beg = sp * chunk;
    const int sp_end = min(total_sel, sp_beg + chunk);

    const float scale = rsqrtf(128.0f);
    float4 q_reg[GQA];
    const float* rb_row[GQA];
    float m_run[GQA], l_run[GQA];
    float4 o_acc[GQA];

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * kHeadDim + d0);
        q_reg[g]  = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        rb_row[g] = rel_bias ? (rel_bias + (static_cast<size_t>(b) * n_q_heads + qh) * max_rel) : nullptr;
        if (sp == 0 && wave == 0 && sink_logit != nullptr) {
            m_run[g] = sink_logit[static_cast<size_t>(b) * n_q_heads + qh];
            l_run[g] = 1.0f;
        } else {
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        o_acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int elems = n_kv_heads * kHeadDim;
    const int kv_off = kvh * kHeadDim + d0;
    const int32_t* pt_row = page_table + static_cast<size_t>(slot) * max_pages_per_slot;
    const int32_t* rblks  = sel_blks + (static_cast<size_t>(b) * n_kv_heads + kvh) * (kMaxTopPages * kMaxBlksPerPage);

    for (int idx = sp_beg + wave; idx < sp_end; idx += 8) {
        int kp;
        if (!sparse_row) {
            kp = idx;
        } else if (idx < n_sink) {
            kp = idx;
        } else if (idx < n_sink + n_rem_toks) {
            const int r = idx - n_sink;
            kp = rblks[r >> 2] * kBlockToks + (r & 3);
        } else {
            kp = rem_end + (idx - n_sink - n_rem_toks);
        }

        const int phys = pt_row[kp >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(kp & 63);
        const size_t base = tok_base * static_cast<size_t>(elems) + static_cast<size_t>(kv_off);

        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            e4m3fn_x4_to_f32(kw, ks, k0, k1, k2, k3);
            e4m3fn_x4_to_f32(vw, vs, v0, v1, v2, v3);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            h2_unpack(kw.x, k0, k1); h2_unpack(kw.y, k2, k3);
            h2_unpack(vw.x, v0, v1); h2_unpack(vw.y, v2, v3);
        }

        const int dist = qp - kp;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float sc = wave32_sum(fmaf(q_reg[g].x, k0, fmaf(q_reg[g].y, k1, fmaf(q_reg[g].z, k2, q_reg[g].w * k3))));
            if (rb_row[g] && dist < max_rel) sc += rb_row[g][dist];
            const float nm = fmaxf(m_run[g], sc);
            const float al = (l_run[g] > 0.0f) ? __expf(m_run[g] - nm) : 0.0f;
            const float pv = __expf(sc - nm);
            o_acc[g].x = fmaf(o_acc[g].x, al, pv * v0);
            o_acc[g].y = fmaf(o_acc[g].y, al, pv * v1);
            o_acc[g].z = fmaf(o_acc[g].z, al, pv * v2);
            o_acc[g].w = fmaf(o_acc[g].w, al, pv * v3);
            l_run[g] = fmaf(l_run[g], al, pv);
            m_run[g] = nm;
        }
    }

    __shared__ alignas(16) float4 s_o[8][GQA][32]; // 12 or 16 KiB
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        s_o[wave][g][lane] = o_acc[g];
        if (lane == 0) {
            s_m[wave][g] = m_run[g];
            s_l[wave][g] = l_run[g];
        }
    }
    __syncthreads();

    if (wave < GQA) {
        const int g = wave;
        float gm = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w][g] > 0.0f) gm = fmaxf(gm, s_m[w][g]);
        }
        float gl = 0.0f;
        float4 ro = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gm > -1e25f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w][g] > 0.0f) {
                    const float wt = __expf(s_m[w][g] - gm);
                    gl += s_l[w][g] * wt;
                    const float4 po = s_o[w][g][lane];
                    ro.x = fmaf(wt, po.x, ro.x);
                    ro.y = fmaf(wt, po.y, ro.y);
                    ro.z = fmaf(wt, po.z, ro.z);
                    ro.w = fmaf(wt, po.w, ro.w);
                }
            }
        }
        float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * KSPLITS + sp) * GQA + g) * 130;
        *reinterpret_cast<float4*>(dst + d0) = ro;
        if (lane == 0) {
            dst[128] = gm;
            dst[129] = gl;
        }
    }
}

// =================================================================================================
// Kernel 5: Split-KV Reduction + Sigmoid Gate (Stage 2)
// Grid: (n_q_heads, B), Block: 32 (1 wave = 128 dims!)
// =================================================================================================
template <int GQA, int KSPLITS>
__global__ void __launch_bounds__(32) k_ma_flash_decode_reduce(
    const float* __restrict__ part_out,           // [B, n_kv_heads, KSPLITS, GQA, 130]
    const float* __restrict__ gate_attn,          // nullptr or [B, n_q_heads, 128]
    float* __restrict__ O_out,                    // [B, n_q_heads, 128]
    int B, int n_q_heads, int n_kv_heads) {
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (qh >= n_q_heads || b >= B) return;

    const int kvh = qh / GQA;
    const int g   = qh - kvh * GQA;
    const int d0  = lane * 4;
    const float* base_kvh = part_out + (static_cast<size_t>(b) * n_kv_heads + kvh) * KSPLITS * GQA * 130;

    float gm = -1e30f;
#pragma unroll
    for (int sp = 0; sp < KSPLITS; ++sp) {
        const float* p = base_kvh + (sp * GQA + g) * 130;
        if (p[129] > 0.0f) gm = fmaxf(gm, p[128]);
    }
    float gl = 0.0f;
    float4 ro = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (gm > -1e25f) {
#pragma unroll
        for (int sp = 0; sp < KSPLITS; ++sp) {
            const float* p = base_kvh + (sp * GQA + g) * 130;
            const float ls = p[129];
            if (ls > 0.0f) {
                const float wt = __expf(p[128] - gm);
                gl += wt * ls;
                const float4 po = *reinterpret_cast<const float4*>(p + d0);
                ro.x = fmaf(wt, po.x, ro.x);
                ro.y = fmaf(wt, po.y, ro.y);
                ro.z = fmaf(wt, po.z, ro.z);
                ro.w = fmaf(wt, po.w, ro.w);
            }
        }
    }
    const float inv_s = 1.0f / fmaxf(gl, 1e-30f);
    ro.x *= inv_s; ro.y *= inv_s; ro.z *= inv_s; ro.w *= inv_s;
    if (gate_attn != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_attn + (static_cast<size_t>(b) * n_q_heads + qh) * kHeadDim + d0);
        ro.x *= 1.0f / (1.0f + __expf(-gv.x));
        ro.y *= 1.0f / (1.0f + __expf(-gv.y));
        ro.z *= 1.0f / (1.0f + __expf(-gv.z));
        ro.w *= 1.0f / (1.0f + __expf(-gv.w));
    }
    *reinterpret_cast<float4*>(O_out + (static_cast<size_t>(b) * n_q_heads + qh) * kHeadDim + d0) = ro;
}

// =================================================================================================
// Runtime State Container (allocated ONLY when STRATA_INK_MAPPED_ATTN is enabled!)
// Uses 2 contiguous GPU slabs (page index slab + routing scratch slab) instead of 45 hipMallocs.
// =================================================================================================
struct VisitPageViews {
    uint8_t* page_k_fp8   = nullptr;
    float*   page_k_scale = nullptr;
    int4*    page_blks    = nullptr;
    float*   page_log_n   = nullptr;
    int32_t* seg_page_cnt = nullptr;
};

struct State {
    Config cfg{};
    bool is_uma = false;
    int max_slots = 1;
    int n_global_visits = 0;
    int n_q_heads = 24;
    int n_kv_heads = 8;
    int cap_segs = 0;
    int scratch_B = 0;
    int scratch_segs = 0;
    uint64_t gen = 1;

    std::vector<int32_t> h_admitted_blks; // [max_slots] remote end block, 0 if none
    std::vector<int32_t> h_n_segs;        // [max_slots] active admitted segments
    std::vector<int32_t> h_rem_end_tok;   // [max_slots] exact remote end token (admitted_blks * 4)
    bool slot_meta_dirty = true;

    GpuBuffer d_n_segs;       // [max_slots]
    GpuBuffer d_rem_end_tok;  // [max_slots]

    GpuBuffer d_page_slab;               // single contiguous allocation across all global visits
    std::vector<VisitPageViews> visits;  // non-owning views into d_page_slab

    GpuBuffer d_scratch_slab;            // single contiguous allocation for routing + split-KV scratch
    float*   p_logits    = nullptr;
    float*   p_avg_prob  = nullptr;
    int32_t* p_sel_blks  = nullptr;
    int32_t* p_sel_count = nullptr;
    float*   p_part_out  = nullptr;

    ~State() { release(); }

    void release() {
        free_gpu_buffer(d_page_slab);
        visits.clear();
        free_gpu_buffer(d_scratch_slab);
        p_logits = nullptr;
        p_avg_prob = nullptr;
        p_sel_blks = nullptr;
        p_sel_count = nullptr;
        p_part_out = nullptr;
        free_gpu_buffer(d_n_segs);
        free_gpu_buffer(d_rem_end_tok);
        h_admitted_blks.clear();
        h_n_segs.clear();
        h_rem_end_tok.clear();
        cap_segs = scratch_B = scratch_segs = 0;
    }

    bool init(const Config& c, bool uma, int slots, int n_gv, int nq, int nkv, std::string& err) {
        release();
        cfg = c;
        is_uma = uma;
        max_slots = std::max(1, slots);
        n_global_visits = n_gv;
        n_q_heads = nq;
        n_kv_heads = nkv;
        h_admitted_blks.assign(max_slots, 0);
        h_n_segs.assign(max_slots, 0);
        h_rem_end_tok.assign(max_slots, 0);
        slot_meta_dirty = true;
        visits.resize(n_global_visits);
        if (alloc_gpu_buffer(d_n_segs, static_cast<size_t>(max_slots) * sizeof(int32_t), is_uma) != hipSuccess ||
            alloc_gpu_buffer(d_rem_end_tok, static_cast<size_t>(max_slots) * sizeof(int32_t), is_uma) != hipSuccess) {
            (void)hipGetLastError();
            err = "[ink-hip] mapped_attn slot metadata alloc failed";
            release();
            return false;
        }
        return true;
    }

    void reset_slot(int slot) {
        if (slot < 0 || slot >= max_slots) return;
        if (h_admitted_blks[slot] != 0 || h_n_segs[slot] != 0 || h_rem_end_tok[slot] != 0) {
            h_admitted_blks[slot] = 0;
            h_n_segs[slot] = 0;
            h_rem_end_tok[slot] = 0;
            slot_meta_dirty = true;
        }
    }

    void truncate_slot(int slot, int keep_len) {
        if (slot < 0 || slot >= max_slots) return;
        if (h_rem_end_tok[slot] > 0 && keep_len < h_rem_end_tok[slot] + cfg.n_local) {
            reset_slot(slot);
        }
    }

    // Grow per-visit page index + routing scratch lazily (1 slab alloc per growth instead of 45!)
    bool ensure_capacity(int need_segs, int B, hipStream_t stream, bool& grew_out, std::string& err) {
        grew_out = false;
        if (need_segs > cap_segs) {
            const int new_cap = compute_seg_cap(need_segs, max_slots);
            const size_t total_pages = static_cast<size_t>(max_slots) * n_kv_heads * new_cap * kMaxPagesPerSeg;
            const size_t total_cnts  = static_cast<size_t>(max_slots) * n_kv_heads * new_cap;

            const size_t b_k   = align_up_256(total_pages * kHeadDim);
            const size_t b_sc  = align_up_256(total_pages * sizeof(float));
            const size_t b_blk = align_up_256(total_pages * sizeof(int4));
            const size_t b_ln  = align_up_256(total_pages * sizeof(float));
            const size_t b_cnt = align_up_256(total_cnts  * sizeof(int32_t));
            const size_t per_visit_bytes = b_k + b_sc + b_blk + b_ln + b_cnt;
            const size_t slab_bytes = per_visit_bytes * static_cast<size_t>(n_global_visits);

            // Check discrete VRAM headroom before allocating (reserve 64 MiB for elastic KV / driver)
            if (!is_uma) {
                size_t vfree = 0, vtot = 0;
                if (hipMemGetInfo(&vfree, &vtot) == hipSuccess) {
                    const size_t avail = vfree + d_page_slab.bytes;
                    if (slab_bytes + (64ULL << 20) > avail) {
                        err = "[ink-hip] mapped_attn page index exceeds VRAM headroom";
                        return false;
                    }
                    // Free old slab before growing if we cannot fit old + new simultaneously
                    if (d_page_slab.bytes > 0 && slab_bytes + (64ULL << 20) > vfree) {
                        (void)hipStreamSynchronize(stream);
                        free_gpu_buffer(d_page_slab);
                        cap_segs = 0;
                        std::fill(h_admitted_blks.begin(), h_admitted_blks.end(), 0);
                        std::fill(h_n_segs.begin(), h_n_segs.end(), 0);
                        std::fill(h_rem_end_tok.begin(), h_rem_end_tok.end(), 0);
                        slot_meta_dirty = true;
                        ++gen;
                    }
                } else {
                    (void)hipGetLastError();
                }
            }

            GpuBuffer new_slab{};
            if (alloc_gpu_buffer(new_slab, slab_bytes, is_uma) != hipSuccess) {
                (void)hipGetLastError();
                err = "[ink-hip] mapped_attn page index slab alloc failed";
                return false;
            }
            if (d_page_slab.bytes > 0) {
                (void)hipStreamSynchronize(stream);
                free_gpu_buffer(d_page_slab);
            }
            d_page_slab = new_slab;
            uint8_t* base = reinterpret_cast<uint8_t*>(d_page_slab.dev_ptr);
            for (int gv = 0; gv < n_global_visits; ++gv) {
                uint8_t* vp = base + static_cast<size_t>(gv) * per_visit_bytes;
                visits[gv].page_k_fp8   = vp;
                visits[gv].page_k_scale = reinterpret_cast<float*>(vp + b_k);
                visits[gv].page_blks    = reinterpret_cast<int4*>(vp + b_k + b_sc);
                visits[gv].page_log_n   = reinterpret_cast<float*>(vp + b_k + b_sc + b_blk);
                visits[gv].seg_page_cnt = reinterpret_cast<int32_t*>(vp + b_k + b_sc + b_blk + b_ln);
            }
            cap_segs = new_cap;
            std::fill(h_admitted_blks.begin(), h_admitted_blks.end(), 0);
            std::fill(h_n_segs.begin(), h_n_segs.end(), 0);
            std::fill(h_rem_end_tok.begin(), h_rem_end_tok.end(), 0);
            slot_meta_dirty = true;
            ++gen;
            grew_out = true;
        }

        if (B > scratch_B || cap_segs > scratch_segs) {
            const int new_B = std::max(B, std::max(1, scratch_B));
            const int new_S = std::max(cap_segs, 1);
            const size_t p_stride = static_cast<size_t>(new_S) * kMaxPagesPerSeg;
            const size_t b_lg  = align_up_256(static_cast<size_t>(new_B) * n_q_heads  * p_stride * sizeof(float));
            const size_t b_ap  = align_up_256(static_cast<size_t>(new_B) * n_kv_heads * p_stride * sizeof(float));
            const size_t b_sb  = align_up_256(static_cast<size_t>(new_B) * n_kv_heads * kMaxTopPages * kMaxBlksPerPage * sizeof(int32_t));
            const size_t b_sc  = align_up_256(static_cast<size_t>(new_B) * n_kv_heads * sizeof(int32_t));
            const size_t b_pt  = align_up_256(static_cast<size_t>(new_B) * n_kv_heads * 8u * 4u * 130u * sizeof(float));
            const size_t tot_s = b_lg + b_ap + b_sb + b_sc + b_pt;

            if (d_scratch_slab.bytes > 0) {
                (void)hipStreamSynchronize(stream);
                free_gpu_buffer(d_scratch_slab);
            }
            if (alloc_gpu_buffer(d_scratch_slab, tot_s, is_uma) != hipSuccess) {
                (void)hipGetLastError();
                p_logits = p_avg_prob = p_part_out = nullptr;
                p_sel_blks = p_sel_count = nullptr;
                scratch_B = scratch_segs = 0;
                err = "[ink-hip] mapped_attn routing scratch slab alloc failed";
                return false;
            }
            uint8_t* sp = reinterpret_cast<uint8_t*>(d_scratch_slab.dev_ptr);
            p_logits    = reinterpret_cast<float*>(sp);
            p_avg_prob  = reinterpret_cast<float*>(sp + b_lg);
            p_sel_blks  = reinterpret_cast<int32_t*>(sp + b_lg + b_ap);
            p_sel_count = reinterpret_cast<int32_t*>(sp + b_lg + b_ap + b_sb);
            p_part_out  = reinterpret_cast<float*>(sp + b_lg + b_ap + b_sb + b_sc);
            scratch_B = new_B;
            scratch_segs = new_S;
            ++gen;
            grew_out = true;
        }
        return true;
    }

    // Ensure all newly-remote 4-token blocks for every slot in this decode batch are admitted on GPU.
    // Runs BEFORE HIP Graph capture/launch; fuses all dirty (visit, slot, seg) jobs into 1 kernel launch!
    template <class PoolVec>
    bool prepare_batch_admission(
        const std::vector<int32_t>& slot_ids,
        const std::vector<int32_t>& pos_arr,
        const PoolVec& glob_pools,
        hipStream_t stream,
        bool& grew_out,
        int& max_active_segs_out,
        std::string& err) {
        grew_out = false;
        max_active_segs_out = 0;
        const int B = static_cast<int>(slot_ids.size());
        const int b_start = cfg.n_sink / kBlockToks;

        // First pass: check maximum segments required across batch (using aligned bound so post-grow fits)
        int max_need_segs = 0;
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            const int qp = pos_arr[b];
            if (s < 0 || s >= max_slots || qp < cfg.min_ctx) continue;
            const int aligned_tok = compute_target_rem_tok(0, qp, cfg);
            if (aligned_tok <= cfg.n_sink) continue;
            const int target_blk = aligned_tok / kBlockToks;
            const int n_segs = (target_blk - b_start + kSegBlks - 1) / kSegBlks;
            if (n_segs > max_need_segs) max_need_segs = n_segs;
        }
        if (max_need_segs == 0) {
            if (slot_meta_dirty) {
                if (hipMemcpyAsync(d_n_segs.dev_ptr, h_n_segs.data(), static_cast<size_t>(max_slots) * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(d_rem_end_tok.dev_ptr, h_rem_end_tok.data(), static_cast<size_t>(max_slots) * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)hipGetLastError();
                    err = "[ink-hip] mapped_attn slot meta sync failed";
                    return false;
                }
                slot_meta_dirty = false;
            }
            return true;
        }

        if (!ensure_capacity(max_need_segs, B, stream, grew_out, err)) return false;

        // Second pass: collect all dirty (slot, seg, target_blk) jobs across the batch
        std::vector<AdmitJob> dirty_jobs;
        for (int b = 0; b < B; ++b) {
            const int s = slot_ids[b];
            const int qp = pos_arr[b];
            if (s < 0 || s >= max_slots || qp < cfg.min_ctx) continue;
            const int target_rem_tok = compute_target_rem_tok(h_rem_end_tok[s], qp, cfg);
            if (target_rem_tok <= cfg.n_sink) continue;
            const int target_blk = target_rem_tok / kBlockToks;
            const int n_segs = (target_blk - b_start + kSegBlks - 1) / kSegBlks;
            if (n_segs > max_active_segs_out) max_active_segs_out = n_segs;

            int prev_blk = h_admitted_blks[s];
            if (target_blk < prev_blk) {
                prev_blk = 0; // slot rolled back without explicit hook; re-admit cleanly
            }
            if (target_blk > prev_blk) {
                const int seg_begin = (prev_blk <= b_start) ? 0 : ((prev_blk - b_start) / kSegBlks);
                for (int seg = seg_begin; seg < n_segs; ++seg) {
                    dirty_jobs.push_back(AdmitJob{s, seg, target_blk});
                }
                h_admitted_blks[s] = target_blk;
                h_n_segs[s] = n_segs;
                h_rem_end_tok[s] = target_rem_tok;
                slot_meta_dirty = true;
            }
        }

        // Launch fused multi-visit, multi-slot admission kernel(s)
        if (!dirty_jobs.empty()) {
            for (int v0 = 0; v0 < n_global_visits; ) {
                const bool is_fp8 = glob_pools[v0].is_fp8;
                VisitAdmitArgs vargs{};
                int nv = 0;
                while (v0 + nv < n_global_visits && nv < kMaxVisitsPerLaunch && glob_pools[v0 + nv].is_fp8 == is_fp8) {
                    const auto& kvp = glob_pools[v0 + nv];
                    const auto& vi  = visits[v0 + nv];
                    vargs.page_table[nv]         = reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr);
                    vargs.max_pages_per_slot[nv] = kvp.max_pages_per_slot;
                    vargs.k_pool[nv]             = kvp.k_pool.dev_ptr;
                    vargs.k_scales[nv]           = is_fp8 ? reinterpret_cast<const float*>(kvp.k_scales.dev_ptr) : nullptr;
                    vargs.page_k_fp8[nv]         = vi.page_k_fp8;
                    vargs.page_k_scale[nv]       = vi.page_k_scale;
                    vargs.page_blks[nv]          = vi.page_blks;
                    vargs.page_log_n[nv]         = vi.page_log_n;
                    vargs.seg_page_cnt[nv]       = vi.seg_page_cnt;
                    ++nv;
                }
                for (size_t j0 = 0; j0 < dirty_jobs.size(); j0 += kMaxAdmitJobs) {
                    const int nj = static_cast<int>(std::min<size_t>(kMaxAdmitJobs, dirty_jobs.size() - j0));
                    AdmitJobBatch jb{};
                    for (int k = 0; k < nj; ++k) jb.jobs[k] = dirty_jobs[j0 + k];
                    const dim3 agrid(n_kv_heads, nj, nv);
                    if (is_fp8) {
                        if (cfg.contiguous_pages) {
                            k_ma_admit_batch<true, true><<<agrid, 128, 0, stream>>>(vargs, jb, n_kv_heads, nj, nv, b_start, cap_segs);
                        } else {
                            k_ma_admit_batch<true, false><<<agrid, 128, 0, stream>>>(vargs, jb, n_kv_heads, nj, nv, b_start, cap_segs);
                        }
                    } else {
                        if (cfg.contiguous_pages) {
                            k_ma_admit_batch<false, true><<<agrid, 128, 0, stream>>>(vargs, jb, n_kv_heads, nj, nv, b_start, cap_segs);
                        } else {
                            k_ma_admit_batch<false, false><<<agrid, 128, 0, stream>>>(vargs, jb, n_kv_heads, nj, nv, b_start, cap_segs);
                        }
                    }
                }
                v0 += nv;
            }
        }

        if (slot_meta_dirty) {
            if (hipMemcpyAsync(d_n_segs.dev_ptr, h_n_segs.data(), static_cast<size_t>(max_slots) * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(d_rem_end_tok.dev_ptr, h_rem_end_tok.data(), static_cast<size_t>(max_slots) * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                (void)hipGetLastError();
                err = "[ink-hip] mapped_attn slot meta H2D failed";
                return false;
            }
            slot_meta_dirty = false;
        }
        return true;
    }

    // Launch all 4 MappedAttention decode kernels for one global visit `gv` (100% HIP-Graph safe!)
    template <class KvPool>
    void launch_decode(
        int gv,
        const float* Q,
        const float* gate_attn,
        const float* rel_bias,
        const float* sink_logit,
        const int32_t* slot_ids_dev,
        const int32_t* pos_dev,
        const KvPool& kvp,
        float* O_out,
        int B, int max_rel, int max_active_segs,
        hipStream_t stream) const {
        const auto& vi = visits[gv];
        const int p_stride = scratch_segs * kMaxPagesPerSeg;
        const int p_launch = std::max(1, max_active_segs) * kMaxPagesPerSeg;
        const dim3 score_grid((p_launch + 15) / 16, n_kv_heads, B);
        const dim3 sel_grid(n_kv_heads, B);

        const int32_t* d_ns  = reinterpret_cast<const int32_t*>(d_n_segs.dev_ptr);
        const int32_t* d_rem = reinterpret_cast<const int32_t*>(d_rem_end_tok.dev_ptr);

        const int32_t* pt_dev = reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr);
        const float* ks_dev = kvp.is_fp8 ? reinterpret_cast<const float*>(kvp.k_scales.dev_ptr) : nullptr;
        const float* vs_dev = kvp.is_fp8 ? reinterpret_cast<const float*>(kvp.v_scales.dev_ptr) : nullptr;

        auto dispatch_gqa = [&](auto gqa_tag) {
            constexpr int GQA = decltype(gqa_tag)::value;
            k_ma_score_pages_gqa<GQA><<<score_grid, 128, 0, stream>>>(
                Q, slot_ids_dev, pos_dev, d_ns,
                vi.page_k_fp8, vi.page_k_scale, vi.page_log_n, vi.seg_page_cnt,
                p_logits, B, n_q_heads, n_kv_heads, cap_segs, p_stride, cfg.min_ctx);
            k_ma_select_top_pages<GQA><<<sel_grid, 256, 0, stream>>>(
                p_logits, slot_ids_dev, pos_dev, d_ns, vi.page_blks, vi.seg_page_cnt,
                p_avg_prob, p_sel_blks, p_sel_count, B, n_q_heads, n_kv_heads, cap_segs, p_stride, cfg.top_pages, cfg.min_ctx);

            auto dispatch_splits = [&](auto sp_tag) {
                constexpr int KS = decltype(sp_tag)::value;
                if (kvp.is_fp8) {
                    k_ma_flash_decode_part<true, GQA, KS><<<dim3(n_kv_heads, B, KS), 256, 0, stream>>>(
                        Q, rel_bias, sink_logit, slot_ids_dev, pos_dev,
                        pt_dev, kvp.max_pages_per_slot, kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, ks_dev, vs_dev,
                        d_rem, p_sel_blks, p_sel_count, p_part_out, B, n_q_heads, n_kv_heads, max_rel, cfg.n_sink, cfg.min_ctx);
                } else {
                    k_ma_flash_decode_part<false, GQA, KS><<<dim3(n_kv_heads, B, KS), 256, 0, stream>>>(
                        Q, rel_bias, sink_logit, slot_ids_dev, pos_dev,
                        pt_dev, kvp.max_pages_per_slot, kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        d_rem, p_sel_blks, p_sel_count, p_part_out, B, n_q_heads, n_kv_heads, max_rel, cfg.n_sink, cfg.min_ctx);
                }
                k_ma_flash_decode_reduce<GQA, KS><<<dim3(n_q_heads, B), 32, 0, stream>>>(
                    p_part_out, gate_attn, O_out, B, n_q_heads, n_kv_heads);
            };

            const int ks = compute_ksplits(B);
            if (ks == 8)      dispatch_splits(std::integral_constant<int, 8>{});
            else if (ks == 4) dispatch_splits(std::integral_constant<int, 4>{});
            else              dispatch_splits(std::integral_constant<int, 2>{});
        };

        if (n_q_heads == n_kv_heads * 3)      dispatch_gqa(std::integral_constant<int, 3>{});
        else if (n_q_heads == n_kv_heads * 4) dispatch_gqa(std::integral_constant<int, 4>{});
    }
};

}  // namespace strata::inkling2::hip::mapped_attn
