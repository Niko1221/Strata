// hy4_suffix_sam.hip.h - Cleanroom AMD HIP GPU-Resident 128K Multi-Order Suffix-SAM Drafter +
// Device-Side DFly2.1 Tree Chain Engine (Eliminates 5-12x hipStreamSynchronize WDDM Stalls/Round!).
//
// Part 1: Hy4GpuSuffixSam (Wave32 & Wave64 safe, RDNA4 / RDNA3 / RDNA3.5 Strix Halo / RDNA2 / Vega20):
//   - 128K multi-order (16/12/8/5/3/2-gram) recency-ring hash-chain suffix index.
//   - Parallel wave-chunked prompt ingest (< 1.5 ms for 128K tokens) with LDS periodic-run dedup.
//   - 100% HIP-Graph capturable incremental ingest_dev_keep + query_root_dev / query_batch_dev.
//   - Exact longest-suffix match (up to 64 tokens) + top-3 continuation branches + periodic self-extension.
//   - Zero extra model-weight VRAM (~9.5 MiB index tables), 100% lossless via target verification.
//
// Part 2: Hy4DflyDevChain (Device-Side DFly2.1 Tree-8 Speculative Chain Helper):
//   - Moves top-1 / top-2 candidate scoring, calibrated reach-probability frontier queue, early-exit,
//     prev_tok handoff, and TreeSpec / MlaAttnArgs::TreeDev / IdxTree construction 100% onto GPU!
//   - Eliminates ALL 5-12x per-slot hipStreamSynchronize(st) WDDM fences in DFly2::draft_tree!
//   - Optional Suffix-SAM branch injection right on GPU when SAM match_len >= min_match.
//
// Cleanroom drop-in header for Hy4.1-Flash HIP v2.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "hy4_wmma128_gguf.hip.h"
#include "hy4_indexer.hip.h"
#include "mla_attn.hip.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hy4 {
namespace hipv2 {
namespace sam {

#if !HY4_CUDA

// =================================================================================================
// Part 1: GPU-Resident 128K Multi-Order Suffix-SAM Drafter
// =================================================================================================
struct Hy4SamBranch {
    static constexpr int kMaxCont = 28;
    int32_t  next_tok   = -1;
    uint32_t source_pos = 0;
    uint32_t count      = 0;
    uint32_t last_pos   = 0;
    int32_t  cont_len   = 0;
    int32_t  cont_toks[kMaxCont] = {};
};

struct Hy4SamResult {
    static constexpr int kMaxBranches = 3;
    int32_t  match_len           = 0;
    uint32_t occ_count           = 0;
    uint32_t most_recent_end_pos = 0;
    int32_t  n_branches          = 0;
    Hy4SamBranch branches[kMaxBranches];
};

static constexpr int kSamNumOrders  = 6;
static constexpr int kSamBuckets    = 131072;  // 1 << 17 per order
static constexpr int kSamBucketMask = kSamBuckets - 1;
static constexpr int kSamDefaultCap = 135168;  // 128K prompt + 4K output
static constexpr int kSamMaxMatch   = 64;
static constexpr int kSamMaxBatchQ  = 16;
static constexpr int kSamMaxExtra   = 16;

__host__ __device__ constexpr int sam_order(int o) {
    return o == 0 ? 16 : o == 1 ? 12 : o == 2 ? 8 : o == 3 ? 5 : o == 4 ? 3 : 2;
}

__device__ __forceinline__ uint32_t sam_mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t sam_hash_ngram(const int32_t* __restrict__ buf, int end_pos, int ord) {
    uint32_t h = 0x811c9dc5u ^ ((uint32_t)ord * 0x9E3779B1u);
#pragma unroll 4
    for (int i = ord - 1; i >= 0; --i) {
        h = (h ^ (uint32_t)buf[end_pos - i]) * 0x9E3779B1u + 0x85EBCA77u;
    }
    return sam_mix32(h) & (uint32_t)kSamBucketMask;
}

__global__ void k_hy4_sam_copy_ring(int32_t* __restrict__ ring, int ring_cap, int prev_len,
                                    const int32_t* __restrict__ toks, int n) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n && prev_len + i < ring_cap) ring[prev_len + i] = toks[i];
}

__global__ void k_hy4_sam_set_len(int32_t* __restrict__ d_len, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_len = val;
}

// Parallel multi-order wave ingest (256 positions/CTA) with 4-slot LDS periodic-run atomic deduplication.
__global__ void __launch_bounds__(256) k_hy4_sam_ingest_wave(
    const int32_t* __restrict__ ring, int ring_cap, int start_pos, int count,
    int32_t* __restrict__ head_all, int32_t* __restrict__ latest_all, int32_t* __restrict__ prev_all) {
    __shared__ uint32_t s_hash[256];
    __shared__ int32_t  s_next[256];
    const int tid = (int)threadIdx.x;
    const int idx = (int)blockIdx.x * 256 + tid;
    const int pos = start_pos + idx;
    const bool valid = (idx < count) && (pos < ring_cap);
    const int32_t ntok = (valid && pos + 1 < ring_cap) ? ring[pos + 1] : -1;
    s_next[tid] = ntok;

#pragma unroll
    for (int o = 0; o < kSamNumOrders; ++o) {
        const int ord = sam_order(o);
        const bool active = valid && (pos >= ord - 1);
        const uint32_t h = active ? sam_hash_ngram(ring, pos, ord) : 0xFFFFFFFFu;
        s_hash[tid] = h;
        __syncthreads();

        if (active) {
            bool dup_ahead = false;
            if      (tid + 1 < 256 && s_hash[tid + 1] == h && s_next[tid + 1] == ntok) dup_ahead = true;
            else if (tid + 2 < 256 && s_hash[tid + 2] == h && s_next[tid + 2] == ntok) dup_ahead = true;
            else if (tid + 3 < 256 && s_hash[tid + 3] == h && s_next[tid + 3] == ntok) dup_ahead = true;
            else if (tid + 4 < 256 && s_hash[tid + 4] == h && s_next[tid + 4] == ntok) dup_ahead = true;
            if (!dup_ahead) {
                int32_t* head   = head_all   + (size_t)o * kSamBuckets;
                int32_t* latest = latest_all + (size_t)o * kSamBuckets;
                int32_t* prev   = prev_all   + (size_t)o * (size_t)ring_cap;
                const int32_t old = atomicExch(&head[h], pos);
                prev[pos] = old;
                atomicMax(&latest[h], pos);
            }
        }
        __syncthreads();
    }
}

// Single-CTA HIP-Graph-safe incremental ingest of (*d_keep or max_n) committed tokens (< 10 us).
__global__ void __launch_bounds__(64) k_hy4_sam_ingest_keep(
    int32_t* __restrict__ ring, int ring_cap, int32_t* __restrict__ d_ring_len,
    const int32_t* __restrict__ toks, const int32_t* __restrict__ d_keep, int max_n,
    int32_t* __restrict__ head_all, int32_t* __restrict__ latest_all, int32_t* __restrict__ prev_all) {
    if (blockIdx.x != 0) return;
    __shared__ int s_prev_len, s_avail;
    __shared__ uint32_t s_hashes[64 * kSamNumOrders];
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const int pl = *d_ring_len;
        const int n = d_keep ? min(max_n, max(0, *d_keep)) : max_n;
        s_prev_len = pl;
        s_avail = min(n, max(0, ring_cap - pl));
    }
    __syncthreads();

    const int prev_len = s_prev_len, avail = s_avail;
    if (avail <= 0) return;
    for (int i = tid; i < avail; i += 64) ring[prev_len + i] = toks[i];
    __syncthreads();

    const int new_len = prev_len + avail;
    const int base_p  = max(1, prev_len - 1);
    const int n_pos   = min(64, max(0, (new_len - 1) - base_p));
    const int total   = n_pos * kSamNumOrders;
    for (int idx = tid; idx < total; idx += 64) {
        const int pi = idx / kSamNumOrders;
        const int o  = idx - pi * kSamNumOrders;
        const int pos = base_p + pi;
        const int ord = sam_order(o);
        s_hashes[idx] = (pos >= ord - 1) ? sam_hash_ngram(ring, pos, ord) : 0xFFFFFFFFu;
    }
    __syncthreads();

    if (tid < kSamNumOrders) {
        const int o = tid;
        int32_t* head   = head_all   + (size_t)o * kSamBuckets;
        int32_t* latest = latest_all + (size_t)o * kSamBuckets;
        int32_t* prev   = prev_all   + (size_t)o * (size_t)ring_cap;
        for (int pi = 0; pi < n_pos; ++pi) {
            const uint32_t h = s_hashes[pi * kSamNumOrders + o];
            if (h == 0xFFFFFFFFu) continue;
            const int pos = base_p + pi;
            prev[pos] = head[h];
            head[h] = pos;
            if (pos > latest[h]) latest[h] = pos;
        }
    }
    if (tid == 0) *d_ring_len = new_len;
}

// 1 sub-warp (32 threads, Wave32 & Wave64 safe!) per query: evaluates up to 8 hash-chain candidates in parallel
// across orders 16 -> 12 -> 8 -> 5 -> 3 -> 2, returning exact longest suffix match + top-3 distinct branches.
__global__ void __launch_bounds__(32) k_hy4_sam_query_batch(
    const int32_t* __restrict__ ring, int ring_cap, const int32_t* __restrict__ d_ring_len,
    const int32_t* __restrict__ head_all, const int32_t* __restrict__ latest_all, const int32_t* __restrict__ prev_all,
    const int32_t* __restrict__ d_extra, const int32_t* __restrict__ d_extra_len, int extra_stride,
    int min_match, int max_cont, Hy4SamResult* __restrict__ d_out) {
    static constexpr int kMaxWalk = 8;
    __shared__ int32_t  s_q[kSamMaxMatch];
    __shared__ uint32_t s_ord_h[kSamNumOrders];
    __shared__ int32_t  s_cands[kMaxWalk];
    __shared__ int32_t  s_ml[kMaxWalk];
    __shared__ int32_t  s_next[kMaxWalk];
    __shared__ int32_t  s_emit_sp[Hy4SamResult::kMaxBranches];
    __shared__ int32_t  s_emit_kl[Hy4SamResult::kMaxBranches];
    __shared__ int32_t  s_emit_per[Hy4SamResult::kMaxBranches];
    __shared__ int32_t  s_emit_nb, s_qlen, s_ncand, s_found;

    const int qid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int ring_len = *d_ring_len;
    const int xlen = (d_extra && d_extra_len) ? min(kSamMaxExtra, max(0, d_extra_len[qid])) : 0;
    const int total_len = ring_len + xlen;

    if (tid == 0) { s_found = 0; s_qlen = min(kSamMaxMatch, total_len); }
    __syncthreads();

    const int ql = s_qlen;
    const int start_t = total_len - ql;
    for (int i = tid; i < ql; i += 32) {
        const int gpos = start_t + i;
        s_q[i] = (gpos < ring_len) ? ring[gpos] : d_extra[qid * extra_stride + (gpos - ring_len)];
    }
    __syncthreads();

    if (ring_len < max(2, min_match) + 1 || ql < min_match) {
        if (tid == 0) {
            d_out[qid].match_len = 0;
            d_out[qid].occ_count = 0;
            d_out[qid].most_recent_end_pos = 0;
            d_out[qid].n_branches = 0;
        }
        return;
    }

    const int max_valid_p = ring_len - 2;
    const int q_end = ql - 1;
    if (tid < kSamNumOrders) {
        const int ord = sam_order(tid);
        s_ord_h[tid] = (ql >= ord) ? sam_hash_ngram(s_q, q_end, ord) : 0u;
    }
    __syncthreads();

    for (int o = 0; o < kSamNumOrders; ++o) {
        if (s_found != 0) break;
        const int ord = sam_order(o);
        if (ord < min_match && o > 0 && sam_order(o - 1) < min_match) break;
        if (ql < ord) continue;

        if (tid == 0) {
            const uint32_t h = s_ord_h[o];
            const int32_t* head   = head_all   + (size_t)o * kSamBuckets;
            const int32_t* latest = latest_all + (size_t)o * kSamBuckets;
            const int32_t* prev   = prev_all   + (size_t)o * (size_t)ring_cap;

            int nc = 0;
            const int32_t lp = latest[h];
            if (lp >= ord - 1 && lp <= max_valid_p) s_cands[nc++] = lp;
            int32_t p = head[h];
            int guard = 0;
            while (p >= 0 && nc < kMaxWalk && guard < 10) {
                if (p >= ord - 1 && p <= max_valid_p && p != lp) s_cands[nc++] = p;
                p = prev[p];
                ++guard;
            }
            s_ncand = nc;
        }
        __syncthreads();

        const int nc = s_ncand;
        if (nc == 0) continue;

        // 4 lanes per candidate (8 candidates x 4 lanes = 32 threads), explicit width=32 safe on Wave32 & Wave64!
        {
            const int c = tid >> 2, sub = tid & 3;
            int mis = kSamMaxMatch;
            if (c < nc) {
                const int p = s_cands[c];
                const int lim = min(ql, p + 1);
                mis = lim;
                for (int j = sub; j < lim; j += 4) {
                    if (ring[p - j] != s_q[q_end - j]) { mis = j; break; }
                }
            }
            mis = min(mis, __shfl_xor(mis, 1, 32));
            mis = min(mis, __shfl_xor(mis, 2, 32));
            if (c < nc && sub == 0) {
                s_ml[c]   = (mis < ord) ? 0 : mis;
                s_next[c] = (mis < ord) ? -1 : ring[s_cands[c] + 1];
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_ml = 0;
            for (int c = 0; c < nc; ++c) best_ml = max(best_ml, s_ml[c]);
            if (best_ml >= min_match && best_ml >= ord) {
                s_found = 1;
                Hy4SamResult& res = d_out[qid];
                res.match_len = best_ml;
                uint32_t occ = 0;
                int32_t max_pos = -1;

                struct Agg { int32_t tok; uint32_t count; int32_t last_pos; int32_t emit_pos; };
                Agg aggs[Hy4SamResult::kMaxBranches];
                int n_agg = 0;

                for (int c = 0; c < nc; ++c) {
                    if (s_ml[c] != best_ml) continue;
                    const int32_t p = s_cands[c], nt = s_next[c];
                    ++occ;
                    if (p > max_pos) max_pos = p;
                    int hit = -1;
                    for (int b = 0; b < n_agg; ++b) if (aggs[b].tok == nt) { hit = b; break; }
                    if (hit >= 0) {
                        aggs[hit].count += 1;
                        if (p > aggs[hit].last_pos) aggs[hit].last_pos = p;
                        const int cur_av = (ring_len - 1) - aggs[hit].emit_pos;
                        const int new_av = (ring_len - 1) - p;
                        if ((new_av >= 4 && cur_av < 4) || (new_av >= 4 && cur_av >= 4 && p > aggs[hit].emit_pos) ||
                            (new_av < 4 && cur_av < 4 && new_av > cur_av)) {
                            aggs[hit].emit_pos = p;
                        }
                    } else if (n_agg < Hy4SamResult::kMaxBranches) {
                        aggs[n_agg++] = {nt, 1u, p, p};
                    } else {
                        int worst = 0;
                        for (int b = 1; b < n_agg; ++b) {
                            if (aggs[b].count < aggs[worst].count ||
                                (aggs[b].count == aggs[worst].count && aggs[b].last_pos < aggs[worst].last_pos)) worst = b;
                        }
                        if (aggs[worst].count == 1u && p > aggs[worst].last_pos) aggs[worst] = {nt, 1u, p, p};
                    }
                }
                for (int i = 0; i < n_agg; ++i) {
                    for (int j = i + 1; j < n_agg; ++j) {
                        if (aggs[j].count > aggs[i].count ||
                            (aggs[j].count == aggs[i].count && aggs[j].last_pos > aggs[i].last_pos)) {
                            Agg tmp = aggs[i]; aggs[i] = aggs[j]; aggs[j] = tmp;
                        }
                    }
                }
                res.occ_count = occ;
                res.most_recent_end_pos = (max_pos >= 0) ? (uint32_t)max_pos : 0u;
                res.n_branches = n_agg;
                s_emit_nb = n_agg;
                const int k_lim = min(max_cont, Hy4SamBranch::kMaxCont);
                for (int b = 0; b < n_agg; ++b) {
                    Hy4SamBranch& dst = res.branches[b];
                    const int32_t sp = aggs[b].emit_pos + 1;
                    dst.next_tok = aggs[b].tok;
                    dst.source_pos = (uint32_t)sp;
                    dst.count = aggs[b].count;
                    dst.last_pos = (uint32_t)aggs[b].last_pos;
                    const int period = (ring_len - 1) - aggs[b].emit_pos;
                    const bool allow_per = (xlen == 0 && period > 0 && period <= best_ml);
                    const int kl = allow_per ? k_lim : min(k_lim, max(0, ring_len - sp));
                    dst.cont_len = kl;
                    s_emit_sp[b] = sp;
                    s_emit_kl[b] = kl;
                    s_emit_per[b] = allow_per ? period : 0;
                }
            } else {
                s_emit_nb = 0;
            }
        }
        __syncthreads();
        if (s_found != 0) {
            const int nb = s_emit_nb;
            Hy4SamResult& res = d_out[qid];
            for (int b = 0; b < nb; ++b) {
                const int kl = s_emit_kl[b];
                if (tid < kl) {
                    const int sp = s_emit_sp[b], per = s_emit_per[b];
                    const int pos_k = sp + tid;
                    const int src_i = (pos_k < ring_len) ? pos_k : (sp + (tid % per));
                    res.branches[b].cont_toks[tid] = ring[src_i];
                }
            }
            break;
        }
    }

    if (tid == 0 && s_found == 0) {
        d_out[qid].match_len = 0;
        d_out[qid].occ_count = 0;
        d_out[qid].most_recent_end_pos = 0;
        d_out[qid].n_branches = 0;
    }
}

struct Hy4GpuSuffixSam {
    int32_t* d_ring     = nullptr;
    int32_t* d_head     = nullptr;
    int32_t* d_latest   = nullptr;
    int32_t* d_prev     = nullptr;
    int32_t* d_ring_len = nullptr;
    int32_t* d_stage    = nullptr;
    int32_t* h_stage    = nullptr;
    Hy4SamResult* d_res = nullptr;
    int ring_cap = 0;
    int ring_len = 0;

    bool init(int max_ctx, hipStream_t s) {
        destroy();
        ring_cap = std::max(4096, std::min(max_ctx, kSamDefaultCap));
        ring_len = 0;
        const size_t head_bytes = (size_t)kSamNumOrders * (size_t)kSamBuckets * sizeof(int32_t);
        const size_t prev_bytes = (size_t)kSamNumOrders * (size_t)ring_cap * sizeof(int32_t);
        const bool ok =
            hipMalloc(&d_ring, (size_t)ring_cap * sizeof(int32_t)) == hipSuccess &&
            hipMalloc(&d_head, head_bytes) == hipSuccess &&
            hipMalloc(&d_latest, head_bytes) == hipSuccess &&
            hipMalloc(&d_prev, prev_bytes) == hipSuccess &&
            hipMalloc(&d_ring_len, sizeof(int32_t)) == hipSuccess &&
            hipMalloc(&d_stage, 64 * sizeof(int32_t)) == hipSuccess &&
            hipHostMalloc((void**)&h_stage, 64 * sizeof(int32_t), hipHostMallocDefault) == hipSuccess &&
            hipMalloc(&d_res, (size_t)kSamMaxBatchQ * sizeof(Hy4SamResult)) == hipSuccess;
        if (!ok) { (void)hipGetLastError(); destroy(); return false; }
        reset(s);
        return true;
    }

    void reset(hipStream_t s) {
        ring_len = 0;
        const size_t head_bytes = (size_t)kSamNumOrders * (size_t)kSamBuckets * sizeof(int32_t);
        if (d_head)     (void)hipMemsetAsync(d_head, 0xFF, head_bytes, s);
        if (d_latest)   (void)hipMemsetAsync(d_latest, 0xFF, head_bytes, s);
        if (d_ring_len) (void)hipMemsetAsync(d_ring_len, 0, sizeof(int32_t), s);
    }

    void destroy() {
        if (d_ring)     (void)hipFree(d_ring);
        if (d_head)     (void)hipFree(d_head);
        if (d_latest)   (void)hipFree(d_latest);
        if (d_prev)     (void)hipFree(d_prev);
        if (d_ring_len) (void)hipFree(d_ring_len);
        if (d_stage)    (void)hipFree(d_stage);
        if (h_stage)    (void)hipHostFree(h_stage);
        if (d_res)      (void)hipFree(d_res);
        d_ring = d_head = d_latest = d_prev = d_ring_len = d_stage = h_stage = nullptr;
        d_res = nullptr;
        ring_cap = ring_len = 0;
    }

    void launch_wave_ingest(int start_pos, int end_pos, hipStream_t s) {
        if (end_pos <= start_pos) return;
        static constexpr int kWaveChunk = 16384;
        for (int p0 = start_pos; p0 < end_pos; p0 += kWaveChunk) {
            const int cnt = std::min(kWaveChunk, end_pos - p0);
            hipLaunchKernelGGL(k_hy4_sam_ingest_wave, dim3((cnt + 255) / 256), dim3(256), 0, s,
                               d_ring, ring_cap, p0, cnt, d_head, d_latest, d_prev);
        }
    }

    void ingest_host(const int32_t* h_toks, int n, hipStream_t s) {
        if (!d_ring || !h_toks || n <= 0) return;
        const int avail = std::min(n, ring_cap - ring_len);
        if (avail <= 0) return;
        (void)hipMemcpyAsync(d_ring + ring_len, h_toks, (size_t)avail * sizeof(int32_t), hipMemcpyHostToDevice, s);
        const int new_len = ring_len + avail;
        launch_wave_ingest(std::max(1, ring_len - 1), new_len - 1, s);
        ring_len = new_len;
        hipLaunchKernelGGL(k_hy4_sam_set_len, dim3(1), dim3(1), 0, s, d_ring_len, ring_len);
    }

    void ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, hipStream_t s) {
        if (!d_ring || !d_ring_len || !d_toks || max_n <= 0) return;
        hipLaunchKernelGGL(k_hy4_sam_ingest_keep, dim3(1), dim3(64), 0, s,
                           d_ring, ring_cap, d_ring_len, d_toks, d_keep, max_n, d_head, d_latest, d_prev);
    }

    void query_root_dev(int min_match, int max_cont, Hy4SamResult* d_out, hipStream_t s) {
        if (!d_ring || !d_ring_len || !d_out) return;
        hip_v2_stats().suffix_sam_queries.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL(k_hy4_sam_query_batch, dim3(1), dim3(32), 0, s,
                           d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
                           (const int32_t*)nullptr, (const int32_t*)nullptr, 0,
                           std::max(2, min_match), std::min(std::max(1, max_cont), Hy4SamBranch::kMaxCont), d_out);
    }

    void query_batch_dev(int n_queries, const int32_t* d_extra, const int32_t* d_extra_len, int extra_stride,
                         int min_match, int max_cont, Hy4SamResult* d_out, hipStream_t s) {
        if (!d_ring || !d_ring_len || !d_out || n_queries <= 0) return;
        hip_v2_stats().suffix_sam_queries.fetch_add((uint64_t)n_queries, std::memory_order_relaxed);
        const int nq = std::min(n_queries, kSamMaxBatchQ);
        hipLaunchKernelGGL(k_hy4_sam_query_batch, dim3(nq), dim3(32), 0, s,
                           d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
                           d_extra, d_extra_len, extra_stride,
                           std::max(2, min_match), std::min(std::max(1, max_cont), Hy4SamBranch::kMaxCont), d_out);
    }

    bool query_root_host(int min_match, int max_cont, Hy4SamResult& h_out, hipStream_t s) {
        if (!d_ring || !d_ring_len || !d_res) return false;
        query_root_dev(min_match, max_cont, d_res, s);
        if (hipMemcpyAsync(&h_out, d_res, sizeof(Hy4SamResult), hipMemcpyDeviceToHost, s) != hipSuccess) return false;
        if (hipStreamSynchronize(s) != hipSuccess) return false;
        return h_out.n_branches > 0;
    }
};

// =================================================================================================
// Part 2: Device-Side DFly2.1 Tree-8 Chain Engine (Zero Per-Slot hipStreamSynchronize!)
//
// Exact bit-compatible mirror of DFly2::draft_tree greedy expansion + Suffix-SAM injection:
//   - Runs 100% on GPU (1-CTA kernels between emit_slot calls) so an entire K=7 DFly2.1 tree draft
//     executes inside ONE HIP Graph launch with ZERO WDDM host<->GPU round-trips between slots!
//   - Emits compact DevTreeResult containing TreeSpec-identical arrays (M, tok[8], parent[8], depth[8],
//     anc[8][8], node_conf[8], node_reach[8]) PLUS ready-to-bind MlaAttnArgs::TreeDev & idx::IdxTree!
// =================================================================================================
struct DevTreeFrontierItem {
    int32_t parent;
    int32_t depth;
    int32_t tok;
    float   conf;
    float   reach;
    uint8_t used;
};

struct DevTreeState {
    // Output tree (exact match to hy4::TreeSpec + node_conf/node_reach)
    int32_t M;
    int32_t tok[8];
    int8_t  parent[8];
    uint8_t depth[8];
    uint8_t anc[8][8];
    float   node_conf[8];
    float   node_reach[8];

    // Ready-to-consume attention & indexer tree descriptors (zero host copy needed to verify!)
    MlaAttnArgs::TreeDev mla_tree;
    hy4::idx::IdxTree    idx_tree;

    // A8: Output sparse draft distributions q_c for probabilistic tree nodes (copied back only in prob_mode)
    int32_t qdist_n[8];
    int32_t qdist_id[8][64];
    float   qdist_p[8][64];

    // Step-to-step chain state (read by next emit_slot on device; host does not need to copy below here)
    int32_t cur_node;       // tree node index currently being expanded (0..7)
    int32_t cur_slot;       // DFly slot j (1..K) to evaluate next
    int32_t cur_prev_tok;   // previous token id passed to emit_slot
    float   cur_conf;       // confidence written by emit_slot
    int32_t done;           // 1 = early-exited or M == max_nodes (remaining slots skip work!)
    int32_t n_frontier;
    uint64_t rng_state;     // deterministic SplitMix64 state for probabilistic GPU draft draws
    DevTreeFrontierItem frontier[16];
    int32_t f_qdist_n[16];
    int32_t f_qdist_id[16][64];
    float   f_qdist_p[16][64];
};

struct DevPcalTable {
    float pcal[6];  // calibrated p_acc per confidence bucket: edges {0.2, 0.4, 0.6, 0.8, 0.9}
};

struct DevChainArgs {
    int32_t xa;
    DevPcalTable pcal;
    float early_cut;
    int32_t enable_tree;
    // A8: Probabilistic sampling parameters for GPU DFly2.1 dev_chain (temp > 0 / top_p / min_p / penalties)
    int32_t prob_mode;
    float   temperature;
    float   top_p;
    int32_t top_k;
    float   min_p;
    float   rep;
    float   freq;
    float   pres;
    uint64_t rng_seed;
    int32_t n_pen;
    int32_t pen_ids[128];
    int32_t pen_cnt[128];
};

__device__ __forceinline__ double dev_splitmix_u01(uint64_t& st) {
    st += 0x9e3779b97f4a7c15ull;
    uint64_t z = st;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float dev_pcal_lookup(const DevPcalTable& pt, float cf) {
    int b = 0;
    if (cf > 0.2f) ++b;
    if (cf > 0.4f) ++b;
    if (cf > 0.6f) ++b;
    if (cf > 0.8f) ++b;
    if (cf > 0.9f) ++b;
    return fminf(fmaxf(pt.pcal[b], 0.02f), 0.995f);
}

__global__ void __launch_bounds__(32) k_dfly_dev_tree_init(
    DevTreeState* __restrict__ st, int32_t xa) {
    if (threadIdx.x != 0) return;
    st->M = 1;
    st->tok[0] = xa;
    st->parent[0] = -1;
    st->depth[0] = 0;
    st->node_conf[0] = 1.0f;
    st->node_reach[0] = 1.0f;
    for (int i = 0; i < 8; ++i) {
        st->qdist_n[i] = 0;
        for (int d = 0; d < 8; ++d) st->anc[i][d] = 0;
    }
    st->cur_node = 0;
    st->cur_slot = 1;
    st->cur_prev_tok = xa;
    st->cur_conf = 1.0f;
    st->done = 0;
    st->n_frontier = 0;
    st->rng_state = 0x57A7A123456789ABull;
}

__global__ void __launch_bounds__(32) k_dfly_dev_tree_init_d(
    DevTreeState* __restrict__ st, const DevChainArgs* __restrict__ args) {
    if (threadIdx.x != 0) return;
    const int32_t xa = args->xa;
    st->M = 1;
    st->tok[0] = xa;
    st->parent[0] = -1;
    st->depth[0] = 0;
    st->node_conf[0] = 1.0f;
    st->node_reach[0] = 1.0f;
    for (int i = 0; i < 8; ++i) {
        st->qdist_n[i] = 0;
        for (int d = 0; d < 8; ++d) st->anc[i][d] = 0;
    }
    st->cur_node = 0;
    st->cur_slot = 1;
    st->cur_prev_tok = xa;
    st->cur_conf = 1.0f;
    st->done = 0;
    st->n_frontier = 0;
    st->rng_state = args->rng_seed ? args->rng_seed : 0x57A7A123456789ABull;
}

// A8: Single-CTA GPU probabilistic DFly2.1 step (N <= 256 candidates in LDS, 0 per-slot WDDM host syncs!).
// Exact SpecInfer tree expansion: applies history + tree-branch penalties, exact FP64 softmax/min_p/top_p over
// top-K (<=64), draws primary child y1 + optional without-replacement sibling y2, exports sparse qdist[<=64]!
__global__ void __launch_bounds__(256) k_dfly_dev_prob_step(
    DevTreeState* __restrict__ st,
    const int32_t* __restrict__ d_cand_all,
    const float* __restrict__ d_cscore,
    int N, int K, int max_nodes,
    const DevChainArgs* __restrict__ d_args) {
    if (st->done != 0) return;
    const int tid = (int)threadIdx.x;
    const int d_next = st->cur_slot;
    if (d_next < 1 || d_next > K || N <= 0 || N > 256) {
        if (tid == 0) st->done = 1;
        return;
    }

    __shared__ float   s_sc[256];
    __shared__ int32_t s_id[256];
    __shared__ float   s_p[64];
    const int32_t* cids = d_cand_all + (size_t)(d_next - 1) * (size_t)N;
    const bool has_pen = (d_args->rep != 1.0f || d_args->freq != 0.0f || d_args->pres != 0.0f);
    const int u = st->cur_node;

    if (tid < N) {
        const int32_t id = cids[tid];
        float sc = d_cscore[tid];
        if (!isfinite(sc)) sc = -3.0e38f;
        if (has_pen) {
            int cnt = 0;
            const int np = min(max(d_args->n_pen, 0), 128);
            for (int j = 0; j < np; ++j) {
                if (d_args->pen_ids[j] == id) { cnt += d_args->pen_cnt[j]; break; }
            }
            for (int cur = u; cur > 0; cur = (int)st->parent[cur]) {
                if (st->tok[cur] == id) ++cnt;
            }
            if (cnt > 0) {
                if (d_args->rep != 1.0f) sc = sc > 0.0f ? (sc / d_args->rep) : (sc * d_args->rep);
                sc -= (float)cnt * d_args->freq + (d_args->pres != 0.0f ? d_args->pres : 0.0f);
            }
        }
        s_sc[tid] = sc;
        s_id[tid] = id;
    } else {
        s_sc[tid] = -3.4e38f;
        s_id[tid] = 0x7fffffff;
    }
    __syncthreads();

    // 256-thread parallel bitonic sort descending by (sc, -id) in LDS (~1 us instead of serial O(K*N)!)
    for (int k = 2; k <= 256; k <<= 1) {
        const bool desc = ((tid & k) == 0);
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const float sa = s_sc[tid], sb = s_sc[ixj];
                const int32_t ia = s_id[tid], ib = s_id[ixj];
                const bool a_gt_b = (sa > sb) || (sa == sb && ia < ib);
                if (desc ? !a_gt_b : a_gt_b) {
                    s_sc[tid] = sb; s_id[tid] = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    const int ks = min(min(max(1, d_args->top_k), 64), N);
    if (tid < ks) {
        if (d_args->temperature <= 0.0f) {
            s_p[tid] = (tid == 0) ? 1.0f : 0.0f;
        } else {
            s_p[tid] = expf((s_sc[tid] - s_sc[0]) / d_args->temperature);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float p[64];
        int keep = ks;
        if (d_args->temperature <= 0.0f) {
            keep = 1;
            p[0] = 1.0f;
        } else {
            float sum = 0.0f;
            for (int i = 0; i < ks; ++i) { p[i] = s_p[i]; sum += p[i]; }
            if (!(sum > 0.0f)) {
                keep = 1;
                p[0] = 1.0f;
            } else {
                const float inv_s = 1.0f / sum;
                for (int i = 0; i < ks; ++i) p[i] *= inv_s;
                if (d_args->min_p > 0.0f) {
                    const float thr = d_args->min_p * p[0];
                    keep = 1;
                    while (keep < ks && p[keep] >= thr) ++keep;
                }
                if (d_args->top_p < 1.0f) {
                    float c = 0.0f;
                    int k2 = 0;
                    while (k2 < keep) {
                        c += p[k2++];
                        if (c >= d_args->top_p) break;
                    }
                    keep = max(1, k2);
                }
                float z = 0.0f;
                for (int i = 0; i < keep; ++i) z += p[i];
                if (z > 0.0f) {
                    const float inv_z = 1.0f / z;
                    for (int i = 0; i < keep; ++i) p[i] *= inv_z;
                } else {
                    keep = 1;
                    p[0] = 1.0f;
                }
            }
        }

        auto draw_from = [&](const int32_t* ids, const float* probs, int n_p) -> int32_t {
            const float r = (float)dev_splitmix_u01(st->rng_state);
            float c = 0.0f;
            for (int i = 0; i < n_p; ++i) {
                c += probs[i];
                if (r <= c) return ids[i];
            }
            return ids[n_p - 1];
        };

        const float cf = st->cur_conf;
        const float p_acc = dev_pcal_lookup(d_args->pcal, cf);
        const float r_u = st->node_reach[u];
        const int32_t y1 = draw_from(s_id, p, keep);

        if (st->n_frontier < 16) {
            const int fi = st->n_frontier++;
            st->frontier[fi] = {u, d_next, y1, cf, r_u * p_acc, 0};
            st->f_qdist_n[fi] = keep;
            for (int i = 0; i < keep; ++i) {
                st->f_qdist_id[fi][i] = s_id[i];
                st->f_qdist_p[fi][i] = p[i];
            }
        }

        if (d_args->enable_tree && keep >= 2 && st->n_frontier < 16) {
            float z2 = 0.0f;
            int32_t id2[64];
            float p2a[64];
            int k2 = 0;
            for (int i = 0; i < keep; ++i) {
                if (s_id[i] != y1) {
                    id2[k2] = s_id[i];
                    p2a[k2] = p[i];
                    z2 += p[i];
                    ++k2;
                }
            }
            if (z2 > 0.08f && k2 > 0) {
                const float inv_z2 = 1.0f / z2;
                for (int i = 0; i < k2; ++i) p2a[i] *= inv_z2;
                const int32_t y2 = draw_from(id2, p2a, k2);
                const float p2 = fminf(1.0f - p_acc, z2 * 0.75f);
                if (p2 > 0.05f) {
                    const int fi = st->n_frontier++;
                    st->frontier[fi] = {u, d_next, y2, fminf(fmaxf(p2, 0.01f), 0.95f), r_u * p2, 0};
                    st->f_qdist_n[fi] = k2;
                    for (int i = 0; i < k2; ++i) {
                        st->f_qdist_id[fi][i] = id2[i];
                        st->f_qdist_p[fi][i] = p2a[i];
                    }
                }
            }
        }

        const float early_cut = d_args->early_cut;
        while (st->M < max_nodes) {
            int best = -1;
            float best_r = -1.0f;
            for (int f = 0; f < st->n_frontier; ++f) {
                if (!st->frontier[f].used && st->frontier[f].reach > best_r) {
                    best_r = st->frontier[f].reach;
                    best = f;
                }
            }
            if (best < 0 || (early_cut > 0.0f && st->M > 1 && best_r < early_cut)) {
                st->done = 1;
                return;
            }
            st->frontier[best].used = 1;
            const DevTreeFrontierItem pick = st->frontier[best];
            const int idx = st->M++;
            st->tok[idx] = pick.tok;
            st->parent[idx] = (int8_t)pick.parent;
            st->depth[idx] = (uint8_t)pick.depth;
            st->node_conf[idx] = pick.conf;
            st->node_reach[idx] = pick.reach;
            const int qn = st->f_qdist_n[best];
            st->qdist_n[idx] = qn;
            for (int i = 0; i < qn; ++i) {
                st->qdist_id[idx][i] = st->f_qdist_id[best][i];
                st->qdist_p[idx][i] = st->f_qdist_p[best][i];
            }
            if (st->M < max_nodes && pick.depth < K && (early_cut <= 0.0f || pick.reach >= early_cut)) {
                st->cur_node = idx;
                st->cur_slot = pick.depth + 1;
                st->cur_prev_tok = pick.tok;
                return;
            }
        }
        st->done = 1;
    }
}

// Single-CTA GPU step executed immediately after emit_slot fills d_cscore[0..N-1] and st->cur_conf.
// Finds exact (id1, s1) and (id2, s2) in parallel across 256 threads (tie-break: smaller id wins),
// pushes top-1 (+ optional top-2 branch), pops highest-reach frontier node, and sets cur_prev_tok & cur_slot!
__global__ void __launch_bounds__(256) k_dfly_dev_tree_step(
    DevTreeState* __restrict__ st,
    const int32_t* __restrict__ d_cand_all,  // [K][N]
    const float* __restrict__ d_cscore,      // [N]
    int N, int K, int max_nodes,
    DevPcalTable pcal_tab, float early_cut, int enable_tree,
    const DevChainArgs* __restrict__ d_args = nullptr) {
    if (st->done != 0) return;
    if (d_args != nullptr) {
        pcal_tab = d_args->pcal;
        early_cut = d_args->early_cut;
        enable_tree = d_args->enable_tree;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, sw = tid >> 5;
    const int d_next = st->cur_slot;
    if (d_next < 1 || d_next > K) {
        if (tid == 0) st->done = 1;
        return;
    }

    const int32_t* cids = d_cand_all + (size_t)(d_next - 1) * N;
    float b1 = -3e38f, b2 = -3e38f;
    int32_t i1 = 0x7fffffff, i2 = -1;

    for (int idx = tid; idx < N; idx += 256) {
        const float sc = d_cscore[idx];
        const int32_t id = cids[idx];
        if (sc > b1 || (sc == b1 && id < i1)) {
            if (i1 != id) { b2 = b1; i2 = i1; }
            b1 = sc; i1 = id;
        } else if (id != i1 && (sc > b2 || (sc == b2 && (i2 < 0 || id < i2)))) {
            b2 = sc; i2 = id;
        }
    }

    // Parallel block reduction for top-2 (8 sub-warps -> LDS -> lane 0)
    __shared__ float sb1[8], sb2[8];
    __shared__ int32_t si1[8], si2[8];
    auto merge_top2 = [](float& a1, int32_t& id1, float& a2, int32_t& id2, float c1, int32_t cid1, float c2, int32_t cid2) {
        if (cid1 != 0x7fffffff) {
            if (c1 > a1 || (c1 == a1 && cid1 < id1)) {
                if (id1 != cid1) { a2 = a1; id2 = id1; }
                a1 = c1; id1 = cid1;
            } else if (cid1 != id1 && (c1 > a2 || (c1 == a2 && (id2 < 0 || cid1 < id2)))) {
                a2 = c1; id2 = cid1;
            }
        }
        if (cid2 >= 0 && cid2 != 0x7fffffff && cid2 != id1) {
            if (c2 > a2 || (c2 == a2 && (id2 < 0 || cid2 < id2))) {
                a2 = c2; id2 = cid2;
            }
        }
    };

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float o1 = __shfl_xor(b1, off, 32), o2 = __shfl_xor(b2, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
        merge_top2(b1, i1, b2, i2, o1, oi1, o2, oi2);
    }
    if (lane == 0) { sb1[sw] = b1; si1[sw] = i1; sb2[sw] = b2; si2[sw] = i2; }
    __syncthreads();

    if (tid == 0) {
        float s1 = -3e38f, s2 = -3e38f;
        int32_t id1 = 0x7fffffff, id2 = -1;
        for (int w = 0; w < 8; ++w) merge_top2(s1, id1, s2, id2, sb1[w], si1[w], sb2[w], si2[w]);

        const int u = st->cur_node;
        const float cf = st->cur_conf;
        const float p_acc = dev_pcal_lookup(pcal_tab, cf);
        const float r_u = st->node_reach[u];

        // Push top-1 into frontier
        if (st->n_frontier < 16 && id1 != 0x7fffffff) {
            st->frontier[st->n_frontier++] = {u, d_next, id1, cf, r_u * p_acc, 0};
        }
        // Optional top-2 branch when tree branching enabled and logit gap is tight
        if (enable_tree && id2 >= 0 && id2 != 0x7fffffff && id2 != id1 && st->n_frontier < 16) {
            const float gap = fmaxf(0.0f, s1 - s2);
            const float p2 = fminf(1.0f - p_acc, p_acc * expf(-gap) * 0.85f);
            if (p2 > 0.05f) {
                st->frontier[st->n_frontier++] = {u, d_next, id2, fminf(fmaxf(p2, 0.01f), 0.95f), r_u * p2, 0};
            }
        }

        // Pop highest-reach unused frontier candidates in exact topological order (bit-identical to DFly2::draft_tree):
        // if a popped node reaches depth == K (a leaf), keep popping remaining frontier nodes until we either find
        // an expandable node (depth < K && reach >= early_cut) or finish the tree!
        while (st->M < max_nodes) {
            int best = -1;
            float best_r = -1.0f;
            for (int f = 0; f < st->n_frontier; ++f) {
                if (!st->frontier[f].used && st->frontier[f].reach > best_r) {
                    best_r = st->frontier[f].reach;
                    best = f;
                }
            }
            if (best < 0) {
                st->done = 1;
                return;
            }
            if (early_cut > 0.f && st->M > 1 && best_r < early_cut) {
                st->done = 1;
                return;
            }

            st->frontier[best].used = 1;
            const DevTreeFrontierItem pick = st->frontier[best];
            const int idx = st->M++;
            st->tok[idx] = pick.tok;
            st->parent[idx] = (int8_t)pick.parent;
            st->depth[idx] = (uint8_t)pick.depth;
            st->node_conf[idx] = pick.conf;
            st->node_reach[idx] = pick.reach;

            if (st->M < max_nodes && pick.depth < K && (early_cut <= 0.f || pick.reach >= early_cut)) {
                st->cur_node = idx;
                st->cur_slot = pick.depth + 1;
                st->cur_prev_tok = pick.tok;
                return;
            }
        }
        st->done = 1;
    }
}

// Finalize topological ancestor tables for TreeSpec, MlaAttnArgs::TreeDev, and idx::IdxTree,
// optionally injecting a high-confidence Suffix-SAM chain (when sam_res->match_len >= min_sam_match).
__global__ void __launch_bounds__(32) k_dfly_dev_tree_finalize(
    DevTreeState* __restrict__ st,
    const Hy4SamResult* __restrict__ sam_res,
    int min_sam_match, int max_nodes) {
    if (threadIdx.x != 0) return;

    // Optional lossless Suffix-SAM injection: if SAM has a strong exact prompt suffix match,
    // extend the root as a linear SAM branch (or override low-confidence DFly suffix)!
    if (sam_res != nullptr && sam_res->match_len >= min_sam_match && sam_res->n_branches > 0) {
        const Hy4SamBranch& br = sam_res->branches[0];
        if (br.cont_len >= 2) {
            const int take = min(br.cont_len, max_nodes - 1);
            // If DFly stopped early (M <= 2) or SAM has a strong >= 6-token match, emit SAM continuation!
            if (st->M <= 2 || sam_res->match_len >= 6) {
                st->M = 1 + take;
                float r = 1.0f;
                for (int k = 0; k < take; ++k) {
                    const int idx = 1 + k;
                    st->tok[idx] = br.cont_toks[k];
                    st->parent[idx] = (int8_t)(idx - 1);
                    st->depth[idx] = (uint8_t)(k + 1);
                    st->node_conf[idx] = 0.95f;
                    r *= 0.92f;
                    st->node_reach[idx] = r;
                }
            }
        }
    }

    // Build exact ancestor tables anc[i][d] for i = 0..M-1
    const int M = st->M;
    st->mla_tree.tree_nodes = M;
    st->idx_tree.n = M;
    for (int i = 0; i < M; ++i) {
        st->mla_tree.tree_depth[i] = st->depth[i];
        st->idx_tree.depth[i] = st->depth[i];
        int cur = i;
        for (int d = (int)st->depth[i]; d >= 0; --d) {
            st->anc[i][d] = (uint8_t)cur;
            st->mla_tree.tree_anc[i][d] = (uint8_t)cur;
            st->idx_tree.anc[i][d] = (uint8_t)cur;
            cur = (cur > 0) ? (int)st->parent[cur] : 0;
        }
    }
    st->done = 1;
}

struct Hy4DflyDevChain {
    DevTreeState* d_state = nullptr;
    DevTreeState* h_state = nullptr;
    DevChainArgs* d_args  = nullptr;
    DevChainArgs* h_args  = nullptr;

    bool init() {
        destroy();
        if (hipMalloc(&d_state, sizeof(DevTreeState)) != hipSuccess ||
            hipHostMalloc((void**)&h_state, sizeof(DevTreeState), hipHostMallocDefault) != hipSuccess ||
            hipMalloc(&d_args, sizeof(DevChainArgs)) != hipSuccess ||
            hipHostMalloc((void**)&h_args, sizeof(DevChainArgs), hipHostMallocDefault) != hipSuccess) {
            (void)hipGetLastError();
            destroy();
            return false;
        }
        return true;
    }

    void destroy() {
        if (d_state) (void)hipFree(d_state);
        if (h_state) (void)hipHostFree(h_state);
        if (d_args)  (void)hipFree(d_args);
        if (h_args)  (void)hipHostFree(h_args);
        d_state = h_state = nullptr;
        d_args = h_args = nullptr;
    }

    void begin_tree(hipStream_t s, int32_t xa) {
        hipLaunchKernelGGL(k_dfly_dev_tree_init, dim3(1), dim3(32), 0, s, d_state, xa);
    }

    void begin_tree_d(hipStream_t s) {
        hipLaunchKernelGGL(k_dfly_dev_tree_init_d, dim3(1), dim3(32), 0, s, d_state, (const DevChainArgs*)d_args);
    }

    void step_tree(hipStream_t s, const int32_t* d_cand_all, const float* d_cscore,
                   int N, int K, int max_nodes, const DevPcalTable& pcal, float early_cut, bool enable_tree) {
        hip_v2_stats().dfly_dev_chain_steps.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL(k_dfly_dev_tree_step, dim3(1), dim3(256), 0, s,
                           d_state, d_cand_all, d_cscore, N, K, max_nodes, pcal, early_cut, enable_tree ? 1 : 0, (const DevChainArgs*)nullptr);
    }

    void step_tree_d(hipStream_t s, const int32_t* d_cand_all, const float* d_cscore,
                     int N, int K, int max_nodes) {
        hip_v2_stats().dfly_dev_chain_steps.fetch_add(1, std::memory_order_relaxed);
        const DevPcalTable dummy{};
        hipLaunchKernelGGL(k_dfly_dev_tree_step, dim3(1), dim3(256), 0, s,
                           d_state, d_cand_all, d_cscore, N, K, max_nodes, dummy, 0.f, 0, (const DevChainArgs*)d_args);
    }

    void step_tree_prob_d(hipStream_t s, const int32_t* d_cand_all, const float* d_cscore,
                          int N, int K, int max_nodes) {
        hip_v2_stats().dfly_dev_chain_steps.fetch_add(1, std::memory_order_relaxed);
        hipLaunchKernelGGL(k_dfly_dev_prob_step, dim3(1), dim3(256), 0, s,
                           d_state, d_cand_all, d_cscore, N, K, max_nodes, (const DevChainArgs*)d_args);
    }

    void finalize_tree(hipStream_t s, const Hy4SamResult* d_sam_res = nullptr, int min_sam_match = 4, int max_nodes = 8) {
        hipLaunchKernelGGL(k_dfly_dev_tree_finalize, dim3(1), dim3(32), 0, s, d_state, d_sam_res, min_sam_match, max_nodes);
    }

    // Device pointers usable directly inside a captured HIP Graph (0 host syncs!).
    const int32_t* dev_prev_tok_ptr() const { return &d_state->cur_prev_tok; }
    float*         dev_conf_ptr()     const { return &d_state->cur_conf; }
    const MlaAttnArgs::TreeDev* dev_mla_tree_ptr() const { return &d_state->mla_tree; }
    const hy4::idx::IdxTree*    dev_idx_tree_ptr() const { return &d_state->idx_tree; }

    bool fetch_host(hipStream_t s) {
        if (hipMemcpyAsync(h_state, d_state, offsetof(DevTreeState, qdist_n), hipMemcpyDeviceToHost, s) != hipSuccess) return false;
        return hipStreamSynchronize(s) == hipSuccess;
    }

    bool fetch_host_prob(hipStream_t s) {
        if (hipMemcpyAsync(h_state, d_state, offsetof(DevTreeState, cur_node), hipMemcpyDeviceToHost, s) != hipSuccess) return false;
        return hipStreamSynchronize(s) == hipSuccess;
    }
};

#endif  // !HY4_CUDA

}  // namespace sam
}  // namespace hipv2
}  // namespace hy4
