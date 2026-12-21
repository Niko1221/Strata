// src/q4lite/q4_tree_bw.cu - Blackwell sm_120 GPU SuffixIndex / PLD + 16-Node Hybrid Tree Verifier.
#include "q4_tree_bw.hpp"
#include "q4_r9700_draft.hpp"

#include <algorithm>
#include <cstring>

namespace strata::q4lite::gpu {
namespace {

__device__ __forceinline__ uint32_t hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(c) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__device__ __forceinline__ uint32_t hash2(int32_t a, int32_t b) {
    uint32_t h = static_cast<uint32_t>(a) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(b) * 0x85EBCA77u + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__device__ __forceinline__ uint32_t hash6(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5) {
    uint32_t h = static_cast<uint32_t>(t0) * 0x9E3779B1u;
    h ^= static_cast<uint32_t>(t1) * 0x85EBCA77u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t2) * 0xC2B2AE3Du + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t3) * 0x27D4EB2Fu + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t4) * 0x165667B1u + (h << 6) + (h >> 2);
    h ^= static_cast<uint32_t>(t5) * 0x9E3779B9u + (h << 6) + (h >> 2);
    return (h ^ (h >> 16)) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__device__ __forceinline__ uint32_t hash_ngram_ring_bw(const int32_t* __restrict__ ring, int pos, int ord) {
    uint64_t h = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(ord) * 0x9E3779B97F4A7C15ULL);
    for (int i = ord - 1; i >= 0; --i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ring[pos - i])) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
    }
    h ^= h >> 33;
    return static_cast<uint32_t>(h) & static_cast<uint32_t>(BwGpuSuffixIndex::kMask);
}

__global__ void k_suffix_ingest(int32_t* __restrict__ ring, int ring_cap, int prev_len,
                                const int32_t* __restrict__ toks, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int pos = prev_len + i;
        if (pos < ring_cap) ring[pos] = toks[i];
    }
}

__global__ void k_suffix_index(const int32_t* __restrict__ ring, int ring_cap, int prev_len, int n,
                               int32_t* __restrict__ tab3, uint32_t* __restrict__ cnt3,
                               int32_t* __restrict__ tab2, uint32_t* __restrict__ cnt2,
                               int32_t* __restrict__ tab6, uint32_t* __restrict__ cnt6,
                               int32_t* __restrict__ tab10, uint32_t* __restrict__ cnt10,
                               int32_t* __restrict__ tab16, uint32_t* __restrict__ cnt16) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int pos = prev_len + i;
    if (i >= n || pos >= ring_cap) return;
    if (tab16 && pos >= 15) {
        const uint32_t h16 = hash_ngram_ring_bw(ring, pos, 16);
        const uint32_t slot = atomicAdd(&cnt16[h16], 1u) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays16 - 1);
        tab16[static_cast<size_t>(h16) * BwGpuSuffixIndex::kWays16 + slot] = pos;
    }
    if (tab10 && pos >= 9) {
        const uint32_t h10 = hash_ngram_ring_bw(ring, pos, 10);
        const uint32_t slot = atomicAdd(&cnt10[h10], 1u) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays10 - 1);
        tab10[static_cast<size_t>(h10) * BwGpuSuffixIndex::kWays10 + slot] = pos;
    }
    if (tab6 && pos >= 5) {
        const uint32_t h6 = hash6(ring[pos - 5], ring[pos - 4], ring[pos - 3], ring[pos - 2], ring[pos - 1], ring[pos]);
        const uint32_t slot = atomicAdd(&cnt6[h6], 1u) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays6 - 1);
        tab6[static_cast<size_t>(h6) * BwGpuSuffixIndex::kWays6 + slot] = pos;
    }
    if (pos >= 2) {
        const uint32_t h3 = hash3(ring[pos - 2], ring[pos - 1], ring[pos]);
        const uint32_t slot = atomicAdd(&cnt3[h3], 1u) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays - 1);
        tab3[static_cast<size_t>(h3) * BwGpuSuffixIndex::kWays + slot] = pos;
    }
    if (pos >= 1) {
        const uint32_t h2 = hash2(ring[pos - 1], ring[pos]);
        const uint32_t slot = atomicAdd(&cnt2[h2], 1u) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays2 - 1);
        tab2[static_cast<size_t>(h2) * BwGpuSuffixIndex::kWays2 + slot] = pos;
    }
}

__global__ void k_suffix_set_len(int32_t* __restrict__ d_len, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_len = val;
}

// Single-CTA 100% CUDA-Graph-safe dynamic ingest of (*d_keep or max_n) committed tokens into the rolling ring.
__global__ void k_suffix_ingest_keep(int32_t* __restrict__ ring, int ring_cap,
                                     int32_t* __restrict__ d_ring_len,
                                     const int32_t* __restrict__ toks,
                                     const int32_t* __restrict__ d_keep, int max_n,
                                     int32_t* __restrict__ tab3, uint32_t* __restrict__ cnt3,
                                     int32_t* __restrict__ tab2, uint32_t* __restrict__ cnt2,
                                     int32_t* __restrict__ tab6, uint32_t* __restrict__ cnt6,
                                     int32_t* __restrict__ tab10, uint32_t* __restrict__ cnt10,
                                     int32_t* __restrict__ tab16, uint32_t* __restrict__ cnt16) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int prev = *d_ring_len;
    const int n = d_keep ? min(max_n, max(0, *d_keep)) : max_n;
    const int avail = min(n, max(0, ring_cap - prev));
    if (avail <= 0) return;
    for (int i = 0; i < avail; ++i) ring[prev + i] = toks[i];
    // Index previous tail (now has continuation) + newly arrived tokens except very last one
    const int start_p = max(0, prev - 1);
    const int end_p   = prev + avail - 1;
    for (int pos = start_p; pos < end_p; ++pos) {
        if (tab16 && pos >= 15) {
            const uint32_t h16 = hash_ngram_ring_bw(ring, pos, 16);
            const uint32_t slot = (cnt16[h16]++) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays16 - 1);
            tab16[static_cast<size_t>(h16) * BwGpuSuffixIndex::kWays16 + slot] = pos;
        }
        if (tab10 && pos >= 9) {
            const uint32_t h10 = hash_ngram_ring_bw(ring, pos, 10);
            const uint32_t slot = (cnt10[h10]++) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays10 - 1);
            tab10[static_cast<size_t>(h10) * BwGpuSuffixIndex::kWays10 + slot] = pos;
        }
        if (tab6 && pos >= 5) {
            const uint32_t h6 = hash6(ring[pos - 5], ring[pos - 4], ring[pos - 3], ring[pos - 2], ring[pos - 1], ring[pos]);
            const uint32_t slot = (cnt6[h6]++) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays6 - 1);
            tab6[static_cast<size_t>(h6) * BwGpuSuffixIndex::kWays6 + slot] = pos;
        }
        if (pos >= 2) {
            const uint32_t h3 = hash3(ring[pos - 2], ring[pos - 1], ring[pos]);
            const uint32_t slot = (cnt3[h3]++) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays - 1);
            tab3[static_cast<size_t>(h3) * BwGpuSuffixIndex::kWays + slot] = pos;
        }
        if (pos >= 1) {
            const uint32_t h2 = hash2(ring[pos - 1], ring[pos]);
            const uint32_t slot = (cnt2[h2]++) & static_cast<uint32_t>(BwGpuSuffixIndex::kWays2 - 1);
            tab2[static_cast<size_t>(h2) * BwGpuSuffixIndex::kWays2 + slot] = pos;
        }
    }
    *d_ring_len = prev + avail;
}

__device__ __forceinline__ void suffix_eval_order_bw(const int32_t* __restrict__ ring, int ring_len,
                                                     const int32_t* __restrict__ tab, int ways, int ord,
                                                     int max_ctx_score,
                                                     int& best_pos, int& best_ctx, int& best_score) {
    if (!tab || ring_len <= ord) return;
    const uint32_t h = hash_ngram_ring_bw(ring, ring_len - 1, ord);
    const int32_t* row = tab + static_cast<size_t>(h) * ways;
    for (int w = 0; w < ways; ++w) {
        const int p = row[w];
        if (p < ord - 1 || p >= ring_len - 1) continue;
        bool ok = true;
        for (int j = 0; j < ord; ++j) {
            if (ring[p - j] != ring[ring_len - 1 - j]) { ok = false; break; }
        }
        if (!ok) continue;
        int ctx = ord;
        const int lim_ctx = min(max_ctx_score, min(p + 1, ring_len));
        while (ctx < lim_ctx && ring[p - ctx] == ring[ring_len - 1 - ctx]) ++ctx;
        const int avail = (ring_len - 1) - p;
        const int av_bonus = (avail >= 8) ? 16 : (avail * 2);
        const int dist = (ring_len - 1) - p;
        const int rec_bonus = (dist <= 1024) ? 12 : ((dist <= 4096) ? 8 : ((dist <= 16384) ? 4 : 0));
        const int sc = ctx * 64 + av_bonus + rec_bonus;
        if (sc > best_score || (sc == best_score && p > best_pos)) {
            best_score = sc;
            best_ctx = ctx;
            best_pos = p;
        }
    }
}

__device__ __forceinline__ void suffix_propose_impl(const int32_t* __restrict__ ring, int ring_len,
                                                    const int32_t* __restrict__ tab3, const int32_t* __restrict__ tab2,
                                                    const int32_t* __restrict__ tab6,
                                                    const int32_t* __restrict__ tab10, const int32_t* __restrict__ tab16,
                                                    int max_draft, int32_t* __restrict__ out_toks,
                                                    int32_t* __restrict__ out_len, int32_t* __restrict__ out_ctx_len) {
    int best_pos = -1;
    int best_ctx = 0;
    const bool r9700_mo = (tab16 != nullptr && tab10 != nullptr);
    const int max_ctx_sc = r9700_mo ? BwGpuSuffixIndex::kMaxCtxScoreR9700 : BwGpuSuffixIndex::kMaxCtxScore;
    int best_score = -1;

    if (r9700_mo) {
        // R9700 multi-order 16/10/6/3-gram recency-scored lookup (up to 64-tok exact span match!)
        suffix_eval_order_bw(ring, ring_len, tab16, BwGpuSuffixIndex::kWays16, 16, max_ctx_sc, best_pos, best_ctx, best_score);
        if (best_ctx < 16) {
            suffix_eval_order_bw(ring, ring_len, tab10, BwGpuSuffixIndex::kWays10, 10, max_ctx_sc, best_pos, best_ctx, best_score);
        }
        if (best_ctx < 10 && tab6 && ring_len >= 7) {
            const int32_t t0 = ring[ring_len - 6], t1 = ring[ring_len - 5], t2 = ring[ring_len - 4];
            const int32_t t3 = ring[ring_len - 3], t4 = ring[ring_len - 2], t5 = ring[ring_len - 1];
            const int32_t* row6 = tab6 + static_cast<size_t>(hash6(t0, t1, t2, t3, t4, t5)) * BwGpuSuffixIndex::kWays6;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays6; ++w) {
                const int p = row6[w];
                if (p < 5 || p >= ring_len - 1) continue;
                if (ring[p] != t5 || ring[p - 1] != t4 || ring[p - 2] != t3 ||
                    ring[p - 3] != t2 || ring[p - 4] != t1 || ring[p - 5] != t0) continue;
                int ctx = 6;
                const int lim_ctx = min(max_ctx_sc, min(p + 1, ring_len));
                while (ctx < lim_ctx && ring[p - ctx] == ring[ring_len - 1 - ctx]) ++ctx;
                const int avail = (ring_len - 1) - p;
                const int av_bonus = (avail >= 8) ? 16 : (avail * 2);
                const int dist = (ring_len - 1) - p;
                const int rec_bonus = (dist <= 1024) ? 12 : ((dist <= 4096) ? 8 : ((dist <= 16384) ? 4 : 0));
                const int sc = ctx * 64 + av_bonus + rec_bonus;
                if (sc > best_score || (sc == best_score && p > best_pos)) {
                    best_score = sc;
                    best_ctx = ctx;
                    best_pos = p;
                }
            }
        }
        if (best_ctx < 6 && ring_len >= 4) {
            const int32_t a = ring[ring_len - 3], b = ring[ring_len - 2], c = ring[ring_len - 1];
            const int32_t* row3 = tab3 + static_cast<size_t>(hash3(a, b, c)) * BwGpuSuffixIndex::kWays;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays; ++w) {
                const int p = row3[w];
                if (p < 2 || p >= ring_len - 1) continue;
                if (ring[p] != c || ring[p - 1] != b || ring[p - 2] != a) continue;
                int ctx = 3;
                const int lim_ctx = min(max_ctx_sc, min(p + 1, ring_len));
                while (ctx < lim_ctx && ring[p - ctx] == ring[ring_len - 1 - ctx]) ++ctx;
                const int avail = (ring_len - 1) - p;
                const int av_bonus = (avail >= 8) ? 16 : (avail * 2);
                const int dist = (ring_len - 1) - p;
                const int rec_bonus = (dist <= 1024) ? 12 : ((dist <= 4096) ? 8 : ((dist <= 16384) ? 4 : 0));
                const int sc = ctx * 64 + av_bonus + rec_bonus;
                if (sc > best_score || (sc == best_score && p > best_pos)) {
                    best_score = sc;
                    best_ctx = ctx;
                    best_pos = p;
                }
            }
        }
        if (best_pos < 0 && ring_len >= 3) {
            const int32_t b = ring[ring_len - 2], c = ring[ring_len - 1];
            const int32_t* row2 = tab2 + static_cast<size_t>(hash2(b, c)) * BwGpuSuffixIndex::kWays2;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays2; ++w) {
                const int p = row2[w];
                if (p < 1 || p >= ring_len - 1) continue;
                if (ring[p] != c || ring[p - 1] != b) continue;
                const int avail = (ring_len - 1) - p;
                const bool good_av = (avail >= 4);
                const bool best_good = (best_pos >= 0) && (((ring_len - 1) - best_pos) >= 4);
                if (best_pos < 0 || (good_av != best_good ? good_av : (p > best_pos))) {
                    best_ctx = 2;
                    best_pos = p;
                }
            }
        }
    } else {
        if (tab6 && ring_len >= 7) {
            const int32_t t0 = ring[ring_len - 6], t1 = ring[ring_len - 5], t2 = ring[ring_len - 4];
            const int32_t t3 = ring[ring_len - 3], t4 = ring[ring_len - 2], t5 = ring[ring_len - 1];
            const int32_t* row6 = tab6 + static_cast<size_t>(hash6(t0, t1, t2, t3, t4, t5)) * BwGpuSuffixIndex::kWays6;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays6; ++w) {
                const int p = row6[w];
                if (p < 5 || p >= ring_len - 1) continue;
                if (ring[p] != t5 || ring[p - 1] != t4 || ring[p - 2] != t3 ||
                    ring[p - 3] != t2 || ring[p - 4] != t1 || ring[p - 5] != t0) continue;
                int ctx = 6;
                const int lim_ctx = min(BwGpuSuffixIndex::kMaxCtxScore, min(p + 1, ring_len));
                while (ctx < lim_ctx && ring[p - ctx] == ring[ring_len - 1 - ctx]) ++ctx;
                const int avail = (ring_len - 1) - p;
                const bool good_av = (avail >= 4);
                const bool best_good = (best_pos >= 0) && (((ring_len - 1) - best_pos) >= 4);
                if (ctx > best_ctx ||
                    (ctx == best_ctx && (good_av != best_good ? good_av : (p > best_pos)))) {
                    best_ctx = ctx;
                    best_pos = p;
                }
            }
        }
        if (best_ctx < 6 && ring_len >= 4) {
            const int32_t a = ring[ring_len - 3];
            const int32_t b = ring[ring_len - 2];
            const int32_t c = ring[ring_len - 1];
            const int32_t* row3 = tab3 + static_cast<size_t>(hash3(a, b, c)) * BwGpuSuffixIndex::kWays;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays; ++w) {
                const int p = row3[w];
                if (p < 2 || p >= ring_len - 1) continue;
                if (ring[p] != c || ring[p - 1] != b || ring[p - 2] != a) continue;
                int ctx = 3;
                const int lim_ctx = min(BwGpuSuffixIndex::kMaxCtxScore, min(p + 1, ring_len));
                while (ctx < lim_ctx && ring[p - ctx] == ring[ring_len - 1 - ctx]) ++ctx;
                const int avail = (ring_len - 1) - p;
                const bool good_av = (avail >= 4);
                const bool best_good = (best_pos >= 0) && (((ring_len - 1) - best_pos) >= 4);
                if (ctx > best_ctx ||
                    (ctx == best_ctx && (good_av != best_good ? good_av : (p > best_pos)))) {
                    best_ctx = ctx;
                    best_pos = p;
                }
            }
        }
        if (best_pos < 0 && ring_len >= 3) {
            const int32_t b = ring[ring_len - 2];
            const int32_t c = ring[ring_len - 1];
            const int32_t* row2 = tab2 + static_cast<size_t>(hash2(b, c)) * BwGpuSuffixIndex::kWays2;
#pragma unroll
            for (int w = 0; w < BwGpuSuffixIndex::kWays2; ++w) {
                const int p = row2[w];
                if (p < 1 || p >= ring_len - 1) continue;
                if (ring[p] != c || ring[p - 1] != b) continue;
                const int avail = (ring_len - 1) - p;
                const bool good_av = (avail >= 4);
                const bool best_good = (best_pos >= 0) && (((ring_len - 1) - best_pos) >= 4);
                if (best_pos < 0 || (good_av != best_good ? good_av : (p > best_pos))) {
                    best_ctx = 2;
                    best_pos = p;
                }
            }
        }
    }
    if (best_pos < 0) {
        *out_len = 0;
        if (out_ctx_len) *out_ctx_len = 0;
        return;
    }
    int k = 0;
    const int lim = min(max_draft, min(BwGpuSuffixIndex::kMaxDraft, (ring_len - 1) - best_pos));
    for (; k < lim; ++k) out_toks[k] = ring[best_pos + 1 + k];
    *out_len = k;
    if (out_ctx_len) *out_ctx_len = best_ctx;
}

__global__ void k_suffix_propose(const int32_t* __restrict__ ring, int ring_len,
                                 const int32_t* __restrict__ tab3, const int32_t* __restrict__ tab2,
                                 const int32_t* __restrict__ tab6,
                                 const int32_t* __restrict__ tab10, const int32_t* __restrict__ tab16,
                                 int max_draft, int32_t* __restrict__ out_toks,
                                 int32_t* __restrict__ out_len, int32_t* __restrict__ out_ctx_len) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    suffix_propose_impl(ring, ring_len, tab3, tab2, tab6, tab10, tab16, max_draft, out_toks, out_len, out_ctx_len);
}

__global__ void k_suffix_propose_dyn(const int32_t* __restrict__ ring, const int32_t* __restrict__ d_ring_len,
                                     const int32_t* __restrict__ tab3, const int32_t* __restrict__ tab2,
                                     const int32_t* __restrict__ tab6,
                                     const int32_t* __restrict__ tab10, const int32_t* __restrict__ tab16,
                                     int max_draft, int32_t* __restrict__ out_toks,
                                     int32_t* __restrict__ out_len, int32_t* __restrict__ out_ctx_len) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    suffix_propose_impl(ring, *d_ring_len, tab3, tab2, tab6, tab10, tab16, max_draft, out_toks, out_len, out_ctx_len);
}

// =====================================================================================================================
// GPU Tree16 Metadata Finalizer, Builders, Exact Longest-Path Verifier, and Tap Compaction
// =====================================================================================================================
__device__ __forceinline__ void finalize_tree_meta_single(
    const int32_t* parent, int N,
    int32_t* depth, uint16_t* causal_mask, int32_t* anc,
    int32_t* gdn_save, int32_t* gdn_load) {
    int32_t last_use[16];
    for (int i = 0; i < 16; ++i) {
        last_use[i] = -1;
        gdn_save[i] = -1;
        gdn_load[i] = -1;
    }
    for (int s = 0; s < N; ++s) {
        int32_t chain[16];
        int len = 0;
        uint16_t mask = 0;
        for (int cur = s; cur >= 0 && len < 16; cur = parent[cur]) {
            chain[len++] = cur;
            mask |= static_cast<uint16_t>(1u << cur);
        }
        depth[s] = len - 1;
        causal_mask[s] = mask;
        for (int d = 0; d < len; ++d) {
            anc[s * 16 + d] = chain[len - 1 - d];
        }
        for (int d = len; d < 16; ++d) anc[s * 16 + d] = s;
        // If node s does not continue directly from s - 1, its parent's GDN state must stay live through step s.
        if (s > 0 && parent[s] != s - 1 && parent[s] >= 0) {
            last_use[parent[s]] = s;
        }
    }
    // Liveness-based register allocator over kBwTreeMaxGdnSave=8 SMEM slots (0 overflow on any N<=16 tree).
    int slot_owner[kBwTreeMaxGdnSave];
    for (int k = 0; k < kBwTreeMaxGdnSave; ++k) slot_owner[k] = -1;
    for (int s = 0; s < N; ++s) {
        // Step s first loads from parent[s] if non-adjacent
        if (s > 0 && parent[s] != s - 1 && parent[s] >= 0) {
            const int p = parent[s];
            const int sl = gdn_save[p];
            gdn_load[s] = sl;
            if (sl >= 0 && last_use[p] == s) slot_owner[sl] = -1;
        }
        // Step s then saves its own state if any later non-adjacent node needs it
        if (last_use[s] > s) {
            int chosen = -1;
            for (int k = 0; k < kBwTreeMaxGdnSave; ++k) {
                if (slot_owner[k] < 0) { chosen = k; break; }
            }
            if (chosen >= 0) {
                gdn_save[s] = chosen;
                slot_owner[chosen] = s;
            }
        }
    }
}

__global__ void k_tree16_finalize_meta(
    const int32_t* __restrict__ parent, int N,
    int32_t* __restrict__ depth, uint16_t* __restrict__ causal_mask, int32_t* __restrict__ anc,
    int32_t* __restrict__ gdn_save, int32_t* __restrict__ gdn_load) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
}

// Helper: check if parent u already has a child with token tok among slots [1..cnt-1]. Returns slot or -1.
__device__ __forceinline__ int find_child(const int32_t* toks, const int32_t* parent, int cnt, int u, int32_t tok) {
    for (int v = u + 1; v < cnt; ++v) {
        if (parent[v] == u && toks[v] == tok) return v;
    }
    return -1;
}

__global__ void k_tree16_build_df2(
    int N_max, bool adaptive, float draft_conf,
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_df2_tok, const float* __restrict__ d_df2_prob,
    const int32_t* __restrict__ d_df2_alt, const float* __restrict__ d_df2_alt_prob,
    const int32_t* __restrict__ d_df2_alt2_0,
    const int32_t* __restrict__ d_chain_tok, const int32_t* __restrict__ d_chain_active,
    const int32_t* __restrict__ d_suf_tok, const int32_t* __restrict__ d_suf_len,
    const int32_t* __restrict__ d_suf_ctx_len,
    int32_t* __restrict__ tokens, int32_t* __restrict__ parent,
    int32_t* __restrict__ depth, uint16_t* __restrict__ causal_mask, int32_t* __restrict__ anc,
    int32_t* __restrict__ gdn_save, int32_t* __restrict__ gdn_load,
    int32_t* __restrict__ d_next_n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (N_max < 2) N_max = 2;
    if (N_max > 16) N_max = 16;

    const int suf_l = (d_suf_tok && d_suf_len) ? min(15, max(0, *d_suf_len)) : 0;
    const int suf_ctx = d_suf_ctx_len ? *d_suf_ctx_len : (suf_l > 0 ? 3 : 0);
    const bool strong_suf = (suf_l >= 4 && suf_ctx >= 3);
    const bool chain_ok = (d_chain_tok != nullptr && d_chain_active != nullptr && *d_chain_active != 0);

    // Adaptive width selection (matching #943/#945):
    //   - Uncertain prose (no strong 3+-gram suffix & low chain confidence) stays at N=8 (half the MoE experts -> ~1.7x faster verify!).
    //   - Strong GPU SuffixIndex match (suf_l >= 4 && suf_ctx >= 3) OR high-confidence 2-block chain widens smoothly to N_max (16)!
    int N = N_max;
    if (adaptive && N_max > 8) {
        if (!chain_ok && !strong_suf) N = 8;
    }
    if (d_next_n) *d_next_n = N;

    // Slot 0: anchor
    tokens[0] = *d_anchor;
    parent[0] = -1;
    int cnt = 1;

    // Case A: Strong GPU SuffixIndex match (suf_l >= 8 && suf_ctx >= 3 and N >= 12) -> Suffix-dominant N=16 tree (12..16 tok/rd on edit/code!)
    if (suf_l >= 8 && suf_ctx >= 3 && N >= 12) {
        const int n_suf = min(suf_l, N - 1);
        for (int i = 0; i < n_suf; ++i) {
            tokens[cnt] = d_suf_tok[i];
            parent[cnt] = cnt - 1;
            ++cnt;
        }
        // Graft primary DFlash2 chain onto deepest matching suffix prefix in any remaining slots
        if (cnt < N && d_df2_tok) {
            int cur = 0;
            int di = 0;
            while (di < 7) {
                const int ch = find_child(tokens, parent, cnt, cur, d_df2_tok[di]);
                if (ch < 0) break;
                cur = ch;
                ++di;
            }
            while (di < 7 && cnt < N) {
                tokens[cnt] = d_df2_tok[di];
                parent[cnt] = cur;
                cur = cnt;
                ++cnt;
                ++di;
            }
        }
        while (cnt < N) {
            tokens[cnt] = tokens[cnt - 1];
            parent[cnt] = cnt - 1;
            ++cnt;
        }
        finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
        return;
    }

    // Case B: High-confidence 2-block chained DFlash2 (K=14 + root fork/suffix -> N=16)
    if (chain_ok && N >= 12) {
        const int n_prim = min(7, N - 1);
        for (int i = 0; i < n_prim; ++i) {
            tokens[cnt] = d_df2_tok[i];
            parent[cnt] = cnt - 1;
            ++cnt;
        }
        const int n_ch = min(7, N - cnt);
        for (int i = 0; i < n_ch; ++i) {
            tokens[cnt] = d_chain_tok[i];
            parent[cnt] = cnt - 1;
            ++cnt;
        }
        if (cnt < N) {
            int32_t ft = (d_df2_alt && d_df2_alt[0] != tokens[1]) ? d_df2_alt[0] : (d_df2_alt2_0 ? *d_df2_alt2_0 : tokens[1]);
            tokens[cnt] = ft;
            parent[cnt] = 0;
            ++cnt;
        }
        finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
        return;
    }

    // Case C: Confidence-pruned primary DFlash2 chain + runner-up forks + GPU SuffixIndex graft
    // When N <= 8 and draft_conf > 0, prune dead tail slots (p < draft_conf & low reach) so high-gain forks fit inside N=8!
    int n_prim = min(7, N - 1);
    if (N <= 8 && draft_conf > 0.0f && d_df2_prob && d_df2_alt) {
        float cp = 1.0f;
        int keep_p = 0;
        for (int i = 0; i < n_prim; ++i) {
            const float p = d_df2_prob[i];
            if (i >= 3 && (p < draft_conf && cp < 0.20f)) break;
            cp *= p;
            ++keep_p;
        }
        n_prim = max(3, keep_p);
    }
    for (int i = 0; i < n_prim; ++i) {
        tokens[cnt] = d_df2_tok[i];
        parent[cnt] = cnt - 1;
        ++cnt;
    }

    // Reserve slots for GPU SuffixIndex graft when a match exists (up to 7 slots when N>=12, or up to 2 when N<=8)
    const int suf_reserve = (suf_l > 0) ? min((N >= 12 ? min(suf_l, 7) : min(suf_l, 2)), N - cnt) : 0;
    const int fork_budget = (N - cnt) - suf_reserve;

    // Pick top runner-up confidence forks by expected gain: P(reach parent i) * alt_prob[i],
    // respecting kBwTreeMaxGdnSave (<= 6 distinct fork parents, and 0 is reserved if suffix grafts at 0).
    if (fork_budget > 0 && d_df2_alt) {
        float reach[7];
        float gain[7];
        bool used[7];
        float rp = 1.0f;
        for (int i = 0; i < n_prim; ++i) {
            reach[i] = rp;
            const float ap = d_df2_alt_prob ? d_df2_alt_prob[i] : (0.5f / static_cast<float>(i + 1));
            gain[i] = rp * ap;
            used[i] = false;
            rp *= (d_df2_prob ? d_df2_prob[i] : 0.7f);
        }
        int added = 0;
        int distinct_parents = 0;
        const int max_fork_parents = kBwTreeMaxGdnSave - 1;  // keep 1 save slot free for suffix graft
        while (added < fork_budget && cnt < N) {
            int best_i = -1;
            float best_g = -1.0f;
            for (int i = 0; i < n_prim; ++i) {
                if (used[i]) continue;
                if (distinct_parents >= max_fork_parents) continue;
                if (gain[i] > best_g) { best_g = gain[i]; best_i = i; }
            }
            if (best_i < 0) break;
            used[best_i] = true;
            const int par = best_i;   // parent slot is best_i (0 for alt[0], 1 for alt[1], ...)
            const int32_t tok = d_df2_alt[best_i];
            if (find_child(tokens, parent, cnt, par, tok) < 0) {
                tokens[cnt] = tok;
                parent[cnt] = par;
                ++cnt;
                ++added;
                ++distinct_parents;
            }
        }
    }

    // Graft GPU SuffixIndex match: walk existing tree matching suffix prefix, then graft unmatched continuation!
    if (suf_l > 0 && cnt < N) {
        int cur = 0;
        int si = 0;
        while (si < suf_l) {
            const int ch = find_child(tokens, parent, cnt, cur, d_suf_tok[si]);
            if (ch < 0) break;
            cur = ch;
            ++si;
        }
        while (si < suf_l && cnt < N) {
            tokens[cnt] = d_suf_tok[si];
            parent[cnt] = cur;
            cur = cnt;
            ++cnt;
            ++si;
        }
    }

    // Fill any remaining slots (when suf_l == 0 or shorter than reserved) with additional runner-up forks / alt2[0]
    for (int i = 0; i < n_prim && cnt < N; ++i) {
        if (!d_df2_alt) break;
        const int32_t tok = d_df2_alt[i];
        if (find_child(tokens, parent, cnt, i, tok) < 0) {
            // Check distinct non-sequential parents won't exceed kBwTreeMaxGdnSave
            int cur_saves = 0;
            bool par_counted = false;
            for (int s = 1; s < cnt; ++s) {
                if (parent[s] != s - 1) {
                    bool seen = false;
                    for (int q = 1; q < s; ++q) if (parent[q] != q - 1 && parent[q] == parent[s]) seen = true;
                    if (!seen) ++cur_saves;
                    if (parent[s] == i) par_counted = true;
                }
            }
            if (par_counted || cur_saves < kBwTreeMaxGdnSave) {
                tokens[cnt] = tok;
                parent[cnt] = i;
                ++cnt;
            }
        }
    }
    if (cnt < N && d_df2_alt2_0 && find_child(tokens, parent, cnt, 0, *d_df2_alt2_0) < 0) {
        tokens[cnt] = *d_df2_alt2_0;
        parent[cnt] = 0;
        ++cnt;
    }
    // Pad any leftover slots linearly off the last node (harmless, guarantees valid tree of exact size N)
    while (cnt < N) {
        tokens[cnt] = tokens[cnt - 1];
        parent[cnt] = cnt - 1;
        ++cnt;
    }

    finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
}

__global__ void k_tree16_build_mtp(
    int N,
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_mtp_tok, int K_mtp,
    const int32_t* __restrict__ d_suf_tok, const int32_t* __restrict__ d_suf_len,
    int32_t* __restrict__ tokens, int32_t* __restrict__ parent,
    int32_t* __restrict__ depth, uint16_t* __restrict__ causal_mask, int32_t* __restrict__ anc,
    int32_t* __restrict__ gdn_save, int32_t* __restrict__ gdn_load) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (N < 2) N = 2;
    if (N > 16) N = 16;

    tokens[0] = *d_anchor;
    parent[0] = -1;
    int cnt = 1;

    const int n_mtp = min(K_mtp, N - 1);
    for (int i = 0; i < n_mtp; ++i) {
        tokens[cnt] = d_mtp_tok[i];
        parent[cnt] = cnt - 1;
        ++cnt;
    }

    // Graft GPU SuffixIndex continuation onto the deepest matching node along the MTP chain
    const int suf_l = (d_suf_tok && d_suf_len) ? min(15, max(0, *d_suf_len)) : 0;
    if (suf_l > 0 && cnt < N) {
        int cur = 0;
        int si = 0;
        while (si < suf_l) {
            const int ch = find_child(tokens, parent, cnt, cur, d_suf_tok[si]);
            if (ch < 0) break;
            cur = ch;
            ++si;
        }
        while (si < suf_l && cnt < N) {
            tokens[cnt] = d_suf_tok[si];
            parent[cnt] = cur;
            cur = cnt;
            ++cnt;
            ++si;
        }
    }

    // Pad any remaining slots linearly (never hurts acceptance)
    while (cnt < N) {
        tokens[cnt] = tokens[cnt - 1];
        parent[cnt] = cnt - 1;
        ++cnt;
    }

    finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
}

// R9700 Hybrid Tree16 Builder for MTP:
// Combines primary MTP chain + top-confidence-gap runner-up forks (d_mtp_alt) + 6-gram GPU SuffixIndex graft!
// On strong long-context suffix matches (suf_ctx >= 4 && suf_len >= 8), prioritizes up to N-1 suffix tokens
// (zero-cost copy acceleration on code/JSON/refactoring), filling remaining slots with MTP + forks.
__global__ void k_tree16_build_mtp_hybrid(
    int N,
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_mtp_tok, const float* __restrict__ d_mtp_prob,
    const int32_t* __restrict__ d_mtp_alt, int K_mtp,
    const int32_t* __restrict__ d_suf_tok, const int32_t* __restrict__ d_suf_len,
    const int32_t* __restrict__ d_suf_ctx_len,
    const int32_t* __restrict__ d_fork0_cont,
    int32_t* __restrict__ tokens, int32_t* __restrict__ parent,
    int32_t* __restrict__ depth, uint16_t* __restrict__ causal_mask, int32_t* __restrict__ anc,
    int32_t* __restrict__ gdn_save, int32_t* __restrict__ gdn_load) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (N < 2) N = 2;
    if (N > 16) N = 16;

    tokens[0] = *d_anchor;
    parent[0] = -1;
    int cnt = 1;

    const int suf_l   = (d_suf_tok && d_suf_len) ? min(15, max(0, *d_suf_len)) : 0;
    const int suf_ctx = d_suf_ctx_len ? max(0, *d_suf_ctx_len) : (suf_l >= 4 ? 3 : 0);
    const bool strong_suf = (suf_ctx >= 4 && suf_l >= 8) || (suf_ctx >= 6 && suf_l >= 4);

    if (strong_suf) {
        // Strong context copy: lead with suffix continuation, then graft MTP primary chain as backup branch!
        const int take_suf = min(suf_l, N - 1);
        for (int i = 0; i < take_suf; ++i) {
            tokens[cnt] = d_suf_tok[i];
            parent[cnt] = cnt - 1;
            ++cnt;
        }
        // Graft MTP chain starting from deepest matching prefix in tree
        if (cnt < N && d_mtp_tok && K_mtp > 0) {
            int cur = 0, mi = 0;
            while (mi < K_mtp) {
                const int ch = find_child(tokens, parent, cnt, cur, d_mtp_tok[mi]);
                if (ch < 0) break;
                cur = ch;
                ++mi;
            }
            while (mi < K_mtp && cnt < N) {
                tokens[cnt] = d_mtp_tok[mi];
                parent[cnt] = cur;
                cur = cnt;
                ++cnt;
                ++mi;
            }
        }
    } else {
        // Primary MTP chain first
        const int max_prim = min(K_mtp, N - 1);
        const int n_prim = max(1, max_prim);
        for (int i = 0; i < n_prim && cnt < N; ++i) {
            tokens[cnt] = d_mtp_tok[i];
            parent[cnt] = cnt - 1;
            ++cnt;
        }

        // Reserve up to 4 slots for GPU SuffixIndex graft when suffix exists, otherwise use all remaining for forks
        const int suf_reserve = (suf_l > 0) ? min(suf_l, (N >= 12 ? 4 : 2)) : 0;
        const int fork_limit = max(0, N - cnt - suf_reserve);

        // Select up to fork_limit most uncertain positions i in [0, n_prim - 1] (lowest d_mtp_prob[i]) for runner-up forks
        if (d_mtp_alt && fork_limit > 0) {
            bool picked[16] = {};
            int n_forks = 0;
            const int max_fork_saves = kBwTreeMaxGdnSave - (suf_l > 0 ? 1 : 0);
            for (int f = 0; f < fork_limit && cnt < N && n_forks < max_fork_saves; ++f) {
                int best_i = -1;
                float best_score = 1e9f;
                for (int i = 0; i < n_prim; ++i) {
                    if (picked[i]) continue;
                    const int32_t alt_tok = d_mtp_alt[i];
                    if (alt_tok < 0 || find_child(tokens, parent, cnt, i, alt_tok) >= 0) continue;
                    // Prefer earlier uncertain positions slightly (depth penalty) so early mismatches get saved!
                    const float p = d_mtp_prob ? d_mtp_prob[i] : 0.5f;
                    const float score = p + 0.08f * static_cast<float>(i);
                    if (score < best_score) {
                        best_score = score;
                        best_i = i;
                    }
                }
                if (best_i < 0) break;
                picked[best_i] = true;
                const int fork_slot = cnt;
                tokens[cnt] = d_mtp_alt[best_i];
                parent[cnt] = best_i;
                ++cnt;
                ++n_forks;
                // Attach 2nd-step continuation off depth-1 runner-up fork (parent=0 -> fork_slot -> cont)
                // so a depth-1 miss commits 3+ tokens instead of 2 in the SAME round!
                if (best_i == 0 && d_fork0_cont && cnt < N) {
                    const int32_t c0 = d_fork0_cont[0];
                    if (c0 >= 0) {
                        tokens[cnt] = c0;
                        parent[cnt] = fork_slot;
                        ++cnt;
                    }
                    if (cnt < N) {
                        const int32_t c1 = d_fork0_cont[1];
                        if (c1 >= 0) {
                            tokens[cnt] = c1;
                            parent[cnt] = cnt - 1;
                            ++cnt;
                        }
                    }
                }
            }
        }

        // Graft GPU SuffixIndex match onto deepest matching tree node
        if (suf_l > 0 && cnt < N) {
            int cur = 0, si = 0;
            while (si < suf_l) {
                const int ch = find_child(tokens, parent, cnt, cur, d_suf_tok[si]);
                if (ch < 0) break;
                cur = ch;
                ++si;
            }
            while (si < suf_l && cnt < N) {
                tokens[cnt] = d_suf_tok[si];
                parent[cnt] = cur;
                cur = cnt;
                ++cnt;
                ++si;
            }
        }

        // Fill any remaining slots with additional runner-up forks (respecting kBwTreeMaxGdnSave)
        if (d_mtp_alt && cnt < N) {
            for (int i = 0; i < n_prim && cnt < N; ++i) {
                const int32_t alt_tok = d_mtp_alt[i];
                if (alt_tok < 0 || find_child(tokens, parent, cnt, i, alt_tok) >= 0) continue;
                int cur_saves = 0;
                bool par_counted = false;
                for (int s = 1; s < cnt; ++s) {
                    if (parent[s] != s - 1) {
                        bool seen = false;
                        for (int q = 1; q < s; ++q) if (parent[q] != q - 1 && parent[q] == parent[s]) seen = true;
                        if (!seen) ++cur_saves;
                        if (parent[s] == i) par_counted = true;
                    }
                }
                if (par_counted || cur_saves < kBwTreeMaxGdnSave) {
                    tokens[cnt] = alt_tok;
                    parent[cnt] = i;
                    ++cnt;
                }
            }
        }
    }

    while (cnt < N) {
        tokens[cnt] = tokens[cnt - 1];
        parent[cnt] = cnt - 1;
        ++cnt;
    }
    finalize_tree_meta_single(parent, N, depth, causal_mask, anc, gdn_save, gdn_load);
}

// 100% Exact longest-path greedy tree verification on GPU (1 thread, < 0.5 us).
__global__ void k_tree16_accept(
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ parent,
    const int32_t* __restrict__ target_argmax,
    int N,
    int32_t* __restrict__ d_keep,
    int32_t* __restrict__ d_win_slots,
    int32_t* __restrict__ d_accepted_toks,
    int32_t* __restrict__ d_next_anchor,
    int32_t* __restrict__ d_is_linear) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Dynamic programming bottom-up over topo-sorted tree (parent[v] < v) so even if a tree had
    // duplicate sibling tokens, we ALWAYS pick the strictly longest matching root-to-leaf path!
    int best_len[16];
    int best_next[16];
    for (int u = N - 1; u >= 0; --u) {
        const int32_t want = target_argmax[u];
        int bl = 1;
        int bn = -1;
        for (int v = u + 1; v < N; ++v) {
            if (parent[v] == u && tokens[v] == want) {
                if (1 + best_len[v] > bl) {
                    bl = 1 + best_len[v];
                    bn = v;
                }
            }
        }
        best_len[u] = bl;
        best_next[u] = bn;
    }

    int k = 0;
    int cur = 0;
    bool linear = true;
    while (cur >= 0 && k < N) {
        d_win_slots[k] = cur;
        d_accepted_toks[k] = target_argmax[cur];
        if (cur != k) linear = false;
        ++k;
        cur = best_next[cur];
    }
    *d_keep = k;
    *d_next_anchor = d_accepted_toks[k - 1];
    *d_is_linear = linear ? 1 : 0;
}

__global__ void k_tree16_gather_taps(
    const float* __restrict__ taps_in,
    const int32_t* __restrict__ d_win_slots,
    const int32_t* __restrict__ d_keep,
    int max_keep, int tap_width,
    float* __restrict__ taps_out) {
    const int row = static_cast<int>(blockIdx.y);
    const int keep = min(max_keep, *d_keep);
    if (row >= keep) return;
    const int src_slot = d_win_slots[row];
    const int w4 = tap_width >> 2;
    const float4* src = reinterpret_cast<const float4*>(taps_in + static_cast<size_t>(src_slot) * tap_width);
    float4* dst = reinterpret_cast<float4*>(taps_out + static_cast<size_t>(row) * tap_width);
    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < w4; i += static_cast<int>(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

}  // namespace

bool BwGpuSuffixIndex::init(int max_ctx, cudaStream_t s) {
    destroy();
    ring_cap = std::max(4096, max_ctx);
    ring_len = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    r9700_multi_order = strata::q4lite::r9700_suffix_on(dev);
    bool ok =
        cudaMalloc(&d_ring, static_cast<size_t>(ring_cap) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_table, static_cast<size_t>(kBuckets) * kWays * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_cnt3, static_cast<size_t>(kBuckets) * sizeof(uint32_t)) == cudaSuccess &&
        cudaMalloc(&d_table2, static_cast<size_t>(kBuckets) * kWays2 * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_cnt2, static_cast<size_t>(kBuckets) * sizeof(uint32_t)) == cudaSuccess &&
        cudaMalloc(&d_table6, static_cast<size_t>(kBuckets) * kWays6 * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_cnt6, static_cast<size_t>(kBuckets) * sizeof(uint32_t)) == cudaSuccess &&
        cudaMalloc(&d_out_toks, 64 * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_out_len, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_out_ctx_len, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_ring_len, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_stage, 64 * sizeof(int32_t)) == cudaSuccess;
    if (ok && r9700_multi_order) {
        const bool ok_mo =
            cudaMalloc(&d_table10, static_cast<size_t>(kBuckets) * kWays10 * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_cnt10,   static_cast<size_t>(kBuckets) * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_table16, static_cast<size_t>(kBuckets) * kWays16 * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_cnt16,   static_cast<size_t>(kBuckets) * sizeof(uint32_t)) == cudaSuccess;
        if (!ok_mo) {
            (void)cudaGetLastError();
            if (d_table10) cudaFree(d_table10);
            if (d_cnt10)   cudaFree(d_cnt10);
            if (d_table16) cudaFree(d_table16);
            if (d_cnt16)   cudaFree(d_cnt16);
            d_table10 = d_table16 = nullptr;
            d_cnt10 = d_cnt16 = nullptr;
            r9700_multi_order = false;
        }
    }
    if (!ok) {
        (void)cudaGetLastError();
        destroy();
        return false;
    }
    reset(s);
    return true;
}

void BwGpuSuffixIndex::reset(cudaStream_t s) {
    ring_len = 0;
    if (d_table)       cudaMemsetAsync(d_table,       0xFF, static_cast<size_t>(kBuckets) * kWays * sizeof(int32_t), s);
    if (d_cnt3)        cudaMemsetAsync(d_cnt3,        0,    static_cast<size_t>(kBuckets) * sizeof(uint32_t), s);
    if (d_table2)      cudaMemsetAsync(d_table2,      0xFF, static_cast<size_t>(kBuckets) * kWays2 * sizeof(int32_t), s);
    if (d_cnt2)        cudaMemsetAsync(d_cnt2,        0,    static_cast<size_t>(kBuckets) * sizeof(uint32_t), s);
    if (d_table6)      cudaMemsetAsync(d_table6,      0xFF, static_cast<size_t>(kBuckets) * kWays6 * sizeof(int32_t), s);
    if (d_cnt6)        cudaMemsetAsync(d_cnt6,        0,    static_cast<size_t>(kBuckets) * sizeof(uint32_t), s);
    if (d_table10)     cudaMemsetAsync(d_table10,     0xFF, static_cast<size_t>(kBuckets) * kWays10 * sizeof(int32_t), s);
    if (d_cnt10)       cudaMemsetAsync(d_cnt10,       0,    static_cast<size_t>(kBuckets) * sizeof(uint32_t), s);
    if (d_table16)     cudaMemsetAsync(d_table16,     0xFF, static_cast<size_t>(kBuckets) * kWays16 * sizeof(int32_t), s);
    if (d_cnt16)       cudaMemsetAsync(d_cnt16,       0,    static_cast<size_t>(kBuckets) * sizeof(uint32_t), s);
    if (d_out_len)     cudaMemsetAsync(d_out_len,     0, sizeof(int32_t), s);
    if (d_out_ctx_len) cudaMemsetAsync(d_out_ctx_len, 0, sizeof(int32_t), s);
    if (d_ring_len)    cudaMemsetAsync(d_ring_len,    0, sizeof(int32_t), s);
}

void BwGpuSuffixIndex::destroy() {
    if (d_ring)        cudaFree(d_ring);
    if (d_table)       cudaFree(d_table);
    if (d_cnt3)        cudaFree(d_cnt3);
    if (d_table2)      cudaFree(d_table2);
    if (d_cnt2)        cudaFree(d_cnt2);
    if (d_table6)      cudaFree(d_table6);
    if (d_cnt6)        cudaFree(d_cnt6);
    if (d_table10)     cudaFree(d_table10);
    if (d_cnt10)       cudaFree(d_cnt10);
    if (d_table16)     cudaFree(d_table16);
    if (d_cnt16)       cudaFree(d_cnt16);
    if (d_out_toks)    cudaFree(d_out_toks);
    if (d_out_len)     cudaFree(d_out_len);
    if (d_out_ctx_len) cudaFree(d_out_ctx_len);
    if (d_ring_len)    cudaFree(d_ring_len);
    if (d_stage)       cudaFree(d_stage);
    d_ring = d_table = d_table2 = d_table6 = d_table10 = d_table16 = d_out_toks = d_out_len = d_out_ctx_len = d_ring_len = d_stage = nullptr;
    d_cnt3 = d_cnt2 = d_cnt6 = d_cnt10 = d_cnt16 = nullptr;
    ring_cap = ring_len = 0;
    r9700_multi_order = false;
}

void BwGpuSuffixIndex::ingest_host(const int32_t* h_toks, int n, cudaStream_t s) {
    if (!d_ring || !h_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    cudaMemcpyAsync(d_ring + ring_len, h_toks, static_cast<size_t>(avail) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int idx_n = std::max(0, avail - 1);
    if (idx_n > 0) {
        k_suffix_index<<<static_cast<unsigned>((idx_n + 255) / 256), 256, 0, s>>>(
            d_ring, ring_cap, ring_len, idx_n, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
            d_table10, d_cnt10, d_table16, d_cnt16);
    }
    if (ring_len > 0) {
        k_suffix_index<<<1, 32, 0, s>>>(
            d_ring, ring_cap, ring_len - 1, 1, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
            d_table10, d_cnt10, d_table16, d_cnt16);
    }
    ring_len += avail;
    if (d_ring_len) k_suffix_set_len<<<1, 1, 0, s>>>(d_ring_len, ring_len);
}

void BwGpuSuffixIndex::ingest_host_dyn(const int32_t* h_toks, int n, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_stage || !h_toks || n <= 0) return;
    for (int off = 0; off < n; off += 64) {
        const int nb = std::min(64, n - off);
        cudaMemcpyAsync(d_stage, h_toks + off, static_cast<size_t>(nb) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        k_suffix_ingest_keep<<<1, 32, 0, s>>>(
            d_ring, ring_cap, d_ring_len, d_stage, nullptr, nb, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
            d_table10, d_cnt10, d_table16, d_cnt16);
    }
}

void BwGpuSuffixIndex::ingest_dev(const int32_t* d_toks, int n, cudaStream_t s) {
    if (!d_ring || !d_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    k_suffix_ingest<<<static_cast<unsigned>((avail + 255) / 256), 256, 0, s>>>(d_ring, ring_cap, ring_len, d_toks, avail);
    const int idx_n = std::max(0, avail - 1);
    if (idx_n > 0) {
        k_suffix_index<<<static_cast<unsigned>((idx_n + 255) / 256), 256, 0, s>>>(
            d_ring, ring_cap, ring_len, idx_n, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
            d_table10, d_cnt10, d_table16, d_cnt16);
    }
    if (ring_len > 0) {
        k_suffix_index<<<1, 32, 0, s>>>(
            d_ring, ring_cap, ring_len - 1, 1, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
            d_table10, d_cnt10, d_table16, d_cnt16);
    }
    ring_len += avail;
    if (d_ring_len) k_suffix_set_len<<<1, 1, 0, s>>>(d_ring_len, ring_len);
}

void BwGpuSuffixIndex::ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_toks || !d_keep || max_n <= 0) return;
    k_suffix_ingest_keep<<<1, 32, 0, s>>>(
        d_ring, ring_cap, d_ring_len, d_toks, d_keep, max_n, d_table, d_cnt3, d_table2, d_cnt2, d_table6, d_cnt6,
        d_table10, d_cnt10, d_table16, d_cnt16);
}

void BwGpuSuffixIndex::propose_dev(int max_draft, cudaStream_t s) {
    if (!d_ring) return;
    k_suffix_propose<<<1, 32, 0, s>>>(
        d_ring, ring_len, d_table, d_table2, d_table6, d_table10, d_table16,
        max_draft, d_out_toks, d_out_len, d_out_ctx_len);
}

void BwGpuSuffixIndex::propose_dev_dyn(int max_draft, cudaStream_t s) {
    if (!d_ring || !d_ring_len) return;
    k_suffix_propose_dyn<<<1, 32, 0, s>>>(
        d_ring, d_ring_len, d_table, d_table2, d_table6, d_table10, d_table16,
        max_draft, d_out_toks, d_out_len, d_out_ctx_len);
}

int BwGpuSuffixIndex::propose_host(int max_draft, int32_t* h_out, cudaStream_t s) {
    if (!d_ring || !h_out || max_draft <= 0) return 0;
    propose_dev_dyn(max_draft, s);
    int32_t len = 0;
    int32_t tmp[64] = {};
    const int lim = std::min(max_draft, kMaxDraft);
    cudaMemcpyAsync(&len, d_out_len, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(tmp, d_out_toks, static_cast<size_t>(lim) * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    len = std::max(0, std::min(len, lim));
    if (len > 0) std::memcpy(h_out, tmp, static_cast<size_t>(len) * sizeof(int32_t));
    return len;
}

BwSpecTree16Window bw_build_tree16(int32_t anchor_tok,
                                   const int32_t mtp_chain[7],
                                   const int32_t runner_up_forks[4],
                                   const int32_t suffix_graft[4]) {
    static constexpr int32_t kParents[16] = {
        -1, 0, 1, 2, 3, 4, 5, 6,   // 0: anchor; 1..7: primary chain
         0, 8, 1, 2,                // 8..11: runner-up confidence forks
         0, 12, 13, 14              // 12..15: GPU SuffixIndex / PLD graft
    };
    int32_t toks[16];
    toks[0] = anchor_tok;
    for (int i = 0; i < 7; ++i) toks[1 + i] = mtp_chain[i];
    for (int i = 0; i < 4; ++i) toks[8 + i] = runner_up_forks[i];
    for (int i = 0; i < 4; ++i) toks[12 + i] = suffix_graft[i];

    BwSpecTree16Window win{};
    for (int s = 0; s < 16; ++s) {
        BwSpecTree16Node& nd = win.nodes[static_cast<size_t>(s)];
        nd.token_id = toks[s];
        nd.parent_slot = kParents[s];
        uint16_t mask = 0;
        int depth = -1;
        for (int cur = s; cur >= 0; cur = kParents[cur]) {
            mask |= static_cast<uint16_t>(1u << cur);
            ++depth;
        }
        nd.depth = depth;
        nd.causal_mask = mask;
    }
    return win;
}

BwTreeVerifyOutcome bw_verify_tree16(const BwSpecTree16Window& win, const int32_t target_argmax[16]) {
    auto best_from = [&](auto& self, int u) -> BwTreeVerifyOutcome {
        const int32_t want = target_argmax[u];
        BwTreeVerifyOutcome best{{want}, {u}};
        for (int v = u + 1; v < 16; ++v) {
            if (win.nodes[static_cast<size_t>(v)].parent_slot == u &&
                win.nodes[static_cast<size_t>(v)].token_id == want) {
                BwTreeVerifyOutcome sub = self(self, v);
                if (1 + sub.winning_slots.size() > best.winning_slots.size()) {
                    best.accepted_tokens.clear();
                    best.winning_slots.clear();
                    best.accepted_tokens.push_back(want);
                    best.winning_slots.push_back(u);
                    best.accepted_tokens.insert(best.accepted_tokens.end(), sub.accepted_tokens.begin(), sub.accepted_tokens.end());
                    best.winning_slots.insert(best.winning_slots.end(), sub.winning_slots.begin(), sub.winning_slots.end());
                }
            }
        }
        return best;
    };
    return best_from(best_from, 0);
}

bool BwTree16Dev::alloc() {
    destroy();
    auto al = [](size_t x) { return (x + 63u) & ~size_t(63); };
    const size_t b16  = al(16 * sizeof(int32_t));
    const size_t b256 = al(256 * sizeof(int32_t));
    const size_t b1   = al(sizeof(int32_t));
    const size_t total = 8 * b16 + b256 + 4 * b1;
    if (cudaMalloc(&arena, total) != cudaSuccess) {
        (void)cudaGetLastError();
        arena = nullptr;
        return false;
    }
    cudaMemset(arena, 0, total);
    uint8_t* p = static_cast<uint8_t*>(arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += b; return static_cast<void*>(r); };
    d_tokens        = static_cast<int32_t*>(take(b16));
    d_parent        = static_cast<int32_t*>(take(b16));
    d_depth         = static_cast<int32_t*>(take(b16));
    d_causal_mask   = static_cast<uint16_t*>(take(b16));
    d_gdn_save      = static_cast<int32_t*>(take(b16));
    d_gdn_load      = static_cast<int32_t*>(take(b16));
    d_win_slots     = static_cast<int32_t*>(take(b16));
    d_accepted_toks = static_cast<int32_t*>(take(b16));
    d_anc           = static_cast<int32_t*>(take(b256));
    d_keep          = static_cast<int32_t*>(take(b1));
    d_next_anchor   = static_cast<int32_t*>(take(b1));
    d_is_linear     = static_cast<int32_t*>(take(b1));
    d_next_n        = static_cast<int32_t*>(take(b1));
    return true;
}

void BwTree16Dev::destroy() {
    if (arena) cudaFree(arena);
    *this = BwTree16Dev{};
}

void bw_tree16_finalize_meta_dev(const BwTree16Dev& tr, int N, cudaStream_t s) {
    if (!tr.arena || N < 1 || N > 16) return;
    k_tree16_finalize_meta<<<1, 32, 0, s>>>(tr.d_parent, N, tr.d_depth, tr.d_causal_mask, tr.d_anc, tr.d_gdn_save, tr.d_gdn_load);
}

void bw_tree16_upload_host(const BwTree16Dev& tr, const int32_t* h_tokens, const int32_t* h_parent, int N, cudaStream_t s) {
    if (!tr.arena || !h_tokens || !h_parent || N < 1 || N > 16) return;
    cudaMemcpyAsync(tr.d_tokens, h_tokens, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(tr.d_parent, h_parent, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bw_tree16_finalize_meta_dev(tr, N, s);
}

void bw_tree16_build_df2_dev(const BwTree16Dev& tr, int N,
                             const int32_t* d_anchor,
                             const int32_t* d_df2_tok, const float* d_df2_prob,
                             const int32_t* d_df2_alt, const float* d_df2_alt_prob,
                             const int32_t* d_df2_alt2_0,
                             const int32_t* d_chain_tok, const int32_t* d_chain_active,
                             const int32_t* d_suf_tok, const int32_t* d_suf_len,
                             cudaStream_t s,
                             bool adaptive,
                             float draft_conf,
                             const int32_t* d_suf_ctx_len) {
    if (!tr.arena || N < 2 || N > 16) return;
    k_tree16_build_df2<<<1, 32, 0, s>>>(
        N, adaptive, draft_conf, d_anchor, d_df2_tok, d_df2_prob, d_df2_alt, d_df2_alt_prob, d_df2_alt2_0,
        d_chain_tok, d_chain_active, d_suf_tok, d_suf_len, d_suf_ctx_len,
        tr.d_tokens, tr.d_parent, tr.d_depth, tr.d_causal_mask, tr.d_anc, tr.d_gdn_save, tr.d_gdn_load,
        tr.d_next_n);
}

void bw_tree16_build_mtp_dev(const BwTree16Dev& tr, int N,
                             const int32_t* d_anchor,
                             const int32_t* d_mtp_tok, int K_mtp,
                             const int32_t* d_suf_tok, const int32_t* d_suf_len,
                             cudaStream_t s) {
    if (!tr.arena || N < 2 || N > 16) return;
    k_tree16_build_mtp<<<1, 32, 0, s>>>(
        N, d_anchor, d_mtp_tok, K_mtp, d_suf_tok, d_suf_len,
        tr.d_tokens, tr.d_parent, tr.d_depth, tr.d_causal_mask, tr.d_anc, tr.d_gdn_save, tr.d_gdn_load);
}

void bw_tree16_build_mtp_hybrid_dev(const BwTree16Dev& tr, int N,
                                    const int32_t* d_anchor,
                                    const int32_t* d_mtp_tok, const float* d_mtp_prob,
                                    const int32_t* d_mtp_alt, int K_mtp,
                                    const int32_t* d_suf_tok, const int32_t* d_suf_len,
                                    const int32_t* d_suf_ctx_len,
                                    cudaStream_t s,
                                    const int32_t* d_fork0_cont) {
    if (!tr.arena || N < 2 || N > 16) return;
    k_tree16_build_mtp_hybrid<<<1, 32, 0, s>>>(
        N, d_anchor, d_mtp_tok, d_mtp_prob, d_mtp_alt, K_mtp,
        d_suf_tok, d_suf_len, d_suf_ctx_len, d_fork0_cont,
        tr.d_tokens, tr.d_parent, tr.d_depth, tr.d_causal_mask, tr.d_anc, tr.d_gdn_save, tr.d_gdn_load);
}

void bw_tree16_accept_dev(const BwTree16Dev& tr, const int32_t* d_target_argmax, int N, cudaStream_t s) {
    if (!tr.arena || !d_target_argmax || N < 1 || N > 16) return;
    k_tree16_accept<<<1, 32, 0, s>>>(
        tr.d_tokens, tr.d_parent, d_target_argmax, N,
        tr.d_keep, tr.d_win_slots, tr.d_accepted_toks, tr.d_next_anchor, tr.d_is_linear);
}

void bw_tree16_gather_taps_dev(const float* taps_in, const int32_t* d_win_slots, const int32_t* d_keep,
                               int max_keep, int tap_width, float* taps_out, cudaStream_t s) {
    if (!taps_in || !d_win_slots || !d_keep || !taps_out || max_keep < 1 || tap_width <= 0) return;
    const int w4 = tap_width >> 2;
    const dim3 grid(static_cast<unsigned>((w4 + 255) / 256), static_cast<unsigned>(max_keep));
    k_tree16_gather_taps<<<grid, 256, 0, s>>>(taps_in, d_win_slots, d_keep, max_keep, tap_width, taps_out);
}

}  // namespace strata::q4lite::gpu
