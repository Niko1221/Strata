// src/kernels/cuda/r9700_suffix_sam.cu - R9700 (gfx1201) GPU-resident 128K multi-order
// (16/12/8/5/3/2-gram) recency-ring hash-chain suffix index with multi-branch continuation output.
#include "strata/kernels/r9700_suffix_sam.hpp"

#include <algorithm>
#include <cstring>

namespace strata::kernels {
namespace {

// (a function, not an array: nvcc does not let device code index a host constexpr array)
__host__ __device__ constexpr int sam_order(int o) { return o == 0 ? 16 : o == 1 ? 12 : o == 2 ? 8 : o == 3 ? 5 : o == 4 ? 3 : 2; }
static_assert(R9700GpuSuffixSam::kNumOrders == 6, "sam_order holds 6 orders");

__device__ __forceinline__ uint32_t sam_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t hash_ngram_ring(const int32_t* __restrict__ ring, int pos, int ord) {
    uint32_t h = 0x811c9dc5u ^ (static_cast<uint32_t>(ord) * 0x9E3779B1u);
#pragma unroll 4
    for (int i = ord - 1; i >= 0; --i) {
        h = (h ^ static_cast<uint32_t>(ring[pos - i])) * 0x9E3779B1u + 0x85EBCA77u;
    }
    return sam_fmix32(h) & static_cast<uint32_t>(R9700GpuSuffixSam::kBucketMask);
}

__device__ __forceinline__ uint32_t hash_ngram_buf(const int32_t* __restrict__ buf, int end_idx, int ord) {
    uint32_t h = 0x811c9dc5u ^ (static_cast<uint32_t>(ord) * 0x9E3779B1u);
#pragma unroll 4
    for (int i = ord - 1; i >= 0; --i) {
        h = (h ^ static_cast<uint32_t>(buf[end_idx - i])) * 0x9E3779B1u + 0x85EBCA77u;
    }
    return sam_fmix32(h) & static_cast<uint32_t>(R9700GpuSuffixSam::kBucketMask);
}

__global__ void k_r9700_sam_copy_ring(int32_t* __restrict__ ring, int ring_cap, int prev_len,
                                      const int32_t* __restrict__ toks, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int pos = prev_len + i;
        if (pos < ring_cap) ring[pos] = toks[i];
    }
}

__global__ void k_r9700_sam_set_len(int32_t* __restrict__ d_len, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_len = val;
}

// Parallel multi-order hash-chain ingest over [start_pos, end_pos) (one CTA per 256 positions).
// Uses block-local LDS deduplication over immediate 4-token neighbors so adversarial periodic
// streams (e.g. 128K identical tokens) never serialize on a single global atomic address.
__global__ void k_r9700_sam_ingest_wave(const int32_t* __restrict__ ring, int ring_cap,
                                        int start_pos, int count,
                                        int32_t* __restrict__ head_all,
                                        int32_t* __restrict__ latest_all,
                                        int32_t* __restrict__ prev_all) {
    __shared__ uint32_t s_hash[256];
    __shared__ int32_t  s_next[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int idx = static_cast<int>(blockIdx.x) * 256 + tid;
    const int pos = start_pos + idx;
    const bool valid_pos = (idx < count) && (pos < ring_cap);
    const int32_t ntok = (valid_pos && (pos + 1 < ring_cap)) ? ring[pos + 1] : -1;
    s_next[tid] = ntok;

#pragma unroll
    for (int o = 0; o < R9700GpuSuffixSam::kNumOrders; ++o) {
        const int ord = sam_order(o);
        const bool active = valid_pos && (pos >= ord - 1);
        const uint32_t h = active ? hash_ngram_ring(ring, pos, ord) : 0xFFFFFFFFu;
        s_hash[tid] = h;
        __syncthreads();

        if (active) {
            // Suppress redundant global atomics ONLY when a higher-pos thread within +1..+4 slots
            // has BOTH the exact same bucket hash AND the exact same continuation token (periodic runs).
            bool dup_ahead = false;
            if (tid + 1 < 256 && s_hash[tid + 1] == h && s_next[tid + 1] == ntok) dup_ahead = true;
            else if (tid + 2 < 256 && s_hash[tid + 2] == h && s_next[tid + 2] == ntok) dup_ahead = true;
            else if (tid + 3 < 256 && s_hash[tid + 3] == h && s_next[tid + 3] == ntok) dup_ahead = true;
            else if (tid + 4 < 256 && s_hash[tid + 4] == h && s_next[tid + 4] == ntok) dup_ahead = true;

            if (!dup_ahead) {
                int32_t* head   = head_all   + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
                int32_t* latest = latest_all + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
                int32_t* prev   = prev_all   + static_cast<size_t>(o) * static_cast<size_t>(ring_cap);
                const int32_t old = atomicExch(&head[h], pos);
                prev[pos] = old;
                atomicMax(&latest[h], pos);
            }
        }
        __syncthreads();
    }
}

// Single-CTA HIP/CUDA-Graph-safe incremental ingest of (*d_keep or max_n) committed tokens (< 10 us).
// Computes all (position, order) hashes in parallel across 64 threads, then links all 6 orders in parallel!
__global__ void k_r9700_sam_ingest_keep(int32_t* __restrict__ ring, int ring_cap,
                                        int32_t* __restrict__ d_ring_len,
                                        const int32_t* __restrict__ toks,
                                        const int32_t* __restrict__ d_keep, int max_n,
                                        int32_t* __restrict__ head_all,
                                        int32_t* __restrict__ latest_all,
                                        int32_t* __restrict__ prev_all) {
    if (blockIdx.x != 0) return;
    __shared__ int s_prev_len;
    __shared__ int s_avail;
    __shared__ uint32_t s_hashes[64 * R9700GpuSuffixSam::kNumOrders];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const int pl = *d_ring_len;
        const int n = d_keep ? min(max_n, max(0, *d_keep)) : max_n;
        s_prev_len = pl;
        s_avail = min(n, max(0, ring_cap - pl));
    }
    __syncthreads();

    const int prev_len = s_prev_len;
    const int avail = s_avail;
    if (avail <= 0) return;
    for (int i = tid; i < avail; i += blockDim.x) {
        ring[prev_len + i] = toks[i];
    }
    __syncthreads();

    const int new_len = prev_len + avail;
    const int base_p  = max(1, prev_len - 1);
    const int n_pos   = min(64, max(0, (new_len - 1) - base_p));
    const int total_pairs = n_pos * R9700GpuSuffixSam::kNumOrders;
    for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
        const int pi = idx / R9700GpuSuffixSam::kNumOrders;
        const int o  = idx - pi * R9700GpuSuffixSam::kNumOrders;
        const int pos = base_p + pi;
        const int ord = sam_order(o);
        s_hashes[idx] = (pos >= ord - 1) ? hash_ngram_ring(ring, pos, ord) : 0xFFFFFFFFu;
    }
    __syncthreads();

    if (tid < R9700GpuSuffixSam::kNumOrders) {
        const int o = tid;
        int32_t* head   = head_all   + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
        int32_t* latest = latest_all + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
        int32_t* prev   = prev_all   + static_cast<size_t>(o) * static_cast<size_t>(ring_cap);
        for (int pi = 0; pi < n_pos; ++pi) {
            const uint32_t h = s_hashes[pi * R9700GpuSuffixSam::kNumOrders + o];
            if (h == 0xFFFFFFFFu) continue;
            const int pos = base_p + pi;
            prev[pos] = head[h];
            head[h] = pos;
            if (pos > latest[h]) latest[h] = pos;
        }
    }
    if (tid == 0) {
        *d_ring_len = new_len;
    }
}

// 1 wave32 (32 threads) per query: evaluates up to 12 hash-chain candidates in parallel across
// orders 16 -> 12 -> 8 -> 5 -> 3 -> 2, returning exact longest suffix match + top-3 distinct
// continuation branches (next_tok, source_pos, count, last_pos, cont_toks[28]).
__global__ void k_r9700_sam_query_batch(const int32_t* __restrict__ ring, int ring_cap,
                                        const int32_t* __restrict__ d_ring_len,
                                        const int32_t* __restrict__ head_all,
                                        const int32_t* __restrict__ latest_all,
                                        const int32_t* __restrict__ prev_all,
                                        const int32_t* __restrict__ d_extra,
                                        const int32_t* __restrict__ d_extra_len,
                                        int extra_stride,
                                        int min_match, int max_cont,
                                        R9700GpuSamResult* __restrict__ d_out) {
    static constexpr int kMaxWalk = 8;
    __shared__ int32_t s_q[R9700GpuSuffixSam::kMaxMatch];
    __shared__ uint32_t s_ord_h[R9700GpuSuffixSam::kNumOrders];
    __shared__ int32_t s_cands[kMaxWalk];
    __shared__ int32_t s_ml[kMaxWalk];
    __shared__ int32_t s_next[kMaxWalk];
    __shared__ int32_t s_emit_sp[R9700GpuSamResult::kMaxBranches];
    __shared__ int32_t s_emit_kl[R9700GpuSamResult::kMaxBranches];
    __shared__ int32_t s_emit_per[R9700GpuSamResult::kMaxBranches];
    __shared__ int32_t s_emit_nb;
    __shared__ int32_t s_qlen;
    __shared__ int32_t s_ncand;
    __shared__ int32_t s_found;

    const int qid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ring_len = *d_ring_len;
    const int xlen = (d_extra != nullptr && d_extra_len != nullptr)
        ? min(R9700GpuSuffixSam::kMaxExtra, max(0, d_extra_len[qid]))
        : 0;
    const int total_len = ring_len + xlen;

    // Build s_q in parallel across all 32 lanes (2 loads/lane instead of 64 serial loads!)
    if (tid == 0) {
        s_found = 0;
        s_qlen = min(R9700GpuSuffixSam::kMaxMatch, total_len);
    }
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
            R9700GpuSamResult& res = d_out[qid];
            res.match_len = 0;
            res.occ_count = 0;
            res.most_recent_end_pos = 0;
            res.n_branches = 0;
        }
        return;
    }

    const int max_valid_p = ring_len - 2;   // must have continuation at p + 1 < ring_len
    const int q_end = ql - 1;

    // Precompute all 6 order hashes in parallel across lanes 0..5!
    if (tid < R9700GpuSuffixSam::kNumOrders) {
        const int ord = sam_order(tid);
        s_ord_h[tid] = (ql >= ord) ? hash_ngram_buf(s_q, q_end, ord) : 0u;
    }
    __syncthreads();

    for (int o = 0; o < R9700GpuSuffixSam::kNumOrders; ++o) {
        if (s_found != 0) break;
        const int ord = sam_order(o);
        if (ord < min_match && o > 0 && sam_order(o - 1) < min_match) break;
        if (ql < ord) continue;

        if (tid == 0) {
            const uint32_t h = s_ord_h[o];
            const int32_t* head   = head_all   + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
            const int32_t* latest = latest_all + static_cast<size_t>(o) * R9700GpuSuffixSam::kBuckets;
            const int32_t* prev   = prev_all   + static_cast<size_t>(o) * static_cast<size_t>(ring_cap);

            int nc = 0;
            const int32_t lp = latest[h];
            if (lp >= ord - 1 && lp <= max_valid_p) {
                s_cands[nc++] = lp;
            }
            int32_t p = head[h];
            int guard = 0;
            while (p >= 0 && nc < kMaxWalk && guard < 10) {
                if (p >= ord - 1 && p <= max_valid_p && p != lp) {
                    s_cands[nc++] = p;
                }
                p = prev[p];
                ++guard;
            }
            s_ncand = nc;
        }
        __syncthreads();

        const int nc = s_ncand;
        if (nc == 0) continue;

        // 4 lanes per candidate (8 candidates x 4 lanes = full wave32!) computes exact match_len up to 64 in <=16 steps!
        {
            const int c = tid >> 2;
            const int sub = tid & 3;
            int mis = 64;
            if (c < nc) {
                const int p = s_cands[c];
                const int lim = min(ql, p + 1);
                mis = lim;
                for (int j = sub; j < lim; j += 4) {
                    if (ring[p - j] != s_q[q_end - j]) {
                        mis = j;
                        break;
                    }
                }
            }
            mis = min(mis, __shfl_xor_sync(0xffffffffu, mis, 1));
            mis = min(mis, __shfl_xor_sync(0xffffffffu, mis, 2));
            if (c < nc && sub == 0) {
                if (mis < ord) {
                    s_ml[c] = 0;
                    s_next[c] = -1;
                } else {
                    s_ml[c] = mis;
                    s_next[c] = ring[s_cands[c] + 1];
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_ml = 0;
            for (int c = 0; c < nc; ++c) {
                if (s_ml[c] > best_ml) best_ml = s_ml[c];
            }
            if (best_ml >= min_match && best_ml >= ord) {
                s_found = 1;
                R9700GpuSamResult& res = d_out[qid];
                res.match_len = best_ml;
                uint32_t occ = 0;
                int32_t max_pos = -1;

                // Aggregate up to 3 distinct next-token continuation branches among exact best_ml hits.
                struct Agg {
                    int32_t  tok;
                    uint32_t count;
                    int32_t  last_pos;
                    int32_t  emit_pos;
                };
                __shared__ Agg aggs[R9700GpuSamResult::kMaxBranches];
                int n_agg = 0;

                for (int c = 0; c < nc; ++c) {
                    if (s_ml[c] != best_ml) continue;
                    const int32_t p = s_cands[c];
                    const int32_t nt = s_next[c];
                    ++occ;
                    if (p > max_pos) max_pos = p;

                    int hit = -1;
                    for (int b = 0; b < n_agg; ++b) {
                        if (aggs[b].tok == nt) { hit = b; break; }
                    }
                    if (hit >= 0) {
                        aggs[hit].count += 1;
                        if (p > aggs[hit].last_pos) aggs[hit].last_pos = p;
                        // Prefer a position with >= 4 tokens of continuation if latest is right at ring_len-2.
                        const int cur_av = (ring_len - 1) - aggs[hit].emit_pos;
                        const int new_av = (ring_len - 1) - p;
                        if ((new_av >= 4 && cur_av < 4) || (new_av >= 4 && cur_av >= 4 && p > aggs[hit].emit_pos) ||
                            (new_av < 4 && cur_av < 4 && new_av > cur_av)) {
                            aggs[hit].emit_pos = p;
                        }
                    } else if (n_agg < R9700GpuSamResult::kMaxBranches) {
                        aggs[n_agg++] = {nt, 1u, p, p};
                    } else {
                        // Replace lowest-count/oldest entry if needed (rare when >3 distinct continuations)
                        int worst = 0;
                        for (int b = 1; b < n_agg; ++b) {
                            if (aggs[b].count < aggs[worst].count ||
                                (aggs[b].count == aggs[worst].count && aggs[b].last_pos < aggs[worst].last_pos)) {
                                worst = b;
                            }
                        }
                        if (aggs[worst].count == 1u && p > aggs[worst].last_pos) {
                            aggs[worst] = {nt, 1u, p, p};
                        }
                    }
                }

                // Sort top-3 branches by (count DESC, last_pos DESC)
                for (int i = 0; i < n_agg; ++i) {
                    for (int j = i + 1; j < n_agg; ++j) {
                        if (aggs[j].count > aggs[i].count ||
                            (aggs[j].count == aggs[i].count && aggs[j].last_pos > aggs[i].last_pos)) {
                            Agg tmp = aggs[i];
                            aggs[i] = aggs[j];
                            aggs[j] = tmp;
                        }
                    }
                }

                res.occ_count = occ;
                res.most_recent_end_pos = (max_pos >= 0) ? static_cast<uint32_t>(max_pos) : 0u;
                res.n_branches = n_agg;
                s_emit_nb = n_agg;

                const int k_lim = min(max_cont, R9700GpuSamBranch::kMaxCont);
                for (int b = 0; b < n_agg; ++b) {
                    R9700GpuSamBranch& dst = res.branches[b];
                    const int32_t sp = aggs[b].emit_pos + 1;
                    dst.next_tok = aggs[b].tok;
                    dst.source_pos = static_cast<uint32_t>(sp);
                    dst.count = aggs[b].count;
                    dst.last_pos = static_cast<uint32_t>(aggs[b].last_pos);
                    const int period = (ring_len - 1) - aggs[b].emit_pos;
                    const bool allow_periodic = (xlen == 0 && period > 0 && period <= best_ml);
                    const int kl = allow_periodic ? k_lim : min(k_lim, max(0, ring_len - sp));
                    dst.cont_len = kl;
                    s_emit_sp[b] = sp;
                    s_emit_kl[b] = kl;
                    s_emit_per[b] = allow_periodic ? period : 0;
                }
            } else {
                s_emit_nb = 0;
            }
        }
        __syncthreads();
        if (s_found != 0) {
            // Copy up to 28 continuation tokens per branch in parallel across all 32 wave32 lanes!
            const int nb = s_emit_nb;
            R9700GpuSamResult& res = d_out[qid];
            for (int b = 0; b < nb; ++b) {
                const int kl = s_emit_kl[b];
                if (tid < kl) {
                    const int sp = s_emit_sp[b];
                    const int per = s_emit_per[b];
                    const int pos_k = sp + tid;
                    const int src_i = (pos_k < ring_len) ? pos_k : (sp + (tid % per));
                    res.branches[b].cont_toks[tid] = ring[src_i];
                }
            }
            break;
        }
    }

    if (tid == 0 && s_found == 0) {
        R9700GpuSamResult& res = d_out[qid];
        res.match_len = 0;
        res.occ_count = 0;
        res.most_recent_end_pos = 0;
        res.n_branches = 0;
    }
}

void launch_wave_ingest(const int32_t* d_ring, int ring_cap, int start_pos, int end_pos,
                        int32_t* d_head, int32_t* d_latest, int32_t* d_prev, cudaStream_t s) {
    if (end_pos <= start_pos) return;
    // Chunk into 16,384-token waves so d_head chains naturally stay newest-wave-first while d_latest is exact atomicMax.
    static constexpr int kWaveChunk = 16384;
    for (int p0 = start_pos; p0 < end_pos; p0 += kWaveChunk) {
        const int cnt = std::min(kWaveChunk, end_pos - p0);
        const unsigned grid = static_cast<unsigned>((cnt + 255) / 256);
        k_r9700_sam_ingest_wave<<<grid, 256, 0, s>>>(d_ring, ring_cap, p0, cnt, d_head, d_latest, d_prev);
    }
}

}  // namespace

bool R9700GpuSuffixSam::init(int max_ctx, cudaStream_t s) {
    destroy();
    ring_cap = std::max(4096, std::min(max_ctx, kDefaultCap));
    ring_len = 0;
    const size_t head_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(kBuckets) * sizeof(int32_t);
    const size_t prev_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(ring_cap) * sizeof(int32_t);
    const bool ok =
        cudaMalloc(&d_ring, static_cast<size_t>(ring_cap) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_head, head_bytes) == cudaSuccess &&
        cudaMalloc(&d_latest, head_bytes) == cudaSuccess &&
        cudaMalloc(&d_prev, prev_bytes) == cudaSuccess &&
        cudaMalloc(&d_ring_len, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&d_stage, 64 * sizeof(int32_t)) == cudaSuccess &&
        cudaHostAlloc(&h_stage, 64 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
        cudaMalloc(&d_res, static_cast<size_t>(kMaxBatchQ) * sizeof(R9700GpuSamResult)) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        destroy();
        return false;
    }
    reset(s);
    return true;
}

void R9700GpuSuffixSam::reset(cudaStream_t s) {
    ring_len = 0;
    const size_t head_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(kBuckets) * sizeof(int32_t);
    if (d_head)     cudaMemsetAsync(d_head, 0xFF, head_bytes, s);
    if (d_latest)   cudaMemsetAsync(d_latest, 0xFF, head_bytes, s);
    if (d_ring_len) cudaMemsetAsync(d_ring_len, 0, sizeof(int32_t), s);
}

void R9700GpuSuffixSam::destroy() {
    if (d_ring)     cudaFree(d_ring);
    if (d_head)     cudaFree(d_head);
    if (d_latest)   cudaFree(d_latest);
    if (d_prev)     cudaFree(d_prev);
    if (d_ring_len) cudaFree(d_ring_len);
    if (d_stage)    cudaFree(d_stage);
    if (h_stage)    cudaFreeHost(h_stage);
    if (d_res)      cudaFree(d_res);
    d_ring = d_head = d_latest = d_prev = d_ring_len = d_stage = h_stage = nullptr;
    d_res = nullptr;
    ring_cap = ring_len = 0;
}

void R9700GpuSuffixSam::ingest_host(const int32_t* h_toks, int n, cudaStream_t s) {
    if (!d_ring || !h_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    cudaMemcpyAsync(d_ring + ring_len, h_toks, static_cast<size_t>(avail) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int new_len = ring_len + avail;
    const int start_p = std::max(1, ring_len - 1);
    const int end_p   = new_len - 1;
    launch_wave_ingest(d_ring, ring_cap, start_p, end_p, d_head, d_latest, d_prev, s);
    ring_len = new_len;
    if (d_ring_len) k_r9700_sam_set_len<<<1, 1, 0, s>>>(d_ring_len, ring_len);
}

void R9700GpuSuffixSam::ingest_host_dyn(const int32_t* h_toks, int n, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_stage || !h_toks || n <= 0) return;
    for (int off = 0; off < n; off += 64) {
        const int nb = std::min(64, n - off);
        const int32_t* src = h_toks + off;
        if (h_stage) {
            std::memcpy(h_stage, src, static_cast<size_t>(nb) * sizeof(int32_t));
            src = h_stage;
        }
        cudaMemcpyAsync(d_stage, src, static_cast<size_t>(nb) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        k_r9700_sam_ingest_keep<<<1, 64, 0, s>>>(d_ring, ring_cap, d_ring_len, d_stage, nullptr, nb, d_head, d_latest, d_prev);
    }
}

void R9700GpuSuffixSam::ingest_dev(const int32_t* d_toks, int n, cudaStream_t s) {
    if (!d_ring || !d_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    k_r9700_sam_copy_ring<<<static_cast<unsigned>((avail + 255) / 256), 256, 0, s>>>(d_ring, ring_cap, ring_len, d_toks, avail);
    const int new_len = ring_len + avail;
    const int start_p = std::max(1, ring_len - 1);
    const int end_p   = new_len - 1;
    launch_wave_ingest(d_ring, ring_cap, start_p, end_p, d_head, d_latest, d_prev, s);
    ring_len = new_len;
    if (d_ring_len) k_r9700_sam_set_len<<<1, 1, 0, s>>>(d_ring_len, ring_len);
}

void R9700GpuSuffixSam::ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_toks || !d_keep || max_n <= 0) return;
    k_r9700_sam_ingest_keep<<<1, 64, 0, s>>>(d_ring, ring_cap, d_ring_len, d_toks, d_keep, max_n, d_head, d_latest, d_prev);
}

void R9700GpuSuffixSam::query_root_dev(int min_match, int max_cont, R9700GpuSamResult* d_out, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_out) return;
    k_r9700_sam_query_batch<<<1, 32, 0, s>>>(
        d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
        nullptr, nullptr, 0, std::max(2, min_match), std::clamp(max_cont, 1, R9700GpuSamBranch::kMaxCont), d_out);
}

void R9700GpuSuffixSam::query_batch_dev(int n_queries,
                                        const int32_t* d_extra,
                                        const int32_t* d_extra_len,
                                        int extra_stride,
                                        int min_match,
                                        int max_cont,
                                        R9700GpuSamResult* d_out,
                                        cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_out || n_queries <= 0) return;
    const int nq = std::min(n_queries, kMaxBatchQ);
    k_r9700_sam_query_batch<<<static_cast<unsigned>(nq), 32, 0, s>>>(
        d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
        d_extra, d_extra_len, extra_stride,
        std::max(2, min_match), std::clamp(max_cont, 1, R9700GpuSamBranch::kMaxCont), d_out);
}

bool R9700GpuSuffixSam::query_root_host(int min_match, int max_cont, R9700GpuSamResult& h_out, cudaStream_t s) {
    if (!d_ring || !d_ring_len || !d_res) return false;
    query_root_dev(min_match, max_cont, d_res, s);
    if (cudaMemcpyAsync(&h_out, d_res, sizeof(R9700GpuSamResult), cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return h_out.n_branches > 0;
}

}  // namespace strata::kernels
