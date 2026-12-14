// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/q4lite/q4_spec_sample_gpu.cuh - on-device Top-K / Top-P / Min-P filtering, sparse repetition/frequency/presence
// penalty application, and lossless Leviathan-Kalman-Matias point-mass speculative rejection sampling for Q4Engine + Q4Mtp / Q4Dflash2.
// Eliminates the N * V * 4 B (4..16 MiB/round) D2H logits copy and mid-round stream synchronize during sampled speculation.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::q4lite::gpu {

struct SpecPenEntry {
    int32_t tok;
    int32_t count;
};

struct SpecGpuSamplerWs {
    float* blk_val = nullptr;       // [16 * kNb * 64]
    int32_t* blk_idx = nullptr;     // [16 * kNb * 64]
    SpecPenEntry* d_pen = nullptr;  // [pen_cap]
    int32_t* d_win = nullptr;       // [32]: win[0..15], drop_toks[0..15]
    double* d_u = nullptr;          // [32]: u_acc[0..15], u_draw[0..15]
    size_t pen_cap = 0;

    static constexpr int kNb = 64;
    static constexpr int kMaxK = 64;
    static constexpr int kMaxN = 16;

    bool ensure(size_t want_pen) {
        if (!blk_val) {
            const size_t n_cand = static_cast<size_t>(kMaxN) * kNb * kMaxK;
            if (cudaMalloc(reinterpret_cast<void**>(&blk_val), n_cand * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&blk_idx), n_cand * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_win), 2 * kMaxN * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_u), 2 * kMaxN * sizeof(double)) != cudaSuccess) {
                release();
                return false;
            }
        }
        if (want_pen > pen_cap) {
            if (d_pen) { cudaFree(d_pen); d_pen = nullptr; pen_cap = 0; }
            const size_t cap = std::max<size_t>(want_pen, 512);
            if (cudaMalloc(reinterpret_cast<void**>(&d_pen), cap * sizeof(SpecPenEntry)) != cudaSuccess) return false;
            pen_cap = cap;
        }
        return true;
    }

    void release() {
        if (blk_val) { cudaFree(blk_val); blk_val = nullptr; }
        if (blk_idx) { cudaFree(blk_idx); blk_idx = nullptr; }
        if (d_pen) { cudaFree(d_pen); d_pen = nullptr; }
        if (d_win) { cudaFree(d_win); d_win = nullptr; }
        if (d_u) { cudaFree(d_u); d_u = nullptr; }
        pen_cap = 0;
    }
};

namespace detail {

__device__ __forceinline__ bool spec_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ float spec_apply_tok_pen(float x, int tok, const SpecPenEntry* __restrict__ pen, int n_pen,
                                                    const int32_t* __restrict__ win, int row, int drop_old,
                                                    const int32_t* __restrict__ drop_toks,
                                                    float pen_repeat, float pen_freq, float pen_present) {
    int cnt = 0;
    if (n_pen > 0) {
        int lo = 0, hi = n_pen - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int mt = pen[mid].tok;
            if (mt == tok) { cnt = pen[mid].count; break; }
            if (mt < tok) lo = mid + 1;
            else hi = mid - 1;
        }
    }
    // Row j sees drafts win[1..j] appended to seq, and drops up to j oldest tokens when pen_last_n > 0 is at capacity.
    for (int r = 0; r < row; ++r) {
        if (win[1 + r] == tok) ++cnt;
        if (r < drop_old && drop_toks && drop_toks[r] == tok) --cnt;
    }
    if (cnt <= 0) return x;
    if (pen_repeat != 1.0f) x = x > 0.0f ? (x / pen_repeat) : (x * pen_repeat);
    x -= pen_freq * static_cast<float>(cnt) + pen_present;
    return x;
}

// Stage 1: grid (kNb, N), block 256.  Block (b, row) extracts exact Top-K (K <= 64) over its contiguous V-slice.
static __global__ void __launch_bounds__(256) k_spec_block_topk(const float* __restrict__ logits, int V, int K, int per_blk,
                                                         const SpecPenEntry* __restrict__ pen, int n_pen,
                                                         const int32_t* __restrict__ win, int drop_old,
                                                         float pen_repeat, float pen_freq, float pen_present, bool has_pen,
                                                         float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    const int b = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int lo = b * per_blk, hi = min(V, lo + per_blk);
    const float* lg = logits + static_cast<size_t>(row) * V;
    const int32_t* drop_toks = win + SpecGpuSamplerWs::kMaxN;

    constexpr int kMaxPerThr = 24;
    float lv[kMaxPerThr];
    int32_t li[kMaxPerThr];
    int ln = 0;
    for (int idx = lo + tid; idx < hi && ln < kMaxPerThr; idx += 256) {
        float x = lg[idx];
        if (has_pen) x = spec_apply_tok_pen(x, idx, pen, n_pen, win, row, drop_old, drop_toks, pen_repeat, pen_freq, pen_present);
        lv[ln] = x;
        li[ln] = idx;
        ++ln;
    }
    const bool fits_reg = (hi - lo) <= 256 * kMaxPerThr;

    const size_t base = (static_cast<size_t>(row) * gridDim.x + b) * SpecGpuSamplerWs::kMaxK;
    for (int k = 0; k < K; ++k) {
        float bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        int best_slot = -1;
        if (fits_reg) {
            for (int m = 0; m < ln; ++m) {
                if (li[m] >= 0 && spec_better(lv[m], li[m], bv, bi)) { bv = lv[m]; bi = li[m]; best_slot = m; }
            }
        } else {
            for (int idx = lo + tid; idx < hi; idx += 256) {
                float x = lg[idx];
                if (has_pen) x = spec_apply_tok_pen(x, idx, pen, n_pen, win, row, drop_old, drop_toks, pen_repeat, pen_freq, pen_present);
                bool used = false;
                for (int prev = 0; prev < k; ++prev) if (out_i[base + prev] == idx) { used = true; break; }
                if (!used && spec_better(x, idx, bv, bi)) { bv = x; bi = idx; }
            }
        }
        float wv = bv;
        int32_t wi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (spec_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if ((tid & 31) == 0) { s_v[tid >> 5] = wv; s_i[tid >> 5] = wi; }
        __syncthreads();
        if (tid < 32) {
            float gv = (tid < 8) ? s_v[tid] : -3.402823466e+38f;
            int32_t gi = (tid < 8) ? s_i[tid] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                if (spec_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) {
                s_v[8] = gv;
                s_i[8] = gi;
                out_v[base + k] = gv;
                out_i[base + k] = gi;
            }
        }
        __syncthreads();
        if (fits_reg && best_slot >= 0 && bi == s_i[8]) li[best_slot] = -1;
    }
}

// Stage 2: 1 CTA of 256 threads merges the kNb * K candidates per row and performs exact Leviathan-Kalman-Matias rejection sampling.
static __global__ void __launch_bounds__(256) k_spec_merge_and_reject(const float* __restrict__ blk_v, const int32_t* __restrict__ blk_i,
                                                               int N, int nb, int K, float temp, float top_p, float min_p,
                                                               const int32_t* __restrict__ win, const double* __restrict__ u_rand,
                                                               int32_t* __restrict__ d_keep, int32_t* __restrict__ d_argmax) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float top_val[SpecGpuSamplerWs::kMaxK];
    __shared__ int32_t top_idx[SpecGpuSamplerWs::kMaxK];
    __shared__ int s_done;
    __shared__ int s_keep;
    __shared__ int s_next;

    const int tid = threadIdx.x;
    if (tid == 0) { s_done = 0; s_keep = 1; s_next = -1; }
    __syncthreads();

    const int total_cand = nb * SpecGpuSamplerWs::kMaxK;
    constexpr int kCandPerThr = (SpecGpuSamplerWs::kNb * SpecGpuSamplerWs::kMaxK + 255) / 256; // 16

    const int nd = N - 1;
    for (int row = 0; row < N; ++row) {
        if (s_done) break;
        const size_t rbase = static_cast<size_t>(row) * total_cand;
        float cv[kCandPerThr];
        int32_t ci[kCandPerThr];
#pragma unroll
        for (int m = 0; m < kCandPerThr; ++m) {
            const int c = tid + 256 * m;
            const int blk = c / SpecGpuSamplerWs::kMaxK, rem = c % SpecGpuSamplerWs::kMaxK;
            if (blk < nb && rem < K) {
                cv[m] = blk_v[rbase + c];
                ci[m] = blk_i[rbase + c];
            } else {
                cv[m] = -3.402823466e+38f;
                ci[m] = -1;
            }
        }

        for (int k = 0; k < K; ++k) {
            float bv = -3.402823466e+38f;
            int32_t bi = 0x7fffffff;
            int bslot = -1;
#pragma unroll
            for (int m = 0; m < kCandPerThr; ++m) {
                if (ci[m] >= 0 && spec_better(cv[m], ci[m], bv, bi)) { bv = cv[m]; bi = ci[m]; bslot = m; }
            }
            float wv = bv;
            int32_t wi = bi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (spec_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            if ((tid & 31) == 0) { sv[tid >> 5] = wv; si[tid >> 5] = wi; }
            __syncthreads();
            if (tid < 32) {
                float gv = (tid < 8) ? sv[tid] : -3.402823466e+38f;
                int32_t gi = (tid < 8) ? si[tid] : 0x7fffffff;
#pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, off);
                    if (spec_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
                }
                if (tid == 0) {
                    sv[0] = gv;
                    si[0] = gi;
                    top_val[k] = gv;
                    top_idx[k] = gi;
                }
            }
            __syncthreads();
            if (bslot >= 0 && bi == si[0]) ci[bslot] = -1;
        }

        if (tid == 0) {
            int n = 0;
            while (n < K && top_idx[n] >= 0 && top_idx[n] < 0x7fffffff) ++n;
            double pr[SpecGpuSamplerWs::kMaxK];
            int cut = 1;
            if (temp <= 0.0f || n <= 1) {
                pr[0] = 1.0;
                cut = 1;
            } else {
                double z = 0.0;
                const double inv_t = 1.0 / static_cast<double>(temp);
                for (int i = 0; i < n; ++i) {
                    pr[i] = exp((static_cast<double>(top_val[i]) - static_cast<double>(top_val[0])) * inv_t);
                    z += pr[i];
                }
                cut = n;
                if (min_p > 0.0f) {
                    int c2 = 1;
                    while (c2 < n && pr[c2] >= static_cast<double>(min_p)) ++c2;
                    if (c2 < cut) cut = c2;
                }
                if (top_p < 1.0f && z > 0.0) {
                    double acc = 0.0;
                    for (int i = 0; i < cut; ++i) {
                        acc += pr[i] / z;
                        if (acc >= static_cast<double>(top_p)) { cut = i + 1; break; }
                    }
                }
                double zc = 0.0;
                for (int i = 0; i < cut; ++i) zc += pr[i];
                if (zc > 0.0) for (int i = 0; i < cut; ++i) pr[i] /= zc;
            }

            auto draw_residual = [&](double u_unit, int skip_tok) -> int32_t {
                double z = 0.0;
                for (int i = 0; i < cut; ++i) if (top_idx[i] != skip_tok) z += pr[i];
                if (z <= 0.0) return top_idx[0];
                double r = u_unit * z;
                int32_t last = top_idx[0];
                for (int i = 0; i < cut; ++i) {
                    if (top_idx[i] == skip_tok) continue;
                    last = top_idx[i];
                    r -= pr[i];
                    if (r <= 0.0) return top_idx[i];
                }
                return last;
            };

            if (row < nd) {
                const int32_t draft_d = win[1 + row];
                double pd = 0.0;
                for (int i = 0; i < cut; ++i) if (top_idx[i] == draft_d) { pd = pr[i]; break; }
                if (u_rand[row] < pd) {
                    d_argmax[row] = draft_d;
                    ++s_keep;
                } else {
                    const int32_t drawn = draw_residual(u_rand[SpecGpuSamplerWs::kMaxN + row], draft_d);
                    d_argmax[row] = drawn;
                    s_next = drawn;
                    s_done = 1;
                }
            } else {
                const int32_t bonus = draw_residual(u_rand[SpecGpuSamplerWs::kMaxN + nd], -1);
                d_argmax[nd] = bonus;
                s_next = bonus;
                s_done = 1;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *d_keep = s_keep;
        d_argmax[s_keep - 1] = s_next;
    }
}

}  // namespace detail

inline bool spec_sample_window_gpu(SpecGpuSamplerWs& ws, const float* d_logits, int V, int N, const int* win,
                                   float temperature, int top_k, float top_p, float min_p,
                                   bool has_pen, float pen_repeat, float pen_freq, float pen_present, int pen_last_n, int pen_from,
                                   const std::vector<int>& seq, std::vector<int>& scratch, std::vector<SpecPenEntry>& pen_host,
                                   const double u_rand[32], int32_t* d_keep, int32_t* d_argmax, cudaStream_t s) {
    pen_host.clear();
    const bool use_pen = has_pen && pen_last_n != 0;
    int32_t win_pack[2 * SpecGpuSamplerWs::kMaxN] = {};
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    int drop_old = 0;
    if (use_pen) {
        const int n = static_cast<int>(seq.size());
        int lo = pen_last_n < 0 ? 0 : std::max(0, n - pen_last_n);
        const int floor_lo = pen_from >= 0 ? std::min(pen_from, n) : 0;
        if (pen_from >= 0) lo = std::max(lo, floor_lo);
        scratch.clear();
        for (int i = lo; i < n; ++i)
            if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
        std::sort(scratch.begin(), scratch.end());
        for (size_t a = 0; a < scratch.size();) {
            size_t b = a + 1;
            while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
            pen_host.push_back(SpecPenEntry{static_cast<int32_t>(scratch[a]), static_cast<int32_t>(b - a)});
            a = b;
        }
        // Track tokens sliding out of [n + r - pen_last_n, n + r) as drafts r = 0..N-2 are appended.
        if (pen_last_n > 0) {
            for (int r = 0; r < N - 1; ++r) {
                const int old_lo = std::max(floor_lo, std::max(0, n + r - pen_last_n));
                const int new_lo = std::max(floor_lo, std::max(0, n + r + 1 - pen_last_n));
                win_pack[SpecGpuSamplerWs::kMaxN + r] = (new_lo > old_lo && old_lo < n) ? seq[old_lo] : -1;
            }
            drop_old = N - 1;
        }
    }
    if (!ws.ensure(pen_host.size())) return false;
    if (!pen_host.empty() && cudaMemcpyAsync(ws.d_pen, pen_host.data(), pen_host.size() * sizeof(SpecPenEntry), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_win, win_pack, sizeof(win_pack), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_rand, 2 * SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    const int nb = SpecGpuSamplerWs::kNb;
    const int per_blk = (V + nb - 1) / nb;
    detail::k_spec_block_topk<<<dim3(nb, N), 256, 0, s>>>(
        d_logits, V, K, per_blk, pen_host.empty() ? nullptr : ws.d_pen, static_cast<int>(pen_host.size()),
        ws.d_win, drop_old, pen_repeat, pen_freq, pen_present, use_pen, ws.blk_val, ws.blk_idx);
    detail::k_spec_merge_and_reject<<<1, 256, 0, s>>>(
        ws.blk_val, ws.blk_idx, N, nb, K, temperature, top_p, min_p, ws.d_win, ws.d_u, d_keep, d_argmax);
    return cudaGetLastError() == cudaSuccess;
}

// Fast path when exact sorted Top-K (stride kMaxK = 64 per token, no penalties) was already produced on device
// (e.g. by bw_vhead_topk64): skips k_spec_block_topk and feeds nb = 1 directly into k_spec_merge_and_reject.
inline bool spec_sample_window_gpu_topk(SpecGpuSamplerWs& ws, const float* d_top_val, const int32_t* d_top_idx,
                                        int N, int top_k, const int* win,
                                        float temperature, float top_p, float min_p,
                                        const double u_rand[32], int32_t* d_keep, int32_t* d_argmax, cudaStream_t s) {
    if (N < 1 || N > SpecGpuSamplerWs::kMaxN || !d_top_val || !d_top_idx) return false;
    int32_t win_pack[2 * SpecGpuSamplerWs::kMaxN] = {};
    for (int i = 0; i < N; ++i) win_pack[i] = win[i];
    if (!ws.ensure(0)) return false;
    if (cudaMemcpyAsync(ws.d_win, win_pack, sizeof(win_pack), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ws.d_u, u_rand, 2 * SpecGpuSamplerWs::kMaxN * sizeof(double), cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    const int K = temperature <= 0.0f ? 1 : std::min(std::max(1, top_k), SpecGpuSamplerWs::kMaxK);
    detail::k_spec_merge_and_reject<<<1, 256, 0, s>>>(
        d_top_val, d_top_idx, N, /*nb=*/1, K, temperature, top_p, min_p, ws.d_win, ws.d_u, d_keep, d_argmax);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::q4lite::gpu
