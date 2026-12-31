// hy4_dfly2.hip.h - the DFly2 drafter of Hy4-Flash on the Runner's kernels (serving procedure of the owner, phaseA-tests/hy4/DFLY2-PROCEDURE-OWNER.md).
//
// One draft step (target processed positions 0..a-1, anchor token x_a emitted but not processed, h_{a-1} = target h_final of position a-1):
//   block  = [x_a, 120009 x K] at positions a..a+K, rows E(.) of the target's embed_tokens
//   slot 0 : H[0] += gate * eh_proj([enorm(E(x_a)) ; hnorm(h_{a-1})])             (raw gate, no sigmoid)
//   5 layers once over the B = K+1 rows; layer d reads the cached latents of target layer 25+4d (all rows < a, or its top-2048 picks at a-1) plus the block's own latents,
//     both through the draft layer's own kv_b_proj (absorbed form, the decode MLA kernels); intra-block causal; per-head sink in the denominator
//   final_norm, then for j = 1..K: hc_in = [hidden_norm(Hf[j]) ; embed_norm(E(prev))], h_corr = Hf[j] + down(silu(gate(hc_in)) * up(hc_in)), y_j = argmax lm_head(h_corr),
//     prev = y_j, conf_j = sigmoid(confidence_head(h_corr))
// The own block rows are written into the TARGET layer's cache slots a..a+K (free slots: the verify pass rewrites a..a+K' before it reads them, later positions write before they read).
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
#include "hy4_graph.hip.h"
#include "hy4_mtp.hip.h"
#if !HY4_CUDA
#include "hy4_suffix_sam.hip.h"
#endif

namespace hy4 {

struct SampleOpts {
    float temperature = 0.f;  // 0 = greedy
    float top_p = 1.f;
    int top_k = 64;
    float min_p = 0.f;
    float rep = 1.f, freq = 0.f, pres = 0.f;
    int last_n = 64;
    uint64_t seed = 0;
    bool greedy() const { return temperature <= 0.f; }
    bool penalties() const { return rep != 1.f || freq != 0.f || pres != 0.f; }
};

using SparseDist = std::vector<std::pair<int32_t, double>>;

// Exact normalized probability distribution from a full logits row [V] under SampleOpts + history penalties.
// Matches hy4_serve's sample_host bit-for-bit: penalties -> top-k (<=64) -> temp softmax -> min_p -> top_p -> renorm.
inline void compute_dist_full(const float* lg_in, int V, const SampleOpts& s, const std::vector<int32_t>& hist, SparseDist& out) {
    out.clear();
    std::unordered_map<int32_t, int> count;
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
    }
    auto adj = [&](int id) -> float {
        float x = lg_in[id];
        if (!count.empty()) {
            auto it = count.find(id);
            if (it != count.end()) {
                if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
                x -= (float)it->second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
            }
        }
        return x;
    };
    const int K = std::min(std::max(1, s.top_k), 64);
    // Single-pass top-K maintenance avoids allocating & partial_sorting a 120K index vector on every verify row!
    std::pair<float, int> top[65];
    int ntop = 0;
    for (int i = 0; i < V; ++i) {
        float v = adj(i);
        if (ntop < K || v > top[ntop - 1].first) {
            int pos = ntop < K ? ntop++ : K - 1;
            while (pos > 0 && (v > top[pos - 1].first || (v == top[pos - 1].first && i < top[pos - 1].second))) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = {v, i};
        }
    }
    if (ntop == 0) return;
    if (s.greedy()) {
        out.push_back({top[0].second, 1.0});
        return;
    }
    double p[64];
    const double mx = top[0].first;
    double sum = 0.0;
    for (int i = 0; i < ntop; ++i) {
        p[i] = std::exp(((double)top[i].first - mx) / (double)s.temperature);
        sum += p[i];
    }
    for (int i = 0; i < ntop; ++i) p[i] /= sum;
    int keep = ntop;
    if (s.min_p > 0.f) {
        const double thr = (double)s.min_p * p[0];
        keep = 1;
        while (keep < ntop && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= (double)s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    out.reserve(keep);
    for (int i = 0; i < keep; ++i) out.push_back({top[i].second, p[i] / z});
}

// Normalized draft distribution over a reduced candidate subset (ids[0..N-1], scores[0..N-1]).
inline void compute_dist_cand(const int32_t* ids, const float* scores, int N, const SampleOpts& s, const std::vector<int32_t>& hist, SparseDist& out) {
    out.clear();
    if (N <= 0) return;
    std::unordered_map<int32_t, int> count;
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
    }
    const int K = std::min(std::min(std::max(1, s.top_k), 64), N);
    std::vector<std::pair<float, int32_t>> cand((size_t)N);
    for (int i = 0; i < N; ++i) {
        float x = scores[i];
        int32_t id = ids[i];
        if (!count.empty()) {
            auto it = count.find(id);
            if (it != count.end()) {
                if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
                x -= (float)it->second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
            }
        }
        cand[i] = {x, id};
    }
    std::partial_sort(cand.begin(), cand.begin() + K, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (s.greedy()) {
        out.push_back({cand[0].second, 1.0});
        return;
    }
    double p[64];
    const double mx = cand[0].first;
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp(((double)cand[i].first - mx) / (double)s.temperature);
        sum += p[i];
    }
    for (int i = 0; i < K; ++i) p[i] /= sum;
    int keep = K;
    if (s.min_p > 0.f) {
        const double thr = (double)s.min_p * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= (double)s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    out.reserve(keep);
    for (int i = 0; i < keep; ++i) out.push_back({cand[i].second, p[i] / z});
}

inline int32_t sample_from_dist(const SparseDist& dist, std::mt19937_64& rng) {
    if (dist.empty()) return 0;
    double z = 0.0;
    for (const auto& kv : dist) z += kv.second;
    if (z <= 0.0) return dist[0].first;
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng), c = 0.0;
    for (const auto& kv : dist) {
        c += kv.second;
        if (r <= c) return kv.first;
    }
    return dist.back().first;
}

inline double dist_prob_of(const SparseDist& dist, int32_t tok) {
    for (const auto& kv : dist)
        if (kv.first == tok) return kv.second;
    return 0.0;
}

// A8: Exact penalty-table builder for GPU top-K & GPU DFly2.1 prob dev_chain.
// Returns count of unique penalized token IDs in [0..max_n], or -1 if unique count exceeds max_n.
inline int build_penalty_table(const SampleOpts& s, const std::vector<int32_t>& hist, int max_n, int32_t* out_ids, int32_t* out_cnt) {
    if (!s.penalties() || s.last_n <= 0 || hist.empty()) return 0;
    const size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
    int n = 0;
    for (size_t i = from; i < hist.size(); ++i) {
        const int32_t id = hist[i];
        int found = -1;
        for (int j = 0; j < n; ++j) {
            if (out_ids[j] == id) { found = j; break; }
        }
        if (found >= 0) {
            out_cnt[found] += 1;
        } else {
            if (n >= max_n) return -1;
            out_ids[n] = id;
            out_cnt[n] = 1;
            ++n;
        }
    }
    return n;
}

// A8: Exact normalized distribution from GPU-extracted sorted Top-K (ids[0..K-1], vals[0..K-1]).
// Bit-identical to compute_dist_full (penalties were already applied on GPU in k_sample_topk_rows).
inline void compute_dist_from_topk(const int32_t* ids, const float* vals, int K, const SampleOpts& s, SparseDist& out) {
    out.clear();
    const int ntop = std::min(std::max(1, K), 64);
    if (ntop <= 0) return;
    if (s.greedy()) {
        out.push_back({ids[0], 1.0});
        return;
    }
    double p[64];
    const double mx = (double)vals[0];
    double sum = 0.0;
    for (int i = 0; i < ntop; ++i) {
        p[i] = std::exp(((double)vals[i] - mx) / (double)s.temperature);
        sum += p[i];
    }
    if (!(sum > 0.0)) {
        out.push_back({ids[0], 1.0});
        return;
    }
    for (int i = 0; i < ntop; ++i) p[i] /= sum;
    int keep = ntop;
    if (s.min_p > 0.f) {
        const double thr = (double)s.min_p * p[0];
        keep = 1;
        while (keep < ntop && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= (double)s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    out.reserve((size_t)keep);
    if (z > 0.0) {
        for (int i = 0; i < keep; ++i) out.push_back({ids[i], p[i] / z});
    } else {
        out.push_back({ids[0], 1.0});
    }
}

constexpr int DFLY_MASK_ID = 120009;
constexpr int DFLY_KMAX = 7;
constexpr int DFLY_BMAX = DFLY_KMAX + 1;
constexpr int DFLY_LAYERS[5] = {25, 29, 33, 37, 41};

// out[0:3072) = rms(a) * wa, out[3072:6144) = rms(b) * wb ; one block of 256 threads
__global__ void k_dfly_cat2(const float* __restrict__ a, const float* __restrict__ wa, const float* __restrict__ b, const float* __restrict__ wb, __half* __restrict__ out, float eps) {
    __shared__ float sh[32];
    float sa = 0, sb = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sh);
    sb = block_sum(sb, sh);
    const float ia = rsqrtf(sa / HID + eps), ib = rsqrtf(sb / HID + eps);
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        out[i] = __float2half(a[i] * ia * wa[i]);
        out[HID + i] = __float2half(b[i] * ib * wb[i]);
    }
}

// h0[i] += gate[i] * f[i]
__global__ void k_dfly_fuse(float* __restrict__ h0, const float* __restrict__ gate, const float* __restrict__ f) {
    for (int i = threadIdx.x; i < HID; i += blockDim.x) h0[i] += gate[i] * f[i];
}

// DFly2.1 fuse012: H[0] += gate * f; if B>=2 && gate1: H[1] += gate1 * f; if B>=3 && gate2: H[2] += gate2 * f
__global__ void k_dfly_fuse012(float* __restrict__ H, const float* __restrict__ gate, const float* __restrict__ gate1,
                               const float* __restrict__ gate2, const float* __restrict__ f, int B) {
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float fv = f[i];
        H[i] += gate[i] * fv;
        if (B >= 2 && gate1) H[HID + i] += gate1[i] * fv;
        if (B >= 3 && gate2) H[2 * HID + i] += gate2[i] * fv;
    }
}

// DFly2.1 slot_scale + confidence head + rank-128 lc half cast:
//   v = lc[0..127] * slot_scale
//   lc_h[0..127] = half(v)    (applied BEFORE out_proj(low))
//   conf = sigmoid(dot(Hf_j[0..3071], cw[0..3071]) + dot(v[0..127], cw[3072..3199]) + cb[0])  (uses UNCORRECTED Hf_j)
__global__ void k_dfly21_conf_lc(const float* __restrict__ Hf_j, const float* __restrict__ lc,
                                 const float* __restrict__ cw, const float* __restrict__ cb,
                                 __half* __restrict__ lc_h, float* __restrict__ conf, int lc_rank, float slot_scale, bool conf_with_lc) {
    __shared__ float sh[32];
    float dot = 0.f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) dot += Hf_j[i] * cw[i];
    for (int i = threadIdx.x; i < lc_rank; i += blockDim.x) {
        const float v = lc[i] * slot_scale;
        lc_h[i] = __float2half(v);
        if (conf_with_lc) dot += v * cw[HID + i];
    }
    dot = block_sum(dot, sh);
    if (threadIdx.x == 0) *conf = 1.0f / (1.0f + expf(-(dot + cb[0])));
}

// DFly2.1 gather base logits for candidate token ids: score[k] = base_logits_j[cand[k]]
__global__ void k_dfly21_gather_base(const float* __restrict__ base_logits_j, const int32_t* __restrict__ cand,
                                     float* __restrict__ score, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        score[i] = base_logits_j[cand[i]];
    }
}

#if !HY4_CUDA
// Zero-sync device-slot variants for Hy4DflyDevChain (read j = *d_slot_j and skip when *d_done != 0!)
__global__ void k_dfly_cat2_dev(const float* __restrict__ Hf_base, const int32_t* __restrict__ d_slot_j,
                                int sample_from_anchor, const int32_t* __restrict__ d_done,
                                const float* __restrict__ wa, const float* __restrict__ b, const float* __restrict__ wb,
                                __half* __restrict__ out, float eps) {
    if (d_done && *d_done != 0) return;
    const int j = *d_slot_j;
    const int h_idx = sample_from_anchor ? (j - 1) : j;
    const float* a = Hf_base + (size_t)h_idx * HID;
    __shared__ float sh[32];
    float sa = 0.f, sb = 0.f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sh);
    sb = block_sum(sb, sh);
    const float ia = rsqrtf(sa / HID + eps), ib = rsqrtf(sb / HID + eps);
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        out[i] = __float2half(a[i] * ia * wa[i]);
        out[HID + i] = __float2half(b[i] * ib * wb[i]);
    }
}

__global__ void k_dfly21_conf_lc_dev(const float* __restrict__ Hf_base, const int32_t* __restrict__ d_slot_j,
                                     int sample_from_anchor, const int32_t* __restrict__ d_done,
                                     const float* __restrict__ lc, const float* __restrict__ cw, const float* __restrict__ cb,
                                     __half* __restrict__ lc_h, float* __restrict__ conf, int lc_rank,
                                     const float* __restrict__ d_slot_scale, bool conf_with_lc) {
    if (d_done && *d_done != 0) return;
    const int j = *d_slot_j;
    const int h_idx = sample_from_anchor ? (j - 1) : j;
    const float* Hf_j = Hf_base + (size_t)h_idx * HID;
    const float slot_scale = d_slot_scale[min(max(0, j - 1), DFLY_KMAX - 1)];
    __shared__ float sh[32];
    float dot = 0.f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) dot += Hf_j[i] * cw[i];
    for (int i = threadIdx.x; i < lc_rank; i += blockDim.x) {
        const float v = lc[i] * slot_scale;
        lc_h[i] = __float2half(v);
        if (conf_with_lc) dot += v * cw[HID + i];
    }
    dot = block_sum(dot, sh);
    if (threadIdx.x == 0) *conf = 1.0f / (1.0f + expf(-(dot + cb[0])));
}

__global__ void k_dfly21_gather_base_dev(const float* __restrict__ base_logits_all, int V,
                                         const int32_t* __restrict__ d_cand_all, int N,
                                         const int32_t* __restrict__ d_slot_j, const int32_t* __restrict__ d_done,
                                         float* __restrict__ score) {
    if (d_done && *d_done != 0) return;
    const int j = *d_slot_j;
    const int32_t* cand = d_cand_all + (size_t)(j - 1) * N;
    const float* base_logits_j = base_logits_all + (size_t)(j - 1) * V;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        score[i] = base_logits_j[cand[i]];
    }
}
#endif

// DFly2.1 full-vocab combine: dst[v] = base[v] + scale * delta[v]
__global__ void k_dfly21_add_scaled(float* __restrict__ dst, const float* __restrict__ base,
                                    const float* __restrict__ delta, float scale, int V) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        dst[i] = base[i] + scale * delta[i];
    }
}

// H[row] += rms(o[row]) * w   (blockDim 256)
__global__ void k_dfly_rms_resid(const float* __restrict__ o, const float* __restrict__ w, float* __restrict__ H, float eps) {
    __shared__ float sh[32];
    const float* x = o + (size_t)blockIdx.x * HID;
    float ss = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / HID + eps);
    float* h = H + (size_t)blockIdx.x * HID;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) h[i] += x[i] * inv * w[i];
}

// h = Hf + D ; hc_h = half(h) ; conf = sigmoid(dot(cw, h) + cb)    (one block of 256)
__global__ void k_dfly_corr(const float* __restrict__ Hf, const float* __restrict__ D, const float* __restrict__ cw, const float* __restrict__ cb, __half* __restrict__ hc_h,
                            float* __restrict__ conf) {
    __shared__ float sh[32];
    float dot = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = Hf[i] + D[i];
        hc_h[i] = __float2half(v);
        dot += v * cw[i];
    }
    dot = block_sum(dot, sh);
    if (threadIdx.x == 0) *conf = 1.0f / (1.0f + expf(-(dot + cb[0])));
}

__global__ void k_dfly_h2f(const __half* __restrict__ in, float* __restrict__ out, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = __half2float(in[i]);
}

// per-slot key lists: slot j sees the context list (n entries, ckeys[0..n)) followed by its own slots a..a+j
__global__ void k_dfly_lists(const int32_t* __restrict__ ckeys, const int32_t* __restrict__ cnk, int a, int32_t* __restrict__ dlist, int32_t* __restrict__ dnk, int lstride) {
    const int j = blockIdx.x;
    const int n = cnk[0];
    int32_t* l = dlist + (size_t)j * lstride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) l[i] = ckeys[i];
    for (int i = threadIdx.x; i <= j; i += blockDim.x) l[n + i] = a + i;
    if (threadIdx.x == 0) dnk[j] = n + j + 1;
}
__global__ void k_dfly_lists_d(const int32_t* __restrict__ ckeys_base, const int32_t* __restrict__ cnk_base, int index_topk, const int* __restrict__ a_dev, const int* __restrict__ row_dev,
                               int32_t* __restrict__ dlist, int32_t* __restrict__ dnk, int lstride) {
    const int j = blockIdx.x;
    const int a = *a_dev;
    const int row = *row_dev;
    const int n = cnk_base[row];
    const int32_t* ck = ckeys_base + (size_t)row * index_topk;
    int32_t* l = dlist + (size_t)j * lstride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) l[i] = ck[i];
    for (int i = threadIdx.x; i <= j; i += blockDim.x) l[n + i] = a + i;
    if (threadIdx.x == 0) dnk[j] = n + j + 1;
}

// argmax of each logits row [n][V] -> out[n]
__global__ void k_argmax_rows(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* lg = logits + (size_t)blockIdx.x * V;
    float bv = -3.0e38f;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (lg[i] > bv) { bv = lg[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor(bv, o);
        int oi = __shfl_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int i2 = si[0];
        for (int q = 1; q < (int)(blockDim.x >> 5); ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        out[blockIdx.x] = (b2 == -3.0e38f && V > 0 && !isfinite(lg[0])) ? -1 : i2;
    }
}

// ---- reduced-vocabulary chain: candidate ids = the top-N of the base logits lm_head(final_norm(H)[j]); the chain scores only those rows with the corrected hidden state.
__device__ __forceinline__ uint32_t dfly_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
// top-N ids of one logits row (block of 1024): 4-pass MSB-first 8-bit radix select (8x faster than 33-round binary search), then emit all > thr followed by == thr up to N
__global__ void __launch_bounds__(1024) k_dfly_topn(const float* __restrict__ logits, int V, int N, int32_t* __restrict__ cand) {
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s;
    __shared__ int cnt;
    __shared__ uint32_t thr_s;
    const float* lg = logits + (size_t)blockIdx.x * V;
    int32_t* out = cand + (size_t)blockIdx.x * N;
    if (threadIdx.x == 0) { prefix_s = 0; need_s = N; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < V; i += 1024) {
            const uint32_t k = dfly_f2key(lg[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | ((uint32_t)d << shift);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;
    for (int i = threadIdx.x; i < V; i += 1024) {
        if (dfly_f2key(lg[i]) > thr) {
            const int s = atomicAdd(&cnt, 1);
            if (s < N) out[s] = i;
        }
    }
    __syncthreads();
    if (cnt < N) {
        for (int i = threadIdx.x; i < V; i += 1024) {
            if (dfly_f2key(lg[i]) == thr) {
                const int s = atomicAdd(&cnt, 1);
                if (s < N) out[s] = i;
            }
        }
    }
}

// score[k] = lm_head row cand[k] . h   (lm_head S8_K [V][3072], row = 12 super-blocks of 262 B); 8 waves per block share h[3072] in LDS (6 KB) + packed fdot2
__global__ void __launch_bounds__(256) k_dfly_cand_score(const uint8_t* __restrict__ W, const int32_t* __restrict__ cand, const __half* __restrict__ h, float* __restrict__ score, int N) {
    __shared__ __align__(16) uint4 sh[384];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint4* h4 = reinterpret_cast<const uint4*>(h);
    for (int i = tid; i < 384; i += 256) sh[i] = h4[i];
    __syncthreads();
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const uint8_t* row = W + (size_t)cand[k] * 12 * 262;
    const uint32_t mag = h2_splat(1152.0f);
    float acc = 0.f;
#pragma unroll 4
    for (int sb = 0; sb < 12; ++sb) {
        const uint8_t* blk = row + sb * 262;
        uint16_t dbits;
        memcpy(&dbits, blk, 2);
        const float eff = __half2float(__ushort_as_half(dbits)) * ((float)blk[2 + (lane >> 3)] * (1.0f / 255.0f));
        uint32_t d0, d1;
        memcpy(&d0, blk + 6 + 8 * lane, 4);
        memcpy(&d1, blk + 6 + 8 * lane + 4, 4);
        const uint32_t q0 = ((d0) & 0xFFu) ^ 0x80u, q1 = ((d0 >> 8) & 0xFFu) ^ 0x80u;
        const uint32_t q2 = ((d0 >> 16) & 0xFFu) ^ 0x80u, q3 = ((d0 >> 24) & 0xFFu) ^ 0x80u;
        const uint32_t q4 = ((d1) & 0xFFu) ^ 0x80u, q5 = ((d1 >> 8) & 0xFFu) ^ 0x80u;
        const uint32_t q6 = ((d1 >> 16) & 0xFFu) ^ 0x80u, q7 = ((d1 >> 24) & 0xFFu) ^ 0x80u;
        const uint32_t w0 = h2_sub(0x64006400u | q0 | (q1 << 16), mag);
        const uint32_t w1 = h2_sub(0x64006400u | q2 | (q3 << 16), mag);
        const uint32_t w2 = h2_sub(0x64006400u | q4 | (q5 << 16), mag);
        const uint32_t w3 = h2_sub(0x64006400u | q6 | (q7 << 16), mag);
        const uint4 xv = sh[sb * 32 + lane];
        float p = h2_dot_f32(w0, xv.x, 0.f);
        p = h2_dot_f32(w1, xv.y, p);
        p = h2_dot_f32(w2, xv.z, p);
        p = h2_dot_f32(w3, xv.w, p);
        acc += eff * p;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) score[k] = acc;
}
__global__ void __launch_bounds__(1024) k_dfly_cand_argmax(const float* __restrict__ score, const int32_t* __restrict__ cand, int N, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -3.0e38f;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int id = cand[i];
        if (score[i] > bv || (score[i] == bv && id < bi)) { bv = score[i]; bi = id; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor(bv, o);
        int oi = __shfl_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int i2 = si[0];
        for (int q = 1; q < (int)(blockDim.x >> 5); ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        *out = i2;
    }
}

struct DFly2 {
    Runner& r;
    const Cfg& c;
    bool ok = false;
    bool is_v21 = false;
    bool is_mtp = false;
    bool sample_from_anchor = false;
    bool conf_with_lc = true;
    std::unique_ptr<MtpDraft> mtp;
    int mask_id = DFLY_MASK_ID;
    int lc_rank = 128;
    int n_corr = HID;
    int target_kv_layers[5] = {25, 29, 33, 37, 41};
    float slot_scale_h[DFLY_KMAX] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    uint8_t* d_dfly_buf = nullptr;
    std::unordered_map<std::string, TInfo> dfly_T;
    int rv = 0;  // reduced-vocabulary chain: candidates per slot (0 = full lm_head per slot)
    bool isolate = getenv("HY4_DRAFT_ISOLATE") != nullptr;  // debug: the drafter works on private copies of the target cache layers
    int skip = getenv("HY4_DRAFT_SKIP") ? atoi(getenv("HY4_DRAFT_SKIP")) : 0;  // debug bisect: 1 skip the 5 layers, 2 skip the base-logit pass, 4 skip the chain loop
    __half* shadow[5] = {};
    int32_t* d_cand = nullptr;
    float* d_cscore = nullptr;
    hipStream_t st;
    // device buffers
    float *H = nullptr, *Hf = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *F4 = nullptr, *Ec = nullptr, *Dn = nullptr, *G = nullptr, *U = nullptr, *d_conf = nullptr, *hprev_f = nullptr;
    float *d_lc = nullptr, *d_lc_delta = nullptr;
    __half *Hf_h = nullptr, *hn = nullptr, *qr_h = nullptr, *qa_h = nullptr, *ctx_h = nullptr, *o_h = nullptr, *mlp_h = nullptr, *hcin = nullptr, *act = nullptr, *hc_h = nullptr;
    __half *hprev_h = nullptr, *d_lc_h = nullptr;
    int32_t *d_bids = nullptr, *d_chain = nullptr, *dlist = nullptr, *dnk = nullptr;
    int32_t *h_bids = nullptr, *h_chain = nullptr;  // pinned
    float* h_conf = nullptr;
    int32_t* h_cand = nullptr;    // pinned [DFLY_BMAX * 1024] for Tree-8 / probabilistic chain
    float* h_cscore = nullptr;    // pinned [1024]
    int32_t* d_prev_one = nullptr;
    int lstride = 0;
#if !HY4_CUDA
    float* d_slot_scale = nullptr;
    hipv2::sam::Hy4GpuSuffixSam sam;
    hipv2::sam::Hy4DflyDevChain dev_chain;
#endif
    LinMulti lm_attn[5], lm_mlp[5], lm_hc;
    int attn_fuse[5] = {}, mlp_fuse[5] = {};
    // stats
    double t_draft = 0;
    long n_draft = 0;
    long n_chain_evals = 0;
    long n_early_exits = 0;
#if HY4_HAS_GRAPHS
    struct DevDraftArgs { int a; int row; };
    DevDraftArgs *h_dargs = nullptr, *d_dargs = nullptr;
    struct DgKey {
        int K, list_mask, s_causal, rv, kv_is_host, kv_q8, slots_sparse, lin_gemv_max, int8_mma, dp4a, mla_ws_gen, bb_only, is_v21;
        uint64_t kv_gen;
        bool operator==(const DgKey& o) const { return std::memcmp(this, &o, sizeof(DgKey)) == 0; }
    };
    struct DgEntry {
        DgKey key;
        hipGraphExec_t exec = nullptr;
    };
    std::vector<DgEntry> dg_cache;
    hipGraphExec_t dg_eval[DFLY_KMAX + 1] = {};
    int dg_eval_rv = -1;
    uint64_t dg_eval_kv_gen = ~0ull;
#if !HY4_CUDA
    hipGraphExec_t dg_dev_chain = nullptr;
    int dg_dc_K = -1, dg_dc_N = -1, dg_dc_sam = -1;
    uint64_t dg_dc_kv_gen = ~0ull;
    hipGraphExec_t dg_dev_chain_prob = nullptr;
    int dg_dcp_K = -1, dg_dcp_N = -1;
    uint64_t dg_dcp_kv_gen = ~0ull;
#endif
    void dg_clear() {
        for (auto& e : dg_cache) if (e.exec) (void)hipGraphExecDestroy(e.exec);
        dg_cache.clear();
        for (int j = 0; j <= DFLY_KMAX; ++j)
            if (dg_eval[j]) { (void)hipGraphExecDestroy(dg_eval[j]); dg_eval[j] = nullptr; }
        dg_eval_rv = -1;
#if !HY4_CUDA
        if (dg_dev_chain) { (void)hipGraphExecDestroy(dg_dev_chain); dg_dev_chain = nullptr; }
        dg_dc_K = dg_dc_N = dg_dc_sam = -1;
        if (dg_dev_chain_prob) { (void)hipGraphExecDestroy(dg_dev_chain_prob); dg_dev_chain_prob = nullptr; }
        dg_dcp_K = dg_dcp_N = -1;
#endif
    }
#endif
    ~DFly2() {
#if HY4_HAS_GRAPHS
        dg_clear();
#endif
#if !HY4_CUDA
        sam.destroy();
        dev_chain.destroy();
#endif
        if (d_dfly_buf) { (void)hipFree(d_dfly_buf); d_dfly_buf = nullptr; }
    }

    explicit DFly2(Runner& rr) : r(rr), c(rr.c), st(rr.st) {}

    template <class T> T* al(size_t n) { return r.dalloc<T>(n); }
    const float* wf(const std::string& n) const { return (const float*)r.tw(n); }
    const TInfo& dfly_ti(const std::string& n) const {
        auto it = dfly_T.find(n);
        if (it == dfly_T.end()) {
            fprintf(stderr, "[dfly2.1] missing tensor %s\n", n.c_str());
            exit(2);
        }
        return it->second;
    }
    const void* dfly_tw(const std::string& n) const { return d_dfly_buf + dfly_ti(n).off; }
    const float* dfly_wf(const std::string& n) const { return (const float*)dfly_tw(n); }
    const float* dfly_wf_opt(const std::string& n) const {
        auto it = dfly_T.find(n);
        return it == dfly_T.end() ? nullptr : (const float*)(d_dfly_buf + it->second.off);
    }
    void dfly_lin(const std::string& n, const __half* X, float* Y, int M) const {
        const TInfo& t = dfly_ti(n);
#if !HY4_CUDA
        if (M >= 1 && M <= 8) {
            const int N = (int)t.rows(), K = (int)t.cols();
            if (N <= 128 && K >= 2048 && (K & 255) == 0 && Runner::ksplit_gemv_on()) {
                if (t.fmt == FMT_G_BF16 || t.fmt == FMT_G_F16) {
                    if (hipv2::sdot4::linear_ksplit_gguf(st, t.fmt, d_dfly_buf + t.off, N, K, nullptr, X, Y, M)) return;
                } else if (r.d_xq_tmp && Runner::is_sdot4_quant_fmt(t.fmt)) {
                    hipv2::sdot4::quantize_q8_1(st, X, r.d_xq_tmp, K, M);
                    if (hipv2::sdot4::linear_ksplit_gguf(st, t.fmt, d_dfly_buf + t.off, N, K, r.d_xq_tmp, X, Y, M)) return;
                }
            }
            if ((t.fmt == FMT_G_BF16 || t.fmt == FMT_G_F16) && Runner::bf16_lds_gemv_on()) {
                if (hipv2::sdot4::linear_sdot4_gguf(st, t.fmt, d_dfly_buf + t.off, N, K, nullptr, X, Y, M)) return;
            }
        }
#endif
        linear_h(st, t.fmt, d_dfly_buf + t.off, (int)t.rows(), (int)t.cols(), X, Y, M);
    }

    void alloc_scratch() {
        r.dfly_capture_alloc();
        const size_t B = DFLY_BMAX;
        H = al<float>(B * HID);
        Hf = al<float>(B * HID);
        F1 = al<float>(B * 16384);
        F2 = al<float>(B * 16384);
        F3 = al<float>(B * 16384);
        F4 = al<float>(B * 16384);
        Ec = al<float>(HID);
        Dn = al<float>(HID);
        const size_t n_corr_sz = (size_t)std::max(HID, n_corr);
        G = al<float>(n_corr_sz);
        U = al<float>(n_corr_sz);
        d_conf = al<float>(16);
        hprev_f = al<float>(HID);
        d_lc = al<float>(256);
        d_lc_delta = al<float>(c.vocab);
        Hf_h = al<__half>(B * HID);
        hn = al<__half>(B * HID);
        qr_h = al<__half>(B * 1024);
        qa_h = al<__half>(B * 32 * 576);
        ctx_h = al<__half>(B * 32 * 512);
        o_h = al<__half>(B * 8192);
        mlp_h = al<__half>(B * 9216);
        hcin = al<__half>(2 * HID);
        act = al<__half>(n_corr_sz);
        hc_h = al<__half>(HID);
        hprev_h = al<__half>(HID);
        d_lc_h = al<__half>(256);
        d_bids = al<int32_t>(16);
        d_chain = al<int32_t>(16);
        lstride = r.index_topk + 8;
        dlist = al<int32_t>((size_t)B * lstride);
        dnk = al<int32_t>(16);
        d_cand = al<int32_t>((size_t)B * 1024);
        d_cscore = al<float>(1024);
        d_prev_one = al<int32_t>(4);
#if !HY4_CUDA
        d_slot_scale = al<float>(DFLY_KMAX);
        (void)sam.init(r.max_ctx, st);
        (void)dev_chain.init();
#endif
        HCK(hipHostMalloc((void**)&h_bids, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_chain, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_conf, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cand, (size_t)B * 1024 * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cscore, (size_t)1024 * 4, hipHostMallocDefault));
#if HY4_HAS_GRAPHS
        HCK(hipHostMalloc((void**)&h_dargs, sizeof(DevDraftArgs), hipHostMallocDefault));
        d_dargs = al<DevDraftArgs>(1);
#endif
    }

    // Load external Hy4.1 DFly2.1 GGUF (AngelSlim v2 OR compact GSQ-RCO dfly-Q8_0.gguf / dfly-BF16.gguf, schema_version=2, 96 tensors).
    bool init_gguf(const std::string& dfly_gguf_path, std::string& err) {
        GgufDoc doc;
        if (!parse_gguf_file(dfly_gguf_path, doc, err, false)) return false;
        Dfly21HeaderInfo hi;
        if (!parse_dfly21_gguf_meta(doc, hi, err)) return false;
        mask_id = hi.mask_id;
        lc_rank = hi.lc_rank;
        n_corr = hi.n_corr;
        sample_from_anchor = hi.sample_from_anchor;
        conf_with_lc = hi.conf_with_lc;
        for (int d = 0; d < 5; ++d) target_kv_layers[d] = hi.target_kv_layers[d];

        // Compute total device buffer size (upcasting any 1D or [N,1] F16/BF16 norm/gate/scale/conf to F32).
        uint64_t total_dev = 0;
        dfly_T.clear();
        for (const auto& t : doc.tensors) {
            int fmt = gguf_type_to_hy4_fmt(t.gtype);
            if (fmt < 0) {
                err = "unsupported DFly2.1 tensor type " + std::to_string(t.gtype) + " for " + t.name;
                return false;
            }
            const bool is_vec = (t.ndim == 1) || (t.ndim == 2 && t.dims[1] == 1);
            const bool upcast_1d = is_vec && (t.gtype == 1 || t.gtype == 30);
            const uint64_t nbytes = upcast_1d ? (t.dims[0] * 4ull) : t.nbytes;
            total_dev = (total_dev + 255ull) & ~255ull;
            TInfo ti;
            ti.fmt = upcast_1d ? FMT_F32 : fmt;
            ti.off = total_dev;
            ti.bytes = nbytes;
            if (is_vec) {
                ti.shape = {(int64_t)t.dims[0]};
            } else if (t.ndim == 2) {
                ti.shape = {(int64_t)t.dims[1], (int64_t)t.dims[0]};
            } else if (t.ndim == 3) {
                ti.shape = {(int64_t)t.dims[2], (int64_t)t.dims[1], (int64_t)t.dims[0]};
            } else {
                ti.shape = {(int64_t)t.dims[3], (int64_t)t.dims[2], (int64_t)t.dims[1], (int64_t)t.dims[0]};
            }
            dfly_T[canonical_dfly21_name(t.name)] = ti;
            total_dev += nbytes;
        }
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        {
            const size_t min_need = (size_t)total_dev + ((size_t)192 << 20);
            if (fr < min_need) {
                err = "insufficient free VRAM for DFly2.1 (" + std::to_string(fr / 1048576) + " MiB free, need " + std::to_string(min_need / 1048576) + " MiB)";
                return false;
            }
        }
        const double t0 = now_s();
        hipError_t me = hipMalloc((void**)&d_dfly_buf, (size_t)total_dev);
        if (me != hipSuccess) {
            (void)hipGetLastError();
            err = "hipMalloc failed for DFly2.1 (" + std::to_string(total_dev / 1048576) + " MiB)";
            return false;
        }
        FILE* f = fopen(dfly_gguf_path.c_str(), "rb");
        if (!f) {
            (void)hipFree(d_dfly_buf);
            d_dfly_buf = nullptr;
            err = "cannot reopen DFly2.1 GGUF: " + dfly_gguf_path;
            return false;
        }
        std::vector<uint8_t> hbuf;
        for (const auto& t : doc.tensors) {
            const std::string cname = canonical_dfly21_name(t.name);
            const TInfo& ti = dfly_T.at(cname);
            hbuf.resize((size_t)t.nbytes);
#ifdef _WIN32
            _fseeki64(f, (__int64)t.abs_off, SEEK_SET);
#else
            fseeko(f, (off_t)t.abs_off, SEEK_SET);
#endif
            if (t.nbytes > 0 && fread(hbuf.data(), 1, (size_t)t.nbytes, f) != (size_t)t.nbytes) {
                fclose(f);
                (void)hipFree(d_dfly_buf);
                d_dfly_buf = nullptr;
                err = "truncated read of DFly2.1 tensor " + t.name;
                return false;
            }
            const bool is_vec = (t.ndim == 1) || (t.ndim == 2 && t.dims[1] == 1);
            const bool upcast_1d = is_vec && (t.gtype == 1 || t.gtype == 30);
            if (upcast_1d) {
                std::vector<float> f32((size_t)t.dims[0]);
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(hbuf.data());
                for (size_t k = 0; k < f32.size(); ++k) {
                    f32[k] = (t.gtype == 30) ? gcpu::bf16_to_f32(src16[k]) : gcpu::fp16_to_f32(src16[k]);
                }
                if (cname == "dfly_logit_correction_slot_scale.weight") {
                    for (int k = 0; k < DFLY_KMAX && (size_t)k < f32.size(); ++k) slot_scale_h[k] = f32[k];
                }
                HCK(hipMemcpy(d_dfly_buf + ti.off, f32.data(), f32.size() * 4, hipMemcpyHostToDevice));
            } else {
                if (cname == "dfly_logit_correction_slot_scale.weight" && t.gtype == 0) {
                    const float* sf = reinterpret_cast<const float*>(hbuf.data());
                    const size_t ns = (size_t)t.nbytes / 4;
                    for (int k = 0; k < DFLY_KMAX && (size_t)k < ns; ++k) slot_scale_h[k] = sf[k];
                }
                HCK(hipMemcpy(d_dfly_buf + ti.off, hbuf.data(), (size_t)t.nbytes, hipMemcpyHostToDevice));
            }
        }
        fclose(f);
        alloc_scratch();
#if !HY4_CUDA
        if (d_slot_scale) HCK(hipMemcpy(d_slot_scale, slot_scale_h, sizeof(slot_scale_h), hipMemcpyHostToDevice));
#endif
        is_v21 = true;
        ok = true;
        fprintf(stderr, "[dfly2.1] loaded %s (%.1f MiB, %zu tensors, schema=%s, rank=%d, n_corr=%d, mask=%d, fuse012=%d, sfa=%d, conf_lc=%d, slot_scale=[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f]) in %.2f s\n",
                dfly_gguf_path.c_str(), total_dev / 1048576.0, dfly_T.size(),
                hi.compact_v2 ? "v2-compact" : "v2", lc_rank, n_corr, mask_id,
                (int)(dfly_T.count("dfly_fusion_gate1.weight") && dfly_T.count("dfly_fusion_gate2.weight")),
                (int)sample_from_anchor, (int)conf_with_lc,
                slot_scale_h[0], slot_scale_h[1], slot_scale_h[2], slot_scale_h[3], slot_scale_h[4], slot_scale_h[5], slot_scale_h[6],
                now_s() - t0);
        return true;
    }

    bool init(std::string& err, const std::string& dfly_gguf_path = "") {
        if (!dfly_gguf_path.empty()) return init_gguf(dfly_gguf_path, err);
        if (!r.g.man.T.count("model.dfly_layers.0.self_attn.q_a_proj.weight")) {
            err = "no DFly2/DFly2.1 drafter found (pass --draft-model Hy4.1-flash-DFly2.1-Q8_0.gguf)";
            return false;
        }
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        {
            // DFly2 runtime scratch + KV capture lists need ~96 MiB plus safety margin; avoid HCK exit(3) on OOM!
            const size_t min_need = (size_t)192 << 20;
            if (fr < min_need) {
                err = "insufficient free VRAM for DFly2 drafter (" + std::to_string(fr / 1048576) + " MiB free)";
                return false;
            }
        }
        alloc_scratch();
        // build LinMulti tables for legacy .strata drafter layers + hidden_correction
        const std::string pf = "model.dfly_layers.";
        for (int d = 0; d < 5; ++d) {
            const std::string pa = pf + std::to_string(d) + ".self_attn";
            const TInfo& tq = r.ti(pa + ".q_a_proj.weight");
            const TInfo& tk = r.ti(pa + ".kv_a_proj_with_mqa.weight");
            const TInfo& tg = r.ti(pa + ".linear_gate.weight");
            if (tq.fmt != FMT_Q8ROW && !is_gguf_fmt(tq.fmt) && tq.fmt == tk.fmt && tq.cols() == HID && tk.cols() == HID) {
                if (tg.fmt == tq.fmt && tg.cols() == HID) {
                    const void* W[3] = {r.tw(pa + ".q_a_proj.weight"), r.tw(pa + ".kv_a_proj_with_mqa.weight"), r.tw(pa + ".linear_gate.weight")};
                    float* Y[3] = {F1, F3, F4};
                    int N[3] = {(int)tq.rows(), (int)tk.rows(), (int)tg.rows()};
                    lm_attn[d] = linear_multi_build(tq.fmt, HID, 3, W, Y, N);
                    attn_fuse[d] = 3;
                } else {
                    const void* W[2] = {r.tw(pa + ".q_a_proj.weight"), r.tw(pa + ".kv_a_proj_with_mqa.weight")};
                    float* Y[2] = {F1, F3};
                    int N[2] = {(int)tq.rows(), (int)tk.rows()};
                    lm_attn[d] = linear_multi_build(tq.fmt, HID, 2, W, Y, N);
                    attn_fuse[d] = 2;
                }
            }
            const std::string pm = pf + std::to_string(d) + ".mlp";
            const TInfo& t0 = r.ti(pm + ".gate_proj.weight");
            const TInfo& t1 = r.ti(pm + ".up_proj.weight");
            if (t0.fmt != FMT_Q8ROW && !is_gguf_fmt(t0.fmt) && t0.fmt == t1.fmt && t0.cols() == HID && t1.cols() == HID) {
                const void* W[2] = {r.tw(pm + ".gate_proj.weight"), r.tw(pm + ".up_proj.weight")};
                float* Y[2] = {F1, F2};
                int N[2] = {(int)t0.rows(), (int)t1.rows()};
                lm_mlp[d] = linear_multi_build(t0.fmt, HID, 2, W, Y, N);
                mlp_fuse[d] = 2;
            }
        }
        {
            const TInfo& tg = r.ti(pf + "hidden_correction.gate_proj.weight");
            const TInfo& tu = r.ti(pf + "hidden_correction.up_proj.weight");
            if (tg.fmt != FMT_Q8ROW && !is_gguf_fmt(tg.fmt) && tg.fmt == tu.fmt && tg.cols() == 2 * HID && tu.cols() == 2 * HID) {
                const void* W[2] = {r.tw(pf + "hidden_correction.gate_proj.weight"), r.tw(pf + "hidden_correction.up_proj.weight")};
                float* Y[2] = {G, U};
                int N[2] = {(int)tg.rows(), (int)tu.rows()};
                lm_hc = linear_multi_build(tg.fmt, 2 * HID, 2, W, Y, N);
            }
        }
        is_v21 = false;
        is_mtp = false;
        ok = true;
        return true;
    }

    bool init_mtp(const std::string& shard1_path, std::string& err) {
        mtp.reset(new MtpDraft(r));
        if (!mtp->init(shard1_path, err)) {
            mtp.reset();
            return false;
        }
        is_mtp = true;
        is_v21 = false;
        ok = true;
        return true;
    }

    const char* drafter_name() const {
        if (!ok) return "none";
        if (is_v21) return "dfly2.1";
        if (is_mtp) return "mtp";
        return "dfly2";
    }

    void sam_reset_and_ingest(const int32_t* h_toks, int n) {
#if !HY4_CUDA
        if (sam.d_ring && h_toks && n > 0) {
            sam.reset(st);
            sam.ingest_host(h_toks, n, st);
        }
#else
        (void)h_toks; (void)n;
#endif
    }
    void sam_ingest_host(const int32_t* h_toks, int n) {
#if !HY4_CUDA
        if (sam.d_ring && h_toks && n > 0) sam.ingest_host(h_toks, n, st);
#else
        (void)h_toks; (void)n;
#endif
    }

    // keep h_final row `row` of the last r.head() (fp16 [n][3072]) as the drafter's h_{a-1}
    void snap_h(int row) {
        if (is_mtp && mtp) {
            mtp->snap_h(r.hfin + (size_t)row * HID);
            return;
        }
        HCK(hipMemcpyAsync(hprev_h, r.hfin + (size_t)row * HID, HID * sizeof(__half), hipMemcpyDeviceToDevice, st));
    }

    // can the block at anchor position a be drafted (a context list is needed for every layer above index_topk)
    bool can_draft(int a, int K) const {
        if (!ok || K < 1 || K > DFLY_KMAX) return false;
        if (is_mtp && mtp) return mtp->can_draft(a);
        if (!r.kv_ensure(a + K + 2)) return false;
        if (a + K + 1 > r.slots_sparse) return false;
        if (r.cap_p0 < 0) return false;
        const int row = a - 1 - r.cap_p0;
        if (row < 0 || row >= r.cap_rows) return false;
        return true;
    }

    // Shared backbone emitter for both DFly2.1 GGUF (fuse012 + blk.{0..4}.*) and legacy DFly2.0 .strata.
    void emit_backbone(int a, int row, int K, int N, bool graph_mode) {
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        const int V = c.vocab;
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B);
        hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
        if (is_v21) {
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, dfly_wf("dfly_fusion_enorm.weight"),
                               (const float*)hprev_f, dfly_wf("dfly_fusion_hnorm.weight"), hcin, c.rms_eps);
            dfly_lin("dfly_fusion_eh.weight", hcin, F1, 1);
            hipLaunchKernelGGL(k_dfly_fuse012, dim3(1), dim3(256), 0, st, H, dfly_wf("dfly_fusion_gate.weight"),
                               dfly_wf_opt("dfly_fusion_gate1.weight"), dfly_wf_opt("dfly_fusion_gate2.weight"), (const float*)F1, B);
        } else {
            const std::string pf = "model.dfly_layers.";
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"),
                               (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
            r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
            hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
        }
        const int n_layers_run = (!graph_mode && (skip & 1)) ? 0 : 5;
        for (int d = 0; d < n_layers_run; ++d) {
            const int L = target_kv_layers[d];
            const bool use_list = r.cap_list[d];
            __half* dcache = r.kcache[L];
            if (!graph_mode && isolate) {
                const size_t by = mla_cache_bytes(r.slots_sparse, r.kv_q8);
                if (!shadow[d]) HCK(hipMalloc((void**)&shadow[d], by));
                HCK(hipMemcpyAsync(shadow[d], r.kcache[L], by, hipMemcpyDeviceToDevice, st));
                dcache = shadow[d];
            }
            if (is_v21) {
                const std::string p = "blk." + std::to_string(d) + ".";
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, dfly_wf(p + "attn_norm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                dfly_lin(p + "attn_q_a.weight", hn, F1, B);
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, dfly_wf(p + "attn_q_a_norm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
                dfly_lin(p + "attn_q_b.weight", qr_h, F2, B);
                dfly_lin(p + "attn_kv_a_mqa.weight", hn, F3, B);
#if HY4_HAS_GRAPHS
                if (graph_mode) {
                    mla_write_kv_d(st, F3, dfly_wf(p + "attn_kv_a_norm.weight"), dcache, r.slots_sparse, B, &d_dargs->a, 0, (float)c.theta_sparse, c.rms_eps, nullptr, r.kv_q8);
                } else
#endif
                {
                    mla_write_kv(st, F3, dfly_wf(p + "attn_kv_a_norm.weight"), dcache, r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps, TreePos{}, r.kv_q8);
                }
                const TInfo& tkb = dfly_ti(p + "attn_k_b.weight");
                const int* a_dev_ptr = nullptr;
#if HY4_HAS_GRAPHS
                if (graph_mode) a_dev_ptr = &d_dargs->a;
#endif
                gq::mla_prep_q_dec_gguf(st, tkb.fmt, dfly_tw(p + "attn_k_b.weight"), F2, qa_h, B, 32, a, (float)c.theta_sparse, 0, nullptr, a_dev_ptr);
                dfly_lin(p + "attn_gate.weight", hn, F4, B);
                MlaAttnArgs ma;
                ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse; ma.kv_q8 = r.kv_q8;
#if HY4_HAS_GRAPHS
                if (graph_mode) ma.p0_dev = &d_dargs->a;
#endif
                if (use_list) {
#if HY4_HAS_GRAPHS
                    if (graph_mode)
                        hipLaunchKernelGGL(k_dfly_lists_d, dim3(B), dim3(256), 0, st, (const int32_t*)r.dkeys[d], (const int32_t*)r.dnkc[d], r.index_topk, &d_dargs->a, &d_dargs->row, dlist, dnk, lstride);
                    else
#endif
                        hipLaunchKernelGGL(k_dfly_lists, dim3(B), dim3(256), 0, st, (const int32_t*)(r.dkeys[d] + (size_t)row * r.index_topk), (const int32_t*)(r.dnkc[d] + row), a, dlist, dnk, lstride);
                    ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
                } else {
                    ma.mode = MLA_CAUSAL;
                }
                if (!graph_mode) r.ensure_mla_ws(mla_workspace_bytes_dispatch(ma));
                mla_attend_dispatch(st, qa_h, dcache, dfly_wf(p + "attn_sinks.weight"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
                const TInfo& tvb = dfly_ti(p + "attn_v_b.weight");
                gq::mla_vup_dec_gguf(st, tvb.fmt, dfly_tw(p + "attn_v_b.weight"), ctx_h, F4, o_h, B, 32);
                dfly_lin(p + "attn_output.weight", o_h, F1, B);
                hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, dfly_wf(p + "post_attention_norm.weight"), H, c.rms_eps);
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, dfly_wf(p + "ffn_norm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                dfly_lin(p + "ffn_gate.weight", hn, F1, B);
                dfly_lin(p + "ffn_up.weight", hn, F2, B);
                const size_t n9 = (size_t)B * 9216;
                hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
                dfly_lin(p + "ffn_down.weight", mlp_h, F3, B);
                hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
            } else {
                const std::string pf = "model.dfly_layers.";
                const std::string pa = pf + std::to_string(d) + ".self_attn";
                const std::string pm = pf + std::to_string(d) + ".mlp";
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                const int daf = ((graph_mode ? r.lm_ok_m(B) : !(skip & 32)) && lm_attn[d].d_jobs) ? attn_fuse[d] : 0;
                if (daf > 0) linear_h_multi(st, lm_attn[d], hn, B);
                else if (graph_mode || !(skip & 32)) r.lin(pa + ".q_a_proj.weight", hn, F1, B);
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
                if (graph_mode || !(skip & 32)) r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
                if (daf == 0 && (graph_mode || !(skip & 32))) r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
#if HY4_HAS_GRAPHS
                if (graph_mode) {
                    mla_write_kv_d(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, &d_dargs->a, 0, (float)c.theta_sparse, c.rms_eps, nullptr, r.kv_q8);
                } else
#endif
                if (!(skip & 8)) {
                    mla_write_kv(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps, TreePos{}, r.kv_q8);
                }
                const int kvfmt = r.ti(pa + ".kv_b_proj.weight").fmt;
#if HY4_HAS_GRAPHS
                if (graph_mode) {
                    mla_prep_q_dec_d(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), F2, qa_h, B, 32, &d_dargs->a, (float)c.theta_sparse);
                } else
#endif
                if (!(skip & 8)) {
                    mla_prep_q_dec(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), F2, qa_h, B, 32, a, (float)c.theta_sparse);
                }
                if (daf < 3 && (graph_mode || !(skip & 32))) r.lin(pa + ".linear_gate.weight", hn, F4, B);
                MlaAttnArgs ma;
                ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse; ma.kv_q8 = r.kv_q8;
#if HY4_HAS_GRAPHS
                if (graph_mode) ma.p0_dev = &d_dargs->a;
#endif
                if (use_list) {
#if HY4_HAS_GRAPHS
                    if (graph_mode)
                        hipLaunchKernelGGL(k_dfly_lists_d, dim3(B), dim3(256), 0, st, (const int32_t*)r.dkeys[d], (const int32_t*)r.dnkc[d], r.index_topk, &d_dargs->a, &d_dargs->row, dlist, dnk, lstride);
                    else
#endif
                        hipLaunchKernelGGL(k_dfly_lists, dim3(B), dim3(256), 0, st, (const int32_t*)(r.dkeys[d] + (size_t)row * r.index_topk), (const int32_t*)(r.dnkc[d] + row), a, dlist, dnk, lstride);
                    ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
                } else {
                    ma.mode = MLA_CAUSAL;
                }
                if (!graph_mode && !(skip & 64)) r.ensure_mla_ws(mla_workspace_bytes_dispatch(ma));
                if (graph_mode || !(skip & 8)) mla_attend_dispatch(st, qa_h, dcache, wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
                if (graph_mode || !(skip & 8)) mla_vup_dec(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), ctx_h, F4, o_h, B, 32);
                if (graph_mode || !(skip & 32)) r.lin(pa + ".o_proj.weight", o_h, F1, B);
                hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                if (graph_mode || !(skip & 16)) {
                    if ((graph_mode ? r.lm_ok_m(B) : true) && mlp_fuse[d] == 2 && lm_mlp[d].d_jobs) {
                        linear_h_multi(st, lm_mlp[d], hn, B);
                    } else {
                        r.lin(pm + ".gate_proj.weight", hn, F1, B);
                        r.lin(pm + ".up_proj.weight", hn, F2, B);
                    }
                }
                const size_t n9 = (size_t)B * 9216;
                hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
                if (graph_mode || !(skip & 16)) r.lin(pm + ".down_proj.weight", mlp_h, F3, B);
                hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
            }
        }
        hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H,
                           is_v21 ? dfly_wf("output_norm.weight") : wf("model.dfly_layers.final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
        if (is_v21) {
            // DFly2.1 (sample_from_anchor=true) predicts draft 1..K from Hf[0..K-1]; legacy DFly2.0 uses Hf[1..K].
            const __half* hf_base = Hf_h + (sample_from_anchor ? 0 : HID);
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hf_base, r.logits, K);
            if (N > 0) hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
        } else if (N > 0 && (graph_mode || !(skip & 2))) {
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K);
            hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
        }
    }

    // Shared per-slot correction emitter for both DFly2.1 (rank-128 logit_correction) and DFly2.0 (hidden_correction).
    // When N > 0: fills d_cscore[0..N-1]; when N == 0: fills d_lc_delta[0..V-1] (v2.1) or r.logits[0..V-1] (v2.0).
    // If out_tok_dev != nullptr: writes argmax token id into *out_tok_dev.
    void emit_slot(int j, const int32_t* prev_dev, int N, float* conf_dst, int32_t* out_tok_dev) {
        const int V = c.vocab;
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), prev_dev, Ec, 1);
        if (is_v21) {
            const int h_idx = sample_from_anchor ? (j - 1) : j;
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)h_idx * HID),
                               dfly_wf("dfly_logit_correction_hnorm.weight"), (const float*)Ec,
                               dfly_wf("dfly_logit_correction_enorm.weight"), hcin, c.rms_eps);
            dfly_lin("dfly_logit_correction_gate.weight", hcin, G, 1);
            dfly_lin("dfly_logit_correction_up.weight", hcin, U, 1);
            hipLaunchKernelGGL(k_swiglu_h, dim3((n_corr + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)n_corr);
            dfly_lin("dfly_logit_correction_down.weight", act, d_lc, 1);
            const float sc = slot_scale_h[std::min(std::max(0, j - 1), DFLY_KMAX - 1)];
            hipLaunchKernelGGL(k_dfly21_conf_lc, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)h_idx * HID), (const float*)d_lc,
                               dfly_wf("dfly_confidence.weight"), dfly_wf("dfly_confidence.bias"), d_lc_h, conf_dst, lc_rank, sc, conf_with_lc);
            const TInfo& lco = dfly_ti("dfly_logit_correction_out.weight");
            if (N > 0) {
                const int32_t* cptr = d_cand + (size_t)(j - 1) * N;
                hipLaunchKernelGGL(k_dfly21_gather_base, dim3((N + 255) / 256), dim3(256), 0, st,
                                   (const float*)(r.logits + (size_t)(j - 1) * V), cptr, d_cscore, N);
                gq::dfly_cand_score_gguf(st, lco.fmt, dfly_tw("dfly_logit_correction_out.weight"), lc_rank, cptr, d_lc_h, d_cscore, N, 1.0f, true);
                if (out_tok_dev)
                    hipLaunchKernelGGL(k_dfly_cand_argmax, dim3(1), dim3(1024), 0, st, (const float*)d_cscore, cptr, N, out_tok_dev);
            } else {
                dfly_lin("dfly_logit_correction_out.weight", d_lc_h, d_lc_delta, 1);
                hipLaunchKernelGGL(k_dfly21_add_scaled, dim3((V + 255) / 256), dim3(256), 0, st,
                                   d_lc_delta, (const float*)(r.logits + (size_t)(j - 1) * V), (const float*)d_lc_delta, 1.0f, V);
                if (out_tok_dev)
                    hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, (const float*)d_lc_delta, V, out_tok_dev);
            }
        } else {
            const std::string pf = "model.dfly_layers.";
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), wf(pf + "hidden_correction.hidden_norm.weight"), (const float*)Ec,
                               wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
            if (r.lm_ok_m(1) && lm_hc.d_jobs) {
                linear_h_multi(st, lm_hc, hcin, 1);
            } else {
                r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
                r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
            }
            hipLaunchKernelGGL(k_swiglu_h, dim3((HID + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)HID);
            r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
            hipLaunchKernelGGL(k_dfly_corr, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), (const float*)Dn, wf(pf + "confidence_head.proj.weight"),
                               wf(pf + "confidence_head.proj.bias"), hc_h, conf_dst);
            if (N > 0) {
                const int32_t* cptr = d_cand + (size_t)(j - 1) * N;
                if (is_gguf_fmt(lm.fmt))
                    gq::dfly_cand_score_gguf(st, lm.fmt, lmw, HID, cptr, hc_h, d_cscore, N, 1.0f, false);
                else
                    hipLaunchKernelGGL(k_dfly_cand_score, dim3((N + 7) / 8), dim3(256), 0, st, (const uint8_t*)lmw, cptr, (const __half*)hc_h, d_cscore, N);
                if (out_tok_dev)
                    hipLaunchKernelGGL(k_dfly_cand_argmax, dim3(1), dim3(1024), 0, st, (const float*)d_cscore, cptr, N, out_tok_dev);
            } else {
                linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1);
                if (out_tok_dev)
                    hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, (const float*)r.logits, V, out_tok_dev);
            }
        }
    }

#if !HY4_CUDA
    // Zero-sync device-slot correction emitter for DFly2.1 + Hy4DflyDevChain (reads slot j and done flag directly on GPU!).
    void emit_slot_dev(int N) {
        const int V = c.vocab;
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const int32_t* prev_dev = dev_chain.dev_prev_tok_ptr();
        const int32_t* slot_dev = &dev_chain.d_state->cur_slot;
        const int32_t* done_dev = &dev_chain.d_state->done;
        float* conf_dst = dev_chain.dev_conf_ptr();
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), prev_dev, Ec, 1);
        hipLaunchKernelGGL(k_dfly_cat2_dev, dim3(1), dim3(256), 0, st, (const float*)Hf, slot_dev, sample_from_anchor ? 1 : 0, done_dev,
                           dfly_wf("dfly_logit_correction_hnorm.weight"), (const float*)Ec,
                           dfly_wf("dfly_logit_correction_enorm.weight"), hcin, c.rms_eps);
        dfly_lin("dfly_logit_correction_gate.weight", hcin, G, 1);
        dfly_lin("dfly_logit_correction_up.weight", hcin, U, 1);
        hipLaunchKernelGGL(k_swiglu_h, dim3((n_corr + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)n_corr);
        dfly_lin("dfly_logit_correction_down.weight", act, d_lc, 1);
        hipLaunchKernelGGL(k_dfly21_conf_lc_dev, dim3(1), dim3(256), 0, st, (const float*)Hf, slot_dev, sample_from_anchor ? 1 : 0, done_dev,
                           (const float*)d_lc, dfly_wf("dfly_confidence.weight"), dfly_wf("dfly_confidence.bias"),
                           d_lc_h, conf_dst, lc_rank, (const float*)d_slot_scale, conf_with_lc);
        const TInfo& lco = dfly_ti("dfly_logit_correction_out.weight");
        hipLaunchKernelGGL(k_dfly21_gather_base_dev, dim3((N + 255) / 256), dim3(256), 0, st,
                           (const float*)r.logits, V, (const int32_t*)d_cand, N, slot_dev, done_dev, d_cscore);
        gq::dfly_cand_score_gguf_dev(st, lco.fmt, dfly_tw("dfly_logit_correction_out.weight"), lc_rank,
                                     d_cand, slot_dev, done_dev, d_lc_h, d_cscore, N, 1.0f, true);
    }
#endif

    // Draft K tokens. y[1..K] and conf[1..K] (host) after a stream sync. Returns false when the target state does not allow it.
    bool draft(int a, int xa, int K, int* y, float* conf) {
        if (!can_draft(a, K)) return false;
        const double t0 = now_s();
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        const int row = a - 1 - r.cap_p0;
        h_bids[0] = xa;
        for (int i = 1; i < B; ++i) h_bids[i] = mask_id;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
        HCK(hipMemcpyAsync(d_chain, h_bids, 4, hipMemcpyHostToDevice, st));
        const int N = std::min(rv, 1024);
#if HY4_HAS_GRAPHS
        if (r.cuda_graph_on && !isolate && skip == 0 && !r.prof && !r.prof2 && !r.dump) {
            int lmask = 0;
            for (int d = 0; d < 5; ++d) if (r.cap_list[d]) lmask |= (1 << d);
            MlaAttnArgs ma_c;
            ma_c.M = B; ma_c.NH = 32; ma_c.p0 = a; ma_c.mode = MLA_CAUSAL; ma_c.cache_slots = r.slots_sparse; ma_c.kv_q8 = r.kv_q8;
            const int s_causal = (lmask == 31) ? 0 : mla_choose_splits_dispatch(ma_c);
            MlaAttnArgs ma_l = ma_c;
            ma_l.mode = MLA_LIST; ma_l.kmax = lstride;
            const size_t need_ws = std::max({mla_workspace_bytes(B, 32, std::max(lstride, a + B)),
                                             mla_workspace_bytes_dispatch(ma_c),
                                             mla_workspace_bytes_dispatch(ma_l)});
            r.ensure_mla_ws(need_ws);
#if HY4_CUDA && HY4_MMA
            if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)B * 16384, skd::lin_int8_mma() >= 2);
#endif
            DgKey key{};
            key.K = K; key.list_mask = lmask; key.s_causal = s_causal; key.rv = N;
            key.kv_is_host = (r.kv_is_host || (r.kv_resident_on && !r.kv_using_res)) ? 1 : 0;
            key.kv_q8 = r.kv_q8 ? 1 : 0;
            key.slots_sparse = r.slots_sparse;
            key.lin_gemv_max = skd::lin_gemv_max_m();
#if HY4_CUDA && HY4_MMA
            key.int8_mma = skd::lin_int8_mma();
            key.dp4a = skd::lin_dp4a();
#elif HY4_MMA
            key.int8_mma = skd::int8_wmma_mode();
#endif
            key.mla_ws_gen = r.mla_ws_gen;
            key.bb_only = 0;
            key.is_v21 = is_v21 ? (sample_from_anchor ? 2 : 1) : 0;
            key.kv_gen = r.kv_gen;
            if (!dg_cache.empty() && dg_cache.front().key.kv_gen != r.kv_gen) dg_clear();
            hipGraphExec_t exec = nullptr;
            for (auto& e : dg_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                if (dg_cache.size() >= 12) {
                    if (dg_cache.front().exec) (void)hipGraphExecDestroy(dg_cache.front().exec);
                    dg_cache.erase(dg_cache.begin());
                }
                hipGraph_t gr = nullptr;
                HCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                emit_backbone(a, row, K, N, true);
                for (int j = 1; j <= K; ++j) emit_slot(j, d_chain + (j - 1), N, d_conf + j, d_chain + j);
                HCK(hipStreamEndCapture(st, &gr));
                HCK(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                HCK(hipGraphDestroy(gr));
                dg_cache.push_back({key, exec});
            }
            h_dargs->a = a;
            h_dargs->row = row;
            HCK(hipMemcpyAsync(d_dargs, h_dargs, sizeof(DevDraftArgs), hipMemcpyHostToDevice, st));
            r.cg_launch(exec, st);
            HCK(hipMemcpyAsync(h_chain, d_chain, (K + 1) * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, (K + 1) * 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
            for (int j = 1; j <= K; ++j) { y[j] = h_chain[j]; conf[j] = h_conf[j]; }
            t_draft += now_s() - t0;
            ++n_draft;
            return true;
        }
#endif
        {
            std::unique_ptr<Runner::PS> pl(new Runner::PS(&r, "dfly_layers"));
            emit_backbone(a, row, K, N, false);
        }
        {
            Runner::PS pc(&r, "dfly_chain");
            for (int j = 1; j <= ((skip & 4) ? 0 : K); ++j) emit_slot(j, d_chain + (j - 1), N, d_conf + j, d_chain + j);
        }
        HCK(hipMemcpyAsync(h_chain, d_chain, (K + 1) * 4, hipMemcpyDeviceToHost, st));
        HCK(hipMemcpyAsync(h_conf, d_conf, (K + 1) * 4, hipMemcpyDeviceToHost, st));
        HCK(hipStreamSynchronize(st));
        for (int j = 1; j <= K; ++j) {
            y[j] = h_chain[j];
            conf[j] = h_conf[j];
        }
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }

    // Run the 5 DFly2/DFly2.1 layers once for [xa, MASK x K] + batched base-logits top-N candidates (when N > 0).
    bool run_block_backbone(int a, int xa, int K, int& N_out, bool copy_cand_to_host = true) {
        if (!can_draft(a, K)) return false;
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        const int row = a - 1 - r.cap_p0;
        const int N = std::min(rv, 1024);
        N_out = N;
        h_bids[0] = xa;
        for (int i = 1; i < B; ++i) h_bids[i] = mask_id;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
#if HY4_HAS_GRAPHS
        if (r.cuda_graph_on && !isolate && skip == 0 && !r.prof && !r.prof2 && !r.dump) {
            int lmask = 0;
            for (int d = 0; d < 5; ++d) if (r.cap_list[d]) lmask |= (1 << d);
            MlaAttnArgs ma_c;
            ma_c.M = B; ma_c.NH = 32; ma_c.p0 = a; ma_c.mode = MLA_CAUSAL; ma_c.cache_slots = r.slots_sparse; ma_c.kv_q8 = r.kv_q8;
            const int s_causal = (lmask == 31) ? 0 : mla_choose_splits_dispatch(ma_c);
            MlaAttnArgs ma_l = ma_c;
            ma_l.mode = MLA_LIST; ma_l.kmax = lstride;
            const size_t need_ws = std::max({mla_workspace_bytes(B, 32, std::max(lstride, a + B)),
                                             mla_workspace_bytes_dispatch(ma_c),
                                             mla_workspace_bytes_dispatch(ma_l)});
            r.ensure_mla_ws(need_ws);
#if HY4_CUDA && HY4_MMA
            if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)B * 16384, skd::lin_int8_mma() >= 2);
#endif
            DgKey key{};
            key.K = K; key.list_mask = lmask; key.s_causal = s_causal; key.rv = N;
            key.kv_is_host = (r.kv_is_host || (r.kv_resident_on && !r.kv_using_res)) ? 1 : 0;
            key.kv_q8 = r.kv_q8 ? 1 : 0;
            key.slots_sparse = r.slots_sparse;
            key.lin_gemv_max = skd::lin_gemv_max_m();
#if HY4_CUDA && HY4_MMA
            key.int8_mma = skd::lin_int8_mma();
            key.dp4a = skd::lin_dp4a();
#elif HY4_MMA
            key.int8_mma = skd::int8_wmma_mode();
#endif
            key.mla_ws_gen = r.mla_ws_gen;
            key.bb_only = 1;
            key.is_v21 = is_v21 ? (sample_from_anchor ? 2 : 1) : 0;
            key.kv_gen = r.kv_gen;
            if (!dg_cache.empty() && dg_cache.front().key.kv_gen != r.kv_gen) dg_clear();
            hipGraphExec_t exec = nullptr;
            for (auto& e : dg_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                if (dg_cache.size() >= 16) {
                    if (dg_cache.front().exec) (void)hipGraphExecDestroy(dg_cache.front().exec);
                    dg_cache.erase(dg_cache.begin());
                }
                hipGraph_t gr = nullptr;
                HCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                emit_backbone(a, row, K, N, true);
                HCK(hipStreamEndCapture(st, &gr));
                HCK(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
                HCK(hipGraphDestroy(gr));
                dg_cache.push_back({key, exec});
            }
            h_dargs->a = a;
            h_dargs->row = row;
            HCK(hipMemcpyAsync(d_dargs, h_dargs, sizeof(DevDraftArgs), hipMemcpyHostToDevice, st));
            r.cg_launch(exec, st);
            if (N > 0 && copy_cand_to_host) HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
            return true;
        }
#endif
        {
            std::unique_ptr<Runner::PS> pl(new Runner::PS(&r, "dfly_layers"));
            emit_backbone(a, row, K, N, false);
        }
        if (N > 0 && copy_cand_to_host && !(skip & 2)) HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
        return true;
    }

    // Evaluate ONE correction + candidate/full logit slot j (1..K) given previous token prev_tok.
    // Returns confidence; fills cand scores in h_cscore[0..N-1] (if N > 0) or full logits in full_lg (if N == 0).
    float eval_slot_host(int j, int32_t prev_tok, int N, std::vector<float>& full_lg) {
        h_chain[0] = prev_tok;
        HCK(hipMemcpyAsync(d_prev_one, h_chain, 4, hipMemcpyHostToDevice, st));
#if HY4_HAS_GRAPHS
        if (N > 0 && j >= 1 && j <= DFLY_KMAX && r.cuda_graph_on && !r.prof && !r.prof2 && !r.dump) {
            if (dg_eval_rv != N || dg_eval_kv_gen != r.kv_gen) {
                for (int k = 0; k <= DFLY_KMAX; ++k)
                    if (dg_eval[k]) { (void)hipGraphExecDestroy(dg_eval[k]); dg_eval[k] = nullptr; }
                dg_eval_rv = N;
                dg_eval_kv_gen = r.kv_gen;
            }
            if (!dg_eval[j]) {
                hipGraph_t gr = nullptr;
                HCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                emit_slot(j, d_prev_one, N, d_conf, nullptr);
                HCK(hipStreamEndCapture(st, &gr));
                HCK(hipGraphInstantiate(&dg_eval[j], gr, nullptr, nullptr, 0));
                HCK(hipGraphDestroy(gr));
            }
            r.cg_launch(dg_eval[j], st);
            HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
            ++n_chain_evals;
            return h_conf[0];
        }
#endif
        emit_slot(j, d_prev_one, N, d_conf, nullptr);
        if (N > 0) {
            HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        } else {
            full_lg.resize((size_t)c.vocab);
            HCK(hipMemcpyAsync(full_lg.data(), is_v21 ? d_lc_delta : r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        }
        ++n_chain_evals;
        return h_conf[0];
    }

    // Tree-8 + Early-Exit + Probabilistic-aware drafter.
    // Produces a connected topological tree of M <= K + 1 <= 8 nodes rooted at node 0 (xa).
    // - Greedy mode (samp == nullptr || (samp->greedy() && !samp->penalties())):
    //   Uses confidence_head + top-256 lm_head margins to branch top-2 at uncertain slot(s), ordered by decreasing expected reach probability.
    // - Probabilistic mode:
    //   Computes exact sparse draft distributions q_c for each child (without-replacement top-2 branching when enable_tree) for lossless SpecInfer rejection sampling.
    // - Early-exit: stops unrolling hidden_correction + lm_head once the best frontier reach probability drops below early_cut.
    bool draft_tree(int a, int xa, int K, TreeSpec& tree, float* node_conf, float* node_reach, const SampleOpts* samp, const std::vector<int32_t>* tok_hist, std::mt19937_64* rng,
                    std::vector<SparseDist>* node_qdist, float early_cut, bool enable_tree, const std::function<double(float)>& pcal_fn) {
        const double t0 = now_s();
        const bool prob_mode = samp != nullptr && (!samp->greedy() || samp->penalties());
        if (is_mtp && mtp) {
            if (!mtp->can_draft(a)) return false;
            const int steps = std::min(K, 3);
            tree = TreeSpec{};
            tree.M = 1;
            tree.tok[0] = xa;
            tree.parent[0] = -1;
            tree.depth[0] = 0;
            node_conf[0] = 1.0f;
            node_reach[0] = 1.0f;
            if (node_qdist) { node_qdist->clear(); node_qdist->resize(1); }
            int32_t cur_tok = xa;
            float reach = 1.0f;
            std::vector<float> lg_host((size_t)c.vocab);
            std::vector<int32_t> hcur;
            if (prob_mode && tok_hist) hcur = *tok_hist;
            for (int j = 1; j <= steps; ++j) {
                if (!mtp->step_one(a - 1 + (j - 1), cur_tok)) break;
                int32_t y_tok = 0;
                float cf = 0.72f;
                SparseDist qdist;
                if (!prob_mode) {
                    hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, (const float*)r.logits, c.vocab, r.d_argmax);
                    HCK(hipMemcpyAsync(mtp->h_arg, r.d_argmax, 4, hipMemcpyDeviceToHost, st));
                    HCK(hipStreamSynchronize(st));
                    y_tok = mtp->h_arg[0];
                } else {
                    HCK(hipMemcpyAsync(lg_host.data(), r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
                    HCK(hipStreamSynchronize(st));
                    static const std::vector<int32_t> empty_h;
                    compute_dist_full(lg_host.data(), c.vocab, *samp, tok_hist ? hcur : empty_h, qdist);
                    if (qdist.empty()) break;
                    y_tok = sample_from_dist(qdist, *rng);
                    cf = (float)std::clamp(dist_prob_of(qdist, y_tok), 0.15, 0.95);
                    if (tok_hist) hcur.push_back(y_tok);
                }
                const float p_acc = (float)std::clamp(pcal_fn(cf), 0.05, 0.95);
                reach *= p_acc;
                const int idx = tree.M++;
                tree.tok[idx] = y_tok;
                tree.parent[idx] = (int8_t)(idx - 1);
                tree.depth[idx] = (uint8_t)j;
                node_conf[idx] = cf;
                node_reach[idx] = reach;
                if (node_qdist) node_qdist->push_back(std::move(qdist));
                ++n_chain_evals;
                cur_tok = y_tok;
                if (early_cut > 0.f && reach < early_cut) { ++n_early_exits; break; }
            }
            tree.build_anc();
            t_draft += now_s() - t0;
            ++n_draft;
            return true;
        }
        int N = 0;
#if !HY4_CUDA
        static const bool dev_chain_env = !getenv("HY4_HIP_V2_DEV_CHAIN") || atoi(getenv("HY4_HIP_V2_DEV_CHAIN")) != 0;
        int prob_npen = 0;
        int32_t prob_pen_ids[128] = {};
        int32_t prob_pen_cnt[128] = {};
        bool prob_dev_ok = false;
        if (prob_mode && dev_chain_env && is_v21 && rv > 0 && rv <= 256 && dev_chain.d_state != nullptr && dev_chain.d_args != nullptr && dev_chain.h_args != nullptr && d_slot_scale != nullptr && !r.prof && !r.prof2 && !r.dump && skip == 0 && rng != nullptr) {
            if (!samp->penalties() || !tok_hist) {
                prob_npen = 0;
                prob_dev_ok = true;
            } else {
                prob_npen = build_penalty_table(*samp, *tok_hist, 128, prob_pen_ids, prob_pen_cnt);
                prob_dev_ok = (prob_npen >= 0);
            }
        }
        const bool use_dev_chain = dev_chain_env && !prob_mode && is_v21 && rv > 0 && dev_chain.d_state != nullptr && d_slot_scale != nullptr && !r.prof && !r.prof2 && !r.dump && skip == 0;
        const bool use_dev_chain_any = use_dev_chain || prob_dev_ok;
        if (!run_block_backbone(a, xa, K, N, !use_dev_chain_any)) return false;
        if (prob_dev_ok && N > 0 && N <= 256) {
            Runner::PS pc(&r, "dfly_dev_chain_prob");
            const int max_nodes = std::min(K + 1, DFLY_BMAX);
            hipv2::sam::DevPcalTable ptab{};
            static constexpr float kMid[6] = {0.1f, 0.3f, 0.5f, 0.7f, 0.85f, 0.95f};
            for (int b = 0; b < 6; ++b) ptab.pcal[b] = (float)std::clamp(pcal_fn(kMid[b]), 0.02, 0.995);
            auto& ha = *dev_chain.h_args;
            ha.xa = xa;
            ha.pcal = ptab;
            ha.early_cut = early_cut;
            ha.enable_tree = enable_tree ? 1 : 0;
            ha.prob_mode = 1;
            ha.temperature = samp->temperature;
            ha.top_p = samp->top_p;
            ha.top_k = samp->top_k;
            ha.min_p = samp->min_p;
            ha.rep = samp->rep;
            ha.freq = samp->freq;
            ha.pres = samp->pres;
            ha.rng_seed = (*rng)();
            ha.n_pen = prob_npen;
            for (int i = 0; i < prob_npen; ++i) { ha.pen_ids[i] = prob_pen_ids[i]; ha.pen_cnt[i] = prob_pen_cnt[i]; }
            HCK(hipMemcpyAsync(dev_chain.d_args, dev_chain.h_args, sizeof(hipv2::sam::DevChainArgs), hipMemcpyHostToDevice, st));
#if HY4_HAS_GRAPHS
            if (r.cuda_graph_on && !r.prof && !r.prof2 && !r.dump) {
                if (!dg_dev_chain_prob || dg_dcp_K != K || dg_dcp_N != N || dg_dcp_kv_gen != r.kv_gen) {
                    if (dg_dev_chain_prob) { (void)hipGraphExecDestroy(dg_dev_chain_prob); dg_dev_chain_prob = nullptr; }
                    hipGraph_t gr = nullptr;
                    HCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                    dev_chain.begin_tree_d(st);
                    for (int step = 0; step < K; ++step) {
                        emit_slot_dev(N);
                        dev_chain.step_tree_prob_d(st, d_cand, d_cscore, N, K, max_nodes);
                    }
                    dev_chain.finalize_tree(st, nullptr, 999, max_nodes);
                    HCK(hipStreamEndCapture(st, &gr));
                    HCK(hipGraphInstantiate(&dg_dev_chain_prob, gr, nullptr, nullptr, 0));
                    HCK(hipGraphDestroy(gr));
                    dg_dcp_K = K; dg_dcp_N = N; dg_dcp_kv_gen = r.kv_gen;
                }
                hipv2::hip_v2_stats().dfly_dev_chain_steps.fetch_add((uint64_t)K, std::memory_order_relaxed);
                r.cg_launch(dg_dev_chain_prob, st);
            } else
#endif
            {
                dev_chain.begin_tree_d(st);
                for (int step = 0; step < K; ++step) {
                    emit_slot_dev(N);
                    dev_chain.step_tree_prob_d(st, d_cand, d_cscore, N, K, max_nodes);
                }
                dev_chain.finalize_tree(st, nullptr, 999, max_nodes);
            }
            hipv2::hip_v2_stats().dfly_prob_dev_chain.fetch_add(1, std::memory_order_relaxed);
            if (!dev_chain.fetch_host_prob(st)) return false;
            const auto& hs = *dev_chain.h_state;
            tree = TreeSpec{};
            tree.M = std::max(1, std::min(hs.M, max_nodes));
            if (node_qdist) { node_qdist->clear(); node_qdist->resize((size_t)tree.M); }
            for (int i = 0; i < tree.M; ++i) {
                tree.tok[i] = hs.tok[i];
                tree.parent[i] = hs.parent[i];
                tree.depth[i] = hs.depth[i];
                node_conf[i] = hs.node_conf[i];
                node_reach[i] = hs.node_reach[i];
                for (int dd = 0; dd < 8; ++dd) tree.anc[i][dd] = hs.anc[i][dd];
                if (node_qdist && i > 0) {
                    const int qn = std::max(0, std::min(hs.qdist_n[i], 64));
                    auto& qd = (*node_qdist)[(size_t)i];
                    qd.reserve((size_t)qn);
                    for (int qi = 0; qi < qn; ++qi) qd.push_back({hs.qdist_id[i][qi], (double)hs.qdist_p[i][qi]});
                }
            }
            n_chain_evals += K;
            t_draft += now_s() - t0;
            ++n_draft;
            return true;
        }
        if (use_dev_chain && N > 0) {
            Runner::PS pc(&r, "dfly_dev_chain");
            const int max_nodes = std::min(K + 1, DFLY_BMAX);
            hipv2::sam::DevPcalTable ptab{};
            static constexpr float kMid[6] = {0.1f, 0.3f, 0.5f, 0.7f, 0.85f, 0.95f};
            for (int b = 0; b < 6; ++b) ptab.pcal[b] = (float)std::clamp(pcal_fn(kMid[b]), 0.02, 0.995);
            const bool sam_on = (sam.d_ring != nullptr && sam.d_res != nullptr);
#if HY4_HAS_GRAPHS
            if (r.cuda_graph_on && dev_chain.d_args && dev_chain.h_args && !r.prof && !r.prof2 && !r.dump) {
                if (!dg_dev_chain || dg_dc_K != K || dg_dc_N != N || dg_dc_sam != (int)sam_on || dg_dc_kv_gen != r.kv_gen) {
                    if (dg_dev_chain) { (void)hipGraphExecDestroy(dg_dev_chain); dg_dev_chain = nullptr; }
                    hipGraph_t gr = nullptr;
                    HCK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
                    if (sam_on) sam.query_root_dev(4, K, sam.d_res, st);
                    dev_chain.begin_tree_d(st);
                    for (int step = 0; step < K; ++step) {
                        emit_slot_dev(N);
                        dev_chain.step_tree_d(st, d_cand, d_cscore, N, K, max_nodes);
                    }
                    dev_chain.finalize_tree(st, sam_on ? sam.d_res : nullptr, 4, max_nodes);
                    HCK(hipStreamEndCapture(st, &gr));
                    HCK(hipGraphInstantiate(&dg_dev_chain, gr, nullptr, nullptr, 0));
                    HCK(hipGraphDestroy(gr));
                    dg_dc_K = K; dg_dc_N = N; dg_dc_sam = (int)sam_on; dg_dc_kv_gen = r.kv_gen;
                }
                dev_chain.h_args->xa = xa;
                dev_chain.h_args->pcal = ptab;
                dev_chain.h_args->early_cut = early_cut;
                dev_chain.h_args->enable_tree = enable_tree ? 1 : 0;
                HCK(hipMemcpyAsync(dev_chain.d_args, dev_chain.h_args, sizeof(hipv2::sam::DevChainArgs), hipMemcpyHostToDevice, st));
                if (sam_on) hipv2::hip_v2_stats().suffix_sam_queries.fetch_add(1, std::memory_order_relaxed);
                hipv2::hip_v2_stats().dfly_dev_chain_steps.fetch_add((uint64_t)K, std::memory_order_relaxed);
                r.cg_launch(dg_dev_chain, st);
            } else
#endif
            {
                if (sam_on) sam.query_root_dev(4, K, sam.d_res, st);
                dev_chain.begin_tree(st, xa);
                for (int step = 0; step < K; ++step) {
                    emit_slot_dev(N);
                    dev_chain.step_tree(st, d_cand, d_cscore, N, K, max_nodes, ptab, early_cut, enable_tree);
                }
                dev_chain.finalize_tree(st, sam_on ? sam.d_res : nullptr, 4, max_nodes);
            }
            if (!dev_chain.fetch_host(st)) return false;
            const auto& hs = *dev_chain.h_state;
            tree = TreeSpec{};
            tree.M = std::max(1, std::min(hs.M, max_nodes));
            for (int i = 0; i < tree.M; ++i) {
                tree.tok[i] = hs.tok[i];
                tree.parent[i] = hs.parent[i];
                tree.depth[i] = hs.depth[i];
                node_conf[i] = hs.node_conf[i];
                node_reach[i] = hs.node_reach[i];
                for (int dd = 0; dd < 8; ++dd) tree.anc[i][dd] = hs.anc[i][dd];
            }
            n_chain_evals += K;
            t_draft += now_s() - t0;
            ++n_draft;
            return true;
        }
#else
        if (!run_block_backbone(a, xa, K, N)) return false;
#endif
        Runner::PS pc(&r, "dfly_chain");
        tree = TreeSpec{};
        tree.M = 1;
        tree.tok[0] = xa;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        node_conf[0] = 1.0f;
        node_reach[0] = 1.0f;
        if (node_qdist) {
            node_qdist->clear();
            node_qdist->resize(1);
        }
        struct Cand {
            int parent;
            int depth;
            int32_t tok;
            float conf;
            float reach;
            SparseDist qdist;
        };
        std::vector<Cand> frontier;
        std::vector<float> full_lg;
        std::vector<int32_t> branch_hist;
        auto expand = [&](int u) {
            const int d_next = (int)tree.depth[u] + 1;
            if (d_next > K) return;
            const float cf = eval_slot_host(d_next, tree.tok[u], N, full_lg);
            const double p_acc = std::clamp(pcal_fn(cf), 0.02, 0.995);
            const float r_u = node_reach[u];
            if (!prob_mode) {
                // Find top-1 and top-2 tokens + logit gap -> softmax share
                int32_t id1 = 0, id2 = -1;
                float s1 = -3e38f, s2 = -3e38f;
                if (N > 0) {
                    const int32_t* cids = h_cand + (size_t)(d_next - 1) * N;
                    for (int i = 0; i < N; ++i) {
                        const float sc = h_cscore[i];
                        const int32_t id = cids[i];
                        if (sc > s1 || (sc == s1 && id < id1)) { s2 = s1; id2 = id1; s1 = sc; id1 = id; }
                        else if (id != id1 && (sc > s2 || (sc == s2 && id < id2))) { s2 = sc; id2 = id; }
                    }
                } else {
                    for (int i = 0; i < c.vocab; ++i) {
                        const float sc = full_lg[i];
                        if (sc > s1) { s2 = s1; id2 = id1; s1 = sc; id1 = i; }
                        else if (sc > s2) { s2 = sc; id2 = i; }
                    }
                }
                const float r1 = (float)(r_u * p_acc);
                frontier.push_back({u, d_next, id1, cf, r1, {}});
                if (enable_tree && id2 >= 0 && id2 != id1) {
                    const double gap = std::max(0.0, (double)(s1 - s2));
                    const double ratio2 = std::exp(-gap);  // q2 / q1
                    const double p2 = std::min(1.0 - p_acc, p_acc * ratio2 * 0.85);
                    if (p2 > 0.05) {
                        frontier.push_back({u, d_next, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}});
                    }
                }
            } else {
                // Probabilistic mode: build branch history if penalties are active
                const std::vector<int32_t>* hptr = tok_hist;
                if (samp->penalties() && tok_hist) {
                    branch_hist = *tok_hist;
                    int chain_nodes[8], nc = 0;
                    for (int cur = u; cur > 0; cur = tree.parent[cur]) chain_nodes[nc++] = cur;
                    for (int k = nc - 1; k >= 0; --k) branch_hist.push_back(tree.tok[chain_nodes[k]]);
                    hptr = &branch_hist;
                }
                static const std::vector<int32_t> empty_h;
                SparseDist q1;
                if (N > 0) compute_dist_cand(h_cand + (size_t)(d_next - 1) * N, h_cscore, N, *samp, hptr ? *hptr : empty_h, q1);
                else compute_dist_full(full_lg.data(), c.vocab, *samp, hptr ? *hptr : empty_h, q1);
                if (q1.empty()) return;
                const int32_t y1 = sample_from_dist(q1, *rng);
                const float r1 = (float)(r_u * p_acc);
                frontier.push_back({u, d_next, y1, cf, r1, q1});
                if (enable_tree && q1.size() >= 2) {
                    // Second sibling drawn without replacement from q1 \ {y1} (SpecInfer exact tree residual)
                    SparseDist q2;
                    double z2 = 0.0;
                    for (const auto& kv : q1)
                        if (kv.first != y1) z2 += kv.second;
                    if (z2 > 0.08) {
                        q2.reserve(q1.size() - 1);
                        for (const auto& kv : q1)
                            if (kv.first != y1) q2.push_back({kv.first, kv.second / z2});
                        const int32_t y2 = sample_from_dist(q2, *rng);
                        const double p2 = std::min(1.0 - p_acc, z2 * 0.75);
                        if (p2 > 0.05) {
                            frontier.push_back({u, d_next, y2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), std::move(q2)});
                        }
                    }
                }
            }
        };

        // Expand root 0 first
        expand(0);
        const int max_nodes = std::min(K + 1, DFLY_BMAX);
        while (tree.M < max_nodes && !frontier.empty()) {
            // Pick frontier node with maximum reach probability (preserves topological order since reach[child] <= reach[parent])
            int best_i = 0;
            for (int i = 1; i < (int)frontier.size(); ++i)
                if (frontier[i].reach > frontier[best_i].reach) best_i = i;
            if (early_cut > 0.f && tree.M > 1 && frontier[best_i].reach < early_cut) {
                ++n_early_exits;
                break;
            }
            Cand chosen = std::move(frontier[best_i]);
            frontier.erase(frontier.begin() + best_i);
            const int idx = tree.M++;
            tree.tok[idx] = chosen.tok;
            tree.parent[idx] = (int8_t)chosen.parent;
            tree.depth[idx] = (uint8_t)chosen.depth;
            node_conf[idx] = chosen.conf;
            node_reach[idx] = chosen.reach;
            if (node_qdist) node_qdist->push_back(std::move(chosen.qdist));
            // Expand newly added node only if we still have room in the tree and its children could beat early_cut
            if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) {
                expand(idx);
            }
        }
        tree.build_anc();
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }
};

}  // namespace hy4
