// sy_dfly2.h - the DFly2 drafter of Hy4-Flash on Intel Arc (SYCL):
//   * Quantized S_K kv_b_proj directly (0 persistent fp16 wkd/wvd -> saves 73 MB VRAM + 3x less bandwidth)
//   * Multi-GEMV projection fusion (q_a+kv_a+linear_gate, MLP gate+up, hidden_correction gate+up) via SG16 k_gemv_multi
//   * 4-pass 8-bit radix top-N candidate selection (8x fewer passes than 33-round binary search)
//   * SLM-cached SG16 candidate scorer (6 KiB SLM shared across 16 waves/WG)
//   * Full 5-layer backbone + top-N captured in ONE SYCL command_graph (~160 launches -> 1 replay!)
//   * Tree-8 + Early-Exit + Probabilistic-aware (SpecInfer lossless rejection sampling) drafter
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sy_dfly_v3_turbo.hpp"
#include "sy_graph.h"

namespace hy4s {

struct SampleOpts {
    float temperature = 0.f;  // 0 = greedy
    float top_p = 1.f;
    int top_k = 0;            // I13: 0 = disabled (full vocab); > 0 = exact top-k with NO hard 64 truncation!
    float min_p = 0.f;
    float rep = 1.f, freq = 0.f, pres = 0.f;
    int last_n = 64;
    uint64_t seed = 0;
    bool greedy() const { return temperature <= 0.f; }
    bool penalties() const { return rep != 1.f || freq != 0.f || pres != 0.f; }
};

using SparseDist = std::vector<std::pair<int32_t, double>>;

// I17: Full-vocab NaN/Inf scan (checks every single logit in [0, V), zero stride gaps!).
inline bool finite_logits_full(const float* lg, int V) noexcept {
    if (!lg || V <= 0) return false;
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(lg[i])) return false;
    }
    return true;
}

// I13: Exact normalized probability distribution from a full logits row [V] under SampleOpts + history penalties.
// Lifts the legacy 64-token hard truncation cleanly: supports top_k=0 (full vocab), arbitrary top_k (e.g. 100..V),
// exact temperature softmax, min_p, top_p, and renormalization! Shared by BOTH plain & SpecInfer sampled decoding!
inline void compute_dist_full(const float* lg_in, int V, const SampleOpts& s, const std::vector<int32_t>& hist, SparseDist& out) {
    out.clear();
    if (!lg_in || V <= 0) return;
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

    if (s.greedy()) {
        float best_v = -3.0e38f;
        int best_i = 0;
        for (int i = 0; i < V; ++i) {
            const float v = adj(i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
        out.push_back({best_i, 1.0});
        return;
    }

    const int eff_k = (s.top_k > 0 && s.top_k < V) ? s.top_k : V;
    const double inv_t = 1.0 / (double)s.temperature;
    std::vector<std::pair<float, int32_t>> cand;

    if (eff_k < V) {
        cand.resize((size_t)V);
        for (int i = 0; i < V; ++i) cand[i] = {adj(i), (int32_t)i};
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        std::nth_element(cand.begin(), cand.begin() + eff_k, cand.end(), cmp);
        cand.resize((size_t)eff_k);
        std::sort(cand.begin(), cand.end(), cmp);
    } else {
        // Full-vocab exact path (top_k == 0 or top_k >= V):
        // Pass 1: find exact max logit mx & exact softmax partition sum across ALL V tokens!
        float mx_f = -3.0e38f;
        for (int i = 0; i < V; ++i) {
            const float v = adj(i);
            if (v > mx_f) mx_f = v;
        }
        const double mx = (double)mx_f;
        const bool need_sort = (s.top_p < 1.f);
        const double min_p_cut = (s.min_p > 0.f) ? (mx + (double)s.temperature * std::log((double)s.min_p)) : -1e30;
        // Fast exact no-sort path when min_p == 0 and top_p >= 1.0!
        if (!need_sort && s.min_p <= 0.f) {
            std::vector<double> probs((size_t)V);
            double sum = 0.0;
            for (int i = 0; i < V; ++i) {
                const double w = std::exp(((double)adj(i) - mx) * inv_t);
                probs[i] = w;
                sum += w;
            }
            const double inv_sum = sum > 0.0 ? (1.0 / sum) : 0.0;
            // Prune only exact-zero / sub-1e-15 numerical dust so SparseDist stays fast while 100% exact!
            out.reserve(std::min(V, 4096));
            double z = 0.0;
            for (int i = 0; i < V; ++i) {
                const double p = probs[i] * inv_sum;
                if (p > 1e-15) {
                    out.push_back({(int32_t)i, p});
                    z += p;
                }
            }
            if (out.empty()) { out.push_back({0, 1.0}); return; }
            if (z > 0.0) for (auto& kv : out) kv.second /= z;
            return;
        }
        // min_p and/or top_p active on full vocab: compute exact partition sum over ALL V tokens,
        // prune tokens strictly below min_p (or < 1e-12 relative weight when top_p < 1), then sort survivors!
        double sum_all = 0.0;
        const double keep_cut = (s.min_p > 0.f) ? min_p_cut : (mx + (double)s.temperature * std::log(1e-12));
        cand.reserve(std::min(V, 4096));
        for (int i = 0; i < V; ++i) {
            const float v = adj(i);
            sum_all += std::exp(((double)v - mx) * inv_t);
            if ((double)v >= keep_cut) cand.push_back({v, (int32_t)i});
        }
        if (cand.empty()) {
            // Fallback: include argmax
            for (int i = 0; i < V; ++i) {
                if (adj(i) == mx_f) { cand.push_back({mx_f, (int32_t)i}); break; }
            }
        }
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        std::sort(cand.begin(), cand.end(), cmp);
        const int n = (int)cand.size();
        std::vector<double> p((size_t)n);
        const double inv_sum = sum_all > 0.0 ? (1.0 / sum_all) : 0.0;
        for (int i = 0; i < n; ++i) p[i] = std::exp(((double)cand[i].first - mx) * inv_t) * inv_sum;
        int keep = n;
        if (s.min_p > 0.f) {
            const double thr = (double)s.min_p * p[0];
            keep = 1;
            while (keep < n && p[keep] >= thr) ++keep;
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
        for (int i = 0; i < keep; ++i) out.push_back({cand[i].second, z > 0.0 ? (p[i] / z) : (1.0 / keep)});
        return;
    }

    const int ntop = (int)cand.size();
    if (ntop == 0) return;
    std::vector<double> p((size_t)ntop);
    const double mx = (double)cand[0].first;
    double sum = 0.0;
    for (int i = 0; i < ntop; ++i) {
        p[i] = std::exp(((double)cand[i].first - mx) * inv_t);
        sum += p[i];
    }
    const double inv_sum = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (int i = 0; i < ntop; ++i) p[i] *= inv_sum;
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
    for (int i = 0; i < keep; ++i) out.push_back({cand[i].second, z > 0.0 ? (p[i] / z) : (1.0 / keep)});
}

// I13: Normalized draft distribution over a reduced candidate subset (ids[0..N-1], scores[0..N-1]) with NO hard 64 cap!
inline void compute_dist_cand(const int32_t* ids, const float* scores, int N, const SampleOpts& s, const std::vector<int32_t>& hist, SparseDist& out) {
    out.clear();
    if (N <= 0) return;
    std::unordered_map<int32_t, int> count;
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
    }
    const int K = (s.top_k > 0) ? std::min(s.top_k, N) : N;
    std::vector<std::pair<float, int32_t>> cand((size_t)N);
    for (int i = 0; i < N; ++i) {
        float x = scores[i];
        const int32_t id = ids[i];
        if (!count.empty()) {
            auto it = count.find(id);
            if (it != count.end()) {
                if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
                x -= (float)it->second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
            }
        }
        cand[i] = {x, id};
    }
    auto cmp = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    if (K < N) std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), cmp);
    else std::sort(cand.begin(), cand.end(), cmp);
    if (s.greedy()) {
        out.push_back({cand[0].second, 1.0});
        return;
    }
    std::vector<double> p((size_t)K);
    const double mx = (double)cand[0].first;
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp(((double)cand[i].first - mx) / (double)s.temperature);
        sum += p[i];
    }
    const double inv_sum = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (int i = 0; i < K; ++i) p[i] *= inv_sum;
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
    out.reserve((size_t)keep);
    for (int i = 0; i < keep; ++i) out.push_back({cand[i].second, z > 0.0 ? (p[i] / z) : (1.0 / keep)});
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

constexpr int DFLY_MASK_ID = 120009;
constexpr int DFLY_KMAX = 7;
constexpr int DFLY_BMAX = DFLY_KMAX + 1;
constexpr int DFLY_LAYERS[5] = {25, 29, 33, 37, 41};

// ---- kernels
inline void embed_rows_f32(const uint8_t* W, const int32_t* ids, float* out, int T) {
    Q().parallel_for(NR(T, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int t = (int)it.get_group(0);
        const uint8_t* row = W + (size_t)ids[t] * 12 * 262;
        for (int d = (int)it.get_local_id(0); d < HID; d += 256) {
            const uint8_t* blk = row + (d >> 8) * 262;
            const float D = h2f_bits(ld16(blk));
            const float eff = D * ((float)blk[2 + ((d & 255) >> 6)] / 255.0f);
            out[(size_t)t * HID + d] = (float)(int8_t)blk[6 + (d & 255)] * eff;
        }
    });
}
inline void dfly_cat2(const float* a, const float* wa, const float* b, const float* wb, half* out, float eps) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sh = lmem<float, 32>(it);
        const int tid = (int)it.get_local_id(0);
        float sa = 0, sb = 0;
        for (int i = tid; i < HID; i += 256) {
            sa += a[i] * a[i];
            sb += b[i] * b[i];
        }
        sa = wg_sum(it, sa, sh);
        sb = wg_sum(it, sb, sh);
        const float ia = sycl::rsqrt(sa / HID + eps), ib = sycl::rsqrt(sb / HID + eps);
        for (int i = tid; i < HID; i += 256) {
            out[i] = (half)(a[i] * ia * wa[i]);
            out[HID + i] = (half)(b[i] * ib * wb[i]);
        }
    });
}
inline void dfly_fuse(float* h0, const float* gate, const float* f) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) {
        for (int i = (int)it.get_local_id(0); i < HID; i += 256) h0[i] += gate[i] * f[i];
    });
}
// DFly2.1 fuse012: adds gate * f to H[0], gate1 * f to H[1] (if B > 1), gate2 * f to H[2] (if B > 2).
inline void dfly_fuse012(float* H, const float* g0, const float* g1, const float* g2, const float* f, int B) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) {
        for (int i = (int)it.get_local_id(0); i < HID; i += 256) {
            const float fv = f[i];
            H[i] += g0[i] * fv;
            if (B > 1 && g1) H[HID + i] += g1[i] * fv;
            if (B > 2 && g2) H[2 * HID + i] += g2[i] * fv;
        }
    });
}
// Gather top-N base logits for slots s = 0..K-1 so DFly2.1 only adds rank-128 logit_correction per slot!
inline void dfly_gather_base_scores(const float* logits, const int32_t* cand, float* base_scores, int V, int N, int K) {
    Q().parallel_for(NR(K, 256), [=](sycl::nd_item<1> it) {
        const int s = (int)it.get_group(0);
        const float* lg = logits + (size_t)s * V;
        const int32_t* cd = cand + (size_t)s * N;
        float* dst = base_scores + (size_t)s * N;
        for (int k = (int)it.get_local_id(0); k < N; k += 256) {
            const int id = cd[k];
            dst[k] = (id >= 0 && id < V) ? lg[id] : -3.0e38f;
        }
    });
}
// DFly2.1 confidence head with logit_correction:
//   conf = sigmoid(dot(Hf_j[3072], cw[0..3071]) + dot(slot_scale[slot_idx] * lc[rank], cw[3072..3072+rank-1]) + cb[0])
// Also converts unscaled lc_f -> lc_h for full-vocab fallback (rv == 0, where dfly_lc_add_full applies slot_scale).
inline void dfly_lc_conf(const float* Hf_j, const float* lc_f, const float* slot_scale, int slot_idx,
                         const float* cw, const float* cb, half* lc_h, float* conf,
                         int rank, bool conf_with_lc) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sh = lmem<float, 32>(it);
        const int tid = (int)it.get_local_id(0);
        float dot = 0.0f;
        for (int i = tid; i < HID; i += 256) dot += Hf_j[i] * cw[i];
        if (tid < rank) {
            const float lv = lc_f[tid];
            if (lc_h) lc_h[tid] = (half)lv;
            if (conf_with_lc) {
                const float sc = slot_scale ? slot_scale[slot_idx] : 1.0f;
                dot += (lv * sc) * cw[HID + tid];
            }
        }
        dot = wg_sum(it, dot, sh);
        if (tid == 0) *conf = 1.0f / (1.0f + sycl::exp(-(dot + cb[0])));
    });
}
// DFly2.1 rank-128 candidate scorer: out_sc[k] = base_sc[k] + slot_scale[slot_idx] * dot(out_proj[cand[k], 0..127], lc_f[0..127])
// Supports Q8_0 (4 blocks of 32 = 136 B/row), BF16 (256 B/row), F16, F32. 8 SG32 waves/WG = 8 candidates/WG!
inline void dfly_lc_cand_score(int out_fmt, const void* out_w_v, const int32_t* cand,
                               const float* base_sc, const float* lc_f, const float* slot_scale,
                               int slot_idx, float* out_sc, int N, int rank) {
    const uint8_t* W = static_cast<const uint8_t*>(out_w_v);
    const size_t rb = gguf_row_bytes(out_fmt, rank);
    const int nwg = (N + 7) / 8;
    Q().submit([&](sycl::handler& ch) {
        sycl::local_accessor<float, 1> sLC(256, ch);
        ch.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int tid = (int)it.get_local_id(0);
            if (tid < rank) sLC[tid] = lc_f[tid];
            sycl::group_barrier(it.get_group());
            const int wave = tid >> 5, lane = tid & 31;
            const int k = (int)it.get_group(0) * 8 + wave;
            if (k >= N) return;
            const size_t row = (size_t)cand[k];
            const uint8_t* wp = W + row * rb;
            float acc = 0.0f;
            if (out_fmt == FMT_GGUF_Q8_0) {
                const int nb = rank >> 5;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* blk = wp + (size_t)b * 34;
                    const float d = h2f_bits(ld16(blk));
                    acc += (d * (float)(int8_t)blk[2 + lane]) * sLC[b * 32 + lane];
                }
            } else if (out_fmt == FMT_GGUF_BF16) {
                const uint16_t* wb = reinterpret_cast<const uint16_t*>(wp);
                for (int d = lane; d < rank; d += 32) {
                    const float wv = sycl::bit_cast<float>((uint32_t)wb[d] << 16);
                    acc += wv * sLC[d];
                }
            } else if (out_fmt == FMT_GGUF_F16) {
                const half* wh = reinterpret_cast<const half*>(wp);
                for (int d = lane; d < rank; d += 32) acc += (float)wh[d] * sLC[d];
            } else {
                const float* wf = reinterpret_cast<const float*>(wp);
                for (int d = lane; d < rank; d += 32) acc += wf[d] * sLC[d];
            }
            acc = sg_sum(it, acc);
            if (lane == 0) out_sc[k] = base_sc[k] + slot_scale[slot_idx] * acc;
        });
    });
}
inline void dfly_lc_add_full(float* logits, const float* lc_logits, const float* slot_scale, int slot_idx, int V) {
    Q().parallel_for(NR((V + 255) / 256, 256), [=](sycl::nd_item<1> it) {
        const int i = (int)it.get_global_id(0);
        if (i < V) logits[i] += slot_scale[slot_idx] * lc_logits[i];
    });
}
inline void dfly_rms_resid(const float* o, const float* w, float* H, float eps, int rows) {
    Q().parallel_for(NR(rows, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sh = lmem<float, 32>(it);
        const size_t r = it.get_group(0);
        const int tid = (int)it.get_local_id(0);
        const float* x = o + r * HID;
        float ss = 0;
        for (int i = tid; i < HID; i += 256) ss += x[i] * x[i];
        ss = wg_sum(it, ss, sh);
        const float inv = sycl::rsqrt(ss / HID + eps);
        float* h = H + r * HID;
        for (int i = tid; i < HID; i += 256) h[i] += x[i] * inv * w[i];
    });
}
inline void dfly_corr(const float* Hf, const float* D, const float* cw, const float* cb, half* hc_h, float* conf) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sh = lmem<float, 32>(it);
        const int tid = (int)it.get_local_id(0);
        float dot = 0;
        for (int i = tid; i < HID; i += 256) {
            const float v = Hf[i] + D[i];
            hc_h[i] = (half)v;
            dot += v * cw[i];
        }
        dot = wg_sum(it, dot, sh);
        if (tid == 0) *conf = 1.0f / (1.0f + sycl::exp(-(dot + cb[0])));
    });
}
inline void dfly_h2f(const half* in, float* out, int n) {
    Q().parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) {
        for (int i = (int)it.get_local_id(0); i < n; i += 256) out[i] = (float)in[i];
    });
}
// per-slot key lists (supports device-resident StepParams* d_step for command_graph replay!)
inline void dfly_lists_impl(const int32_t* dkeys_base, const int32_t* dnkc_base, int index_topk, int row_host, int a_host,
                            const StepParams* d_step, int32_t* dlist, int32_t* dnk, int lstride, int B) {
    Q().parallel_for(NR(B, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int row = d_step ? d_step->cap_row : row_host;
        const int a = d_step ? d_step->a : a_host;
        const int32_t* ckeys = dkeys_base + (size_t)row * index_topk;
        const int n = dnkc_base[row];
        const int j = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        int32_t* l = dlist + (size_t)j * lstride;
        for (int i = tid; i < n; i += 256) l[i] = ckeys[i];
        for (int i = tid; i <= j; i += 256) l[n + i] = a + i;
        if (tid == 0) dnk[j] = n + j + 1;
    });
}
// I17: Batched row argmax with zero-cost full-vocab NaN/Inf detection (sets out[row] = -1 on any non-finite logit!)
inline void argmax_rows(const float* logits, int V, int32_t* out, int rows) {
    Q().parallel_for(NR(rows, 1024), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sv = lmem<float, 32>(it);
        int* si = lmem<int, 32>(it);
        const int tid = (int)it.get_local_id(0);
        const float* lg = logits + (size_t)it.get_group(0) * V;
        float bv = -3.0e38f;
        int bi = 0;
        int bad = 0;
        for (int i = tid; i < V; i += 1024) {
            const float v = lg[i];
            if (!sycl::isfinite(v)) bad = 1;
            else if (v > bv) { bv = v; bi = i; }
        }
        const int any_bad = sycl::reduce_over_group(it.get_group(), bad, sycl::bit_or<int>());
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = shfl_xor(it, bv, o);
            const int oi = shfl_xor(it, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
            if (any_bad != 0) {
                out[it.get_group(0)] = -1;
                return;
            }
            float b2 = sv[0];
            int i2 = si[0];
            for (int q = 1; q < 32; ++q)
                if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
            out[it.get_group(0)] = i2;
        }
    });
}
// 4-pass MSB-first 8-bit radix top-N selection (8x fewer passes than 33-round binary search; local_accessor avoids lmem aliasing & guarantees local_space atomics)
inline void dfly_topn(const float* logits, int V, int N, int32_t* cand, int rows) {
    Q().submit([&](sycl::handler& ch) {
        sycl::local_accessor<int, 1> hist(256, ch);
        sycl::local_accessor<uint32_t, 1> su(2, ch);  // [0]=prefix, [1]=thr
        sycl::local_accessor<int, 1> si(2, ch);       // [0]=need,   [1]=cnt
        ch.parallel_for(NR(rows, 1024), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int tid = (int)it.get_local_id(0);
            const float* lg = logits + (size_t)it.get_group(0) * V;
            int32_t* out = cand + (size_t)it.get_group(0) * N;
            if (tid == 0) { su[0] = 0u; si[0] = N; }
            sycl::group_barrier(it.get_group());
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
                if (tid < 256) hist[tid] = 0;
                sycl::group_barrier(it.get_group());
                const uint32_t pre = su[0];
                for (int i = tid; i < V; i += 1024) {
                    const uint32_t k = idx::f2key(lg[i]);
                    if ((k & mask) == pre) {
                        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> hbin(hist[(k >> shift) & 255u]);
                        hbin.fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    int acc = 0, d = 255;
                    const int need = si[0];
                    for (; d > 0; --d) {
                        if (acc + hist[d] >= need) break;
                        acc += hist[d];
                    }
                    si[0] = need - acc;
                    su[0] = pre | ((uint32_t)d << shift);
                }
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) { su[1] = su[0]; si[1] = 0; }
            sycl::group_barrier(it.get_group());
            const uint32_t thr = su[1];
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> ctr(si[1]);
            for (int i = tid; i < V; i += 1024) {
                if (idx::f2key(lg[i]) > thr) {
                    const int s = ctr.fetch_add(1);
                    if (s < N) out[s] = i;
                }
            }
            sycl::group_barrier(it.get_group());
            if (si[1] < N) {
                for (int i = tid; i < V; i += 1024) {
                    if (idx::f2key(lg[i]) == thr) {
                        const int s = ctr.fetch_add(1);
                        if (s < N) out[s] = i;
                    }
                }
            }
        });
    });
}

// SLM-cached SG32 candidate scorer: 8 SG32 waves/WG share h[3072] in SLM (6 KiB), 8 candidates per WG (2x WGs & 8 weights/lane!)
inline void dfly_cand_score_rp(const uint8_t* W, int Nrows, const int32_t* cand, const half* h, float* score, int ncand) {
    const size_t pay_off = rp_pay_off(Nrows, 12);
    const int nwg = (ncand + 7) / 8;
    Q().submit([&](sycl::handler& ch) {
        sycl::local_accessor<half, 1> sH(HID, ch);  // 6 KiB SLM shared across 8 candidates!
        ch.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int tid = (int)it.get_local_id(0);
            const int wave = tid >> 5, lane = tid & 31;
            half* sh_ptr = &sH[0];
            for (int i = tid; i < HID / 8; i += 256)
                *reinterpret_cast<sycl::vec<half, 8>*>(sh_ptr + i * 8) = *reinterpret_cast<const sycl::vec<half, 8>*>(h + i * 8);
            sycl::group_barrier(it.get_group());
            const int k = (int)it.get_group(0) * 8 + wave;
            if (k >= ncand) return;
            const size_t row = (size_t)cand[k];
            const int sub = lane >> 3;  // 0..3 (64-element scale group)
            float acc = 0.0f;
#pragma unroll 4
            for (int sb = 0; sb < 12; ++sb) {
                const uint8_t* hd = W + (row * 12 + sb) * 8;
                const uint8_t* pl = W + pay_off + (row * 12 + sb) * 256 + lane * 8;
                const float D = h2f_bits(ld16(hd));
                const float eff = D * ((float)hd[2 + sub] * (1.0f / 255.0f));
                const sycl::uchar8 raw = *reinterpret_cast<const sycl::uchar8*>(pl);
                const sycl::vec<half, 8> h0 = *reinterpret_cast<const sycl::vec<half, 8>*>(sh_ptr + sb * 256 + lane * 8);
                float sq = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sq += (float)(int8_t)raw[j] * (float)h0[j];
                acc += eff * sq;
            }
            acc = sg_sum(it, acc);
            if (lane == 0) score[k] = acc;
        });
    });
}

// Non-RP FMT_S8 fallback candidate scorer (same 8-SG32 SLM-cached layout)
inline void dfly_cand_score_raw(const uint8_t* W, const int32_t* cand, const half* h, float* score, int ncand) {
    const int nwg = (ncand + 7) / 8;
    Q().submit([&](sycl::handler& ch) {
        sycl::local_accessor<half, 1> sH(HID, ch);
        ch.parallel_for(NR(nwg, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int tid = (int)it.get_local_id(0);
            const int wave = tid >> 5, lane = tid & 31;
            half* sh_ptr = &sH[0];
            for (int i = tid; i < HID / 8; i += 256)
                *reinterpret_cast<sycl::vec<half, 8>*>(sh_ptr + i * 8) = *reinterpret_cast<const sycl::vec<half, 8>*>(h + i * 8);
            sycl::group_barrier(it.get_group());
            const int k = (int)it.get_group(0) * 8 + wave;
            if (k >= ncand) return;
            const size_t row = (size_t)cand[k];
            const int sub = lane >> 3;
            float acc = 0.0f;
#pragma unroll 4
            for (int sb = 0; sb < 12; ++sb) {
                const uint8_t* blk = W + (row * 12 + sb) * 262;
                const float D = h2f_bits(ld16(blk));
                const float eff = D * ((float)blk[2 + sub] * (1.0f / 255.0f));
                const sycl::vec<half, 8> h0 = *reinterpret_cast<const sycl::vec<half, 8>*>(sh_ptr + sb * 256 + lane * 8);
                const uint8_t* pl = blk + 6 + lane * 8;
                float sq = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sq += (float)(int8_t)pl[j] * (float)h0[j];
                acc += eff * sq;
            }
            acc = sg_sum(it, acc);
            if (lane == 0) score[k] = acc;
        });
    });
}

inline void dfly_cand_argmax(const float* score, const int32_t* cand, int N, int32_t* out) {
    Q().parallel_for(NR(1, 1024), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sv = lmem<float, 32>(it);
        int* si = lmem<int, 32>(it);
        const int tid = (int)it.get_local_id(0);
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int i = tid; i < N; i += 1024) {
            const int id = cand[i];
            if (score[i] > bv || (score[i] == bv && id < bi)) { bv = score[i]; bi = id; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = shfl_xor(it, bv, o);
            const int oi = shfl_xor(it, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
            float b2 = sv[0];
            int i2 = si[0];
            for (int q = 1; q < 32; ++q)
                if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
            *out = i2;
        }
    });
}
inline void add_inplace(float* a, const float* b, size_t n) {
    Q().parallel_for(NR((n + 255) / 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) a[i] += b[i];
    });
}

struct DFly2 {
    Runner& r;
    const hy4::Cfg& c;
    bool ok = false;
    bool is_v21 = false;
    bool compact_v2 = false;
    int dfly_ff = 9216;
    int lc_rank = 128;
    int lc_len = HID;
    int lc_slots = DFLY_KMAX;
    bool conf_with_lc = true;
    bool sample_from_anchor = true;
    int block_size = 8;
    int mask_id = DFLY_MASK_ID;
    int target_layers[5] = {25, 29, 33, 37, 41};
    int rv = 0;
    int32_t* d_cand = nullptr;
    float* d_cscore = nullptr;
    float* d_base_cscore = nullptr;  // [DFLY_KMAX][1024] base top-N logits for DFly2.1 rank-128 logit_correction
    float* d_lc_f = nullptr;         // [256] rank-128 logit_correction latent
    half* d_lc_h = nullptr;          // [256]
    float* d_lc_full = nullptr;      // [V] only allocated on demand if rv == 0 in DFly2.1
    // Standalone GGUF DFly2.1 weight storage (strictly separate from main trunk slabs)
    std::vector<uint8_t*> v21_slabs;
    std::unordered_map<std::string, const uint8_t*> v21_ptr;
    std::unordered_map<std::string, hy4::TInfo> v21_ti;
    std::unordered_set<std::string> v21_xe2;
    float *H = nullptr, *Hf = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *F4 = nullptr, *Ec = nullptr, *Dn = nullptr, *G = nullptr, *U = nullptr, *d_conf = nullptr, *hprev_f = nullptr;
    half *Hf_h = nullptr, *hn = nullptr, *qr_h = nullptr, *qa_h = nullptr, *ctx_h = nullptr, *o_h = nullptr, *mlp_h = nullptr, *hcin = nullptr, *act = nullptr, *hc_h = nullptr;
    half* hprev_h = nullptr;
    int32_t *d_bids = nullptr, *d_chain = nullptr, *dlist = nullptr, *dnk = nullptr, *d_prev_one = nullptr;
    int32_t *h_bids = nullptr, *h_chain = nullptr, *h_cand = nullptr;
    float *h_conf = nullptr, *h_cscore = nullptr;
    uint8_t *d_dfly_act_q8 = nullptr, *d_dfly_qa_q8 = nullptr, *d_dfly_hcin_q8 = nullptr;
    int lstride = 0;
    GemvMulti mg_attn[5], mg_mlp[5], mg_hc;
    int attn_fuse[5] = {}, mlp_fuse[5] = {};
    bool hc_fuse = false;
    double t_draft = 0;
    long n_draft = 0;
    long n_chain_evals = 0;
    long n_early_exits = 0;
    uint64_t graph_captures = 0;  // I5: Track DFly command_graph captures so Spec excludes them from timing!
    turbo_v3::DflySlimStatsV3 slim_stats{};

#if HY4S_HAS_GRAPH
    struct DraftGraphKey {
        int K = 0, rv = 0, list_mask = 0, bb_only = 0, kv_tier = 0;
        int TK[5] = {}, S[5] = {}, tps[5] = {};
        bool operator==(const DraftGraphKey& o) const {
            if (K != o.K || rv != o.rv || list_mask != o.list_mask || bb_only != o.bb_only || kv_tier != o.kv_tier) return false;
            for (int d = 0; d < 5; ++d)
                if (TK[d] != o.TK[d] || S[d] != o.S[d] || tps[d] != o.tps[d]) return false;
            return true;
        }
    };
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    struct DraftGraphEntry {
        DraftGraphKey key;
        std::unique_ptr<ExecGraph> exec;
    };
    std::vector<DraftGraphEntry> dgraphs_;
#endif

    explicit DFly2(Runner& rr) : r(rr), c(rr.c) {}

    template <class T> T* al(size_t n) { return dalloc<T>(n); }
    const float* wf(const std::string& n) const {
        if (is_v21) {
            auto it = v21_ptr.find(n);
            if (it == v21_ptr.end()) { fprintf(stderr, "[dfly2.1] missing tensor %s\n", n.c_str()); exit(2); }
            return reinterpret_cast<const float*>(it->second);
        }
        return (const float*)r.tw(n);
    }
    const void* v21_w(const std::string& n) const {
        auto it = v21_ptr.find(n);
        if (it == v21_ptr.end()) { fprintf(stderr, "[dfly2.1] missing tensor %s\n", n.c_str()); exit(2); }
        return it->second;
    }
    const hy4::TInfo& v21_info(const std::string& n) const {
        auto it = v21_ti.find(n);
        if (it == v21_ti.end()) { fprintf(stderr, "[dfly2.1] missing tensor info %s\n", n.c_str()); exit(2); }
        return it->second;
    }
    void dlin(const std::string& n, const half* X, float* Y, int M) const {
        if (is_v21) {
            const hy4::TInfo& t = v21_info(n);
            gguf_kern::linear_gguf_auto(t.fmt, v21_w(n), (int)t.rows(), (int)t.cols(), X, Y, M, v21_xe2.count(n) != 0);
        } else {
            r.lin(n, X, Y, M);
        }
    }
    void dlin_prequant(const std::string& n, const half* X, const uint8_t* pre_act, xe2::ActKind pre_ak,
                       int K_pre, float* Y, int M) const {
        if (is_v21 && pre_act && M >= 1 && M <= 8 && xe2::esimd_enabled()) {
            const hy4::TInfo& t = v21_info(n);
            if (v21_xe2.count(n) != 0 && (int)t.cols() == K_pre &&
                xe2::pack_supported(t.fmt, K_pre) && xe2::act_kind_for(t.fmt) == pre_ak) {
                if (xe2::gemv_packed(Q(), t.fmt, static_cast<const uint8_t*>(v21_w(n)), pre_act, Y, M, (int)t.rows(), K_pre)) {
                    ++r.dfly_prequant_reuse_hits;
                    return;
                }
            }
        }
        dlin(n, X, Y, M);
    }
    void embed_rows_dispatch(const int32_t* ids, float* out, int T) const {
        if (r.g.is_gguf) {
            const hy4::TInfo& et = r.ti("model.embed_tokens.weight");
            gguf_kern::embed_rows_gguf(et.fmt, r.tw("model.embed_tokens.weight"), ids, out, T);
        } else {
            embed_rows_f32((const uint8_t*)r.tw("model.embed_tokens.weight"), ids, out, T);
        }
    }
    void lm_head_dispatch(const half* X, float* Y, int M) const {
        const hy4::TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        if (is_gguf_fmt(lm.fmt)) {
            gguf_kern::linear_gguf_auto(lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), X, Y, M, r.g.is_xe2_packed("lm_head.weight"));
        } else {
            linear_auto(lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), X, Y, M, r.g.is_rp("lm_head.weight"));
        }
    }

    void alloc_common_ws() {
        r.dfly_capture_alloc();
        const size_t B = DFLY_BMAX;
        const size_t ff_cap = (size_t)std::max(16384, dfly_ff);
        const size_t mlp_cap = (size_t)std::max(9216, dfly_ff);
        const size_t corr_cap = (size_t)std::max(HID, lc_len);
        H = al<float>(B * HID);
        Hf = al<float>(B * HID);
        F1 = al<float>(B * ff_cap);
        F2 = al<float>(B * ff_cap);
        F3 = al<float>(B * ff_cap);
        F4 = al<float>(B * ff_cap);
        Ec = al<float>(HID);
        Dn = al<float>(HID);
        G = al<float>(corr_cap);
        U = al<float>(corr_cap);
        d_conf = al<float>(16);
        hprev_f = al<float>(HID);
        Hf_h = al<half>(B * HID);
        hn = al<half>(B * HID);
        qr_h = al<half>(B * 1024);
        qa_h = al<half>(B * 32 * 576);
        ctx_h = al<half>(B * 32 * 512);
        o_h = al<half>(B * 8192);
        mlp_h = al<half>(B * mlp_cap);
        hcin = al<half>(2 * HID);
        act = al<half>(corr_cap);
        hc_h = al<half>(HID);
        hprev_h = al<half>(HID);
        d_bids = al<int32_t>(16);
        d_chain = al<int32_t>(16);
        d_prev_one = al<int32_t>(4);
        lstride = r.index_topk + 8;
        dlist = al<int32_t>((size_t)B * lstride);
        dnk = al<int32_t>(16);
        d_cand = al<int32_t>((size_t)B * 1024);
        d_cscore = al<float>(1024);
        d_base_cscore = al<float>((size_t)DFLY_KMAX * 1024);
        d_lc_f = al<float>(256);
        if (is_v21 && xe2::esimd_enabled()) {
            const size_t hid_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, HID),
                                            xe2::act_tok_stride(xe2::ActKind::Q8_K, HID));
            const size_t qa_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, c.q_lora),
                                           xe2::act_tok_stride(xe2::ActKind::Q8_K, c.q_lora));
            const size_t hc_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, 2 * HID),
                                           xe2::act_tok_stride(xe2::ActKind::Q8_K, 2 * HID));
            d_dfly_act_q8 = al<uint8_t>(B * hid_str);
            d_dfly_qa_q8 = al<uint8_t>(B * qa_str);
            d_dfly_hcin_q8 = al<uint8_t>(hc_str);
        }
        d_lc_h = al<half>(256);
        h_bids = halloc<int32_t>(16);
        h_chain = halloc<int32_t>(16);
        h_conf = halloc<float>(16);
        h_cand = halloc<int32_t>((size_t)B * 1024);
        h_cscore = halloc<float>(1024);
    }

    // Initialize Hy4.1 DFly2.1 drafter from standalone GGUF v3 (schema_version=2, 96 tensors, Q8_0 or BF16).
    // Supports BOTH AngelSlim (`dfly_logit_correction_*`) and compact GSQ-RCO (`dfly_correction_*` + `dfly_correction_scale.weight`).
    bool init_gguf(const std::string& dfly_path, std::string& err) {
        try {
            strata::GgufFile gf(dfly_path);
            Dfly21GgufMeta meta;
            if (!parse_dfly21_gguf_meta(gf, meta, err)) return false;
            compact_v2 = meta.compact_v2;
            block_size = meta.block_size;
            dfly_ff = meta.dfly_ff;
            lc_rank = meta.lc_rank;
            lc_len = meta.lc_len;
            lc_slots = meta.lc_slots;
            conf_with_lc = meta.conf_with_lc;
            sample_from_anchor = meta.sample_from_anchor;
            mask_id = meta.mask_id;
            for (int i = 0; i < 5; ++i) target_layers[i] = meta.target_layers[i];

            const bool use_xe2 = xe2::esimd_enabled();
            const bool want_slim = turbo_v3::dfly_slim_enabled_v3();

            // C1: Batch-transcode eligible Q8_0 DFly2.1 tensors -> Hybrid IQ4_NL (-398.72 MiB VRAM, <90 ms!)
            // Preserves rank-128 bottleneck lc_down & lc_out in Q8_0 and all F32 norms/gates/scales/conf!
            std::vector<turbo_v3::DflySlimBatchItem> slim_batch;
            slim_batch.reserve(gf.tensors().size());
            for (const auto& t : gf.tensors()) {
                const uint8_t* src = gf.tensor_data(t);
                if (!src) {
                    err = "DFly2.1 GGUF null tensor_data for " + t.name;
                    return false;
                }
                turbo_v3::DflySlimBatchItem sb;
                sb.name = canonical_dfly21_tensor_name(t.name);
                sb.src_gguf_type = static_cast<int>(t.type);
                sb.src_ptr = src;
                sb.src_bytes = static_cast<size_t>(gguf_tensor_byte_size(t));
                slim_batch.push_back(std::move(sb));
            }
            slim_stats = turbo_v3::transcode_dfly_tensors_v3(slim_batch, want_slim, 0);
            r.dfly_slim_stats = slim_stats;

            struct DItem {
                const strata::TensorInfo* gt = nullptr;
                size_t slim_idx = 0;
                std::string cname;
                int fmt = 0, rows = 0, cols = 0;
                uint64_t raw_bytes = 0, dev_bytes = 0;
                bool pack_xe2 = false;
            };
            std::vector<DItem> items;
            items.reserve(gf.tensors().size());
            uint64_t total_dev = 0, max_pack = 0;
            for (size_t ti_idx = 0; ti_idx < gf.tensors().size(); ++ti_idx) {
                const auto& t = gf.tensors()[ti_idx];
                const auto& sb = slim_batch[ti_idx];
                DItem it;
                it.gt = &t;
                it.slim_idx = ti_idx;
                it.cname = sb.name;
                it.fmt = gguf_type_to_fmt(sb.dst_gguf_type);
                it.raw_bytes = sb.slimmed ? static_cast<uint64_t>(sb.iq4_storage.size()) : static_cast<uint64_t>(sb.src_bytes);
                if (t.shape.size() == 2) { it.cols = (int)t.shape[0]; it.rows = (int)t.shape[1]; }
                else if (t.shape.size() == 1) { it.rows = (int)t.shape[0]; it.cols = 1; }
                else if (t.shape.size() == 3) { it.cols = (int)t.shape[0]; it.rows = (int)(t.shape[1] * t.shape[2]); }
                const bool is_kvb = (it.cname.find("attn_k_b") != std::string::npos || it.cname.find("attn_v_b") != std::string::npos);
                const bool is_lc_out = (it.cname == "dfly_logit_correction_out.weight");
                // Keep attn_k_b, attn_v_b (handled by B2.1 mla_prep_q_xmx_v3/mla_vup_xmx_v3 IQ4_NL XMX!),
                // and dfly_logit_correction_out.weight raw for direct MLA/candidate gather!
                it.pack_xe2 = !is_kvb && !is_lc_out && t.shape.size() == 2 && it.rows > 1 && it.cols > 1 &&
                              use_xe2 && xe2::pack_supported(it.fmt, it.cols);
                const uint64_t db = it.pack_xe2 ? xe2::packed_bytes(it.fmt, it.rows, it.cols) : it.raw_bytes;
                it.dev_bytes = (db + 255ull) & ~255ull;
                total_dev += it.dev_bytes;
                max_pack = std::max(max_pack, it.dev_bytes);

                hy4::TInfo ti_e;
                ti_e.name = it.cname;
                ti_e.fmt = it.fmt;
                ti_e.bytes = it.raw_bytes;
                if (t.shape.size() == 2) ti_e.shape = {it.rows, it.cols};
                else if (t.shape.size() == 1) ti_e.shape = {it.rows};
                else for (auto d : t.shape) ti_e.shape.push_back((int64_t)d);
                v21_ti[it.cname] = ti_e;
                items.push_back(std::move(it));
            }
            uint8_t* slab = dalloc<uint8_t>(total_dev);
            v21_slabs.push_back(slab);
            uint8_t* pbuf = max_pack ? halloc<uint8_t>(max_pack + 4096) : nullptr;
            uint64_t pos = 0;
            for (const auto& it : items) {
                const auto& sb = slim_batch[it.slim_idx];
                const uint8_t* src = sb.slimmed ? sb.iq4_storage.data() : sb.src_ptr;
                if (!src) {
                    if (pbuf) sycl::free(pbuf, Q());
                    err = "DFly2.1 GGUF null tensor_data for " + it.gt->name;
                    return false;
                }
                if (it.pack_xe2) {
                    const size_t pb = xe2::packed_bytes(it.fmt, it.rows, it.cols);
                    xe2::pack_weights_host(it.fmt, src, pbuf, it.rows, it.cols);
                    Q().memcpy(slab + pos, pbuf, pb).wait();
                    v21_xe2.insert(it.cname);
                } else {
                    Q().memcpy(slab + pos, src, it.raw_bytes).wait();
                }
                v21_ptr[it.cname] = slab + pos;
                pos += it.dev_bytes;
            }
            if (pbuf) sycl::free(pbuf, Q());
            is_v21 = true;
            alloc_common_ws();
            wait();
            ok = true;
            fprintf(stderr, "[dfly2.1] loaded %s (%s, %.1f MiB VRAM, slim=%d [%d->IQ4_NL, saved %.1f MiB in %.1f ms], %zu tensors, %zu Xe2-packed, block_size=%d, lc_rank=%d, lc_len=%d, lc_slots=%d, conf_lc=%d, anchor=%d, mask_id=%d)\n",
                    dfly_path.c_str(), compact_v2 ? "compact-v2" : "v2", total_dev / 1048576.0,
                    slim_stats.enabled ? 1 : 0, slim_stats.tensors_slimmed, slim_stats.bytes_saved / 1048576.0, slim_stats.transcode_ms,
                    items.size(), v21_xe2.size(), block_size, lc_rank, lc_len, lc_slots, conf_with_lc ? 1 : 0, sample_from_anchor ? 1 : 0, mask_id);
            return true;
        } catch (const std::exception& e) {
            err = std::string("DFly2.1 init_gguf failed: ") + e.what();
            return false;
        }
    }

    bool init(std::string& err) {
        if (!r.g.man.T.count("model.dfly_layers.0.self_attn.q_a_proj.weight")) {
            err = "this .strata has no DFly2 drafter tensors";
            return false;
        }
        is_v21 = false;
        alloc_common_ws();

        // Build SG16 multi-GEMV fusion descriptors for the 5 drafter layers + hidden_correction
        const std::string pf = "model.dfly_layers.";
        if (r.fuse_dec) {
            for (int d = 0; d < 5; ++d) {
                const std::string pa = pf + std::to_string(d) + ".self_attn";
                const std::string pm = pf + std::to_string(d) + ".mlp";
                mg_attn[d] = GemvMulti();
                if (r.mg_add(mg_attn[d], pa + ".q_a_proj.weight", F1, 0, hn, nullptr, nullptr, nullptr) &&
                    r.mg_add(mg_attn[d], pa + ".kv_a_proj_with_mqa.weight", F3, 0, hn, nullptr, nullptr, nullptr)) {
                    attn_fuse[d] = r.mg_add(mg_attn[d], pa + ".linear_gate.weight", F4, 0, hn, nullptr, nullptr, nullptr) ? 3 : 2;
                }
                mg_mlp[d] = GemvMulti();
                if (r.mg_add(mg_mlp[d], pm + ".gate_proj.weight", F1, 0, hn, nullptr, nullptr, nullptr) &&
                    r.mg_add(mg_mlp[d], pm + ".up_proj.weight", F2, 0, hn, nullptr, nullptr, nullptr)) {
                    mlp_fuse[d] = 2;
                }
            }
            mg_hc = GemvMulti();
            hc_fuse = r.mg_add(mg_hc, pf + "hidden_correction.gate_proj.weight", G, 0, hcin, nullptr, nullptr, nullptr) &&
                      r.mg_add(mg_hc, pf + "hidden_correction.up_proj.weight", U, 0, hcin, nullptr, nullptr, nullptr);
        }
        wait();
        ok = true;
        return true;
    }

    void snap_h(int row) { d2d(hprev_h, r.hfin + (size_t)row * HID, HID * sizeof(half)); }

    bool can_draft(int a, int K) const {
        if (!ok || K < 1 || K > DFLY_KMAX) return false;
        if (r.kv_resident_on) r.kv_select_tier(a + K + 2);
        if (a + K + 1 > r.slots_sparse) return false;
        if (r.cap_p0 < 0) return false;
        const int row = a - 1 - r.cap_p0;
        if (row < 0 || row >= r.cap_rows) return false;
        return true;
    }

    void draft_backbone_body(int a, int row, int K, const StepParams* dp, const int* g_TK, const int* g_S, const int* g_tps) {
        // ARCH-13: when DFly2.1 samples from anchor (sample_from_anchor==true), slot K is never consumed -> B = K (-12.5% compute, 0-ULP exact!)
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        const int V = c.vocab;
        embed_rows_dispatch(d_bids, H, B);
        dfly_h2f(hprev_h, hprev_f, HID);

        if (is_v21) {
            dfly_cat2(H, wf("dfly_fusion_enorm.weight"), hprev_f, wf("dfly_fusion_hnorm.weight"), hcin, c.rms_eps);
            dlin("dfly_fusion_eh.weight", hcin, F1, 1);
            dfly_fuse012(H, wf("dfly_fusion_gate.weight"), wf("dfly_fusion_gate1.weight"), wf("dfly_fusion_gate2.weight"), F1, B);
            for (int d = 0; d < 5; ++d) {
                const int L = target_layers[d];
                const std::string p = "blk." + std::to_string(d) + ".";
                // C2: <2K split-KV clamp (`engaged=0` when ctx < 2048 -> direct causal MLA without sparse list overhead).
                const bool use_list = r.cap_list[d] && turbo_v3::dfly_split_kv_engaged_v3(a);
                rms_rows(H, wf(p + "attn_norm.weight"), nullptr, hn, HID, c.rms_eps, B, 256);
                // ARCH-13: Quantize `hn` ONCE and reuse across q_a + kv_a_mqa + attn_gate (saves 10 launches/round!)
                const std::string qa_nm = p + "attn_q_a.weight";
                const hy4::TInfo& qa_ti = v21_info(qa_nm);
                const xe2::ActKind hn_ak = xe2::act_kind_for(qa_ti.fmt);
                const uint8_t* hn_act = nullptr;
                if (d_dfly_act_q8 && B >= 1 && B <= 8 && v21_xe2.count(qa_nm) != 0 &&
                    xe2::pack_supported(qa_ti.fmt, HID) && (int)qa_ti.cols() == HID) {
                    if (xe2::quantize_act_tokens_h(Q(), hn_ak, hn, d_dfly_act_q8, B, HID)) hn_act = d_dfly_act_q8;
                }
                dlin_prequant(qa_nm, hn, hn_act, hn_ak, HID, F1, B);

                const std::string qb_nm = p + "attn_q_b.weight";
                const hy4::TInfo& qb_ti = v21_info(qb_nm);
                const xe2::ActKind qb_ak = xe2::act_kind_for(qb_ti.fmt);
                if (d_dfly_qa_q8 && B >= 1 && B <= 8 && v21_xe2.count(qb_nm) != 0 &&
                    xe2::pack_supported(qb_ti.fmt, c.q_lora) && (int)qb_ti.cols() == c.q_lora && (c.q_lora & 255) == 0) {
                    xe2::fused_rmsnorm_quant(Q(), qb_ak, F1, wf(p + "attn_q_a_norm.weight"),
                                             nullptr, nullptr, d_dfly_qa_q8, B, c.q_lora, c.rms_eps);
                    dlin_prequant(qb_nm, qr_h, d_dfly_qa_q8, qb_ak, c.q_lora, F2, B);
                } else {
                    rms_rows(F1, wf(p + "attn_q_a_norm.weight"), nullptr, qr_h, c.q_lora, c.rms_eps, B, 256);
                    dlin(qb_nm, qr_h, F2, B);
                }
                dlin_prequant(p + "attn_kv_a_mqa.weight", hn, hn_act, hn_ak, HID, F3, B);
                if (r.kv_fmt != KV_FP16) {
                    mla_write_kv_quant(r.kv_fmt, F3, wf(p + "attn_kv_a_norm.weight"), reinterpret_cast<uint8_t*>(r.kcache[L]), B, a, dp, true, 0, (float)c.theta_sparse, c.rms_eps);
                } else if (dp) {
                    mla_write_kv_dev(F3, wf(p + "attn_kv_a_norm.weight"), r.kcache[L], r.slots_sparse, B, dp, true, 0, (float)c.theta_sparse, c.rms_eps);
                } else {
                    mla_write_kv(F3, wf(p + "attn_kv_a_norm.weight"), r.kcache[L], r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps);
                }
                const auto& kb_t = v21_info(p + "attn_k_b.weight");
                mla_prep_q_gguf(kb_t.fmt, v21_w(p + "attn_k_b.weight"), F2, qa_h, B, 32, a, dp, true, (float)c.theta_sparse);
                dlin_prequant(p + "attn_gate.weight", hn, hn_act, hn_ak, HID, F4, B);
                MlaAttnArgs ma;
                ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse;
                if (use_list) {
                    dfly_lists_impl(r.dkeys[d], r.dnkc[d], r.index_topk, row, a, dp, dlist, dnk, lstride, B);
                    ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
                } else {
                    ma.mode = MLA_CAUSAL;
                }
                if (r.kv_fmt != KV_FP16) {
                    if (!dp && r.kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) {
                        MlaAttnArgs m1 = ma; m1.M = 1;
                        const int sp = std::max(mla_v2::mla_q8_choose_splits(ma), mla_v2::mla_q8_choose_splits(m1));
                        r.ensure_mla_ws(mla_v2::mla_q8_workspace_bytes(B, 32, sp));
                    }
                    mla_attend_quant(r.kv_fmt, qa_h, reinterpret_cast<const uint8_t*>(r.kcache[L]), wf(p + "attn_sinks.weight"), ctx_h, ma, dp, true, r.mla_ws, r.mla_ws_bytes);
                } else if (dp) {
                    mla_attend_dev(qa_h, r.kcache[L], wf(p + "attn_sinks.weight"), ctx_h, ma, dp, true, g_TK[d], g_S[d], g_tps[d], r.mla_ws, r.mla_ws_bytes);
                } else {
                    r.ensure_mla_ws(mla_workspace_bytes(ma));
                    mla_attend(qa_h, r.kcache[L], wf(p + "attn_sinks.weight"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
                }
                const auto& vb_t = v21_info(p + "attn_v_b.weight");
                mla_vup_gguf(vb_t.fmt, v21_w(p + "attn_v_b.weight"), ctx_h, F4, o_h, B, 32);
                dlin(p + "attn_output.weight", o_h, F1, B);
                dfly_rms_resid(F1, wf(p + "post_attention_norm.weight"), H, c.rms_eps, B);
                rms_rows(H, wf(p + "ffn_norm.weight"), nullptr, hn, HID, c.rms_eps, B, 256);
                // ARCH-13: Quantize `hn` ONCE and reuse across ffn_gate + ffn_up (saves 5 launches/round!)
                const std::string fg_nm = p + "ffn_gate.weight";
                const hy4::TInfo& fg_ti = v21_info(fg_nm);
                const xe2::ActKind fg_ak = xe2::act_kind_for(fg_ti.fmt);
                const uint8_t* fg_act = nullptr;
                if (d_dfly_act_q8 && B >= 1 && B <= 8 && v21_xe2.count(fg_nm) != 0 &&
                    xe2::pack_supported(fg_ti.fmt, HID) && (int)fg_ti.cols() == HID) {
                    if (xe2::quantize_act_tokens_h(Q(), fg_ak, hn, d_dfly_act_q8, B, HID)) fg_act = d_dfly_act_q8;
                }
                dlin_prequant(fg_nm, hn, fg_act, fg_ak, HID, F1, B);
                dlin_prequant(p + "ffn_up.weight", hn, fg_act, fg_ak, HID, F2, B);
                swiglu_h(F1, F2, mlp_h, (size_t)B * dfly_ff);
                dlin(p + "ffn_down.weight", mlp_h, F3, B);
                add_inplace(H, F3, (size_t)B * HID);
            }
            rms_rows(H, wf("output_norm.weight"), Hf, Hf_h, HID, c.rms_eps, B, 256);
            const int N = std::min(rv, 1024);
            if (N > 0) {
                lm_head_dispatch(Hf_h + dfly_hidden_slot_index(1, sample_from_anchor) * HID, r.logits, K);
                dfly_topn(r.logits, V, N, d_cand, K);
                dfly_gather_base_scores(r.logits, d_cand, d_base_cscore, V, N, K);
            }
            return;
        }

        const std::string pf = "model.dfly_layers.";
        dfly_cat2(H, wf(pf + "mtp_fusion.enorm.weight"), hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
        r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
        dfly_fuse(H, wf(pf + "mtp_fusion.gate"), F1);
        for (int d = 0; d < 5; ++d) {
            const int L = DFLY_LAYERS[d];
            const std::string pa = pf + std::to_string(d) + ".self_attn";
            const std::string pm = pf + std::to_string(d) + ".mlp";
            const bool use_list = r.cap_list[d];
            rms_rows(H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), nullptr, hn, HID, c.rms_eps, B, 256);
            const int af = attn_fuse[d];
            if (af > 0) k_gemv_multi(mg_attn[d], B);
            else r.lin(pa + ".q_a_proj.weight", hn, F1, B);
            rms_rows(F1, wf(pa + ".q_a_layernorm.weight"), nullptr, qr_h, c.q_lora, c.rms_eps, B, 256);
            r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
            if (af == 0) r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
            if (dp) mla_write_kv_dev(F3, wf(pa + ".kv_a_layernorm.weight"), r.kcache[L], r.slots_sparse, B, dp, true, 0, (float)c.theta_sparse, c.rms_eps);
            else mla_write_kv(F3, wf(pa + ".kv_a_layernorm.weight"), r.kcache[L], r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps);
            const std::string kvb_nm = pa + ".kv_b_proj.weight";
            const int kvb_fmt = r.ti(kvb_nm).fmt;
            const void* kvb_w = r.tw(kvb_nm);
            mla_prep_q_sk(kvb_fmt, kvb_w, F2, qa_h, B, 32, a, dp, true, (float)c.theta_sparse);
            if (af < 3) r.lin(pa + ".linear_gate.weight", hn, F4, B);
            MlaAttnArgs ma;
            ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse;
            if (use_list) {
                dfly_lists_impl(r.dkeys[d], r.dnkc[d], r.index_topk, row, a, dp, dlist, dnk, lstride, B);
                ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
            } else {
                ma.mode = MLA_CAUSAL;
            }
            if (dp) {
                mla_attend_dev(qa_h, r.kcache[L], wf(pa + ".learnable_sink_param"), ctx_h, ma, dp, true, g_TK[d], g_S[d], g_tps[d], r.mla_ws, r.mla_ws_bytes);
            } else {
                r.ensure_mla_ws(mla_workspace_bytes(ma));
                mla_attend(qa_h, r.kcache[L], wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
            }
            mla_vup_sk(kvb_fmt, kvb_w, ctx_h, F4, o_h, B, 32);
            r.lin(pa + ".o_proj.weight", o_h, F1, B);
            dfly_rms_resid(F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps, B);
            rms_rows(H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), nullptr, hn, HID, c.rms_eps, B, 256);
            if (mlp_fuse[d] == 2) {
                k_gemv_multi(mg_mlp[d], B);
            } else {
                r.lin(pm + ".gate_proj.weight", hn, F1, B);
                r.lin(pm + ".up_proj.weight", hn, F2, B);
            }
            swiglu_h(F1, F2, mlp_h, (size_t)B * 9216);
            r.lin(pm + ".down_proj.weight", mlp_h, F3, B);
            add_inplace(H, F3, (size_t)B * HID);
        }
        rms_rows(H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps, B, 256);
        const int N = std::min(rv, 1024);
        if (N > 0) {
            lm_head_dispatch(Hf_h + HID, r.logits, K);
            dfly_topn(r.logits, V, N, d_cand, K);
        }
    }

    void draft_body(int a, int row, int K, const StepParams* dp, const int* g_TK, const int* g_S, const int* g_tps) {
        draft_backbone_body(a, row, K, dp, g_TK, g_S, g_tps);
        const int V = c.vocab;
        const int N = std::min(rv, 1024);
        if (is_v21) {
            const auto& out_t = v21_info("dfly_logit_correction_out.weight");
            const void* out_w = v21_w("dfly_logit_correction_out.weight");
            const float* slot_scale = wf("dfly_logit_correction_slot_scale.weight");
            for (int j = 1; j <= K; ++j) {
                const int slot_idx = std::min(j - 1, std::max(1, lc_slots) - 1);
                const size_t h_idx = dfly_hidden_slot_index(j, sample_from_anchor);
                embed_rows_dispatch(d_chain + (j - 1), Ec, 1);
                dfly_cat2(Hf + h_idx * HID, wf("dfly_logit_correction_hnorm.weight"),
                          Ec, wf("dfly_logit_correction_enorm.weight"), hcin, c.rms_eps);
                const hy4::TInfo& lcg_ti = v21_info("dfly_logit_correction_gate.weight");
                const xe2::ActKind lcg_ak = xe2::act_kind_for(lcg_ti.fmt);
                const uint8_t* lcg_act = nullptr;
                if (d_dfly_hcin_q8 && v21_xe2.count("dfly_logit_correction_gate.weight") != 0 &&
                    xe2::pack_supported(lcg_ti.fmt, 2 * HID) && (int)lcg_ti.cols() == 2 * HID) {
                    if (xe2::quantize_act_tokens_h(Q(), lcg_ak, hcin, d_dfly_hcin_q8, 1, 2 * HID)) lcg_act = d_dfly_hcin_q8;
                }
                dlin_prequant("dfly_logit_correction_gate.weight", hcin, lcg_act, lcg_ak, 2 * HID, G, 1);
                dlin_prequant("dfly_logit_correction_up.weight", hcin, lcg_act, lcg_ak, 2 * HID, U, 1);
                swiglu_h(G, U, act, (size_t)lc_len);
                dlin("dfly_logit_correction_down.weight", act, d_lc_f, 1);
                dfly_lc_conf(Hf + h_idx * HID, d_lc_f, slot_scale, slot_idx,
                             wf("dfly_confidence.weight"), wf("dfly_confidence.bias"), d_lc_h, d_conf + j, lc_rank, conf_with_lc);
                if (N > 0) {
                    dfly_lc_cand_score(out_t.fmt, out_w, d_cand + (size_t)(j - 1) * N,
                                       d_base_cscore + (size_t)(j - 1) * N, d_lc_f, slot_scale, slot_idx, d_cscore, N, lc_rank);
                    dfly_cand_argmax(d_cscore, d_cand + (size_t)(j - 1) * N, N, d_chain + j);
                } else {
                    if (!d_lc_full) d_lc_full = al<float>((size_t)V);
                    lm_head_dispatch(Hf_h + h_idx * HID, r.logits, 1);
                    dlin("dfly_logit_correction_out.weight", d_lc_h, d_lc_full, 1);
                    dfly_lc_add_full(r.logits, d_lc_full, slot_scale, slot_idx, V);
                    argmax_row(r.logits, V, d_chain + j);
                }
            }
            return;
        }

        const std::string pf = "model.dfly_layers.";
        const hy4::TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        const bool lm_rp = r.g.is_rp("lm_head.weight");
        for (int j = 1; j <= K; ++j) {
            embed_rows_dispatch(d_chain + (j - 1), Ec, 1);
            dfly_cat2(Hf + (size_t)j * HID, wf(pf + "hidden_correction.hidden_norm.weight"), Ec, wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
            if (hc_fuse) {
                k_gemv_multi(mg_hc, 1);
            } else {
                r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
                r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
            }
            swiglu_h(G, U, act, (size_t)HID);
            r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
            dfly_corr(Hf + (size_t)j * HID, Dn, wf(pf + "confidence_head.proj.weight"), wf(pf + "confidence_head.proj.bias"), hc_h, d_conf + j);
            if (N > 0) {
                if (lm_rp) dfly_cand_score_rp((const uint8_t*)lmw, (int)lm.rows(), d_cand + (size_t)(j - 1) * N, hc_h, d_cscore, N);
                else dfly_cand_score_raw((const uint8_t*)lmw, d_cand + (size_t)(j - 1) * N, hc_h, d_cscore, N);
                dfly_cand_argmax(d_cscore, d_cand + (size_t)(j - 1) * N, N, d_chain + j);
            } else {
                lm_head_dispatch(hc_h, r.logits, 1);
                argmax_row(r.logits, V, d_chain + j);
            }
        }
    }

    // Run the 5 DFly2 backbone layers + batched base-logits top-N once (with SYCL command_graph capture!).
    bool run_block_backbone(int a, int xa, int K, int& N_out) {
        if (!can_draft(a, K)) return false;
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        if (is_v21 && sample_from_anchor) ++r.dfly_b_eq_k_calls;
        const int row = a - 1 - r.cap_p0;
        const int N = std::min(rv, 1024);
        N_out = N;
        h_bids[0] = xa;
        for (int i = 1; i < B; ++i) h_bids[i] = mask_id;
        h2d(d_bids, h_bids, (size_t)B * 4);

        bool ran_graph = false;
#if HY4S_HAS_GRAPH
        if (r.graph_enabled && !r.prof2 && !r.dump && !r.tap) {
            DraftGraphKey dk;
            dk.K = K; dk.rv = N; dk.list_mask = 0; dk.bb_only = 1;
            dk.kv_tier = (r.kv_resident_on && r.kv_using_res) ? 1 : 0;
            size_t max_ws = 0;
            for (int d = 0; d < 5; ++d) {
                const bool ul = r.cap_list[d] && (!is_v21 || turbo_v3::dfly_split_kv_engaged_v3(a));
                if (ul) dk.list_mask |= (1 << d);
                MlaAttnArgs ma;
                ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse;
                if (ul) { ma.mode = MLA_LIST; ma.kmax = lstride; }
                else ma.mode = MLA_CAUSAL;
                // I7: Strip unused FP16 split fields when kv_fmt != KV_FP16!
                make_graph_key_mla_fields(r.kv_fmt, xe2::esimd_enabled(), ma, g_mla_batch_invariant != 0,
                                          dk.TK[d], dk.S[d], dk.tps[d]);
                if (r.kv_fmt == KV_FP16) max_ws = std::max(max_ws, mla_workspace_bytes(ma));
                if (r.kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) {
                    MlaAttnArgs m1 = ma; m1.M = 1;
                    const int sp = std::max(mla_v2::mla_q8_choose_splits(ma), mla_v2::mla_q8_choose_splits(m1));
                    max_ws = std::max(max_ws, mla_v2::mla_q8_workspace_bytes(B, 32, sp));
                }
            }
            r.ensure_mla_ws(max_ws);
            ExecGraph* eg = nullptr;
            for (auto& e : dgraphs_)
                if (e.key == dk) { eg = e.exec.get(); break; }
            if (!eg) {
                if (dgraphs_.size() >= 12) { wait(); dgraphs_.clear(); }
                try {
                    wait();
                    sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> cg(Q().get_context(), Q().get_device());
                    cg.begin_recording(Q());
                    draft_backbone_body(a, row, K, r.d_step, dk.TK, dk.S, dk.tps);
                    cg.end_recording(Q());
                    dgraphs_.push_back(DraftGraphEntry{dk, std::make_unique<ExecGraph>(cg.finalize())});
                    ++graph_captures;
                    eg = dgraphs_.back().exec.get();
                } catch (const sycl::exception& e) {
                    fprintf(stderr, "[dfly2-graph] capture failed (%s), eager fallback\n", e.what());
                    r.graph_enabled = false;
                }
            }
            if (eg) {
                r.h_step->a = a;
                r.h_step->cap_row = row;
                r.h_step->tree_on = 0;
                h2d(r.d_step, r.h_step, sizeof(StepParams));
                Q().ext_oneapi_graph(*eg);
                ran_graph = true;
            }
        }
#endif
        if (!ran_graph) draft_backbone_body(a, row, K, nullptr, nullptr, nullptr, nullptr);
        if (N > 0) d2h(h_cand, d_cand, (size_t)K * N * 4);
        return true;
    }

    // Evaluate ONE correction + candidate scorer slot j (1..K) given previous token prev_tok.
    // Supports BOTH DFly2.1 (rank-128 logit_correction + [3200] confidence_head) and DFly2.0 (hidden_correction).
    float eval_slot_host(int j, int32_t prev_tok, int N, std::vector<float>& full_lg) {
        h_chain[0] = prev_tok;
        h2d(d_prev_one, h_chain, 4);
        embed_rows_dispatch(d_prev_one, Ec, 1);

        if (is_v21) {
            const int slot_idx = std::min(j - 1, std::max(1, lc_slots) - 1);
            const size_t h_idx = dfly_hidden_slot_index(j, sample_from_anchor);
            const auto& out_t = v21_info("dfly_logit_correction_out.weight");
            const void* out_w = v21_w("dfly_logit_correction_out.weight");
            const float* slot_scale = wf("dfly_logit_correction_slot_scale.weight");
            dfly_cat2(Hf + h_idx * HID, wf("dfly_logit_correction_hnorm.weight"),
                      Ec, wf("dfly_logit_correction_enorm.weight"), hcin, c.rms_eps);
            const hy4::TInfo& lcg_ti = v21_info("dfly_logit_correction_gate.weight");
            const xe2::ActKind lcg_ak = xe2::act_kind_for(lcg_ti.fmt);
            const uint8_t* lcg_act = nullptr;
            if (d_dfly_hcin_q8 && v21_xe2.count("dfly_logit_correction_gate.weight") != 0 &&
                xe2::pack_supported(lcg_ti.fmt, 2 * HID) && (int)lcg_ti.cols() == 2 * HID) {
                if (xe2::quantize_act_tokens_h(Q(), lcg_ak, hcin, d_dfly_hcin_q8, 1, 2 * HID)) lcg_act = d_dfly_hcin_q8;
            }
            dlin_prequant("dfly_logit_correction_gate.weight", hcin, lcg_act, lcg_ak, 2 * HID, G, 1);
            dlin_prequant("dfly_logit_correction_up.weight", hcin, lcg_act, lcg_ak, 2 * HID, U, 1);
            swiglu_h(G, U, act, (size_t)lc_len);
            dlin("dfly_logit_correction_down.weight", act, d_lc_f, 1);
            dfly_lc_conf(Hf + h_idx * HID, d_lc_f, slot_scale, slot_idx,
                         wf("dfly_confidence.weight"), wf("dfly_confidence.bias"), d_lc_h, d_conf, lc_rank, conf_with_lc);
            if (N > 0) {
                dfly_lc_cand_score(out_t.fmt, out_w, d_cand + (size_t)(j - 1) * N,
                                   d_base_cscore + (size_t)(j - 1) * N, d_lc_f, slot_scale, slot_idx, d_cscore, N, lc_rank);
                d2h(h_cscore, d_cscore, (size_t)N * 4);
                d2h(h_conf, d_conf, 4);
                wait();
            } else {
                if (!d_lc_full) d_lc_full = al<float>((size_t)c.vocab);
                lm_head_dispatch(Hf_h + h_idx * HID, r.logits, 1);
                dlin("dfly_logit_correction_out.weight", d_lc_h, d_lc_full, 1);
                dfly_lc_add_full(r.logits, d_lc_full, slot_scale, slot_idx, c.vocab);
                full_lg.resize((size_t)c.vocab);
                d2h(full_lg.data(), r.logits, (size_t)c.vocab * 4);
                d2h(h_conf, d_conf, 4);
                wait();
            }
            ++n_chain_evals;
            return h_conf[0];
        }

        const std::string pf = "model.dfly_layers.";
        const hy4::TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        const bool lm_rp = r.g.is_rp("lm_head.weight");
        dfly_cat2(Hf + (size_t)j * HID, wf(pf + "hidden_correction.hidden_norm.weight"), Ec, wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
        if (hc_fuse) {
            k_gemv_multi(mg_hc, 1);
        } else {
            r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
            r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
        }
        swiglu_h(G, U, act, (size_t)HID);
        r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
        dfly_corr(Hf + (size_t)j * HID, Dn, wf(pf + "confidence_head.proj.weight"), wf(pf + "confidence_head.proj.bias"), hc_h, d_conf);
        if (N > 0) {
            if (lm_rp) dfly_cand_score_rp((const uint8_t*)lmw, (int)lm.rows(), d_cand + (size_t)(j - 1) * N, hc_h, d_cscore, N);
            else dfly_cand_score_raw((const uint8_t*)lmw, d_cand + (size_t)(j - 1) * N, hc_h, d_cscore, N);
            d2h(h_cscore, d_cscore, (size_t)N * 4);
            d2h(h_conf, d_conf, 4);
            wait();
        } else {
            lm_head_dispatch(hc_h, r.logits, 1);
            full_lg.resize((size_t)c.vocab);
            d2h(full_lg.data(), r.logits, (size_t)c.vocab * 4);
            d2h(h_conf, d_conf, 4);
            wait();
        }
        ++n_chain_evals;
        return h_conf[0];
    }

    // Tree-8 + Early-Exit + Probabilistic-aware drafter.
    bool draft_tree(int a, int xa, int K, TreeSpec& tree, float* node_conf, float* node_reach, const SampleOpts* samp, const std::vector<int32_t>* tok_hist, std::mt19937_64* rng,
                    std::vector<SparseDist>* node_qdist, float early_cut, bool enable_tree, const std::function<double(float)>& pcal_fn) {
        const double t0 = now_s();
        int N = 0;
        if (!run_block_backbone(a, xa, K, N)) return false;
        const bool prob_mode = samp != nullptr && (!samp->greedy() || samp->penalties());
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
            int sibling_rank = 0;  // 0 = primary (q1), 1 = secondary alt (q2 = q1 | != y1)
        };
        std::vector<Cand> frontier;
        std::vector<Cand> deferred_alt;  // I13: Hold secondary candidate y2 until primary y1 is committed to tree!
        std::vector<float> full_lg;
        std::vector<int32_t> branch_hist;
        auto expand = [&](int u) {
            const int d_next = (int)tree.depth[u] + 1;
            if (d_next > K) return;
            const float cf = eval_slot_host(d_next, tree.tok[u], N, full_lg);
            const double p_acc = std::clamp(pcal_fn(cf), 0.02, 0.995);
            const float r_u = node_reach[u];
            if (!prob_mode) {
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
                frontier.push_back({u, d_next, id1, cf, r1, {}, 0});
                if (enable_tree && id2 >= 0 && id2 != id1) {
                    const double gap = std::max(0.0, (double)(s1 - s2));
                    const double ratio2 = std::exp(-gap);
                    const double p2 = std::min({1.0 - p_acc, p_acc * ratio2 * 0.85, p_acc * 0.99});
                    if (p2 > 0.05) {
                        deferred_alt.push_back({u, d_next, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}, 1});
                    }
                }
            } else {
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
                frontier.push_back({u, d_next, y1, cf, r1, q1, 0});
                if (enable_tree && q1.size() >= 2) {
                    SparseDist q2;
                    double z2 = 0.0;
                    for (const auto& kv : q1)
                        if (kv.first != y1) z2 += kv.second;
                    if (z2 > 0.08) {
                        q2.reserve(q1.size() - 1);
                        for (const auto& kv : q1)
                            if (kv.first != y1) q2.push_back({kv.first, kv.second / z2});
                        const int32_t y2 = sample_from_dist(q2, *rng);
                        // I13: Cap p2 < p_acc AND defer y2 until y1 is added to tree so y1 (q1) is ALWAYS
                        // verified strictly BEFORE y2 (q2 = q1 | != y1) in SpecInfer sequential rejection!
                        const double p2 = std::min({1.0 - p_acc, z2 * 0.75, p_acc * 0.99});
                        if (p2 > 0.05) {
                            deferred_alt.push_back({u, d_next, y2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), std::move(q2), 1});
                        }
                    }
                }
            }
        };

        expand(0);
        const int max_nodes = std::min(K + 1, DFLY_BMAX);
        while (tree.M < max_nodes && !frontier.empty()) {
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
            // I13: Unlock deferred sibling y2 ONLY AFTER its primary sibling y1 is committed to tree!
            if (chosen.sibling_rank == 0 && !deferred_alt.empty()) {
                for (auto it = deferred_alt.begin(); it != deferred_alt.end(); ) {
                    if (it->parent == chosen.parent && it->depth == chosen.depth) {
                        frontier.push_back(std::move(*it));
                        it = deferred_alt.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) {
                expand(idx);
            }
        }
        tree.build_anc();
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }

    // Legacy linear-only draft (kept for direct unit tests / comparisons)
    bool draft(int a, int xa, int K, int* y, float* conf) {
        if (!can_draft(a, K)) return false;
        const double t0 = now_s();
        const int B = (is_v21 && sample_from_anchor) ? K : (K + 1);
        if (is_v21 && sample_from_anchor) ++r.dfly_b_eq_k_calls;
        const int row = a - 1 - r.cap_p0;
        h_bids[0] = xa;
        for (int i = 1; i < B; ++i) h_bids[i] = mask_id;
        h2d(d_bids, h_bids, B * 4);
        h2d(d_chain, h_bids, 4);

        bool ran_graph = false;
#if HY4S_HAS_GRAPH
        if (r.graph_enabled && !r.prof2 && !r.dump && !r.tap) {
            DraftGraphKey dk;
            dk.K = K; dk.rv = std::min(rv, 1024); dk.list_mask = 0; dk.bb_only = 0;
            dk.kv_tier = (r.kv_resident_on && r.kv_using_res) ? 1 : 0;
            size_t max_ws = 0;
            for (int d = 0; d < 5; ++d) {
                const bool ul = r.cap_list[d] && (!is_v21 || turbo_v3::dfly_split_kv_engaged_v3(a));
                if (ul) dk.list_mask |= (1 << d);
                MlaAttnArgs ma;
                ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse;
                if (ul) { ma.mode = MLA_LIST; ma.kmax = lstride; }
                else ma.mode = MLA_CAUSAL;
                make_graph_key_mla_fields(r.kv_fmt, xe2::esimd_enabled(), ma, g_mla_batch_invariant != 0,
                                          dk.TK[d], dk.S[d], dk.tps[d]);
                if (r.kv_fmt == KV_FP16) max_ws = std::max(max_ws, mla_workspace_bytes(ma));
                if (r.kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) {
                    MlaAttnArgs m1 = ma; m1.M = 1;
                    const int sp = std::max(mla_v2::mla_q8_choose_splits(ma), mla_v2::mla_q8_choose_splits(m1));
                    max_ws = std::max(max_ws, mla_v2::mla_q8_workspace_bytes(B, 32, sp));
                }
            }
            r.ensure_mla_ws(max_ws);
            ExecGraph* eg = nullptr;
            for (auto& e : dgraphs_)
                if (e.key == dk) { eg = e.exec.get(); break; }
            if (!eg) {
                if (dgraphs_.size() >= 12) { wait(); dgraphs_.clear(); }
                try {
                    wait();
                    sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> cg(Q().get_context(), Q().get_device());
                    cg.begin_recording(Q());
                    draft_body(a, row, K, r.d_step, dk.TK, dk.S, dk.tps);
                    cg.end_recording(Q());
                    dgraphs_.push_back(DraftGraphEntry{dk, std::make_unique<ExecGraph>(cg.finalize())});
                    ++graph_captures;
                    eg = dgraphs_.back().exec.get();
                } catch (const sycl::exception& e) {
                    fprintf(stderr, "[dfly2-graph] capture failed (%s), eager fallback\n", e.what());
                    r.graph_enabled = false;
                }
            }
            if (eg) {
                r.h_step->a = a;
                r.h_step->cap_row = row;
                r.h_step->tree_on = 0;
                h2d(r.d_step, r.h_step, sizeof(StepParams));
                Q().ext_oneapi_graph(*eg);
                ran_graph = true;
            }
        }
#endif
        if (!ran_graph) draft_body(a, row, K, nullptr, nullptr, nullptr, nullptr);

        // Keep K + 1 (not B!) so all K draft tokens y[1..K] & conf[1..K] are copied back when B == K!
        d2h(h_chain, d_chain, (K + 1) * 4);
        d2h(h_conf, d_conf, (K + 1) * 4);
        wait();
        for (int j = 1; j <= K; ++j) {
            y[j] = h_chain[j];
            conf[j] = h_conf[j];
        }
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }
};

}  // namespace hy4s
