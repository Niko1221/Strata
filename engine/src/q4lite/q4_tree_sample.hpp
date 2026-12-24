// src/q4lite/q4_tree_sample.hpp - Pure-C++ lossless stochastic multi-child tree verification
// and opt-in tree width parsing for strata-q4-lite (no CUDA headers; directly CPU unit-testable).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::q4lite {

// Speculative SAMPLING parameters (also greedy with penalties): shared between linear and tree paths.
struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

namespace tree_sample_detail {

struct Dist {
    int n = 0;
    int idx[64] = {};
    double pr[64] = {};   // normalised after the cuts

    double prob_of(int t) const {
        for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i];
        return 0.0;
    }

    int draw(std::mt19937_64& rng, int skip = -1) const {
        double z = 0.0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0.0) return idx[0];
        double r = std::uniform_real_distribution<double>(0.0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0.0) return idx[i];
        }
        return last;
    }
};

inline void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0.0f ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// Exact candidate distribution matching q4_serve.hpp pick() (same tie rules, same cuts);
// greedy (temperature <= 0): point mass on the first maximum after penalties.
inline void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq,
                      std::vector<float>& copy, std::vector<int>& scratch, Dist& d) {
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1;
        d.idx[0] = best;
        d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) {
            val[p] = val[p - 1];
            d.idx[p] = d.idx[p - 1];
            --p;
        }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0.0;
    for (int i = 0; i < n; ++i) {
        d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature);
        z += d.pr[i];
    }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0.0;
    if (q.top_p < 1.0f) {
        for (int i = 0; i < cut; ++i) {
            acc += d.pr[i] / z;
            if (acc >= q.top_p) {
                cut = i + 1;
                break;
            }
        }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

}  // namespace tree_sample_detail

// Parse STRATA_Q4_TREE value string:
//   null / "" / "0" / "off" / "false" / "no" -> 0 (disabled)
//   "1" / "on" / "true" / "yes"              -> 16 (enabled, full 16-node adaptive tree)
//   integer N >= 2                           -> clamped to [2, 16]
//   anything else                            -> 0 (disabled)
inline int parse_q4_tree_width(const char* raw) {
    if (!raw || !raw[0]) return 0;
    if (raw[0] == '0' && raw[1] == '\0') return 0;
    if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "OFF") == 0 ||
        std::strcmp(raw, "false") == 0 || std::strcmp(raw, "FALSE") == 0 ||
        std::strcmp(raw, "no") == 0 || std::strcmp(raw, "NO") == 0) {
        return 0;
    }
    if (std::strcmp(raw, "on") == 0 || std::strcmp(raw, "ON") == 0 ||
        std::strcmp(raw, "true") == 0 || std::strcmp(raw, "TRUE") == 0 ||
        std::strcmp(raw, "yes") == 0 || std::strcmp(raw, "YES") == 0) {
        return 16;
    }
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || v <= 0) return 0;
    if (v == 1) return 16;
    return static_cast<int>(std::min<long>(16L, std::max<long>(2L, v)));
}

// Compute the exact input tokens fed into committed positions pos0 .. pos0 + keep - 1
// (slot 0 = anchor_tok, slots 1..keep-1 = accepted_toks[0..keep-2]) for PLE context advancement.
inline void q4_tree_fed_tokens(int32_t anchor_tok, const int32_t* accepted_toks, int keep, int32_t* fed_out) {
    if (keep <= 0 || !fed_out) return;
    fed_out[0] = anchor_tok;
    for (int i = 1; i < keep; ++i) fed_out[i] = accepted_toks[i - 1];
}

// Exact lossless multi-child stochastic tree verification (also exact greedy with penalties when temp <= 0).
//
// At node u (starting at root 0), builds the exact target distribution p(. | u) from win_lg[u][0..V-1]
// using the exact ancestor-path history `seq + [tok(s_1), ..., tok(u)]` (so sibling branches never leak
// into penalty counts), draws ONE token y ~ p(. | u), and advances to a matching child v of u
// (h_parent[v] == u && h_tokens[v] == y) if present; otherwise stops and emits y as the bonus token.
//
// Because each emitted token is drawn directly from the exact conditional target distribution p(. | path),
// the joint distribution of the output sequence is mathematically identical to plain T=1 target sampling,
// while acceptance at any branching node equals sum_{v in distinct_children(u)} p(tok(v) | u).
//
// Outputs:
//   keep_out            : number of committed tree positions in [1, N]
//   win_slots_out[0..k) : committed slot indices starting at 0
//   accepted_out[0..k)  : emitted tokens (accepted drafts followed by the bonus token at k-1)
inline void spec_accept_tree_sampled_host(const float* win_lg, int N, int V,
                                          const int32_t* h_tokens, const int32_t* h_parent,
                                          const SpecSampling& sp, const std::vector<int>& seq,
                                          std::mt19937_64& rng,
                                          std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                                          int& keep_out, int32_t* win_slots_out, int32_t* accepted_out) {
    if (N < 1 || V < 1 || !win_lg || !h_tokens || !h_parent || !win_slots_out || !accepted_out) {
        keep_out = 0;
        return;
    }
    // Precompute static subtree heights so if a tree ever contains duplicate sibling tokens,
    // tie-breaking depends only on static topology (preserving exact losslessness) and prefers
    // the deeper branch.
    int sub_height[16] = {};
    const int lim = std::min(N, 16);
    for (int u = lim - 1; u >= 0; --u) {
        int h = 1;
        for (int v = u + 1; v < lim; ++v) {
            if (h_parent[v] == u && 1 + sub_height[v] > h) h = 1 + sub_height[v];
        }
        sub_height[u] = h;
    }

    tree_sample_detail::Dist dist;
    hist = seq;
    int cur = 0;
    int k = 0;
    while (cur >= 0 && cur < lim && k < lim) {
        tree_sample_detail::make_dist(win_lg + static_cast<size_t>(cur) * static_cast<size_t>(V),
                                      V, sp, hist, copy, scratch, dist);
        const int y = dist.draw(rng);
        win_slots_out[k] = cur;
        accepted_out[k] = y;
        ++k;

        int next_u = -1;
        int best_h = -1;
        for (int v = cur + 1; v < lim; ++v) {
            if (h_parent[v] == cur && h_tokens[v] == y) {
                if (sub_height[v] > best_h) {
                    best_h = sub_height[v];
                    next_u = v;
                }
            }
        }
        if (next_u < 0 || k >= lim) break;
        hist.push_back(y);
        cur = next_u;
    }
    keep_out = k;
}

}  // namespace strata::q4lite
