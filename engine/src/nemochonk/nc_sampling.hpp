// engine/src/nemochonk/nc_sampling.hpp - Token sampler (temperature / top_p / min_p / top_k) for NemoChonk decoding.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    float max_l = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over the 262k vocab
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
    }
    if (cands.empty()) { set_greedy(); return; }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

}  // namespace strata::nemochonk
