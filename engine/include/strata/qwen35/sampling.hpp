#pragma once
// The qwen35 engine's host sampler settings and the repeat / frequency / presence penalties, header-only so a unit test
// (src/qwen35/sampling_test.cpp) can run them without a GPU.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

#include "strata/kernels/sampler.hpp"   // penalty_counts_prompt (declarations only; no GPU needed)

namespace strata::qwen35 {

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

/// The penalties on the logit row `lg` for the tokens of the last `s.last_n` (all when < 0) history tokens.  A row can be
/// shorter than the vocabulary (the MTP draft head picks among the first N token ids only, --draft-vocab N): a history
/// token that is not in the row (id < 0 or >= lg.size()) is not in it and takes no penalty - it used to index past the
/// row (#3911).
inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
}

/// #4590: the history the penalties start from for one request.  By default only the current reply counts: the history starts
/// at the last prompt token (the one the first decode step feeds in) and grows with the tokens written, so the prompt's own
/// numbers and a quoted earlier answer are not penalised.  `counts_prompt` (STRATA_PENALTY_PROMPT=1) is the old window, the
/// whole prompt.  Same window as src/program/generate.cpp.
inline std::vector<int32_t> penalty_history_start(const std::vector<int32_t>& prompt, bool counts_prompt) {
    if (counts_prompt || prompt.empty()) return prompt;
    return std::vector<int32_t>(1, prompt.back());
}

/// A sampled request that drafts (adapted from storm-ace/Strata f74984a171, MIT: most of sample_spec() and the Judge interface of spec_step() are storm-ace's): the sampled token for a row a draft proposed `draft` for (speculative
/// sampling with a one-token draft): the draft is kept with the probability p(draft) of the distribution `sample` draws
/// from, else the token is drawn from that distribution without the draft.  The result has exactly `sample`'s
/// distribution (not its random stream); it returns `draft` when kept.
inline int sample_spec(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng, int draft) {
    apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0, pd = 0;
    size_t di = keep;
    for (size_t i = 0; i < keep; ++i) {
        tot += p[i];
        if (idx[i] == draft) { pd = p[i]; di = i; }
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (di < keep && u01(rng) < pd / tot) return draft;
    const double rest = tot - pd;   // the rest of the distribution, the draft left out
    if (rest <= 0) return draft;    // (only the draft has weight: kept above, here for rounding)
    std::uniform_real_distribution<double> u(0.0, rest);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if (i == di) continue;
        if ((r -= p[i]) <= 0) return idx[i];
    }
    for (size_t i = keep; i-- > 0;)
        if (i != di) return idx[i];
    return draft;
}

}  // namespace strata::qwen35
