// src/museglimmer/muse_sampling.hpp - host-only Muse sampling and speculative verification (extracted from
// muse_engine.cu in the merge of cobra91/Strata-DualGPU #55, @aiordanescu).  The serve loop and DFlash use the
// same sampler, including penalties, truncation and seeding; the standalone gate is
//   c++ -std=c++17 -O2 -DSTRATA_TEST_MUSE_CUDA_SAMPLER -Iengine/include engine/tests/muse_sampling.cpp -o /tmp/muse_sampling && /tmp/muse_sampling
#pragma once

#include "strata/qwen35/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace strata::museglimmer {

using strata::qwen35::Sampling;

/// The qwen35 engine's sampler (src/qwen35/q36_engine.cu, sample()): penalties, greedy at temperature 0, else
/// top-k / min-p / top-p (retaining the full vocabulary when top_k <= 0), drawn with the request's seed.
inline int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : (int) lg.size(), (int) lg.size()));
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
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

/// A verifier call may forward the anchor plus drafts, never past the context.
inline int draft_budget(int limit, int remaining, int context_room) {
    return std::max(1, std::min(limit, std::min(remaining, context_room)));
}

// ids[0] is an already emitted anchor and is included in history.
// scores[j] predicts ids[j+1]. Each visited row samples from the target,
// regardless of the draft distribution. A miss is the next anchor, not a
// reason to sample that row again. Never consume RNG past a miss or EOS.
struct VerifiedPrefix {
    int keep = 1;
    int pending = -1;
};

inline VerifiedPrefix verify_prefix(const std::vector<int>& ids, const float* scores, int vocab,
                                    const Sampling& sampling, const std::vector<int32_t>& history,
                                    std::mt19937_64& rng, int eos, int eot = -1) {
    VerifiedPrefix result;
    std::vector<int32_t> hist;
    if (sampling.last_n != 0) {
        const size_t n = sampling.last_n < 0 ? history.size() :
                         std::min(history.size(), (size_t) sampling.last_n);
        hist.assign(history.end() - n, history.end());
    }
    std::vector<float> row;
    for (size_t i = 1; i < ids.size(); ++i) {
        const float* begin = scores + (i - 1) * vocab;
        // Leave a bad row for the ordinary nonfinite check in the serve loop.
        if (!std::all_of(begin, begin + vocab, [](float x) { return std::isfinite(x); })) break;
        row.assign(begin, begin + vocab);
        const int id = sample(row, sampling, hist, rng);
        if (id != ids[i]) {
            result.pending = id;
            break;
        }
        ++result.keep;
        if ((eos >= 0 && id == eos) || (eot >= 0 && id == eot)) break;
        if (sampling.last_n != 0) hist.push_back(id);
    }
    return result;
}

// A speculative write can evict old rows even when none of the proposals
// survive. Track the physical high water separately from the logical end.
struct DraftSpan {
    int end = 0;
    int written = 0;

    void record(int exclusive_end) { written = std::max(written, exclusive_end); }

    // Deliberate alternative ordering rule for the window bound, kept for the rewind policy.
    int required_oldest(int target_oldest, int first_query, int window, int ring) const {
        const int oldest = std::max(0, written - ring);
        return std::max(0, first_query + 1 - window) < oldest
            ? std::max(target_oldest, oldest) : target_oldest;
    }

    // Prefill only projects target features into the draft ring. The first
    // draft attention query comes after the entire new prompt, so the
    // prompt suffix may refill rows that were lost to mask writes.
    int rewind(int prefix, int first_query, int window, int ring) {
        const int oldest = std::max(0, written - ring);
        if (prefix <= 0 || prefix > end || prefix > first_query ||
            std::max(0, first_query + 1 - window) < oldest) {
            written = 0;
            prefix = 0;
        }
        return end = prefix;
    }
};

}  // namespace strata::museglimmer
