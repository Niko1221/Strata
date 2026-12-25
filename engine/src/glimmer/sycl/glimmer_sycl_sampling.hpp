#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::glimmer::sycl_sampling {
struct Candidate {
    int id;
    float p;
};

inline bool descending(const Candidate& a, const Candidate& b) {
    return a.p > b.p;
}

// Keep an extra logit to detect ties at the top-k boundary. The temperature
// transform is monotone for a finite positive reciprocal temperature. If it
// creates a tie, preserve the full selection's ordering and seeded RNG stream.
inline bool shortlist(const float* logits, int vocab, int k, float inv_t,
                      std::vector<Candidate>& out) {
    if (k <= 0 || k > 256 || k >= vocab || !(inv_t > 0) || !std::isfinite(inv_t)) return false;
    out.resize(k + 1);
    for (int i = 0; i <= k; ++i) {
        if (!std::isfinite(logits[i])) return false;
        out[i] = {i, logits[i]};
    }
    std::make_heap(out.begin(), out.end(), descending);
    for (int i = k + 1; i < vocab; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x)) return false;
        if (x <= out.front().p) continue;
        std::pop_heap(out.begin(), out.end(), descending);
        out.back() = {i, x};
        std::push_heap(out.begin(), out.end(), descending);
    }
    std::sort_heap(out.begin(), out.end(), descending);
    const float max_l = out.front().p;
    for (int i = 0; i <= k; ++i) {
        out[i].p = (out[i].p - max_l) * inv_t;
        if (i && !(out[i].p < out[i - 1].p)) return false;
    }
    out.pop_back();
    return true;
}

inline std::vector<Candidate> select_logits(const float* logits, int vocab, int k, float inv_t) {
    std::vector<Candidate> out;
    if (shortlist(logits, vocab, k, inv_t, out)) return out;
    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);
    out.resize(vocab);
    for (int i = 0; i < vocab; ++i) out[i] = {i, (logits[i] - max_l) * inv_t};
    if (k > 0 && k < vocab) {
        std::nth_element(out.begin(), out.begin() + k, out.end(), descending);
        out.resize(k);
    }
    std::sort(out.begin(), out.end(), descending);
    return out;
}
} // namespace strata::glimmer::sycl_sampling
