// engine/src/glimmer/metal/glimmer_metal_sampling.h
// Whole-vocabulary scans for the CPU sampler of the Metal engine. Each gives the result of the plain loop, but without
// a comparison branch, an exponential and a logarithm for every entry.
#pragma once

#include "glimmer_suffix.hpp" // exp_race_u

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::glimmer::metal {

constexpr int kRowBlock = 32; // entries per vectorized step

// Largest non-NaN value of a logit row, -inf if there is none.
inline float logit_row_max(const float* lg, int n) noexcept {
    float m[kRowBlock];
    std::fill(m, m + kRowBlock, -std::numeric_limits<float>::infinity());
    int v = 0;
    for (; v + kRowBlock <= n; v += kRowBlock) {
        for (int j = 0; j < kRowBlock; ++j) m[j] = lg[v + j] > m[j] ? lg[v + j] : m[j];
    }
    for (; v < n; ++v) m[0] = lg[v] > m[0] ? lg[v] : m[0];
    return *std::max_element(m, m + kRowBlock);
}

// The k largest entries that are >= min_thresh, largest first, lower id first on a tie. NaN never qualifies.
// Candidates gather in `out`. Whenever 4k are in, only the best k stay and the worst of them becomes the new limit, so
// that soon most blocks are ruled out by one vectorized comparison.
inline void logit_row_top_k(const float* lg, int n, int k, float min_thresh, std::vector<std::pair<float, int32_t>>& out) {
    const auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    const size_t keep = static_cast<size_t>(std::min(k, n));
    const size_t full = std::min(4 * keep, static_cast<size_t>(n));
    out.resize(full + kRowBlock);
    size_t m = 0; // candidates in `out`
    float limit = min_thresh;
    const auto cut = [&] {
        std::nth_element(out.begin(), out.begin() + (keep - 1), out.begin() + m, better);
        m = keep;
        limit = out[keep - 1].first;
    };
    for (int b = 0; b < n; b += kRowBlock) {
        const int e = std::min(n, b + kRowBlock);
        int hit = 0;
        for (int v = b; v < e; ++v) hit |= static_cast<int>(lg[v] >= limit);
        if (hit == 0) continue;
        for (int v = b; v < e; ++v) {
            out[m] = {lg[v], static_cast<int32_t>(v)};
            m += static_cast<size_t>(lg[v] >= limit); // a rejected entry is overwritten by the next one
        }
        if (m >= full && m > keep) cut();
    }
    if (m > keep) cut();
    out.resize(m);
    std::sort(out.begin(), out.end(), better);
}

// Exponential race over softmax(lg * inv_t) restricted to lg >= min_thresh: the token with the largest ln(u) / p,
// lowest id on a tie. max_v is the finite maximum of the row. The softmax normalizer scales every score alike and is
// left out. ln(u) <= u - 1, so an entry can beat the best score so far only if 1 - u < -best * p. With p bounded by
// the largest logit of the block, the hash alone rules out all but a few hundred entries.
inline int32_t exp_race_draw_row(const float* lg, int n, float max_v, float inv_t, float min_thresh,
                                 uint64_t seed, uint64_t abs_pos) noexcept {
    int32_t best_id = 0;
    double best = -1e300;
    for (int b = 0; b < n; b += kRowBlock) {
        const int e = std::min(n, b + kRowBlock);
        const float top = logit_row_max(lg + b, e - b);
        if (top < min_thresh) continue;
        // 1 + 1e-6 covers the rounding of exp and log, 4e-16 that of 1.0 - reach.
        const double reach = -best * static_cast<double>(std::exp((top - max_v) * inv_t)) * (1.0 + 1e-6) + 4e-16;
        for (int v = b; v < e; ++v) {
            const double u = exp_race_u(seed, abs_pos, static_cast<uint32_t>(v));
            if (u <= 1.0 - reach || !(lg[v] >= min_thresh)) continue; // the second test also skips NaN
            const double p = static_cast<double>(std::exp((lg[v] - max_v) * inv_t));
            if (p <= 0.0) continue;
            const double score = std::log(u) / p;
            if (score > best) {
                best = score;
                best_id = v;
            }
        }
    }
    return best_id;
}

} // namespace strata::glimmer::metal
