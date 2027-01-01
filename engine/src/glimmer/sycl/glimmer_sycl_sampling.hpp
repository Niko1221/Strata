#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace strata::glimmer::sycl_sampling {
struct Candidate {
    int id;
    float p;
};

inline bool descending(const Candidate& a, const Candidate& b) {
    return a.p > b.p;
}

inline bool descending_tie(const Candidate& a, const Candidate& b) {
    return a.p > b.p || (a.p == b.p && a.id < b.id);
}

// Vectorized 32-wide row maximum (ignores NaN; returns -inf if none).
inline float logit_row_max(const float* lg, int n) noexcept {
    constexpr int kBlk = 32;
    float m[kBlk];
    std::fill(m, m + kBlk, -std::numeric_limits<float>::infinity());
    int v = 0;
    for (; v + kBlk <= n; v += kBlk) {
        for (int j = 0; j < kBlk; ++j) m[j] = lg[v + j] > m[j] ? lg[v + j] : m[j];
    }
    for (; v < n; ++v) m[0] = lg[v] > m[0] ? lg[v] : m[0];
    return *std::max_element(m, m + kBlk);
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
    const float max_l = logit_row_max(logits, vocab);
    out.resize(vocab);
    for (int i = 0; i < vocab; ++i) out[i] = {i, (logits[i] - max_l) * inv_t};
    if (k > 0 && k < vocab) {
        std::nth_element(out.begin(), out.begin() + k, out.end(), descending);
        out.resize(k);
    }
    std::sort(out.begin(), out.end(), descending);
    return out;
}

// Block-skipping exact top-k scan for arbitrary k >= 1 (eliminates O(V log V) sort on 202k vocab).
inline void top_k_fast(const float* lg, int n, int k, float min_thresh, std::vector<Candidate>& out) {
    constexpr int kBlk = 32;
    const size_t keep = static_cast<size_t>(std::min(k, n));
    const size_t full = std::min(4 * keep, static_cast<size_t>(n));
    out.resize(full + kBlk);
    size_t m = 0;
    float limit = min_thresh;
    const auto cut = [&] {
        std::nth_element(out.begin(), out.begin() + (keep - 1), out.begin() + m, descending_tie);
        m = keep;
        limit = out[keep - 1].p;
    };
    for (int b = 0; b < n; b += kBlk) {
        const int e = std::min(n, b + kBlk);
        int hit = 0;
        for (int v = b; v < e; ++v) hit |= static_cast<int>(lg[v] >= limit);
        if (hit == 0) continue;
        for (int v = b; v < e; ++v) {
            out[m] = {v, lg[v]};
            m += static_cast<size_t>(lg[v] >= limit);
        }
        if (m >= full && m > keep) cut();
    }
    if (m > keep) cut();
    out.resize(m);
    std::sort(out.begin(), out.end(), descending_tie);
}

// Fast exact filtered probability builder for 202k vocabulary (avoids O(V log V) full-vocab sort!).
// Populates `out` with normalized surviving (id, prob) pairs (sorted descending when top_p/top_k active).
inline void filter_distribution_fast(const float* logits, int vocab, float temperature,
                                     int top_k, float top_p, float min_p,
                                     std::vector<Candidate>& out) {
    out.clear();
    if (vocab <= 0) return;
    const float inv_t = 1.0f / std::max(1e-5f, temperature);
    const float max_l = logit_row_max(logits, vocab);
    if (!std::isfinite(max_l)) {
        out.push_back({0, 1.0f});
        return;
    }
    const bool has_top_k = (top_k > 0 && top_k < vocab);
    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    const float min_thresh = (min_p > 0.0f)
                                 ? (max_l + std::log(std::max(min_p, 1e-30f)) / inv_t)
                                 : -std::numeric_limits<float>::infinity();

    // Fast zero-sort O(V) path when neither top_k nor top_p truncation is needed.
    if (!has_top_k && !has_top_p) {
        double sum = 0.0;
        out.reserve(min_p > 0.0f ? 256u : static_cast<size_t>(vocab));
        for (int v = 0; v < vocab; ++v) {
            const float x = logits[v];
            if (!(x >= min_thresh)) continue;
            const float e = std::exp((x - max_l) * inv_t);
            if (e > 0.0f) {
                out.push_back({v, e});
                sum += static_cast<double>(e);
            }
        }
        if (out.empty() || sum <= 0.0) {
            int best = static_cast<int>(std::find(logits, logits + vocab, max_l) - logits);
            out.assign(1, {best < vocab ? best : 0, 1.0f});
            return;
        }
        const double inv_sum = 1.0 / sum;
        for (auto& c : out) c.p = static_cast<float>(static_cast<double>(c.p) * inv_sum);
        return;
    }

    double total_sum = 0.0;
    bool exact_total_sum = false;
    if (has_top_k) {
        top_k_fast(logits, vocab, top_k, min_thresh, out);
        if (out.empty()) {
            int best = static_cast<int>(std::find(logits, logits + vocab, max_l) - logits);
            out.assign(1, {best < vocab ? best : 0, 1.0f});
            return;
        }
        for (auto& c : out) {
            c.p = std::exp((c.p - max_l) * inv_t);
            total_sum += static_cast<double>(c.p);
        }
        exact_total_sum = true;
    } else {
        // Exact two-tier pre-filter: tokens within 12 scaled logits of max_l (~6.1e-6 relative weight).
        const float fast_thresh = std::max(min_thresh, max_l - 12.0f / inv_t);
        out.reserve(256);
        double fast_sum = 0.0;
        for (int v = 0; v < vocab; ++v) {
            const float x = logits[v];
            if (!(x >= min_thresh)) continue;
            const double pv = static_cast<double>(std::exp((x - max_l) * inv_t));
            total_sum += pv;
            if (x >= fast_thresh) {
                out.push_back({v, static_cast<float>(pv)});
                fast_sum += pv;
            }
        }
        exact_total_sum = (total_sum > 0.0) &&
                          (fast_sum >= std::min(1.0, static_cast<double>(top_p) + 1e-6) * total_sum);
        if (!exact_total_sum) {
            out.clear();
            out.reserve(static_cast<size_t>(vocab));
            total_sum = 0.0;
            for (int v = 0; v < vocab; ++v) {
                const float x = logits[v];
                if (!(x >= min_thresh)) continue;
                const float pv = std::exp((x - max_l) * inv_t);
                out.push_back({v, pv});
                total_sum += static_cast<double>(pv);
            }
            exact_total_sum = true;
        }
        if (out.empty() || total_sum <= 0.0) {
            int best = static_cast<int>(std::find(logits, logits + vocab, max_l) - logits);
            out.assign(1, {best < vocab ? best : 0, 1.0f});
            return;
        }
        std::sort(out.begin(), out.end(), descending_tie);
    }

    const double inv_sum = 1.0 / std::max(total_sum, 1e-30);
    for (auto& c : out) c.p = static_cast<float>(static_cast<double>(c.p) * inv_sum);

    if (min_p > 0.0f && !out.empty()) {
        const float thresh = min_p * out[0].p;
        size_t keep = 1;
        while (keep < out.size() && out[keep].p >= thresh) ++keep;
        out.resize(keep);
    }
    if (has_top_p && !out.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < out.size(); ++keep) {
            cum += static_cast<double>(out[keep].p);
            if (cum >= static_cast<double>(top_p)) { ++keep; break; }
        }
        out.resize(std::max<size_t>(1, keep));
    }
    double final_sum = 0.0;
    for (const auto& c : out) final_sum += static_cast<double>(c.p);
    const double inv_f = 1.0 / std::max(final_sum, 1e-30);
    for (auto& c : out) c.p = static_cast<float>(static_cast<double>(c.p) * inv_f);
}

inline int32_t sample_fast(const float* logits, int vocab, float temperature,
                           int top_k, float top_p, float min_p, std::mt19937_64& rng) {
    if (temperature <= 0.0f) {
        const float max_l = logit_row_max(logits, vocab);
        if (max_l == -std::numeric_limits<float>::infinity()) return 0;
        return static_cast<int32_t>(std::find(logits, logits + vocab, max_l) - logits);
    }
    thread_local std::vector<Candidate> cands;
    filter_distribution_fast(logits, vocab, temperature, top_k, top_p, min_p, cands);
    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += static_cast<double>(c.p);
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += static_cast<double>(c.p);
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}
} // namespace strata::glimmer::sycl_sampling
