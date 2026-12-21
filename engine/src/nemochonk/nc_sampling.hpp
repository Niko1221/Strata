// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Draw a fresh 64-bit random seed for --serve / --port requests that omit an explicit `seed`.
// Mixes std::random_device with steady_clock and a monotonic counter via SplitMix64 so
// rapid consecutive requests never collide even if std::random_device is 32-bit or coarse.
inline uint64_t nc_random_seed() {
    static std::atomic<uint64_t> counter{0};
    uint64_t x = 0;
    try {
        std::random_device rd;
        x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    const uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    x ^= t ^ (seq * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

#ifdef NC_SAMPLING_AVX2
bool nc_cpu_has_avx2() noexcept;
float nc_sampling_max_avx2(const float* logits, int V) noexcept;
int nc_sampling_filter_avx2(const float* logits, int V, float cut, int* ids) noexcept;
#endif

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

inline void nc_sampling_dist_from_cands(std::vector<std::pair<float, int>>& cands,
                                        const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    if (cands.empty()) {
        d.ids.assign(1, 0);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
        return;
    }
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
    };
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) {
        std::partial_sort(cands.begin(), cands.begin() + sp.top_k, cands.end(), cmp);
        cands.resize((size_t)sp.top_k);
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    const float max_l = cands[0].first;
    const float inv_t = 1.0f / sp.temp;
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
#ifdef NC_SAMPLING_AVX2
    const bool avx2 = V >= 8 && nc_cpu_has_avx2();
    if (avx2) max_l = nc_sampling_max_avx2(logits, V);
    else
#endif
    for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

    const bool use_min_p = (sp.min_p > 0.0f && sp.min_p < 1.0f);
    auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::vector<std::pair<float, int>> cands;
    if (sp.top_k > 0 && !use_min_p && sp.top_k < V / 4) {
        // top_k with no min_p cut: sorting the whole vocab is not needed. Keep the k best logits in a min-heap
        // with one pass over V (O(V) compares, O(k) memory) and sort only those k. Ids enter the heap in increasing
        // order and an equal logit never replaces the root, so ties go to the lower id (same order as `better`).
        const size_t k = (size_t)sp.top_k;
        cands.reserve(k);
        auto sift_down = [&](size_t pos) {
            while (true) {
                const size_t l = 2 * pos + 1;
                if (l >= k) break;
                const size_t r = l + 1;
                const size_t worst = (r < k && better(cands[l], cands[r])) ? r : l;
                if (better(cands[pos], cands[worst])) {
                    std::swap(cands[pos], cands[worst]);
                    pos = worst;
                } else {
                    break;
                }
            }
        };
        int i = 0;
        for (; i < V && cands.size() < k; ++i) {
            if (logits[i] >= -1e30f) cands.push_back({logits[i], i});
        }
        if (cands.size() == k) {
            for (size_t p = k / 2; p > 0; --p) sift_down(p - 1);
            float worst_l = cands[0].first;
            for (; i < V; ++i) {
                const float v = logits[i];
                if (v > worst_l) {
                    cands[0] = {v, i};
                    sift_down(0);
                    worst_l = cands[0].first;
                }
            }
        }
        if (cands.empty()) { set_greedy(); return; }
        std::sort(cands.begin(), cands.end(), better);
    } else if (use_min_p) {
        const float min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
#ifdef NC_SAMPLING_AVX2
        if (avx2) {
            // Bound the scratch space independently of vocabulary size. Candidate
            // order is significant for tied logits when the sort is unstable.
            constexpr int block = 1024;
            int ids[block];
            for (int i = 0; i < V; ) {
                const int n = std::min(block, V - i);
                const int count = nc_sampling_filter_avx2(logits + i, n, min_logit_cut, ids);
                for (int j = 0; j < count; ++j) cands.push_back({logits[i + ids[j]], i + ids[j]});
                i += n;
            }
        } else
#endif
        {
            cands.reserve(256);
            for (int i = 0; i < V; ++i) {
                if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
            }
        }
    } else if (sp.top_k > 0 && sp.top_k < V) {
        // Fast pre-pass: collect tokens within exp(-16) of max; if >= top_k survive, all top-k are exact.
        const float fast_cut = max_l - 16.0f * sp.temp;
        cands.reserve((size_t)std::min(V, std::max(sp.top_k * 8, 256)));
        for (int i = 0; i < V; ++i) {
            if (logits[i] >= fast_cut) cands.push_back({logits[i], i});
        }
        if ((int)cands.size() < sp.top_k) {
            cands.clear();
            cands.reserve((size_t)V);
            for (int i = 0; i < V; ++i) cands.push_back({logits[i], i});
        }
    } else {
        // Drop only sub-float64-epsilon tail (exp(-36) ~ 2.3e-16) so peaked distributions skip sorting 262k zeros.
        const float eps_cut = max_l - 36.0f * sp.temp;
        cands.reserve(512);
        for (int i = 0; i < V; ++i) {
            if (logits[i] >= eps_cut) cands.push_back({logits[i], i});
        }
    }
    if (cands.empty()) { set_greedy(); return; }
    nc_sampling_dist_from_cands(cands, sp, d);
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

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetDistFn>
inline int nc_spec_verify_drafts_dist(const std::vector<int>& drafts, TargetDistFn&& target_dist,
                                      std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        if (!target_dist((int)i, d)) return -1;
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    if (!target_dist((int)drafts.size(), d)) return -1;
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    return nc_spec_verify_drafts_dist(drafts, [&](int i, NcSamplingDist& d) -> bool {
        const float* lg = target_logits(i);
        if (!lg) return false;
        nc_sampling_dist(lg, V, sp, d);
        return true;
    }, rng, out_tokens);
}

}  // namespace strata::nemochonk
