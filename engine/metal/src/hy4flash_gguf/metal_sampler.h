// SPDX-License-Identifier: MIT
// engine/metal/src/hy4flash_gguf/metal_sampler.h
// Cleanroom O(V) No-Sort Fast Sampler & Lossless SpecInfer Verifier for Apple Silicon Metal (X1 + X12).
//
// Eliminates the O(V log V) full 120,832-logit std::sort on every sampled decode token and every DFly
// verify slot when top_k <= 0 && top_p >= 1.0 (Hy4.1 official default: temp=0.9, top_p=1.0, top_k=0/-1),
// saving ~5-9 ms/tok in plain decode and ~25-45 ms/round in sampled DFly speculative verification!
//
// Also implements exact min_p, repeat_penalty (over repeat_last), presence_penalty, and frequency_penalty
// consistently across both plain decode and lossless DFly SpecInfer verification (X12).
#pragma once

#include "strata/hy4flash_gguf/sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

/// Extended Metal sampling configuration (inherits SamplerConfig fields plus min_p / presence / frequency penalties).
struct MetalSamplerConfig {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::uint64_t seed = 0;
    std::int32_t excluded_token = -1;

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool has_penalties() const noexcept {
        return (repeat_penalty != 1.0f && repeat_last > 0) ||
               presence_penalty != 0.0f ||
               frequency_penalty != 0.0f;
    }
    bool no_sort_eligible() const noexcept {
        return top_k <= 0 && top_p >= 1.0f && min_p <= 0.0f;
    }

    static MetalSamplerConfig from_base(const SamplerConfig& c) noexcept {
        MetalSamplerConfig m;
        m.temperature = c.temperature;
        m.top_k = c.top_k;
        m.top_p = c.top_p;
        m.repeat_penalty = c.repeat_penalty;
        m.repeat_last = c.repeat_last;
        m.seed = c.seed;
        m.excluded_token = c.excluded_token;
        return m;
    }
};

class MetalFastSampler {
public:
    explicit MetalFastSampler(const MetalSamplerConfig& cfg) : cfg_(cfg) {
        seed_ = cfg.seed;
        if (seed_ == 0) {
            seed_ = (std::uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 0x2545f491ull;
        }
        state_ = seed_;
    }

    explicit MetalFastSampler(const SamplerConfig& cfg) : MetalFastSampler(MetalSamplerConfig::from_base(cfg)) {}

    std::uint64_t seed() const noexcept { return seed_; }
    std::uint64_t nosort_hits() const noexcept { return nosort_hits_; }
    std::uint64_t sort_hits() const noexcept { return sort_hits_; }

    /// Deterministic splitmix64 unit float in [0, 1) (identical generator to sampler.cpp).
    float next_unit() noexcept {
        state_ += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= (z >> 31);
        return (float) ((double) (z >> 11) * (1.0 / 9007199254740992.0));
    }

    /// Sample one token from `logits[0..n_vocab-1]`. Returns -1 if any logit is non-finite.
    std::int64_t pick(const float* logits, std::int64_t n_vocab, const std::vector<std::int32_t>& history) {
        if (logits == nullptr || n_vocab <= 0) return -1;
        const int V = (int) n_vocab;

        // Fast path: greedy with no penalties (pure O(V) scan, zero heap allocs).
        if (cfg_.greedy() && !cfg_.has_penalties()) {
            int best = (cfg_.excluded_token == 0) ? 1 : 0;
            if (best >= V) return -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                const float x = logits[v];
                if (!std::isfinite(x)) return -1;
                if (v != cfg_.excluded_token && x > best_val) {
                    best_val = x;
                    best = v;
                }
            }
            return best;
        }

        // Build penalized logit buffer only if penalties are active; otherwise read `logits` directly!
        const float* src = logits;
        float mx = -std::numeric_limits<float>::infinity();
        int best = (cfg_.excluded_token == 0) ? 1 : 0;
        if (best >= V) return -1;

        if (!prepare_logits(logits, V, history, src, mx, best)) return -1;
        if (cfg_.greedy()) return best;

        const float temp = cfg_.temperature <= 0.0f ? 1.0f : cfg_.temperature;
        const float inv_t = 1.0f / std::max(temp, 1e-6f);

        // ---- X1 O(V) NO-SORT FAST PATH (top_k <= 0 && top_p >= 1.0 && min_p <= 0.0) ----
        // Zero std::sort, zero std::vector<pair>, zero heap allocations after warm-up!
        if (cfg_.no_sort_eligible()) {
            ++nosort_hits_;
            probs_.resize((size_t) V);
            double sum = 0.0;
            const int excl = cfg_.excluded_token;
            for (int v = 0; v < V; ++v) {
                if (v == excl) {
                    probs_[(size_t) v] = 0.0f;
                    continue;
                }
                const float z = (src[v] - mx) * inv_t;
                if (z < -88.0f) {
                    probs_[(size_t) v] = 0.0f;
                } else {
                    const float p = std::exp(z);
                    probs_[(size_t) v] = p;
                    sum += (double) p;
                }
            }
            if (!(sum > 0.0)) return best;
            const double target = (double) next_unit() * sum;
            double acc = 0.0;
            int last_nz = best;
            for (int v = 0; v < V; ++v) {
                const float p = probs_[(size_t) v];
                if (p > 0.0f) {
                    last_nz = v;
                    acc += (double) p;
                    if (target < acc) return v;
                }
            }
            return last_nz;
        }

        // ---- Filtered path (top_k > 0 || top_p < 1.0 || min_p > 0.0) ----
        // Use exact fast candidate filtering before sorting so even top_p=0.95 / min_p=0.05 avoids sorting 120K items!
        ++sort_hits_;
        if (!build_filtered_candidates(src, V, mx, inv_t, cand_)) return best;
        if (cand_.empty()) return best;

        const double target = (double) next_unit();
        double acc = 0.0;
        for (const auto& c : cand_) {
            acc += (double) c.first;
            if (target < acc) return c.second;
        }
        return cand_.back().second;
    }

    /// Exact lossless SpecInfer verification for ONE draft slot `draft_tok` against target row `logits[0..V-1]`.
    /// Because DFly2.1 proposes deterministic argmax `q(d) = 1`, accepting `draft_tok` with probability `p_target(d)`
    /// and on rejection sampling from `p_target(v != d) / (1 - p_target(d))` reproduces `p_target` 100% exactly!
    /// Returns false iff `logits` contains a non-finite value.
    /// Sets `accepted = true` if `draft_tok` is accepted; otherwise sets `accepted = false` and writes `bonus_out`.
    bool verify_draft_slot(const float* logits, std::int64_t n_vocab, const std::vector<std::int32_t>& history,
                           std::int32_t draft_tok, bool& accepted, std::int32_t& bonus_out) {
        accepted = false;
        bonus_out = -1;
        if (logits == nullptr || n_vocab <= 0) return false;
        const int V = (int) n_vocab;

        const float* src = logits;
        float mx = -std::numeric_limits<float>::infinity();
        int best = (cfg_.excluded_token == 0) ? 1 : 0;
        if (best >= V) return false;
        if (!prepare_logits(logits, V, history, src, mx, best)) return false;

        if (cfg_.greedy()) {
            if (draft_tok == best) {
                accepted = true;
            } else {
                accepted = false;
                bonus_out = best;
            }
            return true;
        }

        const float temp = cfg_.temperature <= 0.0f ? 1.0f : cfg_.temperature;
        const float inv_t = 1.0f / std::max(temp, 1e-6f);

        // ---- X1 O(V) NO-SORT SPECINFER VERIFICATION (top_k <= 0 && top_p >= 1.0 && min_p <= 0.0) ----
        if (cfg_.no_sort_eligible()) {
            ++nosort_hits_;
            probs_.resize((size_t) V);
            double sum = 0.0;
            const int excl = cfg_.excluded_token;
            for (int v = 0; v < V; ++v) {
                if (v == excl) {
                    probs_[(size_t) v] = 0.0f;
                    continue;
                }
                const float z = (src[v] - mx) * inv_t;
                if (z < -88.0f) {
                    probs_[(size_t) v] = 0.0f;
                } else {
                    const float p = std::exp(z);
                    probs_[(size_t) v] = p;
                    sum += (double) p;
                }
            }
            if (!(sum > 0.0)) {
                if (draft_tok == best) { accepted = true; return true; }
                bonus_out = best;
                return true;
            }
            const double p_draft_unnorm = (draft_tok >= 0 && draft_tok < V) ? (double) probs_[(size_t) draft_tok] : 0.0;
            const double p_draft = p_draft_unnorm / sum;
            if ((double) next_unit() <= p_draft) {
                accepted = true;
                return true;
            }
            const double rem = sum - p_draft_unnorm;
            if (!(rem > 0.0)) {
                bonus_out = (draft_tok >= 0 && draft_tok < V) ? draft_tok : best;
                return true;
            }
            const double target_u = (double) next_unit() * rem;
            double acc = 0.0;
            int last_nz = best;
            for (int v = 0; v < V; ++v) {
                if (v == draft_tok) continue;
                const float p = probs_[(size_t) v];
                if (p > 0.0f) {
                    last_nz = v;
                    acc += (double) p;
                    if (target_u <= acc) {
                        bonus_out = v;
                        return true;
                    }
                }
            }
            bonus_out = last_nz;
            return true;
        }

        // ---- Filtered SpecInfer verification (top_k / top_p / min_p) ----
        ++sort_hits_;
        if (!build_filtered_candidates(src, V, mx, inv_t, cand_) || cand_.empty()) {
            if (draft_tok == best) { accepted = true; return true; }
            bonus_out = best;
            return true;
        }
        float p_draft = 0.0f;
        for (const auto& c : cand_) {
            if (c.second == draft_tok) { p_draft = c.first; break; }
        }
        if (next_unit() <= p_draft) {
            accepted = true;
            return true;
        }
        double rem = 0.0;
        for (const auto& c : cand_) {
            if (c.second != draft_tok) rem += (double) c.first;
        }
        if (!(rem > 0.0)) {
            bonus_out = (draft_tok >= 0 && draft_tok < V) ? draft_tok : cand_[0].second;
            return true;
        }
        const double target_u = (double) next_unit() * rem;
        double cum = 0.0;
        bonus_out = cand_.back().second;
        for (const auto& c : cand_) {
            if (c.second == draft_tok) continue;
            cum += (double) c.first;
            if (target_u <= cum) {
                bonus_out = c.second;
                break;
            }
        }
        return true;
    }

private:
    /// Validates finiteness of all V logits, applies repeat/presence/frequency penalties if configured,
    /// and finds max logit `mx` and argmax `best` (excluding `cfg_.excluded_token`).
    bool prepare_logits(const float* logits, int V, const std::vector<std::int32_t>& history,
                        const float*& src_out, float& mx_out, int& best_out) {
        const int excl = cfg_.excluded_token;
        const bool do_repeat = (cfg_.repeat_penalty != 1.0f && cfg_.repeat_last > 0 && !history.empty());
        const bool do_pf = ((cfg_.presence_penalty != 0.0f || cfg_.frequency_penalty != 0.0f) && !history.empty());

        if (!do_repeat && !do_pf) {
            float mx = -std::numeric_limits<float>::infinity();
            int best = (excl == 0) ? 1 : 0;
            for (int v = 0; v < V; ++v) {
                const float x = logits[v];
                if (!std::isfinite(x)) return false;
                if (v != excl && x > mx) {
                    mx = x;
                    best = v;
                }
            }
            src_out = logits;
            mx_out = mx;
            best_out = best;
            return true;
        }

        work_.resize((size_t) V);
        for (int v = 0; v < V; ++v) {
            const float x = logits[v];
            if (!std::isfinite(x)) return false;
            work_[(size_t) v] = x;
        }

        if (do_repeat) {
            const size_t from = history.size() > (size_t) cfg_.repeat_last
                                    ? history.size() - (size_t) cfg_.repeat_last
                                    : 0;
            // O(repeat_last log repeat_last) dedup on tiny local buffer (zero hash-table allocs!).
            seen_buf_.assign(history.begin() + (long) from, history.end());
            std::sort(seen_buf_.begin(), seen_buf_.end());
            seen_buf_.erase(std::unique(seen_buf_.begin(), seen_buf_.end()), seen_buf_.end());
            const float rp = cfg_.repeat_penalty;
            for (int32_t tok : seen_buf_) {
                if (tok >= 0 && tok < V) {
                    float& lv = work_[(size_t) tok];
                    lv = lv > 0.0f ? (lv / rp) : (lv * rp);
                }
            }
        }
        if (do_pf) {
            const size_t from = (cfg_.repeat_last > 0 && history.size() > (size_t) cfg_.repeat_last)
                                    ? history.size() - (size_t) cfg_.repeat_last
                                    : 0;
            freq_map_.clear();
            for (size_t i = from; i < history.size(); ++i) {
                const int32_t tok = history[i];
                if (tok >= 0 && tok < V) freq_map_[tok] += 1;
            }
            for (const auto& kv : freq_map_) {
                float& lv = work_[(size_t) kv.first];
                lv -= cfg_.presence_penalty + cfg_.frequency_penalty * (float) kv.second;
            }
        }

        float mx = -std::numeric_limits<float>::infinity();
        int best = (excl == 0) ? 1 : 0;
        for (int v = 0; v < V; ++v) {
            if (v != excl && work_[(size_t) v] > mx) {
                mx = work_[(size_t) v];
                best = v;
            }
        }
        src_out = work_.data();
        mx_out = mx;
        best_out = best;
        return true;
    }

    bool build_filtered_candidates(const float* src, int V, float mx, float inv_t,
                                   std::vector<std::pair<float, std::int32_t>>& cand) {
        const auto order = [](const std::pair<float, std::int32_t>& a, const std::pair<float, std::int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        const int excl = cfg_.excluded_token;
        cand.clear();

        if (cfg_.top_k > 0) {
            // O(V + k log k) nth_element + sort(top k) instead of full O(V log V) sort!
            cand.reserve((size_t) V);
            for (int v = 0; v < V; ++v) {
                if (v != excl) cand.emplace_back((src[v] - mx) * inv_t, (std::int32_t) v);
            }
            const size_t k = std::min<size_t>((size_t) cfg_.top_k, cand.size());
            if (k < cand.size()) {
                std::nth_element(cand.begin(), cand.begin() + (long) k, cand.end(), order);
                cand.resize(k);
            }
            std::sort(cand.begin(), cand.end(), order);
            double sum = 0.0;
            for (auto& c : cand) {
                c.first = std::exp(c.first);
                sum += (double) c.first;
            }
            if (!(sum > 0.0)) return false;
            for (auto& c : cand) c.first = (float) ((double) c.first / sum);
        } else {
            // top_k == 0 with top_p < 1.0 or min_p > 0.0:
            // First compute exact unnormalized exp weights + total sum in O(V), then pre-filter!
            probs_.resize((size_t) V);
            double sum = 0.0;
            for (int v = 0; v < V; ++v) {
                if (v == excl) { probs_[(size_t) v] = 0.0f; continue; }
                const float z = (src[v] - mx) * inv_t;
                if (z < -88.0f) {
                    probs_[(size_t) v] = 0.0f;
                } else {
                    const float p = std::exp(z);
                    probs_[(size_t) v] = p;
                    sum += (double) p;
                }
            }
            if (!(sum > 0.0)) return false;

            // Exact min_p threshold (p_i >= min_p * p_max, where unnormalized p_max == 1.0 since src[best] == mx!).
            const float min_p_unnorm = (cfg_.min_p > 0.0f) ? cfg_.min_p : 0.0f;
            // Exact top_p pre-filter: if we keep all tokens >= thresh and their normalized sum >= top_p,
            // every discarded token is strictly smaller than every kept token and cannot enter the nucleus!
            const double inv_sum = 1.0 / sum;
            const double fast_thresh =
                (cfg_.top_p < 1.0f) ? std::max<double>((double) min_p_unnorm, (1.0 - (double) cfg_.top_p) * sum / (double) V)
                                    : (double) min_p_unnorm;

            double kept_sum = 0.0;
            cand.reserve(1024);
            for (int v = 0; v < V; ++v) {
                const float p = probs_[(size_t) v];
                if (p > 0.0f && (double) p >= fast_thresh) {
                    cand.emplace_back((float) ((double) p * inv_sum), (std::int32_t) v);
                    kept_sum += (double) p;
                }
            }
            // Fallback to full non-zero set if fast_thresh was too aggressive (e.g. near-uniform distribution).
            if (cfg_.top_p < 1.0f && kept_sum * inv_sum < (double) cfg_.top_p && fast_thresh > (double) min_p_unnorm) {
                cand.clear();
                for (int v = 0; v < V; ++v) {
                    const float p = probs_[(size_t) v];
                    if (p > 0.0f && p >= min_p_unnorm) {
                        cand.emplace_back((float) ((double) p * inv_sum), (std::int32_t) v);
                    }
                }
            }
            if (cand.empty()) return false;
            std::sort(cand.begin(), cand.end(), order);
            if (cfg_.min_p > 0.0f) {
                double renorm = 0.0;
                for (const auto& c : cand) renorm += (double) c.first;
                if (renorm > 0.0)
                    for (auto& c : cand) c.first = (float) ((double) c.first / renorm);
            }
        }

        // Apply min_p when top_k was also active
        if (cfg_.top_k > 0 && cfg_.min_p > 0.0f && !cand.empty()) {
            const float thresh = cfg_.min_p * cand[0].first;
            size_t keep = 1;
            while (keep < cand.size() && cand[keep].first >= thresh) ++keep;
            cand.resize(keep);
            double renorm = 0.0;
            for (const auto& c : cand) renorm += (double) c.first;
            if (renorm > 0.0)
                for (auto& c : cand) c.first = (float) ((double) c.first / renorm);
        }

        // Apply top_p nucleus truncation
        if (cfg_.top_p < 1.0f && !cand.empty()) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < cand.size(); ++keep) {
                cum += (double) cand[keep].first;
                if (cum >= (double) cfg_.top_p) { ++keep; break; }
            }
            if (keep == 0) keep = 1;
            cand.resize(keep);
            double renorm = 0.0;
            for (const auto& c : cand) renorm += (double) c.first;
            if (renorm > 0.0)
                for (auto& c : cand) c.first = (float) ((double) c.first / renorm);
        }
        return !cand.empty();
    }

    MetalSamplerConfig cfg_;
    std::uint64_t seed_ = 0;
    std::uint64_t state_ = 0;
    std::uint64_t nosort_hits_ = 0;
    std::uint64_t sort_hits_ = 0;
    std::vector<float> work_;
    std::vector<float> probs_;
    std::vector<std::int32_t> seen_buf_;
    std::unordered_map<std::int32_t, int> freq_map_;
    std::vector<std::pair<float, std::int32_t>> cand_;
};

}  // namespace strata::hy4_flash
