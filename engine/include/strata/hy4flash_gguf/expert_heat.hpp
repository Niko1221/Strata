#pragma once
#include "strata/core/async_promo.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::hy4_flash {
// Exact online dual-timescale floating-point heat with fractional per-token decay (Plan 3 Y2).
// Replaces integer right-shift truncation (`fast >> age_f`, which collapsed single hits to 0 after
// 3 tokens) with continuous exponential decay `2^(-dt / half_life)` evaluated lazily per token:
//   - slow half-life = 100 tokens (~0.99309/tok)
//   - fast half-life = 3 tokens   (~0.79370/tok)
//   - combined score = slow + (drafting ? 3 : 6) * fast
//   - near-miss rank bonus (top-17..32) adds a gentle fractional boost so frequent runner-ups stay warm.
// Single host owner. Only route IDs observed online contribute; no offline profile.
class ExpertHeat {
    struct Entry {
        float slow = 0.0f;
        float fast = 0.0f;
        uint64_t last_token = 0;
    };
    std::vector<Entry> entries_;
    uint64_t tokens_ = 0;
    bool drafting_ = false;

    void refresh(Entry& e) const noexcept {
        const uint64_t dt = tokens_ - e.last_token;
        if (dt == 0) return;
        if (e.slow > 0.0f) {
            e.slow = dt >= 2400 ? 0.0f : e.slow * std::exp2(-static_cast<float>(dt) * kInvSlowHalf);
            if (e.slow < 1e-6f) e.slow = 0.0f;
        }
        if (e.fast > 0.0f) {
            e.fast = dt >= 72 ? 0.0f : e.fast * std::exp2(-static_cast<float>(dt) * kInvFastHalf);
            if (e.fast < 1e-6f) e.fast = 0.0f;
        }
        e.last_token = tokens_;
    }

    static constexpr float kInvSlowHalf = 1.0f / 100.0f;
    static constexpr float kInvFastHalf = 1.0f / 3.0f;
    static constexpr float kScoreScale = 64.0f;  // fixed-point precision for uint16_t score() & S10 persistence

public:
    static constexpr uint64_t decay_tokens = 100;
    static constexpr uint64_t decay_fast = 3;
    static constexpr uint32_t fast_weight = 6;
    static constexpr uint32_t fast_weight_draft = 3;
    static constexpr float near_miss_bonus = 0.25f;
    static constexpr int sample_slots = 32;

    void reset(std::size_t keys) { entries_.assign(keys, {}); tokens_ = 0; }
    std::size_t size() const noexcept { return entries_.size(); }
    void advance_tokens(uint64_t count) { tokens_ += count; }
    void set_drafting(bool on) noexcept { drafting_ = on; }
    bool is_drafting() const noexcept { return drafting_; }

    /// Exact floating-point combined heat score: slow + (drafting ? 3 : 6) * fast.
    float score_f(std::size_t key) {
        Entry& e = entries_[key];
        refresh(e);
        const float fw = drafting_ ? static_cast<float>(fast_weight_draft) : static_cast<float>(fast_weight);
        return e.slow + fw * e.fast;
    }

    /// Fixed-point uint16_t score (1/64th precision) preserving fractional per-token decay & near-miss ordering.
    uint16_t score(std::size_t key) {
        const float scaled = score_f(key) * kScoreScale;
        if (!(scaled > 0.0f)) return 0;
        if (scaled >= static_cast<float>(std::numeric_limits<uint16_t>::max()))
            return std::numeric_limits<uint16_t>::max();
        return static_cast<uint16_t>(scaled + 0.5f);
    }

    /// Record a top-16 routed hit (+1.0 slow, +1.0 fast).
    void observe(std::size_t key) {
        if (key >= entries_.size()) return;
        Entry& e = entries_[key];
        refresh(e);
        e.slow = std::min(e.slow + 1.0f, 1000.0f);
        e.fast = std::min(e.fast + 1.0f, 1000.0f);
    }

    /// Record a near-miss router candidate (Plan 3 Y2: ranks 17..32) with fractional weight.
    void observe_near_miss(std::size_t key, float bonus = near_miss_bonus) {
        if (key >= entries_.size() || !(bonus > 0.0f)) return;
        Entry& e = entries_[key];
        refresh(e);
        e.slow = std::min(e.slow + bonus, 1000.0f);
        e.fast = std::min(e.fast + bonus * 0.5f, 1000.0f);
    }

    /// ARCH-12: Fold a prefill layer's routed counts proportionally into `slow` heat via
    /// `strata::core::async_promo::seed_usage_from_prefill`, warming Turn 1 on both admitted
    /// AND spilled hot experts without drowning live decode routing.
    /// Bounds total prefill-seeded `slow` heat per expert to `max_add` (default 1.25f, below
    /// `victim()`'s 1.5f threshold) so multi-chunk prefill never causes eviction thrashing.
    void seed_from_prefill(int layer, int n_expert, const int32_t* cnt, int64_t n_tokens, int k,
                           float weight = 0.25f, float max_add = 1.25f) {
        if (layer < 0 || n_expert <= 0 || cnt == nullptr || n_tokens <= 0 || k <= 0) return;
        const std::size_t base = static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert);
        if (base + static_cast<std::size_t>(n_expert) > entries_.size()) return;
        std::vector<float> tmp(static_cast<std::size_t>(n_expert), 0.0f);
        strata::core::async_promo::seed_usage_from_prefill(tmp.data(), cnt, n_expert, n_tokens, k, weight, max_add);
        for (int e = 0; e < n_expert; ++e) {
            const float add = tmp[static_cast<std::size_t>(e)];
            if (add > 0.0f) {
                Entry& ent = entries_[base + static_cast<std::size_t>(e)];
                refresh(ent);
                const float room = std::max(0.0f, max_add - ent.slow);
                if (room > 0.0f) ent.slow += std::min(add, room);
            }
        }
    }

    /// Export decayed heat scores (Plan 3 S10 / Plan 2 G5: 2 bytes/expert, ~42 KB for Hy4.1).
    void export_scores(std::vector<uint16_t>& out) {
        out.resize(entries_.size());
        for (std::size_t i = 0; i < entries_.size(); ++i) out[i] = score(i);
    }

    /// Import persisted heat scores as warm slow-timescale priors (clamped to current table size).
    void import_scores(const std::vector<uint16_t>& in) {
        const std::size_t n = std::min(entries_.size(), in.size());
        for (std::size_t i = 0; i < n; ++i) {
            entries_[i].slow = static_cast<float>(in[i]) / kScoreScale;
            entries_[i].fast = 0.0f;
            entries_[i].last_token = tokens_;
        }
    }

    // Return a pool-local victim only if admission beats its frequency. Never
    // touch ownership, CLOCK bits, or the current group's protected readers.
    int victim(std::size_t incoming, int g0, int permanent, int& cursor,
               const std::vector<int32_t>& keys, const std::vector<uint32_t>& claimed,
               uint32_t mark) {
        int best = -1;
        float least = std::numeric_limits<float>::infinity();
        for (int i = 0, n = std::min(permanent, sample_slots); i < n; ++i) {
            const int candidate = cursor;
            cursor = (cursor + 1) % permanent;
            const std::size_t at = std::size_t(g0 + candidate);
            if (claimed[at] == mark || keys[at] < 0) continue;
            const float value = score_f(std::size_t(keys[at]));
            if (best < 0 || value < least) { best = candidate; least = value; }
        }
        const float inc = score_f(incoming);
        return best >= 0 && (least <= 0.0f ? (inc > 0.0f) : (inc >= 1.5f && inc > least * 1.25f)) ? best : -1;
    }
};
}
