#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::hy4_flash {
// Exact online dual-timescale counts, lazily halved by processed-token age (Plan 3 Y2).
// Single host owner. Only route IDs already observed by plan_slots contribute; no offline profile.
class ExpertHeat {
    struct Entry {
        uint16_t slow = 0;
        uint16_t fast = 0;
        uint64_t epoch_slow = 0;
        uint64_t epoch_fast = 0;
    };
    std::vector<Entry> entries_;
    uint64_t tokens_ = 0;
    void refresh(Entry& e) const {
        const uint64_t es = tokens_ / decay_tokens;
        const uint64_t age_s = es - e.epoch_slow;
        if (age_s) { e.slow = age_s >= 16 ? 0 : uint16_t(e.slow >> age_s); e.epoch_slow = es; }
        const uint64_t ef = tokens_ / decay_fast;
        const uint64_t age_f = ef - e.epoch_fast;
        if (age_f) { e.fast = age_f >= 16 ? 0 : uint16_t(e.fast >> age_f); e.epoch_fast = ef; }
    }
public:
    static constexpr uint64_t decay_tokens = 100;
    static constexpr uint64_t decay_fast = 3;
    static constexpr uint32_t fast_weight = 6;
    static constexpr int sample_slots = 32;
    void reset(std::size_t keys) { entries_.assign(keys, {}); tokens_ = 0; }
    std::size_t size() const noexcept { return entries_.size(); }
    void advance_tokens(uint64_t count) { tokens_ += count; }
    uint16_t score(std::size_t key) {
        Entry& e = entries_[key];
        refresh(e);
        const uint32_t combined = uint32_t(e.slow) + fast_weight * uint32_t(e.fast);
        return combined > std::numeric_limits<uint16_t>::max()
            ? std::numeric_limits<uint16_t>::max()
            : uint16_t(combined);
    }
    void observe(std::size_t key) {
        Entry& e = entries_[key];
        refresh(e);
        if (e.slow != std::numeric_limits<uint16_t>::max()) ++e.slow;
        if (e.fast != std::numeric_limits<uint16_t>::max()) ++e.fast;
    }
    /// Export decayed heat scores (Plan 3 S10 / Plan 2 G5: 2 bytes/expert, ~42 KB for Hy4.1).
    void export_scores(std::vector<uint16_t>& out) {
        out.resize(entries_.size());
        for (std::size_t i = 0; i < entries_.size(); ++i) out[i] = score(i);
    }
    /// Import persisted heat scores as warm slow-timescale priors (clamped to current table size).
    void import_scores(const std::vector<uint16_t>& in) {
        const std::size_t n = std::min(entries_.size(), in.size());
        const uint64_t es = tokens_ / decay_tokens;
        const uint64_t ef = tokens_ / decay_fast;
        for (std::size_t i = 0; i < n; ++i) {
            entries_[i].slow = in[i];
            entries_[i].fast = 0;
            entries_[i].epoch_slow = es;
            entries_[i].epoch_fast = ef;
        }
    }
    // Return a pool-local victim only if admission beats its frequency. Never
    // touch ownership, CLOCK bits, or the current group's protected readers.
    int victim(std::size_t incoming, int g0, int permanent, int& cursor,
               const std::vector<int32_t>& keys, const std::vector<uint32_t>& claimed,
               uint32_t mark) {
        int best = -1;
        uint16_t least = std::numeric_limits<uint16_t>::max();
        for (int i = 0, n = std::min(permanent, sample_slots); i < n; ++i) {
            const int candidate = cursor;
            cursor = (cursor + 1) % permanent;
            const std::size_t at = std::size_t(g0 + candidate);
            if (claimed[at] == mark || keys[at] < 0) continue;
            const uint16_t value = score(std::size_t(keys[at]));
            if (best < 0 || value < least) { best = candidate; least = value; }
        }
        return best >= 0 && score(incoming) > least ? best : -1;
    }
};
}
