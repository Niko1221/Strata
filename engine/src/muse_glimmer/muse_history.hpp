#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::muse_glimmer {

// The last emitted token is the first input. Copy a continuation from
// the longest recent matching suffix. An overlapping match repeats its
// period. No proposal is sent to the client until the target model checks it.
inline bool muse_history_proposal(std::span<const int32_t> history,
                                  std::span<int64_t> inputs, size_t minimum = 3) {
    if (minimum == 0 || inputs.size() < 2 || history.size() <= minimum) return false;
    const size_t n = history.size(), horizon = std::min<size_t>(n-1, 8192);
    size_t best = minimum-1, period = 0;
    for (size_t lag = 1; lag <= horizon && n-lag > best; ++lag) {
        if (history[n-lag-1] != history[n-1]) continue;
        const size_t limit = std::min<size_t>(n-lag, 32);
        size_t match = 1;
        while (match < limit && history[n-lag-1-match] == history[n-1-match]) ++match;
        if (match <= best) continue;
        period = lag;
        best = match;
        if (best == 32) break;
    }
    if (!period) return false;
    inputs[0] = history.back();
    for (size_t i=1; i<inputs.size(); ++i) inputs[i] = history[n-period+(i-1)%period];
    return true;
}

// Per-generation suffix index. Only previously committed tokens enter
// the chains, never unverified model proposals. Hash collisions require
// an exact token comparison, so they cannot manufacture a match.
class MuseNgramCache {
    static constexpr size_t buckets = 4096, horizon = 8192;
    std::vector<size_t> latest_, previous_;
    size_t built_ = 2;

    static size_t key(std::span<const int32_t> h, size_t end) {
        uint32_t v = uint32_t(h[end-3]) * 0x9e3779b1u;
        v = (v ^ uint32_t(h[end-2])) * 0x85ebca6bu;
        v = (v ^ uint32_t(h[end-1])) * 0xc2b2ae35u;
        return (v ^ (v >> 16)) & (buckets - 1);
    }

public:
    bool propose(std::span<const int32_t> h, std::span<int64_t> out) {
        const size_t n = h.size();
        if (n < 4 || out.size() < 2) return false;
        if (latest_.empty() || n <= built_) {
            latest_.assign(buckets, 0);
            previous_.assign(horizon, 0);
            built_ = 2;
        }
        while (built_ + 1 < n) {
            const size_t end = ++built_;
            auto& head = latest_[key(h, end)];
            previous_[end % horizon] = head;
            head = end;
        }
        size_t best = 2, period = 0;
        for (size_t end = latest_[key(h, n)]; end > best && n - end <= horizon;
             end = previous_[end % horizon]) {
            size_t match = 0;
            const size_t limit = std::min<size_t>(32, end);
            while (match < limit && h[n-1-match] == h[end-1-match]) ++match;
            if (match <= best) continue;
            best = match;
            period = n - end;
            if (best == 32) break;
        }
        if (!period) return false;
        out[0] = h.back();
        for (size_t i = 1; i < out.size(); ++i) out[i] = h[n-period+(i-1)%period];
        return true;
    }
};

// The first mismatch is itself an exact target prediction. It becomes
// the input of the next step. Discard only model states after this point.
inline size_t muse_verified_prefix(std::span<const int64_t> inputs,
                                   std::span<const int64_t> predictions) {
    if (inputs.size() != predictions.size() || inputs.empty()) return 0;
    size_t keep = 1;
    while (keep < inputs.size() && inputs[keep] == predictions[keep-1]) ++keep;
    return keep;
}

} // namespace strata::muse_glimmer
