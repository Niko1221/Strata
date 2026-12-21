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
