// Host policy for the verifier's optional split top-k graph. Device eligibility is checked at init.
#pragma once

#include "strata/kernels/qsa_select.hpp"

#include <charconv>
#include <cstdint>
#include <cstring>

namespace strata::core {

// Ada is eligible regardless of SM count. Limit Ampere to the measured 68-SM configuration.
inline constexpr bool qsa_split_device(int major, int minor, int sm_count) {
    return major == 8 && (minor == 9 || (minor == 6 && sm_count == 68));
}

// Both values of an explicit STRATA_TOPK_SPLIT pin the existing dispatch.
inline int64_t qsa_split_threshold(const char* value, int64_t capacity, const char* split, const char* old,
                                   bool select_long) {
    if (!value || split || old || select_long) return 0;
    const char* end = value + std::strlen(value);
    int64_t at = 0;
    const auto parsed = std::from_chars(value, end, at);
    if (parsed.ec != std::errc{} || parsed.ptr != end || at <= 0 || at > capacity) return 0;
    return at;
}

// Branch on the full window, even if record_window processes it in smaller groups.
inline bool qsa_use_split_graph(int64_t at, int64_t pos0, int T, bool tree = false) {
    return !tree && at > 0 && pos0 >= 0 && T > 0 && T <= strata::kernels::kSplitTopkMaxQueries && pos0 >= at - T;
}

}  // namespace strata::core
