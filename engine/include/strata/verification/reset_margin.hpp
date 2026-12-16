#pragma once
#include <cstdint>
#include <cstdio>

namespace strata::verification {
// Same fixed-point unit: gap rounded down, common absolute score error up.
// Caller must establish both bounds independently; draft agreement is not evidence.
struct ScoreBounds { std::int64_t gap_lower, error_upper; };
enum class Margin { unknown, insufficient, separated };
[[nodiscard]] constexpr Margin margin(const ScoreBounds* b) noexcept {
    if (!b || b->gap_lower < 0 || b->error_upper < 0) return Margin::unknown;
    // Strict separation without overflow even at INT64_MAX.
    return b->gap_lower - b->error_upper > b->error_upper
        ? Margin::separated : Margin::insufficient;
}

// No reference margins or conservative bounds are available at rollback.
inline void observe_rollback(float temperature, int accepted, int drafted) noexcept {
    if (temperature <= 0 && accepted >= 0 && accepted < drafted && margin(nullptr) == Margin::unknown)
        std::fprintf(stderr, "[minimum-reset] greedy accepted=%d drafted=%d uncertified=missing_bounds rollback=unchanged\n",
                     accepted, drafted);
}
} // namespace strata::verification
