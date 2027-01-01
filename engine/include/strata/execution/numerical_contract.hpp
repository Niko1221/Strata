#pragma once
#include "strata/execution/capabilities.hpp"

#include <cstdint>

namespace strata::execution {

// Greedy selection and FP32 identity are independent requirements.
enum class Acceptance { greedy };

// Five distinct, non-substitutable numerical guarantees (plus unchecked):
//   1. bitwise:             exact IEEE-754 FP32 bit identity (+0.0 != -0.0, finite only)
//   2. zero_ulp:            0-ULP FP32 equality (+0.0 == -0.0 allowed; distinct from bitwise)
//   3. greedy_token_parity: exact greedy argmax / emitted token agreement (never implies logit parity)
//   4. speculative_parity:  lossless speculative vs target-only greedy parity
//   5. bounded_drift:       distributional quality gate (BoundedDrift: max_kld & needle_recall)
enum class Quality {
    unchecked,
    bitwise,
    bounded_drift,
    zero_ulp,
    greedy_token_parity,
    speculative_parity,
};

struct BoundedDrift {
    double max_kld;
    double needle_recall;
    constexpr bool valid() const noexcept {
        return max_kld > 0 && max_kld <= 0.015 && needle_recall == 1.;
    }
};

// Strict non-weakening guarantee refinement:
// - Bitwise implies zero_ulp, greedy_token_parity, and bounded_drift (NOT speculative_parity).
// - Zero-ULP NEVER implies bitwise (signed zero +0.0 vs -0.0 differs bitwise).
// - Greedy token parity NEVER implies bitwise, zero_ulp, speculative_parity, or bounded_drift.
// - Distributional bounded_drift NEVER implies logit exactness or greedy token parity.
constexpr bool quality_satisfies(Quality provided, Quality requested) noexcept {
    if (requested == Quality::unchecked) return true;
    if (provided == Quality::unchecked) return false;
    if (provided == requested) return true;
    switch (provided) {
    case Quality::bitwise:
        return requested == Quality::zero_ulp ||
               requested == Quality::greedy_token_parity ||
               requested == Quality::bounded_drift;
    case Quality::zero_ulp:
        return requested == Quality::greedy_token_parity ||
               requested == Quality::bounded_drift;
    case Quality::speculative_parity:
        return requested == Quality::greedy_token_parity;
    case Quality::unchecked:
    case Quality::greedy_token_parity:
    case Quality::bounded_drift:
        return false;
    }
    return false;
}

struct ProjectionQualification {
    int exact_dense_rows;
    constexpr bool accepts(int rows, bool disabled) const noexcept {
        return rows > 0 && (disabled || rows <= exact_dense_rows);
    }
};
enum class Placement { unspecified, all_gpu, hybrid };

struct ReferenceProfile {
    Backend backend = Backend::cuda;
    Placement placement = Placement::unspecified;
    // Fingerprint of the placement and CPU spill policy for a named reference.
    std::uint64_t placement_id = 0;
    constexpr bool operator==(ReferenceProfile other) const noexcept {
        return backend == other.backend && placement == other.placement && placement_id == other.placement_id;
    }
};

struct NumericalContract {
    Quality quality = Quality::unchecked;
    // Zero requests the existing implementation in the current placement.
    // A named profile pins the target pack and arithmetic, independent of prompt.
    std::uint64_t reference = 0;
    ReferenceProfile profile{};
    constexpr bool operator==(NumericalContract r) const noexcept {
        return quality == r.quality && reference == r.reference && profile == r.profile;
    }
    constexpr bool accepts(Backend backend, bool resident) const noexcept {
        // Distributional drift requires explicit limits via ExecutionContract.
        if (quality == Quality::bounded_drift) return false;
        const auto expected = resident ? Placement::all_gpu : Placement::hybrid;
        if (!reference && profile.placement == Placement::unspecified)
            return !profile.placement_id && profile.backend == backend;
        return profile.backend == backend && profile.placement == expected &&
               (!reference || profile.placement_id != 0);
    }
    static constexpr NumericalContract stock(Backend backend, bool resident) noexcept {
        return {Quality::bitwise, 0, {backend, resident ? Placement::all_gpu : Placement::hybrid, 0}};
    }
};
} // namespace strata::execution
