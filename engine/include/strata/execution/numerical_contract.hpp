#pragma once
#include "strata/execution/capabilities.hpp"

namespace strata::execution {

// Greedy selection and FP32 identity are independent requirements.
enum class Acceptance { greedy };
enum class Quality { unchecked, bitwise, bounded_drift };
struct BoundedDrift {
    double max_kld;
    double needle_recall;
    constexpr bool valid() const noexcept {
        return max_kld>0 && max_kld<=0.015 && needle_recall==1.;
    }
};
struct ProjectionQualification {
    int exact_dense_rows;
    constexpr bool accepts(int rows,bool disabled) const noexcept {
        return rows>0 && (disabled || rows<=exact_dense_rows);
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
        if(quality==Quality::bounded_drift)return false; // requires a separate, explicit drift contract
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
