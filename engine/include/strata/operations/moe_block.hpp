#pragma once

#include "strata/execution/plan.hpp"

namespace strata::operations {

struct Geometry {
    int routes, hidden, intermediate;
    constexpr bool valid() const noexcept { return routes > 0 && hidden > 0 && intermediate > 0; }
    constexpr bool operator==(const Geometry& g) const noexcept {
        return routes == g.routes && hidden == g.hidden && intermediate == g.intermediate;
    }
};

using execution::NumericalContract;

struct SharedExpert {
    bool present, gated_combine;
    int gate_type, up_type, down_type;
    constexpr bool valid() const noexcept {
        return present ? gate_type >= 0 && up_type >= 0 && down_type >= 0
                       : !gated_combine && gate_type == -1 && up_type == -1 && down_type == -1;
    }
    constexpr bool operator==(const SharedExpert& s) const noexcept {
        return present == s.present && gated_combine == s.gated_combine &&
               gate_type == s.gate_type && up_type == s.up_type && down_type == s.down_type;
    }
};

struct MoEBlockDesc {
    int rows;
    Geometry geometry;
    int gate_up_type, down_type, num_experts;
    SharedExpert shared;
    bool all_resident;
    NumericalContract contract;

    // Bound the group table separately from the (row, rank) destination buffer.
    constexpr int max_active_groups() const noexcept {
        if (rows <= 0 || !geometry.valid() || num_experts < geometry.routes) return 0;
        return rows > num_experts / geometry.routes ? num_experts : rows * geometry.routes;
    }
    constexpr bool operator==(const MoEBlockDesc& d) const noexcept {
        return rows == d.rows && geometry == d.geometry && gate_up_type == d.gate_up_type &&
               down_type == d.down_type && num_experts == d.num_experts && shared == d.shared &&
               all_resident == d.all_resident && contract == d.contract;
    }
};

// One independent writer per (row, rank), a join, and FP32 accumulation
// in ascending rank with the reference rounding and gate placement.
enum class Combine { unordered, rank_order };

} // namespace strata::operations
