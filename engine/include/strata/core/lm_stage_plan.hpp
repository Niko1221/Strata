// include/strata/core/lm_stage_plan.hpp - Layer-major prefill expert staging-ring group cap helpers.
//
// In layer-major prefill, a grouped launch (Q4S, fused native, or grouped quantized gather) holds
// every staged expert slot in the open group until that group finishes executing.  Capping
// the staged experts per group to floor(stage_n / 2) (and >= 1 when stage_n == 1) guarantees
// that double-buffered streaming never saturates the device staging ring while building a
// group and never falls through with stage_of[u] == -1 / device_slot(-1) == nullptr (#10724).
#pragma once

#include <algorithm>

namespace strata::core {

inline int lm_max_grp_staged(int max_grp_exps, int stage_n) noexcept {
    const int cap_exps = (std::max)(1, max_grp_exps);
    const int cap_ring = stage_n >= 2 ? (stage_n / 2) : (std::max)(1, stage_n);
    return (std::max)(1, (std::min)(cap_exps, cap_ring));
}

inline int lm_lookahead(bool need_grp, int stage_n, int max_grp_staged) noexcept {
    return need_grp ? (std::max)(1, stage_n - max_grp_staged - 1)
                    : (std::max)(1, stage_n - 1);
}

}  // namespace strata::core
