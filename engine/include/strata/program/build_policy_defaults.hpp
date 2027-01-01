// SPDX-License-Identifier: MIT
// include/strata/program/build_policy_defaults.hpp - Single transitional mapping
// from the compiled geometry profile to typed program-policy defaults.
//
// Preserves byte-identical flash_next and q4_lite production defaults for
// callers that have not yet passed explicit EngineBuilder policies, replacing
// 11 scattered #ifdef STRATA_Q4_LITE branches across shared program/ headers
// with one isolated default table.
#pragma once

namespace strata::program {

struct BuildPolicyDefaults {
    int default_planner_mode = 0;
    bool allow_vram_elastic_spill = false;
    bool allow_vram_elastic_balance = false;
    bool deduct_later_host_from_wddm = false;
};

#if defined(STRATA_Q4_LITE)
inline constexpr BuildPolicyDefaults kBuildPolicyDefaults{2, true, true, true};
#else
inline constexpr BuildPolicyDefaults kBuildPolicyDefaults{0, false, false, false};
#endif

} // namespace strata::program
