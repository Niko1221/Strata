// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) decode / prefill speed-ups ported from alesha-pro/Strata qwen4-opt (0d42d69f1a).
//
// STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for the q4_lite shape only.  Every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...)
// leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and `q4_opt_enabled()` is a constant false there.
// In a q4_lite build STRATA_Q4_OPT=0 in the environment switches the changes off again (the unpatched engine's paths, for an A/B on the same binary).
#pragma once

#include <cstdlib>

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
#include "strata/core/rdna23_opt.hpp"
#endif

namespace strata::core {

#ifdef STRATA_Q4_OPT
inline bool q4_opt_enabled() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    return env >= 0 ? (env != 0) : strata::core::rdna23_active();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_OPT"); return v == nullptr || v[0] != '0'; }();
    return on;
#endif
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only)
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_enabled() && n_expert == 256 && k == 8; }

}  // namespace strata::core
