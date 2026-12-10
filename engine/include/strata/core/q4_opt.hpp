// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) decode / prefill speed-ups ported from alesha-pro/Strata qwen4-opt (0d42d69f1a).
//
// STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for the q4_lite shape only.  Every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...)
// leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and `q4_opt_enabled()` is a constant false there.
// In a q4_lite build STRATA_Q4_OPT=0 in the environment switches the changes off again (the unpatched engine's paths, for an A/B on the same binary).
//
// On HIP the paths are OFF at run time except on the cards that switch them on: the STRATA_RDNA23 cards (rdna23_active(), strata/core/rdna23_opt.hpp) and, in a build
// with -DSTRATA_HALO_Q4_BUILD=ON (off by default), the Strix Halo with STRATA_HALO_Q4=1 (gfx1151, 40 CUs, integrated: strata/core/halo_q4.hpp).  A gfx1100 or any
// other card running that binary takes the paths it took before.  STRATA_HALO_Q4_EXACT=1 keeps the bitwise parts only (the 256 x 8 router on the
// logits rounds its weights differently from router_top10: q4_router_fast is false there).
#pragma once

#include <cstdio>
#include "strata/core/q4_arch_switch.hpp"

#include <cstdlib>

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
#include "strata/core/rdna23_opt.hpp"
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
#include "strata/core/halo_q4.hpp"
#endif
#endif

namespace strata::core {

/// opt-in STRATA_Q4_OPT=1 (exactly "1") on a wave32 HIP q4_lite build: the q4_lite paths on any wave32 card (not only where rdna23_active() /
/// halo_q4_active() turn them on), including the fused 256 x 8 router/plan, match-any resident plan and fused MTP pick kernels that
/// verify_kernels.cu builds for wave32 HIP in a -DSTRATA_HIP_WAVE32_KERNELS=ON build only.  LOSSY: q4_router_fast changes the routing weights.  Unset (the default) or any other value: false,
/// and every HIP path is upstream's.  A constant false on CUDA, on gfx906 (wave64) and without STRATA_Q4_OPT.
#if defined(STRATA_Q4_OPT) && (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
inline bool q4_opt_hip_forced() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        const bool f = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (f)
            std::fprintf(stderr, "[strata] STRATA_Q4_OPT=1: q4_lite paths forced on on HIP, incl. the fused 256x8 "
                                 "router/plan on wave32 cards in a STRATA_HIP_WAVE32_KERNELS build (LOSSY: q4_router_fast changes routing weights)\n");
        return f;
    }();
    return on;
}
#else
constexpr bool q4_opt_hip_forced() { return false; }
#endif

#if defined(STRATA_Q4_OPT)
inline bool q4_opt_enabled() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // The HIP q4_lite build defines STRATA_Q4_OPT only so the STRATA_RDNA23 cards (RX 7900 XT, RX 6700 XT) can take these paths: on HIP they are on
    // only where rdna23_active() says so, and STRATA_Q4_OPT=0 switches them off there.  Every other AMD card runs what a build without the macro ran
    // (0.1.75.1), whatever STRATA_Q4_OPT says; the compile-time-only sites (native_bf16.cu, verify_kernels.cu) ask this through their `fast` bits.
    static const bool env_off = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return v != nullptr && v[0] == '0';
    }();
    if (env_off) return false;
    if (q4_opt_hip_forced()) return true;   // opt-in STRATA_Q4_OPT=1 (wave32 HIP only)
    if (strata::core::rdna23_active()) return true;
    if (strata::core::q4_arch_enabled()) return true;
#if defined(STRATA_HALO_Q4_BUILD)
    return strata::core::halo_q4_active();   // the Strix Halo (STRATA_HALO_Q4=1 on a gfx1151, 40 CUs, integrated); a build without STRATA_HALO_Q4_BUILD never asks
#else
    return false;
#endif
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_OPT"); return v == nullptr || v[0] != '0'; }();
    return on;
#endif
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

/// a q4_lite speed-up that does not round exactly as the path it replaces: on CUDA whenever q4_opt_enabled() (as before); on the HIP Strix Halo build
/// not under STRATA_HALO_Q4_EXACT=1, and under STRATA_Q4_ARCH=1 not under STRATA_Q4_ARCH_EXACT=1 / STRATA_EXACT=1
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !halo_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#else
inline bool q4_opt_lossy() { return q4_opt_enabled() && !(q4_arch_enabled() && q4_arch_exact()); }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only).  The router on the logits
/// picks the same experts as router_top10 but its weights are within fp32 rounding of it: a lossy part.
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_lossy() && n_expert == 256 && k == 8; }

}  // namespace strata::core
