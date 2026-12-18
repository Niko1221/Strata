// include/strata/core/ar_router_exact.hpp - Opt-in CUDA all-resident 256x8 router parity switch.
//
// Background: on q4_lite (STRATA_Q4_OPT=1, NE=256, K=8), AR=0 routes via native_router.cu's
// route_topk_logits<256, 8> (compiled with nvcc --use_fast_math: --ftz=true, __expf, div.full.ftz.f32),
// whereas stock AR=1 fuses routing into verify_kernels.cu's route_and_plan_256x8 (or PLAN=true of
// router_gemv_and_plan_256x8), compiled without --use_fast_math (IEEE expf + /, no FTZ). That TU split
// causes 1-8 ULP differences on ~70% of routed weights from T=1/k=0 across all 40 layers, which
// compounds across deep autoregressive steps into token flips vs AR=0.
//
// STRATA_AR_ROUTER_EXACT (CUDA-only, strictly opt-in; default 0 / unset = 100% byte-identical stock):
//   0 (default, unset, "", or unrecognized) : untouched stock AR=1 (IEEE expf + / in fused plan).
//   1 (fused fast-math, 0 extra launches)   : keep fused route_and_plan_256x8_{t1,m4,m8,w64} and
//                                             router_gemv_and_plan_256x8(PLAN=true) (0 B VRAM, full
//                                             LFUSE + DF_PDL + combine kind 3 parity), matching
//                                             native_router.cu's --use_fast_math (.ftz logit/sub flush,
//                                             __expf, and div.full.ftz.f32) for 0-ULP weight parity.
//   2 (unfused same-binary oracle)          : skip fused 256x8 plan under AR=1 so AR=1 executes the
//                                             exact same native_router_topk_logits (or PLAN=false
//                                             router_gemv_and_plan_256x8 when STRATA_ROUTER_FUSED=1)
//                                             kernel binary as AR=0 followed by resident_plan().
//
// Dependency-free C++17 header: compiles cleanly across CUDA, HIP, Metal, SYCL, and CPU builds.
#pragma once

#include <cstdlib>

namespace strata::core {

enum class ArRouterPath : int {
    kStockFused = 0,
    kExactFastMathFused = 1,
    kUnfusedNativePlusPlan = 2,
};

/// Clamp a parsed integer mode to the valid set {0, 1, 2}; anything else fails closed to 0 (OFF).
inline constexpr int ar_router_exact_normalize(int raw) noexcept {
    return (raw == 1 || raw == 2) ? raw : 0;
}

/// Strict fail-closed parser for STRATA_AR_ROUTER_EXACT:
///   "1" -> 1, "2" -> 2, anything else (nullptr, "", "0", "3", "-1", "01", "1 ", " 1", "true") -> 0.
inline int parse_ar_router_exact_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    return ar_router_exact_normalize(std::atoi(v));
}

/// Process-wide cached mode read from STRATA_AR_ROUTER_EXACT (CUDA-only; always 0 on HIP/Metal/SYCL).
inline int ar_router_exact_mode() noexcept {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    static const int mode = []() noexcept {
        const char* v = std::getenv("STRATA_AR_ROUTER_EXACT");
        if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
        return ar_router_exact_normalize(std::atoi(v));
    }();
    return mode;
#else
    return 0;
#endif
}

inline constexpr bool ar_router_exact_fused(int mode) noexcept {
    return mode == 1;
}

inline bool ar_router_exact_fused() noexcept {
    return ar_router_exact_fused(ar_router_exact_mode());
}

inline constexpr bool ar_router_exact_unfused(int mode) noexcept {
    return mode == 2;
}

inline bool ar_router_exact_unfused() noexcept {
    return ar_router_exact_unfused(ar_router_exact_mode());
}

/// Pure dispatch contract: whether AR=1 may use a fused 256x8 router+plan kernel.
inline constexpr bool ar_router_want_fused_plan(bool ar_on, bool rs_on, bool has_d_res,
                                                bool supported, int mode) noexcept {
    return ar_on && !ar_router_exact_unfused(mode) && !rs_on && has_d_res && supported;
}

/// Pure dispatch contract for router_gemv_and_plan_256x8: PLAN=false always uses fast-math
/// (matching native_router.cu); PLAN=true uses fast-math iff mode==1, else stock IEEE.
inline constexpr bool ar_router_use_fast_math(bool do_plan, int mode) noexcept {
    return !do_plan || ar_router_exact_fused(mode);
}

/// Pure dispatch contract for the verify.cpp 256x8 route+plan selection under route_native_multi.
inline constexpr ArRouterPath ar_router_select_path(bool ar_on, bool rs_on, bool has_d_res,
                                                    bool supported, bool n_in_range,
                                                    int mode) noexcept {
    if (!n_in_range || !ar_router_want_fused_plan(ar_on, rs_on, has_d_res, supported, mode)) {
        return ArRouterPath::kUnfusedNativePlusPlan;
    }
    return ar_router_exact_fused(mode) ? ArRouterPath::kExactFastMathFused : ArRouterPath::kStockFused;
}

}  // namespace strata::core
