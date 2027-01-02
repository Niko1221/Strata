// include/strata/core/wide_lfuse_16.hpp - opt-in 0-ULP T=9..16 lfuse + hits_in_combine contract (header-only, C++17).
//
// STRATA_WIDE_LFUSE_16=1 (strictly default OFF; unset, "0", or invalid -> 100% byte-identical stock D==M):
//   In wide verify builds (kVerifyMaxT > 8, e.g. 16 for B=8+MTP or B=16), verify.cpp previously capped:
//     1. lfuse_on(n) at n <= 8 (and bf16_gemv_fp32_mmvf_multi_aux at n_tok <= 8), falling back at T=9..16 to
//        separate shared-expert gate BF16 GEMV + sigmoid_scale_rows + plain combine kind 1 (+80 launches/window
//        and 40 extra shared_ HBM round-trips per layer on AR=1).
//     2. hits_in_combine at n <= 8 (verify.cpp:4024,4111), even though native_moe_combine_hits_supported and
//        native_moe_combine_multi_hits_added already support 1..kVerifyMaxT (+40 moe_hit_add launches/window on AR=0).
//
//   Enabling STRATA_WIDE_LFUSE_16=1 lifts both guards to n <= min(kVerifyMaxT, 16) (while guarding lfuse_on OFF
//   whenever sh_w64_tc handles n to preserve 0-ULP parity):
//     - When STRATA_BF16_TC=0 (or HIP / SM<80), routes T=9..16 router+aux BF16 GEMVs through a single 2D blockIdx.y
//       8-token-tiled kernel (bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8>) preserving the exact 8-row register
//       footprint (STACK:0) and identical ascending pair FMA + warp/CTA reduction order (-80 launches/window, 0-ULP).
//     - When STRATA_BF16_TC=1 (default SM80+ CUDA), runs the stock TC router + stock scalar aux gate on L2-hot x and
//       defers sigmoid+scale into combine kind 3 (-40 launch_sigmoid_scale_rows launches/window, 0-ULP).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::core {

/// Strict opt-in parser for STRATA_WIDE_LFUSE_16: only exact "1" enables; everything else -> false.
inline constexpr bool wide_lfuse_16_parse(const char* env) noexcept {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// Process-wide STRATA_WIDE_LFUSE_16 toggle (strictly default OFF; disabled on Metal/SYCL).
inline bool wide_lfuse_16_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WIDE_LFUSE_16");
        return v != nullptr && v[0] == '1' && wide_lfuse_16_parse(v);
    }();
    return on;
#endif
}

/// Effective upper token bound for lfuse_on(n) and hits_in_combine:
/// 8 when disabled (byte-identical stock), or clamp(verify_max_t, 8, 16) when enabled.
/// Strictly capped at 16 even in STRATA_WINDOW_MAX_T=32/64 builds so T>=24 sh_w64_tc paths stay untouched.
inline constexpr int wide_lfuse_16_max_n(int verify_max_t, bool enabled) noexcept {
    if (!enabled) return 8;
    const int capped = verify_max_t > 16 ? 16 : verify_max_t;
    return capped > 8 ? capped : 8;
}

/// Whether wide (T > 8) lfuse_on must yield to sh_w64_tc so sh_w64_tc keeps its inline fused sigmoid*down
/// (0-ULP contract: setting gate_deferred=true when sh_w64_tc runs breaks 0-ULP and saves 0 launches).
/// `sh_w64_tc_min_tok`: 0 when sh_w64_tc is disabled, 24 for mode 1 (default sm_120), 9 for mode >= 2.
inline constexpr bool wide_lfuse_16_blocked_by_sh_w64_tc(int n, int sh_w64_tc_min_tok) noexcept {
    return n > 8 && sh_w64_tc_min_tok > 0 && n >= sh_w64_tc_min_tok;
}

/// Number of 8-token blockIdx.y tiles for bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8>.
inline constexpr int wide_lfuse_16_token_tiles(int n_tok) noexcept {
    return n_tok > 0 ? (n_tok + 7) / 8 : 0;
}

/// Token span [t0, t0 + nt) owned by tile ty of bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8>.
inline constexpr int wide_lfuse_16_tile_count(int n_tok, int ty) noexcept {
    const int rem = n_tok - ty * 8;
    if (rem <= 0) return 0;
    return rem < 8 ? rem : 8;
}

/// Pure eligibility contract for bf16_gemv_fp32_mmvf_multi_aux wide (T=9..16) single-launch 2x8 sub-tiled path.
/// Leaves T <= 8 untouched on the existing stock kernel and respects !rows and !bf16_tc.
inline constexpr bool wide_lfuse_16_aux_eligible(bool enabled, bool not_rows, bool not_bf16_tc,
                                                 int n_tok, int verify_max_t, int64_t n_out,
                                                 int64_t n_in, int64_t ldx, int block_size) noexcept {
    const int max_n = wide_lfuse_16_max_n(verify_max_t, enabled);
    return enabled && not_rows && not_bf16_tc &&
           max_n > 8 && n_tok > 8 && n_tok <= max_n &&
           n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 && block_size == 256;
}

/// Pure eligibility contract for SM80+ default STRATA_BF16_TC=1 wide (T=9..16) gate-deferral path:
/// preserves exact stock TC router + stock scalar aux gate, then folds sigmoid+scale into combine kind 3 (-40 launches/window).
inline constexpr bool wide_lfuse_16_tc_defer_eligible(bool enabled, bool not_rows, bool bf16_tc,
                                                      int n_tok, int verify_max_t, int64_t n_out,
                                                      int64_t n_in, int64_t ldx, int64_t ldy_aux) noexcept {
    const int max_n = wide_lfuse_16_max_n(verify_max_t, enabled);
    return enabled && not_rows && bf16_tc &&
           max_n > 8 && n_tok > 8 && n_tok <= max_n &&
           n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 && ldy_aux >= 1;
}

/// Whether launch_combine<ZADD, GATED> may take combine_k_vec4 for wide (T > 8) gated combines even when
/// !nv8211_current(). Leaves T <= 8 and default-OFF 100% byte-identical while preventing 4x bandwidth demotion
/// and HIP scalar-vs-vec4 FMA contraction drift at T=9..16 (combine_k_vec4<true,true> uses explicit fmaf + __fmul_rn).
inline constexpr bool wide_lfuse_16_gated_vec4_allowed(bool enabled, bool gated, int n_tok) noexcept {
    return enabled && gated && n_tok > 8;
}

/// Emit a one-time diagnostic banner ONLY when STRATA_WIDE_LFUSE_16=1 is active in a wide build.
inline void wide_lfuse_16_log_once(int verify_max_t, bool enabled, int sh_w64_tc_min_tok = 0,
                                   bool fuse_hits_active = false) {
    const int max_n = wide_lfuse_16_max_n(verify_max_t, enabled);
    if (!enabled || max_n <= 8) return;
    static const bool logged = [max_n, sh_w64_tc_min_tok, fuse_hits_active] {
        std::fprintf(stderr,
                     "strata verify: STRATA_WIDE_LFUSE_16=1 active (T=9..%d: router+gate 1-launch when STRATA_BF16_TC=0 "
                     "or TC-router + combine-kind-3 sigmoid fold when STRATA_BF16_TC=1; sh_w64_tc_min_t=%d; "
                     "hits_in_combine=%s)\n",
                     max_n, sh_w64_tc_min_tok, fuse_hits_active ? "on" : "off");
        return true;
    }();
    (void) logged;
}

}  // namespace strata::core
