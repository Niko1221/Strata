// include/strata/core/sh_q8_reuse.hpp - Pure-C++17 opt-in contract for STRATA_SH_Q8_REUSE=1.
//
// Default OFF (0): stock verify.cpp path stays 100% byte-identical.
// Opt-in STRATA_SH_Q8_REUSE=1: when STRATA_QFUSE=1 (gr_read_group(1)) has already written the
// exact Q8_1 quantization of xm into nat_xq_ on stream cs strictly before ev_fork_, allow
// shared_expert_multi on sh_stream (both sh_fork=true and sh_fork=false, all n=1..kVerifyMaxT,
// without requiring #8211 shared_expert_w64_tc_enabled()) to reuse nat_xq_ directly on native
// non-Hadamard, non-Q4S layers.
//
// Safety invariants enforced by sh_q8_reuse_eligible():
//   1. q8_ffn == true: gr_read_group(1) actually wrote nat_xq_ on cs prior to ev_fork_.
//   2. lay_native && layer_in_bounds: native expert layout matches Q8_1 block format.
//   3. !had_gu && !is_q4s: nat_xq_ is strictly read-only for the rest of the layer on both cs
//      and sh_cs_ (Hadamard-folded layers overwrite nat_xq_ on cs at verify.cpp:3880; Q4S layers
//      use FWHT-128 nat_xr_).
//   4. has_nat_xq && disjoint_swiglu_dst: shared_expert_multi writes its SwiGLU Q8_1 output into
//      nw.q8_1 (sh_xq_ / xq_), strictly disjoint from nat_xq_.
//
// Dependency-free C++17 header: compiles cleanly across CUDA, HIP, Metal, SYCL, and CPU tests.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Strict parse for STRATA_SH_Q8_REUSE:
///   "1" -> true (opt-in zero-copy Q8_1 reuse in verify.cpp shared_expert_multi)
///   anything else (nullptr, "", "0", "01", "2", "true", ...) -> false (OFF, stock path)
inline constexpr bool sh_q8_reuse_parse(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Full safety and eligibility predicate for opt-in shared-expert Q8_1 reuse.
inline constexpr bool sh_q8_reuse_eligible(bool opt_in, bool q8_ffn, bool lay_native,
                                           bool layer_in_bounds, bool had_gu, bool is_q4s,
                                           bool has_nat_xq, bool disjoint_swiglu_dst = true) noexcept {
    return opt_in && q8_ffn && lay_native && layer_in_bounds && !had_gu && !is_q4s &&
           has_nat_xq && disjoint_swiglu_dst;
}

/// Byte offset into nat_xq_ for token group starting at token `tb` with hidden width `n_embd`.
/// Matches verify.cpp:2322 (`a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36`) and
/// verify.cpp:3843 (`nat_xq_ + (size_t) tb * (N / 32) * 36`) for both G=1 (tb=0) and G=2 (tb>0).
inline constexpr std::size_t sh_q8_reuse_byte_offset(int tb, int64_t n_embd) noexcept {
    return static_cast<std::size_t>(tb) * static_cast<std::size_t>(n_embd / 32) * 36u;
}

/// Combined x_q8_1_ready selection matching stock verify.cpp when opt_in is false.
inline constexpr bool sh_q8_reuse_effective(bool qdedup, bool w64_reuse, bool opt_in_eligible) noexcept {
    return qdedup || w64_reuse || opt_in_eligible;
}

}  // namespace strata::core
