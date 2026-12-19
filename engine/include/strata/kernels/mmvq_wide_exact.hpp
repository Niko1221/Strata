// include/strata/kernels/mmvq_wide_exact.hpp - opt-in single-pass 0-ULP wide MMVQ (ncols = 9..16).
//
// Default OFF (0): stock native_mmvq.cu splits ncols > 8 into <= 8-column passes, reading every dense weight matrix
// twice for ncols = 9..16 (e.g. 250 Q8_0 GEMMs + Q6_K lm_head in wide batch-16 decode graphs).
// STRATA_MMVQ_WIDE_EXACT=1: single-pass native_mmvq_multi_kernel<F, NCOLS, WARPS=4, ROWS=1, TS, false> via launch_pdl
//   for Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and IQ4_XS (23) when STRATA_VERIFY_MAX_T > 8 and g_multi_exact.
//   tmp[NCOLS][1] holds <= 16 floats (same accumulator footprint as ROWS=2, NCOLS=8) and <= 6 KiB SMEM.
// Every column runs the exact same F::load, F::apply, per-warp partial order (0..3), and warp_sum / s26ts::tsum<16>
// butterfly as ncols=1 and 2x ncols=8, guaranteeing bit-for-bit identical FP32 outputs (0-ULP) with 0 MiB extra VRAM.
//
// Header-only, pure C++17, zero CUDA/HIP/Metal/SYCL types so every backend and GPU-free unit test compiles it cleanly.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Strict parse for STRATA_MMVQ_WIDE_EXACT:
///   "1" -> 1 (ROWS=1 single-pass ncols=9..16 for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS)
///   anything else (nullptr, "", "0", "2", "01", "3", "true", ...) -> 0 (OFF, stock split path)
inline int mmvq_wide_exact_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    return v[0] == '1' ? 1 : 0;
}

/// Dense GGML types instantiated for single-pass wide exact MMVQ (keeps nvcc compile cost bounded).
inline constexpr bool mmvq_wide_exact_type_ok(int ggml_type) noexcept {
    return ggml_type == 8 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 23;
}

/// Rows per CTA selected for (mode, ggml_type); 0 means decline (fall back to stock <= 8 chunk split).
inline constexpr int mmvq_wide_exact_rows(int mode, int ggml_type) noexcept {
    return (mode == 1 && mmvq_wide_exact_type_ok(ggml_type)) ? 1 : 0;
}

/// Full launch eligibility check for single-pass wide exact MMVQ.
inline constexpr bool mmvq_wide_exact_eligible(int mode, bool multi_exact, int ggml_type, int ncols,
                                               int max_ncols) noexcept {
    return mmvq_wide_exact_rows(mode, ggml_type) > 0 && multi_exact && ncols > 8 && ncols <= max_ncols;
}

/// Shared memory bytes used by native_mmvq_multi_kernel's partial[WARPS - 1][NCOLS][ROWS][WARP].
inline constexpr int mmvq_wide_exact_smem_bytes(int ncols, int rows = 1, int warps = 4, int warp = 32) noexcept {
    const int nw_m1 = (warps - 1) > 0 ? (warps - 1) : 1;
    return nw_m1 * ncols * rows * warp * 4;
}

/// Expected transposed butterfly width P = pow2_ceil(NCOLS * ROWS) for s26ts::tsum<P>.
inline constexpr int mmvq_wide_exact_tsum_p(int ncols, int rows = 1) noexcept {
    const int v = ncols * rows;
    return v <= 1 ? 1 : v <= 2 ? 2 : v <= 4 ? 4 : v <= 8 ? 8 : v <= 16 ? 16 : 32;
}

}  // namespace strata::kernels
