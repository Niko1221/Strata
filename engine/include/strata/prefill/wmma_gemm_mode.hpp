// include/strata/prefill/wmma_gemm_mode.hpp - how STRATA_WMMA_GEMM chooses the RDNA3 / RDNA3.5 WMMA dense GEMM (gemm.cu, Gemm::bf16 / Gemm::f16, HIP only),
// as a pure function of the variable's text and the prompt length T, so the rule can be tested without a GPU.
//
//   unset, empty or "0"   Off:  never (as before)
//   "auto"                Auto: only for T <= 256 (kAutoMaxT); larger prompts go to hipBLASLt / hipBLAS as they do with the switch off
//   any other value       On:   every T (as before: "1" and any other non-empty text)
//
// Auto is the only new mode.  The caller still applies the shape limits of the WMMA GEMM itself (T >= 16, beta 0 or 1, the shape checks inside
// strata_wmma_gemm_f16 / _bf16).  Auto is LOSSY against hipBLASLt (another summation order), like On.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::prefill {

enum class WmmaGemmMode { Off, On, Auto };

constexpr int64_t kWmmaGemmAutoMaxT = 256;

inline WmmaGemmMode wmma_gemm_mode_from_env(const char* v) {
    if (v == nullptr || v[0] == 0 || v[0] == '0') return WmmaGemmMode::Off;
    return std::strcmp(v, "auto") == 0 ? WmmaGemmMode::Auto : WmmaGemmMode::On;
}

/// does a prompt of T tokens take the WMMA GEMM in this mode (before the GEMM's own shape checks)?
inline bool wmma_gemm_takes(WmmaGemmMode m, int64_t T) {
    return m == WmmaGemmMode::On || (m == WmmaGemmMode::Auto && T <= kWmmaGemmAutoMaxT);
}

}  // namespace strata::prefill
