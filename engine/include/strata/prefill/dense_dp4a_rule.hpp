// include/strata/prefill/dense_dp4a_rule.hpp - pure dispatch rule for the CUDA __dp4a dense prefill
// GEMM path (Q8_0 / Q4_K / Q5_K / Q6_K) targeting non-Tensor-Core GPUs with hardware __dp4a.
//
// Auto-enabled ONLY on measured non-Tensor-Core Turing sm_75 cards (GTX 16xx / TU116-TU117).
// Other non-TC sm_61+ cards (e.g. Pascal GTX 10xx / Tesla P40, Quadro T400..T2000) can opt in via
// STRATA_PREFILL_DENSE_DP4A=1. All Tensor-Core GPUs (RTX 20xx+, Tesla T4/V100/A100/H100) stay OFF
// by default so cuBLAS / Tensor Core paths remain byte-identical.
//
// Override: STRATA_PREFILL_DENSE_DP4A=0 disables everywhere; =1 forces on any sm_61+ CUDA card.
// Pure header: no CUDA, no environment reads (caller passes env text and device properties).
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::prefill::dense_dp4a {

inline int parse_env(const char* v) noexcept {
    if (v == nullptr || v[0] == 0) return -1;
    return (v[0] == '0' && v[1] == 0) ? 0 : 1;
}

inline bool contains_ci(const char* hay, const char* needle) noexcept {
    if (hay == nullptr || needle == nullptr || needle[0] == 0) return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = hay; *p != 0; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] != 0 &&
               std::tolower(static_cast<unsigned char>(p[i])) ==
                   std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

inline bool is_gtx16_name(const char* gpu_name) noexcept {
    if (gpu_name == nullptr || gpu_name[0] == 0) return false;
    if (contains_ci(gpu_name, "RTX") || contains_ci(gpu_name, "TITAN")) return false;
    return contains_ci(gpu_name, "GTX 16") || contains_ci(gpu_name, "GTX16");
}

inline bool card_default(int cc_major, int cc_minor, const char* gpu_name) noexcept {
    return (cc_major == 7 && cc_minor == 5) && is_gtx16_name(gpu_name);
}

inline bool enabled(int env_state, int cc_major, int cc_minor, const char* gpu_name) noexcept {
    const int cc = cc_major * 10 + cc_minor;
    if (cc < 61) return false;                                        // __dp4a requires sm_61+
    if (env_state == 0) return false;
    if (env_state == 1) return true;
    return card_default(cc_major, cc_minor, gpu_name);
}

inline bool shape_ok(int ggml_type, int64_t T, int64_t N, int64_t K, int64_t ldx) noexcept {
    if (T < 32 || N <= 0 || K <= 0) return false;
    if (ldx != 0 && ldx != K) return false;
    if ((K % 32) != 0) return false;
    if (ggml_type == 8) return true;                                  // Q8_0
    if (ggml_type == 12 || ggml_type == 13 || ggml_type == 14)        // Q4_K / Q5_K / Q6_K
        return (K % 256) == 0;
    return false;
}

}  // namespace strata::prefill::dense_dp4a
