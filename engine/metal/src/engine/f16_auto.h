#pragma once
// engine/metal/src/engine/f16_auto.h - per-generation automatic STRATA_METAL_F16 (gemv16) policy.
//
// Strictly separates Apple Silicon generations (M1-M4 vs M5):
//   - Streaming (all generations): preserves the existing streamed IQ4_XS policy; streamed K builds stay FP32
//     because SSD expert streaming bottlenecks decode (-1 to -2% with F16 half-plane prep).
//   - Resident M5 (is_m5 == true): preserves the existing policy (-IQ3_S- / -Q2_0- only).
//   - Resident M1-M4 (is_m5 == false): enables gemv16 for K builds (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) and IQ3_XXS,
//     plus IQ3_S and Q2_0 (+19% plain decode / +10% MTP measured on Q3_K & Q4_K_S; +30% on M1 Pro IQ3_XXS #9301).
//     Leaves Q8_0 / UD-Q8_K_XL and .strata tiers (Compact / Balanced / Ultra) in FP32 unless requested.
// STRATA_METAL_F16=0 always overrides to FP32; STRATA_METAL_F16=1 always forces FP16.

#include <cctype>
#include <string>
#include <vector>

namespace strata::metal_engine {

inline bool f16_auto_for(const std::string& path, bool streaming, bool is_m5) {
    const size_t k = path.find_last_of("/\\");
    std::string n = k == std::string::npos ? path : path.substr(k + 1);
    for (char& c : n) c = (char) std::toupper((unsigned char) c);
    if (streaming) return n.find("IQ4_XS") != std::string::npos;
    if (is_m5) {
        return n.find("-IQ3_S-") != std::string::npos || n.find("-Q2_0-") != std::string::npos;
    }
    // Resident M1-M4 (Apple7-Apple9): dual-issue FP16 ALU gives +19%..+45% decode speedup on K/IQ2/IQ3 builds.
    static constexpr const char* kM1M4ResTags[] = {
        "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_0",
    };
    for (const char* tag : kM1M4ResTags) {
        if (n.find(tag) != std::string::npos) return true;
    }
    return false;
}

// F16 (q4_lite): dtype-aware FP16 decode selection so renamed files like `trunk40.gguf` (UD-Q4_K_XL on Mac)
// still get M1-M4 +10..45% FP16 decode instead of falling back to filename matching.
// Expert tensor type codes match ggml/strata quant::Type: Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21, IQ2_S=22, IQ4_XS=23, Q2_0=29.
inline bool f16_auto_for_dtypes(const std::string& path, const std::vector<int>& expert_types,
                                bool streaming, bool is_m5) {
    if (f16_auto_for(path, streaming, is_m5)) return true;
    if (expert_types.empty()) return false;
    size_t n_f16_k_iq3 = 0, n_iq4_xs = 0, n_iq3_s = 0, n_q2_0 = 0, n_q8_0 = 0;
    for (int t : expert_types) {
        if (t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29) ++n_f16_k_iq3;
        if (t == 23) ++n_iq4_xs;
        if (t == 21) ++n_iq3_s;
        if (t == 29) ++n_q2_0;
        if (t == 8) ++n_q8_0;
    }
    const size_t total = expert_types.size();
    if (streaming) return n_iq4_xs * 2 >= total;
    if (is_m5) {
        return (n_q2_0 * 2 >= total) || (n_iq3_s * 2 >= total);
    }
    // Resident M1-M4: enable when at least a quarter of routed expert layers are K-quant/IQ3_XXS/IQ3_S/Q2_0
    // and the pack is not predominantly Q8_0 (UD-Q8_K_XL keeps FP32/FQ8).
    return n_q8_0 * 2 < total && n_f16_k_iq3 * 4 >= total;
}

}  // namespace strata::metal_engine
