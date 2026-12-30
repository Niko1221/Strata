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

namespace strata::metal_engine {

inline bool f16_auto_for(const std::string& path, bool streaming, bool is_m5) {
    const size_t k = path.find_last_of("/\\");
    std::string n = k == std::string::npos ? path : path.substr(k + 1);
    for (char& c : n) c = (char) std::toupper((unsigned char) c);
    if (streaming) return n.find("IQ4_XS") != std::string::npos;
    if (is_m5) {
        return n.find("-IQ3_S-") != std::string::npos || n.find("-Q2_0-") != std::string::npos;
    }
    // Resident M1-M4 (Apple7-Apple9): dual-issue FP16 ALU gives +19%..+30% decode speedup on K builds and IQ3_XXS.
    static constexpr const char* kM1M4ResTags[] = {
        "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ3_XXS", "IQ3_S", "Q2_0",
    };
    for (const char* tag : kM1M4ResTags) {
        if (n.find(tag) != std::string::npos) return true;
    }
    return false;
}

}  // namespace strata::metal_engine
