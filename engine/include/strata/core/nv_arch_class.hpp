// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/nv_arch_class.hpp - Unified 12-class NVIDIA architecture classifier.
//
// Strict per-architecture separation for NVIDIA CUDA auto-tuning tables:
//   BW_BIG (RTX PRO 6000 / 5090, sm_120 >= 160 SMs) != BW_SMALL (RTX 5080 / 5070 Ti / 5070 / 5060 Ti / PRO 5000, sm_120 < 160 SMs)
//   != GB10 (DGX Spark, sm_121) != BW_DC (B200 / B300, sm_100 / sm_103) != HOPPER (H100 / H200, sm_90)
//   != ADA (RTX 40 / L40S, sm_89) != AMPERE_DC (A100 / A30, sm_80) != AMPERE (RTX 30 / A4000-A6000, sm_86)
//   != TURING (RTX 20 / T4, sm_75) != VOLTA (V100 / Titan V, sm_70) != PASCAL_GP100 (P100, sm_60) != PASCAL_GP102 (P40 / 1080 Ti, sm_61).
#pragma once

#include "strata/core/emulate.hpp"
#include <cstdint>

namespace strata::core {

enum class NvArchClass : uint8_t {
    Unknown = 0,
    BwBig,
    BwSmall,
    Gb10,
    BwDc,
    Hopper,
    Ada,
    AmpereDc,
    Ampere,
    Turing,
    Volta,
    PascalGp100,
    PascalGp102,
};

constexpr int kBwBigMinSmCount = 160;  // RTX 5090 (170 SMs), RTX PRO 6000 (188 SMs) vs PRO 5000 (110), 5080 (84), 5070 Ti (70)

inline NvArchClass classify_nv_arch(int major, int minor, int sm_count = 0) {
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10;
    const int mn = cc % 10;
    if (mj == 12 && mn == 0) {
        if (sm_count > 0 && sm_count < kBwBigMinSmCount) return NvArchClass::BwSmall;
        return NvArchClass::BwBig;
    }
    if (mj == 12 && mn == 1) return NvArchClass::Gb10;
    if (mj == 10 && (mn == 0 || mn == 3)) return NvArchClass::BwDc;
    if (mj == 9 && mn == 0) return NvArchClass::Hopper;
    if (mj == 8 && mn == 9) return NvArchClass::Ada;
    if (mj == 8 && mn == 0) return NvArchClass::AmpereDc;
    if (mj == 8 && mn == 6) return NvArchClass::Ampere;
    if (mj == 7 && mn == 5) return NvArchClass::Turing;
    if (mj == 7 && (mn == 0 || mn == 2)) return NvArchClass::Volta;
    if (mj == 6 && mn == 0) return NvArchClass::PascalGp100;
    if (mj == 6 && mn == 1) return NvArchClass::PascalGp102;
    return NvArchClass::Unknown;
}

inline const char* nv_arch_class_name(NvArchClass c) {
    switch (c) {
        case NvArchClass::BwBig:       return "sm_120 BW_BIG (Blackwell)";
        case NvArchClass::BwSmall:     return "sm_120 BW_SMALL (Blackwell)";
        case NvArchClass::Gb10:        return "sm_121 GB10 (DGX Spark)";
        case NvArchClass::BwDc:        return "sm_100 BW_DC (Blackwell DC)";
        case NvArchClass::Hopper:      return "sm_90 HOPPER";
        case NvArchClass::Ada:         return "sm_89 ADA (Lovelace)";
        case NvArchClass::AmpereDc:    return "sm_80 AMPERE_DC";
        case NvArchClass::Ampere:      return "sm_86 AMPERE";
        case NvArchClass::Turing:      return "sm_75 TURING";
        case NvArchClass::Volta:       return "sm_70 VOLTA";
        case NvArchClass::PascalGp100: return "sm_60 PASCAL_GP100";
        case NvArchClass::PascalGp102: return "sm_61 PASCAL_GP102";
        default:                       return "unknown";
    }
}

}  // namespace strata::core
