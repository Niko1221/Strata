#pragma once
// Cleanroom RAM/VRAM Quantization Advisor & Quality-Tier Specification for Hy4.1-Flash (Plan 3 V4 + V5).
//
// Encodes the Plan 3 V4 RAM x VRAM selection matrix (fitting all experts in RAM whenever possible
// before invoking the SSD tier S2) and the Plan 3 V5 / Plan 2 J1 quality gate thresholds.

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::hy4_flash {

enum class QuantQualityTier {
    Normal = 0,       ///< KL <= 0.025, top-1 >= 96.5% (eligible as Q4_K_M default replacement)
    LessMemory = 1,   ///< KL <= 0.10  (recommended for 64 GB RAM / higher speed)
    WithWarning = 2,  ///< KL <= 0.30  (32 GB RAM / ultra-tight configs)
};

struct QuantRecommendation {
    const char* quant_name = "Q4_K_M";
    const char* mode = "full";           ///< "full", "split", or "ssd_store"
    double expert_gib = 83.4;
    double ref_kl = 0.0194;
    double ref_top1_pct = 97.0;
    QuantQualityTier tier = QuantQualityTier::Normal;
    bool needs_ssd_store = false;
    const char* note = "";
};

/// Plan 3 V4 table: choose best Hy4.1-Flash quant & placement for (ram_gib, vram_gib).
/// Reserves 16 GiB host RAM for OS, buffers, and dense/KV headroom per Plan 3 V4.
inline QuantRecommendation recommend_hy41_quant(double ram_gib, double vram_gib, bool ssd_store_available = true) noexcept {
    if (ram_gib >= 120.0) {
        return {"Q4_K_M", "full", 83.4, 0.0136, 97.5, QuantQualityTier::Normal, false,
                "All experts fit in RAM; IQ3_S optional for ~1.36-1.43x higher tok/s"};
    }
    if (ram_gib >= 90.0) {
        if (vram_gib >= 22.0) {
            return {"IQ4_XS", "full", 73.5, 0.0229, 96.8, QuantQualityTier::Normal, false,
                    "IQ4_XS fits full in RAM (or Q4_K_M in --resident-experts split mode)"};
        }
        return {"IQ4_XS", "full", 73.5, 0.0229, 96.8, QuantQualityTier::Normal, false,
                "IQ4_XS fits full in RAM with Normal quality tier (KL <= 0.025)"};
    }
    if (ram_gib >= 60.0) {
        if (vram_gib >= 30.0) {
            return {"IQ3_S", "split", 59.8, 0.0268, 96.7, QuantQualityTier::LessMemory, false,
                    "IQ3_S fits cleanly in 32 GB VRAM + 64 GB RAM split with zero SSD reads"};
        }
        if (vram_gib >= 22.0) {
            return {"IQ3_XXS", "split", 53.0, 0.0437, 95.6, QuantQualityTier::LessMemory, false,
                    "IQ3_XXS split fits zero-SSD (IQ3_S also viable with Direct-IO SSD store)"};
        }
        if (ssd_store_available) {
            return {"IQ2_M", "full", 44.9, 0.1084, 93.6, QuantQualityTier::WithWarning, false,
                    "IQ2_M fits zero-SSD (~35 tok/s); IQ3_S available via Direct-IO SSD store for lower KL"};
        }
        return {"IQ2_M", "full", 44.9, 0.1084, 93.6, QuantQualityTier::WithWarning, false,
                "IQ2_M fits in 64 GB RAM without SSD reads"};
    }
    if (ram_gib >= 44.0) {
        if (vram_gib >= 30.0) {
            return {"IQ2_M", "split", 44.9, 0.1084, 93.6, QuantQualityTier::WithWarning, false,
                    "IQ2_M fits in 32 GB VRAM + 48 GB RAM split"};
        }
        if (vram_gib >= 22.0) {
            return {"IQ2_CH", "split", 41.5, 0.2742, 88.6, QuantQualityTier::WithWarning, false,
                    "IQ2_CH split fits zero-SSD (IQ2_M available with Direct-IO SSD store)"};
        }
        return {"IQ2_M", "ssd_store", 44.9, 0.1084, 93.6, QuantQualityTier::WithWarning, true,
                "IQ2_M with Direct-IO SSD store (S2)"};
    }
    return {"IQ2_CH", "ssd_store", 41.5, 0.2742, 88.6, QuantQualityTier::WithWarning, true,
            "32 GB RAM: IQ2_CH with Direct-IO SSD store (do not use Q4_K_M on 32 GB RAM)"};
}

/// Plan 3 V5 quality gate thresholds.
struct QualityGateLimits {
    double max_kl = 0.025;
    double min_top1_pct = 96.5;
    int max_tool_regressions = 2;       ///< out of 40 tool-call prompts
    double max_prompt_dequant_kl = 0.0016; ///< Plan 3 V3 threshold for prompt kernel expansion
};

inline QualityGateLimits quality_gate_limits(QuantQualityTier tier) noexcept {
    switch (tier) {
    case QuantQualityTier::Normal:      return {0.025, 96.5, 2, 0.0016};
    case QuantQualityTier::LessMemory:  return {0.100, 94.0, 2, 0.0016};
    case QuantQualityTier::WithWarning: return {0.300, 87.0, 2, 0.0016};
    }
    return {0.025, 96.5, 2, 0.0016};
}

inline const char* quality_tier_name(QuantQualityTier tier) noexcept {
    switch (tier) {
    case QuantQualityTier::Normal:      return "normal";
    case QuantQualityTier::LessMemory:  return "less-memory";
    case QuantQualityTier::WithWarning: return "warning";
    }
    return "unknown";
}

/// Print startup RAM/VRAM quant advisory (Plan 3 V4 + W3 desktop VRAM hint).
inline void log_startup_quant_advisory(double ram_gib, double vram_total_gib, double vram_free_gib,
                                       double model_expert_gib) {
    const QuantRecommendation rec = recommend_hy41_quant(ram_gib, vram_total_gib, true);
    std::fprintf(stderr,
                 "HY4_FLASH_QUANT_ADVISORY ram=%.1fGiB vram=%.1fGiB(free=%.1fGiB) loaded_experts=%.1fGiB "
                 "recommended=%s mode=%s tier=%s\n",
                 ram_gib, vram_total_gib, vram_free_gib, model_expert_gib,
                 rec.quant_name, rec.mode, quality_tier_name(rec.tier));
    // Plan 3 W3: print a hint if > 0.5 GiB VRAM is already occupied by desktop/other apps before load.
    if (vram_total_gib > 0.0 && (vram_total_gib - vram_free_gib) > 0.55) {
        std::fprintf(stderr,
                     "HY4_FLASH_VRAM_HINT %.2f GiB VRAM in use before load; moving display output to iGPU "
                     "recovers hot expert slots (+3-5%% on 16 GB GPUs)\n",
                     vram_total_gib - vram_free_gib);
    }
}

} // namespace strata::hy4_flash
