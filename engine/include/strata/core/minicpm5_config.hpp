// MiniCPM5 15B-A2.5B runtime configuration & GFX1200 desktop-safety planner.
//
// Complements `minicpm5_router.hpp` by capturing the architecture differences from Qwen3.6
// (`head_dim=128`, no Q/K norm, separate attention gate, dense first FFN, sigmoid/top-16
// router with ungated shared expert) and computing safe VRAM / RAM / duty-cycle limits for
// display-attached AMD RDNA4 (GFX1200, RX 9060 XT 16GB + 64GB DDR5-6400).
#pragma once

#include "strata/core/gpu_duty_limiter.hpp"

#include <cstdint>
#include <string>

namespace strata::core {

struct MiniCPM5Arch {
    static constexpr int kHeadDim = 128;
    static constexpr bool kHasQkNorm = false;
    static constexpr bool kHasSeparateAttnGate = true;
    static constexpr bool kDenseFirstFfn = true;
    static constexpr int kNumExperts = 160;
    static constexpr int kTopK = 16;
    static constexpr bool kSharedExpertGated = false;
    static constexpr bool kNormalizeWeights = true;
    static constexpr float kRouterWeightScale = 3.66f;
    static constexpr const char* kGatingFunc = "sigmoid";
};

struct MiniCPM5RuntimePlan {
    uint64_t total_vram_mib = 0;
    uint64_t engine_vram_budget_mib = 0;
    uint64_t reserve_vram_mib = 0;
    int gpu_usage_limit_percent = 100;
    bool cpu_expert_offload = false;
    bool valid = false;
    std::string note;
};

/// Build a safe runtime plan for MiniCPM5 on a given GPU/RAM host.
/// `user_vram_cap_mib` and `user_reserve_mib` come from `--vram-mib` / `--vram-reserve-mib`
/// (0 means use the desktop-safe default).
inline MiniCPM5RuntimePlan plan_minicpm5_runtime(
    uint64_t total_vram_mib,
    uint64_t total_ram_mib,
    uint64_t model_footprint_mib,
    uint64_t user_vram_cap_mib = 0,
    uint64_t user_reserve_mib = 0,
    int gpu_usage_limit_percent = 0) {
    MiniCPM5RuntimePlan p;
    p.total_vram_mib = total_vram_mib;
    p.reserve_vram_mib = user_reserve_mib > 0 ? user_reserve_mib : GpuSafetyDefaults::kDesktopReserveMib;
    p.engine_vram_budget_mib = safe_vram_budget_mib(total_vram_mib, user_vram_cap_mib, p.reserve_vram_mib);
    p.gpu_usage_limit_percent =
        gpu_usage_limit_percent > 0 ? std::clamp(gpu_usage_limit_percent, 1, 100)
                                    : GpuSafetyDefaults::kSafeDutyLimitPercent;

    if (p.engine_vram_budget_mib == 0) {
        p.valid = false;
        p.note = "no usable VRAM left after desktop reserve";
        return p;
    }

    if (model_footprint_mib <= p.engine_vram_budget_mib) {
        p.cpu_expert_offload = false;
        p.valid = true;
        p.note = "fits fully in VRAM with desktop compositor headroom";
    } else if (model_footprint_mib <= p.engine_vram_budget_mib + (total_ram_mib * 3 / 4)) {
        p.cpu_expert_offload = true;
        p.valid = true;
        p.note = "uses hybrid VRAM + host RAM expert offload (safe for RX 9060 XT 16GB + 64GB DDR5)";
    } else {
        p.cpu_expert_offload = true;
        p.valid = false;
        p.note = "model footprint exceeds VRAM + safe host RAM budget";
    }
    return p;
}

}  // namespace strata::core
