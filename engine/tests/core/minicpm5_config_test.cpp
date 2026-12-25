// tests/core/minicpm5_config_test.cpp - tests MiniCPM5Arch, runtime planner, and GFX1200 defaults.
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/minicpm5_config.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    using namespace strata::core;
    std::printf("MiniCPM5 config & GFX1200 safety planner\n");

    // Architecture constants match OpenBMB MiniCPM5-15B-A2.5B
    check(MiniCPM5Arch::kHeadDim == 128, "head_dim is 128");
    check(!MiniCPM5Arch::kHasQkNorm, "no Q/K norm");
    check(MiniCPM5Arch::kHasSeparateAttnGate, "separate attention gate enabled");
    check(MiniCPM5Arch::kDenseFirstFfn, "leading dense FFN enabled");
    check(MiniCPM5Arch::kNumExperts == 160, "160 routed experts");
    check(MiniCPM5Arch::kTopK == 16, "top-16 routing");
    check(!MiniCPM5Arch::kSharedExpertGated, "shared expert is ungated");
    check(MiniCPM5Arch::kNormalizeWeights, "weights are normalized");

    // Balanced EXL3 (~8.2 GiB) fits in RX 9060 XT 16 GiB with desktop reserve
    {
        auto plan = plan_minicpm5_runtime(16304, 65536, 8200);
        check(plan.valid, "8.2 GiB model is valid on RX 9060 XT 16GB");
        check(!plan.cpu_expert_offload, "8.2 GiB model fits fully in VRAM");
        check(plan.reserve_vram_mib == GpuSafetyDefaults::kDesktopReserveMib, "uses desktop reserve default");
        check(plan.engine_vram_budget_mib == 16304 - GpuSafetyDefaults::kDesktopReserveMib, "budget subtracts reserve");
        check(plan.gpu_usage_limit_percent == GpuSafetyDefaults::kSafeDutyLimitPercent, "uses safe duty limit default");
    }

    // Large FP16/BF16 model (~30 GiB) uses hybrid VRAM + host RAM offload
    {
        auto plan = plan_minicpm5_runtime(16304, 65536, 30000, 14336, 0, 85);
        check(plan.valid, "30 GiB model is valid with hybrid offload");
        check(plan.cpu_expert_offload, "30 GiB model enables CPU expert offload");
        check(plan.engine_vram_budget_mib <= 14336, "honors --vram-mib cap");
        check(plan.gpu_usage_limit_percent == 85, "honors --gpu-usage-limit 85");
    }

    // Impossible footprint fails cleanly
    {
        auto plan = plan_minicpm5_runtime(16304, 16384, 200000);
        check(!plan.valid, "200 GiB model is refused on 16GB/16GB host");
    }

    // GFX12 chunk defaults
    check(gfx12_chunk_ceiling(nullptr) == 32768, "gfx12 default chunk ceiling is 32768");
    check(gfx12_chunk_ceiling("16") == 16384, "STRATA_GFX12_CHUNK=16 returns 16384");
    check(gfx12_chunk_ceiling("0") == 0, "STRATA_GFX12_CHUNK=0 disables ceiling");
    check(gfx12_chunk_step_down(32768) == 16384, "step down 32768 -> 16384");
    check(gfx12_chunk_step_down(16384) == 8192, "step down 16384 -> 8192");
    check(prefill_ram_reserve_mib(nullptr, true) == 6144, "resident RAM reserve default is 6144 MiB");
    check(prefill_ram_reserve_mib(nullptr, false) == 3072, "non-resident RAM reserve default is 3072 MiB");
    check(gfx12_prompt_defaults_on(false), "gfx12 prompt defaults enabled on Linux");
    check(!gfx12_prompt_defaults_on(true), "gfx12 prompt defaults disabled on Windows");

    std::printf(g_fail == 0 ? "ALL PASSED\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
