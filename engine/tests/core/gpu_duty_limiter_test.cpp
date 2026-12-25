#include "strata/core/gpu_duty_limiter.hpp"
#include "strata/core/minicpm5_config.hpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace strata::core;

    // 1. Duty-cycle sleep calculation
    assert(compute_duty_sleep_us(1000, 100) == 0);
    assert(compute_duty_sleep_us(1000, 50) == 1000);
    assert(compute_duty_sleep_us(1000, 80) == 250);
    assert(compute_duty_sleep_us(10000000, 1) == GpuSafetyDefaults::kMaxSleepUs);

    // 2. VRAM budget honors both user cap and desktop reserve
    assert(safe_vram_budget_mib(16384, 0, 1536) == 14848);
    assert(safe_vram_budget_mib(16384, 12288, 1536) == 12288);
    assert(safe_vram_budget_mib(16384, 16000, 1536) == 14848);
    assert(safe_vram_budget_mib(1024, 0, 1536) == 0);

    // 3. MiniCPM5 plan for RX 9060 XT 16GB + 64GB DDR5
    auto plan_q4 = plan_minicpm5_runtime(16384, 65536, 9800);
    assert(plan_q4.valid);
    assert(!plan_q4.cpu_expert_offload);
    assert(plan_q4.reserve_vram_mib == GpuSafetyDefaults::kDesktopReserveMib);
    assert(plan_q4.gpu_usage_limit_percent == GpuSafetyDefaults::kSafeDutyLimitPercent);

    auto plan_fp16 = plan_minicpm5_runtime(16384, 65536, 30000);
    assert(plan_fp16.valid);
    assert(plan_fp16.cpu_expert_offload);

    // 4. MiniCPM5 arch constants sanity
    assert(MiniCPM5Arch::kHeadDim == 128);
    assert(!MiniCPM5Arch::kHasQkNorm);
    assert(MiniCPM5Arch::kNumExperts == 160);
    assert(MiniCPM5Arch::kTopK == 16);

    // 5. Limiter slice lifecycle
    GpuDutyLimiter lim(85);
    assert(lim.enabled());
    lim.begin_slice();
    (void) lim.end_slice();

    std::cout << "gpu_duty_limiter_test: PASSED\n";
    return 0;
}
