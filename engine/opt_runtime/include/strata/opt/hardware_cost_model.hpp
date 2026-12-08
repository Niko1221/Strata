#pragma once

#include <cstdint>
#include <string>

#include "strata/opt/types.hpp"

namespace strata::opt {

class HardwareCostCalibrator {
public:
    explicit HardwareCostCalibrator(HardwareCostModel initial = preset_rtx4070ti(),
                                    double ema_alpha = 0.15);

    static HardwareCostModel preset_rtx4070ti() noexcept;
    static HardwareCostModel preset_rtx2080_super() noexcept;
    static HardwareCostModel preset_rtx4090_laptop() noexcept;
    static HardwareCostModel preset_by_name(const std::string& name);

    // RAM/PCIe同時アクセス時の実効帯域競合係数 (>= 1.0)
    static double contention_factor(const HardwareCostModel& cost,
                                    uint32_t pcie_count,
                                    uint32_t cpu_count,
                                    uint32_t workers) noexcept;

    // ExecutionPlan全体の壁時計予測レイテンシ [us]
    static double evaluate_plan_latency(const ExecutionPlan& plan,
                                        const HardwareCostModel& cost,
                                        const RuntimeState& state) noexcept;

    // 実測テレメトリからのオンラインEMAキャリブレーション
    void update_from_telemetry(const TelemetryRecord& record);

    const HardwareCostModel& model() const noexcept { return model_; }
    HardwareCostModel& mutable_model() noexcept { return model_; }
    uint64_t observation_count() const noexcept { return observations_; }

private:
    HardwareCostModel model_;
    double ema_alpha_ = 0.15;
    uint64_t observations_ = 0;
};

}  // namespace strata::opt
