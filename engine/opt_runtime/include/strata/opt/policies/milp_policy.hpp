#pragma once

#include <unordered_map>

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

// Phase 4: 分枝限定法（Branch-and-Bound）によるCPU/GPU/PCIe分配・ワーカー数・スワップ同時最適化
class MILPPolicy final : public ExecutionPolicy {
public:
    explicit MILPPolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::MILP; }
    std::string name() const override { return "milp"; }
    void reset() override;

private:
    PolicyConfig config_;
    std::unordered_map<ExpertKey, double, ExpertKeyHash> ema_freq_;
};

}  // namespace strata::opt
