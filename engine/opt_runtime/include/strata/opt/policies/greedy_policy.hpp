#pragma once

#include <unordered_map>

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

class GreedyPolicy final : public ExecutionPolicy {
public:
    explicit GreedyPolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::GREEDY; }
    std::string name() const override { return "greedy"; }
    void reset() override;

private:
    PolicyConfig config_;
    std::unordered_map<ExpertKey, double, ExpertKeyHash> ema_freq_;
};

}  // namespace strata::opt
