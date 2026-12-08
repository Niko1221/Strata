#pragma once

#include <unordered_map>

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

class StrataOriginalPolicy final : public ExecutionPolicy {
public:
    explicit StrataOriginalPolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::STRATA_ORIGINAL; }
    std::string name() const override { return "strata_original"; }
    void reset() override;

private:
    PolicyConfig config_;
    std::unordered_map<ExpertKey, double, ExpertKeyHash> freq_;
};

}  // namespace strata::opt
