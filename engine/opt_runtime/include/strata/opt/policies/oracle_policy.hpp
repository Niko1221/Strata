#pragma once

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

// Phase 2: 未来Router出力既知のオフラインOracle（コスト考慮型Belady置換＋最適分配＋完全先読み）
class OraclePolicy final : public ExecutionPolicy {
public:
    explicit OraclePolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::ORACLE; }
    std::string name() const override { return "oracle"; }

private:
    PolicyConfig config_;
};

}  // namespace strata::opt
