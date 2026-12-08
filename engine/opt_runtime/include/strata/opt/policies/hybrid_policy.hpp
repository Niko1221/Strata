#pragma once

#include <memory>

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

// オンライン推論向け適応ハイブリッド方策 (MPC / MILP / Greedy 動的切替 + 時間予算ガード)
class HybridPolicy final : public ExecutionPolicy {
public:
    explicit HybridPolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::HYBRID; }
    std::string name() const override { return "hybrid"; }
    void observe(const TelemetryRecord& record) override;
    void reset() override;

private:
    PolicyConfig config_;
    std::unique_ptr<ExecutionPolicy> mpc_;
    std::unique_ptr<ExecutionPolicy> milp_;
    std::unique_ptr<ExecutionPolicy> greedy_;
    double recent_solver_us_ = 0.0;
};

}  // namespace strata::opt
