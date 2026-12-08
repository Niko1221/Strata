#pragma once

#include <unordered_map>

#include "strata/opt/execution_policy.hpp"

namespace strata::opt {

// Phase 5-6: 3階層モデル予測制御 (Hierarchical MPC v2)
// 短期: makespan最小化 / 中期: ホライズン価値ベーススワップ＋余剰帯域Prefetch / 長期: 適応資源配分
class MPCPolicy final : public ExecutionPolicy {
public:
    explicit MPCPolicy(PolicyConfig config = PolicyConfig{});

    ExecutionPlan optimize(const RuntimeState& state,
                           const ExpertRequest& request,
                           const HardwareCostModel& cost) override;

    PolicyType type() const noexcept override { return PolicyType::MPC; }
    std::string name() const override { return "mpc"; }
    void observe(const TelemetryRecord& record) override;
    void reset() override;

private:
    PolicyConfig config_;
    double adapted_pcie_frac_ = 0.55;
    uint32_t adapted_workers_ = 8;
    double adapted_spec_min_p_ = 0.70;
    uint32_t adapted_draft_len_ = 4;
    std::unordered_map<ExpertKey, double, ExpertKeyHash> ema_freq_;
};

}  // namespace strata::opt
