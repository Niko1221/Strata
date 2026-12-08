#include "strata/opt/policies/hybrid_policy.hpp"

#include <chrono>

#include "strata/opt/policies/greedy_policy.hpp"
#include "strata/opt/policies/milp_policy.hpp"
#include "strata/opt/policies/mpc_policy.hpp"

namespace strata::opt {

HybridPolicy::HybridPolicy(PolicyConfig config)
    : config_(config),
      mpc_(std::make_unique<MPCPolicy>(config)),
      milp_(std::make_unique<MILPPolicy>(config)),
      greedy_(std::make_unique<GreedyPolicy>(config)) {}

void HybridPolicy::reset() {
    recent_solver_us_ = 0.0;
    mpc_->reset();
    milp_->reset();
    greedy_->reset();
}

void HybridPolicy::observe(const TelemetryRecord& record) {
    recent_solver_us_ = 0.7 * recent_solver_us_ + 0.3 * record.solver_time_us;
    mpc_->observe(record);
    milp_->observe(record);
    greedy_->observe(record);
}

ExecutionPlan HybridPolicy::optimize(const RuntimeState& state,
                                     const ExpertRequest& request,
                                     const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    // ソルバー時間予算超過時は低遅延の Greedy に自動フォールバック
    if (recent_solver_us_ > config_.solver_time_budget_us) {
        plan = greedy_->optimize(state, request, cost);
    } else if (!state.future_horizon_probs.empty()) {
        // 予測ホライズンが利用可能なら階層型 MPC を使用
        plan = mpc_->optimize(state, request, cost);
    } else if (request.routed_experts.size() <= 16) {
        // 小規模ルーティングで予測未成熟時は MILP で厳密分配
        plan = milp_->optimize(state, request, cost);
    } else {
        plan = greedy_->optimize(state, request, cost);
    }

    const auto t1 = std::chrono::steady_clock::now();
    plan.policy_used = PolicyType::HYBRID;
    plan.solver_overhead_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    plan.predicted_total_latency_us =
        std::max(plan.predicted_gpu_time_us + plan.predicted_pcie_time_us, plan.predicted_cpu_time_us) +
        plan.predicted_swap_cost_us + plan.solver_overhead_us;
    return plan;
}

}  // namespace strata::opt
