#pragma once

#include <memory>
#include <string>

#include "strata/opt/types.hpp"

namespace strata::opt {

struct PolicyConfig {
    // 既存Strata互換パラメータ
    double pcie_frac = 0.55;
    uint32_t pool_workers = 8;
    double spec_min_p = 0.70;
    uint32_t adapt_every = 16;
    uint32_t adapt_swaps = 4;
    double adapt_decay = 0.95;

    // 最適化ソルバー共通パラメータ
    uint32_t mpc_horizon = 8;                // MPC予測ホライズン長
    uint32_t milp_max_nodes = 256;           // 分枝限定法のノード上限
    double solver_time_budget_us = 150.0;    // オンライン推論のソルバー時間上限
    double swap_hysteresis_margin_us = 15.0; // スワップ発火の最小正味利益マージン
    double prefetch_bandwidth_ratio = 0.25;  // PCIe余剰帯域のうちPrefetchに割く比率
    double risk_aversion_lambda = 0.15;      // 確率的最適化の分散ペナルティ係数
};

// ---------------------------------------------------------------------------
// ExecutionPolicy 抽象インターフェース
// ---------------------------------------------------------------------------
// 既存Strataの実行方策と独自の最適化方策を同一モデル・同一カーネル上で
// 差し替えて比較するための統一インターフェース。
// ---------------------------------------------------------------------------
class ExecutionPolicy {
public:
    virtual ExecutionPlan optimize(
        const RuntimeState& state,
        const ExpertRequest& request,
        const HardwareCostModel& cost
    ) = 0;

    virtual PolicyType type() const noexcept = 0;
    virtual std::string name() const = 0;

    // ステップ実行後の実測テレメトリをフィードバック（オンライン学習・適応制御用）
    virtual void observe(const TelemetryRecord& /*record*/) {}

    // 内部状態のリセット（ベンチマーク切替時など）
    virtual void reset() {}

    virtual ~ExecutionPolicy() = default;
};

// ポリシー名またはPolicyTypeから生成するファクトリ
std::unique_ptr<ExecutionPolicy> create_policy(
    PolicyType type,
    const PolicyConfig& config = PolicyConfig{}
);

std::unique_ptr<ExecutionPolicy> create_policy_by_name(
    const std::string& name,
    const PolicyConfig& config = PolicyConfig{}
);

}  // namespace strata::opt
