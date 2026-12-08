#pragma once

#include <memory>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/expert_cache_manager.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/prefetch_controller.hpp"
#include "strata/opt/speculative_controller.hpp"
#include "strata/opt/telemetry_tracer.hpp"
#include "strata/opt/types.hpp"

namespace strata::opt {

// 既存Strata (generate.cpp / verify.cpp / expert_cache.hpp) と最適化ランタイムを接続するファサード
class StrataRuntimeBridge {
public:
    StrataRuntimeBridge(std::unique_ptr<ExecutionPolicy> policy,
                        HardwareCostModel cost_model,
                        uint32_t cache_capacity_slots = 512,
                        uint32_t mpc_horizon = 6);

    void set_policy(std::unique_ptr<ExecutionPolicy> policy);
    void preload_cache(const std::vector<ExpertKey>& initial_experts, bool pinned = false);
    void set_oracle_trace(std::vector<std::vector<ExpertKey>> future_trace);

    // 1レイヤー・1ステップの実行計画立案→キャッシュ/先読み反映→テレメトリ記録→オンライン学習
    TelemetryRecord execute_step(const ExpertRequest& request);

    const TelemetryTracer& tracer() const noexcept { return tracer_; }
    const RuntimeState& state() const noexcept { return state_; }
    RuntimeState& mutable_state() noexcept { return state_; }
    const HardwareCostCalibrator& calibrator() const noexcept { return calibrator_; }
    const ExpertCacheManager& cache() const noexcept { return cache_; }

private:
    std::unique_ptr<ExecutionPolicy> policy_;
    HardwareCostCalibrator calibrator_;
    ExpertCacheManager cache_;
    PrefetchController prefetch_;
    SpeculativeController spec_;
    TelemetryTracer tracer_;
    RuntimeState state_;
    uint32_t mpc_horizon_ = 6;
};

}  // namespace strata::opt
