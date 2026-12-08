#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "strata/opt/types.hpp"

namespace strata::opt {

// Phase 7-8: ボトルネック置換および独立推論エンジン移行のための実行バックエンド抽象層
struct BackendExecutionTiming {
    double gpu_us = 0.0;
    double pcie_us = 0.0;
    double cpu_drain_us = 0.0;
    double cpu_repark_us = 0.0;
    double swap_us = 0.0;
    double wall_us = 0.0;
    bool overlapped_swap_hidden = false;
};

class RuntimeBackend {
public:
    virtual BackendExecutionTiming execute_plan(
        const ExecutionPlan& plan,
        const HardwareCostModel& cost,
        uint32_t batch_tokens
    ) = 0;

    virtual std::string backend_name() const = 0;
    virtual ~RuntimeBackend() = default;
};

// 既存Strata同期実行モデル（Phase 0-6: 同期スワップ + GPU/CPU並列）
class StrataLegacyBackend final : public RuntimeBackend {
public:
    BackendExecutionTiming execute_plan(const ExecutionPlan& plan,
                                        const HardwareCostModel& cost,
                                        uint32_t batch_tokens) override;
    std::string backend_name() const override { return "strata_legacy_sync"; }
};

// Phase 7-8: ダブルバッファDMA & 非同期スワップ隠蔽バックエンド（独立エンジン移行プロトタイプ）
class AsyncOverlapBackend final : public RuntimeBackend {
public:
    explicit AsyncOverlapBackend(double overlap_efficiency = 0.78);

    BackendExecutionTiming execute_plan(const ExecutionPlan& plan,
                                        const HardwareCostModel& cost,
                                        uint32_t batch_tokens) override;
    std::string backend_name() const override { return "async_overlap_v1"; }

private:
    double overlap_efficiency_ = 0.78;
};

std::unique_ptr<RuntimeBackend> create_runtime_backend(bool enable_async_overlap);

}  // namespace strata::opt
