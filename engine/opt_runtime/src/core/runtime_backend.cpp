#include "strata/opt/runtime_backend.hpp"

#include <algorithm>

#include "strata/opt/hardware_cost_model.hpp"

namespace strata::opt {

namespace {

void count_targets(const ExecutionPlan& plan, uint32_t& gpu, uint32_t& pcie, uint32_t& cpu) {
    gpu = pcie = cpu = 0;
    for (const auto& a : plan.assignments) {
        if (a.target == ExecutionTarget::GPU_RESIDENT) ++gpu;
        else if (a.target == ExecutionTarget::GPU_PCIE_STREAM) ++pcie;
        else ++cpu;
    }
}

}  // namespace

BackendExecutionTiming StrataLegacyBackend::execute_plan(const ExecutionPlan& plan,
                                                         const HardwareCostModel& cost,
                                                         uint32_t batch_tokens) {
    uint32_t gpu_cnt = 0, pcie_cnt = 0, cpu_cnt = 0;
    count_targets(plan, gpu_cnt, pcie_cnt, cpu_cnt);

    const uint32_t workers = std::max<uint32_t>(1, plan.recommended_pool_workers);
    const double cf = HardwareCostCalibrator::contention_factor(cost, pcie_cnt, cpu_cnt, workers);

    BackendExecutionTiming t;
    t.gpu_us = static_cast<double>(gpu_cnt) *
               cost.estimate_gpu_resident_us(cost.avg_expert_bytes, batch_tokens);
    t.pcie_us = static_cast<double>(pcie_cnt) *
                cost.estimate_pcie_stream_us(cost.avg_expert_bytes, cf);
    if (cpu_cnt > 0) {
        t.cpu_drain_us = cost.cpu_pool_dispatch_us +
                         static_cast<double>(cpu_cnt) *
                             cost.estimate_cpu_pool_us(cost.avg_expert_bytes, workers, cf);
        t.cpu_repark_us = cost.cpu_pool_repark_us;
    }
    t.swap_us = static_cast<double>(plan.cache_swaps.size()) *
                cost.estimate_cache_swap_us(cost.avg_expert_bytes);
    t.wall_us = std::max(t.gpu_us + t.pcie_us, t.cpu_drain_us + t.cpu_repark_us) +
                t.swap_us + plan.solver_overhead_us;
    t.overlapped_swap_hidden = false;
    return t;
}

AsyncOverlapBackend::AsyncOverlapBackend(double overlap_efficiency)
    : overlap_efficiency_(std::clamp(overlap_efficiency, 0.0, 0.95)) {}

BackendExecutionTiming AsyncOverlapBackend::execute_plan(const ExecutionPlan& plan,
                                                         const HardwareCostModel& cost,
                                                         uint32_t batch_tokens) {
    uint32_t gpu_cnt = 0, pcie_cnt = 0, cpu_cnt = 0;
    count_targets(plan, gpu_cnt, pcie_cnt, cpu_cnt);

    const uint32_t workers = std::max<uint32_t>(1, plan.recommended_pool_workers);
    // 非同期ダブルバッファリングによりRAM/PCIe競合を部分緩和
    const double base_cf = HardwareCostCalibrator::contention_factor(cost, pcie_cnt, cpu_cnt, workers);
    const double eff_cf = 1.0 + (base_cf - 1.0) * (1.0 - 0.35 * overlap_efficiency_);

    BackendExecutionTiming t;
    t.gpu_us = static_cast<double>(gpu_cnt) *
               cost.estimate_gpu_resident_us(cost.avg_expert_bytes, batch_tokens);
    t.pcie_us = static_cast<double>(pcie_cnt) *
                cost.estimate_pcie_stream_us(cost.avg_expert_bytes, eff_cf);
    if (cpu_cnt > 0) {
        // 永続スピンワーカーにより dispatch/repark コストを圧縮
        t.cpu_drain_us = cost.cpu_pool_dispatch_us * 0.45 +
                         static_cast<double>(cpu_cnt) *
                             cost.estimate_cpu_pool_us(cost.avg_expert_bytes, workers, eff_cf);
        t.cpu_repark_us = cost.cpu_pool_repark_us * 0.30;
    }

    const double raw_swap_us = static_cast<double>(plan.cache_swaps.size()) *
                               cost.estimate_cache_swap_us(cost.avg_expert_bytes);
    const double compute_mk = std::max(t.gpu_us + t.pcie_us, t.cpu_drain_us + t.cpu_repark_us);
    // 専用Copy Streamでキャッシュスワップを演算ウィンドウの裏側へ隠蔽
    const double hidden_budget = compute_mk * overlap_efficiency_;
    t.swap_us = std::max(0.0, raw_swap_us - hidden_budget);
    t.overlapped_swap_hidden = (raw_swap_us > 0.0 && t.swap_us < raw_swap_us);
    t.wall_us = compute_mk + t.swap_us + plan.solver_overhead_us;
    return t;
}

std::unique_ptr<RuntimeBackend> create_runtime_backend(bool enable_async_overlap) {
    if (enable_async_overlap) return std::make_unique<AsyncOverlapBackend>();
    return std::make_unique<StrataLegacyBackend>();
}

}  // namespace strata::opt
