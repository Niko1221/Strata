#include "strata/opt/hardware_cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::opt {

HardwareCostCalibrator::HardwareCostCalibrator(HardwareCostModel initial, double ema_alpha)
    : model_(initial), ema_alpha_(std::clamp(ema_alpha, 0.01, 0.9)) {}

HardwareCostModel HardwareCostCalibrator::preset_rtx4070ti() noexcept {
    HardwareCostModel m;
    m.pcie_h2d_gbps = 24.0;
    m.pcie_d2h_gbps = 22.0;
    m.vram_bandwidth_gbps = 504.0;
    m.ram_bandwidth_gbps = 58.0;
    m.gpu_kernel_launch_us = 11.0;
    m.pcie_transfer_overhead_us = 16.0;
    m.cpu_pool_dispatch_us = 22.0;
    m.cpu_pool_repark_us = 9.0;
    m.cache_swap_sync_us = 30.0;
    m.gpu_expert_compute_gbps = 430.0;
    m.cpu_single_worker_gbps = 6.5;
    m.cpu_ram_saturation_gbps = 48.0;
    m.max_cpu_workers = 16;
    m.ram_pcie_contention_alpha = 0.18;
    m.avg_expert_bytes = 1'382'400;
    return m;
}

HardwareCostModel HardwareCostCalibrator::preset_rtx2080_super() noexcept {
    HardwareCostModel m;
    m.pcie_h2d_gbps = 12.5;
    m.pcie_d2h_gbps = 11.5;
    m.vram_bandwidth_gbps = 496.0;
    m.ram_bandwidth_gbps = 42.0;
    m.gpu_kernel_launch_us = 15.0;
    m.pcie_transfer_overhead_us = 22.0;
    m.cpu_pool_dispatch_us = 26.0;
    m.cpu_pool_repark_us = 11.0;
    m.cache_swap_sync_us = 38.0;
    m.gpu_expert_compute_gbps = 360.0;
    m.cpu_single_worker_gbps = 5.2;
    m.cpu_ram_saturation_gbps = 36.0;
    m.max_cpu_workers = 12;
    m.ram_pcie_contention_alpha = 0.22;
    m.avg_expert_bytes = 1'382'400;
    return m;
}

HardwareCostModel HardwareCostCalibrator::preset_rtx4090_laptop() noexcept {
    HardwareCostModel m;
    m.pcie_h2d_gbps = 24.0;
    m.pcie_d2h_gbps = 21.0;
    m.vram_bandwidth_gbps = 576.0;
    m.ram_bandwidth_gbps = 64.0;
    m.gpu_kernel_launch_us = 10.0;
    m.pcie_transfer_overhead_us = 15.0;
    m.cpu_pool_dispatch_us = 20.0;
    m.cpu_pool_repark_us = 8.0;
    m.cache_swap_sync_us = 28.0;
    m.gpu_expert_compute_gbps = 490.0;
    m.cpu_single_worker_gbps = 7.0;
    m.cpu_ram_saturation_gbps = 56.0;
    m.max_cpu_workers = 16;
    m.ram_pcie_contention_alpha = 0.16;
    m.avg_expert_bytes = 1'382'400;
    return m;
}

HardwareCostModel HardwareCostCalibrator::preset_by_name(const std::string& name) {
    if (name == "rtx4070ti" || name == "4070ti") return preset_rtx4070ti();
    if (name == "rtx2080s" || name == "rtx2080super" || name == "2080s") return preset_rtx2080_super();
    if (name == "rtx4090laptop" || name == "4090laptop") return preset_rtx4090_laptop();
    throw std::invalid_argument("Unknown hardware preset: " + name);
}

double HardwareCostCalibrator::contention_factor(const HardwareCostModel& cost,
                                                 uint32_t pcie_count,
                                                 uint32_t cpu_count,
                                                 uint32_t workers) noexcept {
    if (pcie_count == 0 || cpu_count == 0) return 1.0;
    const double max_w = static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers));
    const double ratio = std::clamp(static_cast<double>(workers) / max_w, 0.0, 1.0);
    return 1.0 + cost.ram_pcie_contention_alpha * ratio;
}

double HardwareCostCalibrator::evaluate_plan_latency(const ExecutionPlan& plan,
                                                     const HardwareCostModel& cost,
                                                     const RuntimeState& state) noexcept {
    uint32_t pcie_cnt = 0;
    uint32_t cpu_cnt = 0;
    uint32_t gpu_cnt = 0;
    for (const auto& a : plan.assignments) {
        if (a.target == ExecutionTarget::GPU_RESIDENT) ++gpu_cnt;
        else if (a.target == ExecutionTarget::GPU_PCIE_STREAM) ++pcie_cnt;
        else ++cpu_cnt;
    }

    const uint32_t workers = std::max<uint32_t>(1, plan.recommended_pool_workers);
    const double cf = contention_factor(cost, pcie_cnt, cpu_cnt, workers);

    const double gpu_us = static_cast<double>(gpu_cnt) *
                          cost.estimate_gpu_resident_us(cost.avg_expert_bytes, state.active_batch_tokens);
    const double pcie_us = static_cast<double>(pcie_cnt) *
                           cost.estimate_pcie_stream_us(cost.avg_expert_bytes, cf);
    double cpu_us = 0.0;
    if (cpu_cnt > 0) {
        cpu_us = cost.cpu_pool_dispatch_us + cost.cpu_pool_repark_us +
                 static_cast<double>(cpu_cnt) *
                     cost.estimate_cpu_pool_us(cost.avg_expert_bytes, workers, cf);
    }

    const double swap_us = static_cast<double>(plan.cache_swaps.size()) *
                           cost.estimate_cache_swap_us(cost.avg_expert_bytes);
    return std::max(gpu_us + pcie_us, cpu_us) + swap_us + plan.solver_overhead_us;
}

void HardwareCostCalibrator::update_from_telemetry(const TelemetryRecord& record) {
    ++observations_;
    if (record.pcie_streamed > 0 && record.pcie_time_us > model_.pcie_transfer_overhead_us) {
        const double transfer_us = std::max(1.0, record.pcie_time_us - model_.pcie_transfer_overhead_us);
        const double total_bytes = static_cast<double>(record.pcie_streamed) *
                                   static_cast<double>(model_.avg_expert_bytes);
        const double measured_gbps = std::clamp(total_bytes / (transfer_us * 1e3), 2.0, 64.0);
        model_.pcie_h2d_gbps = (1.0 - ema_alpha_) * model_.pcie_h2d_gbps + ema_alpha_ * measured_gbps;
    }
    if (record.cpu_executed > 0 && record.cpu_drain_us > 1.0) {
        const double total_bytes = static_cast<double>(record.cpu_executed) *
                                   static_cast<double>(model_.avg_expert_bytes);
        const double measured_gbps = std::clamp(total_bytes / (record.cpu_drain_us * 1e3), 4.0, 128.0);
        model_.cpu_ram_saturation_gbps =
            (1.0 - ema_alpha_) * model_.cpu_ram_saturation_gbps + ema_alpha_ * measured_gbps;
    }
}

}  // namespace strata::opt
