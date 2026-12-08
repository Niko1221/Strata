#include "strata/opt/policies/strata_original_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace strata::opt {

StrataOriginalPolicy::StrataOriginalPolicy(PolicyConfig config) : config_(config) {}

void StrataOriginalPolicy::reset() {
    freq_.clear();
}

ExecutionPlan StrataOriginalPolicy::optimize(const RuntimeState& state,
                                             const ExpertRequest& request,
                                             const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    plan.policy_used = PolicyType::STRATA_ORIGINAL;
    plan.recommended_pcie_frac = config_.pcie_frac;
    plan.recommended_pool_workers = std::clamp<uint32_t>(config_.pool_workers, 1, cost.max_cpu_workers);
    plan.recommended_spec_min_p = config_.spec_min_p;
    plan.recommended_spec_draft_len = 4;

    std::vector<RoutedExpert> misses;
    uint32_t gpu_cnt = 0;
    for (const auto& re : request.routed_experts) {
        freq_[re.key] = freq_[re.key] * config_.adapt_decay + 1.0;
        if (state.resident_experts.count(re.key) > 0) {
            ExpertAssignment a;
            a.key = re.key;
            a.target = ExecutionTarget::GPU_RESIDENT;
            a.estimated_cost_us = cost.estimate_gpu_resident_us(re.weight_bytes, request.num_tokens);
            plan.assignments.push_back(a);
            ++gpu_cnt;
        } else {
            misses.push_back(re);
        }
    }

    const uint32_t pcie_quota = static_cast<uint32_t>(
        std::round(static_cast<double>(misses.size()) * std::clamp(config_.pcie_frac, 0.0, 1.0)));
    const uint32_t cpu_quota = static_cast<uint32_t>(misses.size()) - pcie_quota;
    const double cf = (pcie_quota > 0 && cpu_quota > 0)
                          ? (1.0 + cost.ram_pcie_contention_alpha *
                                       (static_cast<double>(plan.recommended_pool_workers) /
                                        static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers))))
                          : 1.0;

    for (std::size_t i = 0; i < misses.size(); ++i) {
        ExpertAssignment a;
        a.key = misses[i].key;
        if (i < pcie_quota) {
            a.target = ExecutionTarget::GPU_PCIE_STREAM;
            a.estimated_cost_us = cost.estimate_pcie_stream_us(misses[i].weight_bytes, cf);
            plan.predicted_pcie_time_us += a.estimated_cost_us;
        } else {
            a.target = ExecutionTarget::CPU_POOL;
            a.estimated_cost_us = cost.estimate_cpu_pool_us(
                misses[i].weight_bytes, plan.recommended_pool_workers, cf);
            plan.predicted_cpu_time_us += a.estimated_cost_us;
        }
        plan.assignments.push_back(a);
    }

    plan.predicted_gpu_time_us =
        static_cast<double>(gpu_cnt) * cost.estimate_gpu_resident_us(cost.avg_expert_bytes, request.num_tokens);
    if (cpu_quota > 0) {
        plan.predicted_cpu_time_us += cost.cpu_pool_dispatch_us + cost.cpu_pool_repark_us;
    }

    // 既存Strata互換: adapt_every ステップ周期で最大 adapt_swaps 件を入れ替え
    if (config_.adapt_every > 0 && (state.step_index % config_.adapt_every == 0) && !misses.empty()) {
        std::vector<std::pair<double, ExpertKey>> victims;
        for (const auto& [k, info] : state.cache_metadata) {
            if (!info.pinned) victims.emplace_back(info.score, k);
        }
        std::sort(victims.begin(), victims.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::sort(misses.begin(), misses.end(), [this](const RoutedExpert& a, const RoutedExpert& b) {
            return freq_[a.key] > freq_[b.key];
        });

        const std::size_t n_swaps = std::min<std::size_t>(
            {config_.adapt_swaps, misses.size(), victims.size()});
        for (std::size_t i = 0; i < n_swaps; ++i) {
            if (freq_[misses[i].key] > victims[i].first * 0.8) {
                CacheSwapAction sw;
                sw.evict_key = victims[i].second;
                sw.admit_key = misses[i].key;
                sw.expected_net_gain_us = 0.0;
                plan.cache_swaps.push_back(sw);
                plan.predicted_swap_cost_us += cost.estimate_cache_swap_us(misses[i].weight_bytes);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    plan.solver_overhead_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    plan.predicted_total_latency_us =
        std::max(plan.predicted_gpu_time_us + plan.predicted_pcie_time_us, plan.predicted_cpu_time_us) +
        plan.predicted_swap_cost_us + plan.solver_overhead_us;
    return plan;
}

}  // namespace strata::opt
