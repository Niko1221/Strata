#include "strata/opt/policies/greedy_policy.hpp"

#include <algorithm>
#include <chrono>

namespace strata::opt {

GreedyPolicy::GreedyPolicy(PolicyConfig config) : config_(config) {}

void GreedyPolicy::reset() {
    ema_freq_.clear();
}

ExecutionPlan GreedyPolicy::optimize(const RuntimeState& state,
                                     const ExpertRequest& request,
                                     const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    plan.policy_used = PolicyType::GREEDY;
    const uint32_t workers = std::clamp<uint32_t>(config_.pool_workers, 1, cost.max_cpu_workers);
    plan.recommended_pool_workers = workers;
    plan.recommended_spec_min_p = config_.spec_min_p;
    plan.recommended_spec_draft_len = 4;

    std::vector<RoutedExpert> misses;
    double gpu_acc = 0.0;
    for (const auto& re : request.routed_experts) {
        ema_freq_[re.key] = ema_freq_[re.key] * config_.adapt_decay + 1.0;
        if (state.resident_experts.count(re.key) > 0) {
            ExpertAssignment a;
            a.key = re.key;
            a.target = ExecutionTarget::GPU_RESIDENT;
            a.estimated_cost_us = cost.estimate_gpu_resident_us(re.weight_bytes, request.num_tokens);
            gpu_acc += a.estimated_cost_us;
            plan.assignments.push_back(a);
        } else {
            misses.push_back(re);
        }
    }

    // 逐次貪欲に makespan = max(gpu+pcie, cpu) を最小化する側へ割当
    double pcie_acc = 0.0;
    double cpu_acc = 0.0;
    uint32_t pcie_cnt = 0;
    uint32_t cpu_cnt = 0;
    const double cf_both = 1.0 + cost.ram_pcie_contention_alpha *
                                     (static_cast<double>(workers) /
                                      static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers)));

    for (const auto& re : misses) {
        const double cf_if_pcie = (cpu_cnt > 0) ? cf_both : 1.0;
        const double cf_if_cpu = (pcie_cnt > 0) ? cf_both : 1.0;

        const double add_pcie = cost.estimate_pcie_stream_us(re.weight_bytes, cf_if_pcie);
        const double add_cpu = (cpu_cnt == 0 ? (cost.cpu_pool_dispatch_us + cost.cpu_pool_repark_us) : 0.0) +
                               cost.estimate_cpu_pool_us(re.weight_bytes, workers, cf_if_cpu);

        const double mk_pcie = std::max(gpu_acc + pcie_acc + add_pcie, cpu_acc);
        const double mk_cpu = std::max(gpu_acc + pcie_acc, cpu_acc + add_cpu);

        ExpertAssignment a;
        a.key = re.key;
        if (mk_pcie <= mk_cpu) {
            a.target = ExecutionTarget::GPU_PCIE_STREAM;
            a.estimated_cost_us = add_pcie;
            pcie_acc += add_pcie;
            ++pcie_cnt;
        } else {
            a.target = ExecutionTarget::CPU_POOL;
            a.estimated_cost_us = add_cpu;
            cpu_acc += add_cpu;
            ++cpu_cnt;
        }
        plan.assignments.push_back(a);
    }

    plan.recommended_pcie_frac =
        misses.empty() ? state.current_pcie_frac
                       : static_cast<double>(pcie_cnt) / static_cast<double>(misses.size());
    plan.predicted_gpu_time_us = gpu_acc;
    plan.predicted_pcie_time_us = pcie_acc;
    plan.predicted_cpu_time_us = cpu_acc;

    // 利益 > スワップコスト + ヒステリシス の場合のみスワップ
    if (!misses.empty() && !state.cache_metadata.empty()) {
        std::vector<std::pair<double, ExpertKey>> victims;
        for (const auto& [k, info] : state.cache_metadata) {
            if (!info.pinned) victims.emplace_back(info.score, k);
        }
        std::sort(victims.begin(), victims.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        const double unit_save =
            cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0) -
            cost.estimate_gpu_resident_us(cost.avg_expert_bytes, request.num_tokens);
        const double swap_cost = cost.estimate_cache_swap_us(cost.avg_expert_bytes);

        std::size_t v_idx = 0;
        for (const auto& re : misses) {
            if (v_idx >= victims.size() || plan.cache_swaps.size() >= 2) break;
            const double est_gain = (ema_freq_[re.key] - victims[v_idx].first) * unit_save;
            if (est_gain - swap_cost > config_.swap_hysteresis_margin_us) {
                CacheSwapAction sw;
                sw.evict_key = victims[v_idx].second;
                sw.admit_key = re.key;
                sw.expected_net_gain_us = est_gain - swap_cost;
                plan.cache_swaps.push_back(sw);
                plan.predicted_swap_cost_us += swap_cost;
                ++v_idx;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    plan.solver_overhead_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    plan.predicted_total_latency_us =
        std::max(gpu_acc + pcie_acc, cpu_acc) + plan.predicted_swap_cost_us + plan.solver_overhead_us;
    return plan;
}

}  // namespace strata::opt
