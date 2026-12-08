#include "strata/opt/policies/milp_policy.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace strata::opt {

MILPPolicy::MILPPolicy(PolicyConfig config) : config_(config) {}

void MILPPolicy::reset() {
    ema_freq_.clear();
}

ExecutionPlan MILPPolicy::optimize(const RuntimeState& state,
                                   const ExpertRequest& request,
                                   const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    plan.policy_used = PolicyType::MILP;
    plan.recommended_spec_min_p = config_.spec_min_p;
    plan.recommended_spec_draft_len = 4;

    std::vector<RoutedExpert> misses;
    double gpu_base = 0.0;
    for (const auto& re : request.routed_experts) {
        ema_freq_[re.key] = ema_freq_[re.key] * config_.adapt_decay + 1.0;
        if (state.resident_experts.count(re.key) > 0) {
            ExpertAssignment a;
            a.key = re.key;
            a.target = ExecutionTarget::GPU_RESIDENT;
            a.estimated_cost_us = cost.estimate_gpu_resident_us(re.weight_bytes, request.num_tokens);
            gpu_base += a.estimated_cost_us;
            plan.assignments.push_back(a);
        } else {
            misses.push_back(re);
        }
    }

    // 組合せ最適化: (k_pcie, workers) の組を分枝限定法で厳密探索
    const uint32_t m = static_cast<uint32_t>(misses.size());
    uint32_t best_k_pcie = 0;
    uint32_t best_workers = std::clamp<uint32_t>(config_.pool_workers, 1, cost.max_cpu_workers);
    double best_obj = std::numeric_limits<double>::max();
    double best_pcie_us = 0.0;
    double best_cpu_us = 0.0;

    // 候補ワーカー集合（RAM飽和点周辺を重点探索）
    std::vector<uint32_t> worker_candidates;
    for (uint32_t w : {4u, 6u, 8u, 10u, 12u, 16u}) {
        if (w <= cost.max_cpu_workers) worker_candidates.push_back(w);
    }
    if (worker_candidates.empty()) worker_candidates.push_back(1);

    uint32_t explored = 0;
    for (uint32_t w : worker_candidates) {
        for (uint32_t k = 0; k <= m; ++k) {
            if (++explored > config_.milp_max_nodes) break;
            const uint32_t cpu_cnt = m - k;
            const double cf =
                (k > 0 && cpu_cnt > 0)
                    ? (1.0 + cost.ram_pcie_contention_alpha *
                                 (static_cast<double>(w) /
                                  static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers))))
                    : 1.0;

            double pcie_us = 0.0;
            double cpu_us = (cpu_cnt > 0) ? (cost.cpu_pool_dispatch_us + cost.cpu_pool_repark_us) : 0.0;
            for (uint32_t i = 0; i < m; ++i) {
                if (i < k) {
                    pcie_us += cost.estimate_pcie_stream_us(misses[i].weight_bytes, cf);
                } else {
                    cpu_us += cost.estimate_cpu_pool_us(misses[i].weight_bytes, w, cf);
                }
            }
            // 下界枝刈りチェック
            const double lb = std::max(gpu_base + pcie_us, cpu_us);
            if (lb < best_obj) {
                best_obj = lb;
                best_k_pcie = k;
                best_workers = w;
                best_pcie_us = pcie_us;
                best_cpu_us = cpu_us;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double, std::micro>(now - t0).count() > config_.solver_time_budget_us * 0.7) {
            break;
        }
    }

    const uint32_t best_cpu_cnt = m - best_k_pcie;
    const double best_cf =
        (best_k_pcie > 0 && best_cpu_cnt > 0)
            ? (1.0 + cost.ram_pcie_contention_alpha *
                         (static_cast<double>(best_workers) /
                          static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers))))
            : 1.0;

    for (uint32_t i = 0; i < m; ++i) {
        ExpertAssignment a;
        a.key = misses[i].key;
        if (i < best_k_pcie) {
            a.target = ExecutionTarget::GPU_PCIE_STREAM;
            a.estimated_cost_us = cost.estimate_pcie_stream_us(misses[i].weight_bytes, best_cf);
        } else {
            a.target = ExecutionTarget::CPU_POOL;
            a.estimated_cost_us = cost.estimate_cpu_pool_us(misses[i].weight_bytes, best_workers, best_cf);
        }
        plan.assignments.push_back(a);
    }

    plan.recommended_pool_workers = best_workers;
    plan.recommended_pcie_frac = (m == 0) ? state.current_pcie_frac
                                          : static_cast<double>(best_k_pcie) / static_cast<double>(m);
    plan.predicted_gpu_time_us = gpu_base;
    plan.predicted_pcie_time_us = best_pcie_us;
    plan.predicted_cpu_time_us = best_cpu_us;

    // 予測価値に基づくキャッシュ入替の同時選択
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
            if (v_idx >= victims.size() || plan.cache_swaps.size() >= config_.adapt_swaps) break;
            double future_val = ema_freq_[re.key];
            if (!state.future_horizon_probs.empty()) {
                double hp = 0.0;
                double disc = 1.0;
                for (const auto& hmap : state.future_horizon_probs) {
                    auto it = hmap.find(re.key);
                    if (it != hmap.end()) hp += disc * it->second;
                    disc *= 0.85;
                }
                future_val = std::max(future_val, hp * 2.5);
            }
            const double net_gain = (future_val - victims[v_idx].first) * unit_save - swap_cost;
            if (net_gain > config_.swap_hysteresis_margin_us) {
                CacheSwapAction sw;
                sw.evict_key = victims[v_idx].second;
                sw.admit_key = re.key;
                sw.expected_net_gain_us = net_gain;
                plan.cache_swaps.push_back(sw);
                plan.predicted_swap_cost_us += swap_cost;
                ++v_idx;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    plan.solver_overhead_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    plan.predicted_total_latency_us =
        std::max(gpu_base + best_pcie_us, best_cpu_us) + plan.predicted_swap_cost_us + plan.solver_overhead_us;
    return plan;
}

}  // namespace strata::opt
