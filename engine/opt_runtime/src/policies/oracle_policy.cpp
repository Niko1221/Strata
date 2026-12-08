#include "strata/opt/policies/oracle_policy.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <unordered_map>

namespace strata::opt {

OraclePolicy::OraclePolicy(PolicyConfig config) : config_(config) {}

ExecutionPlan OraclePolicy::optimize(const RuntimeState& state,
                                     const ExpertRequest& request,
                                     const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    plan.policy_used = PolicyType::ORACLE;
    plan.recommended_spec_min_p = config_.spec_min_p;
    plan.recommended_spec_draft_len = 4;

    std::vector<RoutedExpert> misses;
    double gpu_base = 0.0;
    for (const auto& re : request.routed_experts) {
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

    // 最適 makespan CPU/GPU/PCIe 分配
    const uint32_t m = static_cast<uint32_t>(misses.size());
    uint32_t best_k = 0;
    uint32_t best_w = std::clamp<uint32_t>(config_.pool_workers, 1, cost.max_cpu_workers);
    double best_mk = std::numeric_limits<double>::max();
    double best_pcie_us = 0.0;
    double best_cpu_us = 0.0;

    for (uint32_t w : {4u, 8u, 12u, 16u}) {
        if (w > cost.max_cpu_workers) continue;
        for (uint32_t k = 0; k <= m; ++k) {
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
                if (i < k) pcie_us += cost.estimate_pcie_stream_us(misses[i].weight_bytes, cf);
                else cpu_us += cost.estimate_cpu_pool_us(misses[i].weight_bytes, w, cf);
            }
            const double mk = std::max(gpu_base + pcie_us, cpu_us);
            if (mk < best_mk) {
                best_mk = mk;
                best_k = k;
                best_w = w;
                best_pcie_us = pcie_us;
                best_cpu_us = cpu_us;
            }
        }
    }

    const uint32_t best_cpu_cnt = m - best_k;
    const double best_cf =
        (best_k > 0 && best_cpu_cnt > 0)
            ? (1.0 + cost.ram_pcie_contention_alpha *
                         (static_cast<double>(best_w) /
                          static_cast<double>(std::max<uint32_t>(1, cost.max_cpu_workers))))
            : 1.0;
    for (uint32_t i = 0; i < m; ++i) {
        ExpertAssignment a;
        a.key = misses[i].key;
        if (i < best_k) {
            a.target = ExecutionTarget::GPU_PCIE_STREAM;
            a.estimated_cost_us = cost.estimate_pcie_stream_us(misses[i].weight_bytes, best_cf);
        } else {
            a.target = ExecutionTarget::CPU_POOL;
            a.estimated_cost_us = cost.estimate_cpu_pool_us(misses[i].weight_bytes, best_w, best_cf);
        }
        plan.assignments.push_back(a);
    }

    // コスト考慮型 Belady's MIN 置換 & 完全先読み
    if (!state.oracle_future_trace.empty()) {
        std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> next_dist;
        std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> future_count;
        const std::size_t max_look = std::min<std::size_t>(state.oracle_future_trace.size(), 24);
        for (std::size_t d = 0; d < max_look; ++d) {
            for (const auto& k : state.oracle_future_trace[d]) {
                if (next_dist.find(k) == next_dist.end()) {
                    next_dist[k] = static_cast<uint32_t>(d + 1);
                }
                ++future_count[k];
            }
        }

        // 次回使用距離が最も遠い常駐Expertを退避候補にする
        constexpr uint32_t kInfDist = 1'000'000;
        std::vector<std::pair<uint32_t, ExpertKey>> victims;
        for (const auto& [k, info] : state.cache_metadata) {
            if (info.pinned) continue;
            const uint32_t dist = next_dist.count(k) ? next_dist[k] : kInfDist;
            victims.emplace_back(dist, k);
        }
        std::sort(victims.begin(), victims.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        const double unit_save =
            cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0) -
            cost.estimate_gpu_resident_us(cost.avg_expert_bytes, request.num_tokens);
        const double swap_cost = cost.estimate_cache_swap_us(cost.avg_expert_bytes);

        std::unordered_set<ExpertKey, ExpertKeyHash> admitted;
        std::size_t v_idx = 0;
        for (const auto& re : misses) {
            if (v_idx >= victims.size() || plan.cache_swaps.size() >= config_.adapt_swaps) break;
            const uint32_t fcnt = future_count.count(re.key) ? future_count[re.key] : 0;
            const uint32_t v_fcnt = future_count.count(victims[v_idx].second) ? future_count[victims[v_idx].second] : 0;
            const double net_gain =
                static_cast<double>(static_cast<int>(fcnt) - static_cast<int>(v_fcnt)) * unit_save - swap_cost;
            if (net_gain > 0.0) {
                CacheSwapAction sw;
                sw.evict_key = victims[v_idx].second;
                sw.admit_key = re.key;
                sw.expected_net_gain_us = net_gain;
                plan.cache_swaps.push_back(sw);
                plan.predicted_swap_cost_us += swap_cost;
                admitted.insert(re.key);
                ++v_idx;
            }
        }

        // 完全先読み: 次ステップの既知ミスExpertを余剰PCIe時間で先読み
        const double idle_pcie_us = std::max(0.0, best_cpu_us - (gpu_base + best_pcie_us));
        const double single_pf_us = cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0);
        const uint32_t pf_slots =
            (single_pf_us > 0.0)
                ? std::min<uint32_t>(4, static_cast<uint32_t>((idle_pcie_us + 25.0) / single_pf_us))
                : 0;
        if (pf_slots > 0 && !state.oracle_future_trace.empty()) {
            for (const auto& nk : state.oracle_future_trace[0]) {
                if (plan.prefetch_queue.size() >= pf_slots) break;
                if (state.resident_experts.count(nk) > 0 || admitted.count(nk) > 0) continue;
                plan.prefetch_queue.push_back(nk);
                admitted.insert(nk);
            }
        }
    }

    plan.recommended_pool_workers = best_w;
    plan.recommended_pcie_frac = (m == 0) ? state.current_pcie_frac
                                          : static_cast<double>(best_k) / static_cast<double>(m);
    plan.predicted_gpu_time_us = gpu_base;
    plan.predicted_pcie_time_us = best_pcie_us;
    plan.predicted_cpu_time_us = best_cpu_us;

    const auto t1 = std::chrono::steady_clock::now();
    plan.solver_overhead_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    plan.predicted_total_latency_us =
        std::max(gpu_base + best_pcie_us, best_cpu_us) + plan.predicted_swap_cost_us + plan.solver_overhead_us;
    return plan;
}

}  // namespace strata::opt
