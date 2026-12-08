#include "strata/opt/policies/mpc_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace strata::opt {

MPCPolicy::MPCPolicy(PolicyConfig config)
    : config_(config),
      adapted_pcie_frac_(config.pcie_frac),
      adapted_workers_(config.pool_workers),
      adapted_spec_min_p_(config.spec_min_p) {}

void MPCPolicy::reset() {
    adapted_pcie_frac_ = config_.pcie_frac;
    adapted_workers_ = config_.pool_workers;
    adapted_spec_min_p_ = config_.spec_min_p;
    adapted_draft_len_ = 4;
    ema_freq_.clear();
}

void MPCPolicy::observe(const TelemetryRecord& record) {
    // 長期層: 実測フィードバックによるワーカー数・PCIe比率の適応調整
    const double gpu_pcie = record.gpu_time_us + record.pcie_time_us;
    const double cpu_total = record.cpu_drain_us + record.cpu_repark_us;
    if (cpu_total > gpu_pcie * 1.12) {
        adapted_pcie_frac_ = std::min(0.85, adapted_pcie_frac_ + 0.03);
        adapted_workers_ = std::min<uint32_t>(16, adapted_workers_ + 1);
    } else if (gpu_pcie > cpu_total * 1.12) {
        adapted_pcie_frac_ = std::max(0.10, adapted_pcie_frac_ - 0.03);
    }
}

ExecutionPlan MPCPolicy::optimize(const RuntimeState& state,
                                  const ExpertRequest& request,
                                  const HardwareCostModel& cost) {
    const auto t0 = std::chrono::steady_clock::now();

    ExecutionPlan plan;
    plan.policy_used = PolicyType::MPC;

    // ------------------------------------------------------------------
    // 1. 短期層: 最適makespanによる CPU/GPU/PCIe 割当
    // ------------------------------------------------------------------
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

    const uint32_t m = static_cast<uint32_t>(misses.size());
    const uint32_t base_w = std::clamp<uint32_t>(adapted_workers_, 1, cost.max_cpu_workers);
    uint32_t best_k = 0;
    uint32_t best_w = base_w;
    double best_mk = std::numeric_limits<double>::max();
    double best_pcie_us = 0.0;
    double best_cpu_us = 0.0;

    std::vector<uint32_t> w_cands;
    for (uint32_t w : {4u, 8u, 12u, 16u}) {
        if (w <= cost.max_cpu_workers) w_cands.push_back(w);
    }
    if (w_cands.empty()) w_cands.push_back(base_w);

    for (uint32_t w : w_cands) {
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

    // ------------------------------------------------------------------
    // 2. 中期層: ホライズンH予測確率に基づくリスク調整済スワップ & 非同期Prefetch
    // ------------------------------------------------------------------
    const double unit_save =
        cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0) -
        cost.estimate_gpu_resident_us(cost.avg_expert_bytes, request.num_tokens);
    const double swap_cost = cost.estimate_cache_swap_us(cost.avg_expert_bytes);

    auto horizon_value = [&](const ExpertKey& key) -> std::pair<double, double> {
        double mean_hits = 0.0;
        double var_hits = 0.0;
        if (!state.future_horizon_probs.empty()) {
            double disc = 1.0;
            const std::size_t H = std::min<std::size_t>(state.future_horizon_probs.size(), config_.mpc_horizon);
            for (std::size_t h = 0; h < H; ++h) {
                auto it = state.future_horizon_probs[h].find(key);
                const double p = (it != state.future_horizon_probs[h].end()) ? it->second : 0.0;
                mean_hits += disc * p;
                var_hits += disc * disc * p * (1.0 - p);
                disc *= 0.88;
            }
        }
        auto eit = ema_freq_.find(key);
        const double ema_hits = (eit != ema_freq_.end()) ? std::min(6.0, eit->second * 0.75) : 0.0;
        const double eff_hits = std::max(mean_hits * 1.6, ema_hits);
        return {eff_hits * unit_save, std::sqrt(std::max(0.0, var_hits)) * unit_save};
    };

    // 退避候補をホライズン価値昇順でソート
    std::vector<std::pair<double, ExpertKey>> victims;
    victims.reserve(state.cache_metadata.size());
    for (const auto& [k, info] : state.cache_metadata) {
        if (info.pinned) continue;
        const auto [v_val, _] = horizon_value(k);
        const double combined_val = std::max(v_val, info.score * unit_save * 0.45);
        victims.emplace_back(combined_val, k);
    }
    std::sort(victims.begin(), victims.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // 2a) ミスExpertからのスワップ判定
    std::unordered_set<ExpertKey, ExpertKeyHash> scheduled_admits;
    std::size_t v_idx = 0;
    for (const auto& re : misses) {
        if (v_idx >= victims.size() || plan.cache_swaps.size() >= config_.adapt_swaps) break;
        const auto [admit_val, admit_std] = horizon_value(re.key);
        const double risk_adj_val = admit_val - config_.risk_aversion_lambda * admit_std;
        const double net_gain = risk_adj_val - victims[v_idx].first - swap_cost;
        if (net_gain > config_.swap_hysteresis_margin_us) {
            CacheSwapAction sw;
            sw.evict_key = victims[v_idx].second;
            sw.admit_key = re.key;
            sw.expected_net_gain_us = net_gain;
            plan.cache_swaps.push_back(sw);
            plan.predicted_swap_cost_us += swap_cost;
            scheduled_admits.insert(re.key);
            ++v_idx;
        }
    }

    // 2b) 余剰PCIe帯域を使った非同期Prefetch（GPU+PCIeがCPUより早く終わる隙間を活用）
    const double idle_pcie_us = std::max(0.0, best_cpu_us - (gpu_base + best_pcie_us));
    const double single_pf_us = cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0);
    // CPU待ちの隙間＋微小バジェット分で先読み件数を決定
    const uint32_t pf_slots =
        (single_pf_us > 0.0)
            ? std::min<uint32_t>(4, static_cast<uint32_t>((idle_pcie_us + 20.0) / single_pf_us))
            : 0;
    if (pf_slots > 0 && !state.future_horizon_probs.empty()) {
        std::vector<std::pair<double, ExpertKey>> pf_cands;
        for (const auto& [k, prob] : state.future_horizon_probs[0]) {
            if (state.resident_experts.count(k) > 0 || scheduled_admits.count(k) > 0) continue;
            if (prob >= 0.25) {
                pf_cands.emplace_back(prob, k);
            }
        }
        std::sort(pf_cands.begin(), pf_cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (uint32_t i = 0; i < pf_slots && i < pf_cands.size(); ++i) {
            plan.prefetch_queue.push_back(pf_cands[i].second);
        }
    }

    // ------------------------------------------------------------------
    // 3. 長期層パラメータ反映
    // ------------------------------------------------------------------
    plan.recommended_pool_workers = best_w;
    plan.recommended_pcie_frac = (m == 0) ? adapted_pcie_frac_
                                          : static_cast<double>(best_k) / static_cast<double>(m);
    plan.recommended_spec_min_p = adapted_spec_min_p_;
    plan.recommended_spec_draft_len = adapted_draft_len_;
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
