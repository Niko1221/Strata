#include "strata/opt/prefetch_controller.hpp"

#include <algorithm>
#include <cmath>

namespace strata::opt {

PrefetchController::PrefetchController(double decay, double transition_weight)
    : decay_(std::clamp(decay, 0.7, 0.999)),
      transition_weight_(std::clamp(transition_weight, 0.0, 1.0)) {}

void PrefetchController::reset() {
    prev_layer_routed_.clear();
    transitions_.clear();
    layer_freq_.clear();
}

void PrefetchController::observe_routing(uint16_t layer_id, const std::vector<ExpertKey>& routed) {
    auto& freq_map = layer_freq_[layer_id];
    for (auto& [k, v] : freq_map) {
        v *= decay_;
    }
    for (const auto& k : routed) {
        freq_map[k] += 1.0;
    }

    auto prev_it = prev_layer_routed_.find(layer_id);
    if (prev_it != prev_layer_routed_.end()) {
        for (const auto& prev_k : prev_it->second) {
            auto& trans_map = transitions_[prev_k];
            for (auto& [nk, nv] : trans_map) {
                nv *= decay_;
            }
            for (const auto& cur_k : routed) {
                trans_map[cur_k] += 1.0;
            }
        }
    }
    prev_layer_routed_[layer_id] = routed;
}

std::vector<std::unordered_map<ExpertKey, double, ExpertKeyHash>>
PrefetchController::predict_future_probs(uint16_t layer_id,
                                         const std::vector<ExpertKey>& current_routed,
                                         uint32_t horizon) const {
    std::vector<std::unordered_map<ExpertKey, double, ExpertKeyHash>> result;
    if (horizon == 0) return result;
    result.resize(horizon);

    // 1) 減衰頻度ベースライン分布
    std::unordered_map<ExpertKey, double, ExpertKeyHash> freq_probs;
    auto fit = layer_freq_.find(layer_id);
    if (fit != layer_freq_.end()) {
        double total = 0.0;
        for (const auto& [k, v] : fit->second) total += v;
        if (total > 0.0) {
            const double k_scale = static_cast<double>(std::max<std::size_t>(1, current_routed.size()));
            for (const auto& [k, v] : fit->second) {
                freq_probs[k] = std::clamp((v / total) * k_scale, 0.0, 1.0);
            }
        }
    }

    // 2) 1次マルコフ遷移確率（直近ルーティングからの条件付き確率）
    std::unordered_map<ExpertKey, double, ExpertKeyHash> trans_probs;
    for (const auto& cur_k : current_routed) {
        auto tit = transitions_.find(cur_k);
        if (tit == transitions_.end()) continue;
        double sum_w = 0.0;
        for (const auto& [nk, nv] : tit->second) sum_w += nv;
        if (sum_w <= 0.0) continue;
        const double k_scale = static_cast<double>(std::max<std::size_t>(1, current_routed.size()));
        for (const auto& [nk, nv] : tit->second) {
            const double p = std::clamp((nv / sum_w) * k_scale, 0.0, 1.0);
            trans_probs[nk] = std::max(trans_probs[nk], p);
        }
    }

    // 3) ホライズン h = 0..horizon-1 へ混合・減衰展開
    for (uint32_t h = 0; h < horizon; ++h) {
        const double w_trans = transition_weight_ * std::pow(0.72, static_cast<double>(h));
        const double w_freq = 1.0 - w_trans;
        auto& out = result[h];

        for (const auto& [k, fp] : freq_probs) {
            const double tp = trans_probs.count(k) ? trans_probs.at(k) : 0.0;
            const double p = std::clamp(w_trans * tp + w_freq * fp, 0.0, 1.0);
            if (p >= 0.03) out[k] = p;
        }
        for (const auto& [k, tp] : trans_probs) {
            if (out.count(k) > 0) continue;
            const double p = std::clamp(w_trans * tp, 0.0, 1.0);
            if (p >= 0.03) out[k] = p;
        }
    }
    return result;
}

std::vector<ExpertKey> PrefetchController::plan_prefetch(const RuntimeState& state,
                                                         const HardwareCostModel& cost,
                                                         double idle_pcie_budget_us,
                                                         uint32_t max_items) const {
    std::vector<ExpertKey> queue;
    if (max_items == 0 || state.future_horizon_probs.empty() || idle_pcie_budget_us <= 0.0) {
        return queue;
    }

    const double single_transfer_us = cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0);
    if (single_transfer_us <= 0.0) return queue;
    const uint32_t budget_items =
        std::min(max_items, static_cast<uint32_t>(idle_pcie_budget_us / single_transfer_us));
    if (budget_items == 0) return queue;

    std::vector<std::pair<double, ExpertKey>> candidates;
    for (const auto& [k, prob] : state.future_horizon_probs[0]) {
        if (state.resident_experts.count(k) > 0) continue;
        if (prob >= 0.20) {
            candidates.emplace_back(prob, k);
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (uint32_t i = 0; i < budget_items && i < candidates.size(); ++i) {
        queue.push_back(candidates[i].second);
    }
    return queue;
}

}  // namespace strata::opt
