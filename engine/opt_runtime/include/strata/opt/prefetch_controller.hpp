#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

// Phase 5: 1次マルコフ遷移＋減衰頻度ハイブリッドによるExpert先読み予測器
class PrefetchController {
public:
    explicit PrefetchController(double decay = 0.96, double transition_weight = 0.70);

    void reset();

    // ステップごとのルーティング履歴をオンライン学習
    void observe_routing(uint16_t layer_id, const std::vector<ExpertKey>& routed);

    // 将来 horizon ステップ分の Expert 出現確率マップを予測
    std::vector<std::unordered_map<ExpertKey, double, ExpertKeyHash>>
    predict_future_probs(uint16_t layer_id,
                         const std::vector<ExpertKey>& current_routed,
                         uint32_t horizon) const;

    // PCIe余剰時間予算内で非同期先読みキューを生成
    std::vector<ExpertKey> plan_prefetch(const RuntimeState& state,
                                         const HardwareCostModel& cost,
                                         double idle_pcie_budget_us,
                                         uint32_t max_items) const;

private:
    double decay_ = 0.96;
    double transition_weight_ = 0.70;

    // layer_id -> 直前ステップのルーティング結果
    std::unordered_map<uint16_t, std::vector<ExpertKey>> prev_layer_routed_;
    // (prev_expert) -> (next_expert -> 減衰カウント)
    std::unordered_map<ExpertKey,
                       std::unordered_map<ExpertKey, double, ExpertKeyHash>,
                       ExpertKeyHash>
        transitions_;
    // layer_id -> (expert -> 減衰出現頻度)
    std::unordered_map<uint16_t, std::unordered_map<ExpertKey, double, ExpertKeyHash>>
        layer_freq_;
};

}  // namespace strata::opt
