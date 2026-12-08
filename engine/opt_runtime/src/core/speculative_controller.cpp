#include "strata/opt/speculative_controller.hpp"

#include <algorithm>
#include <cmath>

namespace strata::opt {

SpeculativeController::SpeculativeController(uint32_t max_draft_len, double ema_alpha)
    : max_draft_len_(std::clamp<uint32_t>(max_draft_len, 1, 16)),
      ema_alpha_(std::clamp(ema_alpha, 0.02, 0.8)) {}

void SpeculativeController::reset() {
    smoothed_accept_rate_ = 0.55;
}

void SpeculativeController::observe_acceptance(double accept_rate) {
    const double clamped = std::clamp(accept_rate, 0.0, 1.0);
    smoothed_accept_rate_ = (1.0 - ema_alpha_) * smoothed_accept_rate_ + ema_alpha_ * clamped;
}

SpeculativeDecision SpeculativeController::recommend(const RuntimeState& state,
                                                     const ExpertRequest& request,
                                                     const HardwareCostModel& cost) const noexcept {
    SpeculativeDecision best;
    const double p = std::clamp(0.5 * smoothed_accept_rate_ + 0.5 * request.draft_confidence, 0.05, 0.98);
    const double base_hit = std::clamp(state.recent_vram_hit_rate, 0.1, 0.99);

    // 各ドラフト長 L について「期待生成トークン数 / 検証ステップコスト」を最大化
    double best_score = -1.0;
    for (uint32_t L = 1; L <= max_draft_len_; ++L) {
        // 幾何級数による期待受容トークン数: (1 - p^(L+1)) / (1 - p)
        const double expected_tokens =
            (p > 0.999) ? static_cast<double>(L + 1)
                        : (1.0 - std::pow(p, static_cast<double>(L + 1))) / (1.0 - p);
        // 検証バッチ増によるExpertユニーク数増加・コスト増（ヒット率が低いほどペナルティ大）
        const double miss_penalty = (1.0 - base_hit) * (0.28 * static_cast<double>(L));
        const double gpu_scale = 1.0 + 0.08 * static_cast<double>(L);
        const double rel_cost = gpu_scale + miss_penalty +
                                (cost.gpu_kernel_launch_us / 1000.0) * 0.1 * static_cast<double>(L);
        const double throughput_score = expected_tokens / rel_cost;
        if (throughput_score > best_score) {
            best_score = throughput_score;
            best.draft_len = L;
            best.expected_tokens_per_step = expected_tokens;
        }
    }

    // ドラフト長と受容率に応じた --spec-min-p 閾値の動的設定
    best.spec_min_p = std::clamp(0.85 - 0.35 * p + 0.12 * (1.0 - base_hit), 0.35, 0.90);
    return best;
}

}  // namespace strata::opt
