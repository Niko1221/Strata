#pragma once

#include <cstdint>

#include "strata/opt/types.hpp"

namespace strata::opt {

struct SpeculativeDecision {
    double spec_min_p = 0.70;
    uint32_t draft_len = 4;
    double expected_tokens_per_step = 2.0;
};

class SpeculativeController {
public:
    explicit SpeculativeController(uint32_t max_draft_len = 8, double ema_alpha = 0.20);

    void reset();
    void observe_acceptance(double accept_rate);

    SpeculativeDecision recommend(const RuntimeState& state,
                                  const ExpertRequest& request,
                                  const HardwareCostModel& cost) const noexcept;

    double smoothed_accept_rate() const noexcept { return smoothed_accept_rate_; }

private:
    uint32_t max_draft_len_ = 8;
    double ema_alpha_ = 0.20;
    double smoothed_accept_rate_ = 0.55;
};

}  // namespace strata::opt
