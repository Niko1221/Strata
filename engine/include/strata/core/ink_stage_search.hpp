// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace strata::core {

struct InkStageCandidate {
    size_t ranges = 16;
    bool batch = true;
    constexpr bool operator==(const InkStageCandidate&) const = default;
};

// Twelve observations per transfer shape. Three measured parents seed a child;
// the incumbent wins ties and small changes within the timing margin.
class InkStageSearch {
public:
    bool complete() const noexcept { return trial_ == choices_.size(); }
    InkStageCandidate trial() const noexcept { return complete() ? best() : choices_[trial_]; }
    InkStageCandidate best() const noexcept { return choices_[best_]; }

    void observe(float milliseconds) noexcept {
        if (complete() || !std::isfinite(milliseconds) || milliseconds < 0.f) return;
        samples_[sample_++] = milliseconds;
        if (sample_ != samples_.size()) return;
        std::sort(samples_.begin(), samples_.end());
        scores_[trial_] = samples_[1];
        ++trial_;
        sample_ = 0;
        if (trial_ == 3) {
            std::array<size_t, 3> parents{0, 1, 2};
            std::sort(parents.begin(), parents.end(), [&](size_t a, size_t b) {
                return scores_[a] == scores_[b] ? a < b : scores_[a] < scores_[b];
            });
            const auto first = choices_[parents[0]];
            const auto second = choices_[parents[1]];
            choices_[3] = {second.ranges, first.batch};
            if (std::find(choices_.begin(), choices_.begin() + 3, choices_[3]) != choices_.begin() + 3) {
                choices_[3] = {8, first.batch};
            }
        }
        if (complete()) {
            for (size_t n = 1; n < choices_.size(); ++n) {
                if (scores_[n] < scores_[0] * 0.95f && scores_[n] < scores_[best_]) best_ = n;
            }
        }
    }

private:
    std::array<InkStageCandidate, 4> choices_{{{16, true}, {4, true}, {16, false}, {}}};
    std::array<float, 4> scores_{};
    std::array<float, 3> samples_{};
    size_t trial_ = 0, sample_ = 0, best_ = 0;
};

}  // namespace strata::core
