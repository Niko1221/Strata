#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::core {
// An opt-in, request-bound A/B experiment. A candidate is temporary until
// three comparable consecutive pairs independently support it. No model data
// is retained and a cancelled/ineligible request aborts the experiment.
class PcieEvidenceTuner {
public:
    struct Sample {
        std::int64_t context, read, generated, accepted, offered, hits, lookups, offloaded;
        double prompt_ms, decode_ms;
    };
    enum class Event { None, Trial, Baseline, Accepted, Rejected, Aborted };
    struct Decision { Event event; double share; };
    bool active() const { return trial_; }
    // A recheck supplies a direction; it never changes the active share itself.
    void offer(double proposed) { if (!trial_ && std::isfinite(proposed)) proposed_ = proposed; }
    Decision observe(const Sample& s, double current, double limit, bool eligible) {
        if (!eligible || !valid(s)) {
            if (trial_) return reset(Event::Aborted);
            return {Event::None, current};
        }
        if (!trial_) {
            if (++cooldown_ < 8) return {Event::None, current};
            cooldown_ = 0;
            baseline_ = current;
            if (std::isfinite(proposed_) && std::fabs(proposed_ - current) >= 0.025)
                direction_ = proposed_ > current ? 1 : -1;
            proposed_ = std::numeric_limits<double>::quiet_NaN();
            candidate_ = std::clamp(current + direction_ * 0.05, 0.10, limit);
            if (std::fabs(candidate_ - current) < 0.025) {
                direction_ = -direction_;
                candidate_ = std::clamp(current + direction_ * 0.05, 0.10, limit);
                if (std::fabs(candidate_ - current) < 0.025) return {Event::None, current};
            }
            a_ = s; trial_ = true; candidate_phase_ = true; pairs_ = 0;
            return {Event::Trial, candidate_};
        }
        if (std::fabs(current - (candidate_phase_ ? candidate_ : baseline_)) > 0.001)
            return reset(Event::Aborted);
        if (!candidate_phase_) {
            a_ = s; candidate_phase_ = true;
            return {Event::Trial, candidate_};
        }
        if (!comparable(a_, s)) return reset(Event::Aborted);
        const double a_decode = a_.decode_ms / a_.generated;
        const double b_decode = s.decode_ms / s.generated;
        const double a_prefill = a_.prompt_ms / a_.read;
        const double b_prefill = s.prompt_ms / s.read;
        // Every pair must show at least 5% faster decode with at most 3%
        // prefill regression. Inconclusive evidence returns to the baseline.
        if (!(b_decode <= 0.95 * a_decode && b_prefill <= 1.03 * a_prefill))
            return reset(Event::Rejected);
        if (++pairs_ == 3) {
            trial_ = false; candidate_phase_ = false; cooldown_ = 0;
            return {Event::Accepted, candidate_};
        }
        candidate_phase_ = false;
        return {Event::Baseline, baseline_};
    }
private:
    static bool valid(const Sample& s) {
        return s.context > 0 && s.read >= 512 && s.generated >= 128 && s.offered >= 64 && s.lookups >= 1000 &&
               s.accepted >= 0 && s.accepted <= s.offered && s.hits >= 0 && s.hits <= s.lookups && s.offloaded >= 0 &&
               std::isfinite(s.prompt_ms) && std::isfinite(s.decode_ms) && s.prompt_ms > 0 && s.decode_ms > 0;
    }
    static bool near(double a, double b, double tolerance) {
        return std::fabs(a-b) <= tolerance * std::max(a,b);
    }
    static bool comparable(const Sample& a, const Sample& b) {
        return near((double)a.context, (double)b.context, 0.10) && near((double)a.read, (double)b.read, 0.25) &&
               near((double)a.generated, (double)b.generated, 0.25) &&
               std::fabs((double)a.accepted/a.offered - (double)b.accepted/b.offered) <= 0.05 &&
               std::fabs((double)a.hits/a.lookups - (double)b.hits/b.lookups) <= 0.02 &&
               near((double)(a.lookups+a.offloaded)/a.generated, (double)(b.lookups+b.offloaded)/b.generated, 0.10);
    }
    Decision reset(Event e) {
        trial_ = candidate_phase_ = false; pairs_ = cooldown_ = 0; direction_ = -direction_;
        return {e, baseline_};
    }
    Sample a_{}; bool trial_ = false, candidate_phase_ = false;
    int pairs_ = 0, cooldown_ = 0, direction_ = 1;
    double baseline_ = 0, candidate_ = 0;
    double proposed_ = std::numeric_limits<double>::quiet_NaN();
};
}
