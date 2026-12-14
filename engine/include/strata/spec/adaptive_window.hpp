// Request-local bound on the existing linear speculative verifier. T includes the anchor.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::spec {

class AdaptiveWindow {
public:
    static bool requested(const char* env) { return env && env[0] == '1' && env[1] == '\0'; }

    // The slowest measured H2D link of the offloaded stages, in decimal MB/s.
    // Unknown coverage or bandwidth is conservative. Never widen a configured window.
    AdaptiveWindow(bool enabled, int max_t, int64_t resident, int64_t total, int link_mbps, bool mtp_safe)
        : enabled_(enabled), mtp_allowed_(!enabled || mtp_safe), ceiling_(std::max(1, max_t)) {
        if (enabled && !(total > 0 && resident == total)) {
            const bool covered = total > 0 && resident >= total - total / 2 && resident < total;
            ceiling_ = std::min(ceiling_, covered && link_mbps >= 12000 ? 4 : 2);
        }
    }

    bool enabled() const { return enabled_; }
    bool mtp_allowed() const { return mtp_allowed_; }
    int ceiling() const { return ceiling_; }
    int width() const {
        if (!enabled_) return ceiling_;
        if (remaining_ > 0) return 1;
        return ema_ >= 3072 ? ceiling_ : std::min(2, ceiling_);
    }
    int draft_width(int t, bool df2) const {
        if (!enabled_) return t;
        return !df2 && !mtp_allowed_ ? 1 : std::min(t, width());
    }
    int lookup_k(int k) const { return chain_k(1, k); }
    int chain_k(int t, int k) const {
        return enabled_ ? std::min(k, std::max(0, width() - t)) : k;
    }

    // Called only after a successful normal commit. No token, KV or QSA pointer is
    // needed. A rejected proposal exposes one mismatch, never the tentative tail.
    // Anchor-only rounds only advance a pending retry. They are not rejections.
    void observe_committed(int t, int accepted) {
        if (!enabled_ || t < 1 || t > ceiling_ || accepted < 0 || accepted >= t) return;
        if (t == 1) {
            if (remaining_ > 0) { --remaining_; ++paused_; }
            return;
        }
        if (observations_ && ema_ < 2048) ++probes_;
        const int tested = std::min(t - 1, accepted + 1);
        const int sample = static_cast<int>((int64_t{4096} * accepted + tested / 2) / tested);
        // Q12, alpha=1/2, round half up. First real observation seeds the EMA.
        ema_ = observations_ ? (ema_ + sample + 1) / 2 : sample;
        ++observations_;
        if (ema_ < 2048) {
            remaining_ = delay_;
            delay_ = std::min(64, delay_ * 2);
        } else {
            remaining_ = 0;
            delay_ = 8;
        }
    }

    int ema_q12() const { return ema_; }
    int remaining() const { return remaining_; }
    int64_t observations() const { return observations_; }
    int64_t paused() const { return paused_; }
    int64_t probes() const { return probes_; }

private:
    bool enabled_, mtp_allowed_;
    int ceiling_;
    int ema_ = 2048, remaining_ = 0, delay_ = 8;
    int64_t observations_ = 0, paused_ = 0, probes_ = 0;
};

} // namespace strata::spec
