#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

struct WddmMemorySample {
    std::uint64_t budget = 0;
    std::uint64_t local = 0;
    std::uint64_t nonlocal = 0;
    std::uint64_t adapter_free = 0;
    std::uint64_t dxgi_local = 0;
    std::uint64_t dxgi_nonlocal = 0;
};

// One sweep per observed displacement episode. Process residency comes from the
// GPU performance counters. DXGI supplies the budget and diagnostic readings.
class WddmRecovery {
public:
    static constexpr std::uint64_t MiB = 1ull << 20;
    static constexpr std::uint64_t kLoss = 128 * MiB;
    static constexpr std::uint64_t kReserve = 128 * MiB;
    static constexpr std::uint64_t kStep = 256 * MiB;
    static constexpr unsigned kStableSamples = 3;

    enum class Event { None, Baseline, Displaced, Recovered, SweepExhausted, TouchFailed };

    template<class Touch>
    Event step(WddmMemorySample s, std::uint64_t bytes, bool safe_to_touch, Touch touch) {
        if (!s.budget || !s.local || !bytes) {
            reset_dwell();
            return Event::None;
        }
        if (!baseline_.local) {
            if (fits(s.budget, s.local) && s.adapter_free >= kReserve) {
                baseline_ = s;
                return Event::Baseline;
            }
            return Event::None;
        }
        const bool local_down = s.local < baseline_.local && baseline_.local - s.local >= kLoss;
        const bool nonlocal_up = s.nonlocal > baseline_.nonlocal && s.nonlocal - baseline_.nonlocal >= kLoss;
        if (phase_ == Phase::Healthy) {
            if (!local_down || !nonlocal_up) return Event::None;
            phase_ = Phase::Waiting;
            return Event::Displaced;
        }
        if (!local_down && !nonlocal_up) {
            if (++back_ < kStableSamples) return Event::None;
            phase_ = Phase::Healthy;
            offset_ = 0;
            stable_ = back_ = 0;
            return Event::Recovered;
        }

        back_ = 0;
        // Current usage looks low while pages are out. Only touch memory when
        // the budget could hold the original working set plus reserve.
        const std::uint64_t missing = s.local >= baseline_.local ? 0 : baseline_.local - s.local;
        if (!fits(s.budget, baseline_.local) || !fits(s.adapter_free, missing)) {
            reset_dwell();
            return Event::None;
        }
        if (phase_ == Phase::Waiting && ++stable_ >= kStableSamples) {
            phase_ = Phase::Sweeping;
            stable_ = 0;
        }
        if (phase_ != Phase::Sweeping) return Event::None;
        if (offset_ >= bytes) {
            if (++stable_ < kStableSamples) return Event::None;
            phase_ = Phase::Exhausted;
            return Event::SweepExhausted;
        }
        if (!safe_to_touch) return Event::None;
        const auto count = std::min(kStep, bytes - offset_);
        if (!touch(offset_, count)) {
            phase_ = Phase::Exhausted;
            return Event::TouchFailed;
        }
        offset_ += count;
        return Event::None;
    }

private:
    static bool fits(std::uint64_t budget, std::uint64_t usage) {
        return budget >= usage && budget - usage >= kReserve;
    }
    void reset_dwell() {
        stable_ = back_ = 0;
        if (phase_ == Phase::Sweeping) {
            offset_ = 0;
            phase_ = Phase::Waiting;
        }
    }

    enum class Phase { Healthy, Waiting, Sweeping, Exhausted };
    WddmMemorySample baseline_{};
    Phase phase_ = Phase::Healthy;
    unsigned stable_ = 0, back_ = 0;
    std::uint64_t offset_ = 0;
};

}  // namespace strata::core
