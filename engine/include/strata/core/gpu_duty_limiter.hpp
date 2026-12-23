// GPU duty-cycle limiter and desktop VRAM safety budget helper.
//
// When running heavy inference on a display-attached GPU (such as AMD Radeon RX 9060 XT
// GFX1200 driving a desktop compositor), keeping the GPU saturated at 100% duty cycle or
// exhausting VRAM can starve compositor draw frames and freeze/crash the desktop.
//
// This header provides:
//   - GpuDutyLimiter: sleeps proportionally between inference steps/tokens when
//     --gpu-usage-limit <1..100> (or STRATA_GPU_USAGE_LIMIT) is < 100.
//   - safe_vram_budget_mib: computes the effective VRAM cap honoring both --vram-mib
//     and --vram-reserve-mib (keeping compositor headroom free).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>

namespace strata::core {

struct GpuSafetyDefaults {
    // Recommended headroom on a display-attached GFX1200 (RX 9060 XT 16GB)
    static constexpr uint64_t kDesktopReserveMib = 1536;
    static constexpr int kSafeDutyLimitPercent = 85;
    // Cap individual sleep bursts so latency stays smooth and predictable
    static constexpr uint64_t kMaxSleepUs = 250000;
};

/// Read an optional positive uint64 environment variable.
inline uint64_t read_env_u64(const char* name, uint64_t fallback = 0) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char* end = nullptr;
    unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw) return fallback;
    return static_cast<uint64_t>(v);
}

/// Read --gpu-usage-limit from STRATA_GPU_USAGE_LIMIT (clamped to 1..100, default 100).
inline int read_env_gpu_usage_limit(int fallback = 100) {
    const char* raw = std::getenv("STRATA_GPU_USAGE_LIMIT");
    if (raw == nullptr || raw[0] == '\0') return std::clamp(fallback, 1, 100);
    char* end = nullptr;
    long v = std::strtol(raw, &end, 10);
    if (end == raw) return std::clamp(fallback, 1, 100);
    return std::clamp(static_cast<int>(v), 1, 100);
}

/// Compute effective engine VRAM budget (MiB) respecting both an explicit cap (--vram-mib)
/// and desktop compositor headroom (--vram-reserve-mib).
inline uint64_t safe_vram_budget_mib(uint64_t total_vram_mib, uint64_t user_cap_mib, uint64_t reserve_mib) {
    const uint64_t after_reserve = (total_vram_mib > reserve_mib) ? (total_vram_mib - reserve_mib) : 0;
    if (user_cap_mib == 0) return after_reserve;
    return std::min(user_cap_mib, after_reserve);
}

/// Compute the sleep duration (microseconds) required after `work_us` of GPU activity
/// to keep average GPU duty cycle at or below `limit_percent` (1..100).
inline uint64_t compute_duty_sleep_us(uint64_t work_us, int limit_percent) {
    const int pct = std::clamp(limit_percent, 1, 100);
    if (pct >= 100 || work_us == 0) return 0;
    const uint64_t sleep_us = (work_us * static_cast<uint64_t>(100 - pct)) / static_cast<uint64_t>(pct);
    return std::min(sleep_us, GpuSafetyDefaults::kMaxSleepUs);
}

class GpuDutyLimiter {
public:
    explicit GpuDutyLimiter(int limit_percent = read_env_gpu_usage_limit(100))
        : limit_percent_(std::clamp(limit_percent, 1, 100)) {}

    int limit_percent() const { return limit_percent_; }
    bool enabled() const { return limit_percent_ < 100; }

    void set_limit_percent(int pct) { limit_percent_ = std::clamp(pct, 1, 100); }

    /// Mark the beginning of a GPU work slice (e.g., one token or one layer group).
    void begin_slice() {
        if (!enabled()) return;
        slice_start_ = std::chrono::steady_clock::now();
        active_ = true;
    }

    /// End the GPU work slice and sleep briefly if needed to stay under the duty limit.
    /// Returns the microseconds slept.
    uint64_t end_slice() {
        if (!enabled() || !active_) return 0;
        active_ = false;
        const auto now = std::chrono::steady_clock::now();
        const auto work_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(now - slice_start_).count());
        const uint64_t sleep_us = compute_duty_sleep_us(work_us, limit_percent_);
        if (sleep_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        }
        return sleep_us;
    }

private:
    int limit_percent_;
    bool active_ = false;
    std::chrono::steady_clock::time_point slice_start_{};
};

}  // namespace strata::core
