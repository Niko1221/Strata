#pragma once
// Pure-CPU testable helpers for SM70+ single-thread system-scope release/acquire flag sync.

#include <cstdint>

namespace strata::ds4::sync {

inline constexpr unsigned kWaitPollNanos = 100u;

inline bool seq_reached(uint32_t observed, uint32_t target) noexcept {
    return static_cast<int32_t>(observed - target) >= 0;
}

inline bool ptx_rel_acq_supported(int sm_arch, bool is_hip, bool is_metal) noexcept {
    return !is_hip && !is_metal && sm_arch >= 70;
}

}  // namespace strata::ds4::sync
