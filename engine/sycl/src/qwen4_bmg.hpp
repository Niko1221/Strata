#pragma once

#include "strata/core/geometry.hpp"
#include "strata/sycl_queue.hpp"
#include <atomic>
#include <cstdlib>
#include <optional>
#include <utility>

namespace strata::qwen4_bmg {
inline bool supported(const sycl::device& device) {
    if constexpr (core::kCompiledGeometry.n_embd != 2048 || core::kCompiledGeometry.n_expert != 256 ||
                  core::kCompiledGeometry.n_expert_used != 8) return false;
    thread_local std::optional<std::pair<sycl::device, bool>> last;
    if (!last || last->first != device)
        last.emplace(device, intel_gpu_gen(device) == IntelGpuGen::Battlemage && !intel_gpu_xe3(device));
    return last->second;
}
// Only the single-device serving path sets this after checking resident slots.
inline std::atomic<bool> resident_serving{false};

inline bool resident() {
    return resident_serving.load(std::memory_order_relaxed);
}
inline bool experts() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_EXPERTS");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
inline bool moe() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_MOE_DOWN");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
inline bool iq4() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_IQ4");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}

inline bool verify(const sycl::device& device) {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_VERIFY");
        return !value || value[0] != '0';
    }();
    return enabled && supported(device);
}
}
