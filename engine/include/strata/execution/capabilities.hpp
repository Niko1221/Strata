#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

#include <cstddef>
#include <cstdint>

namespace strata::execution {

enum class Backend { cuda, hip, metal, sycl, cpu };

inline const char* backend_name(Backend b) {
    switch (b) {
    case Backend::cuda: return "cuda";
    case Backend::hip: return "hip";
    case Backend::metal: return "metal";
    case Backend::sycl: return "sycl";
    case Backend::cpu: return "cpu";
    }
    return "unknown";
}

// Query these once per device. A zero limit means unknown, never unlimited.
struct DeviceLimits {
    int processors, warps_per_processor;
    std::size_t shared_per_processor, shared_per_block, l2_bytes;
    std::uint64_t memory_bytes;
    int graph_threads;
};

// The code is meaningful only within its backend. Keep reported identity intact
// even under a compatibility shim. Code images and per-run budgets live elsewhere.
struct DeviceCapabilities {
    const Backend backend;
    const int reported_code;
    const bool unified_memory;

    constexpr DeviceCapabilities(Backend b, int code, DeviceLimits limits, bool unified) noexcept
        : backend(b), reported_code(code), unified_memory(unified), limits_(limits) {}
    constexpr const DeviceLimits& limits() const noexcept { return limits_; }

    // The current free-byte query already accounts for allocated weights.
    // Reserve only outstanding allocations and operator headroom.
    constexpr std::uint64_t allocatable(std::uint64_t free_bytes, std::uint64_t reserve) const noexcept {
        const auto usable = free_bytes < limits_.memory_bytes ? free_bytes : limits_.memory_bytes;
        return usable > reserve ? usable - reserve : 0;
    }

private:
    DeviceLimits limits_;
};

} // namespace strata::execution

#pragma pop_macro("DeviceCapabilities")
