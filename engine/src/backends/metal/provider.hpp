#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

#include "strata/backends/provider.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::metal_provider {

// Constants matching engine/metal/src/engine/arena_budget.h (decimal GB = 1e9).
inline constexpr double kGB = 1e9;
inline constexpr double kLeaveShare = 0.40;
inline constexpr double kResidentLeaveShare = 0.30;
inline constexpr double kBigMacBytes = 64.0 * kGB;
inline constexpr double kMinKeepFreeBytes = 7.0 * kGB;
inline constexpr double kKeepFreeRatio = 0.15;
inline constexpr double kFileCacheHeadroomBytes = 12.0 * kGB;

enum class StubCategory : std::uint8_t {
    generated      = 0, // Generated from kernel headers via metal/tools/gen_stubs.py
    version_bridge = 1, // Added across engine releases pending Metal implementation
    feature_noop   = 2, // Opt-in non-Metal feature answering "nothing to do"
    cuda_only_noop = 3, // CUDA/HIP-only entry point kept so shared host files link
};

struct StubManifestEntry {
    std::string_view path{};
    StubCategory category = StubCategory::version_bridge;
    bool auto_generated = false;
};

// Explicit retirement manifest for all existing Metal stub files under engine/metal/src/engine/.
inline constexpr std::array<StubManifestEntry, 18> kStubManifest{{
    {"engine/metal/src/engine/stubs.cpp",                 StubCategory::generated,      true},
    {"engine/metal/src/engine/stubs_0145.cpp",            StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_0219.cpp",            StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_023.cpp",             StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_0237.cpp",            StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_025.cpp",             StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_0291.cpp",            StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_144.cpp",             StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_b16t32.cpp",          StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_df2.cpp",             StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_gyro.cpp",            StubCategory::feature_noop,   false},
    {"engine/metal/src/engine/stubs_i8.cpp",              StubCategory::version_bridge, false},
    {"engine/metal/src/engine/stubs_kv_dma.cpp",          StubCategory::feature_noop,   false},
    {"engine/metal/src/engine/stubs_mtp_indirect.cpp",    StubCategory::feature_noop,   false},
    {"engine/metal/src/engine/stubs_peer_autonomous.cpp", StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_prompt_f16.cpp",      StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_q8v2.cpp",            StubCategory::cuda_only_noop, false},
    {"engine/metal/src/engine/stubs_t32_dense.cpp",       StubCategory::cuda_only_noop, false},
}};

constexpr std::size_t count_stubs(StubCategory category) noexcept {
    std::size_t count = 0;
    for (const auto& entry : kStubManifest) {
        if (entry.category == category) ++count;
    }
    return count;
}

// Pure unified-memory device snapshot. Zero Objective-C++, Metal, or env dependencies.
struct DeviceSnapshot {
    std::string_view chip_name{};     // e.g. "apple-m4", "apple-m5-max"
    int gpu_cores = 0;
    std::uint64_t phys_bytes = 0;
    std::uint64_t working_set_bytes = 0;
    std::uint64_t filecache_min_bytes = 0;
    std::size_t threadgroup_memory_bytes = 32768;
    int max_threads_per_threadgroup = 1024;
    bool supports_bfloat16 = true;
    bool supports_residency_sets = true;
    bool supports_ssd_streaming = true;
};

struct ResidencyCapabilities {
    bool unified_memory = true;
    bool residency_sets = false;
    bool ssd_streaming = false;
    double keep_free_bytes = 0.0;
    double anonymous_footprint_cap_bytes = 0.0;
    double resident_cap_bytes = 0.0;
};

constexpr double max_d(double a, double b) noexcept { return a > b ? a : b; }
constexpr double min_d(double a, double b) noexcept { return a < b ? a : b; }

constexpr double keep_free_bytes(std::uint64_t phys_bytes) noexcept {
    return max_d(kMinKeepFreeBytes, kKeepFreeRatio * static_cast<double>(phys_bytes));
}

constexpr double footprint_cap_bytes(std::uint64_t phys_bytes,
                                     std::uint64_t working_set_bytes,
                                     std::uint64_t filecache_min_bytes = 0) noexcept {
    const double phys = static_cast<double>(phys_bytes);
    const double ws = static_cast<double>(working_set_bytes);
    double leave = keep_free_bytes(phys_bytes);
    if (phys >= kBigMacBytes) {
        leave = max_d(leave, kLeaveShare * phys);
        if (filecache_min_bytes > 0) {
            leave = max_d(leave, static_cast<double>(filecache_min_bytes) + kFileCacheHeadroomBytes);
        }
    }
    const double budget = phys > leave ? phys - leave : 0.0;
    return min_d(ws, budget);
}

constexpr double resident_cap_bytes(std::uint64_t phys_bytes,
                                    std::uint64_t working_set_bytes) noexcept {
    const double phys = static_cast<double>(phys_bytes);
    const double ws = static_cast<double>(working_set_bytes);
    double leave = keep_free_bytes(phys_bytes);
    if (phys >= kBigMacBytes) {
        leave = max_d(leave, kResidentLeaveShare * phys);
    }
    const double budget = phys > leave ? phys - leave : 0.0;
    return min_d(ws, budget);
}

constexpr ResidencyCapabilities resolve_residency(const DeviceSnapshot& d) noexcept {
    return {
        true,
        d.supports_residency_sets,
        d.supports_ssd_streaming,
        keep_free_bytes(d.phys_bytes),
        footprint_cap_bytes(d.phys_bytes, d.working_set_bytes, d.filecache_min_bytes),
        resident_cap_bytes(d.phys_bytes, d.working_set_bytes),
    };
}

constexpr backends::BackendProfile snapshot_profile(const DeviceSnapshot& d) noexcept {
    const bool ready = d.gpu_cores > 0 && d.phys_bytes > 0 && d.working_set_bytes > 0;
    const auto max_tier = (ready && d.supports_residency_sets) ? backends::OptimizationTier::family
                                                               : backends::OptimizationTier::portable;
    const execution::DeviceLimits limits{
        d.gpu_cores > 0 ? d.gpu_cores : 0,
        0,
        d.threadgroup_memory_bytes,
        d.threadgroup_memory_bytes,
        0,
        d.working_set_bytes,
        d.max_threads_per_threadgroup > 0 ? d.max_threads_per_threadgroup : 0,
    };
    const execution::DeviceCapabilities caps{
        backends::BackendKind::metal,
        d.gpu_cores > 0 ? d.gpu_cores : 0,
        limits,
        true, // Apple Silicon is always unified memory
    };
    const backends::Nvfp4Capabilities nvfp4{false, false, false, false, false};
    return {
        caps,
        d.chip_name,
        d.gpu_cores > 0 ? d.gpu_cores : 0,
        d.gpu_cores > 0 ? d.gpu_cores : 0,
        limits.graph_threads,
        d.threadgroup_memory_bytes,
        false,
        max_tier,
        nvfp4,
    };
}

constexpr backends::ProviderContract to_provider_contract(const DeviceSnapshot& d) noexcept {
    const auto profile = snapshot_profile(d);
    const bool ready = d.gpu_cores > 0 && d.phys_bytes > 0 && d.working_set_bytes > 0;
    const bool hybrid_ok = ready && d.supports_ssd_streaming;
    const auto quality = !ready ? execution::Quality::unchecked
                       : (d.supports_bfloat16 ? execution::Quality::bitwise
                                              : execution::Quality::bounded_drift);
    const std::array<backends::OperationSupport, backends::kOperationCount> ops{{
        {backends::OperationKind::moe,        ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::projection, ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::recurrence, ready, backends::OptimizationTier::portable, quality, hybrid_ok},
        {backends::OperationKind::attention,  ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::lm_head,    ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::norms_rope, ready, backends::OptimizationTier::portable, quality, hybrid_ok},
    }};
    return {backends::BackendKind::metal, profile, ops};
}

} // namespace strata::metal_provider

#pragma pop_macro("DeviceCapabilities")
