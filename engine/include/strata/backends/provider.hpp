#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

#include "strata/execution/capabilities.hpp"
#include "strata/execution/numerical_contract.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::backends {

// Align directly with execution::Backend so backend identity has one source of truth.
using BackendKind = execution::Backend;

constexpr std::string_view backend_kind_name(BackendKind kind) noexcept {
    switch (kind) {
    case BackendKind::cuda:  return "cuda";
    case BackendKind::hip:   return "hip";
    case BackendKind::metal: return "metal";
    case BackendKind::sycl:  return "sycl";
    case BackendKind::cpu:   return "cpu";
    }
    return "unknown";
}

// Tuning scope independent of emitted instruction set or runtime policy flags.
enum class OptimizationTier : std::uint8_t {
    portable = 0,
    family   = 1,
    device   = 2,
};

constexpr std::string_view optimization_tier_name(OptimizationTier tier) noexcept {
    switch (tier) {
    case OptimizationTier::portable: return "portable";
    case OptimizationTier::family:   return "family";
    case OptimizationTier::device:   return "device";
    }
    return "unknown";
}

// Fixed set of operation families behind BackendProvider.
enum class OperationKind : std::uint8_t {
    moe        = 0,
    projection = 1,
    recurrence = 2,
    attention  = 3,
    lm_head    = 4,
    norms_rope = 5,
};

inline constexpr std::size_t kOperationCount = 6;

// Bitmask of required operation families for a given model architecture.
using OperationMask = std::uint8_t;

constexpr OperationMask operation_bit(OperationKind op) noexcept {
    return static_cast<OperationMask>(std::uint8_t{1u} << static_cast<std::uint8_t>(op));
}

inline constexpr OperationMask kAllOperationMask = static_cast<OperationMask>(
    operation_bit(OperationKind::moe) |
    operation_bit(OperationKind::projection) |
    operation_bit(OperationKind::recurrence) |
    operation_bit(OperationKind::attention) |
    operation_bit(OperationKind::lm_head) |
    operation_bit(OperationKind::norms_rope));

constexpr std::array<OperationKind, kOperationCount> kAllOperations{{
    OperationKind::moe,
    OperationKind::projection,
    OperationKind::recurrence,
    OperationKind::attention,
    OperationKind::lm_head,
    OperationKind::norms_rope,
}};

constexpr std::string_view operation_kind_name(OperationKind op) noexcept {
    switch (op) {
    case OperationKind::moe:        return "moe";
    case OperationKind::projection: return "projection";
    case OperationKind::recurrence: return "recurrence";
    case OperationKind::attention:  return "attention";
    case OperationKind::lm_head:    return "lm_head";
    case OperationKind::norms_rope: return "norms_rope";
    }
    return "unknown";
}

// Pure capability record for one operation family. Values are populated by a
// concrete backend provider without touching environment variables or runtimes.
struct OperationSupport {
    OperationKind kind = OperationKind::moe;
    bool supported = false;
    OptimizationTier max_tier = OptimizationTier::portable;
    execution::Quality max_quality = execution::Quality::unchecked;
    bool supports_hybrid = false;

    constexpr bool accepts(OptimizationTier tier,
                           execution::Quality quality,
                           bool all_resident) const noexcept {
        if (!supported) return false;
        if (static_cast<std::uint8_t>(tier) > static_cast<std::uint8_t>(max_tier)) return false;
        if (!all_resident && !supports_hybrid) return false;
        if (quality == execution::Quality::bitwise) {
            return max_quality == execution::Quality::bitwise;
        }
        if (quality == execution::Quality::bounded_drift) {
            return max_quality == execution::Quality::bounded_drift ||
                   max_quality == execution::Quality::bitwise;
        }
        return true;
    }
};

// Backend-neutral NVFP4 capability record (GGUF Type::NVFP4 = 40).
struct Nvfp4Capabilities {
    bool routed_decode_w4a8 = false;
    bool routed_prefill_w4a8 = false;
    bool routed_prefill_w4a4_tc = false; // sm_120/sm_121 non-emulated mxf4nvf4 only (not sm_100)
    bool dense_decode = false;
    bool dense_prefill_w4a4_tc = false;
};

// Backend-neutral device and policy snapshot.
struct BackendProfile {
    execution::DeviceCapabilities device;
    std::string_view arch_name{};
    int hardware_code = 0;
    int policy_code = 0;
    int graph_threads = 0;
    std::size_t shared_per_block = 0;
    bool emulated = false;
    OptimizationTier max_tier = OptimizationTier::portable;
    Nvfp4Capabilities nvfp4{};

    constexpr BackendKind backend() const noexcept { return device.backend; }
    constexpr bool unified_memory() const noexcept { return device.unified_memory; }

    constexpr bool valid() const noexcept {
        const auto& lim = device.limits();
        if (hardware_code < 0 || policy_code < 0 || graph_threads < 0) return false;
        if (emulated && max_tier != OptimizationTier::portable) return false;
        if (lim.processors < 0 || lim.warps_per_processor < 0 || lim.graph_threads < 0) return false;
        return true;
    }
};

// Value-typed contract describing a backend provider's capabilities.
// No virtual dispatch, no heap allocation, no backend runtime headers.
struct ProviderContract {
    BackendKind backend = BackendKind::cpu;
    BackendProfile profile{
        execution::DeviceCapabilities{BackendKind::cpu, 0, {}, true},
        {}, 0, 0, 0, 0, false, OptimizationTier::portable
    };
    std::array<OperationSupport, kOperationCount> operations{{
        {OperationKind::moe, false, OptimizationTier::portable, execution::Quality::unchecked, false},
        {OperationKind::projection, false, OptimizationTier::portable, execution::Quality::unchecked, false},
        {OperationKind::recurrence, false, OptimizationTier::portable, execution::Quality::unchecked, false},
        {OperationKind::attention, false, OptimizationTier::portable, execution::Quality::unchecked, false},
        {OperationKind::lm_head, false, OptimizationTier::portable, execution::Quality::unchecked, false},
        {OperationKind::norms_rope, false, OptimizationTier::portable, execution::Quality::unchecked, false},
    }};

    constexpr const OperationSupport& support_for(OperationKind op) const noexcept {
        return operations[static_cast<std::size_t>(op)];
    }

    constexpr bool supports(OperationKind op) const noexcept {
        return support_for(op).supported;
    }

    constexpr bool supports(OperationKind op,
                            OptimizationTier tier,
                            execution::Quality quality,
                            bool all_resident) const noexcept {
        if (tier > profile.max_tier) return false;
        return support_for(op).accepts(tier, quality, all_resident);
    }

    constexpr bool supports_mask(OperationMask required_ops,
                                 OptimizationTier tier,
                                 execution::Quality quality,
                                 bool all_resident) const noexcept {
        if (!consistent() || required_ops == 0 || (required_ops & ~kAllOperationMask) != 0) return false;
        for (const auto op : kAllOperations) {
            if ((required_ops & operation_bit(op)) != 0 &&
                !supports(op, tier, quality, all_resident)) {
                return false;
            }
        }
        return true;
    }

    constexpr bool supports_nvfp4_routed_decode() const noexcept {
        return consistent() && supports(OperationKind::moe) && profile.nvfp4.routed_decode_w4a8;
    }

    constexpr bool supports_nvfp4_prefill_w4a8() const noexcept {
        return consistent() && supports(OperationKind::moe) && profile.nvfp4.routed_prefill_w4a8;
    }

    constexpr bool supports_nvfp4_prefill_w4a4() const noexcept {
        return consistent() && supports(OperationKind::moe) &&
               profile.nvfp4.routed_prefill_w4a4_tc && !profile.emulated;
    }

    constexpr std::size_t supported_count() const noexcept {
        std::size_t count = 0;
        for (const auto& entry : operations) {
            if (entry.supported) ++count;
        }
        return count;
    }

    constexpr bool consistent() const noexcept {
        if (profile.backend() != backend || !profile.valid()) return false;
        for (std::size_t i = 0; i < kOperationCount; ++i) {
            const auto& entry = operations[i];
            if (static_cast<std::size_t>(entry.kind) != i) return false;
            if (entry.supported &&
                static_cast<std::uint8_t>(entry.max_tier) > static_cast<std::uint8_t>(profile.max_tier)) {
                return false;
            }
        }
        return true;
    }
};

constexpr std::array<OperationSupport, kOperationCount> make_operations(
    bool moe,
    bool projection,
    bool recurrence,
    bool attention,
    bool lm_head,
    bool norms_rope,
    OptimizationTier max_tier,
    execution::Quality max_quality,
    bool supports_hybrid) noexcept {
    return {{
        {OperationKind::moe, moe, max_tier, max_quality, supports_hybrid},
        {OperationKind::projection, projection, max_tier, max_quality, supports_hybrid},
        {OperationKind::recurrence, recurrence, max_tier, max_quality, supports_hybrid},
        {OperationKind::attention, attention, max_tier, max_quality, supports_hybrid},
        {OperationKind::lm_head, lm_head, max_tier, max_quality, supports_hybrid},
        {OperationKind::norms_rope, norms_rope, max_tier, max_quality, supports_hybrid},
    }};
}

} // namespace strata::backends

#pragma pop_macro("DeviceCapabilities")
