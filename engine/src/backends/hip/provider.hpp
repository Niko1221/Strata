#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

#include "strata/backends/provider.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::hip_provider {

enum class ArchFamily : std::uint8_t {
    unsupported = 0,
    rdna1       = 1, // gfx101x (RX 5000 series)
    rdna2       = 2, // gfx103x (RX 6000 series)
    rdna3       = 3, // gfx110x (RX 7000 series / W7900)
    rdna3_5     = 4, // gfx115x (Strix Halo / Ryzen AI Max)
    rdna4       = 5, // gfx120x (R9700 / RX 9070 / RX 9060)
    cdna        = 6, // gfx908, gfx90a, gfx942, gfx950
    gfx906      = 7, // Vega 20 wave64 compat path
};

constexpr std::string_view arch_family_name(ArchFamily family) noexcept {
    switch (family) {
    case ArchFamily::unsupported: return "unsupported";
    case ArchFamily::rdna1:       return "rdna1";
    case ArchFamily::rdna2:       return "rdna2";
    case ArchFamily::rdna3:       return "rdna3";
    case ArchFamily::rdna3_5:     return "rdna3.5";
    case ArchFamily::rdna4:       return "rdna4";
    case ArchFamily::cdna:        return "cdna";
    case ArchFamily::gfx906:      return "gfx906";
    }
    return "unknown";
}

// Pure host snapshot captured once by the startup adapter. No HIP headers or env reads.
struct DeviceSnapshot {
    std::string_view gcn_arch{};
    std::string_view name{};
    int processors = 0;           // CUs on Linux ROCm, or WGPs on Windows runtimes
    int warp_size = 32;           // 32 on RDNA, 64 on CDNA / gfx906
    std::uint64_t memory_bytes = 0;
    bool integrated = false;
    bool linux_host = true;
    std::uint16_t pci_device_id = 0;
    int hip_runtime_major = 6;    // ROCm/HIP major version for VMM eligibility
    int reported_code = 0;        // Numeric gfx code (e.g. 1100 for gfx1100, 906 for gfx906)
    std::size_t shared_per_block = 65536;
};

struct RoutingPolicy {
    ArchFamily family = ArchFamily::unsupported;
    bool wmma = false;
    bool wave64_compat = false;
    bool rdna23_default = false;        // STRATA_RDNA23 is opt-in (OFF by default)
    bool rdna23_eligible = false;       // Matches rdna23_opt.hpp hardware guards
    bool r9700_q4_eligible = false;     // Matches r9700_q4.hpp card guard
    bool xtx_q4_eligible = false;       // Matches xtx_q4.hpp card guard
    bool vmm_default_on = false;        // Matches vmm.hpp hip_vmm_enabled_for_arch defaults
    bool community_simt2_default = false; // gfx103x default in amd_community.hpp
};

namespace detail {

constexpr std::string_view strip_arch_features(std::string_view gcn) noexcept {
    const auto colon = gcn.find(':');
    return colon == std::string_view::npos ? gcn : gcn.substr(0, colon);
}

constexpr bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

constexpr bool contains(std::string_view s, std::string_view needle) noexcept {
    return s.find(needle) != std::string_view::npos;
}

constexpr bool arch_is(std::string_view gcn, std::string_view target) noexcept {
    return strip_arch_features(gcn) == target;
}

constexpr bool is_gfx1201_r9700(std::string_view gcn) noexcept {
    if (!starts_with(gcn, "gfx1201")) return false;
    if (gcn.size() == 7) return true;
    const char c = gcn[7];
    return c == ':' || c == '-';
}

constexpr bool generic_radeon_name(std::string_view name) noexcept {
    return name.empty() || name == "AMD Radeon" || name == "AMD Radeon Graphics";
}

} // namespace detail

constexpr ArchFamily classify_family(std::string_view gcn_arch) noexcept {
    const auto a = detail::strip_arch_features(gcn_arch);
    if (a == "gfx906") return ArchFamily::gfx906;
    if (a == "gfx908" || a == "gfx90a" || a == "gfx942" || a == "gfx950") return ArchFamily::cdna;
    if (detail::starts_with(a, "gfx101")) return ArchFamily::rdna1;
    if (detail::starts_with(a, "gfx103")) return ArchFamily::rdna2;
    if (detail::starts_with(a, "gfx110")) return ArchFamily::rdna3;
    if (a == "gfx1150" || a == "gfx1151") return ArchFamily::rdna3_5;
    if (detail::starts_with(a, "gfx120")) return ArchFamily::rdna4;
    return ArchFamily::unsupported;
}

constexpr bool is_gfx11_wmma(std::string_view gcn_arch) noexcept {
    return detail::arch_is(gcn_arch, "gfx1100") || detail::arch_is(gcn_arch, "gfx1101") ||
           detail::arch_is(gcn_arch, "gfx1102") || detail::arch_is(gcn_arch, "gfx1103") ||
           detail::arch_is(gcn_arch, "gfx1150") || detail::arch_is(gcn_arch, "gfx1151");
}

constexpr bool is_gfx12_wmma(std::string_view gcn_arch) noexcept {
    return detail::arch_is(gcn_arch, "gfx1200") || detail::arch_is(gcn_arch, "gfx1201");
}

// Mirrors strata::core::rdna23_match_props without reading env vars or HIP headers.
constexpr bool rdna23_eligible(const DeviceSnapshot& d) noexcept {
    if (d.integrated || d.warp_size != 32) return false;
    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    const auto a = detail::strip_arch_features(d.gcn_arch);
    const bool generic = detail::generic_radeon_name(d.name);

    if (a == "gfx1100" && (d.processors == 42 || d.processors == 84) &&
        d.memory_bytes >= 18 * kGiB && d.memory_bytes <= 22 * kGiB) {
        const bool name_ok = detail::contains(d.name, "7900 XT") && !detail::contains(d.name, "7900 XTX");
        return name_ok || (generic && d.pci_device_id == 0x744cu);
    }
    if (a == "gfx1031" && (d.processors == 20 || d.processors == 40) &&
        d.memory_bytes >= 10 * kGiB && d.memory_bytes <= 14 * kGiB) {
        const bool name_ok = detail::contains(d.name, "6700 XT") || detail::contains(d.name, "6750 XT");
        return name_ok || (generic && d.pci_device_id == 0x73dfu);
    }
    if (a == "gfx1031" && (d.processors == 18 || d.processors == 36) &&
        d.memory_bytes >= 9 * kGiB && d.memory_bytes <= 11 * kGiB) {
        const bool name_ok = detail::contains(d.name, "RX 6700") && !detail::contains(d.name, "6700 XT");
        return name_ok || (generic && d.pci_device_id == 0x73dfu);
    }
    if (a == "gfx1030" && (d.processors == 36 || d.processors == 72) &&
        d.memory_bytes >= 14 * kGiB && d.memory_bytes <= 18 * kGiB) {
        const bool name_ok = detail::contains(d.name, "6800 XT");
        return name_ok || (generic && d.pci_device_id == 0x73bfu);
    }
    return false;
}

// Mirrors strata::core::r9700_card_props_ok (gfx1201, discrete, >=30 GiB, 64 CUs / 32 WGPs).
constexpr bool r9700_q4_eligible(const DeviceSnapshot& d) noexcept {
    constexpr std::uint64_t kMinVram = std::uint64_t{30} << 30;
    return detail::is_gfx1201_r9700(d.gcn_arch) && !d.integrated &&
           d.memory_bytes >= kMinVram && (d.processors == 64 || d.processors == 32);
}

// Mirrors strata::core::xtx_q4_props_match (gfx1100, discrete, wave32, 96 CUs / 48 WGPs, 22-26 GiB).
constexpr bool xtx_q4_eligible(const DeviceSnapshot& d) noexcept {
    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    return detail::arch_is(d.gcn_arch, "gfx1100") && !d.integrated && d.warp_size == 32 &&
           (d.processors == 96 || d.processors == 48) &&
           d.memory_bytes >= 22 * kGiB && d.memory_bytes <= 26 * kGiB;
}

// Mirrors strata::core::hip_vmm_enabled_for_arch defaults (unset STRATA_HIP_VMM).
// Disabled by default on gfx906, ROCm < 6, Windows, and Linux gfx103x (UTCL2 fault guard).
constexpr bool vmm_default_on(const DeviceSnapshot& d) noexcept {
    const auto fam = classify_family(d.gcn_arch);
    if (fam == ArchFamily::unsupported || fam == ArchFamily::gfx906) return false;
    if (d.hip_runtime_major < 6 || !d.linux_host) return false;
    if (fam == ArchFamily::rdna2) return false;
    return true;
}

constexpr RoutingPolicy resolve_routing(const DeviceSnapshot& d) noexcept {
    const auto fam = classify_family(d.gcn_arch);
    return {
        fam,
        is_gfx11_wmma(d.gcn_arch) || is_gfx12_wmma(d.gcn_arch),
        fam == ArchFamily::gfx906 || fam == ArchFamily::cdna,
        false, // STRATA_RDNA23 stays opt-in (OFF by default)
        rdna23_eligible(d),
        r9700_q4_eligible(d),
        xtx_q4_eligible(d),
        vmm_default_on(d),
        fam == ArchFamily::rdna2,
    };
}

constexpr backends::BackendProfile snapshot_profile(const DeviceSnapshot& d) noexcept {
    const auto routing = resolve_routing(d);
    const bool ready = routing.family != ArchFamily::unsupported && d.processors > 0 && d.memory_bytes > 0;
    const bool compat_only = !ready || routing.family == ArchFamily::rdna1 || routing.family == ArchFamily::gfx906;
    const auto max_tier = compat_only ? backends::OptimizationTier::portable :
        (routing.r9700_q4_eligible || routing.xtx_q4_eligible || routing.rdna23_eligible)
            ? backends::OptimizationTier::device
            : backends::OptimizationTier::family;
    const execution::DeviceLimits limits{
        d.processors > 0 ? d.processors : 0,
        0,
        d.shared_per_block,
        d.shared_per_block,
        0,
        d.memory_bytes,
        d.warp_size > 0 ? 1024 : 0,
    };
    const execution::DeviceCapabilities caps{
        backends::BackendKind::hip,
        d.reported_code,
        limits,
        d.integrated,
    };
    const bool nvfp4_decode = ready && !compat_only;
    const backends::Nvfp4Capabilities nvfp4{nvfp4_decode, is_gfx11_wmma(d.gcn_arch), false, false, false};
    return {
        caps,
        d.gcn_arch,
        d.reported_code,
        d.reported_code,
        limits.graph_threads,
        d.shared_per_block,
        false,
        max_tier,
        nvfp4,
    };
}

constexpr backends::ProviderContract to_provider_contract(const DeviceSnapshot& d) noexcept {
    const auto profile = snapshot_profile(d);
    const auto routing = resolve_routing(d);
    const bool ready = routing.family != ArchFamily::unsupported && d.processors > 0 && d.memory_bytes > 0;
    const bool hybrid_ok = ready && !d.integrated;
    const auto fam_cap = profile.max_tier == backends::OptimizationTier::portable
                             ? backends::OptimizationTier::portable
                             : backends::OptimizationTier::family;
    const bool card_device = routing.r9700_q4_eligible || routing.xtx_q4_eligible || routing.rdna23_eligible;
    const auto proj_tier = card_device
                               ? backends::OptimizationTier::device
                               : ((routing.wmma || routing.family == ArchFamily::cdna)
                                      ? fam_cap
                                      : backends::OptimizationTier::portable);
    const auto attn_tier = (routing.r9700_q4_eligible || routing.xtx_q4_eligible)
                               ? backends::OptimizationTier::device
                               : fam_cap;
    const auto quality = ready ? execution::Quality::bitwise : execution::Quality::unchecked;
    const std::array<backends::OperationSupport, backends::kOperationCount> ops{{
        {backends::OperationKind::moe,        ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::projection, ready, proj_tier,        quality, hybrid_ok},
        {backends::OperationKind::recurrence, ready, fam_cap,          quality, hybrid_ok},
        {backends::OperationKind::attention,  ready, attn_tier,        quality, hybrid_ok},
        {backends::OperationKind::lm_head,    ready, fam_cap,          quality, hybrid_ok},
        {backends::OperationKind::norms_rope, ready, backends::OptimizationTier::portable, quality, hybrid_ok},
    }};
    return {backends::BackendKind::hip, profile, ops};
}

} // namespace strata::hip_provider

#pragma pop_macro("DeviceCapabilities")
