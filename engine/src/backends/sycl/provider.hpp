#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

#include "strata/backends/provider.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::sycl_provider {

enum class DeviceFamily : std::uint8_t {
    unsupported = 0,
    alchemist   = 1, // Arc A-series (acm / dg2): SG8 XMX
    battlemage  = 2, // Arc B-series (bmg-g21 / bmg-g31): SG16 XMX + Xe2 ESIMD int8 DPAS
    igpu_xe2    = 3, // Lunar Lake / Xe2 integrated (lnl): unified memory, SG16 + Xe2 ESIMD
    igpu_legacy = 4, // Earlier Intel integrated GPUs: unified memory, conservative chunking
    xe_hpc      = 5, // Data center Xe-HPC (pvc): discrete, no Xe2 ESIMD
};

constexpr std::string_view device_family_name(DeviceFamily family) noexcept {
    switch (family) {
    case DeviceFamily::unsupported: return "unsupported";
    case DeviceFamily::alchemist:   return "alchemist";
    case DeviceFamily::battlemage:  return "battlemage";
    case DeviceFamily::igpu_xe2:    return "igpu_xe2";
    case DeviceFamily::igpu_legacy: return "igpu_legacy";
    case DeviceFamily::xe_hpc:      return "xe_hpc";
    }
    return "unknown";
}

enum class ConvergenceKind : std::uint8_t {
    hand_merged_host = 0, // Listed in engine/sycl/tools/merge_upstream.py HAND set
    forked_host      = 1, // Forked host/orchestration file slated to converge on shared core
    dpct_migrated    = 2, // SYCL port of CUDA .cu translation unit
    sycl_only_kernel = 3, // Native SYCL/ESIMD/XMX kernel kept under BackendProvider
};

struct ConvergenceEntry {
    std::string_view sycl_path{};
    std::string_view upstream_path{};
    ConvergenceKind kind = ConvergenceKind::forked_host;
};

// Explicit convergence manifest referencing real existing paths under engine/sycl/src/.
inline constexpr std::array<ConvergenceEntry, 15> kConvergenceManifest{{
    {"engine/sycl/src/core/verify.cpp",             "engine/src/core/verify.cpp",      ConvergenceKind::hand_merged_host},
    {"engine/sycl/src/core/mtp.cpp",                "engine/src/core/mtp.cpp",         ConvergenceKind::hand_merged_host},
    {"engine/sycl/src/ngram/ple_reader.cpp",        "engine/src/ngram/ple_reader.cpp", ConvergenceKind::hand_merged_host},
    {"engine/sycl/src/core/layer.cpp",              "engine/src/core/layer.cpp",       ConvergenceKind::forked_host},
    {"engine/sycl/src/prefill/prefill.cpp",         "engine/src/prefill/prefill.cpp",  ConvergenceKind::forked_host},
    {"engine/sycl/src/program/generate.cpp",        "engine/src/program/generate.cpp", ConvergenceKind::forked_host},
    {"engine/sycl/src/core/session.cpp",            "engine/src/core/session.cpp",     ConvergenceKind::forked_host},
    {"engine/sycl/src/core/expert_cache.cpp",       "engine/src/core/expert_cache.cpp",ConvergenceKind::forked_host},
    {"engine/sycl/src/core/native_head.cpp",        "engine/src/core/native_head.cpp", ConvergenceKind::forked_host},
    {"engine/sycl/src/core/native_dense.cpp",       "engine/src/core/native_dense.cpp",ConvergenceKind::forked_host},
    {"engine/sycl/src/prefill/gemm.dp.cpp",         "engine/src/prefill/gemm.cu",      ConvergenceKind::dpct_migrated},
    {"engine/sycl/src/prefill/kernels.dp.cpp",      "engine/src/prefill/kernels.cu",   ConvergenceKind::dpct_migrated},
    {"engine/sycl/src/prefill/esimd_moe.dp.cpp",    "",                                ConvergenceKind::sycl_only_kernel},
    {"engine/sycl/src/prefill/xmx_moe.dp.cpp",      "",                                ConvergenceKind::sycl_only_kernel},
    {"engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp","",                               ConvergenceKind::sycl_only_kernel},
}};

constexpr std::size_t count_convergence(ConvergenceKind kind) noexcept {
    std::size_t count = 0;
    for (const auto& entry : kConvergenceManifest) {
        if (entry.kind == kind) ++count;
    }
    return count;
}

namespace detail {

constexpr bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

} // namespace detail

constexpr DeviceFamily classify_family(std::string_view aot_target, bool integrated) noexcept {
    if (detail::starts_with(aot_target, "bmg")) return DeviceFamily::battlemage;
    if (detail::starts_with(aot_target, "lnl")) return DeviceFamily::igpu_xe2;
    if (detail::starts_with(aot_target, "acm") || detail::starts_with(aot_target, "dg2")) {
        return DeviceFamily::alchemist;
    }
    if (detail::starts_with(aot_target, "pvc")) return DeviceFamily::xe_hpc;
    if (detail::starts_with(aot_target, "mtl") || detail::starts_with(aot_target, "arl")) {
        return DeviceFamily::igpu_legacy;
    }
    if (aot_target.empty()) return DeviceFamily::unsupported;
    return integrated ? DeviceFamily::igpu_legacy : DeviceFamily::unsupported;
}

// Pure host snapshot captured once by the startup adapter. Zero SYCL/DPCT headers or env reads.
struct DeviceSnapshot {
    std::string_view target_name{}; // e.g. "bmg-g31", "bmg-g21", "acm-g10", "lnl-m"
    int xe_cores = 0;
    int subgroup_size = 16;         // 8 on Alchemist, 16 on Xe2
    std::uint64_t memory_bytes = 0;
    bool integrated = false;
    std::size_t slm_bytes = 65536;
    int max_work_group_size = 1024;
    bool ze_loader_available = false;
};

struct DispatchPolicy {
    DeviceFamily family = DeviceFamily::unsupported;
    bool xmx_sg8_only = false;
    bool xmx_sg16_xe2 = false;
    bool esimd_i8_eligible = false;
    bool tla_bmg_eligible = false;
    bool igpu_conservative_chunks = false;
    int max_prompt_chunk = 0;
    std::uint64_t cache_reserve_bytes = 0;
    int default_window_max_t = 8; // Matches STRATA_WINDOW_MAX_T default in engine/sycl/CMakeLists.txt
};

constexpr DispatchPolicy resolve_policy(const DeviceSnapshot& d) noexcept {
    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    const auto fam = classify_family(d.target_name, d.integrated);
    const bool is_bmg = fam == DeviceFamily::battlemage;
    const bool is_xe2 = is_bmg || fam == DeviceFamily::igpu_xe2;
    const bool is_igpu = d.integrated || fam == DeviceFamily::igpu_xe2 || fam == DeviceFamily::igpu_legacy;
    const bool is_bmg_g21_g31 = d.target_name == "bmg-g21" || d.target_name == "bmg-g31";
    const int chunk = fam == DeviceFamily::unsupported ? 0 : (is_igpu ? 512 : 2048);
    const std::uint64_t reserve = fam == DeviceFamily::unsupported ? 0 : (is_igpu ? 4 * kGiB : 1 * kGiB);
    return {
        fam,
        fam == DeviceFamily::alchemist,
        is_xe2,
        is_xe2,
        is_bmg && is_bmg_g21_g31 && d.ze_loader_available,
        is_igpu,
        chunk,
        reserve,
        8,
    };
}

constexpr backends::BackendProfile snapshot_profile(const DeviceSnapshot& d) noexcept {
    const auto policy = resolve_policy(d);
    const bool ready = policy.family != DeviceFamily::unsupported && d.xe_cores > 0 && d.memory_bytes > 0;
    const auto max_tier = (!ready || policy.family == DeviceFamily::igpu_legacy)
        ? backends::OptimizationTier::portable
        : (policy.tla_bmg_eligible || policy.esimd_i8_eligible)
            ? backends::OptimizationTier::device
            : backends::OptimizationTier::family;
    const execution::DeviceLimits limits{
        d.xe_cores > 0 ? d.xe_cores : 0,
        0,
        d.slm_bytes,
        d.slm_bytes,
        0,
        d.memory_bytes,
        d.max_work_group_size > 0 ? d.max_work_group_size : 0,
    };
    const execution::DeviceCapabilities caps{
        backends::BackendKind::sycl,
        d.xe_cores > 0 ? d.xe_cores : 0,
        limits,
        d.integrated || policy.family == DeviceFamily::igpu_xe2 || policy.family == DeviceFamily::igpu_legacy,
    };
    const bool nvfp4_ok = ready && (policy.family == DeviceFamily::battlemage ||
                                    policy.family == DeviceFamily::igpu_xe2 ||
                                    policy.family == DeviceFamily::alchemist);
    const backends::Nvfp4Capabilities nvfp4{nvfp4_ok, false, false, nvfp4_ok, false};
    return {
        caps,
        d.target_name,
        d.xe_cores > 0 ? d.xe_cores : 0,
        d.xe_cores > 0 ? d.xe_cores : 0,
        limits.graph_threads,
        d.slm_bytes,
        false,
        max_tier,
        nvfp4,
    };
}

constexpr backends::ProviderContract to_provider_contract(const DeviceSnapshot& d) noexcept {
    const auto profile = snapshot_profile(d);
    const auto policy = resolve_policy(d);
    const bool ready = policy.family != DeviceFamily::unsupported && d.xe_cores > 0 && d.memory_bytes > 0;
    const bool hybrid_ok = ready && !policy.igpu_conservative_chunks;
    const auto fam_cap = profile.max_tier == backends::OptimizationTier::portable
                             ? backends::OptimizationTier::portable
                             : backends::OptimizationTier::family;
    const auto esimd_tier = policy.esimd_i8_eligible ? profile.max_tier : fam_cap;
    const auto quality = ready ? execution::Quality::bitwise : execution::Quality::unchecked;
    const std::array<backends::OperationSupport, backends::kOperationCount> ops{{
        {backends::OperationKind::moe,        ready, profile.max_tier, quality, hybrid_ok},
        {backends::OperationKind::projection, ready, esimd_tier,       quality, hybrid_ok},
        {backends::OperationKind::recurrence, ready, backends::OptimizationTier::portable, quality, hybrid_ok},
        {backends::OperationKind::attention,  ready, fam_cap,          quality, hybrid_ok},
        {backends::OperationKind::lm_head,    ready, esimd_tier,       quality, hybrid_ok},
        {backends::OperationKind::norms_rope, ready, backends::OptimizationTier::portable, quality, hybrid_ok},
    }};
    return {backends::BackendKind::sycl, profile, ops};
}

} // namespace strata::sycl_provider

#pragma pop_macro("DeviceCapabilities")
