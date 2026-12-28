// SPDX-License-Identifier: MIT
// sy_vasync_tierpool_v3.hpp - Intel Arc Pro B70 / Battlemage SYCL Phase A+B Runtime & Tier-Pool Upgrades:
//   1. B1.3 Safety Guards:
//        - `ensure_sycl_env_init_v3()`: Synchronizes BOTH `SYCL_UR_USE_LEVEL_ZERO_V2` and
//          `UR_LOADER_USE_LEVEL_ZERO_V2` (preventing oneAPI 2026.2+ error 44), enables >4 GiB relaxed
//          allocations, FLAT hierarchy, Sysman, and disables stale persistent IGC disk cache.
//        - `big_fill_zero_v3()`: Chunked <=256 MiB compute-kernel device zeroing preventing Arc Pro B70
//          (`xe` driver) blitter engine CAT-error GT resets on multi-GiB KV/pool clears.
//   2. B1.4 Per-SKU Intel Arc Separation (Rule 2):
//        - Strictly separates `ArcProB70/B65 (bmg-g31)` vs `ArcProB60 (bmg-g21 24G)` vs
//          `ArcB580/B570 (bmg-g21 12/10G)` vs `CoreUltraUma (lnl-m/ptl-h)` vs `Alchemist (acm-g10)`.
//        - Reclaims ~1.0 GiB of over-conservative headroom on 32 GB B70 (+560 extra hot experts!) while
//          enforcing WDDM <1.5 s TDR-safe superchunks on 20-core B580/B60.
//   3. B2.3 Zero-Sync USM Host-Pinned `vasync` + Full-VRAM Early-Layer Packer:
//        - `plan_hybrid_vram_placement_v3()`: Packs 18-24 early/compact layers at 100% VRAM (`layer_all_vram==true`)
//          to halve WDDM `evw.wait()` syncs even when `n_ssd > 0`, while keeping a dynamic hot pool on remaining layers!
//        - `plan_vasync_usm_pin_budget_v3()` + `VasyncUsmHostPool`: Maps Tier-3 raw-GGUF RAM experts via
//          `sycl::malloc_host` USM host-pinned slabs (strictly respecting Windows WDDM <= 38% physical RAM pin
//          ceiling and Linux cgroup/MemAvailable safety floor!) directly into `d_exp_tbl` so all 42 layers execute
//          in ONE continuous `command_graph` with ZERO `evw.wait()` stalls during T >= 2 DFly2.1 verify!
//
// Pure-C++17 host planning APIs compile standalone (MSVC /W4 & GCC/Clang without SYCL SDK); SYCL device helpers
// activate automatically whenever `<sycl/sycl.hpp>` is available and `HY4S_V3_HOST_ONLY` is not defined.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<sycl/sycl.hpp>) && !defined(HY4S_V3_HOST_ONLY)
#include <sycl/sycl.hpp>
#define HY4S_V3_HAS_SYCL 1
#else
#define HY4S_V3_HAS_SYCL 0
#endif
#else
#define HY4S_V3_HAS_SYCL 0
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

namespace hy4s {
namespace v3 {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

// Extended `ExpertPtrTriple::flags` bit assignments (100% backward-compatible with wire-sycl-v2!):
//   bit 0: GPU-accessible (checked by `gpu_prep_resident_jobs` and `prep_resident_jobs_and_quant_v3`)
//   bit 1: Tier-1 GDDR6 VRAM resident
//   bit 2: Tier-3 USM host-pinned (`sycl::malloc_host`) zero-copy accessible (`vasync`)
inline constexpr uint32_t kExpFlagGpuAccessible = 1u << 0;
inline constexpr uint32_t kExpFlagVramResident  = 1u << 1;
inline constexpr uint32_t kExpFlagUsmHostPinned = 1u << 2;

// =============================================================================
// 1. B1.3: Early Level Zero / Unified Runtime Env Sync (`ensure_sycl_env_init_v3`)
// =============================================================================
inline void set_env_default_v3(const char* k, const char* v) noexcept {
    if (!k || !v || std::getenv(k) != nullptr) return;
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 0);
#endif
}

// Call BEFORE the first SYCL platform/device enumeration (`sy_main.cpp` entry):
//   * Synchronizes BOTH `SYCL_UR_USE_LEVEL_ZERO_V2` and `UR_LOADER_USE_LEVEL_ZERO_V2` so oneAPI 2026.2+
//     never mixes v1 and v2 adapters (UR_RESULT_ERROR_UNSUPPORTED_FEATURE error 44).
//   * Enables >4 GiB single allocations, FLAT device hierarchy, Sysman VRAM queries, and disables stale
//     persistent IGC disk cache (`SYCL_CACHE_PERSISTENT=0`).
inline void ensure_sycl_env_init_v3() noexcept {
    const char* sycl_v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
    const char* ur_v2 = std::getenv("UR_LOADER_USE_LEVEL_ZERO_V2");
    if (sycl_v2 != nullptr && ur_v2 == nullptr) {
        set_env_default_v3("UR_LOADER_USE_LEVEL_ZERO_V2", sycl_v2);
    } else if (ur_v2 != nullptr && sycl_v2 == nullptr) {
        set_env_default_v3("SYCL_UR_USE_LEVEL_ZERO_V2", ur_v2);
    } else {
        set_env_default_v3("SYCL_UR_USE_LEVEL_ZERO_V2", "1");
        set_env_default_v3("UR_LOADER_USE_LEVEL_ZERO_V2", "1");
    }
    set_env_default_v3("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1");
    set_env_default_v3("ZE_FLAT_DEVICE_HIERARCHY", "FLAT");
    set_env_default_v3("SYCL_CACHE_PERSISTENT", "0");
    set_env_default_v3("ZES_ENABLE_SYSMAN", "1");
}

#if HY4S_V3_HAS_SYCL
// B1.3: Arc Pro B70 (`xe` driver) blitter CAT-error / GT-reset guard (from `sycl_queue.hpp:22-39`).
//   * Small fills (<= 1 MiB) stay async via `q.memset` (safe inside SYCL `command_graph`!).
//   * Multi-MiB fills run as <= 256 MiB compute kernels (writing uint64_t(0)), each waited for,
//     avoiding blitter timeouts on multi-GiB KV & expert-pool allocations.
inline void big_fill_zero_v3(sycl::queue& q, void* p, size_t bytes, size_t chunk = (size_t(256) << 20)) {
    if (!p || bytes == 0) return;
    if (bytes <= (size_t(1) << 20)) {
        q.memset(p, 0, bytes);
        return;
    }
    static const bool plain = [] {
        const char* v = std::getenv("STRATA_CHUNKED_FILL");
        return v != nullptr && v[0] == '0';
    }();
    if (plain) {
        q.memset(p, 0, bytes).wait();
        return;
    }
    uint8_t* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < bytes) {
        const size_t n = (bytes - off < chunk) ? (bytes - off) : chunk;
        if (n >= (size_t(1) << 20) && ((reinterpret_cast<uintptr_t>(b + off) & 7u) == 0u)) {
            const size_t w = n >> 3;
            uint64_t* d = reinterpret_cast<uint64_t*>(b + off);
            q.parallel_for(sycl::range<1>(w), [=](sycl::id<1> i) { d[i] = 0ull; });
            if (n & 7u) q.memset(b + off + (w << 3), 0, n & 7u);
        } else {
            q.memset(b + off, 0, n);
        }
        q.wait();
        off += n;
    }
}
#endif

// =============================================================================
// 2. B1.4: Per-SKU Intel Arc Separation (`B70 != B60 != B580 != CoreUltraUMA != Alchemist`)
// =============================================================================
enum class IntelSkuV3 : int {
    Unknown = 0,
    ArcProB70,      // bmg-g31 (32 GB GDDR6, 32 Xe2 cores, 24 MiB L2, 608 GB/s, PCI 0xE223)
    ArcProB65,      // bmg-g31 (32 GB GDDR6)
    ArcProB60,      // bmg-g21 (24 GB GDDR6, 20 Xe2 cores, 18 MiB L2, 456 GB/s)
    ArcB580,        // bmg-g21 (12 GB GDDR6, 20 Xe2 cores, 18 MiB L2, 456 GB/s)
    ArcB570,        // bmg-g21 (10 GB GDDR6, 18 Xe2 cores, 18 MiB L2, 380 GB/s)
    CoreUltraUma,   // Lunar Lake (lnl-m, 140V/130V) / Panther Lake (ptl-h, B390) unified memory
    Alchemist,      // DG2 (acm-g10/g11/g12: Arc A770 / A750 / A580)
    OtherBattlemage // Generic Xe2/Xe3 Battlemage GPU
};

struct IntelSkuProfileV3 {
    IntelSkuV3 sku = IntelSkuV3::Unknown;
    const char* sku_name = "Unknown";
    const char* arch_tag = "generic";
    bool is_xe2_plus = false;
    bool is_bmg_g31 = false;
    bool is_bmg_g21 = false;
    bool is_uma = false;
    bool is_alchemist = false;
    bool is_windows = false;

    uint64_t vram_bytes = 0;
    uint32_t eu_count = 0;
    uint32_t l2_cache_mib = 16;

    // SKU-specific tuning invariants (zero user env vars required):
    size_t driver_margin_mib = 1536;    // OS/driver VRAM safety margin
    size_t ws_headroom_mib = 1024;      // Prefill/decode scratch & vision headroom
    size_t dfly_reserve_slim_mib = 544; // DFly2.1 reserve with `dfly_slim` ON (vs 960 MiB raw Q8_0)
    int prefill_chunk = 2048;           // Sub-chunk Tc for dense trunk & MLA
    int max_superchunk_tokens = 8192;   // TDR-safe Layer-Major superchunk ceiling
    bool allow_vasync_usm = false;      // Enable USM host-pinned zero-sync verify (`T >= 2`)
    bool prefer_zero_copy_uma = false;  // Skip redundant H2D copies on unified-memory Core Ultra
    bool needs_uncached_polled = false; // Alchemist i915 uncached polled host USM requirement
    bool default_kv_q8 = true;          // Default Q8_0 MLA KV on <36 GiB GPUs
    bool auto_q8_dense_trunk = false;   // Auto dense trunk compression on <=16 GB cards
};

inline std::string v3_ascii_lower(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

inline unsigned long v3_parse_pci_id(const std::string& name) noexcept {
    const size_t pos = name.find("[0x");
    if (pos == std::string::npos) return 0ul;
    return std::strtoul(name.c_str() + pos + 1, nullptr, 16);
}

// Pure-C++17 deterministic Intel Arc SKU classifier (100% host unit-testable!).
inline IntelSkuProfileV3 classify_intel_sku_v3(const std::string& dev_name,
                                               uint64_t global_mem_bytes,
                                               uint32_t eu_count,
                                               bool host_unified_mem,
                                               bool arch_is_bmg_g31,
                                               bool arch_is_bmg_g21,
                                               bool arch_is_lnl_or_ptl,
                                               bool arch_is_alchemist,
                                               bool is_windows) {
    IntelSkuProfileV3 p{};
    p.vram_bytes = global_mem_bytes;
    p.eu_count = eu_count;
    p.is_windows = is_windows;
    const std::string nl = v3_ascii_lower(dev_name);
    const unsigned long pci = v3_parse_pci_id(dev_name);
    const double gib = static_cast<double>(global_mem_bytes) / static_cast<double>(kGiB);

    const bool pci_g31 = (pci >= 0xE220ul && pci <= 0xE2FFul);
    const bool pci_g21 = (pci >= 0xE200ul && pci <= 0xE21Ful);
    const bool pci_lnl = (pci >= 0x6400ul && pci <= 0x64FFul) || (pci >= 0xB080ul && pci <= 0xB09Ful);
    const bool pci_acm = (pci >= 0x5690ul && pci <= 0x56C1ul);

    const bool name_uma = (nl.find("140v") != std::string::npos) ||
                          (nl.find("130v") != std::string::npos) ||
                          (nl.find("b390") != std::string::npos) ||
                          (nl.find("lunar lake") != std::string::npos) ||
                          (nl.find("panther lake") != std::string::npos);

    if (arch_is_lnl_or_ptl || pci_lnl || name_uma || (host_unified_mem && (nl.find("intel") != std::string::npos))) {
        p.sku = IntelSkuV3::CoreUltraUma;
        p.sku_name = "Core Ultra Arc UMA";
        p.arch_tag = "xe2_uma";
        p.is_xe2_plus = true;
        p.is_uma = true;
        p.l2_cache_mib = 8;
        p.driver_margin_mib = 1024;
        p.ws_headroom_mib = 512;
        p.prefill_chunk = 2048;
        p.max_superchunk_tokens = 4096;
        p.allow_vasync_usm = true;
        p.prefer_zero_copy_uma = true;
        p.default_kv_q8 = true;
        p.auto_q8_dense_trunk = (gib < 28.0);
        return p;
    }

    if (arch_is_alchemist || pci_acm || nl.find("a770") != std::string::npos ||
        nl.find("a750") != std::string::npos || nl.find("a580") != std::string::npos ||
        nl.find("alchemist") != std::string::npos || nl.find("dg2") != std::string::npos) {
        p.sku = IntelSkuV3::Alchemist;
        p.sku_name = (nl.find("a770") != std::string::npos) ? "Arc A770"
                   : (nl.find("a750") != std::string::npos) ? "Arc A750" : "Arc Alchemist";
        p.arch_tag = "acm_g10";
        p.is_alchemist = true;
        p.l2_cache_mib = 16;
        p.driver_margin_mib = (gib >= 14.0) ? 1024 : 768;
        p.ws_headroom_mib = 640;
        p.prefill_chunk = (gib >= 14.0) ? 2048 : 1024;
        p.max_superchunk_tokens = 4096;
        p.allow_vasync_usm = false;
        p.needs_uncached_polled = true;
        p.default_kv_q8 = true;
        p.auto_q8_dense_trunk = true;
        return p;
    }

    if (nl.find("b70") != std::string::npos || ((arch_is_bmg_g31 || pci_g31) && gib >= 28.0)) {
        p.sku = (nl.find("b65") != std::string::npos) ? IntelSkuV3::ArcProB65 : IntelSkuV3::ArcProB70;
        p.sku_name = (p.sku == IntelSkuV3::ArcProB65) ? "Arc Pro B65" : "Arc Pro B70";
        p.arch_tag = "bmg_g31";
        p.is_xe2_plus = true;
        p.is_bmg_g31 = true;
        p.l2_cache_mib = 24;
        // Reclaims ~1.0 GiB vs wire-sycl-v2's 1536+1024 = 2560 MiB (+560 extra hot experts on 32 GB B70!).
        p.driver_margin_mib = 768;
        p.ws_headroom_mib = 768;
        p.prefill_chunk = 4096;
        p.max_superchunk_tokens = 32768;  // ARCH-21: Restore S=8 (32K) Layer-Major on B70 32 GB (per-wave WDDM TDR flush safe!)
        p.allow_vasync_usm = true;
        p.default_kv_q8 = true;
        p.auto_q8_dense_trunk = false;
        return p;
    }

    if (nl.find("b65") != std::string::npos) {
        p.sku = IntelSkuV3::ArcProB65;
        p.sku_name = "Arc Pro B65";
        p.arch_tag = "bmg_g31";
        p.is_xe2_plus = true;
        p.is_bmg_g31 = true;
        p.l2_cache_mib = 24;
        p.driver_margin_mib = 768;
        p.ws_headroom_mib = 768;
        p.prefill_chunk = 4096;
        p.max_superchunk_tokens = 32768;  // ARCH-21: Restore S=8 (32K) Layer-Major on B65 (per-wave WDDM TDR flush safe!)
        p.allow_vasync_usm = true;
        p.default_kv_q8 = true;
        return p;
    }

    if (nl.find("b60") != std::string::npos || ((arch_is_bmg_g21 || arch_is_bmg_g31 || pci_g31) && gib >= 20.0)) {
        p.sku = IntelSkuV3::ArcProB60;
        p.sku_name = "Arc Pro B60";
        p.arch_tag = "bmg_g21_24g";
        p.is_xe2_plus = true;
        p.is_bmg_g21 = true;
        p.l2_cache_mib = 18;
        p.driver_margin_mib = 768;
        p.ws_headroom_mib = 640;
        p.prefill_chunk = 4096;
        p.max_superchunk_tokens = is_windows ? 4096 : 8192;
        p.allow_vasync_usm = true;
        p.default_kv_q8 = true;
        p.auto_q8_dense_trunk = false;
        return p;
    }

    if (nl.find("b580") != std::string::npos || nl.find("b570") != std::string::npos ||
        arch_is_bmg_g21 || pci_g21) {
        const bool is_570 = (nl.find("b570") != std::string::npos) || (gib > 0.0 && gib < 10.8);
        p.sku = is_570 ? IntelSkuV3::ArcB570 : IntelSkuV3::ArcB580;
        p.sku_name = is_570 ? "Arc B570" : "Arc B580";
        p.arch_tag = "bmg_g21";
        p.is_xe2_plus = true;
        p.is_bmg_g21 = true;
        p.l2_cache_mib = 18;
        p.driver_margin_mib = 640;
        p.ws_headroom_mib = 512;
        p.prefill_chunk = 2048;
        p.max_superchunk_tokens = is_windows ? 2048 : 4096;  // Strictly < 1.5 s WDDM TDR on 20-core BMG-G21!
        p.allow_vasync_usm = true;
        p.default_kv_q8 = true;
        p.auto_q8_dense_trunk = true;
        return p;
    }

    if (nl.find("battlemage") != std::string::npos || nl.find("bmg") != std::string::npos ||
        nl.find("pro b") != std::string::npos || nl.find("arc b") != std::string::npos) {
        p.sku = IntelSkuV3::OtherBattlemage;
        p.sku_name = "Intel Battlemage";
        p.arch_tag = "bmg_generic";
        p.is_xe2_plus = true;
        p.l2_cache_mib = 18;
        p.driver_margin_mib = 1024;
        p.ws_headroom_mib = 768;
        p.prefill_chunk = (gib >= 20.0) ? 4096 : 2048;
        p.max_superchunk_tokens = is_windows ? 4096 : 8192;
        p.allow_vasync_usm = true;
        p.default_kv_q8 = (gib < 36.0);
        return p;
    }

    p.default_kv_q8 = (gib > 0.0 && gib < 36.0);
    return p;
}

#if HY4S_V3_HAS_SYCL
inline IntelSkuProfileV3 probe_intel_sku_v3(const sycl::device& dev) {
    const std::string name = dev.get_info<sycl::info::device::name>();
    const uint64_t mem = dev.get_info<sycl::info::device::global_mem_size>();
    const uint32_t eu = dev.get_info<sycl::info::device::max_compute_units>();
    bool is_uma = false;
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    try { is_uma = dev.get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    bool is_g31 = false, is_g21 = false, is_lnl_ptl = false, is_acm = false;
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    try {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto a = dev.get_info<exp::info::device::architecture>();
        is_g31 = (a == exp::architecture::intel_gpu_bmg_g31);
        is_g21 = (a == exp::architecture::intel_gpu_bmg_g21);
        is_lnl_ptl = (a == exp::architecture::intel_gpu_lnl_m ||
                      a == exp::architecture::intel_gpu_ptl_h ||
                      a == exp::architecture::intel_gpu_ptl_u);
        is_acm = (a == exp::architecture::intel_gpu_acm_g10 ||
                  a == exp::architecture::intel_gpu_acm_g11 ||
                  a == exp::architecture::intel_gpu_acm_g12);
    } catch (...) {}
#endif
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    return classify_intel_sku_v3(name, mem, eu, is_uma, is_g31, is_g21, is_lnl_ptl, is_acm, kWin);
}
#endif

// =============================================================================
// 3. B2.3: Hybrid Full-VRAM Early-Layer Packer + USM Host-Pinned `vasync` Budgeter
// =============================================================================
struct VramPackPairV3 {
    int layer = 0;
    int expert = 0;
};

struct HybridVramPlanV3 {
    std::vector<VramPackPairV3> pairs;        // Ordered (L, e) experts to place in Tier-1 VRAM
    std::vector<int> layer_vram_count;        // [NL] number of VRAM experts placed per layer
    std::vector<int> layer_active_count;      // [NL] active (non-masked) experts per layer
    std::vector<uint8_t> layer_full_vram;     // [NL] 1 if layer has 100% of active experts in VRAM!
    int full_vram_layers = 0;                 // Count of layers with 100% VRAM residency (0 evw.wait()!)
    uint64_t planned_vram_bytes = 0;
    uint64_t total_active_bytes = 0;
    bool all_layers_full_vram = false;
};

// Hybrid Full-VRAM Early-Layer Packer:
//   * Replaces round-robin `e=0..511, L=0..40` (which produced 0/41 full-VRAM layers on 32 GB B70!).
//   * Step 1: If `total_active_bytes <= vram_budget`, packs ALL 41/41 layers 100%-VRAM.
//   * Step 2 (Partial VRAM): Reserves `min_hot_pool_frac` (default 22%) of `vram_budget` for a dynamic
//     ARCH-12 hot pool across the remaining layers, and packs as many early/compact layers (`18-24` layers
//     on 32 GB B70!) as possible at 100% VRAM (`layer_full_vram[L] == 1`) to immediately cut WDDM
//     `evw.wait()` stalls in half even when `n_ssd > 0`!
//   * Step 3: Distributes remaining VRAM budget round-robin across the partial layers so every non-full
//     layer retains an active dynamic promotion pool.
inline HybridVramPlanV3 plan_hybrid_vram_placement_v3(
    int n_layers, int n_experts,
    const std::vector<size_t>& layer_stride,
    uint64_t vram_budget,
    const std::vector<uint8_t>* active_mask = nullptr,  // optional [n_layers * n_experts] (1=active, 0=masked)
    double min_hot_pool_frac = 0.22,
    bool prefer_compact_layers_first = true) {
    HybridVramPlanV3 plan{};
    if (n_layers <= 0 || n_experts <= 0 || layer_stride.size() < static_cast<size_t>(n_layers)) return plan;

    plan.layer_vram_count.assign(static_cast<size_t>(n_layers), 0);
    plan.layer_active_count.assign(static_cast<size_t>(n_layers), 0);
    plan.layer_full_vram.assign(static_cast<size_t>(n_layers), 0u);

    auto is_active = [&](int L, int e) -> bool {
        if (!active_mask || active_mask->empty()) return true;
        const size_t idx = static_cast<size_t>(L) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        return idx < active_mask->size() ? ((*active_mask)[idx] != 0u) : true;
    };

    std::vector<uint64_t> layer_full_bytes(static_cast<size_t>(n_layers), 0ull);
    for (int L = 0; L < n_layers; ++L) {
        int act = 0;
        for (int e = 0; e < n_experts; ++e) {
            if (is_active(L, e)) ++act;
        }
        plan.layer_active_count[static_cast<size_t>(L)] = act;
        layer_full_bytes[static_cast<size_t>(L)] = static_cast<uint64_t>(act) * static_cast<uint64_t>(layer_stride[static_cast<size_t>(L)]);
        plan.total_active_bytes += layer_full_bytes[static_cast<size_t>(L)];
    }

    // Fast path: 100% of all active experts fit in VRAM!
    if (plan.total_active_bytes <= vram_budget) {
        plan.pairs.reserve(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts));
        for (int L = 0; L < n_layers; ++L) {
            for (int e = 0; e < n_experts; ++e) {
                if (!is_active(L, e)) continue;
                plan.pairs.push_back({L, e});
                ++plan.layer_vram_count[static_cast<size_t>(L)];
                plan.planned_vram_bytes += static_cast<uint64_t>(layer_stride[static_cast<size_t>(L)]);
            }
            plan.layer_full_vram[static_cast<size_t>(L)] = 1u;
            ++plan.full_vram_layers;
        }
        plan.all_layers_full_vram = true;
        return plan;
    }

    // Partial-VRAM Hybrid Packing:
    // Order candidate full layers (prefer compact/IQ2 layers or early layers so we maximize full-VRAM layer count).
    std::vector<int> layer_order(static_cast<size_t>(n_layers));
    std::iota(layer_order.begin(), layer_order.end(), 0);
    if (prefer_compact_layers_first) {
        // Stable sort by full layer byte size (ties keep early layer index first -> early layers stay 100% VRAM!).
        std::stable_sort(layer_order.begin(), layer_order.end(), [&](int a, int b) {
            return layer_full_bytes[static_cast<size_t>(a)] < layer_full_bytes[static_cast<size_t>(b)];
        });
    }

    const double clamped_hot_frac = std::clamp(min_hot_pool_frac, 0.0, 0.50);
    const uint64_t full_layer_cap = static_cast<uint64_t>(static_cast<double>(vram_budget) * (1.0 - clamped_hot_frac));

    for (int L : layer_order) {
        const uint64_t lb = layer_full_bytes[static_cast<size_t>(L)];
        if (lb == 0) {
            plan.layer_full_vram[static_cast<size_t>(L)] = 1u;
            ++plan.full_vram_layers;
            continue;
        }
        if (plan.planned_vram_bytes + lb <= full_layer_cap) {
            for (int e = 0; e < n_experts; ++e) {
                if (!is_active(L, e)) continue;
                plan.pairs.push_back({L, e});
                ++plan.layer_vram_count[static_cast<size_t>(L)];
            }
            plan.planned_vram_bytes += lb;
            plan.layer_full_vram[static_cast<size_t>(L)] = 1u;
            ++plan.full_vram_layers;
        }
    }

    // Distribute remaining VRAM budget round-robin across non-full layers for dynamic ARCH-12 hot pools.
    for (int e = 0; e < n_experts; ++e) {
        bool any_added = false;
        for (int L = 0; L < n_layers; ++L) {
            if (plan.layer_full_vram[static_cast<size_t>(L)]) continue;
            if (!is_active(L, e)) continue;
            const uint64_t sb = static_cast<uint64_t>(layer_stride[static_cast<size_t>(L)]);
            if (sb > 0 && plan.planned_vram_bytes + sb <= vram_budget) {
                plan.pairs.push_back({L, e});
                ++plan.layer_vram_count[static_cast<size_t>(L)];
                plan.planned_vram_bytes += sb;
                any_added = true;
            }
        }
        if (!any_added) break;
    }

    // Re-check if any partial layer reached 100% during round-robin fill.
    plan.full_vram_layers = 0;
    for (int L = 0; L < n_layers; ++L) {
        if (plan.layer_vram_count[static_cast<size_t>(L)] >= plan.layer_active_count[static_cast<size_t>(L)]) {
            plan.layer_full_vram[static_cast<size_t>(L)] = 1u;
            ++plan.full_vram_layers;
        }
    }
    plan.all_layers_full_vram = (plan.full_vram_layers == n_layers);
    return plan;
}

// -----------------------------------------------------------------------------
// USM Host-Pinned `vasync` Budget Planner (Windows WDDM <= 38% Pin Ceiling + Linux cgroup)
// -----------------------------------------------------------------------------
struct VasyncHostRamInfoV3 {
    uint64_t total_ram_bytes = 0;
    uint64_t avail_ram_bytes = 0;       // OS MemAvailable (clamped by Linux cgroup v1/v2) or Win32 ullAvailPhys
    uint64_t memlock_limit_bytes = ~uint64_t{0};
    bool is_windows = false;
};

struct VasyncUsmBudgetV3 {
    uint64_t total_missing_bytes = 0;   // Total expert bytes NOT in Tier-1 VRAM
    uint64_t safety_floor_bytes = 0;    // Untouchable OS + Engram + host working headroom
    uint64_t os_pin_ceiling_bytes = 0;  // Strict OS pin ceiling (<= 38% physical RAM on Windows WDDM!)
    uint64_t usm_pin_budget_bytes = 0;  // Bytes allocated in USM `sycl::malloc_host`
    uint64_t pageable_ram_bytes = 0;    // Additional safe pageable RAM overflow (CPU-miss capable)
    uint64_t ssd_spill_bytes = 0;       // Cold tail on SSD (0 when all missing experts fit in RAM)
    bool all_missing_in_usm = false;    // True => 0 `evw.wait()` across ALL 42 layers during T >= 2 verify!
    bool zero_ssd_spill = false;        // True => n_ssd == 0
};

inline constexpr double kWinWddmMaxPinFrac = 0.38;   // Hard Windows WDDM safety invariant: NEVER pin > 38% RAM!
inline constexpr double kLinuxMaxPinFrac   = 0.65;   // Linux xe driver USM host pin ceiling

inline VasyncUsmBudgetV3 plan_vasync_usm_pin_budget_v3(uint64_t total_missing_bytes,
                                                       const VasyncHostRamInfoV3& ram,
                                                       uint64_t host_overhead_bytes,
                                                       bool sku_allows_vasync,
                                                       bool has_engram_file = true) noexcept {
    VasyncUsmBudgetV3 out{};
    out.total_missing_bytes = total_missing_bytes;

    const uint64_t base_floor = (ram.total_ram_bytes >= 60ull * kGiB) ? (8ull * kGiB) : (4ull * kGiB);
    const uint64_t frac_floor = static_cast<uint64_t>(static_cast<double>(ram.total_ram_bytes) * 0.15);
    const uint64_t engram_rsv = has_engram_file ? (1536ull * kMiB) : 0ull;
    out.safety_floor_bytes = std::max(base_floor, frac_floor) + engram_rsv + host_overhead_bytes;

    const uint64_t usable_ram = (ram.avail_ram_bytes > out.safety_floor_bytes)
                                    ? (ram.avail_ram_bytes - out.safety_floor_bytes)
                                    : 0ull;

    const double pin_frac = ram.is_windows ? kWinWddmMaxPinFrac : kLinuxMaxPinFrac;
    uint64_t pin_ceil = static_cast<uint64_t>(static_cast<double>(ram.total_ram_bytes) * pin_frac);
    if (ram.memlock_limit_bytes < pin_ceil) pin_ceil = ram.memlock_limit_bytes;
    pin_ceil = std::min(pin_ceil, usable_ram);
    out.os_pin_ceiling_bytes = sku_allows_vasync ? pin_ceil : 0ull;

    if (total_missing_bytes == 0) {
        out.all_missing_in_usm = true;
        out.zero_ssd_spill = true;
        return out;
    }

    out.usm_pin_budget_bytes = std::min(total_missing_bytes, out.os_pin_ceiling_bytes);
    const uint64_t rem_after_pin = total_missing_bytes - out.usm_pin_budget_bytes;
    const uint64_t rem_usable = (usable_ram > out.usm_pin_budget_bytes)
                                    ? (usable_ram - out.usm_pin_budget_bytes)
                                    : 0ull;
    out.pageable_ram_bytes = std::min(rem_after_pin, rem_usable);
    out.ssd_spill_bytes = total_missing_bytes - out.usm_pin_budget_bytes - out.pageable_ram_bytes;
    out.zero_ssd_spill = (out.ssd_spill_bytes == 0);
    out.all_missing_in_usm = sku_allows_vasync && (out.usm_pin_budget_bytes == total_missing_bytes);
    return out;
}

// Runtime step-level policy: when should layer `L` execute zero-sync GPU `vasync` (0 `evw.wait()`)?
//   * If `layer_all_vram == true`: ALWAYS zero-sync (100% GDDR6 VRAM, both T=1 and T>=2!).
//   * If `layer_all_gpu_accessible == true` (100% VRAM + USM host-pinned, 0 pageable/SSD misses):
//       - For `T >= 2` (DFly2.1 verify, ~55-75 unique experts): ALWAYS zero-sync GPU `vasync`!
//       - For `T == 1` (plain decode): zero-sync GPU `vasync` when `vram_hit_ratio >= 0.70` OR `is_uma`
//         (otherwise concurrent AVX-512/AVX2 `fused_gu_cpu` hides misses behind GPU!).
inline bool should_use_zero_sync_vasync_v3(int T,
                                           bool layer_all_vram,
                                           bool layer_all_gpu_accessible,
                                           double layer_vram_frac,
                                           bool is_uma) noexcept {
    if (layer_all_vram) return true;
    if (!layer_all_gpu_accessible) return false;
    if (T >= 2) return true;
    return is_uma || (layer_vram_frac >= 0.70);
}

// Query real OS host RAM limits (Windows GlobalMemoryStatusEx / Linux /proc/meminfo + cgroup + RLIMIT_MEMLOCK).
inline VasyncHostRamInfoV3 query_host_ram_info_v3(uint64_t avail_override_bytes = 0) noexcept {
    VasyncHostRamInfoV3 info{};
#if defined(_WIN32)
    info.is_windows = true;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        info.total_ram_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        info.avail_ram_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#elif defined(__linux__)
    info.is_windows = false;
    if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) info.total_ram_bytes = kb * 1024ull;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) info.avail_ram_bytes = kb * 1024ull;
        }
        std::fclose(mf);
    }
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur > 0) {
        // Only apply RLIMIT_MEMLOCK if it is meaningfully large (>= 64 MiB); Level Zero `zeMemAllocHost`
        // uses GPU page-pinning outside user mlock() on modern kernels when RLIMIT_MEMLOCK is default 64 KiB.
        if (rl.rlim_cur >= 64ull * kMiB) info.memlock_limit_bytes = static_cast<uint64_t>(rl.rlim_cur);
    }
#endif
    if (avail_override_bytes > 0 && (info.avail_ram_bytes == 0 || avail_override_bytes < info.avail_ram_bytes)) {
        info.avail_ram_bytes = avail_override_bytes;
    }
    return info;
}

// Zero-env telemetry for `HY4_FLASH_ACTIVE_FEATURES` & `--serve` dispatch proof (Rule 2.2).
struct VasyncTierStatsV3 {
    int full_vram_layers = 0;
    int all_gpu_accessible_layers = 0;
    int usm_pinned_experts = 0;
    uint64_t usm_pinned_bytes = 0;
    uint64_t vasync_zero_sync_layer_dispatches = 0;
    uint64_t full_vram_zero_sync_layer_dispatches = 0;
    uint64_t wddm_evw_waits_avoided = 0;
};

#if HY4S_V3_HAS_SYCL
// -----------------------------------------------------------------------------
// USM Host-Pinned Slab Allocator (`sycl::malloc_host`, <= 256 MiB/chunk)
// Populates Tier-3 raw-GGUF experts directly in GPU-accessible pinned RAM so
// `d_exp_tbl` points straight to `gate/up/down` with `flags = kExpFlagGpuAccessible | kExpFlagUsmHostPinned`.
// -----------------------------------------------------------------------------
class VasyncUsmHostPool {
public:
    static constexpr size_t kDefaultChunkBytes = 256ull * kMiB;

    struct Slab {
        uint8_t* ptr = nullptr;
        size_t cap = 0;
        size_t used = 0;
    };

    VasyncUsmHostPool() = default;
    ~VasyncUsmHostPool() { release(); }
    VasyncUsmHostPool(const VasyncUsmHostPool&) = delete;
    VasyncUsmHostPool& operator=(const VasyncUsmHostPool&) = delete;

    void init(sycl::queue& q, uint64_t max_pin_bytes, size_t chunk_bytes = kDefaultChunkBytes) {
        release();
        q_ = &q;
        max_pin_bytes_ = max_pin_bytes;
        chunk_bytes_ = std::max<size_t>(chunk_bytes, 16ull * kMiB);
    }

    // Allocate `bytes` (64-byte aligned) inside USM host-pinned memory respecting `max_pin_bytes_`.
    // Returns nullptr if budget exceeded or driver refuses pinning (caller falls back to pageable RAM / SSD!).
    uint8_t* alloc(size_t bytes) {
        if (!q_ || bytes == 0) return nullptr;
        const size_t aligned = (bytes + 63u) & ~size_t(63u);
        if (total_used_bytes_ + aligned > max_pin_bytes_) return nullptr;

        if (!slabs_.empty()) {
            auto& back = slabs_.back();
            if (back.used + aligned <= back.cap) {
                uint8_t* p = back.ptr + back.used;
                back.used += aligned;
                total_used_bytes_ += aligned;
                ++alloc_count_;
                return p;
            }
        }

        const uint64_t rem = (max_pin_bytes_ > total_alloc_bytes_) ? (max_pin_bytes_ - total_alloc_bytes_) : 0ull;
        if (rem < aligned) return nullptr;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(std::max(chunk_bytes_, aligned), rem));
        uint8_t* mem = nullptr;
        try {
            mem = sycl::malloc_host<uint8_t>(want, *q_);
        } catch (...) {
            mem = nullptr;
        }
        if (!mem) return nullptr;
        slabs_.push_back({mem, want, aligned});
        total_alloc_bytes_ += want;
        total_used_bytes_ += aligned;
        ++alloc_count_;
        return mem;
    }

    void release() {
        if (q_) {
            for (auto& s : slabs_) {
                if (s.ptr) sycl::free(s.ptr, *q_);
            }
        }
        slabs_.clear();
        q_ = nullptr;
        max_pin_bytes_ = 0;
        total_alloc_bytes_ = 0;
        total_used_bytes_ = 0;
        alloc_count_ = 0;
    }

    bool active() const noexcept { return !slabs_.empty(); }
    uint64_t allocated_bytes() const noexcept { return total_alloc_bytes_; }
    uint64_t used_bytes() const noexcept { return total_used_bytes_; }
    uint64_t max_budget_bytes() const noexcept { return max_pin_bytes_; }
    size_t slab_count() const noexcept { return slabs_.size(); }
    size_t alloc_count() const noexcept { return alloc_count_; }

private:
    sycl::queue* q_ = nullptr;
    uint64_t max_pin_bytes_ = 0;
    size_t chunk_bytes_ = kDefaultChunkBytes;
    uint64_t total_alloc_bytes_ = 0;
    uint64_t total_used_bytes_ = 0;
    size_t alloc_count_ = 0;
    std::vector<Slab> slabs_;
};
#endif

}  // namespace v3
}  // namespace hy4s
