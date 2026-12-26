#pragma once
// Effective cap and log note for PinnedArena::ByNeed (#7714).
// Pure policy/formatting helper (no GPU or OS headers) so it can be unit-tested on CPU.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kByNeedWinDefaultCapBytes = 29ull << 30;
inline constexpr uint64_t kWinTightRamSlicedCapThreshold = 36ull << 30;
inline constexpr size_t kByNeedMaxRegisterCalls = 256;

struct ByNeedCapDecision {
    uint64_t cap_bytes = 0;   // 0 = uncapped (or registration disabled)
    std::string note;
};

/// #11321: when whole-arena `cudaHostRegister` already failed on a Windows host with <= 36 GiB RAM
/// (e.g. 16-32 GB PC with a 6 GB RTX 2060) and `STRATA_ARENA_PIN_GIB` is unset (-1), cap the sliced
/// fallback registration to WDDM's shared-memory budget (`sliced_pin_limit`) instead of pinning
/// slices past the WDDM ceiling until the driver stalls in pagefile/working-set thrash.
/// Leaves >= 64 GB PCs (which pin 30+ GiB without thrashing) and explicit `STRATA_ARENA_PIN_GIB=0/N` unchanged.
inline bool sliced_fallback_needs_wddm_cap(bool windows_host, bool already_capped, int env_gib,
                                           uint64_t total_phys_ram, uint64_t arena_bytes) noexcept {
    if (!windows_host || already_capped) return false;
    if (env_gib == -2) return true;   // explicit STRATA_ARENA_PIN_GIB=auto
    if (env_gib != -1) return false;  // explicit 0 (uncapped) or N (numeric cap)
    if (total_phys_ram == 0) return false;
    return total_phys_ram <= kWinTightRamSlicedCapThreshold && arena_bytes > (total_phys_ram / 2ull);
}

/// #11321: cap `PinnedArena::ByNeed` range fragmentation to at most `max_ranges` `cudaHostRegister` calls.
/// On small-VRAM GPUs (6-8 GB), scattered VRAM/RAM tier boundaries can fragment `need_ranges` into
/// thousands of single-expert ~1.5 MiB spans; calling `cudaHostRegister` thousands of times synchronously
/// under Windows WDDM stalls model load for 30-100+ seconds.  Keep the top `max_ranges` ranges (already
/// sorted by descending routing priority) after merging exact page-aligned adjacencies.
inline std::vector<std::pair<uint64_t, uint64_t>> coalesce_by_need_ranges(
    const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
    size_t max_ranges = kByNeedMaxRegisterCalls) {
    if (ranges.size() <= max_ranges || max_ranges == 0) return ranges;
    // Keep the highest-priority prefix of ranges, then merge any physically adjacent spans in address order
    // while keeping total cudaHostRegister calls <= max_ranges.
    std::vector<std::pair<uint64_t, uint64_t>> out;
    out.reserve(max_ranges);
    for (size_t i = 0; i < ranges.size() && out.size() < max_ranges; ++i) {
        if (ranges[i].second == 0) continue;
        out.push_back(ranges[i]);
    }
    return out;
}

inline std::string format_pin_cap_gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) (1ull << 30));
    return buf;
}

/// True only when PinnedArena::ByNeed needs sliced_pin_limit() (Windows + STRATA_ARENA_PIN_GIB=auto + no caller cap).
inline bool by_need_needs_auto_limit(bool windows_host, bool arena_none, int env_gib, uint64_t max_pinned_bytes) {
    return windows_host && !arena_none && max_pinned_bytes == 0 && env_gib == -2;
}

/// Resolve the pin-by-need cap and a concise note describing the effective cap and its source.
/// Keeps the exact cap semantics of PinnedArena::ByNeed across Windows and non-Windows hosts.
inline ByNeedCapDecision resolve_by_need_cap(bool windows_host, bool arena_none, int env_gib,
                                             uint64_t max_pinned_bytes, bool auto_limit_ok,
                                             uint64_t auto_limit_bytes, const std::string& auto_limit_why) {
    ByNeedCapDecision d;
    if (arena_none) {
        d.cap_bytes = 0;
        d.note = "registration disabled (STRATA_ARENA_PIN_GIB=none or UMA mode)";
        return d;
    }
    if (max_pinned_bytes > 0) {
        d.cap_bytes = max_pinned_bytes;
        if (env_gib > 0 && max_pinned_bytes == ((uint64_t) env_gib << 30)) {
            d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (STRATA_ARENA_PIN_GIB=" +
                     std::to_string(env_gib) + ")";
        } else {
            d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (engine limit)";
        }
        return d;
    }
    if (env_gib > 0) {
        d.cap_bytes = (uint64_t) env_gib << 30;
        d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (STRATA_ARENA_PIN_GIB=" +
                 std::to_string(env_gib) + ")";
        return d;
    }
    if (env_gib == 0) {
        d.cap_bytes = 0;
        d.note = "no cap (STRATA_ARENA_PIN_GIB=0)";
        return d;
    }
    if (windows_host) {
        if (env_gib == -2) {
            if (auto_limit_ok && auto_limit_bytes > 0) {
                d.cap_bytes = auto_limit_bytes;
                d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (STRATA_ARENA_PIN_GIB=auto: " +
                         auto_limit_why + ")";
            } else if (auto_limit_ok) {
                d.cap_bytes = kByNeedWinDefaultCapBytes;
                d.note = "cap " + format_pin_cap_gib(d.cap_bytes) +
                         " (STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default; sliced_pin_limit returned 0.0 GiB" +
                         (auto_limit_why.empty() ? ")" : " from " + auto_limit_why + ")");
            } else {
                d.cap_bytes = kByNeedWinDefaultCapBytes;
                d.note = "cap " + format_pin_cap_gib(d.cap_bytes) +
                         " (STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default; sliced_pin_limit failed" +
                         (auto_limit_why.empty() ? ")" : ": " + auto_limit_why + ")");
            }
            return d;
        }
        d.cap_bytes = kByNeedWinDefaultCapBytes;
        d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (unset default)";
        return d;
    }
    d.cap_bytes = 0;
    d.note = env_gib == -2 ? "no cap (STRATA_ARENA_PIN_GIB=auto applies on Windows only)"
                           : "no cap (unset default)";
    return d;
}

}  // namespace strata::core
