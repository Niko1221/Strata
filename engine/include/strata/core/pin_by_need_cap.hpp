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
inline constexpr uint64_t kByNeedWin96GiBThreshold = 90ull << 30;   // <96 GB RAM PCs (16/32/48/64 GB) stay <= 29 GiB (#7016 / Q4-06)
inline constexpr uint64_t kPinRefusalReleaseBytes = 2ull << 30;     // release 2 GiB headroom when driver refuses pinning (Q4-06)
inline constexpr uint64_t kWinTightRamSlicedCapThreshold = 36ull << 30;
inline constexpr size_t kByNeedMaxRegisterCalls = 256;

struct ByNeedCapDecision {
    uint64_t cap_bytes = 0;   // 0 = uncapped (unless skip_pin is true)
    bool skip_pin = false;    // true = lock nothing (arena_none, or Windows pin ceiling is 0)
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
#if defined(STRATA_Q4_LITE)
    if (total_phys_ram == 0 || arena_bytes == 0) return false;
    return total_phys_ram <= kWinTightRamSlicedCapThreshold;
#else
    if (total_phys_ram == 0) return false;
    return total_phys_ram <= kWinTightRamSlicedCapThreshold && arena_bytes > (total_phys_ram / 2ull);
#endif
}

/// #11321: cap `PinnedArena::ByNeed` range fragmentation to at most `max_ranges` `cudaHostRegister` calls.
/// On small-VRAM GPUs (6-8 GB), scattered VRAM/RAM tier boundaries can fragment `need_ranges` into
/// thousands of single-expert ~1.5 MiB spans; calling `cudaHostRegister` thousands of times synchronously
/// under Windows WDDM stalls model load for 30-100+ seconds.  Keep the top `max_ranges` ranges (already
/// sorted by descending routing priority) after merging exact page-aligned adjacencies.
inline std::vector<std::pair<uint64_t, uint64_t>> coalesce_by_need_ranges(
    const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
    size_t max_ranges = kByNeedMaxRegisterCalls) {
#if defined(STRATA_Q4_LITE)
    if (max_ranges == 0) return ranges;
    // Coalesce physically adjacent / overlapping spans across the entire input while preserving
    // the earliest (highest) routing priority seen in each merged span. This ensures >45% RAM
    // arenas with thousands of contiguous expert ranges merge into a few large cudaHostRegister
    // calls instead of truncating at 256 spans and leaving >90% of RAM experts unpinned (#12248).
    struct Span {
        uint64_t start;
        uint64_t end;
        size_t prio;
    };
    std::vector<Span> spans;
    spans.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (ranges[i].second == 0) continue;
        const uint64_t s = ranges[i].first;
        const uint64_t e = s + ranges[i].second;
        if (e < s) continue;
        spans.push_back({s, e, i});
    }
    if (spans.empty()) return {};
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.start != b.start ? a.start < b.start : a.end < b.end;
    });
    std::vector<Span> merged;
    merged.reserve(spans.size());
    for (const Span& sp : spans) {
        if (!merged.empty() && sp.start <= merged.back().end) {
            if (sp.end > merged.back().end) merged.back().end = sp.end;
            if (sp.prio < merged.back().prio) merged.back().prio = sp.prio;
        } else {
            merged.push_back(sp);
        }
    }
    std::sort(merged.begin(), merged.end(), [](const Span& a, const Span& b) {
        return a.prio < b.prio;
    });
    if (merged.size() > max_ranges) merged.resize(max_ranges);
    std::vector<std::pair<uint64_t, uint64_t>> out;
    out.reserve(merged.size());
    for (const Span& sp : merged) out.emplace_back(sp.start, sp.end - sp.start);
    return out;
#else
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
#endif
}

inline std::string format_pin_cap_gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) (1ull << 30));
    return buf;
}

/// True when PinnedArena::ByNeed should query Windows' pin ceiling (sliced_pin_limit: WDDM shared budget & commit
/// minus 4 GiB headroom). Applies on Windows whenever STRATA_ARENA_PIN_GIB is unset (-1) or explicit "auto" (-2)
/// and the caller set no cap (Q4-06 / #7016: prevents 32 GB Windows PCs from pinning past ~13 GiB WDDM ceiling).
inline bool by_need_needs_auto_limit(bool windows_host, bool arena_none, int env_gib, uint64_t max_pinned_bytes) {
    return windows_host && !arena_none && max_pinned_bytes == 0 && (env_gib == -1 || env_gib == -2);
}

/// Resolve the pin-by-need cap and a concise note describing the effective cap and its source.
/// Q4-06 / #7016 Windows rule (when unset or "auto"):
///   - query Windows for the commit/WDDM pin ceiling keeping 4 GiB free (`auto_limit_bytes`);
///   - if the limit is 0, lock nothing (`skip_pin = true`);
///   - never lock more than 29 GiB on a PC below 96 GB of RAM (`total_phys_ram < 90 GiB`);
///   - explicit `STRATA_ARENA_PIN_GIB=0` (uncapped), `=N`, `=none`, or caller `max_pinned_bytes` always win.
inline ByNeedCapDecision resolve_by_need_cap(bool windows_host, bool arena_none, int env_gib,
                                             uint64_t max_pinned_bytes, bool auto_limit_ok,
                                             uint64_t auto_limit_bytes, const std::string& auto_limit_why,
                                             uint64_t total_phys_ram = 0) {
    ByNeedCapDecision d;
    if (arena_none) {
        d.cap_bytes = 0;
        d.skip_pin = true;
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
        const char* src = env_gib == -2 ? "STRATA_ARENA_PIN_GIB=auto" : "Windows auto pin limit";
        if (auto_limit_ok) {
            if (auto_limit_bytes == 0) {
                d.cap_bytes = 0;
                d.skip_pin = true;
                d.note = std::string("no pinning (") + src + " returned 0.0 GiB" +
                         (auto_limit_why.empty() ? ")" : " from " + auto_limit_why + ")");
                return d;
            }
            uint64_t eff = auto_limit_bytes;
            const bool sub_96gb = (total_phys_ram > 0 && total_phys_ram < kByNeedWin96GiBThreshold);
            const bool clamped = sub_96gb && eff > kByNeedWinDefaultCapBytes;
            if (clamped) eff = kByNeedWinDefaultCapBytes;
            d.cap_bytes = eff;
            d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (" + src + ": " + auto_limit_why +
                     (clamped ? "; capped at 29.0 GiB on <96 GB RAM)" : ")");
            return d;
        }
        d.cap_bytes = kByNeedWinDefaultCapBytes;
        if (env_gib == -2) {
            d.note = "cap " + format_pin_cap_gib(d.cap_bytes) +
                     " (STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default; sliced_pin_limit failed" +
                     (auto_limit_why.empty() ? ")" : ": " + auto_limit_why + ")");
        } else {
            d.note = "cap " + format_pin_cap_gib(d.cap_bytes) + " (unset default)";
        }
        return d;
    }
    d.cap_bytes = 0;
    d.note = env_gib == -2 ? "no cap (STRATA_ARENA_PIN_GIB=auto applies on Windows only)"
                           : "no cap (unset default)";
    return d;
}

/// Pure helper for Q4-06 driver-refusal backoff: given registered ranges (in registration order, hottest first)
/// and target bytes to release (default 2 GiB), returns how many trailing ranges to unregister.
inline size_t count_ranges_to_release_on_refusal(const std::vector<std::pair<uint64_t, uint64_t>>& reg_order,
                                                 uint64_t target_release_bytes = kPinRefusalReleaseBytes) noexcept {
    uint64_t released = 0;
    size_t count = 0;
    for (size_t i = reg_order.size(); i-- > 0 && released < target_release_bytes;) {
        released += reg_order[i].second;
        ++count;
    }
    return count;
}

}  // namespace strata::core
