#pragma once
// Effective cap and log note for PinnedArena::ByNeed (#7714).
// Pure policy/formatting helper (no GPU or OS headers) so it can be unit-tested on CPU.
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::core {

inline constexpr uint64_t kByNeedWinDefaultCapBytes = 29ull << 30;

struct ByNeedCapDecision {
    uint64_t cap_bytes = 0;   // 0 = uncapped (or registration disabled)
    std::string note;
};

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
