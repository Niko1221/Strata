#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::core {

/// Shared process-wide counter of host KV bytes currently pinned under Linux AMDGPU TTM.
/// Header-only inline storage avoids any link dependency between strata_core (pinned.cu)
/// and strata_engine (layer.cpp / expert_source.cpp).
inline std::atomic<uint64_t>& hip_ttm_kv_pinned_bytes() noexcept {
    static std::atomic<uint64_t> bytes{0};
    return bytes;
}

/// Safe total pinned-GTT ceiling (85% of Linux AMDGPU ttm.pages_limit in 4 KiB pages).
inline uint64_t hip_ttm_total_cap_bytes(uint64_t ttm_pages) noexcept {
    if (ttm_pages == 0 || ttm_pages >= (1ull << 48)) return 0;
    return static_cast<uint64_t>(0.85 * static_cast<double>(ttm_pages) * 4096.0);
}

/// Remaining Linux AMDGPU TTM pin budget after accounting for already-pinned host KV (#11266).
inline uint64_t hip_ttm_remaining_pin_bytes(uint64_t ttm_pages, uint64_t already_pinned_bytes) noexcept {
    const uint64_t cap = hip_ttm_total_cap_bytes(ttm_pages);
    if (cap == 0) return 0;
    return cap > already_pinned_bytes ? (cap - already_pinned_bytes) : 0;
}

#if defined(__linux__)
/// Read Linux AMDGPU ttm.pages_limit (4 KiB pages), falling back to 50% of physical RAM if absent.
inline uint64_t hip_linux_read_ttm_pages_limit() noexcept {
    if (std::FILE* tf = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
        unsigned long long pages = 0;
        const bool ok = std::fscanf(tf, "%llu", &pages) == 1 && pages > 0 && pages < (1ull << 48);
        std::fclose(tf);
        if (ok) return static_cast<uint64_t>(pages);
    }
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (phys_pages > 0 && page_sz > 0) {
        const uint64_t half_bytes = (static_cast<uint64_t>(phys_pages) * static_cast<uint64_t>(page_sz)) / 2ull;
        return half_bytes / 4096ull;
    }
    return 0;
}

/// Read Linux /proc/meminfo MemAvailable in bytes (0 if unavailable).
inline uint64_t hip_linux_read_mem_available_bytes() noexcept {
    if (std::FILE* mf = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, mf)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                std::fclose(mf);
                return static_cast<uint64_t>(kb) * 1024ull;
            }
        }
        std::fclose(mf);
    }
    return 0;
}
#endif

}  // namespace strata::core
