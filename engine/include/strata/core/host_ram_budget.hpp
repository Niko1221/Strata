#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::core {

struct HostRamBudget {
    uint64_t total_physical_bytes = 0;
    uint64_t available_physical_bytes = 0;
    uint64_t commit_available_bytes = 0;  // Windows commit charge headroom (or available RAM on Linux)
    uint64_t cgroup_limit_bytes = 0;      // 0 = unconstrained
    uint64_t cgroup_used_bytes = 0;
    uint64_t usable_budget_bytes = 0;     // Conservative min across physical, commit, and cgroup headroom
    uint64_t safe_pin_ceiling_bytes = 0;  // Safe ceiling for cudaHostAlloc pinned memory before pageable fallback
    bool cgroup_constrained = false;
};

namespace host_ram_detail {
inline bool read_u64_file(const char* path, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s;
    if (!(f >> s)) return false;
    if (s == "max") return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
    if (endp == s.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool read_stat_key(const char* path, const char* target_key, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string key;
    uint64_t val = 0;
    while (f >> key >> val) {
        if (key == target_key) {
            out = val;
            return true;
        }
    }
    return false;
}

} // namespace host_ram_detail

// Probes physical RAM, OS commit-charge headroom (Windows), and Linux cgroup v1+v2 memory limits.
inline HostRamBudget probe_host_ram_budget() {
    HostRamBudget b;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        b.total_physical_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        b.available_physical_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        b.commit_available_bytes = static_cast<uint64_t>(ms.ullAvailPageFile);
        b.usable_budget_bytes = std::min(b.available_physical_bytes, b.commit_available_bytes);
    }
#elif defined(__linux__)
    uint64_t mem_total_kb = 0, mem_avail_kb = 0, mem_free_kb = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        uint64_t val = 0;
        while (f >> key >> val >> unit) {
            if (key == "MemTotal:") mem_total_kb = val;
            else if (key == "MemAvailable:") mem_avail_kb = val;
            else if (key == "MemFree:") mem_free_kb = val;
        }
    }
    b.total_physical_bytes = mem_total_kb * 1024ull;
    b.available_physical_bytes = (mem_avail_kb > 0 ? mem_avail_kb : mem_free_kb) * 1024ull;
    b.commit_available_bytes = b.available_physical_bytes;
    b.usable_budget_bytes = b.available_physical_bytes;

    // cgroup v2 memory limits (subtract reclaimable inactive_file from memory.stat)
    uint64_t limit = 0, used = 0;
    if (host_ram_detail::read_u64_file("/sys/fs/cgroup/memory.max", limit)) {
        host_ram_detail::read_u64_file("/sys/fs/cgroup/memory.current", used);
        uint64_t inactive_file = 0;
        host_ram_detail::read_stat_key("/sys/fs/cgroup/memory.stat", "inactive_file", inactive_file);
        const uint64_t eff_used = (used > inactive_file) ? (used - inactive_file) : 0ull;
        b.cgroup_constrained = true;
        b.cgroup_limit_bytes = limit;
        b.cgroup_used_bytes = eff_used;
        uint64_t cg_avail = (limit > eff_used) ? (limit - eff_used) : 0;
        b.usable_budget_bytes = std::min(b.usable_budget_bytes, cg_avail);
    } else if (host_ram_detail::read_u64_file(
                   "/sys/fs/cgroup/memory/memory.limit_in_bytes", limit)) {
        // Ignore sentinel values >= 2^60 used by unconstrained cgroup v1 hosts.
        if (limit < (uint64_t{1} << 60)) {
            host_ram_detail::read_u64_file(
                "/sys/fs/cgroup/memory/memory.usage_in_bytes", used);
            uint64_t inactive_file = 0;
            if (!host_ram_detail::read_stat_key(
                    "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file", inactive_file)) {
                host_ram_detail::read_stat_key(
                    "/sys/fs/cgroup/memory/memory.stat", "inactive_file", inactive_file);
            }
            const uint64_t eff_used = (used > inactive_file) ? (used - inactive_file) : 0ull;
            b.cgroup_constrained = true;
            b.cgroup_limit_bytes = limit;
            b.cgroup_used_bytes = eff_used;
            uint64_t cg_avail = (limit > eff_used) ? (limit - eff_used) : 0;
            b.usable_budget_bytes = std::min(b.usable_budget_bytes, cg_avail);
        }
    }
#else
    // Portable conservative fallback if neither Windows nor Linux.
    b.usable_budget_bytes = 0;
#endif
    // Compute conservative safe ceiling for pinned host memory (cudaHostAlloc):
    // Windows WDDM requires >= 2 GiB unpinned headroom and <= 40% pinned; Linux allows <= 60%.
    constexpr uint64_t kPinReserve = 2ull * 1024ull * 1024ull * 1024ull;
    const uint64_t after_res = (b.usable_budget_bytes > kPinReserve) ? (b.usable_budget_bytes - kPinReserve) : 0ull;
#if defined(_WIN32)
    b.safe_pin_ceiling_bytes = std::min<uint64_t>(after_res, (b.usable_budget_bytes * uint64_t{40}) / uint64_t{100});
#else
    b.safe_pin_ceiling_bytes = std::min<uint64_t>(after_res, (b.usable_budget_bytes * uint64_t{60}) / uint64_t{100});
#endif
    return b;
}

} // namespace strata::core
