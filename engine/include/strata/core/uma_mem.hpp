// SPDX-License-Identifier: MIT
// include/strata/core/uma_mem.hpp - what a unified-memory machine can actually give a device: the driver's
// free figure credits nothing back, so on one memory for the CPU and the GPU (the Jetson AGX Thor, the DGX
// Spark, an Apple SoC's host side) the page cache holding the model files the engine just read comes out as
// memory that is "not there".  Portable, no CUDA, so it is testable on any machine.
#pragma once

#include <algorithm>
#include <cstdint>

#if defined(__linux__)
#include <cstdio>
#endif

namespace strata::core::uma_mem {

inline constexpr uint64_t kUnlimited = ~uint64_t{0};   // "no cgroup of any level bounds this"

struct Credit {
    uint64_t free_bytes = 0;   // what the caller may plan against
    bool credited = false;     // the system's reclaimable memory was worth more than the driver's figure
};

/// The free memory to plan against on a machine where the CPU and the GPU share one pool.
///
/// `driver_free` is what `cudaMemGetInfo` (or the HIP equivalent) reports free.  On an integrated device that
/// figure is the pool minus what the kernel counts as used *and* minus its whole page cache, so reading a
/// 60 GB pack fills the cache and the next run sees gigabytes instead of tens of gigabytes - it then refuses
/// batch slots, or moves experts to the host, for memory the kernel would hand back the moment it is asked
/// for.  `mem_available` (Linux `MemAvailable`) is the kernel's own estimate of exactly that: memory it can
/// give without swapping.  The tightest cgroup ceiling (`cgroup_available`, `kUnlimited` when there is none)
/// bounds it, since a container's limit is not the machine's.
///
/// Never above the pool's total, never below the driver's figure: this only ever credits memory back.
inline Credit credit_reclaimable(uint64_t driver_free, uint64_t total, uint64_t mem_available,
                                 uint64_t cgroup_available = kUnlimited) {
    if (mem_available == 0) return {driver_free, false};   // nothing read: keep the driver's answer
    uint64_t avail = mem_available;
    if (cgroup_available != kUnlimited) avail = std::min(avail, cgroup_available);
    if (avail == 0 || avail <= driver_free) return {driver_free, false};
    return {std::min(avail, total), true};
}

/// Linux `MemAvailable` in bytes, 0 when there is no /proc/meminfo to read (Windows, macOS, a weird container).
inline uint64_t mem_available_bytes() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) break;
    std::fclose(f);
    return (uint64_t) kib * 1024ull;
#else
    return 0;
#endif
}

}   // namespace strata::core::uma_mem
