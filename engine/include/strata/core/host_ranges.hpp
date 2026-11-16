#pragma once
// include/strata/core/host_ranges.hpp - host memory registered in pieces, and async copies that never span two ranges.
//
// STRATA_KV_HOST_LAZY=1 (src/core/layer.cpp) registers a streamed state's KV host copy in incremental steps, each a
// separate cudaHostRegister / hipHostRegister range. HIP refuses a single hipMemcpyAsync whose host side spans two
// separate registrations ("invalid argument", in both directions); splitting at every noted range boundary avoids that
// while adding zero overhead on the default path (one relaxed/acquire load of `any` when nothing is noted).
//
// Header-only with a single C++17 inline process-wide registry so strata_core, strata_kernels, strata_engine, Metal,
// and standalone parity binaries share one table without introducing static library link cycles.
//
// Adapted from dzubakin/strata-scoria (MIT), fixing boundary splits when a transfer begins before a noted range and
// clearing `any` once all ranges are forgotten.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <mutex>

#ifndef STRATA_HOST_RANGES_NO_GPU
#include <cuda_runtime.h>
#endif

namespace strata::core {

struct HostRangeState {
    std::mutex mu;
    std::map<uintptr_t, uintptr_t> ranges;   // begin -> end (non-overlapping noted registrations)
    std::atomic<bool> any{false};
};

inline HostRangeState& host_range_state() {
    static HostRangeState s;
    return s;
}

/// Largest prefix of [p, p + bytes) that neither crosses out of nor crosses into any range in `ranges`.
/// Pure helper (tested without a GPU in tests/core/kv_lazy_test.cpp).
inline size_t host_range_room(const std::map<uintptr_t, uintptr_t>& ranges, uintptr_t p, size_t bytes) {
    if (bytes == 0 || ranges.empty()) return bytes;
    const auto next = ranges.upper_bound(p);
    if (next != ranges.begin()) {
        const auto prev = std::prev(next);
        if (p < prev->second) {
            const uintptr_t rem = prev->second - p;
            return rem < bytes ? static_cast<size_t>(rem) : bytes;
        }
    }
    if (next != ranges.end()) {
        const uintptr_t gap = next->first - p;
        return gap < bytes ? static_cast<size_t>(gap) : bytes;
    }
    return bytes;
}

/// Note one registered host range [begin, begin + bytes).
inline void note_registered_range(const void* begin, size_t bytes) {
    if (begin == nullptr || bytes == 0) return;
    auto& s = host_range_state();
    std::lock_guard<std::mutex> lk(s.mu);
    const uintptr_t b = reinterpret_cast<uintptr_t>(begin);
    s.ranges[b] = b + bytes;
    s.any.store(true, std::memory_order_release);
}

/// Forget the registered range noted at `begin` (unregistered by STRATA_KV_HOST_SHRINK=1).
inline void forget_registered_range(const void* begin) {
    if (begin == nullptr) return;
    auto& s = host_range_state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.ranges.erase(reinterpret_cast<uintptr_t>(begin));
    s.any.store(!s.ranges.empty(), std::memory_order_release);
}

#ifndef STRATA_HOST_RANGES_NO_GPU
/// cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream) split into pieces that each stay inside at most one
/// noted range on both source and destination. With no range noted (the default path) this is one plain call.
inline cudaError_t copy_split_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    auto& st = host_range_state();
    if (!st.any.load(std::memory_order_acquire))
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    auto* d = static_cast<uint8_t*>(dst);
    auto* s = static_cast<const uint8_t*>(src);
    while (bytes > 0) {
        size_t n = bytes;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            n = std::min(host_range_room(st.ranges, reinterpret_cast<uintptr_t>(s), n),
                         host_range_room(st.ranges, reinterpret_cast<uintptr_t>(d), n));
        }
        if (n == 0) n = bytes;   // defensive guard against any degenerate zero step
        const cudaError_t e = cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, stream);
        if (e != cudaSuccess) return e;
        d += n;
        s += n;
        bytes -= n;
    }
    return cudaSuccess;
}
#endif

}  // namespace strata::core
