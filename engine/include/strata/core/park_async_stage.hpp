// include/strata/core/park_async_stage.hpp - step-down allocation of the two pinned host bounce buffers used by
// STRATA_PARK_ASYNC (conversation_snapshot.cpp).
//
// Under tight page-locked memory limits (such as the Windows WDDM shared-memory ceiling after expert-arena pinning),
// requesting 2 x 4 MiB pinned bounce buffers can fail even when smaller pinned buffers succeed.  Stepping down
// 4 MiB -> 2 MiB -> 1 MiB -> 512 KiB keeps asynchronous K/V parking active instead of dropping back to synchronous
// copies; when even 2 x 512 KiB is refused, both pointers remain null and the caller falls back cleanly.
#pragma once

#include <array>
#include <cstddef>

namespace strata::core {

inline constexpr std::array<size_t, 4> kParkAsyncPieceSizes = {
    (size_t) 4 << 20,    // 4 MiB (default)
    (size_t) 2 << 20,    // 2 MiB
    (size_t) 1 << 20,    // 1 MiB
    (size_t) 512 << 10,  // 512 KiB
};

/// Allocates a pair of pinned host bounce buffers at the largest size in `kParkAsyncPieceSizes` where both succeed.
/// `alloc_fn(void** ptr, size_t bytes)` returns true on success (writing a non-null `*ptr`).
/// `free_fn(void* ptr)` frees a single buffer on partial failure.
/// On success sets `host[0]`, `host[1]`, and `piece_bytes` (> 0) and returns true.
/// On failure leaves `host[0] = host[1] = nullptr`, `piece_bytes = 0`, and returns false with no leaks.
template <typename AllocFn, typename FreeFn>
inline bool allocate_park_async_host_pair(void* (&host)[2], size_t& piece_bytes,
                                          AllocFn&& alloc_fn, FreeFn&& free_fn) {
    host[0] = nullptr;
    host[1] = nullptr;
    piece_bytes = 0;
    for (const size_t piece : kParkAsyncPieceSizes) {
        void* p0 = nullptr;
        if (!alloc_fn(&p0, piece) || p0 == nullptr) {
            if (p0 != nullptr) free_fn(p0);
            continue;
        }
        void* p1 = nullptr;
        if (!alloc_fn(&p1, piece) || p1 == nullptr) {
            if (p1 != nullptr) free_fn(p1);
            free_fn(p0);
            continue;
        }
        host[0] = p0;
        host[1] = p1;
        piece_bytes = piece;
        return true;
    }
    return false;
}

}  // namespace strata::core
