#pragma once
// include/strata/core/kv_lazy.hpp - lazy pinning and shrinking of streamed K/V host copies
// (STRATA_KV_HOST_LAZY=1, STRATA_KV_HOST_SHRINK=1, src/core/layer.cpp).
//
// A streamed QSA state's host copy is reserved whole (anonymous mmap, untouched) and registered with the GPU in
// page-aligned steps as far as requests actually reach, so resident RAM follows active context rather than max_context.
// Each array starts on an OS page boundary. A step is at least 8,192 cells and an exact multiple of the OS page size in
// every array, so no page is registered twice and every registration begins on a page boundary (works on 4 KiB x86_64,
// 16 KiB Apple Silicon, and 64 KiB ARM64 kernels).
//
// kv_lazy_shrink unregisters steps past a shorter conversation and remaps the dropped pages afresh with MAP_FIXED
// anonymous memory instead of MADV_DONTNEED: ROCm HIP keeps a KFD SVM range across hipHostUnregister and faults
// MADV_DONTNEED pages back in within milliseconds, whereas a fresh mapping ends the SVM range cleanly.
//
// Adapted from dzubakin/strata-scoria (MIT) with host page-size generality and failure-path hardening.
// Pure bookkeeping + POSIX mapping; tested without a GPU in tests/core/kv_lazy_test.cpp.

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

/// Minimum cells pinned at state initialization and the floor below which kv_lazy_shrink never shrinks.
constexpr int64_t kKvLazyFirstCells = 16384;

/// Host OS virtual-memory page size in bytes (4096 on x86_64 Linux, 16384 on macOS ARM64, 65536 on 64K ARM64 Linux).
inline uint64_t kv_lazy_page_size() {
#ifndef _WIN32
    static const uint64_t pg = [] {
        const long v = sysconf(_SC_PAGESIZE);
        return v > 0 ? static_cast<uint64_t>(v) : 4096ull;
    }();
    return pg;
#else
    return 4096ull;
#endif
}

struct KvLazy {
    std::vector<std::pair<uint8_t*, uint64_t>> arrays;   // each array's base pointer and bytes per block
    std::vector<int64_t> ends;                           // each registration's end block, ascending (first starts at 0)
    int64_t done = 0, pages = 0, page_cells = 0;         // blocks pinned, total blocks, cells per block
    int drop_errno = 0;                                  // last shrink's remap errno (0 = all dropped cleanly)
};

/// Registers [p, p + n) for the GPU (and notes it for split async copies); false means nothing remained registered.
using KvLazyPin = std::function<bool(uint8_t* p, uint64_t n)>;
/// Unregisters [p, p + n), which one KvLazyPin call registered whole (and forgets its range note).
using KvLazyUnpin = std::function<void(uint8_t* p, uint64_t n)>;

/// Cells currently covered by pinned host registrations.
inline int64_t kv_lazy_pinned_cells(const KvLazy& l) {
    return l.done > 0 && l.page_cells > 0 ? l.done * l.page_cells : 0;
}

/// Blocks in one registration step: at least 8,192 cells and an exact multiple of `page_bytes` in every array.
inline int64_t kv_lazy_step(const KvLazy& l, uint64_t page_bytes = kv_lazy_page_size()) {
    if (l.page_cells <= 0) return 1;
    const uint64_t pg = page_bytes > 0 ? page_bytes : 4096ull;
    int64_t unit = 1;
    for (const auto& a : l.arrays) {
        if (a.second == 0) continue;
        const uint64_t blocks_per_page = pg / std::gcd(pg, a.second);
        unit = std::lcm(unit, static_cast<int64_t>(blocks_per_page));
    }
    const int64_t min_blocks = (8192 + l.page_cells - 1) / l.page_cells;
    return unit * ((min_blocks + unit - 1) / unit);
}

/// Blocks needed to hold `cells` cells: rounded up to whole steps, capped at `l.pages`.
inline int64_t kv_lazy_blocks(const KvLazy& l, int64_t cells, uint64_t page_bytes = kv_lazy_page_size()) {
    if (l.pages <= 0 || l.page_cells <= 0) return 0;
    const int64_t step = kv_lazy_step(l, page_bytes);
    const int64_t need = cells > 0 ? (cells + l.page_cells - 1) / l.page_cells : 1;
    return std::min(l.pages, ((need + step - 1) / step) * step);
}

/// Pins the copy up to `cells` (whole steps): one registration per array for [done, want).
/// On failure, rolls back every registration made during this call and leaves `done` unchanged.
inline bool kv_lazy_pin(KvLazy& l, int64_t cells, const KvLazyPin& pin, const KvLazyUnpin& unpin,
                        uint64_t page_bytes = kv_lazy_page_size()) {
    if (l.arrays.empty() || l.pages <= 0 || l.page_cells <= 0) return false;
    const int64_t want = kv_lazy_blocks(l, cells, page_bytes);
    if (want <= l.done) return true;
    for (size_t i = 0; i < l.arrays.size(); ++i) {
        const auto& a = l.arrays[i];
        if (pin(a.first + static_cast<uint64_t>(l.done) * a.second, static_cast<uint64_t>(want - l.done) * a.second))
            continue;
        for (size_t j = 0; j < i; ++j)
            unpin(l.arrays[j].first + static_cast<uint64_t>(l.done) * l.arrays[j].second,
                  static_cast<uint64_t>(want - l.done) * l.arrays[j].second);
        return false;
    }
    l.ends.push_back(want);
    l.done = want;
    return true;
}

/// Target end block after shrinking to `cells`: at least kKvLazyFirstCells, and unchanged unless at least two steps
/// would be reclaimed (hysteresis so similarly sized turns keep their registrations).
inline int64_t kv_lazy_keep(const KvLazy& l, int64_t cells, uint64_t page_bytes = kv_lazy_page_size()) {
    const int64_t keep = kv_lazy_blocks(l, std::max<int64_t>(cells, kKvLazyFirstCells), page_bytes);
    return keep + 2 * kv_lazy_step(l, page_bytes) <= l.done ? keep : l.done;
}

/// Remaps whole OS pages in blocks [b, e) of every array afresh (anonymous private, zero on next touch).
/// Only call on pages held by no GPU registration. Returns 0, or the first errno on MAP_FAILED.
inline int kv_lazy_drop(const KvLazy& l, int64_t b, int64_t e, uint64_t page_bytes = kv_lazy_page_size()) {
    int err = 0;
#ifndef _WIN32
    if (b >= e) return 0;
    const uintptr_t pg = static_cast<uintptr_t>(page_bytes > 0 ? page_bytes : kv_lazy_page_size());
#ifdef MAP_NORESERVE
    constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED;
#else
    constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
#endif
    for (const auto& a : l.arrays) {
        const uintptr_t lo =
            ((reinterpret_cast<uintptr_t>(a.first) + static_cast<uintptr_t>(b) * static_cast<uintptr_t>(a.second)) + pg - 1) /
            pg * pg;
        const uintptr_t hi =
            (reinterpret_cast<uintptr_t>(a.first) + static_cast<uintptr_t>(e) * static_cast<uintptr_t>(a.second)) / pg * pg;
        if (lo >= hi) continue;
        void* m = mmap(reinterpret_cast<void*>(lo), static_cast<size_t>(hi - lo), PROT_READ | PROT_WRITE, kFlags, -1, 0);
        if (m == MAP_FAILED && err == 0) err = errno;
    }
#else
    (void) l;
    (void) b;
    (void) e;
    (void) page_bytes;
#endif
    return err;
}

/// Reclaims pinned blocks past kv_lazy_keep(cells):
///   - registrations wholly past `keep` are unregistered;
///   - if a registration spans `keep` ([b, e) with b < keep < e), it is unregistered whole and its head [b, keep) is
///     re-registered (retaining its contents);
///   - pages in [keep, was) are remapped afresh (result stored in `l.drop_errno`).
/// Call only when every device that can read/write the copy is synchronized and quiet.
/// Returns blocks reclaimed (>= 0), or -1 if re-registering [b, keep) failed (in which case `l.done` is rolled back
/// to `b`, only [keep, was) is dropped so [b, keep) bytes remain intact, and the caller must abort cleanly).
inline int64_t kv_lazy_shrink(KvLazy& l, int64_t cells, const KvLazyPin& pin, const KvLazyUnpin& unpin,
                              uint64_t page_bytes = kv_lazy_page_size()) {
    const int64_t keep = kv_lazy_keep(l, cells, page_bytes), was = l.done;
    l.drop_errno = 0;
    if (keep >= was) return 0;
    auto start = [&] { return l.ends.size() > 1 ? l.ends[l.ends.size() - 2] : static_cast<int64_t>(0); };
    auto unpin_all = [&](int64_t b, int64_t e) {
        for (const auto& a : l.arrays)
            unpin(a.first + static_cast<uint64_t>(b) * a.second, static_cast<uint64_t>(e - b) * a.second);
    };
    while (!l.ends.empty() && start() >= keep) {
        unpin_all(start(), l.ends.back());
        l.ends.pop_back();
    }
    if (!l.ends.empty() && l.ends.back() > keep) {
        const int64_t b = start();
        unpin_all(b, l.ends.back());
        for (size_t i = 0; i < l.arrays.size(); ++i) {
            const auto& a = l.arrays[i];
            if (pin(a.first + static_cast<uint64_t>(b) * a.second, static_cast<uint64_t>(keep - b) * a.second))
                continue;
            for (size_t j = 0; j < i; ++j)
                unpin(l.arrays[j].first + static_cast<uint64_t>(b) * l.arrays[j].second,
                      static_cast<uint64_t>(keep - b) * l.arrays[j].second);
            l.ends.pop_back();
            l.done = b;
            l.drop_errno = kv_lazy_drop(l, keep, was, page_bytes);
            return -1;
        }
        l.ends.back() = keep;
    }
    l.done = keep;
    l.drop_errno = kv_lazy_drop(l, keep, was, page_bytes);
    return was - keep;
}

}  // namespace strata::core
