// tests/core/kv_lazy_test.cpp - unit test for lazy KV host pinning/shrinking (kv_lazy.hpp) and
// registered host-range boundary splitting + lock-free envelope (host_ranges.hpp), on real POSIX reservations.
// No GPU required; uses the host OS page size (4 KiB x86_64, 16 KiB macOS ARM64, 64 KiB ARM64 Linux)
// and also exercises simulated 64 KiB page step arithmetic and non-step-multiple max_context tails.
#define STRATA_HOST_RANGES_NO_GPU 1
#include "strata/core/host_ranges.hpp"
#include "strata/core/kv_lazy.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <vector>

namespace sc = strata::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "kv_lazy_test:%d: FAIL %s\n", __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct Ledger {
    uint64_t pg = sc::kv_lazy_page_size();
    std::map<uintptr_t, uintptr_t> regs;   // begin -> end
    int pins = 0, unpins = 0, fail_at = -1;
    bool pin(uint8_t* p, uint64_t n) {
        const int k = pins++;
        if (k == fail_at) return false;
        const uintptr_t b = reinterpret_cast<uintptr_t>(p), e = b + static_cast<uintptr_t>(n);
        if (n == 0 || b % pg != 0 || n % pg != 0) {
            std::fprintf(stderr, "kv_lazy_test: registration not page-aligned (b=%llu n=%llu pg=%llu)\n",
                         (unsigned long long) b, (unsigned long long) n, (unsigned long long) pg);
            ++g_fail;
            return false;
        }
        auto it = regs.lower_bound(b);
        if ((it != regs.end() && it->first < e) || (it != regs.begin() && std::prev(it)->second > b)) {
            std::fprintf(stderr, "kv_lazy_test: a page registered twice\n");
            ++g_fail;
            return false;
        }
        regs[b] = e;
        return true;
    }
    void unpin(uint8_t* p, uint64_t n) {
        ++unpins;
        auto it = regs.find(reinterpret_cast<uintptr_t>(p));
        if (it == regs.end() || it->second != reinterpret_cast<uintptr_t>(p) + static_cast<uintptr_t>(n)) {
            std::fprintf(stderr, "kv_lazy_test: unregister of unknown registration\n");
            ++g_fail;
            return;
        }
        regs.erase(it);
    }
};

uint8_t pattern(size_t array, uint64_t at) {
    return static_cast<uint8_t>(1 + (array * 7 + at * 131 + at / 4096) % 251);
}

bool ledger_matches(const sc::KvLazy& l, const Ledger& g) {
    size_t n = 0;
    for (const auto& a : l.arrays) {
        int64_t prev = 0;
        for (const int64_t e : l.ends) {
            const uintptr_t at = reinterpret_cast<uintptr_t>(a.first) + static_cast<uintptr_t>(prev) * static_cast<uintptr_t>(a.second);
            const uint64_t len = sc::kv_lazy_reg_bytes(l, a.second, prev, e, g.pg);
            auto it = g.regs.find(at);
            if (it == g.regs.end() || it->second != at + static_cast<uintptr_t>(len)) return false;
            prev = e;
            ++n;
        }
        if (prev != l.done) return false;
    }
    return n == g.regs.size();
}

bool bytes_are(const sc::KvLazy& l, int64_t b, int64_t e, bool want) {
    for (size_t i = 0; i < l.arrays.size(); ++i)
        for (uint64_t at = static_cast<uint64_t>(b) * l.arrays[i].second;
             at < static_cast<uint64_t>(e) * l.arrays[i].second; ++at)
            if (l.arrays[i].first[at] != (want ? pattern(i, at) : 0)) return false;
    return true;
}

size_t resident(const sc::KvLazy& l, int64_t b, int64_t e) {
#ifdef __APPLE__
    using Vec = char;
#else
    using Vec = unsigned char;
#endif
    const uintptr_t pg = static_cast<uintptr_t>(sc::kv_lazy_page_size());
    size_t n = 0;
    for (const auto& a : l.arrays) {
        const uintptr_t lo =
            ((reinterpret_cast<uintptr_t>(a.first) + static_cast<uintptr_t>(b) * static_cast<uintptr_t>(a.second)) + pg - 1) &
            ~(pg - 1);
        const uintptr_t raw_hi =
            reinterpret_cast<uintptr_t>(a.first) + static_cast<uintptr_t>(e) * static_cast<uintptr_t>(a.second);
        const uintptr_t hi = e >= l.pages ? (raw_hi + pg - 1) & ~(pg - 1) : raw_hi & ~(pg - 1);
        if (lo >= hi) continue;
        std::vector<Vec> v(static_cast<size_t>((hi - lo) / pg));
        if (mincore(reinterpret_cast<void*>(lo), static_cast<size_t>(hi - lo), v.data()) != 0) return SIZE_MAX;
        for (const Vec c : v) n += static_cast<size_t>(c & 1);
    }
    return n;
}

void fill(const sc::KvLazy& l, int64_t b, int64_t e) {
    for (size_t i = 0; i < l.arrays.size(); ++i)
        for (uint64_t at = static_cast<uint64_t>(b) * l.arrays[i].second;
             at < static_cast<uint64_t>(e) * l.arrays[i].second; ++at)
            l.arrays[i].first[at] = pattern(i, at);
}

struct Reservation {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    Reservation() = default;
    Reservation(uint8_t* p, size_t b) : ptr(p), bytes(b) {}
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    Reservation& operator=(Reservation&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr && bytes > 0) (void) munmap(ptr, bytes);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    ~Reservation() {
        if (ptr != nullptr && bytes > 0) (void) munmap(ptr, bytes);
    }
};

sc::KvLazy make_copy(std::vector<Reservation>& owned, int64_t pages = 4096) {
    // 3 arrays of different bytes-per-block (mimicking hybrid K8V4: data, scale, Q4) over `pages` blocks x 64 cells.
    const uint64_t pg = sc::kv_lazy_page_size();
    const uint64_t per[3] = {4096, 128, 2304};
    uint64_t total = 0;
    uint64_t offs[3] = {};
    for (int i = 0; i < 3; ++i) {
        total = (total + pg - 1) & ~(pg - 1);
        offs[i] = total;
        total += (static_cast<uint64_t>(pages) * per[i] + pg - 1) & ~(pg - 1);
    }
#ifdef MAP_NORESERVE
    constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
#else
    constexpr int kFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
    void* m = mmap(nullptr, static_cast<size_t>(total), PROT_READ | PROT_WRITE, kFlags, -1, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "kv_lazy_test: mmap failed\n");
        std::exit(2);
    }
    owned.emplace_back(static_cast<uint8_t*>(m), static_cast<size_t>(total));
    sc::KvLazy l;
    l.pages = pages;
    l.page_cells = 64;
    l.base = static_cast<uint8_t*>(m);
    l.alloc_bytes = static_cast<size_t>(total);
    for (int i = 0; i < 3; ++i) l.arrays.push_back({static_cast<uint8_t*>(m) + offs[i], per[i]});
    return l;
}

void test_host_ranges() {
    std::map<uintptr_t, uintptr_t> r;
    r[0x10000] = 0x20000;
    r[0x20000] = 0x35000;
    r[0x50000] = 0x60000;

    // Inside first range, crossing into second range: must stop at 0x20000.
    CHECK(sc::host_range_room(r, 0x18000, 0x10000) == 0x8000);
    // Starting exactly at boundary of second range: stays within second range.
    CHECK(sc::host_range_room(r, 0x20000, 0x20000) == 0x15000);
    // Starting BEFORE first range and crossing into it: must stop at 0x10000.
    CHECK(sc::host_range_room(r, 0x0c000, 0x08000) == 0x4000);
    // Starting in gap between 0x35000 and 0x50000 and crossing into [0x50000, 0x60000): must stop at 0x50000.
    CHECK(sc::host_range_room(r, 0x40000, 0x20000) == 0x10000);
    // Starting past all noted ranges: full transfer allowed.
    CHECK(sc::host_range_room(r, 0x70000, 0x4000) == 0x4000);

    // Lock-free address envelope checks (including wraparound guard).
    CHECK(!sc::host_range_overlaps(0x10000, 0x60000, 0x08000, 0x8000));
    CHECK(sc::host_range_overlaps(0x10000, 0x60000, 0x08000, 0x8001));
    CHECK(!sc::host_range_overlaps(0x10000, 0x60000, 0x60000, 0x4000));
    CHECK(sc::host_range_overlaps(0x10000, 0x60000, 0x5ffff, 0x4000));

    // Registry note/forget updates envelope and clears `any` cleanly back to false once empty.
    const auto* p1 = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x100000));
    const auto* p2 = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x200000));
    CHECK(!sc::host_range_state().any.load());
    sc::note_registered_range(p1, 0x4000);
    sc::note_registered_range(p2, 0x8000);
    CHECK(sc::host_range_state().any.load());
    CHECK(sc::host_range_state().env_lo.load() == 0x100000);
    CHECK(sc::host_range_state().env_hi.load() == 0x208000);
    sc::forget_registered_range(p1);
    CHECK(sc::host_range_state().any.load());
    CHECK(sc::host_range_state().env_lo.load() == 0x200000);
    CHECK(sc::host_range_state().env_hi.load() == 0x208000);
    sc::forget_registered_range(p2);
    CHECK(!sc::host_range_state().any.load());
    CHECK(sc::host_range_state().env_hi.load() == 0);
}

void test_64k_page_step_and_overflow_math() {
    sc::KvLazy l;
    l.pages = 8192;
    l.page_cells = 64;
    l.arrays = {{nullptr, 4096}, {nullptr, 128}, {nullptr, 2304}};
    const int64_t step64k = sc::kv_lazy_step(l, 65536);
    CHECK(step64k >= 128);
    for (const auto& a : l.arrays) CHECK((static_cast<uint64_t>(step64k) * a.second) % 65536 == 0);
    // Overflow-safe capping for extreme `cells`.
    CHECK(sc::kv_lazy_blocks(l, std::numeric_limits<int64_t>::max(), 65536) == l.pages);
    CHECK(sc::kv_lazy_blocks(l, 0, 65536) == step64k);
}

void test_non_step_multiple_pages(std::vector<Reservation>& owned) {
    // Regression test for M1: `pages` not a multiple of `step` (e.g. 160,192 cells = 2503 blocks).
    // Final registration must still be page-aligned (rounded up into array tail slack) and shrink must remap
    // the partial tail page so zero resident pages leak.
    Ledger g;
    auto pin = [&](uint8_t* p, uint64_t n) { return g.pin(p, n); };
    auto unpin = [&](uint8_t* p, uint64_t n) { g.unpin(p, n); };

    sc::KvLazy l = make_copy(owned, 2503);
    const int64_t first = sc::kv_lazy_blocks(l, sc::kKvLazyFirstCells);
    CHECK(sc::kv_lazy_pin(l, sc::kKvLazyFirstCells, pin, unpin));
    CHECK(sc::kv_lazy_pin(l, l.pages * l.page_cells, pin, unpin));
    CHECK(l.done == 2503 && ledger_matches(l, g));
    fill(l, 0, l.done);

    CHECK(sc::kv_lazy_shrink(l, sc::kKvLazyFirstCells, pin, unpin) == 2503 - first);
    CHECK(l.done == first && l.drop_errno == 0 && ledger_matches(l, g));
    CHECK(resident(l, first, 2503) == 0);
    CHECK(bytes_are(l, 0, first, true));
    CHECK(bytes_are(l, first, 2503, false));

    // Full teardown helper clears all registrations cleanly.
    sc::kv_lazy_unpin_all(l, unpin);
    CHECK(l.done == 0 && l.ends.empty() && g.regs.empty());
}
}  // namespace

int main() {
    test_host_ranges();
    test_64k_page_step_and_overflow_math();

    std::vector<Reservation> owned;
    test_non_step_multiple_pages(owned);

    Ledger g;
    auto pin = [&](uint8_t* p, uint64_t n) { return g.pin(p, n); };
    auto unpin = [&](uint8_t* p, uint64_t n) { g.unpin(p, n); };

    sc::KvLazy l = make_copy(owned);
    const int64_t step = sc::kv_lazy_step(l);
    const int64_t first = sc::kv_lazy_blocks(l, sc::kKvLazyFirstCells);
    CHECK(step >= 128 && first >= step);
    CHECK(sc::kv_lazy_pin(l, sc::kKvLazyFirstCells, pin, unpin));
    CHECK(l.done == first && l.ends.size() == 1 && sc::kv_lazy_pinned_cells(l) == first * l.page_cells && ledger_matches(l, g));

    // Grow to 150K cells, fill with known pattern.
    CHECK(sc::kv_lazy_pin(l, 150000, pin, unpin));
    const int64_t long_end = sc::kv_lazy_blocks(l, 150000);
    CHECK(l.done == long_end && l.ends.size() == 2 && ledger_matches(l, g));
    fill(l, 0, l.done);

    // Hysteresis: fewer than two steps to reclaim keeps existing pins.
    CHECK(sc::kv_lazy_shrink(l, 150000 - l.page_cells * step, pin, unpin) == 0 && l.done == long_end && ledger_matches(l, g));

    // Shrink to a point strictly inside the second registration (first + 1 step): must unpin whole and re-pin head.
    const int64_t keep_cells = (first + step) * l.page_cells;
    const int64_t keep = sc::kv_lazy_blocks(l, keep_cells);
    CHECK(keep == first + step && keep + 2 * step <= long_end);
    const int pins0 = g.pins;
    CHECK(sc::kv_lazy_shrink(l, keep_cells, pin, unpin) == long_end - keep);
    CHECK(l.done == keep && g.pins - pins0 == 3 && ledger_matches(l, g));
    CHECK(l.drop_errno == 0 && resident(l, keep, long_end) == 0);
    CHECK(bytes_are(l, 0, keep, true));
    CHECK(bytes_are(l, keep, long_end, false));

    // Grow again to 180K: new registration begins at `keep`, freshly mapped pages read zero.
    CHECK(sc::kv_lazy_pin(l, 180000, pin, unpin));
    const int64_t mid_end = sc::kv_lazy_blocks(l, 180000);
    CHECK(l.done == mid_end && l.ends.size() == 3 && ledger_matches(l, g));
    CHECK(bytes_are(l, 0, keep, true) && bytes_are(l, keep, mid_end, false));
    fill(l, keep, mid_end);

    // Never shrinks below the initial floor (first).
    CHECK(sc::kv_lazy_shrink(l, 100, pin, unpin) == mid_end - first);
    CHECK(l.done == first && l.ends.size() == 1 && ledger_matches(l, g));
    CHECK(bytes_are(l, 0, first, true) && bytes_are(l, first, mid_end, false));

    // Step-by-step growth leaves one registration per step; shrinking to an exact step boundary re-pins nothing.
    for (int64_t c = 1; c <= 6; ++c) CHECK(sc::kv_lazy_pin(l, (first + c * step) * l.page_cells, pin, unpin));
    const int64_t end6 = first + 6 * step;
    CHECK(l.done == end6 && l.ends.size() == 7 && ledger_matches(l, g));
    const int pins1 = g.pins, unpins1 = g.unpins;
    const int64_t cut2 = first + 2 * step;
    CHECK(sc::kv_lazy_shrink(l, cut2 * l.page_cells, pin, unpin) == end6 - cut2);
    CHECK(l.done == cut2 && g.pins == pins1 && g.unpins - unpins1 == 12 && ledger_matches(l, g));

    // Failed pin on array 1 rolls back array 0 and leaves `done` intact.
    g.fail_at = g.pins + 1;
    CHECK(!sc::kv_lazy_pin(l, (cut2 + 3 * step) * l.page_cells, pin, unpin));
    CHECK(l.done == cut2 && ledger_matches(l, g));

    // Failed re-pin of split head during shrink returns -1, rolls `done` back to `cut2`, keeps ledger consistent,
    // and preserves bytes in [cut2, target_keep) while dropping only [target_keep, new_end).
    const int64_t new_end = cut2 + 5 * step;
    const int64_t target_keep = cut2 + 2 * step;
    CHECK(sc::kv_lazy_pin(l, new_end * l.page_cells, pin, unpin) && ledger_matches(l, g));
    fill(l, cut2, new_end);
    g.fail_at = g.pins + 2;
    CHECK(sc::kv_lazy_shrink(l, target_keep * l.page_cells, pin, unpin) == -1);
    CHECK(l.done == cut2 && ledger_matches(l, g));
    CHECK(bytes_are(l, cut2, target_keep, true));
    CHECK(bytes_are(l, target_keep, new_end, false));

    // Remapping held/mlocked pages reclaims them cleanly (simulating ROCm KFD SVM retention across MADV_DONTNEED).
    {
        Ledger mg;
        auto mpin = [&](uint8_t* p, uint64_t n) { return mg.pin(p, n); };
        auto munpin = [&](uint8_t* p, uint64_t n) { mg.unpin(p, n); };
        sc::KvLazy m = make_copy(owned);
        CHECK(sc::kv_lazy_pin(m, 200000, mpin, munpin));
        fill(m, 0, m.done);
        const int64_t end = m.done, cut = sc::kv_lazy_blocks(m, sc::kKvLazyFirstCells);
        if (cut + 2 * step <= end) {
            if (mlock(m.arrays[0].first + static_cast<uint64_t>(cut) * m.arrays[0].second,
                      static_cast<size_t>(sc::kv_lazy_page_size() * 4)) != 0) {
                std::printf("kv_lazy_test: mlock refused (ulimit -l): held-pages case skipped\n");
            } else {
                CHECK(sc::kv_lazy_shrink(m, sc::kKvLazyFirstCells, mpin, munpin) == end - cut && m.drop_errno == 0);
                CHECK(resident(m, cut, end) == 0 && bytes_are(m, 0, cut, true) && bytes_are(m, cut, end, false));
            }
        }
    }

    // Degenerate empty state refuses pin cleanly without dividing by zero.
    {
        sc::KvLazy empty;
        CHECK(!sc::kv_lazy_pin(empty, 16384, pin, unpin));
        CHECK(sc::kv_lazy_pinned_cells(empty) == 0);
    }

    std::printf("kv_lazy_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
