// Host unit test for STRATA_PARK_ASYNC pinned staging step-down (strata/core/park_async_stage.hpp).
#include "strata/core/park_async_stage.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(x) check(static_cast<bool>(x), #x, __LINE__)

struct FakePinnedAllocator {
    size_t budget_bytes = 0;
    size_t max_single_bytes = SIZE_MAX;
    size_t used_bytes = 0;
    int alloc_calls = 0;
    int free_calls = 0;
    int double_frees = 0;
    std::map<void*, size_t> live;

    bool alloc(void** out, size_t bytes) {
        ++alloc_calls;
        *out = nullptr;
        if (bytes == 0 || bytes > max_single_bytes || used_bytes + bytes > budget_bytes) return false;
        void* p = std::malloc(bytes);
        if (p == nullptr) return false;
        used_bytes += bytes;
        live[p] = bytes;
        *out = p;
        return true;
    }

    void free_ptr(void* p) {
        ++free_calls;
        auto it = live.find(p);
        if (it == live.end()) {
            ++double_frees;
            return;
        }
        used_bytes -= it->second;
        live.erase(it);
        std::free(p);
    }

    void release_pair(void* (&host)[2]) {
        if (host[0]) free_ptr(host[0]);
        if (host[1]) free_ptr(host[1]);
        host[0] = host[1] = nullptr;
    }
};

void test_stepdown_ladder_and_budgets() {
    constexpr size_t kKiB = 1024;
    constexpr size_t kMiB = 1024 * kKiB;

    // Default ladder is strictly descending: 4 MiB -> 2 MiB -> 1 MiB -> 512 KiB.
    CHECK(kParkAsyncPieceSizes.size() == 4);
    CHECK(kParkAsyncPieceSizes[0] == 4 * kMiB);
    CHECK(kParkAsyncPieceSizes[1] == 2 * kMiB);
    CHECK(kParkAsyncPieceSizes[2] == 1 * kMiB);
    CHECK(kParkAsyncPieceSizes[3] == 512 * kKiB);

    struct Case {
        size_t budget;
        size_t max_single;
        bool expect_ok;
        size_t expect_piece;
    };
    const Case cases[] = {
        {64 * kMiB, SIZE_MAX, true, 4 * kMiB},           // plentiful -> default 4 MiB
        {8 * kMiB, SIZE_MAX, true, 4 * kMiB},            // exact 2 x 4 MiB
        {7 * kMiB, SIZE_MAX, true, 2 * kMiB},            // first 4 MiB succeeds, second fails -> frees first, gets 2 x 2 MiB
        {4 * kMiB, SIZE_MAX, true, 2 * kMiB},            // exact 2 x 2 MiB
        {3 * kMiB, SIZE_MAX, true, 1 * kMiB},            // first 2 MiB succeeds, second fails -> frees first, gets 2 x 1 MiB
        {2 * kMiB, SIZE_MAX, true, 1 * kMiB},            // exact 2 x 1 MiB
        {1536 * kKiB, SIZE_MAX, true, 512 * kKiB},       // first 1 MiB succeeds, second fails -> gets 2 x 512 KiB
        {1024 * kKiB, SIZE_MAX, true, 512 * kKiB},       // exact 2 x 512 KiB
        {1023 * kKiB, SIZE_MAX, false, 0},               // just below 2 x 512 KiB -> clean failure, 0 leaks
        {512 * kKiB, SIZE_MAX, false, 0},                // only one 512 KiB fits -> freed cleanly, returns false
        {0, SIZE_MAX, false, 0},                         // zero budget -> returns false
        {64 * kMiB, 1 * kMiB, true, 1 * kMiB},           // single-block cap -> steps down to 1 MiB
        {64 * kMiB, 512 * kKiB, true, 512 * kKiB},       // single-block cap -> steps down to 512 KiB
        {64 * kMiB, 256 * kKiB, false, 0},               // below floor -> returns false
    };

    for (const Case& c : cases) {
        FakePinnedAllocator fa;
        fa.budget_bytes = c.budget;
        fa.max_single_bytes = c.max_single;
        void* host[2] = {reinterpret_cast<void*>(0x1), reinterpret_cast<void*>(0x2)};
        size_t piece = 999;
        const bool ok = allocate_park_async_host_pair(
            host, piece,
            [&](void** p, size_t n) { return fa.alloc(p, n); },
            [&](void* p) { fa.free_ptr(p); });
        CHECK(ok == c.expect_ok);
        CHECK(piece == c.expect_piece);
        CHECK(fa.double_frees == 0);
        if (c.expect_ok) {
            CHECK(host[0] != nullptr);
            CHECK(host[1] != nullptr);
            CHECK(host[0] != host[1]);
            CHECK(fa.live.size() == 2);
            CHECK(fa.used_bytes == 2 * c.expect_piece);
            if (c.budget >= 8 * kMiB && c.max_single >= 4 * kMiB) {
                // Fast default path makes only 2 allocations and 0 frees.
                CHECK(fa.alloc_calls == 2);
                CHECK(fa.free_calls == 0);
            }
            fa.release_pair(host);
        } else {
            CHECK(host[0] == nullptr);
            CHECK(host[1] == nullptr);
            CHECK(fa.live.empty());
            CHECK(fa.used_bytes == 0);
        }
        CHECK(fa.live.empty());
        CHECK(fa.used_bytes == 0);
    }
}

void test_defensive_broken_allocator_cleanup() {
    int freed = 0;
    void* sentinel = reinterpret_cast<void*>(0x1234);
    void* host[2] = {nullptr, nullptr};
    size_t piece = 0;
    // Allocator writes a non-null pointer yet returns false: helper must free it and not leak.
    const bool ok = allocate_park_async_host_pair(
        host, piece,
        [&](void** p, size_t) {
            *p = sentinel;
            return false;
        },
        [&](void* p) {
            CHECK(p == sentinel);
            ++freed;
        });
    CHECK(!ok);
    CHECK(host[0] == nullptr && host[1] == nullptr && piece == 0);
    CHECK(freed == static_cast<int>(kParkAsyncPieceSizes.size()));
}

void test_double_buffered_chunk_copy_for_every_stepdown_size() {
    // Mirrors conversation_park_async_launch()'s double-buffered chunk loop across all 4 piece sizes,
    // verifying byte-exact identity for empty, sub-piece, boundary, and multi-piece items.
    constexpr size_t kKiB = 1024;
    constexpr size_t kMiB = 1024 * kKiB;
    const size_t item_sizes[] = {0, 1, 512 * kKiB - 1, 512 * kKiB, 512 * kKiB + 1, 1536 * kKiB + 7, 4 * kMiB + 19};
    size_t total_stage = 0;
    for (size_t n : item_sizes) total_stage += n;

    std::vector<uint8_t> stage(total_stage);
    for (size_t i = 0; i < stage.size(); ++i) stage[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);

    for (const size_t piece_cap : kParkAsyncPieceSizes) {
        FakePinnedAllocator fa;
        fa.budget_bytes = 2 * piece_cap;
        void* host[2] = {nullptr, nullptr};
        size_t piece_bytes = 0;
        CHECK(allocate_park_async_host_pair(
            host, piece_bytes,
            [&](void** p, size_t n) { return fa.alloc(p, n); },
            [&](void* p) { fa.free_ptr(p); }));
        CHECK(piece_bytes == piece_cap);

        std::vector<std::vector<uint8_t>> dsts;
        struct Item { uint8_t* dst; size_t n, at; };
        std::vector<Item> items;
        size_t off = 0;
        for (size_t n : item_sizes) {
            dsts.emplace_back(n, 0xA5);
            items.push_back({dsts.back().data(), n, off});
            off += n;
        }

        struct Piece { uint8_t* dst; size_t n; };
        Piece held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr) return;
            std::memcpy(held[k].dst, host[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const auto& it : items) {
            for (size_t o = 0; o < it.n; o += piece_bytes) {
                const size_t n = std::min(piece_bytes, it.n - o);
                land(b);
                std::memcpy(host[b], stage.data() + it.at + o, n);
                held[b] = {it.dst + o, n};
                b ^= 1;
            }
        }
        land(b);
        land(b ^ 1);

        for (size_t i = 0; i < items.size(); ++i) {
            if (items[i].n == 0) continue;
            CHECK(std::memcmp(dsts[i].data(), stage.data() + items[i].at, items[i].n) == 0);
        }
        fa.release_pair(host);
        CHECK(fa.live.empty());
    }
}

}  // namespace

int main() {
    test_stepdown_ladder_and_budgets();
    test_defensive_broken_allocator_cleanup();
    test_double_buffered_chunk_copy_for_every_stepdown_size();
    if (g_failed != 0) {
        std::fprintf(stderr, "park_async_stage_test: %d of %d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("park_async_stage_test: %d checks passed\n", g_checks);
    return 0;
}
