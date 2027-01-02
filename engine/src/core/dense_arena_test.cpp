#include "strata/core/dense_arena.hpp"
#include <cstdio>
#include <cstdlib>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    std::printf("dense_arena_test\n");
    check(!dense_arena_enabled(nullptr), "unset env keeps per-matrix cudaMalloc");
    check(!dense_arena_enabled(""), "empty env keeps per-matrix cudaMalloc");
    check(!dense_arena_enabled("0"), "0 env keeps per-matrix cudaMalloc");
    check(dense_arena_enabled("1"), "1 env enables contiguous NativeDense arena");
    check(dense_arena_enabled_or_default(nullptr, true), "unset env follows default_on=true");
    check(dense_arena_enabled_or_default("", true), "empty env follows default_on=true");
    check(!dense_arena_enabled_or_default("0", true), "0 env disables even when default_on=true");
    check(dense_arena_enabled_or_default("1", false), "1 env enables even when default_on=false");

    check(dense_arena_align_up(0) == 0, "align_up(0) == 0");
    check(dense_arena_align_up(1) == 256, "align_up(1) == 256");
    check(dense_arena_align_up(256) == 256, "align_up(256) == 256");
    check(dense_arena_align_up(257) == 512, "align_up(257) == 512");
    check(dense_arena_align_up(UINT64_MAX) == 0, "align_up overflow returns 0");

    // 497 projections averaging ~3.6 MiB: 1 single 2 MiB granule rounding vs hundreds of per-matrix granules
    DenseArena a;
    uint64_t per_matrix_granules = 0;
    const uint64_t g2m = 2ull << 20;
    for (int i = 0; i < 400; ++i) {
        const uint64_t sz = 4456448;  // ~4.25 MiB (rounds to 6 MiB individually -> 1.75 MiB waste each)
        if (i == 0) check(a.plan_add(sz), "plan_add first 4.25 MiB projection");
        else a.plan_add(sz);
        per_matrix_granules += ((sz + g2m - 1) / g2m) * g2m;
    }
    const uint64_t single_slab = dense_arena_granule_bytes(a.cap);
    check(a.count == 400, "plan tracked all 400 matrices");
    check(per_matrix_granules - single_slab > (600ull << 20), "single slab eliminates >600 MiB of 2 MiB granule slack");

    // Carving produces non-overlapping 256-byte aligned pointers within capacity
    DenseArena c;
    check(c.plan_add(100) && c.plan_add(512) && c.plan_add(300), "plan 3 small tensors");
    check(c.cap == 256 + 512 + 512, "exact aligned capacity 1280 B");
    alignas(256) uint8_t buf[2048] = {};
    c.bind(buf);
    void* p0 = c.carve(100);
    void* p1 = c.carve(512);
    void* p2 = c.carve(300);
    void* p3 = c.carve(1);
    check(p0 == buf, "first slice starts at base");
    check(p1 == buf + 256, "second slice is 256 B aligned");
    check(p2 == buf + 768, "third slice is 256 B aligned");
    check(p3 == nullptr, "carve past capacity returns nullptr");
    check(c.used == c.cap, "exact capacity consumed");

    if (fails) {
        std::printf("dense_arena_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("dense_arena_test: all passed\n");
    return 0;
}
