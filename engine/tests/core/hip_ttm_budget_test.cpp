#include "strata/core/hip_ttm_budget.hpp"

#include <cstdio>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            ++g_failed;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        }                                                                                \
    } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;

    // 32 GB RAM box (~30 GiB usable) -> default ttm.pages_limit = 15 GiB = 3,932,160 4 KiB pages
    const uint64_t pages_15g = (15ull * GiB) / 4096ull;
    const uint64_t total_cap = hip_ttm_total_cap_bytes(pages_15g);
    CHECK(total_cap > 12ull * GiB && total_cap < 13ull * GiB);  // ~12.75 GiB

    // No host KV pinned: full 85% cap remains available.
    CHECK(hip_ttm_remaining_pin_bytes(pages_15g, 0) == total_cap);

    // #11266: 1M ctx int8 KV (~10.6 GiB pinned) leaves ~2.15 GiB for expert pinning instead of 12.75 GiB.
    const uint64_t kv_1m = static_cast<uint64_t>(10.6 * static_cast<double>(GiB));
    const uint64_t rem = hip_ttm_remaining_pin_bytes(pages_15g, kv_1m);
    CHECK(rem > 2ull * GiB && rem < 2300ull * 1024ull * 1024ull);

    // Host KV >= 85% cap: remaining budget saturates cleanly to 0 (no underflow).
    CHECK(hip_ttm_remaining_pin_bytes(pages_15g, total_cap) == 0);
    CHECK(hip_ttm_remaining_pin_bytes(pages_15g, total_cap + 4ull * GiB) == 0);

    // Invalid / zero ttm_pages returns 0.
    CHECK(hip_ttm_total_cap_bytes(0) == 0);
    CHECK(hip_ttm_remaining_pin_bytes(0, 0) == 0);

    // Shared atomic tracker sanity.
    hip_ttm_kv_pinned_bytes().store(0, std::memory_order_relaxed);
    hip_ttm_kv_pinned_bytes().fetch_add(kv_1m, std::memory_order_relaxed);
    CHECK(hip_ttm_kv_pinned_bytes().load(std::memory_order_relaxed) == kv_1m);
    hip_ttm_kv_pinned_bytes().store(0, std::memory_order_relaxed);

    std::printf("hip_ttm_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
