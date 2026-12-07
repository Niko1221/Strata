// The elastic K/V once the expert cache is known (strata/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the context.
#include "strata/core/kv_grow_rules.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    // pools not elastic (no --kv-grow, or it was turned off at init): nothing to grow
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).on);
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).from_cache);
    // every condition met: grows from the cache's slots
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).on);
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).from_cache);
    // the refused states: the pools are elastic, so the K/V still grows (new VRAM), the cache gives nothing
    const KvGrowStart floor_hit = kv_grow_start(true, true, true, true, 128, 128);   // --expert-cache 100 -> 128 slots
    CHECK(floor_hit.on && !floor_hit.from_cache);
    CHECK(kv_grow_start(true, true, true, true, 0, 128).on);   // a loan that starts at slot 0
    CHECK(!kv_grow_start(true, true, true, true, 0, 128).from_cache);
    CHECK(kv_grow_start(true, false, true, true, 9000, 128).on);   // no VMM range for the cache
    CHECK(!kv_grow_start(true, false, true, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, false, true, 9000, 128).on);   // no residency table
    CHECK(!kv_grow_start(true, true, false, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, false, 9000, 128).on);   // no expert source
    CHECK(!kv_grow_start(true, true, true, false, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, true, 129, 128).from_cache);   // one slot above the floor
    // the grow target: whole steps, covering the request, at most the context (never a smaller context)
    CHECK(kv_grow_target(20256, 8192, 131072) == 24576);
    CHECK(kv_grow_target(16384, 8192, 131072) == 16384);
    CHECK(kv_grow_target(16385, 8192, 131072) == 24576);
    CHECK(kv_grow_target(1, 8192, 131072) == 8192);
    CHECK(kv_grow_target(130000, 8192, 131072) == 131072);
    CHECK(kv_grow_target(131072 + 256, 8192, 131072) == 131072);
    for (int64_t c = 1; c <= 131072; c += 997) {
        const int64_t t = kv_grow_target(c, 8192, 131072);
        CHECK(t >= c && t <= 131072 && t % 8192 == 0);
    }
    for (int64_t c = 1; c <= 100000; c += 991) CHECK(kv_grow_target(c, 8192, 100000) >= c);
    // the refill: every slot gets back the expert it lost (the cache is whole again)
    {
        const std::vector<uint64_t> bytes = {100, 100, 200, 200};
        std::vector<char> res = {1, 0, 1, 0};   // experts 1 and 3 were given up
        const auto p = kv_refill_plan({3, 1}, {200, 100}, res, bytes, {0, 1, 2, 3});
        CHECK(p.size() == 2 && p[0] == 3 && p[1] == 1);
    }
    // the dropped-candidate case: the hottest missing expert is too big for the first slot and must still go into
    // the second (a single forward walk over the profile placed only the small one)
    {
        const std::vector<uint64_t> bytes = {200, 100};
        const auto p = kv_refill_plan({-1, -1}, {100, 200}, {0, 0}, bytes, {0, 1});
        CHECK(p.size() == 2 && p[0] == 1 && p[1] == 0);
    }
    // a lost expert that is resident again (or does not fit) is not placed twice; the slot takes the hottest missing one
    {
        const auto p = kv_refill_plan({0, 0}, {100, 100}, {0, 0, 1}, {100, 100, 100}, {2, 0, 1});
        CHECK(p.size() == 2 && p[0] == 0 && p[1] == 1);
    }
    // more slots than missing experts: the rest stay empty
    {
        const auto p = kv_refill_plan({}, {100, 100, 100}, {1, 0}, {100, 100}, {0, 1});
        CHECK(p.size() == 3 && p[0] == 1 && p[1] == -1 && p[2] == -1);
    }
    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}
