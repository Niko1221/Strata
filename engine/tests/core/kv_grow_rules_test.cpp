// The elastic K/V once the expert cache is known (strata/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the context.
#include "strata/core/kv_grow_rules.hpp"

#include <cstdio>
#include <limits>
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

    // kv_ensure_pick_cold_victim: skip smaller-layer cold.back() corks on heterogeneous packs instead of HoL blocking
    {
        std::vector<KvColdCandidate> cold = {
            {-1000.0f, 10, 500, 1253376},   // hottest tail slot (large, hotter than moving -2000)
            {-4000.0f, 11, 501, 1253376},   // colder large tail slot -> MUST be picked for large moving expert
            {-4500.0f, 12, 502, 1122304},   // colder medium tail slot (too small for 1253376)
            {-5000.0f, 13, 503, 1073152},   // coldest small tail slot (cork at cold.back())
        };
        // Hot large expert (-2000, 1.195 MiB) skips small/medium corks and takes coldest fitting large slot (idx 1)
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -2000.0f, 1253376) == 1);
        // Hot small expert (-2000, 1.023 MiB) still takes the coldest slot at cold.back() (idx 3)
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -2000.0f, 1073152) == 3);
        // Moving expert colder than the only fitting large slot (-4200 < -4000) must NOT displace a hotter expert
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -4200.0f, 1253376) == -1);
        // Moving expert colder than all tail slots -> no move
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -5000.0f, 1073152) == -1);
        // Moving expert larger than every tail slot -> no move
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), 1000.0f, 2097152) == -1);
        // Exact-heat tie prefers tightest fitting slot, never jumps to a hotter tighter slot, and ignores too-small ties
        std::vector<KvColdCandidate> tied = {
            {-4000.0f, 19, 599, 1073152},   // strictly hotter tighter slot: must NOT displace colder fitting group
            {-5000.0f, 20, 600, 1253376},   // colder large slot
            {-5000.0f, 21, 601, 1122304},   // colder tighter fitting slot -> MUST be picked for 1073152
            {-5000.0f, 22, 602, 1048576},   // colder non-fitting small slot interleaved in tie group
        };
        CHECK(kv_ensure_pick_cold_victim(tied.data(), tied.size(), -1000.0f, 1073152) == 2);
        CHECK(kv_ensure_pick_cold_victim(tied.data(), tied.size(), -1000.0f, 1253376) == 1);
        // Equal-heat, equal-room tie keeps highest index so uniform-layer cold.erase() stays O(1) at back
        std::vector<KvColdCandidate> uniform_tied = {
            {-5000.0f, 30, 700, 1253376},
            {-5000.0f, 31, 701, 1253376},
        };
        CHECK(kv_ensure_pick_cold_victim(uniform_tied.data(), uniform_tied.size(), -1000.0f, 1253376) == 1);
        // Null, empty, zero-byte, and NaN heat (both moving_heat and candidate heat) guards
        CHECK(kv_ensure_pick_cold_victim(nullptr, 1, 0.0f, 1073152) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), 0, 0.0f, 1073152) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), 0.0f, 0) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), std::numeric_limits<float>::quiet_NaN(), 1073152) == -1);
        std::vector<KvColdCandidate> nan_cand = {{std::numeric_limits<float>::quiet_NaN(), 40, 800, 1253376}};
        CHECK(kv_ensure_pick_cold_victim(nan_cand.data(), nan_cand.size(), 0.0f, 1073152) == -1);
    }

    // kv_lend_min_first: keep #2090 prompt loans >= kvg_top while [kvg_lo, kvg_top) holds unmapped VMM chunks
    CHECK(kv_lend_min_first(128, false, 400, 1800) == 128);    // static K/V or new-VRAM-only: unchanged
    CHECK(kv_lend_min_first(128, true, 1800, 1800) == 128);    // elastic K/V not grown / fully trimmed: unchanged
    CHECK(kv_lend_min_first(128, true, 1200, 1800) == 1800);   // grown elastic K/V: clamp at kvg_top
    CHECK(kv_lend_min_first(128, true, 32, 64) == 128);        // never relax below lend_keep floor

    // Full remap after a split trim: the three empty slots are too small for the missing experts.
    auto check_full = [](std::vector<int32_t> resident, std::vector<uint64_t> room,
                          std::vector<uint64_t> bytes, size_t count) {
        const auto plan = kv_full_refill(resident, room.size(), [&](int s) { return room.at(s); },
                                        [&](int i) { return bytes.at(i); });
        CHECK(plan.size() == count);
        if (!count) return;
        for (const auto& m : plan) {
            CHECK(resident.at(m.expert) == m.src);
            CHECK(std::find(resident.begin(), resident.end(), m.dst) == resident.end());
            CHECK(bytes.at(m.expert) <= room.at(m.dst));
            resident.at(m.expert) = m.dst;
        }
        std::sort(resident.begin(), resident.end());
        for (size_t i = 0; i < resident.size(); ++i) CHECK(resident[i] == (int32_t) i);
    };
    check_full({3, 4, 5, -1, -1, -1}, {2, 2, 2, 3, 3, 3}, {2, 2, 2, 3, 3, 3}, 6);
    check_full({1, 2, -1}, {2, 3, 4}, {2, 3, 4}, 3);  // two moves before one reload
    check_full({1, -1}, {3, 3}, {3, 3}, 1);
    check_full({0, 1}, {2, 3}, {2, 3}, 0);
    check_full({0, -1}, {2}, {2, 3}, 0);  // smaller cache
    check_full({1, -1}, {1, 3}, {2, 3}, 0);  // no feasible move
    check_full({1, 1, -1}, {2, 2, 3}, {2, 2, 3}, 0);  // duplicate owner
    check_full({2, -1}, {1, 3}, {1, 3}, 0);  // invalid source
    check_full({1, -1}, {2, 3}, {0, 3}, 0);  // invalid blob
    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}
