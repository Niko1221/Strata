// src/core/pin_by_need_cap_test.cpp - PinnedArena::ByNeed cap resolution and log formatting (#7714, no GPU needed).
#include "strata/core/pin_by_need_cap.hpp"
#include "strata/core/pinned.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void test_tier_ranges() {
    using strata::core::PinnedArena;
    using Ranges = std::vector<std::pair<uint64_t, uint64_t>>;
    constexpr uint64_t chunk = 256ull << 20, page = 4096;
    PinnedArena::ByNeed plan;
    CHECK(plan.tier_ranges(0).empty());
    plan.blob_ends = {page, chunk, chunk + page, chunk + 2 * page, chunk + 3 * page};
    plan.tier0_count = 3;
    CHECK(plan.tier_ranges(page - 1).empty());
    CHECK((plan.tier_ranges(chunk - 1) == Ranges{{0, page}}));
    CHECK((plan.tier_ranges(chunk) == Ranges{{0, chunk}}));
    CHECK((plan.tier_ranges(chunk + 3 * page - 1) ==
           Ranges{{0, chunk}, {chunk, page}, {chunk + page, page}}));
    CHECK((plan.tier_ranges(0) == Ranges{{0, chunk}, {chunk, page}, {chunk + page, 2 * page}}));
    plan.tier0_count = 0;
    CHECK((plan.tier_ranges(0) == Ranges{{0, chunk}, {chunk, 3 * page}}));
    plan.blob_ends = {page, chunk + 2 * page};
    CHECK((plan.tier_ranges(0) == Ranges{{0, page}}));   // the next blob alone exceeds 256 MiB
}

static void test_tier_order() {
    using strata::core::PadMap;
    // Invalid, duplicate and missing pairs, with the first duplicate straddling the tier boundary.
    PadMap map;
    map.stride = {4096, 8192};
    map.dst_off = {0, 12288};
    CHECK(map.blob_off(1, 2) == 28672);
    const auto partial = map.order_by_tier(3, {{1, 2}, {-1, 0}, {0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 0}}, 3);
    CHECK(partial.tier0_count == 2);
    CHECK((partial.blob_ends == std::vector<uint64_t>{8192, 12288, 20480, 24576, 28672, 36864}));
    CHECK((map.perm_off == std::vector<uint64_t>{20480, 8192, 24576, 12288, 28672, 0}));
    CHECK(map.blob_off(1, 2) == 0 && map.blob_off(0, 2) == 24576);

    // Visit every blob once in a different order, without allocating the weights. The same
    // 10 GiB cap cuts through tier 0 with uniform strides and tier 1 with mixed strides.
    constexpr size_t count = 40 * 256, first = 6200;
    constexpr uint64_t cap = 10ull << 30;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (size_t i = 0; i < count; ++i) {
        const int id = (int) ((37 * i + 7) % count);
        ranked.emplace_back(id / 256, id % 256);
    }
    for (bool mixed : {false, true}) {
        PadMap pad;
        for (int l = 0; l < 40; ++l) pad.stride.push_back(mixed && l % 2 ? 1245184 : 1769472);
        const auto plan = pad.order_by_tier(256, ranked, first);
        CHECK(plan.tier0_count == first && plan.blob_ends.size() == count);
        if (plan.blob_ends.size() != count) continue;
        uint64_t at = 0, expected = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto [l, e] = ranked[i];
            CHECK(pad.blob_off(l, e) == at && at % 4096 == 0);
            at += pad.stride[(size_t) l];
            CHECK(plan.blob_ends[i] == at);
            if (at <= cap) expected = at;
        }
        const uint64_t split = plan.blob_ends[first - 1];
        CHECK((split < cap) == mixed);
        const auto runs = plan.tier_ranges(cap);
        uint64_t end = 0;
        for (const auto& [off, len] : runs) {
            CHECK(off == end && len && len <= (256ull << 20));
            end += len;
            CHECK(off >= split || end <= split);
            CHECK(std::binary_search(plan.blob_ends.begin(), plan.blob_ends.end(), end));
        }
        CHECK(end == expected && runs.size() <= 42);
    }
}

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;

    test_tier_ranges();
    test_tier_order();

    // auto-limit query predicate: only Windows + enabled + no caller cap + env_gib == -2
    CHECK(by_need_needs_auto_limit(true, false, -2, 0));
    CHECK(!by_need_needs_auto_limit(false, false, -2, 0));
    CHECK(!by_need_needs_auto_limit(true, true, -2, 0));
    CHECK(!by_need_needs_auto_limit(true, false, -1, 0));
    CHECK(!by_need_needs_auto_limit(true, false, 0, 0));
    CHECK(!by_need_needs_auto_limit(true, false, 44, 0));
    CHECK(!by_need_needs_auto_limit(true, false, -2, 8 * GiB));

    // Windows unset default -> 29 GiB
    {
        const auto d = resolve_by_need_cap(true, false, -1, 0, false, 0, "");
        CHECK(d.cap_bytes == 29 * GiB);
        CHECK(d.note == "cap 29.0 GiB (unset default)");
    }

    // Windows explicit numeric STRATA_ARENA_PIN_GIB=44 (forwarded via max_pinned_bytes from generate.cpp)
    {
        const auto d = resolve_by_need_cap(true, false, 44, 44 * GiB, false, 0, "");
        CHECK(d.cap_bytes == 44 * GiB);
        CHECK(d.note == "cap 44.0 GiB (STRATA_ARENA_PIN_GIB=44)");
    }

    // Explicit numeric STRATA_ARENA_PIN_GIB=36 when caller left max_pinned_bytes=0
    {
        const auto d = resolve_by_need_cap(true, false, 36, 0, false, 0, "");
        CHECK(d.cap_bytes == 36 * GiB);
        CHECK(d.note == "cap 36.0 GiB (STRATA_ARENA_PIN_GIB=36)");
    }

    // Engine-imposed limit (e.g. multi-GPU WDDM 8 GiB cap with unset env)
    {
        const auto d = resolve_by_need_cap(true, false, -1, 8 * GiB, false, 0, "");
        CHECK(d.cap_bytes == 8 * GiB);
        CHECK(d.note == "cap 8.0 GiB (engine limit)");
    }

    // Explicit STRATA_ARENA_PIN_GIB=0 -> no cap
    {
        const auto d = resolve_by_need_cap(true, false, 0, 0, false, 0, "");
        CHECK(d.cap_bytes == 0);
        CHECK(d.note == "no cap (STRATA_ARENA_PIN_GIB=0)");
    }

    // Windows STRATA_ARENA_PIN_GIB=auto with DXGI budget
    {
        const uint64_t lim = (uint64_t) (58.5 * (double) GiB);
        const std::string why = "the GPU's shared-memory budget 63.8 GiB - 1.3 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, lim, why);
        CHECK(d.cap_bytes == lim);
        CHECK(d.note == "cap 58.5 GiB (STRATA_ARENA_PIN_GIB=auto: " + why + ")");
    }

    // Windows STRATA_ARENA_PIN_GIB=auto with RAM/2 - 8 fallback
    {
        const uint64_t lim = 40 * GiB;
        const std::string why = "no DXGI adapter has the CUDA device's LUID: RAM/2 - 8 GiB of 96.0 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, lim, why);
        CHECK(d.cap_bytes == lim);
        CHECK(d.note == "cap 40.0 GiB (STRATA_ARENA_PIN_GIB=auto: " + why + ")");
    }

    // Windows STRATA_ARENA_PIN_GIB=auto returning 0 -> falls back to 29 GiB default and reports why
    {
        const std::string why = "the GPU's shared-memory budget 4.0 GiB - 1.0 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, 0, why);
        CHECK(d.cap_bytes == 29 * GiB);
        CHECK(d.note.find("STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default") != std::string::npos);
        CHECK(d.note.find("0.0 GiB") != std::string::npos);
        CHECK(d.note.find(why) != std::string::npos);
    }

    // Windows STRATA_ARENA_PIN_GIB=auto failing -> falls back to 29 GiB default and reports why
    {
        const std::string why = "dxgi.dll not found; total_physical_memory unavailable";
        const auto d = resolve_by_need_cap(true, false, -2, 0, false, 0, why);
        CHECK(d.cap_bytes == 29 * GiB);
        CHECK(d.note.find("STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default") != std::string::npos);
        CHECK(d.note.find(why) != std::string::npos);
    }

    // Registration disabled (STRATA_ARENA_PIN_GIB=none or UMA mode)
    {
        const auto d = resolve_by_need_cap(true, true, -1, 0, false, 0, "");
        CHECK(d.cap_bytes == 0);
        CHECK(d.note.find("registration disabled") != std::string::npos);
    }

    // Non-Windows defaults and auto
    {
        const auto d_unset = resolve_by_need_cap(false, false, -1, 0, false, 0, "");
        CHECK(d_unset.cap_bytes == 0);
        CHECK(d_unset.note == "no cap (unset default)");

        const auto d_auto = resolve_by_need_cap(false, false, -2, 0, false, 0, "");
        CHECK(d_auto.cap_bytes == 0);
        CHECK(d_auto.note == "no cap (STRATA_ARENA_PIN_GIB=auto applies on Windows only)");

        const auto d_num = resolve_by_need_cap(false, false, 32, 32 * GiB, false, 0, "");
        CHECK(d_num.cap_bytes == 32 * GiB);
        CHECK(d_num.note == "cap 32.0 GiB (STRATA_ARENA_PIN_GIB=32)");
    }

    if (fails == 0) std::printf("pin_by_need_cap_test: ok\n");
    return fails == 0 ? 0 : 1;
}
