// src/core/pin_by_need_cap_test.cpp - PinnedArena::ByNeed cap resolution and log formatting (#7714, no GPU needed).
#include "strata/core/expert_source.hpp"
#include "strata/core/pin_by_need_cap.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void test_complement_pin() {
    using namespace strata::core::detail;
    using Pairs = std::vector<std::pair<int32_t, int32_t>>;
    constexpr uint64_t p = 4096, absent = kNoCacheComplement;
    // Expert 1 lives only on the GPU. Experts 3 and 6 are also kept in RAM for the prompt path.
    const std::vector<uint64_t> selected{0, absent, p, 2*p, 3*p, 5*p, 7*p, 9*p};
    const Pairs primary{{0, 1}, {0, 3}}, additional{{1, 2}};
    const Pairs rank{{1, 3}, {1, 2}, {1, 2}, {0, 1}, {-1, 0}, {0, 4}, {2, 0}, {0, 3}, {0, 2}, {1, 0}};
    auto plan = [&](uint64_t cap, const Pairs* profile) {
        return plan_complement_pin(4, {p, 2*p}, selected, primary, additional, profile, cap);
    };
    // Order 6, 3, 7, 2, 4, 0, 5. Duplicate, invalid and GPU-only entries consume no space.
    const auto hot = plan(4*p, &rank);
    const std::vector<uint64_t> expected{8*p, absent, 5*p, 2*p, 6*p, 9*p, 0, 3*p};
    CHECK(hot.offsets == expected);
    CHECK(hot.bytes == 11*p);
    CHECK(hot.prefix == 3*p);   // cap lands inside expert 7
    CHECK(plan(0, &rank).prefix == 0);
    CHECK(plan(p, &rank).prefix == 0);
    CHECK(plan(5*p, &rank).prefix == 5*p);
    CHECK(plan(11*p, &rank).prefix == 11*p);
    CHECK(plan(12*p, &rank).prefix == 11*p);
    const auto unranked = plan(0, nullptr);
    const std::vector<uint64_t> physical{3*p, absent, 4*p, 0, 5*p, 7*p, p, 9*p};
    CHECK(unranked.offsets == physical);
    CHECK(unranked.bytes == hot.bytes);

    // A complete blob ending halfway through a page cannot be the last registered blob.
    const std::vector<uint64_t> odd{0, p, p + p/2};
    CHECK(plan_complement_pin(1, {p, p/2, p/2}, odd, {}, {}, nullptr, p + p/2).prefix == p);
    CHECK(plan_complement_pin(1, {p, p/2, p/2}, odd, {}, {}, nullptr, 2*p).prefix == 2*p);
}

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;
    test_complement_pin();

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
