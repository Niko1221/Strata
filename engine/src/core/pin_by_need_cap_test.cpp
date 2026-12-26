// src/core/pin_by_need_cap_test.cpp - PinnedArena::ByNeed cap resolution and log formatting (#7714, no GPU needed).
#include "strata/core/pin_by_need_cap.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;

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

    // #11321: Windows tight-RAM (<= 36 GiB, e.g. 16-32 GB RTX 2060 6 GB) sliced fallback WDDM cap
    {
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -1, 16 * GiB, 14 * GiB));
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -1, 32 * GiB, 20 * GiB));
        CHECK(!sliced_fallback_needs_wddm_cap(true, false, -1, 64 * GiB, 30 * GiB));  // 64 GB PCs stay unchanged
        CHECK(!sliced_fallback_needs_wddm_cap(true, false, 0, 16 * GiB, 14 * GiB));   // explicit STRATA_ARENA_PIN_GIB=0
        CHECK(!sliced_fallback_needs_wddm_cap(true, true, -1, 16 * GiB, 14 * GiB));   // already capped
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -2, 64 * GiB, 20 * GiB));   // explicit auto
        CHECK(!sliced_fallback_needs_wddm_cap(false, false, -1, 16 * GiB, 14 * GiB)); // Linux untouched
    }

    // #11321: ByNeed registration call cap prevents thousands of synchronous cudaHostRegister stalls
    {
        std::vector<std::pair<uint64_t, uint64_t>> frag;
        for (uint64_t i = 0; i < 4000; ++i) frag.emplace_back(i * (2ull << 20), 1ull << 20);
        const auto bounded = coalesce_by_need_ranges(frag);
        CHECK(bounded.size() == kByNeedMaxRegisterCalls);
        CHECK(bounded.front().first == 0 && bounded.back().first == (kByNeedMaxRegisterCalls - 1) * (2ull << 20));
    }

    if (fails == 0) std::printf("pin_by_need_cap_test: ok\n");
    return fails == 0 ? 0 : 1;
}
