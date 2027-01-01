// src/core/pin_by_need_cap_test.cpp - PinnedArena::ByNeed cap resolution and log formatting (#7714, no GPU needed).
#include "strata/core/pin_by_need_cap.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    constexpr uint64_t GiB = 1ull << 30;

    // auto-limit query predicate: Windows + enabled + no caller cap + unset (-1) or auto (-2) (Q4-06)
    CHECK(by_need_needs_auto_limit(true, false, -2, 0));
    CHECK(by_need_needs_auto_limit(true, false, -1, 0));
    CHECK(!by_need_needs_auto_limit(false, false, -2, 0));
    CHECK(!by_need_needs_auto_limit(false, false, -1, 0));
    CHECK(!by_need_needs_auto_limit(true, true, -2, 0));
    CHECK(!by_need_needs_auto_limit(true, false, 0, 0));
    CHECK(!by_need_needs_auto_limit(true, false, 44, 0));
    CHECK(!by_need_needs_auto_limit(true, false, -2, 8 * GiB));

    // Windows unset default when query fails -> 29 GiB fallback
    {
        const auto d = resolve_by_need_cap(true, false, -1, 0, false, 0, "");
        CHECK(d.cap_bytes == 29 * GiB && !d.skip_pin);
        CHECK(d.note == "cap 29.0 GiB (unset default)");
    }

    // Q4-06: Windows unset on 32 GB RAM PC (15.9 GiB DXGI - 4 GiB headroom = 11.9 GiB) -> caps at 11.9 GiB
    {
        const uint64_t lim = 11 * GiB + (900ull << 20);
        const std::string why = "the GPU's shared-memory budget 15.9 GiB - 0.0 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -1, 0, true, lim, why, 32 * GiB);
        CHECK(d.cap_bytes == lim && !d.skip_pin);
        CHECK(d.note.find("Windows auto pin limit") != std::string::npos);
    }

    // Q4-06: Windows <96 GB RAM PC (e.g. 64 GB) with >29 GiB DXGI limit -> capped at 29 GiB
    {
        const uint64_t lim = 31 * GiB;
        const std::string why = "the GPU's shared-memory budget 35.0 GiB - 0.0 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -1, 0, true, lim, why, 64 * GiB);
        CHECK(d.cap_bytes == 29 * GiB && !d.skip_pin);
        CHECK(d.note.find("capped at 29.0 GiB on <96 GB RAM") != std::string::npos);
    }

    // Q4-06: Windows >=96 GB RAM PC (96 GB / 128 GB) keeps full auto limit above 29 GiB
    {
        const uint64_t lim = (uint64_t) (58.5 * (double) GiB);
        const std::string why = "the GPU's shared-memory budget 63.8 GiB - 1.3 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -1, 0, true, lim, why, 128 * GiB);
        CHECK(d.cap_bytes == lim && !d.skip_pin);
    }

    // Windows explicit numeric STRATA_ARENA_PIN_GIB=44 (forwarded via max_pinned_bytes from generate.cpp)
    {
        const auto d = resolve_by_need_cap(true, false, 44, 44 * GiB, false, 0, "");
        CHECK(d.cap_bytes == 44 * GiB && !d.skip_pin);
        CHECK(d.note == "cap 44.0 GiB (STRATA_ARENA_PIN_GIB=44)");
    }

    // Explicit numeric STRATA_ARENA_PIN_GIB=36 when caller left max_pinned_bytes=0
    {
        const auto d = resolve_by_need_cap(true, false, 36, 0, false, 0, "");
        CHECK(d.cap_bytes == 36 * GiB && !d.skip_pin);
        CHECK(d.note == "cap 36.0 GiB (STRATA_ARENA_PIN_GIB=36)");
    }

    // Engine-imposed limit (e.g. multi-GPU WDDM 8 GiB cap with unset env)
    {
        const auto d = resolve_by_need_cap(true, false, -1, 8 * GiB, false, 0, "");
        CHECK(d.cap_bytes == 8 * GiB && !d.skip_pin);
        CHECK(d.note == "cap 8.0 GiB (engine limit)");
    }

    // Explicit STRATA_ARENA_PIN_GIB=0 -> no cap
    {
        const auto d = resolve_by_need_cap(true, false, 0, 0, false, 0, "");
        CHECK(d.cap_bytes == 0 && !d.skip_pin);
        CHECK(d.note == "no cap (STRATA_ARENA_PIN_GIB=0)");
    }

    // Windows STRATA_ARENA_PIN_GIB=auto with DXGI budget on >=96 GB RAM
    {
        const uint64_t lim = (uint64_t) (58.5 * (double) GiB);
        const std::string why = "the GPU's shared-memory budget 63.8 GiB - 1.3 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, lim, why, 128 * GiB);
        CHECK(d.cap_bytes == lim && !d.skip_pin);
        CHECK(d.note == "cap 58.5 GiB (STRATA_ARENA_PIN_GIB=auto: " + why + ")");
    }

    // Windows STRATA_ARENA_PIN_GIB=auto with RAM/2 - 8 fallback on 96 GB RAM
    {
        const uint64_t lim = 40 * GiB;
        const std::string why = "no DXGI adapter has the CUDA device's LUID: RAM/2 - 8 GiB of 96.0 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, lim, why, 96 * GiB);
        CHECK(d.cap_bytes == lim && !d.skip_pin);
        CHECK(d.note == "cap 40.0 GiB (STRATA_ARENA_PIN_GIB=auto: " + why + ")");
    }

    // Q4-06: Windows limit returning 0 -> lock nothing (skip_pin = true, NOT 29 GiB!)
    {
        const std::string why = "the GPU's shared-memory budget 4.0 GiB - 1.0 GiB in use - 4 GiB";
        const auto d = resolve_by_need_cap(true, false, -2, 0, true, 0, why, 32 * GiB);
        CHECK(d.cap_bytes == 0 && d.skip_pin);
        CHECK(d.note.find("no pinning") != std::string::npos);
        CHECK(d.note.find(why) != std::string::npos);

        const auto d_unset = resolve_by_need_cap(true, false, -1, 0, true, 0, why, 32 * GiB);
        CHECK(d_unset.cap_bytes == 0 && d_unset.skip_pin);
    }

    // Windows STRATA_ARENA_PIN_GIB=auto failing -> falls back to 29 GiB default and reports why
    {
        const std::string why = "dxgi.dll not found; total_physical_memory unavailable";
        const auto d = resolve_by_need_cap(true, false, -2, 0, false, 0, why);
        CHECK(d.cap_bytes == 29 * GiB && !d.skip_pin);
        CHECK(d.note.find("STRATA_ARENA_PIN_GIB=auto fell back to 29 GiB default") != std::string::npos);
        CHECK(d.note.find(why) != std::string::npos);
    }

    // Registration disabled (STRATA_ARENA_PIN_GIB=none or UMA mode)
    {
        const auto d = resolve_by_need_cap(true, true, -1, 0, false, 0, "");
        CHECK(d.cap_bytes == 0 && d.skip_pin);
        CHECK(d.note.find("registration disabled") != std::string::npos);
    }

    // Q4-06: driver-refusal 2 GiB release helper
    {
        std::vector<std::pair<uint64_t, uint64_t>> reg = {
            {0, 1 * GiB}, {1 * GiB, 1 * GiB}, {2 * GiB, 768ull << 20},
            {3 * GiB, 768ull << 20}, {4 * GiB, 768ull << 20},
        };
        // Last 3 ranges = 2.25 GiB >= 2 GiB
        CHECK(count_ranges_to_release_on_refusal(reg) == 3);
        // If total < 2 GiB, releases all
        std::vector<std::pair<uint64_t, uint64_t>> small = {{0, 512ull << 20}, {512ull << 20, 512ull << 20}};
        CHECK(count_ranges_to_release_on_refusal(small) == 2);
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

    // #11321: Windows tight-RAM (<= 36 GiB, e.g. 16-32 GB PCs) sliced fallback WDDM cap
    {
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -1, 16 * GiB, 14 * GiB));
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -1, 32 * GiB, 20 * GiB));
#if defined(STRATA_Q4_LITE)
        CHECK(sliced_fallback_needs_wddm_cap(true, false, -1, 32 * GiB, 11 * GiB));  // <= RAM/2 still needs WDDM cap once whole-arena pin failed (e.g. Qwen4 IQ3_XXS + auto KV-spill)
        CHECK(!sliced_fallback_needs_wddm_cap(true, false, -1, 32 * GiB, 0));        // empty arena
#endif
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
#if defined(STRATA_Q4_LITE)
    // #12248: physically contiguous ranges (even when input is priority-sorted out of address order)
    // coalesce before enforcing max_ranges so >45% RAM arenas stay pinned instead of dropping >90% of experts.
    {
        std::vector<std::pair<uint64_t, uint64_t>> contig;
        for (uint64_t i = 0; i < 4000; ++i) {
            const uint64_t idx = (i * 257ull) % 4000ull;  // scrambled priority order covering 0..3999 MiB
            contig.emplace_back(idx * (1ull << 20), 1ull << 20);
        }
        const auto merged = coalesce_by_need_ranges(contig);
        CHECK(merged.size() == 1);
        CHECK(merged[0].first == 0 && merged[0].second == 4000ull * (1ull << 20));

        // Overlapping + disjoint runs preserve highest routing priority when capping at max_ranges.
        std::vector<std::pair<uint64_t, uint64_t>> mixed = {
            {10ull << 20, 2ull << 20},  // prio 0 -> run B [10M, 14M)
            {0ull << 20, 2ull << 20},   // prio 1 -> run A [0M, 3M)
            {11ull << 20, 3ull << 20},  // prio 2 -> overlaps run B
            {2ull << 20, 1ull << 20},   // prio 3 -> adjacent to run A
            {20ull << 20, 1ull << 20},  // prio 4 -> run C (dropped when max_ranges=2)
        };
        const auto top2 = coalesce_by_need_ranges(mixed, 2);
        CHECK(top2.size() == 2);
        CHECK(top2[0].first == (10ull << 20) && top2[0].second == (4ull << 20));
        CHECK(top2[1].first == 0 && top2[1].second == (3ull << 20));
    }
#endif

    if (fails == 0) std::printf("pin_by_need_cap_test: ok\n");
    return fails == 0 ? 0 : 1;
}
