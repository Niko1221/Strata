// The elastic K/V once the expert cache is known (strata/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the
// context; when the pre-loan band hits `floor`, `top` retreats into the prompt loan tail up to `kv_grow_top_cap`,
// prompt loans stay at or above `kv_lend_min_first` on the 256-token grid, and `kvg_trim` restores the tail first.
#include "strata/core/kv_grow_rules.hpp"

#include <cstdint>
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
    // the refused states (6-arg default top_cap == top): pools elastic, K/V grows from new VRAM, cache gives nothing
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
    // with retreat enabled, top == floor still allows growing from the prompt loan tail up to top_cap
    CHECK(kv_grow_start(true, true, true, true, 128, 128, 2000).from_cache);
    CHECK(!kv_grow_start(true, true, true, true, 253, 2106, 253).from_cache);   // STRATA_KV_GROW_FLOOR == slots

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

    // kv_grow_top_cap: keeps min_loan_slots AND honors STRATA_KV_GROW_FLOOR total resident slots
    CHECK(kv_grow_top_cap(2106, 253, 128, 128, 80, true) == 2026);
    CHECK(kv_grow_top_cap(2106, 253, 128, 128, 80, false) == 253);      // head-alias / no-loan cannot retreat
    CHECK(kv_grow_top_cap(2106, 253, 253, 2106, 80, true) == 253);      // STRATA_KV_GROW_FLOOR == slots: 0 retreat
    CHECK(kv_grow_top_cap(2106, 253, 253, 1500, 80, true) == 859);      // 253 + (2106 - 859) == 1500 kept
    CHECK(kv_grow_top_cap(2106, 2050, 128, 128, 80, true) == 2050);     // never lowers top_init
    CHECK(kv_grow_top_cap(128, 128, 128, 128, 64, true) == 128);        // tiny cache: no room to retreat

    // kv_grow_plan_band: 12 GB scenario (2106 slots, top_init=253, floor=128, 1 slot == 1 chunk)
    {
        auto freeable_1to1 = [](int64_t lo, int64_t top) -> int64_t { return top > lo ? top - lo : 0; };
        // 30K growth (105 chunks): satisfied purely below top_init without touching prompt loan
        const KvGrowBand b30 = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 105, 0, freeable_1to1);
        CHECK(b30.lo == 148 && b30.top == 253);
        // 120K growth (686 chunks): exhausts [128, 253) = 125 slots, then retreats top 253 -> 814 (561 slots)
        const KvGrowBand b120 = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 686, 0, freeable_1to1);
        CHECK(b120.lo == 128 && b120.top == 814);
        CHECK(b120.top - b120.lo == 686);
        // multi-step grow: chunks in [128, 450) already unmapped, need 364 more -> top advances 450 -> 814
        auto freeable_after_450 = [](int64_t lo, int64_t top) -> int64_t {
            int64_t k = 0;
            if (lo < 128) k += 128 - lo;
            if (top > 450) k += top - 450;
            return k;
        };
        const KvGrowBand b_step2 = kv_grow_plan_band(128, 450, 2106, 128, 80, true, 364, 0, freeable_after_450);
        CHECK(b_step2.lo == 128 && b_step2.top == 814);
        // extreme demand: stops cleanly at top_cap (2026), keeping 80 tail slots for min_chunk
        const KvGrowBand b_max = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 3000, 0, freeable_1to1);
        CHECK(b_max.lo == 128 && b_max.top == 2026);
        // STRATA_KV_GROW_FLOOR == 1500: keeps >= 1500 resident slots (lo=253, top<=859)
        const KvGrowBand b_fl = kv_grow_plan_band(253, 253, 2106, 1500, 80, true, 1000, 0, freeable_1to1);
        CHECK(b_fl.lo == 253 && b_fl.top == 859);
        CHECK(b_fl.lo + (2106 - b_fl.top) == 1500);
        // non-retreatable (head-alias): stops at floor=128 without advancing top
        const KvGrowBand b_no = kv_grow_plan_band(253, 253, 2106, 128, 80, false, 686, 0, freeable_1to1);
        CHECK(b_no.lo == 128 && b_no.top == 253);
    }

    // kv_lend_min_first: clamps to max(lend_keep, kv_top) strictly while [kv_lo, kv_top) is unmapped
    CHECK(kv_lend_min_first(128, false, 128, 814) == 128);
    CHECK(kv_lend_min_first(128, true, 253, 253) == 128);   // nothing unmapped yet
    CHECK(kv_lend_min_first(128, true, 128, 814) == 814);
    CHECK(kv_lend_min_first(900, true, 128, 814) == 900);   // larger lend_keep wins

    // kv_lend_fit_chunk: finds exact largest 256-aligned chunk including non-monotonic #2090 ring boundary
    {
        auto non_mono = [](int64_t c) -> int64_t {
            // Simulate #2090: chunks > 4096 use 199-slot byte-budget ring; <= 4096 use 384-slot default ring
            if (c > 4096) return 200 + (c / 256) * 60;          // 4608 -> 1280, 6656 -> 1760
            if (c >= 1024) return 450 + (c / 256) * 60;         // 4096 -> 1410 (> 4608!), 2048 -> 930
            return 40 + (c / 256) * 20;                         // 256 -> 60
        };
        CHECK(kv_lend_fit_chunk(6656, 1853, non_mono) == 6656);   // O(1) fast path when startup chunk fits
        CHECK(kv_lend_fit_chunk(6656, 1292, non_mono) == 4608);   // beats halving (3328 -> 1230 or 1536) & beats 4096!
        CHECK(kv_lend_fit_chunk(6656, 950, non_mono) == 2048);
        CHECK(kv_lend_fit_chunk(6656, 80, non_mono) == 512);      // exact fit on 256-token grid (40+2*20 == 80)
        CHECK(kv_lend_fit_chunk(6656, 75, non_mono) == 256);      // guaranteed fallback to min_chunk
        CHECK(kv_lend_fit_chunk(6656, 50, non_mono) == 0);        // nothing fits
        CHECK(kv_lend_fit_chunk(128, 80, non_mono, 128) == 128);  // sub-256 min_chunk
        CHECK(kv_lend_fit_chunk(0, 80, non_mono) == 0);
        CHECK(kv_lend_fit_chunk(512, 0, non_mono) == 0);
        auto non256_floor = [](int64_t c) -> int64_t { return c <= 300 ? 90 : 150; };
        CHECK(kv_lend_fit_chunk(512, 100, non256_floor, 300) == 300);  // non-256 min_chunk > 256
    }

    // kv_grow_trim_plan: restores retreated prompt-loan tail [c_init, c1) FIRST, then [c0, c_init)
    {
        std::vector<uint8_t> mapped(700, 1);
        for (int64_t c = 100; c < 600; ++c) mapped[(size_t) c] = 0;   // [100, 600) unmapped; c_init = 200
        auto is_mapped = [&](int64_t c) { return mapped[(size_t) c] != 0; };
        // Partial trim (150 chunks): restores ONLY tail [450, 600) so prompt loan recovers immediately
        const KvTrimRemap p1 = kv_grow_trim_plan(100, 600, 200, true, 150, is_mapped);
        CHECK(p1.top_lo == 450 && p1.top_hi == 600);
        CHECK(p1.front_lo == 0 && p1.front_hi == 0);
        // Full trim (500 chunks): restores tail [200, 600) AND front [100, 200)
        const KvTrimRemap p2 = kv_grow_trim_plan(100, 600, 200, true, 500, is_mapped);
        CHECK(p2.top_lo == 200 && p2.top_hi == 600);
        CHECK(p2.front_lo == 100 && p2.front_hi == 200);
        // Oversized spare (600 chunks, e.g. fresh chunks also freed): never overruns [c0, c1)
        const KvTrimRemap p3 = kv_grow_trim_plan(100, 600, 200, true, 600, is_mapped);
        CHECK(p3.top_lo == 200 && p3.top_hi == 600);
        CHECK(p3.front_lo == 100 && p3.front_hi == 200);
        // Non-retreated trim: preserves original front-only behavior [100, 250)
        const KvTrimRemap p4 = kv_grow_trim_plan(100, 600, 600, false, 150, is_mapped);
        CHECK(p4.top_lo == 0 && p4.top_hi == 0);
        CHECK(p4.front_lo == 100 && p4.front_hi == 250);
        // Unaligned c_init < c0 (e.g. top_init == lo): clamps split to c0
        const KvTrimRemap p5 = kv_grow_trim_plan(100, 600, 99, true, 500, is_mapped);
        CHECK(p5.top_lo == 100 && p5.top_hi == 600);
        CHECK(p5.front_lo == 0 && p5.front_hi == 0);
    }

    // kv_grow_trim_bounds: sub-2 MiB unaligned slots across grow -> partial trim -> full trim (no band inversion or
    // duplicate refill of slots sharing the left boundary chunk with slot lo - 1)
    {
        constexpr uint64_t G = 2ull << 20;
        auto run_sub2m_cycle = [&](uint64_t slot_bytes, int64_t top_init, int64_t floor_s, int64_t top_grown) {
            const int64_t slots = top_grown + 100;
            auto off = [&](int64_t s) -> uint64_t { return (uint64_t) s * slot_bytes; };
            const int64_t n_chunks = (int64_t) ((off(slots) + G - 1) / G);
            std::vector<uint8_t> mapped((size_t) n_chunks, 1);
            int64_t lo = std::min<int64_t>(top_init, floor_s);
            int64_t top = top_grown;
            // Unmap wholly-inside chunks [ceil(off(lo)/G), floor(off(top)/G)) as kvg_ensure does
            const int64_t u0 = (int64_t) ((off(lo) + G - 1) / G);
            const int64_t u1 = (int64_t) (off(top) / G);
            for (int64_t c = u0; c < u1; ++c) mapped[(size_t) c] = 0;

            std::vector<int> refill_count((size_t) slots, 0);
            auto slot_mapped = [&](int64_t s) -> bool {
                const int64_t a = (int64_t) (off(s) / G);
                const int64_t b = (int64_t) ((off(s + 1) + G - 1) / G);
                for (int64_t c = a; c < b; ++c)
                    if (!mapped[(size_t) c]) return false;
                return true;
            };
            auto do_trim = [&](int64_t spare) {
                const int64_t c0 = (int64_t) (off(lo) / G);
                const int64_t c1 = (int64_t) (off(top) / G);
                const int64_t ci = (int64_t) (off(top_init) / G);
                const KvTrimRemap pl = kv_grow_trim_plan(c0, c1, ci, top > top_init, spare,
                                                         [&](int64_t c) { return mapped[(size_t) c] != 0; });
                for (int64_t c = pl.top_lo; c < pl.top_hi; ++c) mapped[(size_t) c] = 1;
                for (int64_t c = pl.front_lo; c < pl.front_hi; ++c) mapped[(size_t) c] = 1;
                const int64_t lo0 = lo, top0 = top;
                const KvGrowBand tb = kv_grow_trim_bounds(lo, top, top_init, slot_mapped);
                lo = tb.lo;
                top = tb.top;
                CHECK(lo <= top);
                CHECK(lo <= top_init);
                CHECK(top >= top_init);
                for (int64_t s = lo0; s < lo; ++s) ++refill_count[(size_t) s];
                for (int64_t s = top; s < top0; ++s) ++refill_count[(size_t) s];
            };
            // Partial trim (half of unmapped chunks), then full trim (all remaining chunks)
            const int64_t half = std::max<int64_t>(1, (u1 - u0) / 2);
            do_trim(half);
            do_trim(u1 - u0);
            CHECK(lo == top_init && top == top_init);
            for (int64_t s = std::min<int64_t>(top_init, floor_s); s < top_grown; ++s)
                CHECK(refill_count[(size_t) s] == 1);
        };
        run_sub2m_cycle(838860, 128, 128, 500);   // 0.8 MiB slots, top_init == floor
        run_sub2m_cycle(1048576, 129, 129, 450);  // 1.0 MiB slots, odd unaligned top_init == floor
        run_sub2m_cycle(838860, 129, 128, 500);   // 0.8 MiB slots, 1-slot gap inside shared left boundary chunk
        run_sub2m_cycle(1073741, 253, 128, 814);  // ~1.02 MiB heterogeneous-like Qwen4 UD-IQ2_S geometry
    }

    // kv_grow_plan_band with 2 MiB VMM chunk rounding: never vacates boundary slots for 0 freed chunks,
    // preserves chunks straddling top_init, and composes cleanly across heterogeneous multi-cycle grow/trim
    {
        constexpr uint64_t G = 2ull << 20;
        auto freeable_uniform = [&](uint64_t slot_bytes) {
            return [slot_bytes](int64_t lo, int64_t top) -> int64_t {
                const int64_t c0 = (int64_t) (((uint64_t) lo * slot_bytes + G - 1) / G);
                const int64_t c1 = (int64_t) (((uint64_t) top * slot_bytes) / G);
                return c1 > c0 ? c1 - c0 : 0;
            };
        };
        // top_cap == top_init + 1 on 1.02 MiB slots yields 0 chunks: band must stay unchanged (no false retreat)
        const KvGrowBand b0 = kv_grow_plan_band(290, 290, 2836, 2835, 80, true, 50, 0, freeable_uniform(1073741));
        CHECK(b0.lo == 290 && b0.top == 290);
        // Unaligned floor (129) on 1.0 MiB slots shares chunk 64 with slot 128: tightens lo back to 130
        const KvGrowBand b1 = kv_grow_plan_band(253, 253, 2106, 129, 80, false, 100, 0, freeable_uniform(1048576));
        CHECK(b1.lo == 130 && b1.top == 253 && freeable_uniform(1048576)(b1.lo, b1.top) == 61);
        // Chunk 64 straddles top_init == 129 (1.0 MiB slots, floor == 128): keeps both moved endpoints [128, 130)
        const KvGrowBand b2 = kv_grow_plan_band(129, 129, 500, 128, 80, true, 1, 0, freeable_uniform(1048576));
        CHECK(b2.lo == 128 && b2.top == 130 && freeable_uniform(1048576)(b2.lo, b2.top) == 1);

        // Heterogeneous 0.7 MiB..4.5 MiB slot table: grow -> partial trim -> grow -> full trim + floor > top_init
        const int64_t slots = 360;
        std::vector<uint64_t> off((size_t) slots + 1, 0);
        constexpr uint64_t kSizes[4] = {734003, 1363148, 2621440, 4718592};
        for (int64_t s = 0; s < slots; ++s) off[(size_t) (s + 1)] = off[(size_t) s] + kSizes[(size_t) (s & 3)];
        const int64_t n_chunks = (int64_t) ((off[(size_t) slots] + G - 1) / G);
        auto run_hetero = [&](int64_t top_init, int64_t floor_s) {
            std::vector<uint8_t> mapped((size_t) n_chunks, 1);
            int64_t lo = top_init, top = top_init;
            std::vector<int> evicted((size_t) slots, 0), refilled((size_t) slots, 0);
            auto freeable = [&](int64_t l, int64_t t) -> int64_t {
                const int64_t c0 = (int64_t) ((off[(size_t) l] + G - 1) / G);
                const int64_t c1 = (int64_t) (off[(size_t) t] / G);
                int64_t n = 0;
                for (int64_t c = c0; c < c1; ++c) n += mapped[(size_t) c];
                return n;
            };
            auto slot_mapped = [&](int64_t s) -> bool {
                const int64_t a = (int64_t) (off[(size_t) s] / G);
                const int64_t b = (int64_t) ((off[(size_t) (s + 1)] + G - 1) / G);
                for (int64_t c = a; c < b; ++c)
                    if (!mapped[(size_t) c]) return false;
                return true;
            };
            auto do_grow = [&](int64_t need) {
                const KvGrowBand nb = kv_grow_plan_band(lo, top, slots, floor_s, 40, true, need, 0, freeable);
                for (int64_t s = nb.lo; s < lo; ++s) ++evicted[(size_t) s];
                for (int64_t s = top; s < nb.top; ++s) ++evicted[(size_t) s];
                lo = nb.lo;
                top = nb.top;
                const int64_t u0 = (int64_t) ((off[(size_t) lo] + G - 1) / G);
                const int64_t u1 = (int64_t) (off[(size_t) top] / G);
                for (int64_t c = u0; c < u1; ++c) mapped[(size_t) c] = 0;
                CHECK(lo + (slots - top) >= std::min<int64_t>(floor_s, slots));
            };
            auto do_trim = [&](int64_t spare) {
                const int64_t c0 = (int64_t) (off[(size_t) lo] / G);
                const int64_t c1 = (int64_t) (off[(size_t) top] / G);
                const int64_t ci = (int64_t) (off[(size_t) top_init] / G);
                const KvTrimRemap pl = kv_grow_trim_plan(c0, c1, ci, top > top_init, spare,
                                                         [&](int64_t c) { return mapped[(size_t) c] != 0; });
                for (int64_t c = pl.top_lo; c < pl.top_hi; ++c) mapped[(size_t) c] = 1;
                for (int64_t c = pl.front_lo; c < pl.front_hi; ++c) mapped[(size_t) c] = 1;
                const int64_t lo0 = lo, top0 = top;
                const KvGrowBand tb = kv_grow_trim_bounds(lo, top, top_init, slot_mapped);
                lo = tb.lo;
                top = tb.top;
                CHECK(lo <= top && lo <= top_init && top >= top_init);
                for (int64_t s = lo0; s < lo; ++s) ++refilled[(size_t) s];
                for (int64_t s = top; s < top0; ++s) ++refilled[(size_t) s];
            };
            do_grow(120);
            do_trim(40);
            do_grow(80);
            do_trim(n_chunks);
            CHECK(lo == top_init && top == top_init);
            for (int64_t s = 0; s < slots; ++s) CHECK(evicted[(size_t) s] == refilled[(size_t) s]);
        };
        run_hetero(110, 64);    // standard grow -> partial trim -> grow -> full trim
        run_hetero(110, 240);   // STRATA_KV_GROW_FLOOR > top_init multi-cycle
    }

    // Q4S #8367 25% / 128-slot floor under prompt-loan tail retreat and zero-need free-VRAM fast path:
    {
        // Tight VRAM where top < floor (25% of 2106 = 526): keep_floor preserves 526 slots across retreat
        // while still refusing cache donations when retreat is disabled.
        CHECK(kv_grow_top_cap(2106, 253, 253, 526, 80, true) == 1833);
        CHECK(!kv_grow_start(true, true, true, true, 253, 526, 253).from_cache);
        CHECK(kv_grow_start(true, true, true, true, 253, 526, 1833).from_cache);
        // Tiny cache (slots < 128): clamped to slots, no slots donated even with retreat enabled.
        CHECK(kv_grow_top_cap(100, 60, 60, 100, 20, true) == 60);
        // plan_need == 0 (free VRAM satisfies the whole grow): band stays untouched at {lo0, top0}.
        const KvGrowBand noop = kv_grow_plan_band(253, 253, 2106, 526, 80, true, 0, 0,
                                                  [](int64_t, int64_t) { return 100; });
        CHECK(noop.lo == 253 && noop.top == 253);
    }

    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}
