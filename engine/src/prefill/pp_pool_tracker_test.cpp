// src/prefill/pp_pool_tracker_test.cpp - CPU unit test for PpPoolTracker (0.1.88 pp_note_stg_slot invariant).
#include "strata/prefill/pp_pool_tracker.hpp"

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    using strata::prefill::PpPoolTracker;

    // 1. Unconfigured tracker is conservatively all-dirty.
    {
        PpPoolTracker tr;
        CHECK(!tr.configured());
        CHECK(tr.slot_touched(0, 1024));
    }

    // 2. Configured layout: workspace [0, 4MB), ring at [4MB, 68MB) = 32 slots x 2MB, post [68MB, 70MB).
    //    Before any run/write, ZERO slots are touched (cancelled before launch -> 0 restores).
    {
        PpPoolTracker tr;
        constexpr uint64_t MB = 1024ull * 1024ull;
        tr.configure(80 * MB, 0, 4 * MB, 68 * MB, 70 * MB, 4 * MB, 2 * MB, 32);
        CHECK(tr.configured());
        CHECK(!tr.slot_touched(0, 2 * MB));
        CHECK(!tr.slot_touched(10 * MB, 12 * MB));
        CHECK(!tr.slot_touched(70 * MB, 72 * MB));

        // Activate workspace: pre-ring and post-ring are dirty, ring & tail remain untouched!
        tr.note_workspace_active();
        CHECK(tr.slot_touched(0, 2 * MB));
        CHECK(tr.slot_touched(3 * MB, 5 * MB));   // overlaps [0, 4MB)
        CHECK(!tr.slot_touched(4 * MB, 6 * MB));  // ring slot 0 not written yet!
        CHECK(tr.slot_touched(68 * MB, 70 * MB)); // post-ring workspace
        CHECK(!tr.slot_touched(70 * MB, 80 * MB)); // tail past post-ring untouched

        // Write staging slots 0..3 (short prompt only used 4 of 32 ring slots).
        for (int s = 0; s < 4; ++s) tr.note_stg_slot(s);
        CHECK(tr.stg_used_hi() == 4);
        CHECK(tr.slot_touched(4 * MB, 6 * MB));    // slot 0
        CHECK(tr.slot_touched(10 * MB, 12 * MB));  // slot 3
        CHECK(!tr.slot_touched(12 * MB, 14 * MB)); // slot 4 untouched!
        CHECK(!tr.slot_touched(66 * MB, 68 * MB)); // slot 31 untouched!

        // Extra dynamic range (e.g. layer-major super-chunk carved in tail [70MB, 76MB)).
        tr.note_extra_range(70 * MB, 76 * MB);
        CHECK(tr.slot_touched(70 * MB, 72 * MB));
        CHECK(tr.slot_touched(74 * MB, 76 * MB));
        CHECK(!tr.slot_touched(76 * MB, 80 * MB));

        // Reset dirty after refill -> clean again.
        tr.reset_dirty();
        CHECK(tr.stg_used_hi() == 0);
        CHECK(!tr.slot_touched(0, 80 * MB));

        // Conservative mark_all_dirty() catches everything.
        tr.mark_all_dirty();
        CHECK(tr.slot_touched(78 * MB, 80 * MB));
    }

    // 3. Concurrent issuer + compute thread stress test (lock-free pp_note_stg_slot).
    {
        PpPoolTracker tr;
        constexpr uint64_t MB = 1024ull * 1024ull;
        tr.configure(512 * MB, 0, 2 * MB, 0, 0, 2 * MB, 1 * MB, 256);
        std::thread t1([&] { for (int s = 0; s < 128; s += 2) tr.note_stg_slot(s); });
        std::thread t2([&] { for (int s = 1; s < 128; s += 2) tr.note_stg_slot(s); });
        t1.join();
        t2.join();
        CHECK(tr.stg_used_hi() == 128);
        for (int s = 0; s < 128; ++s) {
            CHECK(tr.slot_touched(2 * MB + (uint64_t) s * MB, 2 * MB + (uint64_t) (s + 1) * MB));
        }
        for (int s = 128; s < 256; ++s) {
            CHECK(!tr.slot_touched(2 * MB + (uint64_t) s * MB, 2 * MB + (uint64_t) (s + 1) * MB));
        }
    }

    // 4. carve()'s partial layout (its buffers are only partly in the borrowed region) after a smaller tracked one:
    //    configure(0, ...) keeps every slot touched, also after the reset_dirty() lend() does after each relayout.
    {
        PpPoolTracker tr;
        constexpr uint64_t MB = 1024ull * 1024ull;
        tr.configure(80 * MB, 0, 4 * MB, 68 * MB, 70 * MB, 4 * MB, 2 * MB, 32);
        tr.configure(0, 0, 0, 0, 0, 0, 0, 0);
        for (int prompt = 0; prompt < 2; ++prompt) {   // the second prompt reuses the layout
            tr.reset_dirty();
            CHECK(tr.slot_touched(0, 2 * MB));
            CHECK(tr.slot_touched(200 * MB, 202 * MB));   // past the old layout
        }
        // The next tracked layout skips untouched slots again.
        tr.configure(80 * MB, 0, 4 * MB, 68 * MB, 70 * MB, 4 * MB, 2 * MB, 32);
        tr.note_workspace_active();
        CHECK(tr.slot_touched(0, 2 * MB));
        CHECK(!tr.slot_touched(4 * MB, 6 * MB));
    }

    // A loan can span several calls, including a shorter retry after cancellation.
    {
        PpPoolTracker tr;
        tr.configure(32768, 0, 256, 2048, 24576, 256, 256, 7);
        tr.configure_kv_planes(4096, 12288, 8192);
        CHECK(tr.tracks_kv_planes());
        tr.note_workspace_active(0);
        CHECK(tr.slot_touched(0, 128));
        CHECK(!tr.slot_touched(4096, 12288));
        tr.note_workspace_active(4096);
        tr.note_workspace_active(2048);
        for (uint64_t base : {4096u, 12288u}) {
            CHECK(tr.slot_touched(base + 4095, base + 4097));
            CHECK(!tr.slot_touched(base + 4096, base + 8192));
            CHECK(tr.slot_touched(base + 8191, base + 8193));
        }
        tr.note_extra_range(9000, 9010);
        CHECK(tr.slot_touched(8999, 9001));
        CHECK(tr.slot_touched(20480, 20500));   // scales
        tr.note_workspace_active();
        tr.note_workspace_active(1);
        CHECK(tr.slot_touched(20479, 20480));
        tr.reset_dirty();
        tr.note_workspace_active(2048);
        CHECK(!tr.slot_touched(6144, 8192));
        tr.mark_all_dirty();
        CHECK(tr.slot_touched(6144, 8192));

        // A relayout invalidates the old range. Overlapping planes cannot be excluded.
        tr.configure(32768, 0, 256, 2048, 24576, 256, 256, 7);
        CHECK(!tr.tracks_kv_planes());
        tr.configure_kv_planes(4096, 8192, 8192);
        CHECK(!tr.tracks_kv_planes());
        tr.note_workspace_active(1);
        CHECK(tr.slot_touched(6144, 8192));
    }

    std::printf("pp_pool_tracker_test: PASS\n");
    return 0;
}
