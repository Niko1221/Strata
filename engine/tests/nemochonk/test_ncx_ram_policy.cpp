// Zero-GPU unit tests for NemoChonk Windows commit-limit guard (#12023) and Windows CUDA WDDM pin guard (#12479).
#include "ncx_ram_policy.hpp"
#include "strata/platform/commit.hpp"
#undef near  // a macro of windows.h

#include <cmath>
#include <cstdio>

static bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

int main() {
    int fail = 0;
    auto expect = [&](bool cond, const char* name) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", name);
            ++fail;
        } else {
            std::printf("PASS: %s\n", name);
        }
    };

    // 1. #12023: Windows commit headroom margin (64 GB RAM + 16 GB pagefile = 77.7 GiB total commit)
    expect(near(ncx::win_commit_margin_gib(77.7, false), 77.7 * 0.08), "commit margin 8% on 77.7 GiB commit");
    expect(near(ncx::win_commit_margin_gib(40.0, false), 6.0), "commit margin floor 6 GiB");
    expect(near(ncx::win_commit_margin_gib(40.0, true), 8.0), "commit margin floor 8 GiB with CPU vision");
    expect(near(ncx::win_commit_usable_gib(28.0, 77.7, false), 28.0 - 77.7 * 0.08), "commit usable on 28 GiB avail commit");
    expect(near(ncx::win_commit_usable_gib(4.0, 77.7, false), 0.0), "commit usable clamps at 0");

    // 2. #12023: Explicit --ram-gib 22 bounds BOTH pinned and pageable tiers (no unbounded pageable overflow!)
    {
        bool cc = false;
        const double pin = ncx::compute_pinned_budget_gib(22.0, 50.0, 2.0, 64.0, 0.0, true, true, false, false, false, 26.0, &cc);
        expect(near(pin, 22.0) && !cc, "--ram-gib 22 pinned within commit");
        const double pg_full = ncx::compute_pageable_budget_gib(22.0, 22.0, 28.0, 4.0, 12.0, -1.0, &cc);
        expect(near(pg_full, 0.0), "--ram-gib 22 with 22 pinned leaves 0 pageable (fixes #12023 comment 4)");
        const double pg_part = ncx::compute_pageable_budget_gib(22.0, 16.5, 28.0, 4.0, 12.0, -1.0, &cc);
        expect(near(pg_part, 5.5), "--ram-gib 22 with 16.5 pinned allows 5.5 pageable");
    }

    // 3. #12023: Control passes --ram-gib 42.22 on 64 GB RAM + 16 GB pagefile (24 GB VRAM committed -> 22 GiB commit usable)
    {
        bool cc_pin = false, cc_pg = false;
        const double pin = ncx::compute_pinned_budget_gib(42.22, 48.0, 2.0, 64.0, 0.0, true, true, false, false, false, 21.8, &cc_pin);
        expect(near(pin, 21.8) && cc_pin, "Control --ram-gib 42.22 clamped to 21.8 GiB commit headroom");
        const double pg = ncx::compute_pageable_budget_gib(42.22, 21.8, 26.0, 4.0, 0.0, -1.0, &cc_pg);
        expect(near(pg, 0.0) && cc_pg, "auto pageable clamped to 0 when commit headroom exhausted");
    }

    // #13201: a page file that Windows manages can still grow. Reported on 32 GB of RAM: 5.50 GiB left of 60.61, and 27.46 more to come
    {
        const auto bytes = [](double gib) { return (uint64_t)(gib * 1073741824.0); };
        const auto pinned = [&](double growth) {
            const double avail = strata::platform::commit_available(bytes(5.50), bytes(growth)) / 1073741824.0;
            const double total = strata::platform::commit_available(bytes(60.61), bytes(growth)) / 1073741824.0;
            return ncx::compute_pinned_budget_gib(16.5, 20.0, 2.0, 31.61, 0.0, true, false, false, false, false,
                                                  ncx::win_commit_usable_gib(avail, total, false));
        };
        expect(near(pinned(0.0), 0.0), "#13201 --ram-gib 16.5 with 5.5 GiB of commit and a page file at its full size pins nothing");
        expect(near(pinned(27.46), 16.5), "#13201 --ram-gib 16.5 is kept when the page file can grow by 27.46 GiB");
    }

    // 4. #12479: Windows CUDA 32 GB RAM auto WDDM safe cap stays below 16 GiB WDDM shared cliff
    {
        const double cap_32 = ncx::win_cuda_wddm_pin_cap_gib(31.6, 22.0, 1.5, true);
        expect(cap_32 <= 12.81 && cap_32 >= 11.0, "32 GB Windows CUDA WDDM cap w/ KV+CPU vision stays safely below 16 GiB cliff");
        const double cap_64 = ncx::win_cuda_wddm_pin_cap_gib(64.0, 50.0, 0.0, false);
        expect(near(cap_64, 28.0), "64 GB Windows CUDA keeps full 28 GiB sliced cap");
        expect(ncx::is_wddm_pin_stop_error(2) && ncx::is_wddm_pin_stop_error(208) && ncx::is_wddm_pin_stop_error(712),
               "WDDM stop error recognizes OOM (2), ALREADY_MAPPED (208), AlreadyRegistered (712)");
        expect(!ncx::is_wddm_pin_stop_error(0), "cudaSuccess is not a WDDM stop error");
    }

    // 5. Linux / non-commit-limited OSes stay unaffected
    {
        bool cc = false;
        const double pin = ncx::compute_pinned_budget_gib(-1.0, 50.0, 2.0, 64.0, 0.0, false, false, false, false, false, -1.0, &cc);
        expect(near(pin, 48.0) && !cc, "Linux auto pinned keeps avail - keep");
        const double pg = ncx::compute_pageable_budget_gib(-1.0, 10.0, 40.0, 4.0, -1.0, -1.0, &cc);
        expect(near(pg, 36.0) && !cc, "Linux auto pageable keeps avail - pg_keep");
    }

    // 6. #12868: Elastic hot-pool restore subtracts live mapped KV and respects budget-free VRAM reserve
    {
        constexpr size_t GiB = 1024ull * 1024ull * 1024ull;
        constexpr size_t MiB = 1024ull * 1024ull;
        constexpr size_t gran = 2ull * MiB;
        // Partial trim leaves 1.25 GiB KV mapped: default restore must NOT grow back to full 16 GiB reserved!
        const size_t t_partial = ncx::compute_elastic_pool_restore_target(
            0, 16 * GiB, 13 * GiB, 1280 * MiB, 3 * GiB, 64 * MiB, gran);
        expect(t_partial == 16 * GiB - 1280 * MiB, "#12868 partial trim subtracts 1.25 GiB mapped KV from pool_reserved");

        // Tight --vram-reserve-mib: even if pool_reserved - kv_mapped allows 1.75 GiB more, eff_free_vram caps growth strictly under reserve
        const size_t t_capped = ncx::compute_elastic_pool_restore_target(
            0, 16 * GiB, 13 * GiB, 1280 * MiB, 576 * MiB, 64 * MiB, gran);
        expect(t_capped == 13 * GiB + 512 * MiB, "#12868 restore caps strictly within eff_free_vram - headroom");

        // Multi-slot batching: total_kv_mapped across 2 slots = 2.5 GiB
        const size_t t_batch = ncx::compute_elastic_pool_restore_target(
            0, 16 * GiB, 12 * GiB, 2560 * MiB, 4 * GiB, 64 * MiB, gran);
        expect(t_batch == 16 * GiB - 2560 * MiB, "#12868 multi-slot restore subtracts combined mapped KV");

        // Zero budget headroom: refuses any pool growth
        const size_t t_zero = ncx::compute_elastic_pool_restore_target(
            0, 16 * GiB, 13 * GiB, 0, 32 * MiB, 64 * MiB, gran);
        expect(t_zero == 13 * GiB, "#12868 eff_free_vram <= headroom blocks growth completely");

        // Full reset (kv_mapped == 0) with ample free VRAM restores full pool_reserved
        const size_t t_full = ncx::compute_elastic_pool_restore_target(
            0, 16 * GiB, 13 * GiB, 0, 4 * GiB, 64 * MiB, gran);
        expect(t_full == 16 * GiB, "#12868 full reset with headroom restores full pool_reserved");
    }

    // 7. #12873: 128 GB RAM workstation scales pinned RAM cap safely above 28 GiB while 12 GB WDDM KV reserve avoids double-subtraction
    {
        const double cap_128_512k = ncx::win_cuda_wddm_pin_cap_gib(128.0, 112.0, 5.0, false);
        expect(cap_128_512k >= 50.0 && cap_128_512k <= 58.0,
               "#12873 128 GB RAM + 512K KV headroom pins 57.5 GiB (all IQ3_S experts fit in pinned RAM, < 64 GiB WDDM cliff)");
        const double cap_64_unchanged = ncx::win_cuda_wddm_pin_cap_gib(64.0, 52.0, 0.0, false);
        expect(near(cap_64_unchanged, 28.0), "#12873 preserves 28 GiB cap on 64 GB RAM (#12479)");

        constexpr size_t GiB = 1024ull * 1024ull * 1024ull;
        constexpr size_t MiB = 1024ull * 1024ull;
        const size_t res_12 = ncx::win_wddm_kv_reserve_bytes(12 * GiB, (size_t)(1.15 * (double)GiB));
        expect(res_12 == 1280 * MiB, "#12873 12 GB card does not double-subtract kv_headroom + 1280 MiB");
        const size_t res_24 = ncx::win_wddm_kv_reserve_bytes(24 * GiB, (size_t)(1.15 * (double)GiB));
        expect(res_24 == (size_t)(1.15 * (double)GiB) + 1280 * MiB, "#12873 >16 GB card keeps full kv_headroom + 1280 MiB (#11895)");
    }

    std::printf("ncx_ram_policy_test: %s (%d failures)\n", fail ? "FAIL" : "PASS", fail);
    return fail ? 1 : 0;
}
