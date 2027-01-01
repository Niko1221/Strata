// KQP-TAKE: the checks below are assert()s; keep them on in Release (NDEBUG) CTest builds too.
#ifdef NDEBUG
#undef NDEBUG
#endif
// Host unit test for strata/core/kqp_switches.hpp (no GPU required).
#include "strata/core/kqp_switches.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

using namespace strata::core;

int main() {
    // 1. Device matching and clean refusal on unsupported devices
    assert(kqp_metal_device_ok("Apple M5 Max"));
    assert(kqp_metal_device_ok("Apple M4 Max"));
    assert(kqp_metal_device_ok("Apple M1 Ultra"));
    assert(!kqp_metal_device_ok("NVIDIA GeForce RTX 5080"));
    assert(!kqp_metal_device_ok("AMD Radeon RX 7900 XTX"));
    assert(!kqp_metal_device_ok(""));

    assert(kqp_spill_device_ok(true, 16ull << 30));
    assert(kqp_spill_device_ok(true, 8ull << 30));
    assert(!kqp_spill_device_ok(false, 128ull << 30));  // UMA / integrated must refuse cleanly
    assert(!kqp_spill_device_ok(true, 0));

    // Keep locality for fresh writers. Among overdue writers, distance alone
    // can keep the same slot out of every window.
    assert(kqp_spill_slot_key(0, 128, 1) == kqp_spill_slot_key(1, 128, 1));
    assert(kqp_spill_slot_key(2, 128, 1) < kqp_spill_slot_key(2, 256, 1));
    assert(kqp_spill_slot_key(3, 512, 1) < kqp_spill_slot_key(2, 128, 1));
    {
        constexpr int n = 25, width = 8;
        const int buckets[n] = {6, 4, 5, 1, 8, 2, 4, 6, 8, 1, 1, 2, 5, 8, 6, 5, 7, 2, 3, 5, 7, 6, 3, 5, 4};
        int wait[n]{}, written[n]{}, next = 0;
        for (int step = 0; step < 200; ++step) {
            std::vector<int> order;
            for (int i = 0; i < n; ++i) order.push_back((next + i) % n);
            auto pos = [&](int i) { return 128 * buckets[i] + written[i]; };
            const int anchor = pos(next) >> 7;
            auto key = [&](int i) { return kqp_spill_slot_key(wait[i], pos(i), anchor); };
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key(a) < key(b); });
            next = (order[width - 1] + 1) % n;
            for (int& age : wait) ++age;
            for (int i = 0; i < width; ++i) {
                ++written[order[i]];
                wait[order[i]] = 0;
            }
            for (int age : wait) assert(age < 2 + (n + width - 1) / width);
        }
        for (int count : written) assert(count > 0);
    }

    // 2. Uniform vs calibrated STRP detection (40 x 256)
    const int64_t NL = 40, NE = 256;
    std::vector<std::pair<int32_t, int32_t>> empty_prof;
    assert(kqp_profile_is_uniform(empty_prof, NL, NE));

    std::vector<std::pair<int32_t, int32_t>> exp_major;
    exp_major.reserve((size_t) (NL * NE));
    for (int32_t e = 0; e < NE; ++e)
        for (int32_t l = 0; l < NL; ++l) exp_major.emplace_back(l, e);
    assert(kqp_profile_is_uniform(exp_major, NL, NE));

    std::vector<std::pair<int32_t, int32_t>> lay_major;
    lay_major.reserve((size_t) (NL * NE));
    for (int32_t l = 0; l < NL; ++l)
        for (int32_t e = 0; e < NE; ++e) lay_major.emplace_back(l, e);
    assert(kqp_profile_is_uniform(lay_major, NL, NE));

    auto calibrated = exp_major;
    std::swap(calibrated[0], calibrated[500]);
    assert(!kqp_profile_is_uniform(calibrated, NL, NE));

    // 3. Extended fast-adapt coverage & Zipf-head hot-set pin rules
    assert(!kqp_spill_fast_adapt_applies(0.10));
    assert(kqp_spill_fast_adapt_applies(0.38));  // 8 GB Q3_K_XXS
    assert(kqp_spill_fast_adapt_applies(0.63));  // 16 GB Q4_K_S
    assert(kqp_spill_fast_adapt_applies(0.73));  // 16 GB Q3_K_XL
    assert(kqp_spill_fast_adapt_applies(0.85));  // 16 GB Q3_K
    assert(!kqp_spill_fast_adapt_applies(1.00)); // all-resident

    assert(kqp_spill_pin_frac(0.63, false) == 0.0);  // never pin uniform placeholder
    assert(kqp_spill_pin_frac(0.63, true) == 0.35);  // 16 GB spill
    assert(kqp_spill_pin_frac(0.38, true) == 0.20);  // 8 GB spill
    assert(kqp_spill_pin_frac(0.10, true) == 0.0);   // tiny cache: no blind pin

    // 4. Hybrid CPU+PCIe in fast mode vs all-GPU in EXACT mode
    assert(kqp_spill_want_all_gpu(true, 0, 0.38, 8.0));    // EXACT always forces all-GPU (0% CPU rounding)
    assert(kqp_spill_want_all_gpu(true, 16, 0.38, 8.0));   // EXACT in batch too
    assert(!kqp_spill_want_all_gpu(false, 0, 0.63, 44.5)); // Fast mode keeps CPU+GPU resident overlap
    assert(!kqp_spill_want_all_gpu(false, 0, 0.63, 8.0));  // RTX 5060 Ti PCIe 3.0 x8 -> hybrid CPU+PCIe
    assert(!kqp_spill_want_all_gpu(false, 0, 0.38, 44.5)); // 8 GB cap C1 -> hybrid CPU+PCIe (~2x miss BW)
    assert(!kqp_spill_want_all_gpu(false, 16, 0.63, 44.5));// Parallel batch -> hybrid CPU+PCIe

    // 5. Async layer l+1 cold-expert PCIe DMA prefetch auto-sizing (ForesightSwap)
    const uint64_t slot_bytes = 40ull * (1600ull << 10);  // ~62.5 MiB per slot across 40 layers
    assert(kqp_spill_fs_auto_slots(false, false, 16ull << 30, 1ull << 30, slot_bytes) == 0); // switch off
    assert(kqp_spill_fs_auto_slots(true, true, 16ull << 30, 1ull << 30, slot_bytes) == 0);   // all resident
    assert(kqp_spill_fs_auto_slots(true, false, 16ull << 30, 512ull << 20, slot_bytes) == 4);// 16 GB w/ 512 MiB free -> 4
    assert(kqp_spill_fs_auto_slots(true, false, 8ull << 30, 512ull << 20, slot_bytes) == 2); // 8 GB -> 2
    assert(kqp_spill_fs_auto_slots(true, false, 16ull << 30, 260ull << 20, slot_bytes) == 1);// tight VRAM -> scale down to 1
    assert(kqp_spill_fs_auto_slots(true, false, 16ull << 30, 180ull << 20, slot_bytes) == 0);// below 192 MiB headroom -> 0
    assert(kqp_spill_fs_auto_budget() == 256);
    assert(kqp_spill_fs_auto_depth(false) == 2);
    assert(kqp_spill_fs_auto_depth(true) == 4);

    // Different permutations of the same spill window produce the same slot order.
    {
        std::vector<int> ord_a = {0, 7, 14, 21, 2, 12, 15, 16, 8, 9};
        std::vector<int> ord_b = {12, 15, 2, 7, 14, 21, 0, 16, 8, 9};
        assert(kqp_canonicalize_window_prefix(ord_a, 8) == 16);
        assert(kqp_canonicalize_window_prefix(ord_b, 8) == 16);
        assert(std::is_sorted(ord_a.begin(), ord_a.begin() + 8));
        assert(std::equal(ord_a.begin(), ord_a.begin() + 8, ord_b.begin()));
        // Remaining tail beyond win_cap stays untouched
        assert(ord_a[8] == 8 && ord_a[9] == 9);
    }

    {
        // Only the four selected writers count, even with room for eight rows.
        constexpr int max_writers = 4;
        std::vector<int> ord = {9, 3, 7, 1, 11, 5, 2, 8, 4, 6};
        const int last_picked = kqp_canonicalize_window_prefix(ord, max_writers);
        assert(last_picked == 1);
        assert(ord[0] == 1 && ord[1] == 3 && ord[2] == 7 && ord[3] == 9);
        assert(ord[4] == 11);  // tail beyond max_writers untouched
    }

    std::printf("kqp_switches_test: ALL PASS\n");
    return 0;
}
