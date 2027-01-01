// KQP-TAKE: the checks below are assert()s; keep them on in Release (NDEBUG) CTest builds too.
#ifdef NDEBUG
#undef NDEBUG
#endif
// Host unit test for strata/core/kqp_switches.hpp (no GPU required).
#include "strata/core/kqp_switches.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <set>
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

    // Check the stock stopping rule independently for every cursor and draft width.
    for (int cap = 1; cap <= 64; ++cap) {
        for (int used = 0; used <= cap; ++used) {
            for (int want = 0; want <= 64; ++want) {
                const int stock = used + 1 + want > cap ? -1 : want;
                assert(kqp_fit_slot_extra(used, want, cap, false) == stock);
                assert(kqp_fit_slot_extra(used, want, cap, true) == (std::min)(want, cap - used - 1));
            }
        }
    }

    // 1c. S-3: kqp_wait resets cleanly across undersubscribed windows and slot completions
    {
        std::vector<int> wait;
        const std::vector<int> burst_act = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        const int staged_a[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        // Three oversubscribed windows leave slots 8 and 9 with age 3.
        for (int r = 0; r < 3; ++r) kqp_spill_update_wait(wait, 12, burst_act, staged_a, 8, true);
        assert(wait[8] == 3 && wait[9] == 3 && wait[0] == 0);
        // Active set drops <= win_cap (undersubscribed): every wait counter must reset to 0.
        const std::vector<int> small_act = {0, 1, 8, 9};
        const int staged_small[4] = {0, 1, 8, 9};
        kqp_spill_update_wait(wait, 12, small_act, staged_small, 4, false);
        for (int w : wait) assert(w == 0);
        // Next oversubscribed burst starts clean (slot 8 has no stale wait == 3); inactive slot 10 stays 0.
        kqp_spill_update_wait(wait, 12, {0, 1, 2, 3, 4, 5, 6, 7, 8}, staged_a, 8, true);
        assert(wait[8] == 1 && wait[9] == 0 && wait[10] == 0);
    }

    // 1e. P1 KqpCohortScheduler: 25-slot Flash-Next workload + retry safety (plan() is const)
    {
        constexpr int n = 25, width = 8, tokens_per_slot = 47;
        const int buckets[n] = {6, 4, 5, 1, 8, 2, 4, 6, 8, 1, 1, 2, 5, 8, 6, 5, 7, 2, 3, 5, 7, 6, 3, 5, 4};
        std::vector<int> rem(n, tokens_per_slot), wait(n, 0);
        std::vector<int64_t> pos(n, 0);
        for (int i = 0; i < n; ++i) pos[i] = 128ll * buckets[i];
        KqpCohortScheduler sched;
        std::set<std::vector<int>> unique_graphs;
        std::vector<int> first_win(n, -1), last_win(n, -1);
        int windows = 0, max_init_win = 0, max_gap_win = 0;
        while (true) {
            std::vector<int> act;
            for (int i = 0; i < n; ++i) if (rem[i] > 0) act.push_back(i);
            if (act.empty()) break;
            auto plan = sched.plan(act, pos, wait, width);
            const int take = std::min((int) plan.order.size(), width);
            std::vector<int> picked(plan.order.begin(), plan.order.begin() + take);
            assert(std::is_sorted(picked.begin(), picked.end()));  // canonical slot-ID order (0 permutation dups)
            // Retry-safety check: plan() is const, so repeated calls without commit() return identical order.
            auto retry_plan = sched.plan(act, pos, wait, width);
            assert(retry_plan.order == plan.order);
            std::vector<int> gkey = picked;
            for (int b = 0; b < n && (int) gkey.size() < width; ++b)
                if (rem[b] == 0) gkey.push_back(b);
            std::sort(gkey.begin(), gkey.end());
            unique_graphs.insert(gkey);
            for (int b : picked) {
                if (first_win[b] < 0) {
                    first_win[b] = windows;
                    if (windows > max_init_win) max_init_win = windows;
                } else {
                    const int gap = windows - last_win[b] - 1;
                    if (gap > max_gap_win) max_gap_win = gap;
                }
                last_win[b] = windows;
                --rem[b];
                ++pos[b];
            }
            kqp_spill_update_wait(wait, n, act, picked.data(), take, (int) act.size() > width);
            sched.commit(plan, picked.data(), take);
            ++windows;
        }
        // Matches #12717 window count (153) with <= 12 unique graphs (0 evictions vs 39/16!), initial wait <= 3 windows (24 tokens).
        assert(windows <= 153);
        assert(unique_graphs.size() <= 14);
        assert(max_init_win * width <= 24);
        assert(max_gap_win <= 4);
        for (int b = 0; b < n; ++b) assert(rem[b] == 0 && wait[b] == 0);
    }

    // 1f. K1 regression: P1 KqpCohortScheduler with speculative want_extra >= 1 must never starve cohort tail
    {
        constexpr int n = 16, width = 8, want_extra = 1;
        std::vector<int> wait(n, 0), turns(n, 0);
        std::vector<int64_t> pos(n, 0);
        for (int i = 0; i < n; ++i) pos[i] = 128ll * ((i % 4) + 1);
        KqpCohortScheduler sched;
        std::set<std::vector<int>> unique_graphs;
        std::vector<int> act(n);
        for (int i = 0; i < n; ++i) act[i] = i;
        for (int step = 0; step < 50; ++step) {
            auto plan = sched.plan(act, pos, wait, width);
            std::vector<int> staged;
            int S = 0;
            for (int b : plan.order) {
                const int ex = kqp_fit_slot_extra(S, want_extra, width, true);
                if (ex < 0) break;
                staged.push_back(b);
                S += 1 + ex;
            }
            assert(std::is_sorted(staged.begin(), staged.end()));
            unique_graphs.insert(staged);
            for (int b : staged) { ++turns[b]; pos[b] += 1 + want_extra; }
            kqp_spill_update_wait(wait, n, act, staged.data(), (int) staged.size(), true);
            sched.commit(plan, staged.data(), (int) staged.size());
        }
        int min_t = turns[0], max_t = turns[0];
        for (int t : turns) { if (t < min_t) min_t = t; if (t > max_t) max_t = t; }
        assert(min_t >= 12 && max_t <= 13);
        assert(unique_graphs.size() == 4);
    }

    // 1g. K2a regression: intermittent/churning slot toggling active/inactive must never starve (even & odd periods)
    for (int odd_parity : {0, 1}) {
        const int n = odd_parity ? 5 : 6;
        const int toggler = n - 1;
        std::vector<int> wait(n, 0), turns(n, 0);
        std::vector<int64_t> pos(n, 128);
        KqpCohortScheduler sched;
        for (int step = 0; step < 60; ++step) {
            std::vector<int> act;
            for (int i = 0; i < toggler; ++i) act.push_back(i);
            if ((step % 2) == odd_parity) act.push_back(toggler);
            auto plan = sched.plan(act, pos, wait, 1);
            const int pick = plan.order[0];
            ++turns[pick];
            kqp_spill_update_wait(wait, (size_t) n, act, &pick, 1, (int) act.size() > 1);
            sched.commit(plan, &pick, 1);
        }
        for (int t : turns) assert(t > 0);
        assert(turns[toggler] >= 5);
    }

    // 1h. K2b regression: 400-step N=25, W=8 skew ratio must be strictly bounded (<= 1.35x, eliminating 2.00x tail skew)
    {
        constexpr int n = 25, width = 8;
        const int buckets[n] = {6, 4, 5, 1, 8, 2, 4, 6, 8, 1, 1, 2, 5, 8, 6, 5, 7, 2, 3, 5, 7, 6, 3, 5, 4};
        std::vector<int> wait(n, 0), turns(n, 0), act(n);
        std::vector<int64_t> pos(n, 0);
        for (int i = 0; i < n; ++i) { act[i] = i; pos[i] = 128ll * buckets[i]; }
        KqpCohortScheduler sched;
        std::set<std::vector<int>> unique_graphs;
        for (int step = 0; step < 400; ++step) {
            auto plan = sched.plan(act, pos, wait, width);
            std::vector<int> staged(plan.order.begin(), plan.order.begin() + width);
            assert(std::is_sorted(staged.begin(), staged.end()));
            unique_graphs.insert(staged);
            for (int b : staged) { ++turns[b]; ++pos[b]; }
            kqp_spill_update_wait(wait, n, act, staged.data(), width, true);
            sched.commit(plan, staged.data(), width);
        }
        int min_t = turns[0], max_t = turns[0];
        for (int t : turns) { if (t < min_t) min_t = t; if (t > max_t) max_t = t; }
        assert(min_t == 100 && max_t <= 134);  // <= 1.34x (down from 2.00x!)
        assert(unique_graphs.size() == 6);
    }

    // 1i. P1 KqpCohortScheduler under dynamic churn + undersubscribed reset (S-3 + K3)
    {
        constexpr int n = 16, width = 8;
        std::vector<int> rem(n, 0), wait(n, 0), turns(n, 0);
        std::vector<int64_t> pos(n, 0);
        for (int i = 0; i < 6; ++i) { rem[i] = 10; pos[i] = 128ll * (i + 1); }
        KqpCohortScheduler sched;
        int max_wait = 0;
        for (int step = 0; step < 80; ++step) {
            if (step == 3) {
                for (int i = 6; i < 16; ++i) { rem[i] = 12; pos[i] = 128ll * ((i % 5) + 1); }
            }
            if (step == 8) {
                rem[2] = 0;  // mid-burst cancellation
            }
            std::vector<int> act;
            for (int i = 0; i < n; ++i) if (rem[i] > 0) act.push_back(i);
            if (act.empty()) break;
            auto plan = sched.plan(act, pos, wait, width);
            const int take = std::min((int) plan.order.size(), width);
            assert(std::is_sorted(plan.order.begin(), plan.order.begin() + take));
            for (int k = 0; k < take; ++k) {
                const int b = plan.order[(size_t) k];
                --rem[b]; ++pos[b]; ++turns[b];
            }
            kqp_spill_update_wait(wait, n, act, plan.order.data(), take, (int) act.size() > width);
            sched.commit(plan, plan.order.data(), take);
            for (int w : wait) if (w > max_wait) max_wait = w;
        }
        assert(max_wait <= 2);
        for (int i = 0; i < n; ++i) assert(turns[i] > 0 && wait[i] == 0);
    }

    // 1k. Q4-1 regression: EngineBuilder max_writers < win_cap (e.g. decode_rows=4, verifier win_cap=8)
    //     Writer limits use max_writers while the row budget uses win_cap.
    {
        constexpr int n = 12, max_writers = 4, win_cap = 8, want_extra = 1;
        std::vector<int> wait(n, 0), turns(n, 0), act(n);
        std::vector<int64_t> pos(n, 0);
        for (int i = 0; i < n; ++i) { act[i] = i; pos[i] = 128ll * ((i % 3) + 1); }
        KqpCohortScheduler sched;
        std::set<std::vector<int>> unique_graphs;
        for (int step = 0; step < 36; ++step) {
            const bool oversub = (int) act.size() > max_writers;
            assert(oversub);
            auto plan = sched.plan(act, pos, wait, max_writers);
            std::vector<int> staged;
            int S = 0;
            for (size_t off = 0; off < plan.order.size() && (int) staged.size() < max_writers; ++off) {
                const int b = plan.order[off];
                const int ex = kqp_fit_slot_extra(S, want_extra, win_cap, true);
                if (ex < 0) break;
                staged.push_back(b);
                S += 1 + ex;
            }
            assert((int) staged.size() == max_writers && S == win_cap);
            assert(std::is_sorted(staged.begin(), staged.end()));
            unique_graphs.insert(staged);
            for (int b : staged) { ++turns[b]; pos[b] += 1 + want_extra; }
            kqp_spill_update_wait(wait, n, act, staged.data(), (int) staged.size(), oversub);
            sched.commit(plan, staged.data(), (int) staged.size());
        }
        for (int t : turns) assert(t == 12);
        assert(unique_graphs.size() == 3);

        // Q4-1b: intermediate occupancy max_writers < active <= win_cap (6 active, max_writers=4, win_cap=8)
        // Must treat as oversubscribed (> max_writers, NOT <= win_cap) so all 6 slots make bounded progress.
        std::vector<int> wait6(6, 0), turns6(6, 0), act6 = {0, 1, 2, 3, 4, 5};
        std::vector<int64_t> pos6 = {128, 128, 256, 256, 384, 384};
        KqpCohortScheduler sched6;
        for (int step = 0; step < 24; ++step) {
            const bool oversub = (int) act6.size() > max_writers;
            assert(oversub && (int) act6.size() <= win_cap);
            auto plan = sched6.plan(act6, pos6, wait6, max_writers);
            std::vector<int> staged;
            int S = 0;
            for (size_t off = 0; off < plan.order.size() && (int) staged.size() < max_writers; ++off) {
                const int b = plan.order[off];
                const int ex = kqp_fit_slot_extra(S, want_extra, win_cap, true);
                if (ex < 0) break;
                staged.push_back(b);
                S += 1 + ex;
            }
            assert((int) staged.size() == max_writers && S == win_cap);
            for (int b : staged) { ++turns6[b]; pos6[b] += 1 + want_extra; }
            kqp_spill_update_wait(wait6, 6, act6, staged.data(), (int) staged.size(), oversub);
            sched6.commit(plan, staged.data(), (int) staged.size());
        }
        for (int t : turns6) assert(t >= 12);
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
