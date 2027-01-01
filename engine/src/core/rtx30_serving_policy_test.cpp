// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_serving_policy_test.cpp - Unit tests for RTX 30 serving policies (PR 12, PR 13, PR 14):
//   - Decode-first admission, oldest-ready fairness, canonical graph order, gap-budget spec throttle
//   - Lazy slot state allocation with bounded free list & bounded DFlash2 pinned tap pool (C64)
//   - Shared KV prefix CoW divergence at offsets 0, 1, 2, 3 (mod 4), partial-page rejection, stale epoch,
//     namespace isolation, explicit VRAM+RAM+KV admission, and 0-leak drain recovery.
#include "strata/core/rtx30_serving_policy.hpp"
#include "strata/core/shared_kv_plan.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("rtx30_serving_policy_test\n");
    {
        const std::vector<WriterSlotDemand> slots{
            {0, true, 100., 3}, {1, true, 101., 3}, {2, true, 98., 3}, {3, true, 99., 3}};
        const auto plan = plan_rtx30_writer_window(slots, 8, 102., 35., false, 0.65, 2);
        check(plan.picks.size() == 2 && plan.picks[0].slot == 2 && plan.picks[1].slot == 3 &&
              plan.total_rows == 8, "oldest two writers can use all eight verifier rows");
    }
    // Q4-1: max_writers=4 < win_cap=8 with 6 active writers wanting +2 extra rows each:
    // reserves 4 base rows for the 4 oldest writers (canonical slot order) and shares 4 spare rows evenly.
    {
        const std::vector<WriterSlotDemand> slots{
            {0, true, 95., 2}, {1, true, 100., 2}, {2, true, 90., 2},
            {3, true, 99., 2}, {4, true, 91., 2},  {5, true, 92., 2}};
        const auto plan = plan_rtx30_writer_window(slots, /*win_cap=*/8, /*now_ms=*/102., 35., false, 0.65, /*max_writers=*/4);
        check(plan.picks.size() == 4 && plan.total_rows == 8 && !plan.spec_throttled,
              "Q4-1: max_writers=4 < win_cap=8 admits 4 oldest writers using all 8 verify rows");
        check(plan.picks[0].slot == 0 && plan.picks[1].slot == 2 && plan.picks[2].slot == 4 && plan.picks[3].slot == 5 &&
              plan.picks[0].extra_rows == 1 && plan.picks[1].extra_rows == 1 &&
              plan.picks[2].extra_rows == 1 && plan.picks[3].extra_rows == 1,
              "Q4-1: 4 oldest writers sorted canonically with 1 spare draft row each");
    }

    // 1. PR 14: Decode-first admission reserves 1 row per active writer BEFORE any speculative drafts.
    {
        // 6 active writers on W8 window, each wanting +1 MTP draft: stock MTP would only fit 4 writers (8/2).
        // Decode-first MUST admit all 6 writers first (6 rows) and distribute only 2 spare rows to drafts!
        std::vector<WriterSlotDemand> slots;
        for (int i = 0; i < 6; ++i) slots.push_back({i, true, 100.0, 1});
        const auto plan = plan_rtx30_writer_window(slots, /*win_cap=*/8, /*now_ms=*/108.0, 35.0, false);
        check(plan.picks.size() == 6 && plan.total_rows == 8 && !plan.spec_throttled,
              "PR14: 6 writers on W8 admits all 6 writers first + 2 spare draft rows");
        check(plan.picks[0].extra_rows == 1 && plan.picks[1].extra_rows == 1 && plan.picks[2].extra_rows == 0,
              "PR14: spare rows distributed fairly without starving any writer");
    }

    // 2. PR 14: Oldest-ready fairness when active writers > win_cap (C16 on W8).
    {
        std::vector<WriterSlotDemand> slots;
        for (int i = 0; i < 16; ++i) {
            // Slots 12..15 have been waiting longest (oldest last_commit_ms = 50.0 vs 95.0)
            const double ts = (i >= 12) ? 50.0 : (i < 4 ? 70.0 : 95.0);
            slots.push_back({i, true, ts, 3});
        }
        const auto plan = plan_rtx30_writer_window(slots, /*win_cap=*/8, /*now_ms=*/100.0, 35.0, false);
        check(plan.picks.size() == 8 && plan.total_rows == 8,
              "PR14: C16 on W8 admits exactly 8 oldest-ready writers with 0 spare rows");
        // Chosen set must be {0,1,2,3,12,13,14,15} in canonical ascending slot order!
        std::vector<int> got;
        for (const auto& pk : plan.picks) got.push_back(pk.slot);
        check(got == std::vector<int>({0, 1, 2, 3, 12, 13, 14, 15}),
              "PR14: oldest-ready writers selected and sorted canonically for graph reuse");
    }

    // 3. PR 14: Gap-budget speculative throttle under concurrent reader OR oldest wait >= 0.65 * 35 ms.
    {
        std::vector<WriterSlotDemand> slots = {
            {0, true, 100.0, 4},
            {1, true, 100.0, 4},
            {2, true, 100.0, 4},
        };
        const auto p_free = plan_rtx30_writer_window(slots, 16, 110.0, 35.0, /*reader=*/false);
        check(!p_free.spec_throttled && p_free.total_rows == 15,
              "PR14: 3 writers idle reader within budget get full 15 rows (3x5)");
        const auto p_reader = plan_rtx30_writer_window(slots, 16, 110.0, 35.0, /*reader=*/true);
        check(p_reader.spec_throttled && p_reader.total_rows == 3,
              "PR14: concurrent 32K reader throttles speculative expansion to 3 committed rows");
        const auto p_late = plan_rtx30_writer_window(slots, 16, 124.0, 35.0, /*reader=*/false);
        check(p_late.spec_throttled && p_late.total_rows == 3,
              "PR14: oldest writer wait 24ms (>= 22.75ms) throttles speculative expansion");
    }

    // 4. PR 14: Green Context default SM partition for sm_86 cards.
    {
        check(rtx30_default_green_prefill_sms(82, 24ULL << 30) == 24,
              "PR14: RTX 3090 (82 SMs, 24 GiB) defaults to 24 prefill SMs");
        check(rtx30_default_green_prefill_sms(84, 24ULL << 30) == 24,
              "PR14: RTX 3090 Ti (84 SMs, 24 GiB) defaults to 24 prefill SMs");
        check(rtx30_default_green_prefill_sms(48, 16ULL << 30) == 16,
              "PR14: RTX A4000 (48 SMs, 16 GiB) defaults to 16 prefill SMs");
        check(rtx30_default_green_prefill_sms(28, 12ULL << 30) == 0,
              "PR14: RTX 3060 (28 SMs) stays unpartitioned by default");
    }

    // 5. PR 12: Lazy slot state with bounded free list & bounded DFlash2 pinned tap pool (C64).
    {
        SlotMemoryAccounting acc;
        acc.per_slot_device_bytes = 65863680ULL;      // 62.8125 MiB FP32 GDN+conv
        acc.per_slot_pinned_tap_bytes = 80ULL << 20;  // 80 MiB DFlash2 dpend_
        acc.max_logical_slots = 64;
        acc.max_free_list = 4;
        acc.max_pinned_tap_buffers = 4;

        check(acc.allocated_device_bytes() == 0 && acc.pinned_host_bytes() == 0 && acc.unallocated_slots() == 64,
              "PR12: C64 startup with lazy slots allocates 0 device bytes and 0 pinned bytes");

        // Burst to 10 active slots, then drain back to 0: free list caps at 4, excess 6 freed!
        int mallocs = 0, frees = 0;
        for (int i = 0; i < 10; ++i) {
            bool reused = false;
            check(lazy_slot_acquire(acc, reused) && !reused, "PR12: cold acquire allocates fresh slot");
            if (!reused) ++mallocs;
        }
        check(acc.active_slots == 10 && acc.committed_device_bytes() == 10 * acc.per_slot_device_bytes,
              "PR12: 10 active slots commit exact 10x state bytes");
        for (int i = 0; i < 10; ++i) {
            bool do_free = false;
            lazy_slot_release(acc, do_free);
            if (do_free) ++frees;
        }
        check(mallocs == 10 && frees == 6 && acc.free_list_slots == 4 && acc.active_slots == 0 &&
              acc.allocated_device_bytes() == 4 * acc.per_slot_device_bytes,
              "PR12: drain frees 6 excess slots and bounds free list to 4 (251 MiB vs 3.93 GiB)");

        // Bounded pinned tap pool caps at 4 x 80 MiB = 320 MiB (vs 5.12 GiB at C64)
        bool r = false;
        for (int i = 0; i < 4; ++i) check(pinned_tap_acquire(acc, r) && !r, "PR12: pinned tap acquire <= 4");
        check(!pinned_tap_acquire(acc, r) && acc.pinned_host_bytes() == (320ULL << 20),
              "PR12: 5th concurrent pinned tap refused at 320 MiB cap");
        bool f = false;
        pinned_tap_release(acc, f);
        check(!f && acc.pinned_tap_pooled == 1 && pinned_tap_acquire(acc, r) && r,
              "PR12: released pinned tap buffer reused without re-pinning");
    }

    // 6. PR 13: Shared KV CoW divergence at EVERY offset mod 4 (0, 1, 2, 3), partial-page rejection, & 0-leak drain.
    {
        for (int rem = 0; rem < 4; ++rem) {
            SharedKvPageCore pool;
            pool.init(64, 4);
            std::vector<int32_t> parent(64, -1), child(64, -1);
            int64_t actP = 0, actC = 0, shared = 0;
            std::string err;
            const int64_t prefix_len = 16 + rem;  // 16, 17, 18, 19
            check(pool.prepare_write(parent.data(), 64, actP, 0, prefix_len, err).ok,
                  "PR13: parent writes prefix at offset mod 4");
            check(pool.share_prefix(parent.data(), 64, child.data(), 64, actC, prefix_len, shared, err),
                  "PR13: child shares parent prefix zero-copy");
            const int64_t used_shared = pool.used_pages;
            // Child diverges by writing 1 token at pos = prefix_len
            auto res = pool.prepare_write(child.data(), 64, actC, prefix_len, 1, err);
            const size_t expect_cow = (rem == 0) ? 0u : 1u;
            check(res.ok && res.cow_copies.size() == expect_cow && pool.used_pages == used_shared + 1,
                  "PR13: divergence mod 4 triggers exact CoW copy count (0 for rem=0, 1 for rem=1..3)");
            // Parent stays intact; full drain releases 100% of physical pages!
            pool.release_from(parent.data(), actP, 0);
            pool.release_from(child.data(), actC, 0);
            check(pool.used_pages == 0 && pool.free_pages() == 64,
                  "PR13: full drain returns 100% of pages to baseline (0 leaks)");
        }
    }

    // 7. PR 13: Prefix namespace isolation, exact token & recurrent boundary verification, partial-page rejection.
    {
        PrefixNamespaceKey k1{111, 0, 222, 333, 444, 1, 0, 1};
        PrefixNamespaceKey k2 = k1;
        std::vector<int32_t> t1 = {10, 20, 30, 40, 50, 60, 70, 80};
        std::vector<int32_t> t2 = {10, 20, 30, 40, 50, 60, 70, 99};
        check(prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: exact aligned prefix + matching namespace + matching recurrent boundary allowed");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 5, 5, 4, true),
              "PR13: partial-page share into middle of page rejected when page-aligned required");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 3, 4, false),
              "PR13: mismatched recurrent GDN state boundary rejected");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 8, 8, 4, true),
              "PR13: token mismatch at last position rejected");
        k2.auth_namespace_hash = 999;
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: cross-namespace private prefix reuse rejected");
        k2 = k1;
        k2.numerical_mode = 2;
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: exact vs fast numerical mode prefix cross-reuse rejected");
    }

    // 8. PR 13: Explicit multi-resource admission across device VRAM, host RAM, and KV pages.
    {
        ExplicitResourceBudget b{};
        b.device_total_bytes = 24ULL << 30;
        b.weights_bytes = 17ULL << 30;
        b.kv_pool_bytes = 3ULL << 30;
        b.active_slot_state_bytes = 1ULL << 30;
        b.scratch_bytes = 1ULL << 30;
        b.emergency_headroom_bytes = 1ULL << 30;  // 23 GiB used -> 1 GiB VRAM headroom
        b.host_available_bytes = 64ULL << 30;
        b.host_reserve_bytes = 8ULL << 30;        // 56 GiB RAM headroom
        b.kv_free_pages = 2000;
        b.kv_evictable_idle_pages = 4000;
        b.idle_reclaimable_slots = 4;
        b.optional_draft_reclaim_bytes = 512ULL << 20;

        check(evaluate_explicit_admission(b, 512ULL << 20, 1ULL << 30, 1000, 256ULL << 20) == AdmissionAction::ADMIT,
              "PR13: request within VRAM + RAM + KV budgets admitted cleanly");
        check(evaluate_explicit_admission(b, 1280ULL << 20, 1ULL << 30, 1000, 256ULL << 20) == AdmissionAction::REDUCE_DRAFT,
              "PR13: tight VRAM sheds optional drafting before queuing");
        check(evaluate_explicit_admission(b, 512ULL << 20, 1ULL << 30, 5000, 256ULL << 20) == AdmissionAction::PARK_IDLE,
              "PR13: tight KV pages triggers idle slot parking when evictable pages cover deficit");
        check(evaluate_explicit_admission(b, 512ULL << 20, 60ULL << 30, 100, 256ULL << 20) == AdmissionAction::QUEUE_RAM,
              "PR13: host RAM pressure queues explicitly without OOM");
        check(evaluate_explicit_admission(b, 4ULL << 30, 1ULL << 30, 100, 256ULL << 20) == AdmissionAction::QUEUE_VRAM,
              "PR13: device VRAM overflow queues explicitly without OOM");
        check(evaluate_explicit_admission(b, 128ULL << 20, 1ULL << 30, 9000, 256ULL << 20) == AdmissionAction::QUEUE_KV_PAGES,
              "PR13: KV pool exhaustion queues explicitly without OOM");
    }

    std::printf("%s\n", g_fail == 0 ? "rtx30_serving_policy_test: all passed" : "rtx30_serving_policy_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
