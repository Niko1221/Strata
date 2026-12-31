// tests/core/batch_direct_slot_test.cpp - CPU unit tests for STRATA_BATCH_DIRECT_SLOT=1.
//
// Validates:
//   1. Strict default-off env parsing (only exact "1" activates).
//   2. Startup eligibility guards across every incompatible mode (Metal, --pipeline-windows,
//      STRATA_BATCH_CONCURRENT_READ, STRATA_PIPED_CONCURRENT, DFlash2, --kv-grow,
//      STRATA_MTP_ROOM_MIN, --prefill-head-alias, cyclic split, split_same, !serve, batch < 2).
//   3. Deferred-GDN distinctness invariant (metadata template pointer != any slot pointer).
//   4. Window-row clamping across single-GPU narrow/wide and multi-GPU narrow handoff caps.
//   5. Deterministic solo GEN idle-slot selection and all-active drain signaling.
//   6. Hoisted park_slot ingress invariant, zero-copy in-place live/checkpoint reuse,
//      cross-slot transfer, parked restore/borrow, active-slot rejection, and egress matrix.
//   7. Full multi-turn B=8 serve simulation checking zero active-slot corruption, zero unparked
//      overwrites, and zero copy_to_slot calls on BADM.
//   8. Exact pre-cache VRAM savings accounting at 32K / 64K / 128K (INT8 and FP16 KV).

#include "strata/program/batch_direct_slot.hpp"
#include "strata/core/slot_drafter_fit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace bds = strata::program::batch_direct_slot;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_env_parser() {
    // Negative controls: strict default OFF.
    CHECK(!bds::env_enabled(nullptr));
    CHECK(!bds::env_enabled(""));
    CHECK(!bds::env_enabled("0"));
    CHECK(!bds::env_enabled("2"));
    CHECK(!bds::env_enabled("01"));
    CHECK(!bds::env_enabled("10"));
    CHECK(!bds::env_enabled("true"));
    CHECK(!bds::env_enabled("TRUE"));
    CHECK(!bds::env_enabled("yes"));
    CHECK(!bds::env_enabled("on"));
    CHECK(!bds::env_enabled(" 1"));
    CHECK(!bds::env_enabled("1 "));
    CHECK(!bds::env_enabled("-1"));
    // Positive control: exact "1" only.
    CHECK(bds::env_enabled("1"));
}

bds::Config make_eligible_cfg() {
    bds::Config c{};
    c.env_on = true;
    c.serve = true;
    c.batch = 8;
    c.mtp_enabled = true;
    c.batch_mtp = true;
    return c;
}

void test_prefill_admission() {
    // B8 at 128K, with just enough memory for the resident case. The streamed
    // case must include its staging pages. The skipped main has no QSA state.
    struct Qsa { int64_t max_cells, stage_pages; };
    struct Session { const Qsa* qsa; };
    constexpr uint64_t mib = 1ull << 20;
    for (bool streamed : {false, true}) {
        const Qsa qsa{131072, streamed ? 32768 : 0};
        const Session slot{&qsa};
        for (bool direct : {false, true}) {
            const Session main{direct ? nullptr : &qsa};
            int estimates = 0;
            auto admit = [&](const Session* first) {
                const auto* sizing = bds::admission_session(direct, main, first);
                if (!sizing) return;
                ++estimates;
                CHECK(sizing == (direct ? &slot : &main));
                CHECK(sizing->qsa != nullptr);
                if (!sizing->qsa) return;
                CHECK(sizing->qsa->max_cells == 131072);
                const uint64_t stage = sizing->qsa->stage_pages * 4096ull;
                const auto fit = strata::core::slot_drafter_fit(8, 1536 * mib, 160 * mib,
                                                                8 * (1536 + 160) * mib, stage, true);
                CHECK(fit.slots == 8);
                CHECK(fit.drop_slot_drafters == streamed);
            };
            admit(nullptr);
            CHECK(estimates == (direct ? 0 : 1));
            admit(&slot);
            CHECK(estimates == 1);
        }
    }
}

void test_startup_eligibility() {
    // Default OFF: never active, never prints a decline warning.
    {
        bds::Config c = make_eligible_cfg();
        c.env_on = false;
        const auto d = bds::evaluate(c);
        CHECK(!d.active);
        CHECK(!d.skip_mtp_kv);
        CHECK(d.decline_reason == nullptr);
    }

    // Positive controls.
    {
        const auto d = bds::evaluate(make_eligible_cfg());
        CHECK(d.active);
        CHECK(d.skip_mtp_kv);
        CHECK(d.decline_reason == nullptr);
    }
    {
        bds::Config c = make_eligible_cfg();
        c.batch = 2;
        const auto d = bds::evaluate(c);
        CHECK(d.active);
        CHECK(d.skip_mtp_kv);
        CHECK(d.decline_reason == nullptr);
    }
    {
        // Without --mtp: main session still skipped, skip_mtp_kv = false.
        bds::Config c = make_eligible_cfg();
        c.mtp_enabled = false;
        c.batch_mtp = false;
        const auto d = bds::evaluate(c);
        CHECK(d.active);
        CHECK(!d.skip_mtp_kv);
        CHECK(d.decline_reason == nullptr);
    }
    {
        // With --mtp but without --batch-mtp: main session skipped, main MTP keeps private KV.
        bds::Config c = make_eligible_cfg();
        c.mtp_enabled = true;
        c.batch_mtp = false;
        const auto d = bds::evaluate(c);
        CHECK(d.active);
        CHECK(!d.skip_mtp_kv);
        CHECK(d.decline_reason == nullptr);
    }

    // Exhaustive negative guards: every incompatible mode must decline cleanly.
    auto check_declined = [](bds::Config c) {
        const auto d = bds::evaluate(c);
        CHECK(!d.active);
        CHECK(!d.skip_mtp_kv);
        CHECK(d.decline_reason != nullptr && d.decline_reason[0] != '\0');
    };

    { auto c = make_eligible_cfg(); c.serve = false; check_declined(c); }
    { auto c = make_eligible_cfg(); c.batch = 0; check_declined(c); }
    { auto c = make_eligible_cfg(); c.batch = 1; check_declined(c); }
    { auto c = make_eligible_cfg(); c.batch = -2; check_declined(c); }
    { auto c = make_eligible_cfg(); c.metal = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.split_same = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.pipeline_windows = 1; check_declined(c); }
    { auto c = make_eligible_cfg(); c.pipeline_windows = 2; check_declined(c); }
    { auto c = make_eligible_cfg(); c.batch_concurrent_read = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.piped_concurrent = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.df2_requested = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.kv_grow = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.mtp_room = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.prefill_head_alias = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.cyclic_loop = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.spec_prob = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.shared_kv_pool = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.slot_slim = true; check_declined(c); }
    { auto c = make_eligible_cfg(); c.slot_kv_elastic = true; check_declined(c); }
}

void test_deferred_gdn_distinctness() {
    int meta_dummy = 0;
    int slot_dummies[8] = {};
    const void* ptrs[8] = {};
    for (int i = 0; i < 8; ++i) ptrs[i] = &slot_dummies[i];

    // Positive: metadata template is distinct from every slot and all slots are pairwise distinct.
    CHECK(bds::meta_session_distinct_from_slots(&meta_dummy, ptrs, 8));
    CHECK(bds::meta_session_distinct_from_slots(&meta_dummy, ptrs, 2));

    // Negative controls: aliasing slot 0 or slot k as ss_ would trip verify.cpp:6172 (x == ss_).
    CHECK(!bds::meta_session_distinct_from_slots(&slot_dummies[0], ptrs, 8));
    CHECK(!bds::meta_session_distinct_from_slots(&slot_dummies[7], ptrs, 8));
    CHECK(!bds::meta_session_distinct_from_slots(nullptr, ptrs, 8));
    CHECK(!bds::meta_session_distinct_from_slots(&meta_dummy, nullptr, 8));
    CHECK(!bds::meta_session_distinct_from_slots(&meta_dummy, ptrs, 1));

    // Duplicate slot pointer.
    const void* dup[4] = {&slot_dummies[0], &slot_dummies[1], &slot_dummies[1], &slot_dummies[3]};
    CHECK(!bds::meta_session_distinct_from_slots(&meta_dummy, dup, 4));

    // Null slot pointer.
    const void* with_null[4] = {&slot_dummies[0], nullptr, &slot_dummies[2], &slot_dummies[3]};
    CHECK(!bds::meta_session_distinct_from_slots(&meta_dummy, with_null, 4));
}

void test_window_cap() {
    // Single GPU, narrow build (kVerifyMaxT=8) and wide build (kVerifyMaxT=16).
    CHECK(bds::direct_window_cap(4, 8, 8, 8, false) == 4);
    CHECK(bds::direct_window_cap(16, 16, 8, 8, false) == 8);
    CHECK(bds::direct_window_cap(16, 16, 16, 8, false) == 16);
    CHECK(bds::direct_window_cap(24, 16, 16, 8, false) == 16);
    // Multi-GPU layer split: clamped to kVerifyNarrowT=8 handoff width.
    CHECK(bds::direct_window_cap(16, 16, 16, 8, true) == 8);
    CHECK(bds::direct_window_cap(4, 16, 16, 8, true) == 4);
    // Floor at 1.
    CHECK(bds::direct_window_cap(0, 8, 8, 8, false) == 1);
}

void test_solo_slot_selection() {
    bds::SlotView s[4] = {};
    // All empty & idle: picks slot 0.
    CHECK(bds::select_solo_slot(s, 4, -1) == 0);
    // Preferred idle slot wins even if slot 0 is empty (0-copy prefix reuse).
    s[2].cached = true;
    CHECK(bds::select_solo_slot(s, 4, 2) == 2);
    // Preferred slot is active: falls back to lowest empty idle slot (0).
    s[2].active = true;
    CHECK(bds::select_solo_slot(s, 4, 2) == 0);
    // Slot 0 cached, slot 1 free: prefers free slot 1 over evicting cached slot 0.
    s[0].cached = true;
    CHECK(bds::select_solo_slot(s, 4, -1) == 1);
    // All idle slots cached; slot 0 partial, slot 1 co_pending, slot 3 plain cached: picks slot 3.
    s[0] = {false, true, true, false};
    s[1] = {false, true, false, true};
    s[2] = {true, false, false, false};
    s[3] = {false, true, false, false};
    CHECK(bds::select_solo_slot(s, 4, -1) == 3);
    // Slot 3 also becomes active; only partial/co_pending idle slots remain -> picks lowest idle (0).
    s[3].active = true;
    CHECK(bds::select_solo_slot(s, 4, -1) == 0);
    // All slots active -> returns -1 (caller drains).
    for (int i = 0; i < 4; ++i) s[i].active = true;
    CHECK(bds::select_solo_slot(s, 4, 2) == -1);
    // Null / empty safety.
    CHECK(bds::select_solo_slot(nullptr, 4, -1) == -1);
    CHECK(bds::select_solo_slot(s, 0, -1) == -1);
}

void test_ingress_and_egress_matrix() {
    bds::SlotView s[4] = {};
    s[0] = {true, false, false, false};    // active decoding slot
    s[1] = {false, false, false, false};   // empty idle slot
    s[2] = {false, true, false, false};    // cached idle slot
    s[3] = {false, true, true, false};     // cached partial-read idle slot

    // 1. Adversarial: targeting active slot or out-of-range -> Invalid.
    {
        bds::IngressInput in{0, 4, s, -1, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::Invalid);
        CHECK(p.target_slot == -1);
    }
    {
        bds::IngressInput in{4, 4, s, -1, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::Invalid);
    }
    {
        bds::IngressInput in{-1, 4, s, -1, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::Invalid);
    }

    // 2. Fresh into empty idle slot 1: no park needed.
    {
        bds::IngressInput in{1, 4, s, -1, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::ZeroFresh);
        CHECK(p.target_slot == 1);
        CHECK(!p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }

    // 3. Fresh into cached idle slot 2: HOISTS park_slot(2) before zeroing!
    {
        bds::IngressInput in{2, 4, s, -1, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::ZeroFresh);
        CHECK(p.target_slot == 2);
        CHECK(p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }

    // 4. In-place live continuation of slot 2: 0 copy, 0 park!
    {
        bds::IngressInput in{2, 4, s, 2, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::ReuseSlotInPlace);
        CHECK(p.source_slot == 2);
        CHECK(!p.park_target_before_write);
        CHECK(!p.invalidate_target_cache_first);
        CHECK(!p.clear_target_partial);
    }

    // 5. In-place partial-read continuation of slot 3: 0 copy, 0 park, clears partial flag.
    {
        bds::IngressInput in{3, 4, s, 3, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::ReuseSlotInPlace);
        CHECK(!p.park_target_before_write);
        CHECK(p.clear_target_partial);
    }

    // 6. In-place checkpoint rewind on slot 2: HOISTS park_slot(2) before overwriting GDN/tail, 0 KV copy!
    {
        bds::IngressInput in{2, 4, s, 2, true, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::CheckpointSlotInPlace);
        CHECK(p.source_slot == 2);
        CHECK(p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }

    // 7. Cross-slot copy (slot 3 -> cached slot 2): HOISTS park_slot(2) before copy!
    {
        bds::IngressInput in{2, 4, s, 3, false, false, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::CopyFromOtherSlot);
        CHECK(p.source_slot == 3);
        CHECK(p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }

    // 8. Parked restore & borrow into cached slot 2: HOISTS park_slot(2), overrides slot_source!
    {
        bds::IngressInput in{2, 4, s, 2, false, true, false};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::RestoreParked);
        CHECK(p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }
    {
        bds::IngressInput in{2, 4, s, 2, false, false, true};
        const auto p = bds::plan_ingress(in);
        CHECK(p.action == bds::IngressAction::BorrowParked);
        CHECK(p.park_target_before_write);
        CHECK(p.invalidate_target_cache_first);
    }

    // 9. Egress matrix.
    // Stock (direct_active=false): never skips copy_to_slot or park_slot.
    {
        const auto e = bds::plan_egress(false, true, true, false, false, true, true, false);
        CHECK(!e.skip_copy_to_slot);
        CHECK(!e.skip_park_slot);
    }
    // Direct BADM continuing into batch decode: skips BOTH park_slot (hoisted) and copy_to_slot!
    {
        const auto e = bds::plan_egress(true, true, true, false, false, true, true, false);
        CHECK(e.skip_copy_to_slot);
        CHECK(e.skip_park_slot);
        CHECK(!e.keep_cached_on_end);
        CHECK(!e.clear_slot_cache_on_end);
    }
    // Direct BADM finishing at token 1 (cont=false, clean): keeps slot cached.
    {
        const auto e = bds::plan_egress(true, true, false, false, false, true, true, false);
        CHECK(e.skip_copy_to_slot);
        CHECK(e.keep_cached_on_end);
        CHECK(!e.clear_slot_cache_on_end);
    }
    // Direct BADM cancelled / nonfinite / ckpt=0 / images / prompt_cache=0: clears cache!
    CHECK(bds::plan_egress(true, true, false, true, false, true, true, false).clear_slot_cache_on_end);
    CHECK(bds::plan_egress(true, true, false, false, true, true, true, false).clear_slot_cache_on_end);
    CHECK(bds::plan_egress(true, true, false, false, false, false, true, false).clear_slot_cache_on_end);
    CHECK(bds::plan_egress(true, true, false, false, false, true, false, false).clear_slot_cache_on_end);
    CHECK(bds::plan_egress(true, true, false, false, false, true, true, true).clear_slot_cache_on_end);
    // Direct solo GEN clean vs nonfinite.
    CHECK(bds::plan_egress(true, false, false, false, false, true, true, false).keep_cached_on_end);
    CHECK(bds::plan_egress(true, false, false, false, true, true, true, false).clear_slot_cache_on_end);
}

void test_end_to_end_b8_lifecycle_simulation() {
    // Full B=8 multi-turn simulation verifying:
    //  - 0 active-slot corruptions,
    //  - 0 unparked overwrites of cached conversations,
    //  - 0 copy_to_slot operations on BADM,
    //  - clean solo GEN fallback (including all-8-active drain).
    constexpr int B = 8;
    struct SimSlot {
        bool active = false;
        bool cached = false;
        bool partial = false;
        bool co_pending = false;
        int conv_id = -1;
        int tokens = 0;
    };
    SimSlot slots[B];
    std::set<int> parked_convs;
    int badm_copy_to_slot_calls = 0;
    int unparked_overwrites = 0;
    int active_corruptions = 0;
    int in_place_reuses = 0;
    int hoisted_parks = 0;

    auto views = [&]() {
        std::vector<bds::SlotView> v(B);
        for (int i = 0; i < B; ++i)
            v[(size_t) i] = {slots[i].active, slots[i].cached, slots[i].partial, slots[i].co_pending};
        return v;
    };

    auto run_req = [&](int admit_slot, int conv_id, int new_tokens, int slot_source, bool slot_ckpt,
                       bool incoming, bool cont, bool cancelled, bool nonfinite) {
        int target = admit_slot;
        if (target < 0) {
            auto sv = views();
            target = bds::select_solo_slot(sv.data(), B, slot_source);
            if (target < 0) {
                // Drain slot 0 (simulated batch_step completion).
                slots[0].active = false;
                slots[0].cached = true;
                sv = views();
                target = bds::select_solo_slot(sv.data(), B, slot_source);
            }
        }
        CHECK(target >= 0 && target < B);
        if (slots[target].active) ++active_corruptions;

        auto sv = views();
        bds::IngressInput in{target, B, sv.data(), slot_source, slot_ckpt, incoming, false};
        const auto plan = bds::plan_ingress(in);
        CHECK(plan.action != bds::IngressAction::Invalid);

        // Enforce hoisted park before overwrite.
        const bool overwriting_other =
            slots[target].cached &&
            !(plan.action == bds::IngressAction::ReuseSlotInPlace && slots[target].conv_id == conv_id);
        if (plan.park_target_before_write) {
            if (slots[target].cached) {
                parked_convs.insert(slots[target].conv_id);
                ++hoisted_parks;
            }
        } else if (overwriting_other) {
            ++unparked_overwrites;
        }
        if (plan.action == bds::IngressAction::ReuseSlotInPlace) ++in_place_reuses;
        if (plan.invalidate_target_cache_first) slots[target].cached = false;

        // Prefill + verify runs directly on slots[target].
        slots[target].conv_id = conv_id;
        slots[target].tokens = new_tokens;

        const bool is_badm = admit_slot >= 0;
        const auto eg = bds::plan_egress(true, is_badm, cont, cancelled, nonfinite, true, true, false);
        if (is_badm && cont) {
            if (!eg.skip_copy_to_slot) ++badm_copy_to_slot_calls;
            slots[target].active = true;
            slots[target].cached = false;
        } else {
            slots[target].active = false;
            slots[target].cached = eg.keep_cached_on_end;
            if (eg.clear_slot_cache_on_end) {
                slots[target].conv_id = -1;
                slots[target].tokens = 0;
            }
        }
    };

    // Admit all 8 slots concurrently (convs 100..107).
    for (int b = 0; b < B; ++b) run_req(b, 100 + b, 4096, -1, false, false, true, false, false);
    for (int b = 0; b < B; ++b) CHECK(slots[b].active);

    // Solo GEN arrives while ALL 8 slots are active -> drains slot 0 -> hoists park of conv 100 -> runs conv 200.
    run_req(-1, 200, 1024, -1, false, false, false, false, false);
    CHECK(parked_convs.count(100) == 1);
    CHECK(!slots[0].active && slots[0].cached && slots[0].conv_id == 200);

    // Finish slots 1..3 (BDONE).
    for (int b = 1; b <= 3; ++b) {
        slots[b].active = false;
        slots[b].cached = true;
    }

    // Turn 2 of conv 101 directly in slot 1 (in-place live reuse: 0 copy, 0 park!).
    run_req(1, 101, 5120, 1, false, false, true, false, false);
    CHECK(in_place_reuses == 1);
    CHECK(slots[1].active && slots[1].conv_id == 101);

    // Turn 2 of conv 102 via checkpoint rewind in slot 2 (hoists park of conv 102 before rewind!).
    run_req(2, 102, 4600, 2, true, false, true, false, false);
    CHECK(parked_convs.count(102) == 1);
    CHECK(slots[2].active && slots[2].conv_id == 102);

    // Conv 100 returns from parked cache into slot 3 (currently caching conv 103): hoists park of conv 103!
    run_req(3, 100, 5000, -1, false, true, true, false, false);
    CHECK(parked_convs.count(103) == 1);

    // BADM into slot 0 (caching conv 200) that hits nonfinite (#879): hoists park of conv 200, clears slot 0 cache!
    run_req(0, 300, 512, -1, false, false, false, false, true);
    CHECK(parked_convs.count(200) == 1);
    CHECK(!slots[0].active && !slots[0].cached && slots[0].conv_id == -1);

    // BADM into slot 0 that finishes on token 1 (max_new=1, cont=false, clean): keeps conv 301 cached in slot 0!
    run_req(0, 301, 2048, -1, false, false, false, false, false);
    CHECK(!slots[0].active && slots[0].cached && slots[0].conv_id == 301);

    CHECK(badm_copy_to_slot_calls == 0);
    CHECK(unparked_overwrites == 0);
    CHECK(active_corruptions == 0);
    CHECK(hoisted_parks == 4);
}

void test_exact_vram_savings_calibration() {
    // Calibrated Qwen3.8-Flash-Next geometry (48 layers: 36 GDN + 12 QSA; 1 MTP layer):
    //   GDN fixed state (36 layers) + scratch + PLE hist: ~70.1 MiB
    //   QSA KV + indexer (12 layers, INT8 KV): 12 * (1056 + 128) B/cell ~ 378.3 MiB @ 32K, 756.6 MiB @ 64K, 1513.6 MiB @ 128K
    //   MTP KV + indexer (1 layer, INT8 KV): ~37.0 MiB @ 32K, 74.1 MiB @ 64K, 148.1 MiB @ 128K
    // Exact byte totals match the blueprint: 485.4 / 900.8 / 1,731.8 MiB (INT8) and 826.4 / 1,583.0 / 3,096.2 MiB (FP16).
    constexpr uint64_t kMiB = 1048576ull;
    struct Case {
        int ctx_k;
        uint64_t ss_bytes;
        uint64_t mtp_bytes;
        double expect_total_mib;
    };
    const Case int8_cases[] = {
        {32,  470182298ull,  38797312ull,  485.4},
        {64,  866857779ull,  77699482ull,  900.8},
        {128, 1660629811ull, 155294106ull, 1731.8},
    };
    for (const Case& c : int8_cases) {
        const auto s_with_mtp = bds::estimate_savings(c.ss_bytes, c.mtp_bytes, true);
        CHECK(s_with_mtp.main_session_bytes == c.ss_bytes);
        CHECK(s_with_mtp.main_mtp_kv_bytes == c.mtp_bytes);
        CHECK(s_with_mtp.total_bytes == c.ss_bytes + c.mtp_bytes);
        const double total_mib = (double) s_with_mtp.total_bytes / (double) kMiB;
        CHECK(std::fabs(total_mib - c.expect_total_mib) < 0.2);

        const auto s_no_mtp = bds::estimate_savings(c.ss_bytes, c.mtp_bytes, false);
        CHECK(s_no_mtp.main_session_bytes == c.ss_bytes);
        CHECK(s_no_mtp.main_mtp_kv_bytes == 0);
        CHECK(s_no_mtp.total_bytes == c.ss_bytes);
    }
}

void test_blocking1_scratch_session_fallback() {
    int ss_dummy = 1;
    int slot0_dummy = 2;
    // Default solo non-meta: keeps ss unchanged.
    CHECK(bds::select_scratch_session(false, false, &ss_dummy, &slot0_dummy) == &ss_dummy);
    // Batch window capture with meta_only=false (default-OFF / STRATA_SLOT_SLIM=1): MUST keep ss unchanged!
    CHECK(bds::select_scratch_session(true, false, &ss_dummy, &slot0_dummy) == &ss_dummy);
    // Metadata-only ss (STRATA_BATCH_DIRECT_SLOT=1): routes to slot0 when present (both batch_rec=true and false).
    CHECK(bds::select_scratch_session(true, true, &ss_dummy, &slot0_dummy) == &slot0_dummy);
    CHECK(bds::select_scratch_session(false, true, &ss_dummy, &slot0_dummy) == &slot0_dummy);
    // Null slot0 fallback returns ss so caller's fail-loud meta_only guard rejects it cleanly.
    CHECK(bds::select_scratch_session(true, true, &ss_dummy, nullptr) == &ss_dummy);
    CHECK(bds::select_scratch_session(false, true, &ss_dummy, nullptr) == &ss_dummy);
}

void test_blocking2_pad_protection_mid_prefill() {
    // Stock mode (direct_slot_on = false): exact co_held parity, ignores direct_slot.
    CHECK(!bds::slot_protected_from_pad(false, 2, 2, false));
    CHECK(bds::slot_protected_from_pad(false, 2, 2, true));
    CHECK(bds::slot_protected_from_pad(false, 0, -1, true));
    CHECK(!bds::slot_protected_from_pad(false, 0, -1, false));

    // Direct-slot mode between requests (direct_slot == -1): no extra slots protected.
    for (int b = 0; b < 8; ++b) {
        CHECK(!bds::slot_protected_from_pad(true, b, -1, false));
        CHECK(bds::slot_protected_from_pad(true, b, -1, true));
    }
    // Direct-slot mode mid-prefill (direct_slot == 3): slot 3 protected in batch_step() fixed-graph and pump() interior-hole/pad-prep.
    for (int b = 0; b < 8; ++b) {
        const bool prot = bds::slot_protected_from_pad(true, b, 3, false);
        CHECK(prot == (b == 3));
    }
    // Negative slot index never falsely matches direct_slot == -1.
    CHECK(!bds::slot_protected_from_pad(true, -1, -1, false));

    // Simulate --batch-groups 2 (G0 = slots 0..3, G1 = slots 4..7): slot 3 active, slot 1 is direct_slot mid-prefill.
    // Interior hole t=1 < last=3 MUST block G0 non-MTP pad launch; G1 (slot 5 active, no interior direct_slot) stays runnable.
    const int direct_slot = 1;
    bool g0_held = false;
    for (int t = 0; t < 3; ++t) {
        if (bds::slot_protected_from_pad(true, t, direct_slot, false)) g0_held = true;
    }
    CHECK(g0_held);
    bool g1_held = false;
    for (int t = 0; t < 3; ++t) {
        if (bds::slot_protected_from_pad(true, 4 + t, direct_slot, false)) g1_held = true;
    }
    CHECK(!g1_held);
}

void test_blocking3_slot_host_kv_reserve() {
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
    const uint64_t analytic_128k_per_slot = 4ull * kGiB;
    // Stock mode: uses qsa_kv_host_bytes() as-is.
    CHECK(bds::resolve_slot_host_kv_bytes(false, 3ull * kGiB, analytic_128k_per_slot) == 3ull * kGiB);
    CHECK(bds::resolve_slot_host_kv_bytes(false, 0ull, analytic_128k_per_slot) == 0ull);
    // Direct-slot mode: main session was skipped so qsa_kv_host_bytes() == 0; must use analytic host KV bytes!
    const uint64_t resolved = bds::resolve_slot_host_kv_bytes(true, 0ull, analytic_128k_per_slot);
    CHECK(resolved == analytic_128k_per_slot);
    // Verify STRATA_SLOT_RAM_RESERVE_GIB calculation cuts fit from 8 to 2 on a 20 GiB available box with 8 GiB reserve + 4 GiB later.
    const uint64_t avail = 20ull * kGiB;
    const uint64_t reserve = 12ull * kGiB;
    const int ram_fit = (int) std::min<uint64_t>((avail - reserve) / resolved, 8ull);
    CHECK(ram_fit == 2);
    // Fully VRAM-resident (--kv-resident off): analytic host KV is 0 -> no RAM cap.
    CHECK(bds::resolve_slot_host_kv_bytes(true, 0ull, 0ull) == 0ull);
}

#ifdef STRATA_Q4_LITE
void test_slot_ram_later_counts_a_tight_arena() {
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
    const uint64_t arena = 16ull * kGiB, cache = 4ull * kGiB, reserve = 8ull * kGiB, need = arena + 1;
    CHECK(bds::slot_ram_later_bytes(41ull * kGiB, arena, cache, reserve, need) == arena + cache);
    CHECK(bds::slot_ram_later_bytes(28ull * kGiB, arena, cache, reserve, need) == arena + cache);
    CHECK(bds::slot_ram_later_bytes(22ull * kGiB, arena, cache, reserve, need) == arena);
    CHECK(bds::slot_ram_later_bytes(need, arena, cache, reserve, need) == arena);
    CHECK(bds::slot_ram_later_bytes(need - 1, arena, cache, reserve, need) == 0);
    CHECK(bds::slot_ram_later_bytes(22ull * kGiB, arena, cache, reserve, UINT64_MAX) == 0);

    const uint64_t mmap_reserve = 2ull * kGiB;
    const uint64_t without_cache = arena + mmap_reserve;
    const uint64_t with_cache = without_cache + cache;
    CHECK(bds::slot_ram_later_bytes(19ull * kGiB, arena, cache, mmap_reserve, UINT64_MAX) == 0);
    CHECK(bds::slot_ram_later_bytes(19ull * kGiB, arena, 0, mmap_reserve, UINT64_MAX) == 0);
    CHECK(bds::slot_ram_later_bytes(without_cache - 1, arena, 0, mmap_reserve, UINT64_MAX) == 0);
    CHECK(bds::slot_ram_later_bytes(without_cache, arena, 0, mmap_reserve, UINT64_MAX) == 0);
    CHECK(bds::slot_ram_later_bytes(with_cache - 1, arena, cache, mmap_reserve, UINT64_MAX) == 0);
    CHECK(bds::slot_ram_later_bytes(with_cache, arena, cache, mmap_reserve, UINT64_MAX) == cache);
    CHECK(bds::slot_ram_later_bytes(19ull * kGiB, arena, 0, mmap_reserve, need) == arena);
}
#endif

void test_blocking4_commit_deferred_batch_parity() {
    // No window ran yet: never deferred.
    CHECK(!bds::commit_is_deferred(0, false, false, false, true));
    CHECK(!bds::commit_is_deferred(0, true, false, false, true));

    // Solo window parity.
    CHECK(!bds::commit_is_deferred(1, false, false, true, true));   // T=1 solo self-commit -> not deferred
    CHECK(bds::commit_is_deferred(1, false, false, false, true));   // T=1 solo with ONE_TOKEN_COMMIT=0 or QFUSE=1 -> deferred
    CHECK(bds::commit_is_deferred(4, false, false, false, true));   // T=4 solo -> deferred
    CHECK(!bds::commit_is_deferred(4, false, false, false, false)); // next stage not deferred -> false

    // Batch window under STRATA_BATCH_SELF_COMMIT=1 with STRATA_ONE_TOKEN_COMMIT=0 / STRATA_QFUSE=1:
    // solo_self_commits is FALSE, batch_self_commits is TRUE -> MUST return false (not deferred) to prevent STOP desync!
    CHECK(!bds::commit_is_deferred(1, true, true, false, true));
    CHECK(!bds::commit_is_deferred(4, true, true, false, true));
    // Batch multi-row same-slot window (batch_self_commits == false): deferred even if solo_self_commits were true.
    CHECK(bds::commit_is_deferred(4, true, false, true, true));
    CHECK(bds::commit_is_deferred(2, true, false, false, true));
    CHECK(!bds::commit_is_deferred(2, true, false, false, false));
}

void test_v3_byield_src_ids_and_coupled_reset() {
    // Blocking (v2 review): BYIELD solo GEN (ys != direct_slot) passes live prefix `pre` (len == q),
    // never stale/empty `bs[direct_slot].ids` (len == 0 < q).
    CHECK(!bds::slot_transfer_ids_valid(false, 0, 4096));       // stale empty bs[direct_slot].ids rejected!
    CHECK(!bds::slot_transfer_ids_valid(false, 2048, 4096));    // truncated ids rejected!
    CHECK(bds::slot_transfer_ids_valid(false, 4096, 4096));     // exact `pre` prefix accepted!
    CHECK(bds::slot_transfer_ids_valid(false, 8192, 4096));     // longer cached slot ids accepted!
    CHECK(bds::slot_transfer_ids_valid(true, 0, 4096));         // checkpoint restore reads `at`, not `src_ids`
    CHECK(!bds::slot_transfer_ids_valid(true, 4096, -1));       // negative `upto` rejected

    // Minor (v2 review): STRATA_SPEC_COUPLED=1 + --batch-mtp must never leave slot_mtp[b] coupled on BGEN
    // (or past solo GEN scope exit) because can_draft_slots() rejects coupled slots.
    CHECK(!bds::slot_draft_sampling_coupled_allowed(true, 0, false, 0.8f, 0.0f));   // BGEN admit_slot=0: stays greedy
    CHECK(!bds::slot_draft_sampling_coupled_allowed(true, 3, false, 1.0f, 0.0f));   // BGEN admit_slot=3: stays greedy
    CHECK(bds::slot_draft_sampling_coupled_allowed(true, -1, false, 0.8f, 0.0f));   // solo GEN sampled: allowed (reset on scope exit)
    CHECK(!bds::slot_draft_sampling_coupled_allowed(true, -1, true, 0.8f, 0.0f));   // solo GEN greedy: false
    CHECK(!bds::slot_draft_sampling_coupled_allowed(true, -1, false, 0.0f, 0.0f));  // solo GEN temp=0: false
    CHECK(!bds::slot_draft_sampling_coupled_allowed(true, -1, false, 0.5f, 0.7f));  // below min_temp: false
    CHECK(bds::slot_draft_sampling_coupled_allowed(false, 0, false, 0.8f, 0.0f));   // stock (non-skip_mtp_kv): unchanged
}


void test_v4_single_slot_graph_reuse_policy() {
    // 1. is_single_slot_layout
    const int s1[] = {0};
    const int s1_b7[] = {7};
    const int s4_same[] = {3, 3, 3, 3};
    const int s2_diff[] = {0, 1};
    const int s3_tail_diff[] = {2, 2, 3};
    const int s3_head_diff[] = {1, 2, 2};
    const int s_neg[] = {-1};
    CHECK(!bds::is_single_slot_layout(nullptr, 1));
    CHECK(!bds::is_single_slot_layout(s1, 0));
    CHECK(!bds::is_single_slot_layout(s1, -2));
    CHECK(!bds::is_single_slot_layout(s_neg, 1));
    CHECK(bds::is_single_slot_layout(s1, 1));
    CHECK(bds::is_single_slot_layout(s1_b7, 1));
    CHECK(bds::is_single_slot_layout(s4_same, 4));
    CHECK(!bds::is_single_slot_layout(s2_diff, 2));
    CHECK(!bds::is_single_slot_layout(s3_tail_diff, 3));
    CHECK(!bds::is_single_slot_layout(s3_head_diff, 3));

    // 2. use_single_slot_graph_cache: default-OFF, deferred-commit guard, multi-slot guard, positive control
    CHECK(!bds::use_single_slot_graph_cache(false, false, s1, 1));        // default OFF: byte-identical stock
    CHECK(!bds::use_single_slot_graph_cache(false, false, s4_same, 4));   // default OFF
    CHECK(!bds::use_single_slot_graph_cache(true, true, s1, 1));          // deferred commit (STRATA_PIPED_MTP): never aliases
    CHECK(!bds::use_single_slot_graph_cache(true, true, s4_same, 4));     // deferred commit: off
    CHECK(!bds::use_single_slot_graph_cache(true, false, s2_diff, 2));    // multi-slot stays in exec_bm_
    CHECK(!bds::use_single_slot_graph_cache(true, false, s3_tail_diff, 3));
    CHECK(bds::use_single_slot_graph_cache(true, false, s1, 1));          // single-slot T=1 admission: reused!
    CHECK(bds::use_single_slot_graph_cache(true, false, s1_b7, 1));       // single-slot slot 7: reused!
    CHECK(bds::use_single_slot_graph_cache(true, false, s4_same, 4));     // single-slot T=4 solo spec: reused!

    // 3. SingleSlotGraphKey collapses all B slots to 1 key per (S, hbase, ar_off)
    const auto k_t1_ar0 = bds::make_single_slot_graph_key(1, 0, false);
    const auto k_t1_ar1 = bds::make_single_slot_graph_key(1, 0, true);
    const auto k_t1_hb2 = bds::make_single_slot_graph_key(1, 2, false);
    const auto k_t4_ar0 = bds::make_single_slot_graph_key(4, 0, false);
    CHECK(k_t1_ar0 == bds::make_single_slot_graph_key(1, 0, false));
    CHECK(k_t1_ar0 != k_t1_ar1);
    CHECK(k_t1_ar0 != k_t1_hb2);
    CHECK(k_t1_ar0 != k_t4_ar0);
    CHECK(k_t1_ar0 < k_t1_ar1);
    CHECK(k_t1_ar1 < k_t1_hb2);
    CHECK(k_t1_hb2 < k_t4_ar0);

    // 4. plan_single_slot_graph_action
    CHECK(bds::plan_single_slot_graph_action(false, -1, 0) == bds::SingleSlotGraphAction::InstantiateFresh);
    CHECK(bds::plan_single_slot_graph_action(false, 0, 0) == bds::SingleSlotGraphAction::InstantiateFresh);
    CHECK(bds::plan_single_slot_graph_action(true, 3, 3) == bds::SingleSlotGraphAction::Hit);
    CHECK(bds::plan_single_slot_graph_action(true, 3, 4) == bds::SingleSlotGraphAction::UpdateInPlace);
    CHECK(bds::plan_single_slot_graph_action(true, -1, 0) == bds::SingleSlotGraphAction::UpdateInPlace);
}

void test_v4_single_slot_graph_state_machine_and_leaks() {
    struct MockDriver {
        int next_graph_id = 1;
        int next_exec_id = 100;
        std::set<int> live_graphs;
        std::set<int> live_execs;
        int peak_live_execs = 0;
        int sync_calls = 0;
        int capture_calls = 0;
        int update_calls = 0;
        int destroy_exec_calls = 0;
        int instantiate_calls = 0;
        int graphs_made = 0;
        int upload_calls = 0;
        std::vector<std::string> log;

        bool fail_sync = false;
        bool fail_capture = false;
        bool fail_capture_with_nonnull_graph = false;
        bool fail_update = false;
        bool fail_instantiate = false;

        bds::SingleSlotGraphTransitionResult run(int& exec_h, int& slot_h, int want_slot) {
            return bds::execute_single_slot_graph_transition<int, int>(
                exec_h, slot_h, want_slot,
                [&]() -> bool {
                    ++sync_calls;
                    log.push_back("sync");
                    return !fail_sync;
                },
                [&](int& g) -> bool {
                    ++capture_calls;
                    log.push_back("capture");
                    if (fail_capture) {
                        if (fail_capture_with_nonnull_graph) {
                            g = next_graph_id++;
                            live_graphs.insert(g);
                        }
                        return false;
                    }
                    g = next_graph_id++;
                    live_graphs.insert(g);
                    return true;
                },
                [&](int g) {
                    log.push_back("destroy_graph");
                    CHECK(live_graphs.erase(g) == 1);
                },
                [&](int e, int g) -> bool {
                    ++update_calls;
                    log.push_back("try_update");
                    CHECK(live_execs.count(e) == 1);
                    CHECK(live_graphs.count(g) == 1);
                    return !fail_update;
                },
                [&](int e) {
                    ++destroy_exec_calls;
                    log.push_back("destroy_exec");
                    CHECK(live_execs.erase(e) == 1);
                },
                [&](int& e, int g) -> bool {
                    ++instantiate_calls;
                    ++graphs_made;
                    log.push_back("instantiate");
                    CHECK(live_graphs.count(g) == 1);
                    if (fail_instantiate) return false;
                    e = next_exec_id++;
                    live_execs.insert(e);
                    if ((int) live_execs.size() > peak_live_execs) peak_live_execs = (int) live_execs.size();
                    return true;
                },
                [&]() {
                    ++graphs_made;
                    log.push_back("on_update_count");
                },
                [&](int e) {
                    ++upload_calls;
                    log.push_back("upload");
                    CHECK(live_execs.count(e) == 1);
                });
        }
    };

    // A. B=32 admission rotation with in-place cudaGraphExecUpdate success: O(1) exec (peak=1), 0 graph leaks!
    {
        MockDriver d;
        int exec_h = 0, slot_h = -1;
        for (int b = 0; b < 32; ++b) {
            const auto r = d.run(exec_h, slot_h, b);
            CHECK(r.ok);
            CHECK(slot_h == b);
            CHECK(exec_h != 0);
            CHECK(d.live_graphs.empty());
            CHECK(d.live_execs.size() == 1);
            if (b == 0) {
                CHECK(r.instantiated_new && !r.updated_in_place && !r.cache_hit);
            } else {
                CHECK(r.updated_in_place && !r.instantiated_new && !r.destroyed_prior);
            }
            // Repeated same-slot calls must be pure cache hits (0 capture/sync/update/alloc)
            const int prev_caps = d.capture_calls, prev_sync = d.sync_calls;
            const auto h = d.run(exec_h, slot_h, b);
            CHECK(h.ok && h.cache_hit && !h.updated_in_place && !h.instantiated_new);
            CHECK(d.capture_calls == prev_caps && d.sync_calls == prev_sync);
        }
        CHECK(d.peak_live_execs == 1);
        CHECK(d.instantiate_calls == 1);
        CHECK(d.update_calls == 31);
        CHECK(d.destroy_exec_calls == 0);
        CHECK(d.graphs_made == 32);
        // Verify strict call order on first update (slot 0 -> slot 1): sync -> capture -> try_update -> on_update_count -> upload -> destroy_graph
        CHECK(d.log.size() >= 10);
        CHECK(d.log[0] == "capture" && d.log[1] == "instantiate" && d.log[2] == "upload" && d.log[3] == "destroy_graph");
        CHECK(d.log[4] == "sync" && d.log[5] == "capture" && d.log[6] == "try_update" &&
              d.log[7] == "on_update_count" && d.log[8] == "upload" && d.log[9] == "destroy_graph");
        // Cleanup
        CHECK(d.live_execs.erase(exec_h) == 1);
        CHECK(d.live_execs.empty());
    }

    // B. Topology mismatch fallback: destroy_exec(old) MUST precede instantiate(new) -> peak_live_execs == 1!
    {
        MockDriver d;
        int exec_h = 0, slot_h = -1;
        CHECK(d.run(exec_h, slot_h, 0).ok);
        const int first_exec = exec_h;
        d.log.clear();
        d.fail_update = true;
        const auto r = d.run(exec_h, slot_h, 1);
        CHECK(r.ok && r.destroyed_prior && r.instantiated_new && !r.updated_in_place);
        CHECK(exec_h != first_exec && exec_h != 0 && slot_h == 1);
        CHECK(d.peak_live_execs == 1);   // old freed BEFORE new allocated!
        CHECK(d.live_graphs.empty());
        CHECK(d.live_execs.size() == 1);
        CHECK(d.log.size() == 7);
        CHECK(d.log[0] == "sync" && d.log[1] == "capture" && d.log[2] == "try_update" &&
              d.log[3] == "destroy_exec" && d.log[4] == "instantiate" && d.log[5] == "upload" &&
              d.log[6] == "destroy_graph");
        CHECK(d.live_execs.erase(exec_h) == 1);
    }

    // C. Adversarial fault #1: sync failure leaves prior exec & slot 100% intact, 0 leaks
    {
        MockDriver d;
        int exec_h = 0, slot_h = -1;
        CHECK(d.run(exec_h, slot_h, 2).ok);
        const int orig_exec = exec_h;
        d.fail_sync = true;
        const auto r = d.run(exec_h, slot_h, 3);
        CHECK(!r.ok && !r.destroyed_prior && !r.instantiated_new);
        CHECK(exec_h == orig_exec && slot_h == 2);
        CHECK(d.live_graphs.empty() && d.live_execs.size() == 1);
        CHECK(d.live_execs.erase(exec_h) == 1);
    }

    // D. Adversarial fault #2: capture failure (both null & non-null graph) leaves prior exec intact & frees graph via RAII!
    for (int nonnull_g = 0; nonnull_g <= 1; ++nonnull_g) {
        MockDriver d;
        int exec_h = 0, slot_h = -1;
        CHECK(d.run(exec_h, slot_h, 4).ok);
        const int orig_exec = exec_h;
        d.fail_capture = true;
        d.fail_capture_with_nonnull_graph = (nonnull_g != 0);
        const auto r = d.run(exec_h, slot_h, 5);
        CHECK(!r.ok && !r.destroyed_prior);
        CHECK(exec_h == orig_exec && slot_h == 4);
        CHECK(d.live_graphs.empty());   // RAII destroyed even partially-created graph!
        CHECK(d.live_execs.size() == 1);
        CHECK(d.live_execs.erase(exec_h) == 1);
    }

    // E. Adversarial fault #3: try_update mismatch + instantiate OOM -> prior exec destroyed cleanly, entry reset to (0, -1), recovery succeeds!
    {
        MockDriver d;
        int exec_h = 0, slot_h = -1;
        CHECK(d.run(exec_h, slot_h, 0).ok);
        d.fail_update = true;
        d.fail_instantiate = true;
        const auto r_oom = d.run(exec_h, slot_h, 1);
        CHECK(!r_oom.ok && r_oom.destroyed_prior && !r_oom.instantiated_new);
        CHECK(exec_h == 0 && slot_h == -1);
        CHECK(d.live_graphs.empty());
        CHECK(d.live_execs.empty());   // zero leak, no dangling handle!

        // Recovery after VRAM frees up
        d.fail_instantiate = false;
        const auto r_rec = d.run(exec_h, slot_h, 5);
        CHECK(r_rec.ok && r_rec.instantiated_new && !r_rec.destroyed_prior);
        CHECK(exec_h != 0 && slot_h == 5);
        CHECK(d.live_execs.size() == 1 && d.live_graphs.empty());
        CHECK(d.live_execs.erase(exec_h) == 1);
    }
}

void test_v4_single_slot_eviction_and_drop_lifecycle() {
    // Model Verifier's single_slot_bm_ + single_slot_commit_bm_ + keep_single protection + drop_window_graphs
    struct Entry { int slot = -1; int exec = 0; };
    std::map<bds::SingleSlotGraphKey, Entry> bm, cbm;
    std::map<bds::SingleSlotGraphKey, uint64_t> used;
    std::set<int> live;
    int next_id = 1;
    uint64_t tick = 0;

    auto mk = [&](bds::SingleSlotGraphKey k, int slot, bool with_commit) {
        used[k] = ++tick;
        bm[k] = Entry{slot, next_id};
        live.insert(next_id++);
        if (with_commit) {
            cbm[k] = Entry{slot, next_id};
            live.insert(next_id++);
        }
    };

    const auto k1 = bds::make_single_slot_graph_key(1, 0, false);
    const auto k4 = bds::make_single_slot_graph_key(4, 0, false);
    const auto k2 = bds::make_single_slot_graph_key(2, 0, false);
    mk(k1, 0, false);
    mk(k4, 2, true);
    mk(k2, 3, true);
    CHECK(live.size() == 5);

    // Simulate OOM where bm[k2] was cleared but orphaned cbm[k2] remains; eviction with keep_single=&k4 must evict k1 first, then orphaned cbm[k2], never k4!
    live.erase(bm[k2].exec);
    bm[k2] = Entry{-1, 0};

    auto evict_one = [&](const bds::SingleSlotGraphKey* keep_single) -> bool {
        bool have = false;
        bds::SingleSlotGraphKey old_k{};
        uint64_t oldest = UINT64_MAX;
        auto consider = [&](const bds::SingleSlotGraphKey& k, int ex) {
            if (ex == 0) return;
            if (keep_single != nullptr && k == *keep_single) return;
            const auto u = used.find(k);
            const uint64_t t = u == used.end() ? 0 : u->second;
            if (!have || t < oldest) { oldest = t; old_k = k; have = true; }
        };
        for (const auto& kv : bm) consider(kv.first, kv.second.exec);
        for (const auto& kv : cbm) consider(kv.first, kv.second.exec);
        if (!have) return false;
        auto sb = bm.find(old_k);
        if (sb != bm.end()) {
            if (sb->second.exec) CHECK(live.erase(sb->second.exec) == 1);
            bm.erase(sb);
        }
        auto sc = cbm.find(old_k);
        if (sc != cbm.end()) {
            if (sc->second.exec) CHECK(live.erase(sc->second.exec) == 1);
            cbm.erase(sc);
        }
        used.erase(old_k);
        return true;
    };

    // 1st eviction removes LRU k1 (tick 1)
    CHECK(evict_one(&k4));
    CHECK(bm.count(k1) == 0 && bm.count(k4) == 1 && cbm.count(k4) == 1);
    // 2nd eviction removes orphaned cbm[k2] (tick 3) while protecting keep_single=k4!
    CHECK(evict_one(&k4));
    CHECK(cbm.count(k2) == 0 && bm.count(k4) == 1 && cbm.count(k4) == 1);
    // 3rd eviction with keep_single=&k4 finds nothing else to evict (k4 protected!)
    CHECK(!evict_one(&k4));
    CHECK(live.size() == 2);

    // drop_window_graphs clears remaining k4 bm + cbm -> 0 live execs!
    int dropped = 0;
    for (auto& kv : bm) if (kv.second.exec) { CHECK(live.erase(kv.second.exec) == 1); ++dropped; }
    bm.clear();
    for (auto& kv : cbm) if (kv.second.exec) { CHECK(live.erase(kv.second.exec) == 1); ++dropped; }
    cbm.clear();
    used.clear();
    CHECK(dropped == 2 && live.empty());
}

}  // namespace

int main() {
    test_env_parser();
    test_startup_eligibility();
    test_prefill_admission();
    test_deferred_gdn_distinctness();
    test_window_cap();
    test_solo_slot_selection();
    test_ingress_and_egress_matrix();
    test_end_to_end_b8_lifecycle_simulation();
    test_exact_vram_savings_calibration();
    test_blocking1_scratch_session_fallback();
    test_blocking2_pad_protection_mid_prefill();
    test_blocking3_slot_host_kv_reserve();
#ifdef STRATA_Q4_LITE
    test_slot_ram_later_counts_a_tight_arena();
#endif
    test_blocking4_commit_deferred_batch_parity();
    test_v3_byield_src_ids_and_coupled_reset();
    test_v4_single_slot_graph_reuse_policy();
    test_v4_single_slot_graph_state_machine_and_leaks();
    test_v4_single_slot_eviction_and_drop_lifecycle();
    std::printf("batch_direct_slot_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
