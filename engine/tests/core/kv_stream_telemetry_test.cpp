// tests/core/kv_stream_telemetry_test.cpp - CPU unit tests for batch KV streaming telemetry aggregation.
//
// Validates:
//   1. Solo session (`ss` only): zero-lookup, partial-miss, overflow=true, and exact block_bytes math.
//   2. Batch mode with live `ss` + `bslot_ss` (stock --batch > 1): aggregates all slots & layers accurately.
//   3. Batch mode with freed/null `ss` (direct-slot mode): zero null deref, aggregates all `bslot_ss` slots.
//   4. Batch mode with aliased `ss` metadata view sharing `bslot_ss[0][0]` `ctl` pointers: zero double-counting
//      and zero redundant read_fn calls.
//   5. Multi-GPU / layer-split stages (`stages[]` + `bslot_ss[stage][slot]`): aggregates across all stages.
//   6. Reset safety: `kv_stream_reset` mid-run (including subsequent BGEN admission growing >= pre-reset counts),
//      `mark_qsa_states_reset` before `session_zero`, pre/post `copy_to_slot` & `copy_from_slot` RAII sampling
//      (including early-return partial failures), sticky `overflow`, AND `copy_residency()` (`STRATA_KV_COPY_RESIDENT=1`)
//      overwriting `ctl[3]` (overflow_count) down to 0 or up to >0 while preserving `ctl[4..9]` without double-counting!
//   7. Wave delta() and should_emit_exit_summary() edge cases (solo silent, batch dedup, newly arrived overflow).

#include "strata/program/kv_stream_telemetry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace kvt = strata::program::kv_stream_telemetry;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (cond) {                                                                                   \
            ++g_pass;                                                                                 \
        } else {                                                                                      \
            ++g_fail;                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
        }                                                                                             \
    } while (0)

struct FakeCtl {
    kvt::KvStreamSample sample{};
};

struct FakeMap {
    FakeCtl* ctl = nullptr;
};

struct FakeQsaState {
    int kv_mode = 0;
    FakeMap map{};
};

struct FakeSession {
    FakeQsaState* qsa_states = nullptr;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
};

void test_block_bytes_and_metrics() {
    CHECK(kvt::block_bytes(2, 256, 4, false, false, false) == 8192ull);  // FP16
    CHECK(kvt::block_bytes(2, 256, 4, false, false, true)  == 4224ull);  // INT8
    CHECK(kvt::block_bytes(2, 256, 4, false, true,  false) == 3264ull);  // K8V4
    CHECK(kvt::block_bytes(2, 256, 4, true,  false, false) == 2304ull);  // Q4_0
    CHECK(kvt::block_bytes(0, 256, 4, false, false, true)  == 4224ull);  // fallback
    CHECK(kvt::block_bytes(2, 0,   4, false, false, true)  == 4224ull);  // fallback
    CHECK(kvt::block_bytes(2, 256, 0, false, false, true)  == 4224ull);  // fallback

    kvt::KvStreamTotals t{};
    CHECK(std::fabs(t.hit_pct() - 100.0) < 1e-9);
    CHECK(std::fabs(t.ram_mib(4224ull) - 0.0) < 1e-9);

    t.lookups = 1000;
    t.misses = 250;
    CHECK(std::fabs(t.hit_pct() - 75.0) < 1e-9);
    CHECK(std::fabs(t.ram_mib(4224ull) - (250.0 * 4224.0 / 1048576.0)) < 1e-9);

    // Defensive: misses > lookups clamps hit_pct to 0.0 (never negative / wrap)
    t.lookups = 10;
    t.misses = 25;
    CHECK(std::fabs(t.hit_pct() - 0.0) < 1e-9);
}

void test_solo_and_zero_lookup() {
    FakeCtl ctls[3]{};
    FakeQsaState qs[3]{};
    for (int i = 0; i < 3; ++i) {
        qs[i].kv_mode = 1;
        qs[i].map.ctl = &ctls[i];
    }
    FakeSession ss{qs, 0, 3};

    int read_calls = 0;
    auto reader = [&](const FakeMap& m) -> kvt::KvStreamSample {
        ++read_calls;
        return m.ctl->sample;
    };

    kvt::KvStreamTracker tr;
    tr.begin_pass();
    tr.collect_qsa_states(ss.qsa_states + ss.qsa_ord0, ss.qsa_alloc, reader);
    tr.end_pass();
    CHECK(read_calls == 3);
    CHECK(tr.totals().any_streamed);
    CHECK(tr.totals().streamed_maps == 3);
    CHECK(tr.totals().lookups == 0 && tr.totals().misses == 0 && !tr.totals().overflow);
    CHECK(std::fabs(tr.totals().hit_pct() - 100.0) < 1e-9);

    // Partial misses on layer 0 & 2, overflow on layer 1
    ctls[0].sample = {120, 1000, 10, 0, false};
    ctls[1].sample = {50,  500,  10, 2, true};
    ctls[2].sample = {30,  500,  10, 0, false};

    tr.begin_pass();
    tr.collect_qsa_states(ss.qsa_states + ss.qsa_ord0, ss.qsa_alloc, reader);
    tr.end_pass();
    CHECK(tr.totals().lookups == 2000);
    CHECK(tr.totals().misses == 200);
    CHECK(tr.totals().calls == 30);
    CHECK(tr.totals().overflow);
    CHECK(tr.totals().overflow_count == 2);
    CHECK(std::fabs(tr.totals().hit_pct() - 90.0) < 1e-9);
}

void test_batch_live_ss_plus_bslot_ss() {
    // Stock --batch 4: main ss has 0 lookups, all real streaming runs on bslot_ss[0][0..3] (2 QSA layers each).
    FakeCtl ss_ctl[2]{};
    FakeQsaState ss_q[2]{{1, {&ss_ctl[0]}}, {1, {&ss_ctl[1]}}};
    FakeSession ss{ss_q, 0, 2};

    FakeCtl slot_ctl[4][2]{};
    FakeQsaState slot_q[4][2]{};
    FakeSession slots[4]{};
    for (int b = 0; b < 4; ++b) {
        for (int l = 0; l < 2; ++l) {
            slot_ctl[b][l].sample = {(uint64_t) (100 + b * 25 + l * 10), (uint64_t) (1000 + b * 100), 16, 0, false};
            slot_q[b][l] = {1, {&slot_ctl[b][l]}};
        }
        slots[b] = {slot_q[b], 0, 2};
    }
    // Inject overflow on slot 3, layer 1
    slot_ctl[3][1].sample.overflow = true;
    slot_ctl[3][1].sample.overflow_count = 3;

    auto reader = [](const FakeMap& m) { return m.ctl->sample; };
    kvt::KvStreamTracker tr;
    tr.begin_pass();
    tr.collect_qsa_states(ss.qsa_states + ss.qsa_ord0, ss.qsa_alloc, reader);
    for (int b = 0; b < 4; ++b)
        tr.collect_qsa_states(slots[b].qsa_states + slots[b].qsa_ord0, slots[b].qsa_alloc, reader);
    tr.end_pass();

    uint64_t exp_miss = 0, exp_look = 0;
    for (int b = 0; b < 4; ++b)
        for (int l = 0; l < 2; ++l) {
            exp_miss += slot_ctl[b][l].sample.misses;
            exp_look += slot_ctl[b][l].sample.lookups;
        }
    CHECK(tr.totals().any_streamed);
    CHECK(tr.totals().streamed_maps == 10);   // 2 main + 8 slot maps
    CHECK(tr.totals().misses == exp_miss);
    CHECK(tr.totals().lookups == exp_look);
    CHECK(tr.totals().calls == 8 * 16);
    CHECK(tr.totals().overflow);
    CHECK(tr.totals().overflow_count == 3);

    // Sampling again immediately without new kernel work must NOT double-count!
    tr.begin_pass();
    tr.collect_qsa_states(ss.qsa_states + ss.qsa_ord0, ss.qsa_alloc, reader);
    for (int b = 0; b < 4; ++b)
        tr.collect_qsa_states(slots[b].qsa_states + slots[b].qsa_ord0, slots[b].qsa_alloc, reader);
    tr.end_pass();
    CHECK(tr.totals().misses == exp_miss);
    CHECK(tr.totals().lookups == exp_look);
    CHECK(tr.totals().overflow_count == 3);
}

void test_batch_freed_and_aliased_ss_direct_slot() {
    // Case A: freed/unallocated main ss (qsa_states == nullptr, qsa_alloc == 0) + live bslot_ss
    FakeSession freed_ss{nullptr, 0, 0};
    FakeCtl slot_ctl[2][2]{};
    FakeQsaState slot_q[2][2]{};
    FakeSession slots[2]{};
    for (int b = 0; b < 2; ++b) {
        for (int l = 0; l < 2; ++l) {
            slot_ctl[b][l].sample = {40, 400, 8, 0, false};
            slot_q[b][l] = {1, {&slot_ctl[b][l]}};
        }
        slots[b] = {slot_q[b], 0, 2};
    }

    int reads = 0;
    auto reader = [&](const FakeMap& m) { ++reads; return m.ctl->sample; };

    kvt::KvStreamTracker tr;
    tr.begin_pass();
    tr.collect_qsa_states(freed_ss.qsa_states, freed_ss.qsa_alloc, reader);
    for (int b = 0; b < 2; ++b)
        tr.collect_qsa_states(slots[b].qsa_states + slots[b].qsa_ord0, slots[b].qsa_alloc, reader);
    tr.end_pass();
    CHECK(reads == 4);
    CHECK(tr.totals().any_streamed);
    CHECK(tr.totals().streamed_maps == 4);
    CHECK(tr.totals().misses == 160);
    CHECK(tr.totals().lookups == 1600);
    CHECK(!tr.totals().overflow);

    // Case B: direct-slot metadata view ss aliasing bslot_ss[0][0] ctl pointers (and a null ctl layer)
    FakeQsaState alias_q[3]{{1, {&slot_ctl[0][0]}}, {1, {&slot_ctl[0][1]}}, {1, {nullptr}}};
    FakeSession alias_ss{alias_q, 0, 3};

    // Advance slot 0 layer 0 by +10 misses, +100 lookups
    slot_ctl[0][0].sample.misses += 10;
    slot_ctl[0][0].sample.lookups += 100;
    slot_ctl[0][0].sample.calls += 2;

    reads = 0;
    tr.begin_pass();
    tr.collect_qsa_states(alias_ss.qsa_states, alias_ss.qsa_alloc, reader);
    for (int b = 0; b < 2; ++b)
        tr.collect_qsa_states(slots[b].qsa_states + slots[b].qsa_ord0, slots[b].qsa_alloc, reader);
    tr.end_pass();
    // Only 4 distinct non-null ctl pointers read (alias_ss read slot 0's 2 maps; slot 0 loop skipped them!)
    CHECK(reads == 4);
    CHECK(tr.totals().streamed_maps == 4);
    CHECK(tr.totals().misses == 170);
    CHECK(tr.totals().lookups == 1700);
}

void test_multigpu_stages_and_non_streamed_layers() {
    // 2-stage split: stage 0 owns ordinals [0..2), stage 1 owns ordinals [2..4), with non-streamed layer mixed in.
    FakeCtl s0_ctl[2]{}, s1_ctl[2]{};
    FakeQsaState s0_q[4]{};
    FakeQsaState s1_q[4]{};
    s0_q[0] = {1, {&s0_ctl[0]}};
    s0_q[1] = {0, {&s0_ctl[1]}};  // kv_mode == 0 -> must be skipped even if ctl != nullptr!
    s1_q[2] = {1, {&s1_ctl[0]}};
    s1_q[3] = {1, {&s1_ctl[1]}};
    s0_ctl[0].sample = {15, 300, 5, 0, false};
    s0_ctl[1].sample = {999, 999, 99, 9, true};  // kv_mode=0 must NOT pollute totals or overflow!
    s1_ctl[0].sample = {25, 400, 5, 0, false};
    s1_ctl[1].sample = {10, 300, 5, 1, true};

    FakeSession st0{s0_q, 0, 2};
    FakeSession st1{s1_q, 2, 2};

    auto reader = [](const FakeMap& m) { return m.ctl->sample; };
    kvt::KvStreamTracker tr;
    tr.begin_pass();
    tr.collect_qsa_states(st0.qsa_states + st0.qsa_ord0, st0.qsa_alloc, reader);
    tr.collect_qsa_states(st1.qsa_states + st1.qsa_ord0, st1.qsa_alloc, reader);
    tr.end_pass();
    CHECK(tr.totals().streamed_maps == 3);
    CHECK(tr.totals().misses == 50);
    CHECK(tr.totals().lookups == 1000);
    CHECK(tr.totals().overflow);
    CHECK(tr.totals().overflow_count == 1);
}

void test_copy_residency_ctl3_overwrite_no_double_count() {
    // Simulates STRATA_KV_COPY_RESIDENT=1 (conversation_snapshot.cpp::copy_residency):
    // target ctl[4..9] (misses, lookups, calls) are preserved intact while ctl[3] (overflow_count)
    // is overwritten from source (either lowered to 0 or raised to > prev).
    FakeCtl ctl{};
    FakeQsaState q{1, {&ctl}};
    auto reader = [](const FakeMap& m) { return m.ctl->sample; };

    kvt::KvStreamTracker tr;
    ctl.sample = {100, 1000, 10, 2, true};
    tr.begin_pass();
    tr.collect_qsa_states(&q, 1, reader);
    tr.end_pass();
    CHECK(tr.totals().misses == 100 && tr.totals().lookups == 1000 && tr.totals().calls == 10);
    CHECK(tr.totals().overflow && tr.totals().overflow_count == 2);

    // Case 1: copy_residency overwrites ctl[3] from 2 -> 0 while ctl[4..9] remain {100, 1000, 10}.
    // MUST NOT trigger a spurious reset/double-count of {100, 1000, 10}!
    ctl.sample = {100, 1000, 10, 0, false};
    tr.begin_pass();
    tr.collect_qsa_states(&q, 1, reader);
    tr.end_pass();
    CHECK(tr.totals().misses == 100);
    CHECK(tr.totals().lookups == 1000);
    CHECK(tr.totals().calls == 10);
    CHECK(tr.totals().overflow);           // sticky!
    CHECK(tr.totals().overflow_count == 2);

    // Subsequent real decode adds +5 misses, +50 lookups, +1 call, +1 overflow
    ctl.sample = {105, 1050, 11, 1, true};
    tr.begin_pass();
    tr.collect_qsa_states(&q, 1, reader);
    tr.end_pass();
    CHECK(tr.totals().misses == 105);
    CHECK(tr.totals().lookups == 1050);
    CHECK(tr.totals().calls == 11);
    CHECK(tr.totals().overflow_count == 3);

    // Case 2: copy_residency overwrites ctl[3] upward (1 -> 5) while ctl[4..9] remain {105, 1050, 11}.
    ctl.sample = {105, 1050, 11, 5, true};
    tr.begin_pass();
    tr.collect_qsa_states(&q, 1, reader);
    tr.end_pass();
    CHECK(tr.totals().misses == 105);
    CHECK(tr.totals().lookups == 1050);
    CHECK(tr.totals().calls == 11);
    CHECK(tr.totals().overflow);
    CHECK(tr.totals().overflow_count == 7);
}

void test_reset_safety_bgen_admissions_and_raii_partial_failure() {
    FakeCtl ss_ctl[2]{};
    FakeQsaState ss_q[2]{{1, {&ss_ctl[0]}}, {1, {&ss_ctl[1]}}};
    auto reader = [](const FakeMap& m) { return m.ctl->sample; };

    kvt::KvStreamTracker tr;
    auto sample_main = [&] {
        tr.begin_pass();
        tr.collect_qsa_states(ss_q, 2, reader);
        tr.end_pass();
    };

    // Stock BGEN admission #1: token-1 decode runs on main `ss`
    ss_ctl[0].sample = {100, 500, 1, 0, false};
    ss_ctl[1].sample = {80,  500, 1, 1, true};
    sample_main();
    CHECK(tr.totals().misses == 180 && tr.totals().lookups == 1000 && tr.totals().calls == 2);
    CHECK(tr.totals().overflow && tr.totals().overflow_count == 1);

    // Stock BGEN admission #2: pre-reset bank, session_zero resets ss to 0, post-reset baseline re-observed
    sample_main();
    ss_ctl[0].sample = {0, 0, 0, 0, false};
    ss_ctl[1].sample = {0, 0, 0, 0, false};
    sample_main();
    // Next admission's token-1 decode has LARGER counts than admission #1 (must NOT undercount!)
    ss_ctl[0].sample = {120, 500, 1, 0, false};
    ss_ctl[1].sample = {95,  500, 1, 0, false};
    sample_main();
    CHECK(tr.totals().misses == 395);
    CHECK(tr.totals().lookups == 2000);
    CHECK(tr.totals().calls == 4);
    CHECK(tr.totals().overflow && tr.totals().overflow_count == 1);

    // RAII partial-failure test: copy_to_slot resets layer 0, then fails & returns false before layer 1!
    auto partial_failing_copy = [&]() -> bool {
        sample_main();
        const auto guard = kvt::make_scope_exit([&] { sample_main(); });
        ss_ctl[0].sample = {0, 0, 0, 0, false};   // layer 0 was reset before failure
        return false;                              // early return: layer 1 was NOT reset
    };
    CHECK(!partial_failing_copy());
    // Now layer 0 starts fresh from 0 (+130 misses, +500 lookups, +1 call) while layer 1 advances monotonically (+10, +100, +1)
    ss_ctl[0].sample = {130, 500, 1, 0, false};
    ss_ctl[1].sample = {105, 600, 2, 0, false};
    sample_main();
    CHECK(tr.totals().misses == 395 + 130 + 10);
    CHECK(tr.totals().lookups == 2000 + 500 + 100);
    CHECK(tr.totals().calls == 4 + 1 + 1);

    // Explicit mark_qsa_states_reset before co-read session_zero
    tr.mark_qsa_states_reset(ss_q, 2);
    ss_ctl[0].sample = {200, 800, 3, 2, true};
    ss_ctl[1].sample = {150, 700, 3, 0, false};
    sample_main();
    CHECK(tr.totals().misses == 395 + 140 + 350);
    CHECK(tr.totals().lookups == 2000 + 600 + 1500);
    CHECK(tr.totals().overflow_count == 3);

    const kvt::KvStreamTotals prev_snap = tr.totals();
    ss_ctl[0].sample.misses += 10;
    ss_ctl[0].sample.lookups += 100;
    ss_ctl[0].sample.calls += 1;
    sample_main();
    const kvt::KvStreamTotals w = kvt::delta(tr.totals(), prev_snap);
    CHECK(w.misses == 10 && w.lookups == 100 && w.calls == 1 && !w.overflow);
}

void test_exit_summary_policy() {
    kvt::KvStreamTotals empty{};
    kvt::KvStreamTotals streamed{};
    streamed.any_streamed = true;
    streamed.lookups = 500;
    streamed.misses = 50;

    // Solo mode never emits batch exit line
    CHECK(!kvt::should_emit_exit_summary(false, streamed, false, empty));
    // Non-streamed batch never emits
    CHECK(!kvt::should_emit_exit_summary(true, empty, false, empty));
    // Streamed batch never reported yet -> emit
    CHECK(kvt::should_emit_exit_summary(true, streamed, false, empty));
    // Already reported identical totals -> do NOT duplicate
    CHECK(!kvt::should_emit_exit_summary(true, streamed, true, streamed));
    // New lookups arrived before QUIT -> emit
    kvt::KvStreamTotals more = streamed;
    more.lookups += 10;
    CHECK(kvt::should_emit_exit_summary(true, more, true, streamed));
    // Newly observed overflow -> emit
    kvt::KvStreamTotals ov = streamed;
    ov.overflow = true;
    ov.overflow_count = 1;
    CHECK(kvt::should_emit_exit_summary(true, ov, true, streamed));
}

}  // namespace

int main() {
    test_block_bytes_and_metrics();
    test_solo_and_zero_lookup();
    test_batch_live_ss_plus_bslot_ss();
    test_batch_freed_and_aliased_ss_direct_slot();
    test_multigpu_stages_and_non_streamed_layers();
    test_copy_residency_ctl3_overwrite_no_double_count();
    test_reset_safety_bgen_admissions_and_raii_partial_failure();
    test_exit_summary_policy();
    std::printf("kv_stream_telemetry_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
