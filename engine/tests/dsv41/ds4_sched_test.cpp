// Pure-CPU unit tests for strata-dsv41 prefill/decode interleaving,
// mixed-tenant speculative batch isolation, and stack-resident runaway loop guard.
#include "ds4_sched.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

void test_prefill_decode_interleave() {
    using namespace strata::ds4::sched;
    InterleaveCfg cfg;
    CHECK(cfg.min_rem == 8192, "default DS4_INTERLEAVE_MIN_REM must be 8192");
    CHECK(cfg.interactive_burst == 2, "default DS4_INTERACTIVE_BURST must be 2");
    CHECK(cfg.short_prompt_max == 1024, "default short_prompt_max must be 1024");
    CHECK(cfg.enabled(), "interleave enabled by default");
    CHECK(!cfg.is_long_prefill(8191), "8191 < 8192 is not long prefill");
    CHECK(cfg.is_long_prefill(8192), "8192 qualifies as long prefill");
    CHECK(cfg.is_short_prompt(1024), "1024 qualifies as short prompt");
    CHECK(!cfg.is_short_prompt(1025), "1025 is not short prompt");

    InterleaveState st(cfg);
    CHECK(st.should_chunk_admit(16384, 512), "long prompt must chunk-admit when prompt_chunk > 0");
    CHECK(!st.should_chunk_admit(4096, 512), "medium prompt below min_rem keeps default admit");
    CHECK(!st.should_chunk_admit(16384, 0), "prompt_chunk==0 disables chunk admit");

    // Yielded prefill boundary detection & vision/QUIT deferral
    CHECK(!st.is_yielded_prefill(true, false, 0, 0, 16384), "not started is not mid-yield");
    CHECK(st.is_yielded_prefill(true, false, 0, 2048, 16384), "mid-chunk long prefill is yielded");
    CHECK(!st.is_yielded_prefill(true, false, 0, 16384, 16384), "completed prefill is not yielded");
    CHECK(!st.is_yielded_prefill(true, false, 0, 512, 4096), "short/medium prefill not long-yielded");
    CHECK(st.should_defer_vision(true), "vision deferred across yielded prefill boundary");
    CHECK(st.should_defer_quit(true), "QUIT teardown deferred across yielded prefill boundary");
    CHECK(!st.should_defer_vision(false), "vision immediate when no yielded prefill");
    CHECK(!st.should_defer_quit(false), "QUIT immediate when no yielded prefill");

    // Interactive burst: with a long prefill queued and sibling decoding, drain 2 decode steps per chunk
    CHECK(st.choose_turn(true, true, true, false, 0, 1) == TurnChoice::kDecode,
          "decode step 1 drains before long prefill chunk");
    CHECK(st.choose_turn(true, true, true, false, 1, 1) == TurnChoice::kDecode,
          "decode step 2 drains before long prefill chunk");
    CHECK(st.choose_turn(true, true, true, false, 2, 1) == TurnChoice::kPrefill,
          "long prefill advances after 2 interactive decode steps");

    // Non-long prefill honors base_read_rounds without extra burst delay
    CHECK(st.choose_turn(true, true, false, false, 0, 1) == TurnChoice::kDecode,
          "non-long prefill waits for base_read_rounds");
    CHECK(st.choose_turn(true, true, false, false, 1, 1) == TurnChoice::kPrefill,
          "non-long prefill runs at base_read_rounds");

    // Short prompt (<= 1024) prioritized ahead of long prefill, capped by short_burst_cap
    CHECK(st.pick_short_reader({16384, 256, 32768}) == 1, "short prompt jumps ahead of long prefill");
    CHECK(st.pick_short_reader({2048, 256}) == -1, "no override when no long prefill present");
    InterleaveState st_short(cfg);
    for (int i = 0; i < cfg.short_burst_cap; ++i) {
        CHECK(st_short.choose_turn(true, true, true, true, 0, 1) == TurnChoice::kPrefill,
              "short prompt served ahead of long prefill within burst cap");
    }
    CHECK(st_short.choose_turn(true, true, true, true, 0, 1) == TurnChoice::kDecode,
          "short prompt burst cap yields back to decode");

    // Rollback (=0): exact legacy behavior restored
    InterleaveCfg off_rem = cfg;
    off_rem.min_rem = 0;
    CHECK(!off_rem.enabled(), "DS4_INTERLEAVE_MIN_REM=0 disables interleaving");
    InterleaveState st_off(off_rem);
    CHECK(!st_off.should_chunk_admit(32768, 512), "disabled does not chunk-admit");
    CHECK(!st_off.should_defer_vision(true), "disabled does not defer vision");
    CHECK(!st_off.should_defer_quit(true), "disabled does not defer QUIT");
    CHECK(st_off.choose_turn(true, true, true, false, 1, 1) == TurnChoice::kPrefill,
          "disabled honors base_read_rounds=1 identically to legacy");

    InterleaveCfg off_burst = cfg;
    off_burst.interactive_burst = 0;
    CHECK(!off_burst.enabled(), "DS4_INTERACTIVE_BURST=0 disables interleaving");
}

void test_mixed_spec_isolation() {
    using namespace strata::ds4::sched;

    // Simulate --parallel 128 mixed workload:
    //   - 8 unconstrained spec=1 slots (room=128)
    //   - 60 spec=0 slots
    //   - 60 slots near max_new / cooldown (room=1)
    std::vector<SpecSlotInfo> slots;
    for (int i = 0; i < 8; ++i) slots.push_back({true, 128});
    for (int i = 0; i < 60; ++i) slots.push_back({false, 128});
    for (int i = 0; i < 60; ++i) slots.push_back({true, 1});

    const SpecPartition p = partition_spec_batch(slots);
    CHECK(p.is_mixed(), "128-slot mixed tenant batch detected as mixed");
    CHECK(p.spec_idx.size() == 8u, "exactly 8 unconstrained slots remain spec_eligible");
    CHECK(p.nospec_idx.size() == 120u, "120 spec=0 + room=1 slots isolated to nospec");

    // Share math when 32 constrained + 4 unconstrained share vmax=64:
    // Legacy vmax/nn = 64/36 = 1 (kills drafting). Isolated share = (64-32)/4 = 8.
    CHECK(mixed_spec_share(64, 36, 4, false) == 1, "legacy share collapses to 1");
    CHECK(mixed_spec_share(64, 36, 4, true) == 8, "isolated share gives 8 rows/slot to unconstrained siblings");
    CHECK(mixed_spec_share(64, 64, 4, true) == 1, "saturated 64-slot group reports share=1");

    // 1-pass vs split policy in step_multi_spec:
    //   - Small mixed batch (3 spec + 1 cool <= 64) stays in 1 forward pass
    CHECK(!should_split_mixed_verify(3, 1, 64),
          "3 spec + 1 cool (7 <= 64) stays in 1 step_multi_spec pass");
    CHECK(mixed_spec_share(64, 4, 3, true) == 21,
          "3 spec + 1 cool shares remaining 63 rows -> 21 rows/spec slot");
    //   - Medium mixed batch (4 spec + 32 nospec -> 32 + 8 = 40 <= 64) fits 1 pass
    CHECK(!should_split_mixed_verify(4, 32, 64),
          "4 spec + 32 nospec (40 <= 64) fits in 1 pass with 8 rows/spec slot");
    //   - Oversized mixed batches (40 nospec + 24 spec = 88 > 64, or 120 + 8 = 136 > 64) split
    CHECK(should_split_mixed_verify(24, 40, 64),
          "40 nospec + 24 spec (88 > 64) must split so spec slots are not starved");
    CHECK(should_split_mixed_verify(8, 120, 64),
          "120 nospec + 8 spec (--parallel 128) must split cleanly");
    //   - Homogeneous batches never split
    CHECK(!should_split_mixed_verify(0, 64, 64), "all-nospec never splits");
    CHECK(!should_split_mixed_verify(32, 0, 64), "all-spec never splits");
}

void test_runaway_detector() {
    using namespace strata::ds4::sched;
    static_assert(sizeof(RunawayDetector) <= 2048, "RunawayDetector must be <= 2 KiB");
    CHECK(sizeof(RunawayDetector) <= 2048, "sizeof(RunawayDetector) <= 2048 B");

    RunawayCfg cfg;
    CHECK(cfg.enabled && cfg.max_reps == 48, "default RunawayCfg is enabled=true, max_reps=48");

    // 1. Exact 48x 16-token repetition loop: 47x must NOT trigger, 48th MUST trigger
    {
        RunawayDetector det;
        std::vector<int32_t> prompt(64);
        for (int i = 0; i < 64; ++i) prompt[static_cast<size_t>(i)] = 1000 + i;
        det.init(cfg, prompt.data(), prompt.size());

        bool tripped = false;
        int tripped_rep = -1;
        for (int rep = 1; rep <= 48; ++rep) {
            for (int j = 0; j < 16; ++j) {
                const bool hit = det.on_token(5000 + j, prompt.data(), prompt.size());
                if (hit && !tripped) {
                    tripped = true;
                    tripped_rep = rep;
                }
            }
        }
        CHECK(tripped, "48x 16-token loop must trigger runaway guard");
        CHECK(tripped_rep == 48, "must trigger on exact 48th repetition (not earlier)");
    }

    // 2. Period-1 repetition loop (same token repeated)
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool tripped = false;
        int tripped_at = -1;
        for (int i = 1; i <= 100; ++i) {
            if (det.on_token(42, nullptr, 0)) {
                tripped = true;
                tripped_at = i;
                break;
            }
        }
        CHECK(tripped, "period-1 loop must trigger runaway guard");
        CHECK(tripped_at == 16 + 47, "period-1 triggers at exact 48th 16-gram (token 63)");
    }

    // 3. Period-32 repetition loop (32 distinct 16-grams repeating in 128-entry table)
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool tripped = false;
        int tripped_rep = -1;
        for (int rep = 1; rep <= 50 && !tripped; ++rep) {
            for (int j = 0; j < 32; ++j) {
                if (det.on_token(9000 + j, nullptr, 0)) {
                    tripped = true;
                    tripped_rep = rep;
                    break;
                }
            }
        }
        CHECK(tripped && tripped_rep == 48, "period-32 loop triggers on exact 48th repetition");
    }

    // 4. Long looping prompt (issue #11355 class): ~1.7k-token prompt containing a 16-token
    //    sentence repeated 100x. Verbatim copy up to 100x MUST NOT trigger; looping 48x beyond
    //    prompt multiplicity MUST trigger cleanly.
    {
        RunawayDetector det;
        std::vector<int32_t> prompt;
        prompt.reserve(1720);
        for (int i = 0; i < 120; ++i) prompt.push_back(20000 + i);
        for (int rep = 0; rep < 100; ++rep) {
            for (int j = 0; j < 16; ++j) prompt.push_back(7700 + j);
        }
        det.init(cfg, prompt.data(), prompt.size());

        bool false_pos = false;
        for (int rep = 1; rep <= 100; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (det.on_token(7700 + j, prompt.data(), prompt.size())) false_pos = true;
            }
        }
        CHECK(!false_pos, "verbatim copy of 100x repeated prompt block must be exempt");

        bool caught_excess = false;
        int excess_rep = -1;
        for (int rep = 1; rep <= 50 && !caught_excess; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (det.on_token(7700 + j, prompt.data(), prompt.size())) {
                    caught_excess = true;
                    excess_rep = rep;
                    break;
                }
            }
        }
        CHECK(caught_excess && excess_rep == 48,
              "excess 48x loop beyond prompt copies must still be caught");
    }

    // 5. Short-prompt bloom fallback when prompt_ids is omitted in on_token()
    {
        RunawayDetector det;
        std::vector<int32_t> prompt(64);
        for (int i = 0; i < 64; ++i) prompt[static_cast<size_t>(i)] = 300 + (i % 16);
        det.init(cfg, prompt.data(), prompt.size());
        bool bloom_fp = false;
        for (int rep = 0; rep < 60; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (det.on_token(300 + j, nullptr, 0)) bloom_fp = true;
            }
        }
        CHECK(!bloom_fp, "short-prompt bloom fallback exempts prompt 16-grams");
    }

    // 6. Diverse normal generation (4096 tokens, including occasional 20x phrasing) never triggers
    {
        RunawayDetector det;
        det.init(cfg, nullptr, 0);
        bool false_pos = false;
        for (int i = 0; i < 4096; ++i) {
            const int32_t tok = (i % 97 == 0) ? 111 : (30000 + i);
            if (det.on_token(tok, nullptr, 0)) false_pos = true;
        }
        CHECK(!false_pos, "normal diverse generation must never trigger");
    }

    // 7. Sibling isolation: slot A triggers runaway while slot B stays untouched
    {
        RunawayDetector slot_a, slot_b;
        slot_a.init(cfg, nullptr, 0);
        slot_b.init(cfg, nullptr, 0);
        bool a_hit = false, b_hit = false;
        for (int rep = 0; rep < 48; ++rep) {
            for (int j = 0; j < 16; ++j) {
                if (slot_a.on_token(800 + j, nullptr, 0)) a_hit = true;
                if (slot_b.on_token(50000 + rep * 16 + j, nullptr, 0)) b_hit = true;
            }
        }
        CHECK(a_hit && !b_hit, "runaway on slot A must never affect sibling slot B");
    }

    // 8. Rollback (DS4_RUNAWAY_GUARD=0) disables cleanly
    {
        RunawayCfg off = cfg;
        off.enabled = false;
        RunawayDetector det;
        det.init(off, nullptr, 0);
        bool hit = false;
        for (int i = 0; i < 1000; ++i) {
            if (det.on_token(42, nullptr, 0)) hit = true;
        }
        CHECK(!hit, "DS4_RUNAWAY_GUARD=0 must disable runaway detection completely");
    }
}

static void test_serve_schedule() {
    using strata::ds4::sched::serve_schedule;
    using strata::execution::Backend;
    for (auto backend : {Backend::cuda, Backend::hip, Backend::metal, Backend::sycl}) {
        CHECK(!serve_schedule(backend, 4, 1, 8), "a load-time clamp cannot satisfy --parallel 4");
        CHECK(!serve_schedule(backend, 4, 3, 8), "partially allocated state");
        CHECK(!serve_schedule(backend, 9, 9, 8), "protocol limit");
        CHECK(!serve_schedule(backend, 2, 2, 0), "missing verifier");
        const auto one = serve_schedule(backend, 1, 1, 8);
        CHECK(one && one.decode_rows == 1 && !one.split(), "a wide verifier does not add requests");
        for (int n = 2; n <= 8; ++n) {
            for (int width = 1; width <= 8; ++width) {
                const auto plan = serve_schedule(backend, n, n, width);
                CHECK(plan && plan.sequences == n, "all IDs stay live across windows");
                CHECK(plan.decode_rows == std::min(n, width), "bound each step");
                CHECK(plan.split() == (n > width), "split only when needed");
            }
        }
        // 1) DeepSeek-V4.1-Flash compressed KV is kKvFp4 (ds4_kernels.cuh:25, ds4_model.cu:17320 INFO kv=fp4;
        //    local sliding window ring win is kKvFp8). schedule.kv must carry KvFormat::CompressedLatentFp4 so
        //    Checkpoint II reconciliation catches KV format drift (including Fp8/Fp16/missing).
        const auto p2 = serve_schedule(backend, 2, 2, 8);
        CHECK(p2 && p2.kv.has_value() && *p2.kv == strata::memory::KvFormat::CompressedLatentFp4,
              "DeepSeek schedule must record concrete KvFormat::CompressedLatentFp4");
        strata::execution::AllocationSnapshot alloc{};
        alloc.allocated_sequences = 2;
        alloc.allocated_decode_writers = 2;
        alloc.allocated_verify_rows = 8;
        alloc.allocated_kv = strata::memory::KvFormat::CompressedLatentFp4;
        CHECK(strata::execution::reconcile_allocation(p2, alloc).ok(),
              "DeepSeek CompressedLatentFp4 allocation reconciles cleanly");
        alloc.allocated_kv = strata::memory::KvFormat::Fp8;
        CHECK(!strata::execution::reconcile_allocation(p2, alloc).ok(),
              "DeepSeek wrong KV format (Fp8 window-only format) must fail Checkpoint II reconciliation");
        alloc.allocated_kv = strata::memory::KvFormat::Fp16;
        CHECK(!strata::execution::reconcile_allocation(p2, alloc).ok(),
              "DeepSeek wrong KV format (Fp16) must fail Checkpoint II reconciliation");
        alloc.allocated_kv = std::nullopt;
        CHECK(!strata::execution::reconcile_allocation(p2, alloc).ok(),
              "DeepSeek missing KV format must fail Checkpoint II reconciliation");
        // Non-tautological pre-load -> post-load clamp check: pre-load planned 4 sequences,
        // actual m.load() clamped to 2 under tight VRAM -> Checkpoint II catches sequence_deficit.
        const auto preload4 = serve_schedule(backend, 4, strata::ds4::sched::max_conversations, 16);
        strata::execution::AllocationSnapshot clamped{};
        clamped.allocated_sequences = 2;
        clamped.allocated_decode_writers = 2;
        clamped.allocated_verify_rows = 16;
        clamped.allocated_kv = strata::memory::KvFormat::CompressedLatentFp4;
        CHECK(preload4 &&
                  strata::execution::reconcile_allocation(preload4, clamped).error ==
                      strata::execution::ReconcileError::sequence_deficit,
              "Pre-load 4-sequence plan must fail Checkpoint II when post-load clamps to 2");
    }
    // 2) DeepSeek-V4.1-Flash has no CPU serve backend; Backend::cpu must fail closed.
    CHECK(!serve_schedule(Backend::cpu, 1, 1, 8),
          "Backend::cpu has no DeepSeek serve backend and must fail closed");
}

}   // namespace

int main() {
    test_serve_schedule();
    test_prefill_decode_interleave();
    test_mixed_spec_isolation();
    test_runaway_detector();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_sched_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_sched_test: ALL PASS (sizeof(RunawayDetector)=%zu B)\n",
                sizeof(strata::ds4::sched::RunawayDetector));
    return 0;
}
