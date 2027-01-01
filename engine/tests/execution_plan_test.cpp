#include "strata/execution/plan.hpp"
#include "strata/execution/execution_capabilities.hpp"
#include "strata/program/serve_execution.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::execution;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

static void execution_capabilities() {
    ExecutionCapabilities caps{};
    ExecutionRequest req{};
    const auto plan = [&] (int rows = 4) { return resolve_execution(caps, req, rows); };
    CHECK(!plan());  // unknown capacity
    caps.max_sequences = caps.max_decode_rows = 4;
    CHECK(plan().decode_rows == 1);
    req.sequences = 4;
    CHECK(!plan());  // no isolated state
    caps.features.private_state = true;
    CHECK(plan() && !plan().split());
    CHECK(!plan(3));
    caps.split_windows = true;
    CHECK(plan(3) && plan(3).split() && plan(3).sequences == 4 && plan(3).decode_rows == 3);
    req.min_decode_rows = 4;
    CHECK(!plan(3));
    req.min_decode_rows = 1;
    for (int n = -1; n <= 5; ++n) {
        req.sequences = n;
        for (int width = 0; width <= 5; ++width) {
            caps.max_decode_rows = width;
            for (int rows = -1; rows <= 5; ++rows) {
                auto got = plan(rows);
                CHECK(bool(got) == (n >= 1 && n <= 4 && width > 0 && rows > 0));
                if (got) CHECK(got.decode_rows == (std::min)({n, width, rows}));
            }
        }
    }

    req.sequences = 4;
    caps.max_decode_rows = 4;
    req.backend = Backend::cuda;
    CHECK(!plan());
    caps.backend = Backend::cuda;
    for (auto flag : {&ExecutionFeatures::yield_prefill, &ExecutionFeatures::mixed_step,
                      &ExecutionFeatures::cancel, &ExecutionFeatures::resume,
                      &ExecutionFeatures::rollback, &ExecutionFeatures::shared_prefix,
                      &ExecutionFeatures::grow_kv, &ExecutionFeatures::sampling}) {
        req.required.*flag = true;
        CHECK(!plan());
        caps.features.*flag = true;
        CHECK(plan());
    }
    req.required.prefill_sequences = 2;
    CHECK(!plan());
    caps.features.prefill_sequences = 4;
    CHECK(plan());
    req.required.prefill_sequences = 4;
    CHECK(!plan());  // no sequence left to decode
    req.required.prefill_sequences = 2;
    req.required.vision = VisionMode::concurrent;
    caps.features.vision = VisionMode::exclusive;
    CHECK(!plan());
    req.required.vision = VisionMode::exclusive;
    CHECK(plan());

    req.kv = strata::memory::KvFormat::Bf16;
    CHECK(!plan());
    caps.kv = strata::memory::KvFormat::Fp16;
    CHECK(!plan());
    caps.kv = req.kv;
    req.draft_tokens = 2;
    CHECK(!plan());
    req.drafter = DrafterKind::dspark;
    caps.draft = {DrafterKind::dspark, 2, false, true};
    CHECK(!plan());
    caps.draft = {DrafterKind::dspark, 2, true, false};
    CHECK(!plan());
    caps.draft.sampled = true;
    CHECK(plan());
    req.draft_tokens = 3;
    CHECK(!plan());
    req.draft_tokens = 2;
    req.quality = Quality::bitwise;
    caps.quality = Quality::bounded_drift;
    CHECK(!plan());
    caps.quality = Quality::bitwise;
    CHECK(plan());
}

static void mx1_verify_row_budget() {
    // MX-1a (hy4flash counterexample): solo sequence with draft_tokens = 3 needs
    // 1 + 3 = 4 verification rows, so available_rows = 1 must be rejected.
    ExecutionCapabilities hy4{};
    hy4.backend = Backend::hip;
    hy4.max_sequences = 1;
    hy4.max_decode_rows = 1;
    hy4.draft = {DrafterKind::mtp, 3, false, false};

    ExecutionRequest hy4_req{};
    hy4_req.backend = Backend::hip;
    hy4_req.sequences = 1;
    hy4_req.min_decode_rows = 1;
    hy4_req.drafter = DrafterKind::mtp;
    hy4_req.draft_tokens = 3;

    CHECK(!resolve_execution(hy4, hy4_req, 1));
    CHECK(!resolve_execution(hy4, hy4_req, 3));
    const auto hy4_ok = resolve_execution(hy4, hy4_req, 4);
    CHECK(hy4_ok && hy4_ok.decode_rows == 1 && !hy4_ok.split());

    // MX-1b (qwen35 counterexample): 8 resident sessions + batch-mtp (1 draft token
    // per writer -> 2 rows/writer = 16 verify rows) inside kVerify = 8 without
    // window splitting must be rejected.
    ExecutionCapabilities q35{};
    q35.backend = Backend::cuda;
    q35.max_sequences = 8;
    q35.max_decode_rows = 8;
    q35.split_windows = false;
    q35.features.private_state = true;
    q35.draft = {DrafterKind::mtp, 1, true, false};

    ExecutionRequest q35_req{};
    q35_req.backend = Backend::cuda;
    q35_req.sequences = 8;
    q35_req.min_decode_rows = 1;
    q35_req.drafter = DrafterKind::mtp;
    q35_req.draft_tokens = 1;

    CHECK(!resolve_execution(q35, q35_req, 8));

    // Enabling window splitting allows 4 writers * (1 + 1) = 8 verify rows per window.
    q35.split_windows = true;
    const auto q35_split = resolve_execution(q35, q35_req, 8);
    CHECK(q35_split && q35_split.split() && q35_split.sequences == 8 && q35_split.decode_rows == 4);

    // Increasing verification row budget to 16 runs all 8 writers unsplit.
    q35.split_windows = false;
    const auto q35_full = resolve_execution(q35, q35_req, 16);
    CHECK(q35_full && !q35_full.split() && q35_full.sequences == 8 && q35_full.decode_rows == 8);
    CHECK(q35_full.verify_rows == 16 && q35_full.required_verify_rows() == 16);

    // Independent max_verify_rows cap narrows available_rows even when caller passes more.
    q35.max_verify_rows = 8;
    CHECK(!resolve_execution(q35, q35_req, 16));
    q35.split_windows = true;
    const auto q35_capped = resolve_execution(q35, q35_req, 16);
    CHECK(q35_capped && q35_capped.decode_rows == 4 && q35_capped.verify_rows == 8);
    CHECK(q35_capped.required_verify_rows() == 8);

    // Negative max_verify_rows is rejected.
    q35.max_verify_rows = -1;
    CHECK(!resolve_execution(q35, q35_req, 16));

    // Opportunistic spare-row reservation (Qwen3.6 batch MTP counterexample):
    // 2..8 active sessions reserve 1 anchor each; proposals fill spare rows (8 - active),
    // pausing cleanly to 0 proposals at active=8 while rejecting active=9.
    ExecutionCapabilities q36_opp{};
    q36_opp.backend = Backend::cuda;
    q36_opp.max_sequences = 8;
    q36_opp.max_decode_rows = 8;
    q36_opp.max_verify_rows = 8;
    q36_opp.split_windows = false;
    q36_opp.features.private_state = true;
    q36_opp.draft = {DrafterKind::mtp, 1, true, false};
    q36_opp.draft_reservation = SpeculationReservation::opportunistic_spare_rows;
    ExecutionRequest q36_req{};
    q36_req.backend = Backend::cuda;
    q36_req.drafter = DrafterKind::mtp;
    q36_req.draft_tokens = 1;
    for (int active = 2; active <= 8; ++active) {
        q36_req.sequences = active;
        const auto s = resolve_execution(q36_opp, q36_req, 8);
        CHECK(s && !s.split() && s.decode_rows == active && s.verify_rows == 8);
        CHECK(s.required_verify_rows() == active);
        CHECK(!s.requires_mandatory_draft_rows());
        CHECK(s.max_step_proposals(active) == (std::min)(active, 8 - active));
    }
    // Benchmark-matrix occupancy trace: 4 -> 5 -> 8 -> 7 yields max proposals 4 -> 3 -> 0 -> 1.
    q36_req.sequences = 8;
    const auto q36_8 = resolve_execution(q36_opp, q36_req, 8);
    CHECK(q36_8.max_step_proposals(4) == 4);
    CHECK(q36_8.max_step_proposals(5) == 3);
    CHECK(q36_8.max_step_proposals(8) == 0);
    CHECK(q36_8.max_step_proposals(7) == 1);
    q36_req.sequences = 9;
    CHECK(!resolve_execution(q36_opp, q36_req, 8));

    // Solo-only-in-batch reservation (Glimmer --draft + --parallel > 1):
    // reserves max(decode_rows, 1 + draft_k), emits draft_k proposals solo and 0 in batch.
    ExecutionCapabilities glim{};
    glim.backend = Backend::cuda;
    glim.max_sequences = 64;
    glim.max_decode_rows = 64;
    glim.max_verify_rows = 64;
    glim.features.private_state = true;
    glim.draft = {DrafterKind::dfly2, 15, false, true};
    glim.draft_reservation = SpeculationReservation::solo_only_in_batch;
    ExecutionRequest glim_req{};
    glim_req.backend = Backend::cuda;
    glim_req.sequences = 4;
    glim_req.drafter = DrafterKind::dfly2;
    glim_req.draft_tokens = 15;
    const auto glim_4 = resolve_execution(glim, glim_req, 16);
    CHECK(glim_4 && glim_4.decode_rows == 4 && glim_4.verify_rows == 16);
    CHECK(glim_4.required_verify_rows() == 16);
    CHECK(glim_4.max_step_proposals(1) == 15);
    CHECK(glim_4.max_step_proposals(2) == 0);
    CHECK(glim_4.max_step_proposals(4) == 0);
    // Insufficient verify rows for solo drafting (< 1 + 15) still fails closed.
    CHECK(!resolve_execution(glim, glim_req, 15));

    // Direct ExecutionCapabilities min_decode_rows and min_expert_pool_slots enforcement.
    ExecutionCapabilities ncx_caps{};
    ncx_caps.backend = Backend::cuda;
    ncx_caps.max_sequences = 8;
    ncx_caps.max_decode_rows = 4;
    ncx_caps.max_verify_rows = 16;
    ncx_caps.min_decode_rows = 3;
    ncx_caps.split_windows = true;
    ncx_caps.features.prefill_sequences = 2;
    ncx_caps.features.yield_prefill = true;
    ncx_caps.features.private_state = true;
    ncx_caps.features.cancel = true;
    ncx_caps.features.grow_kv = true;
    ncx_caps.kv = strata::memory::KvFormat::CompressedLatentFp4;
    ncx_caps.draft = {DrafterKind::dmtp, 3, true, false};
    ncx_caps.quality = Quality::bitwise;
    ncx_caps.min_expert_pool_slots = 1024;

    ExecutionRequest min_win_req{};
    min_win_req.backend = Backend::cuda;
    min_win_req.sequences = 2;
    min_win_req.required.private_state = true;
    CHECK(!resolve_execution(ncx_caps, min_win_req, 16));

    ExecutionRequest ncx_req{};
    ncx_req.backend = Backend::cuda;
    ncx_req.sequences = 8;
    ncx_req.required.prefill_sequences = 2;
    ncx_req.required.yield_prefill = true;
    ncx_req.required.private_state = true;
    ncx_req.required.cancel = true;
    ncx_req.required.grow_kv = true;
    ncx_req.kv = strata::memory::KvFormat::CompressedLatentFp4;
    ncx_req.drafter = DrafterKind::dmtp;
    ncx_req.draft_tokens = 3;
    ncx_req.quality = Quality::bitwise;
    const auto ncx_sched = resolve_execution(ncx_caps, ncx_req, 32);
    CHECK(ncx_sched && ncx_sched.split() && ncx_sched.decode_rows == 4 && ncx_sched.verify_rows == 16);
    CHECK(ncx_sched.required_verify_rows() == 16);
    CHECK(ncx_sched.min_expert_pool_slots == 1024);

    // Concrete KvFormat round-trip, alias normalization, and validity checks.
    using strata::memory::KvFormat;
    for (const auto f : {KvFormat::Int8, KvFormat::Fp16, KvFormat::Bf16, KvFormat::Fp32,
                         KvFormat::Fp8, KvFormat::K8V8, KvFormat::K8V4, KvFormat::Q5_0,
                         KvFormat::Q4_0, KvFormat::Q4_1, KvFormat::NvFp4,
                         KvFormat::CompressedLatentFp4, KvFormat::MlaLatent,
                         KvFormat::Q8_0, KvFormat::F16X2}) {
        CHECK(strata::memory::valid_format(f));
        const auto name = strata::memory::kv_format_name(f);
        CHECK(!name.empty() && name != "unknown");
        const auto parsed = strata::memory::kv_format(name);
        CHECK(parsed && *parsed == f);
        CHECK(strata::memory::snapshot_tag(f) == (f == KvFormat::Bf16 ? 64 : 0));
    }
    CHECK(strata::memory::kv_format_from_alias("f32") == KvFormat::Fp32);
    CHECK(strata::memory::kv_format_from_alias("half") == KvFormat::Fp16);
    CHECK(strata::memory::kv_format_from_alias("q8") == KvFormat::Q8_0);
    CHECK(strata::memory::kv_format_from_alias("q4") == KvFormat::Q4_0);
    CHECK(strata::memory::kv_format_from_alias("f16x2") == KvFormat::F16X2);
    CHECK(!strata::memory::valid_format(static_cast<KvFormat>(99)));
    CHECK(!strata::memory::kv_format("bogus").has_value());

    // Shared serve_execution() adapter checks (KV exact match, split windows, DF2 shrink floor).
    BuiltExecutionPlan sp{};
    sp.backend = Backend::cuda;
    sp.verification = {Kernel::slot_rows, 8};
    sp.runtime_policy.memory.kv = KvFormat::Fp16;
    sp.runtime_policy.prepared.kv = KvFormat::Fp16;
    CHECK(strata::program::serve_batch_groups_allowed(true, true, 2, 8, true));
    CHECK(!strata::program::serve_batch_groups_allowed(true, true, 2, 8, false));
    CHECK(strata::program::serve_df2_shrink_allowed(true, 4, 2, 4));
    CHECK(!strata::program::serve_df2_shrink_allowed(true, 3, 2, 4));
    CHECK(!strata::program::serve_execution(sp, 4, 4, 8, false, "fp16", "int8"));
    const auto se_ok = strata::program::serve_execution(sp, 4, 4, 8, false, "fp16", "fp16");
    CHECK(se_ok && se_ok.decode_rows == 4 && sp.effective_window_rows == 4);
}

int main() {
    execution_capabilities();
    mx1_verify_row_budget();
    BackendCapabilities caps{Backend::cuda, 32, 64, true, true, alignof(float)};
    ExecutionBudget memory{16, 4096};
    const Verification batch{32, 32, true, Precision::fp32, Acceptance::greedy};
    auto plan = plan_verification(caps, memory, batch);
    CHECK(plan.kernel == Kernel::slot_rows && plan.rows == 16);
    CHECK(plan.remaining(14) == 2 && plan.remaining(16) == 0);
    CHECK(memory.reserve_residual(2, 2, 128) == 2048);
    CHECK(memory.reserve_residual(2, 2, 128) == 2048);
    CHECK(memory.reserve_residual(1, 1, 1) == 0);
    CHECK(memory.reserved_bytes == 4096);
    auto solo = batch;
    solo.slots = 1;
    solo.indexed = false;
    solo.scheduler_rows = 4;
    CHECK(plan_verification(caps, memory, solo).kernel == Kernel::gen);
    CHECK(plan_verification(caps, memory, solo).rows == 4);
    solo.contract.quality = Quality::bitwise;
    CHECK(plan_verification(caps, memory, solo).kernel == Kernel::unavailable);
    caps.slot_rows = false;
    CHECK(plan_verification(caps, memory, batch).kernel == Kernel::unavailable);

    caps.slot_rows = true;
    const auto rejected = [&](Verification q) {
        auto result = plan_verification(caps, memory, q);
        return result.kernel == Kernel::unavailable && result.rows == 0;
    };
    for (int n : {-1, 0, 65}) {
        auto q = batch;
        q.slots = n;
        CHECK(rejected(q));
    }
    auto bad = batch;
    bad.indexed = false;
    CHECK(rejected(bad));
    bad = batch;
    bad.residual = Precision::fp16;
    CHECK(rejected(bad));
    bad = batch;
    bad.scheduler_rows = 0;
    CHECK(rejected(bad));
    caps.fp32_residual = false;
    CHECK(rejected(batch));
    caps.fp32_residual = true;
    caps.max_rows = 8;
    CHECK(plan_verification(caps, memory, batch).rows == 8);
    CHECK(plan.remaining(-1) == 0 && plan.remaining(17) == 0);
    auto direct = batch;
    direct.slots = 1;
    for (int retry : {4, 3, 2, 1}) {
        direct.scheduler_rows = retry;
        const auto next = plan_verification(caps, memory, direct);
        CHECK(next.kernel == Kernel::slot_rows && next.rows == retry);
    }
    alignas(16) float residual[4]{};
    caps.residual_alignment = 16;
    CHECK(caps.accepts_residual(residual));
    CHECK(!caps.accepts_residual(residual + 1));
    CHECK(!caps.accepts_residual(nullptr));
    for (unsigned alignment : {0u, 2u, 7u}) {
        caps.residual_alignment = alignment;
        CHECK(rejected(batch));
        CHECK(!caps.accepts_residual(residual));
    }
    ExecutionBudget small{8, 64};
    CHECK(small.reserve_residual(2, 2, 5) == 0);
    CHECK(small.reserve_residual(0, 1, 1) == 0);
    CHECK(small.reserve_residual(2, 2, 4) == 64);
    ExecutionBudget enormous{16, std::numeric_limits<std::size_t>::max()};
    const int big = std::numeric_limits<int>::max();
    CHECK(enormous.reserve_residual(big, big, big) == 0);
    CHECK(enormous.reserved_bytes == 0);
}
