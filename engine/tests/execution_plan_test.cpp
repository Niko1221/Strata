#include "strata/execution/plan.hpp"
#include "strata/execution/execution_capabilities.hpp"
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

int main() {
    execution_capabilities();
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
