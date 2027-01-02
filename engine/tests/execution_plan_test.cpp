#include "strata/execution/plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::execution;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

int main() {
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
