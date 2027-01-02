// src/core/async_promo_test.cpp - CPU unit test for zero-stall async hot-expert promotion policy.
#include "strata/core/async_promo.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    namespace ap = strata::core::async_promo;

    // 1. Eligibility rules: on by default for pinned adaptive sessions, off for reference/deterministic/env=0.
    CHECK(ap::zero_stall_eligible(true, false, false, false, false, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, false, false, false, false, true, false, "0"));
    CHECK(!ap::zero_stall_eligible(false, false, false, false, false, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, true, false, false, false, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, false, true, false, false, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, false, false, true, false, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, false, false, false, true, true, false, nullptr));
    CHECK(!ap::zero_stall_eligible(true, false, false, false, false, false, false, nullptr));

    // 2. Smooth swap budgets preserve full C1 convergence and scale down cleanly under C2..C32 batching.
    CHECK(ap::smooth_swap_budget(192, 1, 0.50) == 192);
    CHECK(ap::smooth_swap_budget(192, 1, 0.20) == 192);
    CHECK(ap::smooth_swap_budget(192, 2, 0.50) == 96);
    CHECK(ap::smooth_swap_budget(192, 8, 0.50) == 64);
    CHECK(ap::smooth_swap_budget(192, 32, 0.50) == 32);
    CHECK(ap::smooth_swap_budget(12, 8, 0.50) == 12);

    // 3. Heat-density beats_victim respects both additive gain and multiplicative hysteresis margin.
    CHECK(ap::beats_victim(4.0f, 1000, 1.0f, 1000, 0.5f, 1.25f));
    CHECK(!ap::beats_victim(2.1f, 1000, 2.0f, 1000, 0.5f, 1.25f));
    // Variable-size Q4S: smaller expert with same heat has higher heat density!
    CHECK(ap::beats_victim(3.0f, 800, 2.0f, 1200, 0.5f, 1.25f));
    // Larger expert needs proportionally higher heat to beat smaller warm victim.
    CHECK(!ap::beats_victim(3.0f, 2000, 2.0f, 1000, 0.5f, 1.25f));

    // 4. Cooldown protects freshly promoted slots for N rounds.
    ap::CooldownTracker cd;
    cd.resize(16);
    cd.mark_promoted(5);
    CHECK(cd.protected_slot(5, 2));
    CHECK(!cd.protected_slot(4, 2));
    cd.advance_round();
    CHECK(cd.protected_slot(5, 2));
    cd.advance_round();
    CHECK(!cd.protected_slot(5, 2));

    // 5. Prompt-warmed heat seeding is bounded and proportional to frequency.
    std::vector<float> u(256, 0.0f);
    std::vector<int32_t> cnt(256, 0);
    cnt[7] = 512;   // very hot in a 4096-token prompt (expected = 4096*8/256 = 128 -> 4x expected)
    cnt[8] = 64;    // 0.5x expected
    cnt[9] = 4096;  // extreme spike -> clamped to max_add (6.0)
    ap::seed_usage_from_prefill(u.data(), cnt.data(), 256, 4096, 8, 0.50f, 6.0f);
    CHECK(u[7] > 4.5f && u[7] <= 6.0f);
    CHECK(u[8] > 0.5f && u[8] < 1.0f);
    CHECK(std::fabs(u[9] - 6.0f) < 1e-5f);
    CHECK(u[0] == 0.0f);

    std::printf("async_promo_test: PASS\n");
    return 0;
}
