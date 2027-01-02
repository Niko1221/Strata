// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_switch_test.cpp - unit test for STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT resolution & sm_86 card guard (no GPU needed).
#include "strata/core/rtx30_q4.hpp"
#include "strata/core/rtx30_q4_draft.hpp"

#include <cstdint>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

namespace sc = strata::core;
static constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;

static int effective(const char* q, const char* ex, int major, int minor, int integrated, uint64_t mem, int sms) {
    const sc::Rtx30Request r = sc::rtx30_q4_resolve(q, ex);
    return sc::rtx30_card_props_ok(major, minor, integrated, mem, sms) ? r.mode : 0;
}

int main() {
    // --- default OFF behavior
    {
        const sc::Rtx30Request r = sc::rtx30_q4_resolve(nullptr, nullptr);
        CHECK(r.mode == 0 && !r.explicit_req);
        const sc::Rtx30Request e = sc::rtx30_q4_resolve("", "");
        CHECK(e.mode == 0 && !e.explicit_req);
    }
    CHECK(sc::rtx30_q4_resolve("0", nullptr).mode == 0);
    CHECK(sc::rtx30_q4_resolve("0", nullptr).explicit_req);
    CHECK(sc::rtx30_q4_resolve("0", "1").mode == 0);        // =0 wins over _EXACT=1
    CHECK(sc::rtx30_q4_resolve("false", nullptr).mode == 0);
    CHECK(sc::rtx30_q4_resolve("1", nullptr).mode == 2);    // =1 -> fast
    CHECK(sc::rtx30_q4_resolve("1", "0").mode == 2);
    CHECK(sc::rtx30_q4_resolve("1", "1").mode == 1);        // =1 + EXACT=1 -> exact
    CHECK(sc::rtx30_q4_resolve(nullptr, "1").mode == 1);    // EXACT=1 alone -> exact
    CHECK(sc::rtx30_q4_resolve(nullptr, "0").mode == 0);
    {   // _EXACT=auto, the engine's default: exact from 20 GiB, asked per card (a 24 + 12 GiB pair, in both orders)
        const sc::Rtx30Request a = sc::rtx30_q4_resolve(nullptr, "auto");
        CHECK(a.mode == 1 && !a.explicit_req && a.min_vram == 20 * GiB);
        CHECK(24 * GiB >= a.min_vram && !(12 * GiB >= a.min_vram));
        CHECK(sc::rtx30_q4_resolve(nullptr, "1").min_vram == 0);   // the user's own 1: no floor
        CHECK(sc::rtx30_q4_resolve("0", "auto").mode == 0);
        CHECK(sc::rtx30_q4_resolve("1", "auto").min_vram == 0);
    }

    // --- sm_86 card guard: accepted RTX 30 / RTX A-series SKUs
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 24 * GiB, 84));  // RTX 3090 Ti (84 SMs, 24 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 24 * GiB, 82));  // RTX 3090 (82 SMs, 24 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 12 * GiB, 80));  // RTX 3080 Ti (80 SMs, 12 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 10 * GiB, 68));  // RTX 3080 (68 SMs, 10 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 16 * GiB, 48));  // RTX A4000 (48 SMs, 16 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 8 * GiB, 46));   // RTX 3070 (46 SMs, 8 GiB)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 12 * GiB, 28));  // RTX 3060 12GB (28 SMs)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 6 * GiB, 18));   // RTX 3050 6GB (18 SMs)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 4 * GiB, 16));   // RTX 3050 4GB Laptop (16 SMs)
    CHECK(sc::rtx30_card_props_ok(8, 6, 0, 48 * GiB, 84));  // RTX A6000 (84 SMs, 48 GiB)

    // --- rejected non-sm_86 / integrated cards
    CHECK(!sc::rtx30_card_props_ok(8, 0, 0, 80 * GiB, 108)); // A100 sm_80
    CHECK(!sc::rtx30_card_props_ok(8, 7, 1, 64 * GiB, 16));  // Jetson Orin sm_87 integrated
    CHECK(!sc::rtx30_card_props_ok(8, 9, 0, 24 * GiB, 128)); // RTX 4090 sm_89
    CHECK(!sc::rtx30_card_props_ok(12, 0, 0, 32 * GiB, 170));// RTX 5090 sm_120
    CHECK(!sc::rtx30_card_props_ok(12, 1, 1, 128 * GiB, 48));// GB10 sm_121
    CHECK(!sc::rtx30_card_props_ok(7, 5, 0, 24 * GiB, 72));  // Titan RTX sm_75
    CHECK(!sc::rtx30_card_props_ok(7, 0, 0, 16 * GiB, 80));  // V100 sm_70
    CHECK(!sc::rtx30_card_props_ok(8, 6, 1, 16 * GiB, 28));  // integrated sm_86 rejected
    CHECK(!sc::rtx30_card_props_ok(8, 6, 0, 2 * GiB, 16));   // < 3 GiB rejected

    // --- end-to-end effective mode
    CHECK(effective(nullptr, nullptr, 8, 6, 0, 24 * GiB, 84) == 0);
    CHECK(effective("1", nullptr, 8, 6, 0, 24 * GiB, 84) == 2);
    CHECK(effective("1", "1", 8, 6, 0, 24 * GiB, 84) == 1);
    CHECK(effective(nullptr, "1", 8, 6, 0, 12 * GiB, 80) == 1);
    CHECK(effective("1", nullptr, 8, 9, 0, 24 * GiB, 128) == 0); // refused on RTX 4090
    CHECK(effective("1", "1", 12, 0, 0, 32 * GiB, 170) == 0);    // refused on RTX 5090
    CHECK(effective("1", nullptr, 8, 0, 0, 80 * GiB, 108) == 0); // refused on A100

    // --- in a CPU-only build (STRATA_RTX30_Q4_CUDA_RUNTIME == 0), runtime calls must stay off
    CHECK(sc::rtx30_q4_mode(0) == 0);
    CHECK(!sc::rtx30_q4_active());

    // --- PR 10 Rtx30SpecSelector unit tests (resident vs spilling, tile cliff, hysteresis, TreePlan16)
    {
        sc::Rtx30SpecSelector res(false);
        // Very low confidence -> T=1 (never pays +1.28ms for p1=0.10)
        const float p_low[6] = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        CHECK(res.choose_linear_T(p_low, 6) == 1);
        // Moderate confidence -> stops at T=4 before the +1.36ms T=4->5 tile cliff!
        const float p_mid[6] = {0.75f, 0.70f, 0.65f, 0.40f, 0.40f, 0.40f};
        const int t_mid = res.choose_linear_T(p_mid, 6);
        CHECK(t_mid == 4);
        // High confidence -> jumps across tile cliff to T=6!
        const float p_hi[6] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.80f};
        CHECK(res.choose_linear_T(p_hi, 6) == 6);
        // Spilling card (12 GiB) picks narrower width than resident card on marginal confidence
        sc::Rtx30SpecSelector spill(true);
        const float p_marg[6] = {0.55f, 0.50f, 0.45f, 0.40f, 0.35f, 0.30f};
        CHECK(spill.choose_linear_T(p_marg, 6) <= res.choose_linear_T(p_marg, 6));
        // Online observation preserves monotonicity & rejects single outlier spikes
        const double before = res.est_ms(4);
        res.observe(4, 8.60, 2, false, 0.0);
        res.observe(4, 99.0, 2, false, 0.0);   // capture spike rejected
        CHECK(res.est_ms(4) < before + 0.5);
        CHECK(res.est_ms(5) >= res.est_ms(4) + 0.10);
        // Context buckets stay isolated (<3K vs 4K vs 16K)
        res.set_context(16384);
        const double ms16k_prior = res.est_ms(4);
        CHECK(ms16k_prior > res.ms[0][4]);
        res.observe(4, 14.50, 2, false, 0.0);
        CHECK(res.ms[0][4] < 9.5);
        res.set_context(128);
        // Online empirical calibration shrinks overconfident drafts when actual acceptance is 0
        sc::Rtx30SpecSelector cal(false);
        const float p_over[6] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
        const int t_before_cal = cal.choose_linear_T(p_over, 7);
        for (int r = 0; r < 12; ++r) {
            (void) cal.choose_linear_T(p_over, 7);
            cal.observe(t_before_cal, 9.0, 0, false, 0.0);
        }
        CHECK(cal.choose_linear_T(p_over, 7) < t_before_cal);
        // No sticky spilling latch when begin_request signals resident model after cold warmup
        sc::Rtx30SpecSelector xl(false);
        xl.observe(4, 15.0, 2, false, 0.08);
        xl.begin_request(256, true, false);
        CHECK(xl.spill_weight() < 0.15);
        // TreePlan16 selection
        strata::spec::TreePlan16 tp{};
        tp.T = 8;
        const float reaches[8] = {1.0f, 0.92f, 0.85f, 0.78f, 0.70f, 0.62f, 0.05f, 0.02f};
        for (int i = 0; i < 8; ++i) tp.reach[i] = reaches[i];
        const int t_tree = res.choose_tree16_T(tp, 8);
        CHECK(t_tree >= 4 && t_tree <= 6);
    }

    if (fails == 0) std::printf("rtx30_switch_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
