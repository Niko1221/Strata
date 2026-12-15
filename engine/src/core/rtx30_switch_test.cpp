// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_switch_test.cpp - unit test for STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT resolution & sm_86 card guard (no GPU needed).
#include "strata/core/rtx30_q4.hpp"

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

    if (fails == 0) std::printf("rtx30_switch_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
