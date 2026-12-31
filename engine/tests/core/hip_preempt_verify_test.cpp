// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/core/hip_preempt_verify_test.cpp - unit tests for the Linux ROCm KFD preemption expert-copy guard (A14, rocm-systems#16406).
#include "strata/core/hip_preempt_verify.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core::hip_preempt;
    using strata::core::kfd_settle::Reading;

    // Mode parsing
    CHECK(parse_mode(nullptr) == Mode::OnPreempt);
    CHECK(parse_mode("") == Mode::OnPreempt);
    CHECK(parse_mode("1") == Mode::OnPreempt);
    CHECK(parse_mode("auto") == Mode::OnPreempt);
    CHECK(parse_mode("0") == Mode::Off);
    CHECK(parse_mode("off") == Mode::Off);
    CHECK(parse_mode("false") == Mode::Off);
    CHECK(parse_mode("force") == Mode::Force);
    CHECK(parse_mode("FORCE") == Mode::Force);

    // Trigger rule
    const Reading r0{Reading::Ok, 100};
    const Reading r0_same{Reading::Ok, 100};
    const Reading r1{Reading::Ok, 115};
    const Reading r_miss{Reading::Missing, 0};
    CHECK(!should_verify(r0, r0_same, Mode::OnPreempt));
    CHECK(should_verify(r0, r1, Mode::OnPreempt));
    CHECK(!should_verify(r0, r1, Mode::Off));
    CHECK(should_verify(r0, r0_same, Mode::Force));
    CHECK(should_verify(r_miss, r_miss, Mode::Force));
    CHECK(!should_verify(r_miss, r1, Mode::OnPreempt));
    CHECK(evicted_delta_ms(r0, r1) == 15);
    CHECK(evicted_delta_ms(r0, r0_same) == 0);

    // Repair flow: slot 1 corrupted once and fixed on first recopy; slot 2 stays broken; slot 0 and 3 clean.
    struct Item { int slot; bool ok; bool fixable; int recopies = 0; };
    std::vector<Item> items = {
        {0, true,  true,  0},
        {1, false, true,  0},
        {2, false, false, 0},
        {3, true,  true,  0},
    };
    const RepairStats st = verify_and_repair(
        items.begin(), items.end(),
        [](const Item& it, std::string& err) -> bool {
            if (!it.ok) err = "mismatch";
            return it.ok;
        },
        [](Item& it, std::string& err) -> bool {
            ++it.recopies;
            if (it.fixable) { it.ok = true; return true; }
            err = "still damaged";
            return true;
        },
        /*max_retries=*/2);

    CHECK(st.checked == 4);
    CHECK(st.corrupted == 2);
    CHECK(st.repaired == 1);
    CHECK(st.failed == 1);
    CHECK(items[0].recopies == 0);
    CHECK(items[1].recopies == 1 && items[1].ok);
    CHECK(items[2].recopies == 2 && !items[2].ok);
    CHECK(items[3].recopies == 0);

    if (fails == 0) std::printf("hip_preempt_verify_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
