// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/r9700_switch_test.cpp - the STRATA_R9700_Q4 resolution (no GPU needed):
//   main `strata` engine (strata/core/r9700_q4.hpp): unset -> EXACT on a validated R9700, =0 -> off, =1 -> fast,
//   =1 + STRATA_R9700_Q4_EXACT=1 -> exact, EXACT alone -> exact, and every card that is not an R9700 is refused;
//   strata-q4-lite (src/q4lite/q4_r9700_env.hpp): unset -> off.
#include "strata/core/r9700_q4.hpp"
#include "q4_r9700_env.hpp"

#include <cstdint>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

namespace sc = strata::core;
namespace ql = strata::q4lite::r9700;

static constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;

// the effective mode the engine runs: the request, if the card passes the guard
static int effective(const char* q, const char* ex, const char* arch, int integrated, uint64_t mem, int cus) {
    const sc::R9700Request r = sc::r9700_q4_resolve(q, ex);
    return sc::r9700_card_props_ok(arch, integrated, mem, cus) ? r.mode : 0;
}

int main() {
    // --- the request (main engine)
    {
        const sc::R9700Request r = sc::r9700_q4_resolve(nullptr, nullptr);
        CHECK(r.mode == 2 && !r.explicit_req);                        // unset: fast by default on validated R9700, not a user request
        const sc::R9700Request e = sc::r9700_q4_resolve("", "");
        CHECK(e.mode == 2 && !e.explicit_req);                        // empty = unset
    }
    CHECK(sc::r9700_q4_resolve("0", nullptr).mode == 0);              // =0: off
    CHECK(sc::r9700_q4_resolve("0", nullptr).explicit_req);
    CHECK(sc::r9700_q4_resolve("0", "1").mode == 0);                  // =0 wins over EXACT=1: the off switch
    CHECK(sc::r9700_q4_resolve("false", nullptr).mode == 0);
    CHECK(sc::r9700_q4_resolve("1", nullptr).mode == 2);              // =1: fast
    CHECK(sc::r9700_q4_resolve("1", nullptr).explicit_req);
    CHECK(sc::r9700_q4_resolve("1", "0").mode == 2);
    CHECK(sc::r9700_q4_resolve("1", "1").mode == 1);                  // =1 + EXACT=1: exact
    CHECK(sc::r9700_q4_resolve(nullptr, "1").mode == 1);              // EXACT alone: exact
    CHECK(sc::r9700_q4_resolve(nullptr, "1").explicit_req);
    CHECK(sc::r9700_q4_resolve(nullptr, "0").mode == 0);              // EXACT=0 with the switch unset: off

    // --- the card guard
    CHECK(sc::r9700_card_props_ok("gfx1201", 0, 32 * GiB - 512ull * 1024 * 1024, 64));   // R9700, Linux (64 CUs, ~31.9 GiB)
    CHECK(sc::r9700_card_props_ok("gfx1201:sramecc-:xnack-", 0, 32 * GiB, 32));          // R9700, Windows (32 WGPs)
    CHECK(!sc::r9700_card_props_ok("gfx1201", 0, 16 * GiB, 64));      // RX 9070 XT: 16 GB
    CHECK(!sc::r9700_card_props_ok("gfx1201", 0, 16 * GiB, 56));      // RX 9070: 56 CUs, 16 GB
    CHECK(!sc::r9700_card_props_ok("gfx1151", 1, 96 * GiB, 40));      // Strix Halo: arch + integrated
    CHECK(!sc::r9700_card_props_ok("gfx1201", 1, 32 * GiB, 64));      // an integrated gfx1201 would fail too
    CHECK(!sc::r9700_card_props_ok("gfx1031", 0, 12 * GiB, 20));      // RX 6700 XT
    CHECK(!sc::r9700_card_props_ok("gfx1100", 0, 20 * GiB, 84));      // RX 7900 XT
    CHECK(!sc::r9700_card_props_ok("gfx12010", 0, 32 * GiB, 64));     // not gfx1201
    CHECK(!sc::r9700_card_props_ok(nullptr, 0, 32 * GiB, 64));

    // --- what runs (main engine)
    CHECK(effective(nullptr, nullptr, "gfx1201", 0, 32 * GiB, 64) == 2);   // unset + R9700 + strata: fast default
    CHECK(effective("0", nullptr, "gfx1201", 0, 32 * GiB, 64) == 0);       // =0: stock
    CHECK(effective("1", nullptr, "gfx1201", 0, 32 * GiB, 64) == 2);       // =1: fast
    CHECK(effective("1", "1", "gfx1201", 0, 32 * GiB, 64) == 1);
    CHECK(effective(nullptr, nullptr, "gfx1201", 0, 16 * GiB, 64) == 0);   // unset on an RX 9070 XT: stock
    CHECK(effective(nullptr, nullptr, "gfx1031", 0, 12 * GiB, 20) == 0);   // unset on a 6700 XT: stock
    CHECK(effective("1", nullptr, "gfx1151", 1, 96 * GiB, 40) == 0);       // =1 on Strix Halo: refused
    CHECK(effective("1", "1", "gfx1100", 0, 20 * GiB, 84) == 0);           // =1 EXACT=1 on a 7900 XT: refused

    // --- strata-q4-lite: no default (unset stays off)
    CHECK(ql::resolve_mode(nullptr, nullptr) == -1);
    CHECK(ql::resolve_mode("", "") == -1);
    CHECK(ql::resolve_mode("0", nullptr) == -1);
    CHECK(ql::resolve_mode("1", nullptr) == 2);
    CHECK(ql::resolve_mode("1", "1") == 1);
    CHECK(ql::resolve_mode(nullptr, "1") == 1);

    if (fails == 0) std::printf("r9700_switch_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
