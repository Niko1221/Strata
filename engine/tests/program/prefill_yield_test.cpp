// tests/program/prefill_yield_test.cpp - the rules of STRATA_PREFILL_YIELD_TOKENS (src/program/prefill_yield.hpp).
// Plain asserts-style checks; builds with MSVC and GCC, no other dependency.
#include "../../src/program/prefill_yield.hpp"

#include <cstdio>
#include <vector>

namespace py = strata::program::prefill_yield;

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

static py::ReadState st(int64_t tokens, bool writers, int64_t grid, bool exact = false) {
    py::ReadState s;
    s.tokens = tokens;
    s.writers = writers;
    s.grid = grid;
    s.exact = exact;
    return s;
}

int main() {
    // the setting: the CLI wins when given, else the env, else off; junk and negatives are off
    CHECK(py::tokens_setting(-1, nullptr) == 0);
    CHECK(py::tokens_setting(-1, "") == 0);
    CHECK(py::tokens_setting(-1, "512") == 512);
    CHECK(py::tokens_setting(-1, "-3") == 0);
    CHECK(py::tokens_setting(-1, "abc") == 0);
    CHECK(py::tokens_setting(0, "512") == 0);     // --prefill-yield-tokens 0 turns an env setting off
    CHECK(py::tokens_setting(256, "512") == 256);
    CHECK(py::tokens_setting(-1, nullptr, nullptr) == 0);
    CHECK(py::tokens_setting(-1, nullptr, "0") == 0);
    CHECK(py::tokens_setting(-1, nullptr, "1") == 512);   // STRATA_Q4_ARCH=1 defaults to 512
    CHECK(py::tokens_setting(-1, "0", "1") == 0);         // explicit STRATA_PREFILL_YIELD_TOKENS=0 overrides STRATA_Q4_ARCH=1
    CHECK(py::tokens_setting(0, nullptr, "1") == 0);      // explicit CLI 0 overrides STRATA_Q4_ARCH=1
#ifdef STRATA_Q4_LITE
    CHECK(py::default_on_for(true, false));                           // #12598: all-resident & no lent slots -> E7 auto-ON
    CHECK(!py::default_on_for(false, false));                         // #12598: spilling experts -> auto-OFF (avoid ~20x PCIe re-stream)
    CHECK(!py::default_on_for(true, true));                           // #12598: lent expert slots -> auto-OFF (avoid CPU decode stall)
    CHECK(!py::default_on_for(false, true));                          // #12598: spilling + lent -> auto-OFF
    CHECK(py::tokens_setting(-1, nullptr, nullptr, py::default_on_for(true, false)) == 512);
    CHECK(py::tokens_setting(-1, nullptr, nullptr, py::default_on_for(false, true)) == 0);
    CHECK(py::tokens_setting(512, nullptr, nullptr, py::default_on_for(false, true)) == 512);   // explicit CLI still overrides
    CHECK(py::tokens_setting(-1, "512", nullptr, py::default_on_for(false, true)) == 512);      // explicit env still overrides
    CHECK(py::tokens_setting(-1, nullptr, nullptr, true) == 512);   // E7 default-ON mixed prefill+decode slice
    CHECK(py::tokens_setting(-1, "0", nullptr, true) == 0);         // explicit env=0 opts out
    CHECK(py::tokens_setting(0, nullptr, nullptr, true) == 0);      // explicit CLI=0 opts out
    CHECK(py::tokens_setting(256, nullptr, nullptr, true) == 256);  // explicit CLI overrides
#endif
    CHECK(!py::exact_setting(nullptr));
    CHECK(!py::exact_setting("0"));
    CHECK(py::exact_setting("1"));

    // off: unset / 0, no writer, a picture, another concurrent read -> the usual path (0)
    CHECK(py::sub_piece(st(0, true, 2048)) == 0);
    CHECK(py::sub_piece(st(-5, true, 2048)) == 0);
    CHECK(py::sub_piece(st(512, false, 2048)) == 0);   // no writer beside the read: exactly as today
    {
        py::ReadState s = st(512, true, 2048);
        s.text_only = false;
        CHECK(py::sub_piece(s) == 0);
        s = st(512, true, 2048);
        s.other_concurrent = true;
        CHECK(py::sub_piece(s) == 0);
    }
    // whole grid chunks: rounded down, the same chunks as one run (both forms)
    CHECK(py::sub_piece(st(512, true, 512)) == 512);
    CHECK(py::sub_piece(st(1000, true, 512)) == 512);
    CHECK(py::sub_piece(st(4096, true, 2048)) == 4096);
    CHECK(py::sub_piece(st(5000, true, 2048, true)) == 4096);
    CHECK(py::sub_piece(st(512, true, 512, true)) == 512);
    // below one grid chunk: exact keeps the chunk, fast takes the largest divisor <= N
    CHECK(py::sub_piece(st(512, true, 2048, true)) == 2048);
    CHECK(py::sub_piece(st(512, true, 2048)) == 512);
    CHECK(py::sub_piece(st(600, true, 2048)) == 512);
    CHECK(py::sub_piece(st(100, true, 2048)) == 64);
    CHECK(py::sub_piece(st(1000, true, 3072)) == 768);
    CHECK(py::sub_piece(st(7, true, 4096)) == 4);
    CHECK(py::sub_piece(st(1, true, 4096)) == 1);
    CHECK(py::sub_piece(st(512, true, 0)) == 512);   // grid 0 is taken as 1
    // the exact form stays off where the windows between pieces would see lent experts; the fast form does not
    {
        py::ReadState s = st(512, true, 512, true);
        s.lends_experts = true;
        CHECK(py::sub_piece(s) == 0);
        s.exact = false;
        CHECK(py::sub_piece(s) == 512);
    }
    // every piece of every setting tiles the grid: each grid boundary is a piece boundary
    for (int64_t g : {256, 512, 1024, 2048, 3072, 4096})
        for (int64_t n : {1, 16, 100, 333, 512, 600, 2048, 5000})
            for (bool ex : {false, true}) {
                const int64_t p = py::sub_piece(st(n, true, g, ex));
                CHECK(p > 0);
                CHECK(p % g == 0 || g % p == 0);
                if (n >= g) CHECK(p % g == 0 && p <= n);
                if (ex) CHECK(p % g == 0);
                if (!ex && n < g) CHECK(p <= n);
            }

    CHECK(py::grid_divisor_at_most(2048, 5000) == 2048);
    CHECK(py::grid_divisor_at_most(2048, 1000) == 512);
    CHECK(py::grid_divisor_at_most(2047, 1000) == 89);   // 2047 = 23 * 89
    CHECK(py::grid_divisor_at_most(97, 50) == 1);        // a prime
    CHECK(py::grid_divisor_at_most(0, 0) == 1);

    CHECK(py::on_grid(0, 0, 512));
    CHECK(py::on_grid(100, 612, 512));
    CHECK(!py::on_grid(100, 600, 512));
    CHECK(!py::on_grid(100, 50, 512));
    CHECK(py::piece_end(0, 45000, 512) == 512);
    CHECK(py::piece_end(44800, 45000, 512) == 45000);

    // a 45K read in 512-token pieces from 0: 88 pieces, 87 decode rounds between them
    {
        int pieces = 0, rounds = 0;
        for (int64_t q = 0, b0 = 45000; q < b0;) {
            q = py::piece_end(q, b0, 512);
            ++pieces;
            if (q < b0) ++rounds;
        }
        CHECK(pieces == 88);
        CHECK(rounds == 87);
    }

    // the pipelined round: 3 groups, groups 0 and 2 active; each starts once, then the round is over
    {
        py::PipedRound r(3);
        std::vector<bool> active = {true, false, true}, inflight = {false, false, false};
        auto act = [&](int g) { return (bool) active[(size_t) g]; };
        auto fly = [&](int g) { return (bool) inflight[(size_t) g]; };
        r.start(act);
        CHECK(r.owes_any());
        CHECK(!r.owe[1]);
        inflight[0] = true;   // the first pump starts group 0
        CHECK(!r.after_pump(fly, act, true));
        inflight[0] = false;  // group 0 finished; group 2 not started yet
        CHECK(!r.after_pump(fly, act, false));
        inflight[2] = true;   // group 2 starts
        CHECK(r.after_pump(fly, act, true));
        CHECK(!r.stuck);
        CHECK(!r.owes_any());
    }
    // a group that goes idle (its slots finished) owes nothing
    {
        py::PipedRound r(2);
        std::vector<bool> active = {true, true}, inflight = {false, false};
        auto act = [&](int g) { return (bool) active[(size_t) g]; };
        auto fly = [&](int g) { return (bool) inflight[(size_t) g]; };
        r.start(act);
        inflight[0] = true;
        CHECK(!r.after_pump(fly, act, true));
        active[1] = false;
        CHECK(r.after_pump(fly, act, true));
        CHECK(!r.stuck);
    }
    // no group active: the round is over at once (no extra window)
    {
        py::PipedRound r(2);
        auto act = [](int) { return false; };
        auto fly = [](int) { return false; };
        r.start(act);
        CHECK(!r.owes_any());
        CHECK(r.after_pump(fly, act, false));
    }
    // a group that cannot start: the guard ends the round after kIdleLimit idle pumps
    {
        py::PipedRound r(1);
        auto act = [](int) { return true; };
        auto fly = [](int) { return false; };
        r.start(act);
        int pumps = 0;
        while (!r.after_pump(fly, act, false)) ++pumps;
        CHECK(r.stuck);
        CHECK(pumps == py::PipedRound::kIdleLimit - 1);
    }

    // strata-q4-lite: a pass never holds more than the chunk; off / no writer / exact keep the chunk
    CHECK(py::q4_pass_tokens(2048, 0, false, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, false, false) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, true, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, false, true) == 512);
    CHECK(py::q4_pass_tokens(2048, 4096, false, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 600, false, true) == 512);
    CHECK(py::q4_pass_tokens(0, 512, false, true) == 1);

    if (fails == 0) std::printf("prefill_yield_test: ok\n");
    return fails == 0 ? 0 : 1;
}
