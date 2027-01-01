// src/program/chats_rule_test.cpp - program/chats_rule.hpp without a GPU: limits, the choice at made-up step costs, and a simulated run.
#include "strata/program/chats_rule.hpp"

#include <random>
#include <set>

using namespace strata::program::chats;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAILED: %s\n", what); }
}

static bool always(const int*) { return true; }

// tokens per ms of a made-up card: four chats, text whose drafts stand with probability `p` (a little noise), a step of S rows takes base + slope * S
static double run(int mode, int chats, int width, double base, double slope, double chain, double p, bool fixed_one, double& rows_step, size_t& patterns) {
    Rule rule(mode, width);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::set<std::vector<int>> graphs;
    std::vector<std::array<float, kDeep>> pr((size_t) chats);
    double ms_all = 0.0, tok = 0.0, rows_all = 0.0;
    const int steps = 4000, cap = std::min(32, chats * width);
    std::vector<int> have((size_t) chats, 0);
    for (int s = 0; s < steps; ++s) {
        std::vector<Chat> c((size_t) chats);
        for (int i = 0; i < chats; ++i) { c[(size_t) i].slot = i; c[(size_t) i].n_mtp = have[(size_t) i]; c[(size_t) i].p = pr[(size_t) i].data(); }
        Choice ch;
        if (fixed_one) { for (int i = 0; i < chats; ++i) ch.extra[(size_t) i] = ch.real[(size_t) i] = std::min(1, have[(size_t) i]); ch.rows = 0; for (int i = 0; i < chats; ++i) ch.rows += 1 + ch.extra[(size_t) i]; }
        else ch = rule.choose(c.data(), chats, cap, [&](const int* e) { return graphs.count(std::vector<int>(e, e + chats)) > 0; });
        check(ch.rows <= cap && ch.rows >= chats, "rows within the cap");
        const bool fresh = graphs.insert(std::vector<int>(ch.extra.begin(), ch.extra.begin() + chats)).second;
        const double ms = base + slope * ch.rows;
        ms_all += ms + (fresh ? 20.0 : 0.0);
        rows_all += ch.rows;
        if (!fresh) rule.cost.observe(ch.rows, ms);
        for (int i = 0; i < chats; ++i) {
            int held = 0;
            while (held < ch.real[(size_t) i] && u(rng) < pr[(size_t) i][(size_t) held]) ++held;
            tok += 1 + held;
            rule.rate.observe(pr[(size_t) i].data(), ch.real[(size_t) i], held, false);
        }
        int done = 0;
        const int most = fixed_one ? 1 : width - 1;
        for (;;) {   // the chain
            for (int i = 0; i < chats; ++i) pr[(size_t) i][(size_t) done] = (float) std::min(0.999, std::max(0.02, p + 0.45 * (u(rng) - 0.5)));
            ++done;
            for (int i = 0; i < chats; ++i) have[(size_t) i] = c[(size_t) i].n_mtp = done;
            if (done >= most || (!fixed_one && !rule.more(c.data(), chats, done, cap))) break;
        }
        ms_all += 0.35 + chain * done;
        rule.observe_rest(0.35 + chain * done);
        rule.observe_chain(done, chain * done);
    }
    rows_step = rows_all / steps;
    patterns = graphs.size();
    return tok / ms_all * 1000.0;
}

int main() {
    {   // costs: measured, between, beyond
        StepCost c;
        check(c.ms(8) > c.ms(4), "the guess grows with the rows");
        c.observe(4, 4.0);
        check(c.ms(4) == 4.0 && c.ms(8) > 4.0, "scaled from one size");
        c.observe(8, 5.0);
        check(std::abs(c.ms(6) - 4.5) < 1e-9, "between two sizes");
        c.observe(8, 500.0);
        check(c.ms(8) < 8.0, "a stall does not price a size out");
    }
    {   // no drafts, no room, nothing left to write
        Rule r(2, 4);
        const float p[3] = {0.9f, 0.9f, 0.9f};
        Chat c[2];
        c[0].slot = 0; c[1].slot = 1;
        Choice x = r.choose(c, 2, 16, always);
        check(x.rows >= 2, "every chat has its token");
        c[0].n_mtp = c[1].n_mtp = 3; c[0].p = c[1].p = p;
        c[0].limit = 1;
        x = r.choose(c, 2, 16, always);
        check(x.extra[0] <= 1, "the context's room holds");
        x = r.choose(c, 2, 2, always);
        check(x.rows == 2 && x.extra[0] == 0 && x.extra[1] == 0, "a cap of the chats alone");
    }
    {   // a hopeless chat sends less than a sure one when rows cost much
        Rule r(2, 4);
        for (int s = 1; s <= 16; ++s) for (int k = 0; k < 30; ++k) r.cost.observe(s, 3.0 + 0.35 * s);
        const float good[3] = {0.98f, 0.97f, 0.96f}, bad[3] = {0.1f, 0.1f, 0.1f};
        Chat c[2];
        c[0].slot = 0; c[0].n_mtp = 3; c[0].p = good;
        c[1].slot = 1; c[1].n_mtp = 3; c[1].p = bad;
        const Choice x = r.choose(c, 2, 16, always);
        check(x.extra[0] == 3 && x.extra[1] == 0, "rows go where they pay");
        check(!r.more(c + 1, 1, 1, 16) , "a hopeless chain ends");
    }
    {   // a long sure match beats the draft layer
        Rule r(2, 4);
        const float p[3] = {0.5f, 0.4f, 0.4f};
        Chat c[1];
        c[0].n_mtp = 3; c[0].p = p; c[0].n_look = 7; c[0].q_look = 0.97;
        const Choice x = r.choose(c, 1, 32, always);
        check(x.look[0] && x.extra[0] == 7, "the lookup's drafts");
    }
    for (double p : {0.55, 0.75, 0.9})
        for (int chats : {2, 4, 8}) {
            double rows[4];
            size_t pat[4];
            const double one = run(1, chats, 4, 3.0, 0.15, 0.25, p, true, rows[0], pat[0]);
            const double a = run(1, chats, 4, 3.0, 0.15, 0.25, p, false, rows[1], pat[1]), b = run(2, chats, 4, 3.0, 0.15, 0.25, p, false, rows[2], pat[2]);
            const double steep = run(2, chats, 4, 2.5, 0.35, 0.25, p, false, rows[3], pat[3]), steep1 = run(1, chats, 4, 2.5, 0.35, 0.25, p, true, rows[0], pat[0]);
            std::printf("drafts stand %.2f, %d chats: one draft each %.0f tokens/s; mode 1 %.0f (%.1f rows, %zu graphs); mode 2 %.0f (%.1f rows, %zu graphs); dear rows: %.0f -> %.0f (%.1f rows, %zu graphs)\n",
                        p, chats, one, a, rows[1], pat[1], b, rows[2], pat[2], steep1, steep, rows[3], pat[3]);
            check(a > 0.97 * one && b > 0.97 * one, "not slower than one draft each");
            check(pat[2] <= 64, "few graphs");
        }
    std::printf(fails == 0 ? "chats_rule_test: all checks passed\n" : "chats_rule_test: %d checks FAILED\n", fails);
    return fails != 0;
}
