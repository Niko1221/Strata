// src/core/defer_rank_test.cpp - pancake STRATA_VERIFY_DEFER_CPU's heavy / late rule (core/defer_rank.hpp), CPU only, no model.
// Worked cases, the parsers, and random windows (with tied weights) against the rule's promises:
//   - an entry at or above the weight threshold is always heavy;
//   - with the rank guard N, exactly the N largest weights of a token are heavy (ties: the lower index first), at least, plus the entries above the threshold;
//   - the rule is a function of the token's own k entries only (another token's weights never change it);
//   - the fold decision needs a heavy job, a light job and at most n light jobs.
#include "strata/core/defer_rank.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::core;

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; }      \
    } while (0)

int main() {
    // parsers
    CHECK(defer_top_parse(nullptr) == 0 && defer_top_parse("") == 0 && defer_top_parse("0") == 0 && defer_top_parse("2") == 2);
    CHECK(defer_top_parse("63") == 63 && defer_top_parse("64") == 0 && defer_top_parse("-1") == 0 && defer_top_parse("x") == 0 &&
          defer_top_parse("2x") == 0);
    CHECK(defer_fold_parse(nullptr) == 0 && defer_fold_parse("1") == 1 && defer_fold_parse("2") == 2 && defer_fold_parse("0") == 0 &&
          defer_fold_parse("abc") == 0);
    bool given = false, ok = false;
    CHECK(defer_below_parse(nullptr, &given, &ok) == kDeferBelowDefault && !given && ok);
    CHECK(defer_below_parse("", &given, &ok) == kDeferBelowDefault && !given && ok);
    CHECK(defer_below_parse("0.25", &given, &ok) == 0.25f && given && ok);
    CHECK(defer_below_parse("1", &given, &ok) == 1.0f && given && ok);
    CHECK(defer_below_parse("0", &given, &ok) == kDeferBelowDefault && given && !ok);
    CHECK(defer_below_parse("-0.5", &given, &ok) == kDeferBelowDefault && given && !ok);
    CHECK(defer_below_parse("nan", &given, &ok) == kDeferBelowDefault && given && !ok);
    CHECK(defer_below_parse("0.1x", &given, &ok) == kDeferBelowDefault && given && !ok);

    // a worked token (k = 10): weights 0.30 0.22 0.15 0.10 0.08 0.05 0.04 0.03 0.02 0.01; threshold 0.1
    const float w[10] = {0.30f, 0.22f, 0.15f, 0.10f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f, 0.01f};
    for (int i = 0; i < 10; ++i) CHECK(defer_heavy_entry(w, i, 10, 0.1f, 0) == (w[i] >= 0.1f));   // 0.10 itself is heavy (>=)
    for (int i = 0; i < 10; ++i) CHECK(defer_heavy_entry(w, i, 10, 0.1f, 2) == (i < 4));          // top 2 are already heavy; 4 above the bar
    for (int i = 0; i < 10; ++i) CHECK(defer_heavy_entry(w, i, 10, 0.5f, 2) == (i < 2));          // the bar nobody reaches: just the top 2
    for (int i = 0; i < 10; ++i) CHECK(defer_heavy_entry(w, i, 10, 1.0f, 0) == false);            // BELOW 1 and no guard: all late
    // ties: equal weights, the lower index ranks first
    const float tie[4] = {0.05f, 0.05f, 0.05f, 0.05f};
    CHECK(defer_heavy_entry(tie, 0, 4, 0.1f, 2) && defer_heavy_entry(tie, 1, 4, 0.1f, 2));
    CHECK(!defer_heavy_entry(tie, 2, 4, 0.1f, 2) && !defer_heavy_entry(tie, 3, 4, 0.1f, 2));

    // fold decision
    CHECK(defer_fold_light(2, 1, 1) && defer_fold_light(2, 2, 2) && !defer_fold_light(2, 3, 2));
    CHECK(!defer_fold_light(0, 1, 1) && !defer_fold_light(2, 0, 1) && !defer_fold_light(2, 1, 0));

    // random windows with ties (weights on a coarse grid): the promises
    std::mt19937 rng(28);
    for (int round = 0; round < 2000; ++round) {
        const int k = 10, tokens = 1 + (int) (rng() % 8), top = (int) (rng() % 5);
        const float bar = 0.05f + 0.05f * (float) (rng() % 4);
        std::vector<float> ww((size_t) tokens * k);
        for (float& v : ww) v = 0.02f * (float) (rng() % 12);   // ties are common
        for (int t = 0; t < tokens; ++t) {
            int heavy_n = 0, above = 0;
            for (int j = 0; j < k; ++j) {
                const int64_t i = (int64_t) t * k + j;
                const bool h = defer_heavy_entry(ww.data(), i, k, bar, top);
                heavy_n += h ? 1 : 0;
                above += ww[(size_t) i] >= bar ? 1 : 0;
                if (ww[(size_t) i] >= bar) CHECK(h);
            }
            // heavy = the entries above the bar plus (when a guard is set) enough of the rest to make the top `top`
            CHECK(heavy_n >= above);
            if (top > 0) CHECK(heavy_n >= top);
            if (top == 0) CHECK(heavy_n == above);
            CHECK(heavy_n <= (above > top ? above : top) + (top > 0 ? 0 : 0));
            // the token's own entries only: the same token alone gives the same verdicts
            for (int j = 0; j < k; ++j)
                CHECK(defer_heavy_entry(ww.data(), (int64_t) t * k + j, k, bar, top) ==
                      defer_heavy_entry(&ww[(size_t) t * k], j, k, bar, top));
        }
    }
    if (g_fail != 0) { std::printf("defer_rank_test: %d check(s) FAILED\n", g_fail); return 1; }
    std::printf("defer_rank_test: PASS\n");
    return 0;
}
