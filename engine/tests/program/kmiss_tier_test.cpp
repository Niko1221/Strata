// STRATA_ADAPT_KMISS=k,W (MOD_PLAN item 14, ported from the old line): include/strata/program/kmiss_tier.hpp.  No GPU.
//   1. the switch parses k,W with 1 <= k <= W <= 8 and is off otherwise
//   2. a missing expert becomes a candidate only after k misses in the last W rounds, never before
//   3. victims are the resident experts NOT routed this round, the one routed longest ago first
//   4. a miss that ages out of the W-round window stops counting
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "strata/program/kmiss_tier.hpp"

using strata::program::KMissTier;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv(k); else setenv(k, v, 1);
#endif
}

int main() {
    // 1. parsing
    set_env("STRATA_ADAPT_KMISS", nullptr);
    CHECK(!KMissTier::from_env().on());
    set_env("STRATA_ADAPT_KMISS", "2,4");
    {
        const KMissTier t = KMissTier::from_env();
        CHECK(t.on() && t.k() == 2 && t.w() == 4);
    }
    for (const char* bad : {"0,4", "3,2", "2,9", "x", "2"}) {
        set_env("STRATA_ADAPT_KMISS", bad);
        CHECK(!KMissTier::from_env().on());
    }
    set_env("STRATA_ADAPT_KMISS", "2,4,6x");   // sscanf stops after two fields
    CHECK(KMissTier::from_env().on());
    set_env("STRATA_ADAPT_KMISS", "2,4");
    KMissTier t = KMissTier::from_env();

    // one layer, six experts; 0,1,2 resident (slots 0,1,2), 3,4,5 not (-1)
    const int64_t NE = 6;
    std::vector<int32_t> res = {0, 1, 2, -1, -1, -1};
    std::vector<float> usage(NE, 0.0f);
    auto allow_all = [](int32_t) { return true; };
    std::vector<std::pair<float, int32_t>> cand, vict;
    auto round_with = [&](const std::vector<int>& routed) {
        for (int e : routed) usage[(size_t) e] += 1.0f;   // the routing of the round, counted
        t.observe(usage, res.data());                      // the tier sees the grown counts (as adapt() does)
        t.select(0, NE, usage.data(), res.data(), allow_all, cand, vict);
        for (float& v : usage) v *= 0.7f;
        t.end_round(usage);
    };
    // round 1: expert 3 misses once, expert 0 is routed (hit)
    round_with({0, 3});
    CHECK(cand.empty());   // one miss < k = 2
    // round 2: expert 3 misses again, expert 4 once, expert 1 routed
    round_with({1, 3, 4});
    CHECK(cand.size() == 1 && cand[0].second == 3);
    // victims: the resident experts not routed this round (0 and 2), 2 was never routed so it is the oldest
    CHECK(vict.size() == 2);
    CHECK(vict.size() == 2 && vict[0].second == 2 && vict[1].second == 0);
    // round 3: nobody misses: expert 3 still has 2 misses in the window (bits 1, 2), still a candidate
    round_with({0});
    CHECK(cand.size() == 1 && cand[0].second == 3);
    // 4. rounds 4-6 without misses: expert 3's misses (rounds 1 and 2) leave the 4-round window by round 6
    round_with({0});
    round_with({0});
    round_with({0});
    CHECK(cand.empty());
    // the allowed() filter drops a candidate
    round_with({3});
    round_with({3});
    usage[3] += 1.0f;
    t.observe(usage, res.data());
    t.select(0, NE, usage.data(), res.data(), [](int32_t e) { return e != 3; }, cand, vict);
    CHECK(cand.empty());

    set_env("STRATA_ADAPT_KMISS", nullptr);
    if (failed) { std::fprintf(stderr, "kmiss_tier_test: %d failed\n", failed); return 1; }
    std::printf("kmiss_tier_test: ok\n");
    return 0;
}
