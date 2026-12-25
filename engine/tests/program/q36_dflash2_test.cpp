#include "strata/qwen35/dflash2.hpp"
#include <cstdio>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "failed: %s\n", #c); return 1; } } while (0)

int main() {
    using namespace strata::qwen35;
    const int32_t picks[] = {7, 8, 248046, 10};
    CHECK(accepted_prefix(picks, {}, true) == 0);
    CHECK(accepted_prefix(picks, {9, 8}, true) == 0);
    CHECK(accepted_prefix(picks, {7, 9, 248046}, true) == 1);
    CHECK(accepted_prefix(picks, {7, 8, 248046, 10}, true) == 2);
    CHECK(accepted_prefix(picks + 2, {248046}, true) == 0);
    CHECK(accepted_prefix(picks, {7, 8, 248046, 10}, false) == 4);
    DflashOptions o;
    CHECK(o.validate(2, 4, true, true, 1).empty() && o.drafts == 0);
    o.mode = "dflash2";
    CHECK(!o.validate(0, 1, false, false, -1).empty());
    o.pack = "q36.pack";
    CHECK(!o.validate(1, 1, false, false, -1).empty());
    CHECK(!o.validate(0, 1, true, false, -1).empty());
    CHECK(!o.validate(0, 2, false, false, -1).empty());
    CHECK(!o.validate(0, 1, false, true, -1).empty());
    CHECK(!o.validate(0, 1, false, false, 0).empty());
    CHECK(o.validate(0, 1, false, false, -1).empty() && o.drafts == 7);
    for (auto v : {"1", "9", "0", "2.5", "7x", ""}) {
        o.spec = v;
        CHECK(!o.validate(0, 1, false, false, -1).empty());
    }
    o.spec = "6";
    for (auto v : {"nan", "inf", "-1", "1.1", "0.2x", ""}) {
        o.confidence = v;
        CHECK(!o.validate(0, 1, false, false, -1).empty());
    }
    o.confidence = "0.25";
    CHECK(o.validate(0, 1, false, false, -1).empty());
    CHECK(o.limit(100, 100, 32) == 5);
    CHECK(o.limit(100, 100, 1) == 0);
    CHECK(o.limit(100, 100, 3) == 2);
    CHECK(o.limit(100, 2, 8) == 1);
    CHECK(o.limit(2, 32, 8) == 1);
    CHECK(o.limit(1, 32, 8) == 0);
    CHECK(o.limit(0, 1, 8) == 0);
    const float p[] = {0.5f, 0.5f, 0.5f, 1.f, 1.f};
    CHECK(o.prefix(p, 5) == 2 && o.prefix(p, 1) == 1);
    o.threshold = 0;
    CHECK(o.prefix(p, 5) == 5);
    const std::vector<int> taps{1, 6, 11, 16, 22, 27, 32, 37};
    CHECK(df2_compatible(2048, 40, 248320, 2048, 248320, 248077, taps));
    CHECK(!df2_compatible(2048, 40, 248320, 2048, 248320, 248077, {19, 23, 27, 31, 35}));
    CHECK(!df2_compatible(2048, 40, 248320, 2048, 248319, 248077, taps));
    CHECK(!df2_compatible(2048, 40, 248320, 2560, 248320, 248077, taps));
    CHECK(!df2_compatible(2048, 40, 248320, 2048, 248320, 248078, taps));
    std::puts("q36_dflash2_test passed");
}
