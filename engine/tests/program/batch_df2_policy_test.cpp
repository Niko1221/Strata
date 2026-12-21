// batch_df2_policy.hpp: opt-in DFlash2 bucketing, rounded-nearest uniform window width, and adaptive confidence.
#include "strata/program/batch_df2_policy.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace strata::program::batch_df2_policy;

static int g_checks = 0;
static int g_fails = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

int main() {
    // env_flag_on: default OFF for unset, empty, and leading '0'.
    check(!env_flag_on(nullptr), "env_flag_on(nullptr) == false");
    check(!env_flag_on(""), "env_flag_on(\"\") == false");
    check(!env_flag_on("0"), "env_flag_on(\"0\") == false");
    check(!env_flag_on("01"), "env_flag_on(\"01\") == false");
    check(env_flag_on("1"), "env_flag_on(\"1\") == true");
    check(env_flag_on("yes"), "env_flag_on(\"yes\") == true");

    // resolve_adaptive_df2_conf: disabled, non-finite, zero/negative unchanged.
    check(std::fabs(resolve_adaptive_df2_conf(0.35, 1, false) - 0.35) < 1e-9, "adapt off nact=1");
    check(std::fabs(resolve_adaptive_df2_conf(0.35, 8, false) - 0.35) < 1e-9, "adapt off nact=8");
    check(resolve_adaptive_df2_conf(0.0, 8, true) == 0.0, "adapt base=0 unchanged");
    check(resolve_adaptive_df2_conf(-0.1, 1, true) == -0.1, "adapt negative base unchanged");
    check(std::isnan(resolve_adaptive_df2_conf(std::numeric_limits<double>::quiet_NaN(), 8, true)), "adapt NaN");
    check(std::isinf(resolve_adaptive_df2_conf(std::numeric_limits<double>::infinity(), 8, true)), "adapt Inf");

    // Softened curve: 0.25 (nact<=2) / base (3..6) / 0.37 (nact>=7), respecting tighter/looser explicit base.
    check(std::fabs(resolve_adaptive_df2_conf(0.35, 1, true) - 0.25) < 1e-9, "adapt 0.35 nact=1 -> 0.25");
    check(std::fabs(resolve_adaptive_df2_conf(0.35, 2, true) - 0.25) < 1e-9, "adapt 0.35 nact=2 -> 0.25");
    for (int n = 3; n <= 6; ++n) {
        check(std::fabs(resolve_adaptive_df2_conf(0.35, n, true) - 0.35) < 1e-9, "adapt 0.35 nact=3..6 -> 0.35");
    }
    for (int n = 7; n <= 12; ++n) {
        check(std::fabs(resolve_adaptive_df2_conf(0.35, n, true) - 0.37) < 1e-9, "adapt 0.35 nact=7..12 -> 0.37");
    }
    check(std::fabs(resolve_adaptive_df2_conf(0.20, 1, true) - 0.20) < 1e-9, "adapt preserves lower base at nact=1");
    check(std::fabs(resolve_adaptive_df2_conf(0.20, 8, true) - 0.37) < 1e-9, "adapt raises low base to 0.37 at nact=8");
    check(std::fabs(resolve_adaptive_df2_conf(0.50, 1, true) - 0.25) < 1e-9, "adapt lowers high base to 0.25 at nact=1");
    check(std::fabs(resolve_adaptive_df2_conf(0.50, 8, true) - 0.50) < 1e-9, "adapt preserves higher base at nact=8");

    // bucket_df2_extra: downward-only, idempotent, monotonic, negative clamps to 0.
    check(bucket_df2_extra(-3, 8) == 0, "bucket negative -> 0");
    for (int e = 0; e <= 7; ++e) {
        check(bucket_df2_extra(e, 1) == e && bucket_df2_extra(e, 2) == e, "bucket nact<=2 exact");
    }
    const int exp_mid[8] = {0, 1, 1, 3, 3, 5, 5, 7};
    for (int n = 3; n <= 5; ++n) {
        int prev = 0;
        for (int e = 0; e <= 7; ++e) {
            const int got = bucket_df2_extra(e, n);
            check(got == exp_mid[e] && got <= e && got >= prev && bucket_df2_extra(got, n) == got, "bucket mid");
            prev = got;
        }
    }
    const int exp_hi[8] = {0, 0, 2, 2, 4, 4, 6, 6};
    for (int n = 6; n <= 12; ++n) {
        int prev = 0;
        for (int e = 0; e <= 7; ++e) {
            const int got = bucket_df2_extra(e, n);
            check(got == exp_hi[e] && got <= e && got >= prev && bucket_df2_extra(got, n) == got, "bucket hi");
            prev = got;
        }
    }

    // uniform_df2_extra_for_window: null/small guards, rounded-nearest mean, ladder floor, uniform_cap.
    check(uniform_df2_extra_for_window(nullptr, nullptr, 8, 4) == 0, "uniform null guard");
    {
        const int w[4] = {3, 3, 3, 3};
        const bool elig[4] = {true, true, true, true};
        check(uniform_df2_extra_for_window(w, elig, 2, 4) == 0, "uniform nact<3 -> 0");
        check(uniform_df2_extra_for_window(w, elig, 4, 0) == 0, "uniform cap=0 -> 0");
        const bool none[4] = {false, false, false, false};
        check(uniform_df2_extra_for_window(w, none, 4, 4) == 0, "uniform no eligible -> 0");
    }
    {
        // Rounded-nearest mean: [4,4,4,4,3] -> sum=19, cnt=5, (19+2)/5=4; nact=5 ladder {0,1,2,3,5,7} -> 3.
        const int w5[5] = {4, 4, 4, 4, 3};
        const bool e5[5] = {true, true, true, true, true};
        check(uniform_df2_extra_for_window(w5, e5, 5, 7) == 3, "uniform mid rounded-nearest floor to 3");
        // [5,5,5,5,3] -> sum=23, cnt=5, (23+2)/5=5 -> ladder 5.
        const int w5b[5] = {5, 5, 5, 5, 3};
        check(uniform_df2_extra_for_window(w5b, e5, 5, 7) == 5, "uniform mid rounded-nearest hits 5");
        check(uniform_df2_extra_for_window(w5b, e5, 5, 4) == 3, "uniform respects uniform_cap=4");
    }
    {
        // nact=8: [6,6,6,6,6,5,5,0] -> sum=40, cnt=8, (40+4)/8=5 -> ladder {0,1,2,3,4,6} -> 4.
        // harmonize respects tight room_cap/max_slot fallback using bucket_df2_extra.
        const int raw[8] = {6, 6, 6, 6, 6, 5, 5, 0};
        const bool elig[8] = {true, true, true, true, true, true, true, true};
        const int room[8] = {7, 7, 7, 7, 7, 7, 3, 1};
        const int maxs[8] = {6, 6, 6, 6, 6, 6, 6, 6};
        int out[8] = {6, 6, 6, 6, 6, 4, 4, 0};
        const int u = harmonize_uniform_window_extra(raw, elig, room, maxs, 8, 6, out);
        check(u == 4, "harmonize nact=8 U=4");
        for (int i = 0; i < 6; ++i) check(out[i] == 4, "harmonize wide slots -> U=4");
        check(out[6] == 2, "harmonize tight room_cap=3 falls back to bucket(3,8)=2");
        check(out[7] == 0, "harmonize tight room_cap=1 falls back to bucket(0,8)=0");
    }
    {
        // Rounded-nearest tie/rounding-up check at nact=6: [2,2,2,2,2,1] -> sum=11, (11+3)/6=2 -> 2.
        const int raw[6] = {2, 2, 2, 2, 2, 1};
        const bool elig[6] = {true, true, true, true, true, true};
        check(uniform_df2_extra_for_window(raw, elig, 6, 6) == 2, "uniform hi single low slot doesn't drag 2->1");
        // Ineligible slot ignored: [0,0,4,4,4,4] with first two ineligible -> mean=4 -> 4.
        const int raw2[6] = {0, 0, 4, 4, 4, 4};
        const bool elig2[6] = {false, false, true, true, true, true};
        check(uniform_df2_extra_for_window(raw2, elig2, 6, 6) == 4, "uniform ignores ineligible slots");
    }

    std::printf("batch_df2_policy_test: %d passed, %d failed\n", g_checks - g_fails, g_fails);
    return g_fails == 0 ? 0 : 1;
}
