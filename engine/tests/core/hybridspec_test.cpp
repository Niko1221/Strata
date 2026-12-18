// Unit tests for strata::spec::HybridSpecController (CPU-only, no GPU needed).
#include "strata/spec/hybridspec.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

namespace {

int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        ++g_fail; \
    } \
} while (0)

void test_bounds_and_invalid_inputs() {
    strata::spec::HybridSpecController c;
    const float p[8] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    CHECK(c.choose(nullptr, 8, 8) == 1, "null dprob must return 1");
    CHECK(c.choose(p, 0, 8) == 1, "dprob_n=0 must return 1");
    CHECK(c.choose(p, 8, 1) == 1, "cap=1 must return 1");
    CHECK(c.choose(p, 8, 0) == 1, "cap=0 must return 1");

    const double t4_before = c.t_ms(4);
    c.seed_width(0, 5.0);
    c.seed_width(99, 5.0);
    c.seed_width(4, -1.0);
    c.seed_width(4, std::numeric_limits<double>::quiet_NaN());
    CHECK(std::fabs(c.t_ms(4) - t4_before) < 1e-9, "invalid seed_width calls must be ignored");

    // Non-finite draft probabilities must not produce NaN or out-of-bounds width.
    const float bad_p[4] = {std::numeric_limits<float>::quiet_NaN(), -0.5f, 2.0f, 0.5f};
    const int w = c.choose(bad_p, 4, 5);
    CHECK(w >= 1 && w <= 5, "non-finite dprob must stay in [1, cap]");
}

void test_non_monotone_width_crossover() {
    // Regression test: a faster larger width (e.g. tensor-core crossover or transient slow W=2)
    // must keep its measured latency verbatim and be selected over slower narrower widths.
    strata::spec::HybridSpecController c;
    c.seed_width(1, 5.0);
    c.seed_width(2, 25.0);
    c.seed_width(3, 6.0);
    CHECK(std::fabs(c.t_ms(1) - 5.0) < 1e-9, "measured W=1 must stay 5.0 ms");
    CHECK(std::fabs(c.t_ms(2) - 25.0) < 1e-9, "measured W=2 must stay 25.0 ms");
    CHECK(std::fabs(c.t_ms(3) - 6.0) < 1e-9, "measured W=3 must stay 6.0 ms (not clamped to 25 ms)");

    const float p[2] = {0.99f, 0.99f};
    CHECK(c.choose(p, 2, 3) == 3, "faster wider width W=3 must beat W=1 and W=2 at p=0.99");

    // Repeated warm-up seeds keep the minimum (filtering cold stalls at W=1).
    c.seed_width(1, 12.0);
    CHECK(std::fabs(c.t_ms(1) - 5.0) < 1e-9, "re-seeding slower spike must keep min");
    c.seed_width(1, 4.0);
    CHECK(std::fabs(c.t_ms(1) - 4.0) < 1e-9, "re-seeding faster steady measurement updates min");

    // Unmeasured width W=4 extrapolates smoothly from W=3 without mutating W=1..3.
    CHECK(c.t_ms(4) > 6.0 && c.t_ms(4) < 10.0, "unmeasured W=4 should extrapolate gently above W=3");
}

void test_outlier_clamping_and_bounded_dprob() {
    strata::spec::HybridSpecController c;
    const double curve[8] = {8.35, 9.62, 10.54, 11.39, 12.37, 13.76, 15.93, 17.47};
    for (int w = 1; w <= 8; ++w) c.seed_width(w, curve[w - 1]);

    // A single 120 ms OS/capture stall must be rejected by the 2.2x outlier clamp.
    const float p[7] = {0.9f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
    const double t4_before = c.t_ms(4);
    c.observe(4, 2, p, 7, 120.0);
    CHECK(std::fabs(c.t_ms(4) - t4_before) < 1e-9, "120 ms outlier must not poison T(4)");

    // Normal observation smoothly moves T(4).
    c.observe(4, 3, p, 7, 12.0);
    CHECK(c.t_ms(4) > t4_before && c.t_ms(4) < 12.0, "valid observation should EMA-update T(4)");

    // Executed width w=12 with only 4 probabilities available must update T(12) safely without OOB read.
    const float small_p[4] = {0.95f, 0.92f, 0.90f, 0.88f};
    c.observe(12, 8, small_p, 4, 21.5);
    CHECK(std::fabs(c.t_ms(12) - 21.5) < 1e-9, "latency for w=12 must still be recorded when dprob_n < w-1");
    CHECK(c.choose(small_p, 4, 12) <= 5, "choose must stay within dprob_n + 1");
}

void test_cliff_avoidance_two_gpu_shapes() {
    // Profile A: RTX 5060 Ti-like sharp +2.17 ms cliff at W=6 -> W=7.
    strata::spec::HybridSpecController c5060;
    const double t5060[8] = {8.35, 9.62, 10.54, 11.39, 12.37, 13.76, 15.93, 17.47};
    for (int w = 1; w <= 8; ++w) c5060.seed_width(w, t5060[w - 1]);

    const float p_cliff67[7] = {0.96f, 0.95f, 0.92f, 0.88f, 0.84f, 0.55f, 0.50f};
    const int w5060 = c5060.choose(p_cliff67, 7, 8);
    CHECK(w5060 <= 6 && w5060 >= 4, "5060 Ti profile should stop before W=7 cliff");

    // Profile B: RTX 5090-like even-width sweet spots (W=4, W=6) + sharp +1.79 ms cliff at W=7 -> W=8.
    strata::spec::HybridSpecController c5090;
    const double t5090[8] = {4.15, 4.61, 5.27, 5.41, 6.20, 6.33, 7.12, 8.91};
    for (int w = 1; w <= 8; ++w) c5090.seed_width(w, t5090[w - 1]);
    CHECK(c5090.rate_tps() > 350.0, "seed_width(1) should scale initial R to fast 5090 latency");

    const float p_cliff78[7] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.92f, 0.65f};
    const int w5090 = c5090.choose(p_cliff78, 7, 8);
    CHECK(w5090 <= 7 && w5090 >= 4, "5090 profile should skip +1.79 ms W=8 cliff");

    // Low-confidence first draft should collapse straight to W=1 on both cards.
    const float p_low[7] = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    CHECK(c5060.choose(p_low, 7, 8) == 1, "low-confidence drafts should pick W=1 on 5060 Ti");
    CHECK(c5090.choose(p_low, 7, 8) == 1, "low-confidence drafts should pick W=1 on 5090");
}

void test_online_probability_calibration() {
    strata::spec::HybridSpecController c;
    const double before = c.calibrated_prob(0.75);
    const float p[4] = {0.75f, 0.75f, 0.75f, 0.75f};
    for (int i = 0; i < 80; ++i) c.observe(2, 0, p, 4, 10.0);
    const double after = c.calibrated_prob(0.75);
    CHECK(after < before * 0.5, "online calibration must pull overconfident bucket down");
    CHECK(c.rounds() == 80 && c.width_count(2) == 80, "round and width histograms must track observations");
}

}  // namespace

int main() {
    test_bounds_and_invalid_inputs();
    test_non_monotone_width_crossover();
    test_outlier_clamping_and_bounded_dprob();
    test_cliff_avoidance_two_gpu_shapes();
    test_online_probability_calibration();
    if (g_fail != 0) {
        std::fprintf(stderr, "hybridspec_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("hybridspec_test: ok\n");
    return 0;
}
