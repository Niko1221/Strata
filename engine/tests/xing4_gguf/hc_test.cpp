// engine/tests/xing4_gguf/hc_test.cpp - Xing4.0's mHC host reference held against the HuggingFace formulas:
// gates without epsilon (2*sigmoid for post), the Sinkhorn comb (clamp -30/30, row-max, 20 row-then-column
// rounds with eps only in the denominators), and the comb residual update.
#include "strata/xing4_gguf/hc.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    std::printf("  %-84s %s\n", label.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool close_to(double got, double want, double tol) {
    return std::fabs(got - want) <= tol * (1.0 + std::fabs(want));
}

bool near_abs(double got, double want, double tol) { return std::fabs(got - want) <= tol; }

}  // namespace

int main() {
    // ---- gates: no epsilon on either; post is 2*sigmoid.  Values from the reference formulas in float32.
    {
        const int hc = 4;
        const float mixes[] = {0.5f, -0.25f, 1.5f, -2.0f, 0.3f, -1.0f, 2.0f, 0.0f};
        const float scale[] = {0.7f, 1.3f};
        const float base[] = {0.1f, 0.2f, -0.3f, 0.4f, 0.0f, 0.1f, -0.2f, 0.3f};
        const double want_pre[] = {0.6106392741203308, 0.5062496662139893, 0.6791787147521973,
                                   0.26894140243530273};
        const double want_post[] = {1.1925654411315918, 0.4629504680633545, 1.8336546421051025,
                                    1.1488850116729736};
        float pre[4], post[4];
        strata::xing4_0::hc_gates(mixes, 2 * hc, scale, base, hc, 1, pre, post);
        bool ok = true;
        for (int k = 0; k < hc; ++k) ok = ok && close_to(pre[k], want_pre[k], 2e-6) && close_to(post[k], want_post[k], 2e-6);
        check(ok, "gates match sigmoid(pre) and 2*sigmoid(post)");
        check(post[0] > 1.0f && post[2] > 1.5f, "post can exceed 1 (the 2x magnitude is present)");

        // A very negative logit underflows to exactly 0.  Adding hc_eps (hy4-flash's variant) would give 1e-6.
        const float neg[] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        const float one_scale[] = {1.0f, 1.0f};
        const float zero_base[] = {0, 0, 0, 0, 0, 0, 0, 0};
        strata::xing4_0::hc_gates(neg, 2 * hc, one_scale, zero_base, hc, 1, pre, post);
        bool all_zero = true;
        for (int k = 0; k < hc; ++k) all_zero = all_zero && pre[k] == 0.0f && post[k] == 0.0f;
        check(all_zero, "the gates add no epsilon (underflow stays exactly 0)");
    }

    // ---- Sinkhorn comb: 4x4 logits (including values outside the clamp), reference values from HF's order.
    {
        const int hc = 4;
        const float logits[] = {40.0f, -40.0f, 0.5f, 3.0f, 1.0f, 2.0f, -100.0f, 0.0f,
                                0.25f, -0.5f, 7.0f, 12.0f, -3.0f, 4.0f, 5.0f, -6.0f};
        const double want[4][4] = {
            {0.962240696, 7.52434267e-26, 5.46082710e-12, 6.74745156e-12},
            {0.0377478898, 0.916306853, 4.77997768e-14, 0.0518090166},
            {2.00506042e-06, 8.45785416e-06, 0.062990807, 0.948188424},
            {8.54526297e-06, 0.0836836398, 0.937008142, 1.58726380e-06},
        };
        float comb[16];
        strata::xing4_0::sinkhorn_comb(logits, hc, 20, 1e-6f, -30.0f, 30.0f, comb);
        bool ok = true;
        for (int k = 0; k < hc; ++k)
            for (int j = 0; j < hc; ++j) ok = ok && near_abs(comb[k * hc + j], want[k][j], 2e-6);
        check(ok, "20 row-then-column rounds match the HuggingFace reference");

        bool cols_one = true;
        for (int j = 0; j < hc; ++j) {
            double sum = 0;
            for (int k = 0; k < hc; ++k) sum += comb[k * hc + j];
            cols_one = cols_one && close_to(sum, 1.0, 5e-6);
        }
        check(cols_one, "the last (column) normalisation leaves column sums at 1");
        check(comb[0] > 0.96f && comb[1] < 1e-20f, "row 0 extrapolates to stream 0, not stream 1");

        // clamp: +1e30 / -1e30 become +30 / -30, so exp stays finite instead of overflowing.
        float huge[16];
        for (int i = 0; i < 16; ++i) huge[i] = (i % 2) ? 1e30f : -1e30f;
        float uniform[16];
        strata::xing4_0::sinkhorn_comb(huge, hc, 20, 1e-6f, -30.0f, 30.0f, uniform);
        bool finite = true;
        for (int i = 0; i < 16; ++i) finite = finite && std::isfinite(uniform[i]) && uniform[i] > 0.0f;
        check(finite, "clamping keeps exp finite for far-out logits");

        // All-equal logits: a uniform matrix stays uniform (each column sums to 1 -> 0.25 each).
        float equal[16];
        for (int i = 0; i < 16; ++i) equal[i] = 2.0f;
        float flat[16];
        strata::xing4_0::sinkhorn_comb(equal, hc, 20, 1e-6f, -30.0f, 30.0f, flat);
        bool quarter = true;
        for (int i = 0; i < 16; ++i) quarter = quarter && close_to(flat[i], 0.25, 1e-5);
        check(quarter, "a uniform comb stays uniform at 1/hc");
    }

    // ---- residual update: out[t][k][d] = post[k]*y[d] + sum_j comb[k][j]*residual[t][j][d].
    {
        const int hc = 2, hidden = 3;
        const float residual[] = {1, 2, 3, 4, 5, 6};                 // stream 0, stream 1
        const float y[] = {10, 20, 30};
        const float post[] = {0.5f, 1.5f};
        const float comb[] = {0.25f, 0.75f, 0.6f, 0.4f};
        const double want[] = {8.25, 14.25, 20.25, 17.2, 33.2, 49.2};
        float out[6];
        strata::xing4_0::hc_post_streams(post, comb, y, residual, hc, hidden, 1, out);
        bool ok = true;
        for (int i = 0; i < 6; ++i) ok = ok && close_to(out[i], want[i], 1e-6);
        check(ok, "comb mixes the residual streams, then post scales the block output");
    }

    std::printf("xing4 hc: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
