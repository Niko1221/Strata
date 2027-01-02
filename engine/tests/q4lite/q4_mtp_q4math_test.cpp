// q4_mtp_q4math_test: the lane term of the Q4_G64 MTP GEMV (k_mtp_q4_gemv_q8) against a plain reference.  No GPU.
// Emulates the kernel's layout: a 64-wide group = 8 lanes of 8 weights, weight nibbles hold q + 8, the Q8_1 block { qs[64], d, s = d * sum(qs) } is read whole by each lane,
// the lanes' terms are summed (the warp reduction).  REVIEW-STRIX M1 doubted the "- s" per lane; this shows the 8 lanes make it "- 8 * s".
#include "q4_mtp_q4math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qd(-7, 7), xd(-127, 127);
    std::uniform_real_distribution<float> ud(0.001f, 0.2f);
    double worst = 0, worst_wrong = 1e30;
    for (int trial = 0; trial < 2000; ++trial) {
        int q[64], xq[64];
        int sum_x = 0;
        for (int i = 0; i < 64; ++i) { q[i] = qd(rng); xq[i] = xd(rng); sum_x += xq[i]; }
        const float eff = ud(rng), d = ud(rng);
        const float s = d * static_cast<float>(sum_x);
        double ref = 0;
        for (int i = 0; i < 64; ++i) ref += static_cast<double>(q[i]) * xq[i];
        ref *= static_cast<double>(eff) * d;
        float acc = 0.0f, acc_one_lane_bias8 = 0.0f;
        for (int lane = 0; lane < kMtpQ4LanesPerGroup; ++lane) {
            int isum = 0;
            for (int j = 0; j < 8; ++j) isum += (q[lane * 8 + j] + kMtpQ4NibbleBias) * xq[lane * 8 + j];   // dp4a over the nibbles q + 8
            acc = std::fma(eff, mtp_q4_lane_dot(d, isum, s), acc);
            acc_one_lane_bias8 += eff * (d * static_cast<float>(isum) - 8.0f * s);   // the reading of M1: each lane subtracts 8 * s
        }
        const double err = std::fabs(static_cast<double>(acc) - ref), scale = std::fabs(ref) + 1e-3;
        if (err / scale > worst) worst = err / scale;
        const double errw = std::fabs(static_cast<double>(acc_one_lane_bias8) - ref);
        if (errw < worst_wrong && std::fabs(ref) > 1e-2) worst_wrong = errw;
        CHECK(err <= 1e-4 * std::max(1.0, std::fabs(ref)) + 1e-4 * std::fabs(eff * s) * 8.0);
    }
    std::printf("worst relative error of the lane term: %.3g; the 8-per-lane reading is off by at least %.3g\n", worst, worst_wrong);
    CHECK(worst_wrong > 1e-3);   // the variant with 8 * s per lane is wrong (it subtracts 64 * s per group)
    if (g_bad == 0) std::printf("q4_mtp_q4math_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
