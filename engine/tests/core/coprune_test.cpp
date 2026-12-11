// tests/core/coprune_test.cpp - CPU unit tests for STRATA_COPRUNE (parser, core floor, free reuse,
// utility threshold, L1 mass conservation, -1 composition, and random multi-shape invariants).
#include "strata/kernels/coprune.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_parser() {
    strata::kernels::CoPruneConfig c;
    check(strata::kernels::coprune_parse(nullptr, c) && !c.enabled, "null disables");
    check(strata::kernels::coprune_parse("", c) && !c.enabled, "empty disables");
    check(strata::kernels::coprune_parse("0", c) && !c.enabled, "0 disables");
    check(strata::kernels::coprune_parse("off", c) && !c.enabled, "off disables");

    check(strata::kernels::coprune_parse("safe", c) && c.enabled && c.k_min == 4 && std::fabs(c.w_min - 0.16f) < 1e-6f && c.protect == 2, "safe preset");
    check(strata::kernels::coprune_parse("1", c) && c.enabled && c.k_min == 4, "1 maps to safe");
    check(strata::kernels::coprune_parse("balanced", c) && c.enabled && c.k_min == 3 && std::fabs(c.w_min - 0.19f) < 1e-6f && c.protect == 1, "balanced preset");
    check(strata::kernels::coprune_parse("turbo", c) && c.enabled && c.k_min == 2 && std::fabs(c.w_min - 0.22f) < 1e-6f && c.protect == 1, "turbo preset");
    check(strata::kernels::coprune_parse("3:0.18:2", c) && c.enabled && c.k_min == 3 && std::fabs(c.w_min - 0.18f) < 1e-6f && c.protect == 2, "custom K:W:P");
    check(strata::kernels::coprune_parse("5:0.25", c) && c.enabled && c.k_min == 5 && c.protect == 2, "custom K:W default P");

    check(!strata::kernels::coprune_parse("0:0.16:2", c), "reject k_min=0");
    check(!strata::kernels::coprune_parse("16:0.16:2", c), "reject k_min=16");
    check(!strata::kernels::coprune_parse("3:0.0:2", c), "reject w_min=0");
    check(!strata::kernels::coprune_parse("3:1.5:2", c), "reject w_min>1");
    check(!strata::kernels::coprune_parse("3:0.16:17", c), "reject protect>16");
    check(!strata::kernels::coprune_parse("bogus", c), "reject unknown string");
}

void test_core_free_reuse_and_l1() {
    // 2 tokens, top-4, k_min=2, w_min=0.20:
    // tok 0: core {10, 11}, tail {20 (w=0.05), 30 (w=0.05)}
    // tok 1: core {20, 12}, tail {10 (w=0.04), 40 (w=0.06)}
    // Expert 20 is in tok 1's core -> FREE REUSE in tok 0's tail!
    // Expert 10 is in tok 0's core -> FREE REUSE in tok 1's tail!
    // Expert 30 (U=0.05 < 0.20) & expert 40 (U=0.06 < 0.20) -> DROPPED!
    std::vector<int32_t> ids = {10, 11, 20, 30, 20, 12, 10, 40};
    std::vector<float>   w   = {0.50f, 0.40f, 0.05f, 0.05f, 0.50f, 0.40f, 0.04f, 0.06f};
    strata::kernels::CoPruneConfig cfg{true, 2, 0.20f, 0};
    strata::kernels::CoPruneStats st;
    strata::kernels::coprune_cpu_window(ids.data(), w.data(), 2, 4, cfg, &st);

    check(ids[0] == 10 && ids[1] == 11, "tok0 core preserved");
    check(ids[2] == 20, "tok0 tail expert 20 kept via core-anchored free reuse");
    check(ids[3] == -1 && w[3] == 0.0f, "tok0 low-utility expert 30 dropped");
    check(ids[4] == 20 && ids[5] == 12, "tok1 core preserved");
    check(ids[6] == 10, "tok1 tail expert 10 kept via core-anchored free reuse");
    check(ids[7] == -1 && w[7] == 0.0f, "tok1 low-utility expert 40 dropped");

    const float sum0 = w[0] + w[1] + w[2] + w[3];
    const float sum1 = w[4] + w[5] + w[6] + w[7];
    check(std::fabs(sum0 - 1.0f) < 1e-6f, "tok0 L1 sum preserved");
    check(std::fabs(sum1 - 1.0f) < 1e-6f, "tok1 L1 sum preserved");
    check(st.entries == 8 && st.dropped == 2 && st.raw_distinct == 6 && st.kept_distinct == 4, "stats exact");
}

void test_random_invariants() {
    std::mt19937 rng(42);
    const int shapes[][2] = {{256, 8}, {512, 10}, {384, 6}, {512, 16}};
    strata::kernels::CoPruneConfig cfg = strata::kernels::CoPruneConfig::preset_safe();
    for (auto& sh : shapes) {
        const int ne = sh[0], k = sh[1];
        for (int trial = 0; trial < 100; ++trial) {
            const int n_tok = 2 + (trial % 7);
            std::vector<int32_t> ids((size_t) n_tok * (size_t) k);
            std::vector<float>   w((size_t) n_tok * (size_t) k);
            std::uniform_int_distribution<int32_t> ed(0, ne - 1);
            std::uniform_real_distribution<float>  wd(0.01f, 1.0f);
            for (int t = 0; t < n_tok; ++t) {
                float s = 0.0f;
                for (int r = 0; r < k; ++r) {
                    ids[(size_t) t * (size_t) k + (size_t) r] = ed(rng);
                    float v = wd(rng) * std::pow(0.65f, (float) r);
                    w[(size_t) t * (size_t) k + (size_t) r] = v;
                    s += v;
                }
                for (int r = 0; r < k; ++r) w[(size_t) t * (size_t) k + (size_t) r] /= s;
            }
            auto orig_ids = ids;
            auto orig_w   = w;
            strata::kernels::coprune_cpu_window(ids.data(), w.data(), n_tok, k, cfg, nullptr);
            for (int t = 0; t < n_tok; ++t) {
                float s = 0.0f;
                for (int r = 0; r < cfg.k_min; ++r) {
                    check(ids[(size_t) t * (size_t) k + (size_t) r] == orig_ids[(size_t) t * (size_t) k + (size_t) r],
                          "core rank never dropped");
                }
                for (int r = 0; r < k; ++r) s += w[(size_t) t * (size_t) k + (size_t) r];
                check(std::fabs(s - 1.0f) < 1e-5f, "random window L1 sum preserved");
            }
        }
    }
}

}  // namespace

int main() {
    test_parser();
    test_core_free_reuse_and_l1();
    test_random_invariants();
    std::printf("coprune_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
