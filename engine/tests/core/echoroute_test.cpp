// engine/tests/core/echoroute_test.cpp - CPU unit tests for STRATA_ECHOROUTE config parsing, core protection,
// unbiased weight renormalization, bounded support |supp(state)| <= w_cap, strict causal rollback equivalence, and
// degenerate-row containment (#5655 parity).
#include "strata/kernels/echoroute.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_parser() {
    EchoRouteConfig c;
    check(echoroute_parse(nullptr, c) && !c.enabled, "nullptr is off by default");
    check(echoroute_parse("", c) && !c.enabled, "empty is off");
    check(echoroute_parse("0", c) && !c.enabled, "0 is off");
    check(echoroute_parse("off", c) && !c.enabled, "off is off");

    check(echoroute_parse("res", c) && c.enabled && c.res_gate && c.g_res > 0.5f && c.k_core == 2 && c.w_cap == 24,
          "res preset");
    check(echoroute_parse("v2_res", c) && c.enabled && c.res_gate, "v2_res alias");
    check(echoroute_parse("balanced", c) && c.enabled && !c.res_gate && c.g_res == 0.0f && c.k_core == 2,
          "balanced preset");
    check(echoroute_parse("fast", c) && c.enabled && c.gamma > 0.5f, "fast preset");
    check(echoroute_parse("0.3:0.5:3:0.75:20", c) && c.enabled && c.k_core == 3 && c.w_cap == 20 && c.res_gate,
          "custom 5-field spec");
    check(echoroute_parse("0.4", c) && c.enabled && std::fabs(c.gamma - 0.4f) < 1e-6f && c.g_res == 0.0f,
          "custom 1-field spec");

    for (const char* bad : {"bogus", "-0.1", "0:0", "0.3:0.5:2:1.0", "0.3:0.5:2:0.0", "0.3:0.5:20:0.7", "0.3:0.5:2:0.7:999"}) {
        check(!echoroute_parse(bad, c), "invalid spec rejected");
    }
}

void test_core_protection_and_unbiased_weights() {
    constexpr int kE = 256, kK = 8;
    std::mt19937 rng(20261211);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(kE);
    for (float& v : logits) v = nd(rng);
    // Make experts 17 and 99 clear top-2 core experts, both NON-resident!
    logits[17] = 12.0f;
    logits[99] = 10.5f;
    std::vector<int32_t> res(kE, 1);
    res[17] = -1;
    res[99] = -1;

    EchoRouteConfig cfg = EchoRouteConfig::preset_res();
    cfg.g_res = 6.0f;   // huge residency bias that would displace core without protection
    cfg.k_core = 2;
    std::vector<float> state(kE, 0.0f);
    std::vector<float> hist(kE, 0.0f);
    std::vector<int32_t> ids(kK, -1);
    std::vector<float> w(kK, 0.0f);

    echoroute_cpu_window(logits.data(), res.data(), state.data(), hist.data(), ids.data(), w.data(), 1, kE, kK, cfg);

    check(ids[0] == 17 && ids[1] == 99, "top-2 non-resident core experts are strictly protected");
    double wsum = 0.0;
    for (int r = 0; r < kK; ++r) {
        check(ids[r] >= 0 && ids[r] < kE, "selected expert id in bounds");
        wsum += (double) w[r];
    }
    check(std::fabs(wsum - 1.0) < 1e-5, "renormalized unbiased weights sum to 1");
    // Unbiased weights satisfy w[0]/w[1] == exp(12.0 - 10.5)
    const double expected_ratio = std::exp(12.0 - 10.5);
    check(std::fabs((double) w[0] / (double) w[1] - expected_ratio) < 1e-3, "weights remain exact unbiased router probs");
    // res_gate=true keeps non-resident core experts out of echo memory!
    check(state[17] == 0.0f && state[99] == 0.0f, "res_gate excludes non-resident experts from echo memory");
    int res_tail_count = 0;
    for (int r = 2; r < kK; ++r)
        if (res[(size_t) ids[r]] >= 0) ++res_tail_count;
    check(res_tail_count == kK - 2, "tail ranks pick resident experts under strong g_res");
}

void test_bounded_support_and_causal_rollback() {
    for (auto shape : std::vector<std::pair<int, int>>{{256, 8}, {512, 10}}) {
        const int kE = shape.first;
        const int kK = shape.second;
        constexpr int kT = 6;
        constexpr int kKeep = 3;
        std::mt19937 rng(42 + kE);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<int32_t> res((size_t) kE);
        for (int e = 0; e < kE; ++e) res[(size_t) e] = (e % 2 == 0) ? e : -1;

        EchoRouteConfig cfg = EchoRouteConfig::preset_res();
        cfg.w_cap = 20;

        // Run 40 sequential tokens step-by-step and verify |supp(state)| <= w_cap every step.
        std::vector<float> st_seq((size_t) kE, 0.0f), h_seq((size_t) kE, 0.0f);
        std::vector<int32_t> id_seq((size_t) kK);
        std::vector<float> w_seq((size_t) kK);
        bool bound_ok = true;
        for (int step = 0; step < 40; ++step) {
            std::vector<float> lg((size_t) kE);
            for (float& v : lg) v = nd(rng);
            echoroute_cpu_window(lg.data(), res.data(), st_seq.data(), h_seq.data(),
                                 id_seq.data(), w_seq.data(), 1, kE, kK, cfg);
            int act = 0;
            for (float v : st_seq)
                if (v > 0.0f) ++act;
            if (act > cfg.w_cap) bound_ok = false;
        }
        check(bound_ok, "support |supp(state)| <= w_cap strictly held over 40 steps");

        // Strict causal rollback equivalence:
        // Branch A: run T=6 window, then commit(kKeep=3), then run next token T=1.
        // Branch B: run exact T=1 for first kKeep=3 tokens, then run next token T=1.
        std::vector<float> win_lg((size_t) kT * (size_t) kE);
        for (float& v : win_lg) v = nd(rng);
        std::vector<float> next_lg((size_t) kE);
        for (float& v : next_lg) v = nd(rng);

        std::vector<float> st_a = st_seq, hist_a((size_t) kT * (size_t) kE, 0.0f);
        std::vector<int32_t> id_a((size_t) kT * (size_t) kK);
        std::vector<float> w_a((size_t) kT * (size_t) kK);
        echoroute_cpu_window(win_lg.data(), res.data(), st_a.data(), hist_a.data(),
                             id_a.data(), w_a.data(), kT, kE, kK, cfg);
        echoroute_cpu_commit(st_a.data(), hist_a.data(), 1, kE, kT, kKeep);

        std::vector<float> st_b = st_seq, hist_b((size_t) kE, 0.0f);
        std::vector<int32_t> id_b((size_t) kK);
        std::vector<float> w_b((size_t) kK);
        bool prefix_match = true;
        for (int t = 0; t < kKeep; ++t) {
            echoroute_cpu_window(win_lg.data() + (size_t) t * (size_t) kE, res.data(), st_b.data(), hist_b.data(),
                                 id_b.data(), w_b.data(), 1, kE, kK, cfg);
            for (int r = 0; r < kK; ++r) {
                if (id_b[(size_t) r] != id_a[(size_t) t * (size_t) kK + (size_t) r]) prefix_match = false;
                if (std::fabs(w_b[(size_t) r] - w_a[(size_t) t * (size_t) kK + (size_t) r]) > 1e-6f) prefix_match = false;
            }
        }
        check(prefix_match, "causal window prefix matches step-by-step T=1 routing bit-for-bit");
        check(std::memcmp(st_a.data(), st_b.data(), (size_t) kE * sizeof(float)) == 0,
              "commit(n_keep) restores bit-identical state to exact T=1 sequence (zero draft leakage)");

        std::vector<int32_t> na((size_t) kK), nb((size_t) kK);
        std::vector<float> wa((size_t) kK), wb((size_t) kK);
        echoroute_cpu_window(next_lg.data(), res.data(), st_a.data(), nullptr, na.data(), wa.data(), 1, kE, kK, cfg);
        echoroute_cpu_window(next_lg.data(), res.data(), st_b.data(), nullptr, nb.data(), wb.data(), 1, kE, kK, cfg);
        check(na == nb && wa == wb, "post-rollback next token routing is bit-identical");
    }
}

void test_degenerate_rows() {
    constexpr int kE = 512, kK = 10;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EchoRouteConfig cfg = EchoRouteConfig::preset_balanced();

    std::vector<std::vector<float>> bad_rows = {
        std::vector<float>(kE, nan),
        std::vector<float>(kE, -inf),
        std::vector<float>(kE, -FLT_MAX),
    };
    {
        std::vector<float> v(kE, 0.0f);
        v[77] = inf;
        bad_rows.push_back(v);
    }
    {
        std::vector<float> v(kE, -inf);
        for (int j = 0; j < kK - 1; ++j) v[(size_t) j * 13] = 1.0f;
        bad_rows.push_back(v);
    }

    std::vector<float> init_state(kE, 0.0f);
    init_state[5] = 0.7f;
    for (const auto& row : bad_rows) {
        std::vector<float> st = init_state, hist(kE, -1.0f);
        std::vector<int32_t> orig_ids(kK), ids(kK);
        std::vector<float> orig_w(kK), w(kK);
        for (int r = 0; r < kK; ++r) {
            orig_ids[(size_t) r] = ids[(size_t) r] = 100 + r;
            orig_w[(size_t) r] = w[(size_t) r] = 0.1f;
        }
        echoroute_cpu_window(row.data(), nullptr, st.data(), hist.data(), ids.data(), w.data(), 1, kE, kK, cfg);
        check(ids == orig_ids && w == orig_w, "degenerate row leaves router ids/weights untouched");
        check(st == init_state && hist == init_state, "degenerate row preserves echo state unchanged");
    }
}

}  // namespace

int main() {
    test_parser();
    test_core_protection_and_unbiased_weights();
    test_bounded_support_and_causal_rollback();
    test_degenerate_rows();
    std::printf("echoroute_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
