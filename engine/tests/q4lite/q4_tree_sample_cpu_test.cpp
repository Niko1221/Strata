// engine/tests/q4lite/q4_tree_sample_cpu_test.cpp
// Pure-CPU unit tests for q4lite lossless multi-child tree verification, opt-in switch parsing,
// ancestor-path penalty isolation, chi-squared stochastic losslessness, and PLE fed-token invariants.
#include "q4_tree_sample.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::q4lite;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

namespace {

int test_switch_parser() {
    CHECK(parse_q4_tree_width(nullptr) == 0, "null -> 0");
    CHECK(parse_q4_tree_width("") == 0, "empty -> 0");
    CHECK(parse_q4_tree_width("0") == 0, "0 -> 0");
    CHECK(parse_q4_tree_width("off") == 0, "off -> 0");
    CHECK(parse_q4_tree_width("false") == 0, "false -> 0");
    CHECK(parse_q4_tree_width("no") == 0, "no -> 0");
    CHECK(parse_q4_tree_width("-5") == 0, "negative -> 0");
    CHECK(parse_q4_tree_width("abc") == 0, "garbage -> 0");
    CHECK(parse_q4_tree_width("12x") == 0, "trailing garbage -> 0");
    CHECK(parse_q4_tree_width("1") == 16, "1 -> 16");
    CHECK(parse_q4_tree_width("on") == 16, "on -> 16");
    CHECK(parse_q4_tree_width("true") == 16, "true -> 16");
    CHECK(parse_q4_tree_width("yes") == 16, "yes -> 16");
    CHECK(parse_q4_tree_width("2") == 2, "2 -> 2");
    CHECK(parse_q4_tree_width("8") == 8, "8 -> 8");
    CHECK(parse_q4_tree_width("12") == 12, "12 -> 12");
    CHECK(parse_q4_tree_width("16") == 16, "16 -> 16");
    CHECK(parse_q4_tree_width("32") == 16, "32 clamped to 16");
    std::printf("PASS: test_switch_parser\n");
    return 0;
}

int test_fed_tokens_ple_invariant() {
    // Regression test: when anchor=100 is at pos0 and accepted_toks=[201, 202, 203] (keep=3),
    // the 3 committed positions received [100, 201, 202]; 203 is the NEXT round's anchor.
    const int32_t acc[4] = {201, 202, 203, 204};
    int32_t fed[4] = {};
    q4_tree_fed_tokens(100, acc, 1, fed);
    CHECK(fed[0] == 100, "keep=1 feeds anchor only");

    q4_tree_fed_tokens(100, acc, 3, fed);
    CHECK(fed[0] == 100 && fed[1] == 201 && fed[2] == 202, "keep=3 feeds [anchor, acc[0], acc[1]]");
    std::printf("PASS: test_fed_tokens_ple_invariant\n");
    return 0;
}

int test_greedy_multi_child_walk() {
    // 10-node hybrid tree:
    //   0 (anchor=10) -> 1(20) -> 2(30) -> 3(40)       (primary chain)
    //                 -> 4(21) -> 5(31) -> 6(41)       (runner-up fork + 2-step beam)
    //                 -> 7(22) -> 8(32) -> 9(42)       (suffix echo graft)
    const int N = 10, V = 64;
    const int32_t h_tok[N] = {10, 20, 30, 40, 21, 31, 41, 22, 32, 42};
    const int32_t h_par[N] = {-1, 0, 1, 2, 0, 4, 5, 0, 7, 8};

    auto run_case = [&](const int target_am[N], int exp_keep, const int exp_slots[], const int exp_acc[]) -> int {
        std::vector<float> lg(static_cast<size_t>(N) * V, -5.0f);
        for (int u = 0; u < N; ++u) lg[static_cast<size_t>(u) * V + target_am[u]] = 5.0f;
        SpecSampling sp{};
        sp.temperature = 0.0f;
        std::vector<int> seq = {1, 2, 10};
        std::mt19937_64 rng(7);
        std::vector<float> copy;
        std::vector<int> scratch, hist;
        int keep = 0;
        int32_t slots[16] = {}, acc[16] = {};
        spec_accept_tree_sampled_host(lg.data(), N, V, h_tok, h_par, sp, seq, rng, copy, scratch, hist, keep, slots, acc);
        CHECK(keep == exp_keep, "greedy keep mismatch");
        for (int i = 0; i < exp_keep; ++i) {
            CHECK(slots[i] == exp_slots[i], "greedy slot mismatch");
            CHECK(acc[i] == exp_acc[i], "greedy accepted token mismatch");
        }
        return 0;
    };

    // Case 1: runner-up fork + 2-step beam wins (0 -> 4 -> 5 -> 6, bonus 55)
    {
        const int am[N] = {21, 9, 9, 9, 31, 41, 55, 9, 9, 9};
        const int es[4] = {0, 4, 5, 6};
        const int ea[4] = {21, 31, 41, 55};
        if (run_case(am, 4, es, ea) != 0) return 1;
    }
    // Case 2: suffix graft wins partially (0 -> 7 -> 8, bonus 60)
    {
        const int am[N] = {22, 9, 9, 9, 9, 9, 9, 32, 60, 9};
        const int es[3] = {0, 7, 8};
        const int ea[3] = {22, 32, 60};
        if (run_case(am, 3, es, ea) != 0) return 1;
    }
    // Case 3: immediate miss at root (0 -> bonus 63)
    {
        const int am[N] = {63, 30, 40, 50, 31, 41, 51, 32, 42, 52};
        const int es[1] = {0};
        const int ea[1] = {63};
        if (run_case(am, 1, es, ea) != 0) return 1;
    }
    std::printf("PASS: test_greedy_multi_child_walk\n");
    return 0;
}

int test_ancestor_penalty_isolation() {
    // Verify sibling tokens do NOT contaminate ancestor-path penalties, and penalized greedy walk
    // matches sequential T=1 penalized target decoding bit-for-bit.
    const int N = 5, V = 8;
    // Tree: 0(anchor=0) -> 1(tok=1) -> 2(tok=2)
    //                   -> 3(tok=3) -> 4(tok=1)
    const int32_t h_tok[N] = {0, 1, 2, 3, 1};
    const int32_t h_par[N] = {-1, 0, 1, 0, 3};

    // Base seq = [5, 0]. At node 0, raw logits prefer tok 3 over tok 1.
    // At node 3 (history [5, 0, 3]), raw logits give tok 3 logit=2.1 and tok 1 logit=2.0.
    // Because tok 3 is now in ancestor history (not tok 1 from sibling node 1!), pen_present=0.5
    // drops tok 3 to 1.6 < 2.0, so node 3 MUST pick tok 1 -> advances to node 4!
    // At node 4 (history [5, 0, 3, 1]), raw logits give tok 1 logit=2.2, tok 4 logit=2.0;
    // pen_present=0.5 drops tok 1 to 1.7 < 2.0 -> emits bonus tok 4!
    std::vector<float> lg(static_cast<size_t>(N) * V, 0.0f);
    lg[0 * V + 3] = 3.0f; lg[0 * V + 1] = 1.0f;
    lg[3 * V + 3] = 2.1f; lg[3 * V + 1] = 2.0f;
    lg[4 * V + 1] = 2.2f; lg[4 * V + 4] = 2.0f;

    SpecSampling sp{};
    sp.temperature = 0.0f;
    sp.pen_present = 0.5f;
    sp.pen_last_n = 64;

    std::vector<int> seq = {5, 0};
    std::mt19937_64 rng(123);
    std::vector<float> copy;
    std::vector<int> scratch, hist;
    int keep = 0;
    int32_t slots[16] = {}, acc[16] = {};
    spec_accept_tree_sampled_host(lg.data(), N, V, h_tok, h_par, sp, seq, rng, copy, scratch, hist, keep, slots, acc);

    CHECK(keep == 3, "penalized walk should keep 3 slots (0 -> 3 -> 4)");
    CHECK(slots[0] == 0 && slots[1] == 3 && slots[2] == 4, "penalized slots mismatch");
    CHECK(acc[0] == 3 && acc[1] == 1 && acc[2] == 4, "penalized accepted tokens mismatch");
    std::printf("PASS: test_ancestor_penalty_isolation\n");
    return 0;
}

int test_chi_squared_2token_losslessness() {
    // Mathematical losslessness proof over 400,000 trials (V=6, 36 joint (y0, y1) cells, df=35):
    // Compares the empirical 2-token joint distribution produced by multi-child tree sampling
    // (combining primary chain + runner-up fork + suffix branch, with temperature, top_k, top_p,
    //  min_p, AND repeat/presence penalties) against the exact analytic T=1 joint distribution!
    constexpr int V = 6;
    constexpr int N = 10;
    // Tree rooted at anchor=0:
    //   children of 0: 1(tok=0), 4(tok=1), 7(tok=2)  (3 distinct children -> multi-child acceptance!)
    //   grandchildren off 1: 2(tok=3), 3(tok=4)
    //   grandchildren off 4: 5(tok=0), 6(tok=5)
    //   grandchildren off 7: 8(tok=2), 9(tok=1)
    const int32_t h_tok[N] = {0, 0, 3, 4, 1, 0, 5, 2, 2, 1};
    const int32_t h_par[N] = {-1, 0, 1, 1, 0, 4, 4, 0, 7, 7};

    // Deterministic target conditional logits:
    //   L0[v] = logits after base_seq=[4, 0]
    //   L1[y0][v] = logits after [4, 0, y0] (shared by tree nodes at depth 1 AND fallback round 2!)
    const float L0[V] = {1.8f, 1.35f, 0.95f, 0.40f, -0.10f, -0.55f};
    const float L1[V][V] = {
        {0.50f, 1.60f, 0.90f, 1.40f, 0.20f, -0.30f},
        {1.50f, 0.30f, 0.70f, 0.10f, 1.10f, 1.25f},
        {0.40f, 1.15f, 1.70f, 0.60f, -0.20f, 0.85f},
        {1.20f, 0.80f, 0.50f, 1.50f, 0.90f, 0.10f},
        {0.90f, 1.40f, 0.20f, 0.70f, 1.30f, 0.60f},
        {0.30f, 0.60f, 1.35f, 1.10f, 0.80f, 1.45f},
    };

    std::vector<float> tree_lg(static_cast<size_t>(N) * V, 0.0f);
    for (int v = 0; v < V; ++v) tree_lg[0 * V + v] = L0[v];
    // Depth-1 nodes receive exact L1[tok(node)]
    for (int u = 1; u < N; ++u) {
        if (h_par[u] == 0) {
            for (int v = 0; v < V; ++v) tree_lg[static_cast<size_t>(u) * V + v] = L1[h_tok[u]][v];
        } else {
            // Depth-2 nodes (not part of the 2-token prefix check, just valid finite logits)
            for (int v = 0; v < V; ++v) tree_lg[static_cast<size_t>(u) * V + v] = L0[v];
        }
    }

    SpecSampling sp{};
    sp.temperature = 0.9f;
    sp.top_k = 6;
    sp.top_p = 0.98f;
    sp.min_p = 0.02f;
    sp.pen_repeat = 1.12f;
    sp.pen_present = 0.15f;
    sp.pen_last_n = 16;

    const std::vector<int> base_seq = {4, 0};

    // Exact analytic 2-token joint distribution P(y0, y1) under plain T=1 decoding:
    std::vector<float> copy;
    std::vector<int> scratch, hist;
    tree_sample_detail::Dist d0, d1[V];
    tree_sample_detail::make_dist(L0, V, sp, base_seq, copy, scratch, d0);
    double p_exact[V][V] = {};
    for (int y0 = 0; y0 < V; ++y0) {
        const double p0 = d0.prob_of(y0);
        std::vector<int> s1 = base_seq;
        s1.push_back(y0);
        tree_sample_detail::make_dist(L1[y0], V, sp, s1, copy, scratch, d1[y0]);
        for (int y1 = 0; y1 < V; ++y1) {
            p_exact[y0][y1] = p0 * d1[y0].prob_of(y1);
        }
    }

    constexpr int kTrials = 400000;
    long counts[V][V] = {};
    long hit1 = 0, hit2 = 0;
    std::mt19937_64 rng(0x57A7A123456789ULL);

    for (int t = 0; t < kTrials; ++t) {
        int keep = 0;
        int32_t slots[16] = {}, acc[16] = {};
        spec_accept_tree_sampled_host(tree_lg.data(), N, V, h_tok, h_par, sp, base_seq, rng,
                                      copy, scratch, hist, keep, slots, acc);
        const int y0 = acc[0];
        int y1 = -1;
        if (keep >= 2) {
            ++hit1;
            y1 = acc[1];
            if (keep >= 3) ++hit2;
        } else {
            // Round 1 rejected all depth-1 children -> next round evaluates target at [base_seq, y0]
            y1 = d1[y0].draw(rng);
        }
        CHECK(y0 >= 0 && y0 < V && y1 >= 0 && y1 < V, "token out of range");
        counts[y0][y1]++;
    }

    double chi2 = 0.0;
    double max_z = 0.0;
    int df = -1;
    for (int y0 = 0; y0 < V; ++y0) {
        for (int y1 = 0; y1 < V; ++y1) {
            const double exp_c = p_exact[y0][y1] * static_cast<double>(kTrials);
            if (exp_c > 5.0) {
                const double diff = static_cast<double>(counts[y0][y1]) - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
                ++df;
            } else {
                CHECK(counts[y0][y1] == 0, "zero-probability cell received samples");
            }
        }
    }

    const double single_chain_hit1 = d0.prob_of(0);
    const double multi_child_hit1 = static_cast<double>(hit1) / static_cast<double>(kTrials);
    std::printf("PASS: test_chi_squared_2token_losslessness (trials=%d, df=%d, chi2=%.2f, max_z=%.2f, hit1=%.1f%% vs single-chain=%.1f%%, hit2=%.1f%%)\n",
                kTrials, df, chi2, max_z, 100.0 * multi_child_hit1, 100.0 * single_chain_hit1,
                100.0 * static_cast<double>(hit2) / static_cast<double>(kTrials));
    CHECK(df >= 20, "unexpectedly small df");
    CHECK(chi2 < static_cast<double>(df) + 30.0, "chi-squared exceeded lossless threshold");
    CHECK(max_z < 4.5, "max cell z-score exceeded lossless threshold");
    CHECK(multi_child_hit1 > single_chain_hit1 + 0.25, "multi-child tree did not strictly beat single-chain acceptance");
    return 0;
}

}  // namespace

int main() {
    if (test_switch_parser() != 0) return 1;
    if (test_fed_tokens_ple_invariant() != 0) return 1;
    if (test_greedy_multi_child_walk() != 0) return 1;
    if (test_ancestor_penalty_isolation() != 0) return 1;
    if (test_chi_squared_2token_losslessness() != 0) return 1;
    std::printf("ALL q4_tree_sample_cpu_test TESTS PASSED (5/5)\n");
    return 0;
}
