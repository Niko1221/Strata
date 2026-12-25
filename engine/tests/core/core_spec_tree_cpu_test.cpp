// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/core/core_spec_tree_cpu_test.cpp - Pure-CPU unit tests & 400K-trial stochastic
// losslessness proof for core hybrid spine+tree speculative decoding (`core_spec_tree.hpp`).

#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/spec/core_spec_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_config_parser() {
    using strata::spec::CoreSpecTreeConfig;
    // Default OFF
    {
        const auto c = CoreSpecTreeConfig::resolve(-1, nullptr, nullptr);
        check(!c.enabled(), "default config must be OFF");
        check(c.effective_max_nodes(8) == 0, "default OFF max_nodes == 0");
        check(c.adaptive, "default adaptive == true");
    }
    // Env off / auto / explicit
    {
        const auto c0 = CoreSpecTreeConfig::resolve(-1, "0", nullptr);
        check(!c0.enabled(), "env 0 is OFF");
        const auto c_off = CoreSpecTreeConfig::resolve(-1, "off", nullptr);
        check(!c_off.enabled(), "env off is OFF");
        const auto c_on = CoreSpecTreeConfig::resolve(-1, "1", nullptr);
        check(c_on.enabled() && c_on.mode == 1, "env 1 is auto ON");
        check(c_on.effective_max_nodes(8) == 8, "auto on W=8 clamps to 8");
        check(c_on.effective_max_nodes(16) == 8, "auto on W=16 defaults to 8 (VRAM-safe)");
        const auto c_16 = CoreSpecTreeConfig::resolve(-1, "16", "0");
        check(c_16.enabled() && c_16.effective_max_nodes(16) == 16 && !c_16.adaptive, "env 16 + adapt=0");
        check(c_16.effective_max_nodes(8) == 8, "env 16 clamped to 8 on W=8 build");
    }
    // CLI overrides env
    {
        const auto c_cli_off = CoreSpecTreeConfig::resolve(0, "16", nullptr);
        check(!c_cli_off.enabled(), "CLI 0 overrides env 16");
        const auto c_cli_14 = CoreSpecTreeConfig::resolve(14, "0", nullptr);
        check(c_cli_14.enabled() && c_cli_14.effective_max_nodes(16) == 14, "CLI 14 overrides env 0");
    }
    std::printf("PASS test_config_parser\n");
}

void verify_tree_invariants(const strata::spec::TreePlan16& t, int max_nodes) {
    check(t.T >= 1 && t.T <= max_nodes, "tree size in [1, max_nodes]");
    check(t.parent[0] == -1 && t.depth[0] == 0 && t.anc_mask[0] == 0u, "root invariants");
    for (int u = 1; u < t.T; ++u) {
        const int p = t.parent[u];
        check(p >= 0 && p < u, "topological parent < u");
        check(t.depth[u] == t.depth[p] + 1, "depth == parent depth + 1");
        check(t.anc_mask[u] == (t.anc_mask[p] | (1u << p)), "anc_mask exact");
        check(t.reach[u] > 0.0f && t.reach[u] <= 1.0f, "reach in (0, 1]");
        for (int v = 1; v < u; ++v) {
            if (t.parent[v] == p) {
                check(t.tok[v] != t.tok[u], "distinct sibling tokens under same parent");
            }
        }
    }
}

void test_hybrid_tree_builder_and_postfork_graft() {
    using namespace strata::spec;

    // 1) Locked-confidence spine stays strictly linear (zero wasted fork slots)
    {
        const int32_t t4[4 * 4] = {
            10, 11, 12, 13,
            20, 21, 22, 23,
            30, 31, 32, 33,
            40, 41, 42, 43
        };
        const float p4[4 * 4] = {
            0.97f, 0.01f, 0.01f, 0.01f,
            0.96f, 0.02f, 0.01f, 0.01f,
            0.95f, 0.02f, 0.02f, 0.01f,
            0.94f, 0.03f, 0.02f, 0.01f
        };
        TreePlan16 plan{};
        build_core_mtp_spec_tree(1, 4, t4, p4, 12, false, nullptr, nullptr, plan);
        verify_tree_invariants(plan, 12);
        check(plan.T == 5 && plan.is_linear_prefix(plan.T), "high-confidence spine stays strictly linear");
    }

    // 2) Uncertain depth-1 step + multi-token suffix grafting OFF a forked runner-up node!
    {
        const int32_t t4[3 * 4] = {
            100, 200, 300, 400,
            101, 102, 103, 104,
            105, 106, 107, 108
        };
        const float p4[3 * 4] = {
            0.52f, 0.34f, 0.09f, 0.05f,
            0.70f, 0.18f, 0.08f, 0.04f,
            0.65f, 0.20f, 0.10f, 0.05f
        };
        // Prober matches the runner-up token 200 and predicts a 4-token span [201, 202, 203, 204]!
        auto prober = [](const int32_t* pfx, int plen, int max_k, int32_t* out, int& ml) -> int {
            if (plen == 1 && pfx[0] == 200) {
                const int32_t span[4] = {201, 202, 203, 204};
                const int k = std::min(4, max_k);
                for (int i = 0; i < k; ++i) out[i] = span[i];
                ml = 6;
                return k;
            }
            ml = 0;
            return 0;
        };
        TreePlan16 plan{};
        CoreTreeStochMeta meta{};
        build_core_mtp_spec_tree_with_graft(7, 3, t4, p4, 12, false, nullptr, nullptr, prober, plan, &meta);
        verify_tree_invariants(plan, 12);
        check(!plan.is_linear_prefix(plan.T), "uncertain step branches");

        // Verify the runner-up 200 AND its grafted chain 201->202->203 were planted in the tree!
        int u200 = -1, u201 = -1, u202 = -1, u203 = -1;
        for (int u = 1; u < plan.T; ++u) {
            if (plan.parent[u] == 0 && plan.tok[u] == 200) u200 = u;
        }
        check(u200 > 0, "runner-up fork 200 planted under root");
        for (int u = 1; u < plan.T; ++u) {
            if (plan.parent[u] == u200 && plan.tok[u] == 201) u201 = u;
        }
        check(u201 > u200, "post-fork suffix token 201 grafted under 200");
        for (int u = 1; u < plan.T; ++u) {
            if (plan.parent[u] == u201 && plan.tok[u] == 202) u202 = u;
        }
        check(u202 > u201, "post-fork suffix token 202 grafted under 201");
        for (int u = 1; u < plan.T; ++u) {
            if (plan.parent[u] == u202 && plan.tok[u] == 203) u203 = u;
        }
        check(u203 > u202, "post-fork suffix token 203 grafted under 202");

        // Walk down the forked suffix branch and verify exact path + emitted tokens
        int32_t ver_out[TreePlan16::kMaxT] = {};
        for (int i = 0; i < plan.T; ++i) ver_out[i] = 9999;
        ver_out[0] = 200;
        ver_out[u200] = 201;
        ver_out[u201] = 202;
        ver_out[u202] = 203;
        ver_out[u203] = 777;
        int32_t path[TreePlan16::kMaxT] = {}, emitted[TreePlan16::kMaxT] = {};
        const int a = walk_core_spec_tree(plan, plan.T, ver_out, path, emitted);
        check(a == 4, "accepted 4 tokens along forked suffix branch");
        check(path[0] == 0 && path[1] == u200 && path[2] == u201 && path[3] == u202 && path[4] == u203,
              "exact non-linear winning path");
        check(emitted[0] == 200 && emitted[1] == 201 && emitted[2] == 202 && emitted[3] == 203 && emitted[4] == 777,
              "exact emitted tokens including bonus token");
    }

    // 3) Probabilistic primary draw populates CoreTreeStochMeta cleanly
    {
        const int32_t t4[2 * 4] = {10, 20, 30, 40, 50, 60, 70, 80};
        const float p4[2 * 4] = {0.40f, 0.35f, 0.15f, 0.10f, 0.50f, 0.30f, 0.15f, 0.05f};
        const int32_t drawn[2] = {20, 60};
        TreePlan16 plan{};
        CoreTreeStochMeta meta{};
        build_core_mtp_spec_tree(5, 2, t4, p4, 10, true, nullptr, drawn, plan, &meta);
        verify_tree_invariants(plan, 10);
        check(meta.drawn_tok[0] == 20 && meta.q_row_idx[0] == 0, "root stoch meta matches drawn[0]");
        int u20 = -1;
        for (int u = 1; u < plan.T; ++u)
            if (plan.parent[u] == 0 && plan.tok[u] == 20) u20 = u;
        check(u20 > 0 && meta.drawn_tok[u20] == 60 && meta.q_row_idx[u20] == 1, "child stoch meta matches drawn[1]");
        for (int u = 1; u < plan.T; ++u) {
            if (u != u20) check(meta.drawn_tok[u] == -1 && meta.q_row_idx[u] == -1, "non-chain siblings have no draw");
        }
    }

    std::printf("PASS test_hybrid_tree_builder_and_postfork_graft\n");
}

void test_tree_penalty_rows_isolation() {
    using namespace strata::spec;
    // Tree: 0(tok=50) -> 1(tok=60) -> 3(tok=70); 0 -> 2(tok=80) -> 4(tok=90)
    TreePlan16 t{};
    t.T = 5;
    t.tok[0] = 50; t.parent[0] = -1; t.depth[0] = 0;
    t.tok[1] = 60; t.parent[1] = 0;  t.depth[1] = 1;
    t.tok[2] = 80; t.parent[2] = 0;  t.depth[2] = 1;
    t.tok[3] = 70; t.parent[3] = 1;  t.depth[3] = 2;
    t.tok[4] = 90; t.parent[4] = 2;  t.depth[4] = 2;

    const int32_t consumed[3] = {10, 20, 30};
    constexpr int H = 4;
    int32_t out[5 * H] = {};
    tree_penalty_rows(consumed, 3, t, 5, H, out);

    // Row 0: [10, 20, 30, 50]
    const int32_t exp0[H] = {10, 20, 30, 50};
    // Row 1: [20, 30, 50, 60]
    const int32_t exp1[H] = {20, 30, 50, 60};
    // Row 2: [20, 30, 50, 80] (must NOT contain sibling 60!)
    const int32_t exp2[H] = {20, 30, 50, 80};
    // Row 3: [30, 50, 60, 70] (must NOT contain 80 or 90!)
    const int32_t exp3[H] = {30, 50, 60, 70};
    // Row 4: [30, 50, 80, 90] (must NOT contain 60 or 70!)
    const int32_t exp4[H] = {30, 50, 80, 90};
    const int32_t* exps[5] = {exp0, exp1, exp2, exp3, exp4};
    for (int u = 0; u < 5; ++u) {
        for (int j = 0; j < H; ++j) {
            check(out[u * H + j] == exps[u][j], "tree_penalty_rows exact ancestor-path isolation");
        }
    }

    // Short history left-padding with -1
    int32_t short_out[5 * 6] = {};
    tree_penalty_rows(consumed, 1, t, 5, 6, short_out);
    // Row 2: [-1, -1, -1, 10, 50, 80]
    const int32_t exp_short2[6] = {-1, -1, -1, 10, 50, 80};
    for (int j = 0; j < 6; ++j) {
        check(short_out[2 * 6 + j] == exp_short2[j], "tree_penalty_rows left-pad -1");
    }

    // Matches strata::kernels::penalty_rows identically on a linear chain
    TreePlan16 lin{};
    lin.T = 4;
    const int32_t ltok[4] = {50, 60, 70, 80};
    for (int i = 0; i < 4; ++i) { lin.tok[i] = ltok[i]; lin.parent[i] = i - 1; lin.depth[i] = i; }
    int32_t r_tree[4 * H] = {}, r_lin[4 * H] = {};
    tree_penalty_rows(consumed, 3, lin, 4, H, r_tree);
    strata::kernels::penalty_rows(consumed, 3, ltok, 4, H, r_lin);
    for (int i = 0; i < 4 * H; ++i) {
        check(r_tree[i] == r_lin[i], "tree_penalty_rows == penalty_rows on linear chain");
    }
    std::printf("PASS test_tree_penalty_rows_isolation\n");
}

void test_stochastic_losslessness_400k_chi2() {
    using namespace strata::spec;
    using namespace strata::core;

    // 6-token vocabulary {0..5}, 2-token joint distribution (36 outcomes, df = 35).
    constexpr int V = 6;
    constexpr int kTrials = 400000;
    const int32_t ids[V] = {0, 1, 2, 3, 4, 5};
    const double p0[V] = {0.32, 0.24, 0.18, 0.12, 0.09, 0.05};
    const double p1[V][V] = {
        {0.10, 0.35, 0.20, 0.15, 0.12, 0.08},
        {0.25, 0.10, 0.30, 0.15, 0.12, 0.08},
        {0.15, 0.20, 0.10, 0.30, 0.15, 0.10},
        {0.20, 0.15, 0.25, 0.10, 0.20, 0.10},
        {0.12, 0.28, 0.15, 0.20, 0.10, 0.15},
        {0.30, 0.15, 0.15, 0.15, 0.15, 0.10},
    };
    // Deliberately mismatched draft distributions q0 and q1 for Leviathan rejection sampling!
    const float q0_f[V] = {0.42f, 0.14f, 0.22f, 0.08f, 0.10f, 0.04f};
    const float q1_f[V][V] = {
        {0.18f, 0.25f, 0.25f, 0.12f, 0.10f, 0.10f},
        {0.18f, 0.16f, 0.22f, 0.20f, 0.14f, 0.10f},
        {0.22f, 0.14f, 0.16f, 0.22f, 0.16f, 0.10f},
        {0.14f, 0.22f, 0.18f, 0.16f, 0.18f, 0.12f},
        {0.18f, 0.20f, 0.18f, 0.18f, 0.14f, 0.12f},
        {0.20f, 0.20f, 0.18f, 0.16f, 0.14f, 0.12f},
    };

    auto run_mode = [&](bool use_leviathan, const char* label) {
        std::mt19937_64 rng(use_leviathan ? 0xC0FFEE123456ULL : 0xBEEF98765432ULL);
        std::uniform_real_distribution<float> U(0.0f, 1.0f);
        int64_t counts[V][V] = {};
        int64_t hit1 = 0, hit2 = 0;

        for (int tr = 0; tr < kTrials; ++tr) {
            // Build a 6-node branched tree:
            //   root 0 -> child 1 (drawn d0 in Leviathan, or top-1=0 in multi-child)
            //          -> child 2, 3 (deterministic fallback/runner-up siblings distinct from child 1)
            //   child 1 -> child 4 (drawn d1 in Leviathan, or top-1 under child 1)
            //   child 2 -> child 5 (suffix-echo token under fallback sibling!)
            TreePlan16 tree{};
            CoreTreeStochMeta meta{};
            tree.tok[0] = 0; tree.parent[0] = -1; tree.depth[0] = 0;
            int32_t d0 = -1, d1 = -1;
            if (use_leviathan) {
                const float u = U(rng);
                float cum = 0.0f;
                d0 = V - 1;
                for (int i = 0; i < V; ++i) { cum += q0_f[i]; if (u < cum) { d0 = i; break; } }
                const float u2 = U(rng);
                float cum2 = 0.0f;
                d1 = V - 1;
                for (int i = 0; i < V; ++i) { cum2 += q1_f[d0][i]; if (u2 < cum2) { d1 = i; break; } }
            }
            const int32_t c1 = use_leviathan ? d0 : 0;
            int32_t c2 = (c1 == 1) ? 0 : 1;
            int32_t c3 = 2;
            while (c3 == c1 || c3 == c2) c3 = (c3 + 1) % V;
            const int32_t c4 = use_leviathan ? d1 : ((c1 + 1) % V);
            const int32_t c5 = (c2 + 2) % V; // suffix-echo graft off fallback child c2

            tree.T = 6;
            tree.tok[1] = c1; tree.parent[1] = 0; tree.depth[1] = 1;
            tree.tok[2] = c2; tree.parent[2] = 0; tree.depth[2] = 1;
            tree.tok[3] = c3; tree.parent[3] = 0; tree.depth[3] = 1;
            tree.tok[4] = c4; tree.parent[4] = 1; tree.depth[4] = 2;
            tree.tok[5] = c5; tree.parent[5] = 2; tree.depth[5] = 2;
            meta.reset(6);
            for (int u = 0; u < 6; ++u) meta.depth[u] = tree.depth[u];
            if (use_leviathan) {
                meta.drawn_tok[0] = d0; meta.q_row_idx[0] = 0;
                meta.drawn_tok[1] = d1; meta.q_row_idx[1] = 1;
            }

            // Target verification at every tree node
            int32_t ver_out[6] = {};
            if (meta.drawn_tok[0] >= 0) {
                ver_out[0] = spec_verify_row(SpecP{ids, p0, V}, meta.drawn_tok[0], SpecQ{ids, q0_f, V}, U(rng), U(rng)).token;
            } else {
                ver_out[0] = spec_sample(SpecP{ids, p0, V}, U(rng));
            }
            for (int u = 1; u <= 3; ++u) {
                const int tok_u = tree.tok[u];
                if (meta.drawn_tok[u] >= 0) {
                    ver_out[u] = spec_verify_row(SpecP{ids, p1[tok_u], V}, meta.drawn_tok[u],
                                                 SpecQ{ids, q1_f[tok_u], V}, U(rng), U(rng)).token;
                } else {
                    ver_out[u] = spec_sample(SpecP{ids, p1[tok_u], V}, U(rng));
                }
            }
            ver_out[4] = 0;
            ver_out[5] = 0;

            int32_t path[6] = {}, emitted[6] = {};
            const int a = walk_core_spec_tree(tree, 6, ver_out, path, emitted);
            const int y0 = emitted[0];
            int y1 = 0;
            if (a >= 1) {
                ++hit1;
                y1 = emitted[1];
                if (a >= 2) ++hit2;
            } else {
                // Missed at root: plain autoregressive second step from p1[y0]
                y1 = spec_sample(SpecP{ids, p1[y0], V}, U(rng));
            }
            ++counts[y0][y1];
        }

        double chi2 = 0.0, max_z = 0.0;
        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < V; ++j) {
                const double exp_c = (double) kTrials * p0[i] * p1[i][j];
                const double diff = (double) counts[i][j] - exp_c;
                chi2 += (diff * diff) / exp_c;
                max_z = std::max(max_z, std::abs(diff) / std::sqrt(exp_c));
            }
        }
        std::printf("  [%s] 400K-trial 2-tok joint: df=35 chi2=%.2f max_z=%.2f hit1=%.1f%% hit2=%.1f%%\n",
                    label, chi2, max_z, 100.0 * hit1 / kTrials, 100.0 * hit2 / kTrials);
        check(chi2 < 75.0 && max_z < 4.2, "400K chi-squared losslessness test within 4.2 sigma");
    };

    run_mode(false, "multi-child-exact");
    run_mode(true, "leviathan-tree-reject");

    // End-to-end builder + policy losslessness test on the tight-cap counterexample:
    // cap = 3, p = q = [0.5, 0.3, 0.2] on {0, 1, 2}. Verifies `build_core_mtp_spec_tree_with_graft`
    // pins drawn_primary[0] and keeps Leviathan verification unbiased even for tail draws (d0 = 2)!
    {
        std::mt19937_64 rng(0xFEEDFACE1234ULL);
        std::uniform_real_distribution<float> U(0.0f, 1.0f);
        const double p3[3] = {0.50, 0.30, 0.20};
        const float q3[3] = {0.50f, 0.30f, 0.20f};
        const int32_t ids3[3] = {0, 1, 2};
        const int32_t t4[4] = {0, 1, 2, -1};
        const float p4[4] = {0.50f, 0.30f, 0.20f, 0.0f};
        int64_t cnt3[3] = {};
        CoreSpecTreePolicy pol{};
        constexpr int kN3 = 400000;
        for (int tr = 0; tr < kN3; ++tr) {
            const float u = U(rng);
            const int32_t d0 = (u < 0.50f) ? 0 : ((u < 0.80f) ? 1 : 2);
            const int32_t drawn[1] = {d0};
            TreePlan16 tp{};
            CoreTreeStochMeta meta{};
            build_core_mtp_spec_tree(99, 1, t4, p4, /*max_nodes=*/3, /*sampled_mode=*/true,
                                     nullptr, drawn, tp, &meta);
            check(tp.T >= 2 && tp.tok[1] == d0 && meta.drawn_tok[0] == d0 && meta.q_row_idx[0] == 0,
                  "builder pins drawn_primary[0] at cap=3");
            const auto ch = pol.decide(tp, 3, p4, 2, false, true, /*is_prob_req=*/true);
            check(!ch.use_linear_from_tree, "is_prob_req never suppresses spec_q via use_linear_from_tree");
            const int32_t y = spec_verify_row(SpecP{ids3, p3, 3}, meta.drawn_tok[0], SpecQ{ids3, q3, 3}, U(rng), U(rng)).token;
            ++cnt3[y];
        }
        double chi2_3 = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double exp = (double) kN3 * p3[i];
            const double diff = (double) cnt3[i] - exp;
            chi2_3 += diff * diff / exp;
        }
        std::printf("  [builder-end2end-cap3] 400K-trial: df=2 chi2=%.2f counts=[%lld,%lld,%lld]\n",
                    chi2_3, (long long) cnt3[0], (long long) cnt3[1], (long long) cnt3[2]);
        check(chi2_3 < 15.0, "end-to-end builder+policy cap=3 Leviathan chi2 unbiased");
    }
    std::printf("PASS test_stochastic_losslessness_400k_chi2\n");
}

void test_adaptive_policy_and_multislot_safety() {
    using namespace strata::spec;
    CoreSpecTreePolicy pol{};

    // 1) Pure copy-edit (linear suffix T=8 at high confidence) stays linear (no regression!)
    {
        TreePlan16 tree{};
        tree.T = 6;
        tree.tok[0] = 1; tree.parent[0] = -1; tree.depth[0] = 0; tree.reach[0] = 1.0f;
        tree.tok[1] = 2; tree.parent[1] = 0;  tree.depth[1] = 1; tree.reach[1] = 0.90f;
        tree.tok[2] = 3; tree.parent[2] = 1;  tree.depth[2] = 2; tree.reach[2] = 0.80f;
        tree.tok[3] = 4; tree.parent[3] = 0;  tree.depth[3] = 1; tree.reach[3] = 0.08f; // tiny fork
        tree.tok[4] = 5; tree.parent[4] = 2;  tree.depth[4] = 3; tree.reach[4] = 0.70f;
        tree.tok[5] = 6; tree.parent[5] = 4;  tree.depth[5] = 4; tree.reach[5] = 0.60f;
        const float lin_p[8] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const auto ch = pol.decide(tree, 12, lin_p, 8, /*strong_copy_sfx=*/true, /*adaptive=*/true);
        check(!ch.use_tree, "pure copy-edit stays on fast linear suffix path");
    }

    // 2) Uncertain prose/sampled step with strong runner-up + post-fork suffix graft switches to tree!
    {
        TreePlan16 tree{};
        tree.T = 8;
        tree.tok[0] = 1; tree.parent[0] = -1; tree.depth[0] = 0; tree.reach[0] = 1.0f;
        tree.tok[1] = 10; tree.parent[1] = 0; tree.depth[1] = 1; tree.reach[1] = 0.48f;
        tree.tok[2] = 20; tree.parent[2] = 0; tree.depth[2] = 1; tree.reach[2] = 0.36f;
        tree.tok[3] = 21; tree.parent[3] = 2; tree.depth[3] = 2; tree.reach[3] = 0.30f;
        tree.tok[4] = 11; tree.parent[4] = 1; tree.depth[4] = 2; tree.reach[4] = 0.28f;
        tree.tok[5] = 22; tree.parent[5] = 3; tree.depth[5] = 3; tree.reach[5] = 0.24f;
        tree.tok[6] = 30; tree.parent[6] = 0; tree.depth[6] = 1; tree.reach[6] = 0.14f;
        tree.tok[7] = 12; tree.parent[7] = 4; tree.depth[7] = 3; tree.reach[7] = 0.12f;
        const float lin_p[4] = {0.48f, 0.58f, 0.43f, 0.20f};
        const auto ch = pol.decide(tree, 12, lin_p, 4, /*strong_copy_sfx=*/false, /*adaptive=*/true);
        check(ch.use_tree && ch.T_tree >= 4, "uncertain step with strong fork+suffix switches to tree");
    }

    // 3) Extended strictly-linear spine routes through zero-overhead native linear path!
    {
        TreePlan16 tree{};
        tree.T = 8;
        tree.tok[0] = 1; tree.parent[0] = -1; tree.depth[0] = 0; tree.reach[0] = 1.0f;
        float r = 1.0f;
        for (int u = 1; u < 8; ++u) {
            r *= 0.90f;
            tree.tok[u] = u + 10;
            tree.parent[u] = u - 1;
            tree.depth[u] = u;
            tree.reach[u] = r;
        }
        const float lin_p[3] = {0.90f, 0.90f, 0.90f};
        const auto ch = pol.decide(tree, 12, lin_p, 3, false, true);
        check(!ch.use_tree && ch.use_linear_from_tree && ch.T_tree > 3,
              "extended linear spine uses zero-overhead native linear path");
    }

    // 4) Spike rejection & steep-slope Volta-style online regression in observe_round
    {
        pol.observe_round(6, 10.0, 3, 3.0, true);
        const double before = pol.ms_tree[6];
        pol.observe_round(6, 45.0, 3, 3.0, true); // graph capture spike
        check(std::abs(pol.ms_tree[6] - before) < 1e-9, "capture spike rejected from latency EWMA");

        CoreSpecTreePolicy steep{};
        // Simulate a steep-slope GPU (~1.55 ms/row, +0.9 ms tree overhead): T=2 -> 11.5ms, T=3 -> 13.05ms
        for (int i = 0; i < 4; ++i) {
            steep.observe_round(2, 11.5, 1, 1.0, false);
            steep.observe_round(3, 13.05, 2, 2.0, false);
        }
        check(steep.est_lin(5) > steep.est_lin(3) + 2.5, "steep linear slope extrapolates unobserved T=5 accurately");
        check(steep.est_tree(5) > steep.est_lin(5) + 0.5, "unobserved T=5 tree never priced below T=5 linear");
        // Verify T=3 2-way fork bucket is allowed when runner-up beats T=3 linear
        TreePlan16 t3{};
        t3.T = 3;
        t3.tok[0] = 1; t3.parent[0] = -1; t3.depth[0] = 0; t3.reach[0] = 1.0f;
        t3.tok[1] = 10; t3.parent[1] = 0; t3.depth[1] = 1; t3.reach[1] = 0.45f;
        t3.tok[2] = 20; t3.parent[2] = 0; t3.depth[2] = 1; t3.reach[2] = 0.42f;
        const float lp2[2] = {0.45f, 0.20f};
        const auto c3 = steep.decide(t3, 8, lp2, 3, false, true);
        check(c3.use_tree && c3.T_tree == 3, "steep-slope GPU picks crisp T=3 2-way fork when profitable");
    }

    // 5) Multi-slot safety invariant
    check(core_spec_tree_slot_safe(true, false, false), "solo GEN safe");
    check(!core_spec_tree_slot_safe(true, true, false), "batch_direct_slot blocked");
    check(!core_spec_tree_slot_safe(true, false, true), "BGEN batch_step blocked");
    check(!core_spec_tree_slot_safe(false, false, false), "disabled stays off");

    std::printf("PASS test_adaptive_policy_and_multislot_safety\n");
}

void test_spec_stats_invariants() {
    using namespace strata::spec;
    CoreSpecStats st{};
    check(!CoreSpecStats::env_enabled(nullptr) && !CoreSpecStats::env_enabled("0"), "STRATA_SPEC_STATS default OFF");
    check(CoreSpecStats::env_enabled("1"), "STRATA_SPEC_STATS=1 enabled");

    // Round 1: linear MTP round (T=4, a=2)
    st.observe(4, 2, false, false, nullptr, nullptr, nullptr, 0.85f);
    // Round 2: linear suffix round (T=8, a=6)
    st.observe(8, 6, false, true, nullptr, nullptr, nullptr, 0.92f);
    // Round 3: tree round with runner-up fork rescue + post-fork suffix graft!
    const int32_t t4[2 * 4] = {100, 200, 300, 400, 101, 102, 103, 104};
    const float p4[2 * 4] = {0.50f, 0.35f, 0.10f, 0.05f, 0.70f, 0.15f, 0.10f, 0.05f};
    auto prober = [](const int32_t* pfx, int plen, int max_k, int32_t* out, int& ml) -> int {
        if (plen == 1 && pfx[0] == 200) {
            const int32_t sp[3] = {201, 202, 203};
            const int k = std::min(3, max_k);
            for (int i = 0; i < k; ++i) out[i] = sp[i];
            ml = 6;
            return k;
        }
        ml = 0;
        return 0;
    };
    TreePlan16 plan{};
    CoreTreeStochMeta meta{};
    build_core_mtp_spec_tree_with_graft(7, 2, t4, p4, 12, false, nullptr, nullptr, prober, plan, &meta);
    int u200 = -1, u201 = -1, u202 = -1;
    for (int u = 1; u < plan.T; ++u) if (plan.parent[u] == 0 && plan.tok[u] == 200) u200 = u;
    for (int u = 1; u < plan.T; ++u) if (plan.parent[u] == u200 && plan.tok[u] == 201) u201 = u;
    for (int u = 1; u < plan.T; ++u) if (plan.parent[u] == u201 && plan.tok[u] == 202) u202 = u;
    check(u200 > 0 && u201 > u200 && u202 > u201, "stats test found fork + post-fork graft nodes");
    const int32_t path3[4] = {0, u200, u201, u202};
    st.observe(plan.T, 3, true, false, &plan, &meta, path3, 0.50f);
    // Round 4: tree round miss at root (a=0)
    const int32_t path4[1] = {0};
    st.observe(plan.T, 0, true, false, &plan, &meta, path4, 0.30f);

    // Core accounting invariants (standard telemetry contract)
    check(st.verify_rounds == 4, "verify_rounds == 4");
    check(st.linear_rounds + st.tree_rounds == st.verify_rounds, "linear_rounds + tree_rounds == verify_rounds");
    check(st.draft_tokens_accepted == 2 + 6 + 3 + 0, "draft_tokens_accepted == 11");
    check(st.primary_spine_accepted + st.fork_branch_accepted == st.draft_tokens_accepted,
          "primary_spine_accepted + fork_branch_accepted == draft_tokens_accepted");
    check(st.accepted_mtp + st.accepted_suffix_spine + st.accepted_post_fork_suffix_graft == st.draft_tokens_accepted,
          "source attribution sums exactly to draft_tokens_accepted");
    check(st.fork_rescue_rounds == 1 && st.fork_rescue_bonus_tokens == 3, "fork rescue round + 3 bonus tokens");
    check(st.accepted_post_fork_suffix_graft == 2, "2 accepted post-fork suffix graft tokens (201, 202)");
    check(st.accepted_suffix_spine == 6, "6 accepted suffix spine tokens");
    check(st.accepted_mtp == 3, "3 accepted mtp tokens (2 linear + 1 fork 200)");

    int64_t sh_sum = 0, rh_sum = 0;
    for (int i = 0; i < CoreSpecStats::kStreakBuckets; ++i) sh_sum += st.streak_hist[i];
    for (int i = 0; i <= CoreSpecStats::kRejectCap; ++i) rh_sum += st.reject_depth_hist[i];
    check(sh_sum == st.verify_rounds, "streak_hist sum == verify_rounds");
    check(rh_sum == st.verify_rounds, "reject_depth_hist sum == verify_rounds");
    check(st.max_accept_streak == 6 && st.streak_quantile(0.50) == 2 && st.streak_quantile(0.90) == 6,
          "streak quantiles exact");
    check(st.top1_prob_acc_n == 3 && st.top1_prob_rej_n == 1, "confidence calibration counts exact");

    char jbuf[2048];
    const int n = st.format_json(jbuf, sizeof jbuf, 1.2, 6.5, 0.4, 185.0, 22.0);
    check(n > 100 && std::strstr(jbuf, "\"fork_rescue_rounds\":1") != nullptr &&
          std::strstr(jbuf, "\"accepted_post_fork_suffix_graft\":2") != nullptr,
          "JSON format emits exact telemetry keys");

    std::printf("PASS test_spec_stats_invariants\n");
}

}  // namespace

int main() {
    test_config_parser();
    test_hybrid_tree_builder_and_postfork_graft();
    test_tree_penalty_rows_isolation();
    test_stochastic_losslessness_400k_chi2();
    test_adaptive_policy_and_multislot_safety();
    test_spec_stats_invariants();
    if (g_fail != 0) {
        std::fprintf(stderr, "core_spec_tree_cpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL core_spec_tree_cpu_test PASSED\n");
    return 0;
}
