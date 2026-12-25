// engine/src/inkling2/ink_spec_tree_cpu_test.cpp - Pure-CPU unit tests for ink_spec_tree.h
// (Config, SuffixMatcher, Hybrid DFlash-2 & DSpark Tree Builders, 400K-trial Chi-Squared Losslessness, Telemetry Contract)
// MIT License - Copyright (c) 2026 Strata contributors

#include "ink_spec_tree.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ink2;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_fails;                                                                    \
        }                                                                                 \
    } while (0)

static void test_config() {
    InkSpecTreeConfig c0 = InkSpecTreeConfig::resolve(0, false);
    CHECK(!c0.enabled() && c0.max_nodes() == 0, "default draft_tree=0 must be OFF");

    InkSpecTreeConfig c1 = InkSpecTreeConfig::resolve(1, true);
    CHECK(c1.enabled() && c1.max_nodes() == kInkHybridDefaultBudget && c1.spec_stats, "draft_tree=1 auto budget 16 + stats");

    InkSpecTreeConfig c2 = InkSpecTreeConfig::resolve(12, false);
    CHECK(c2.enabled() && c2.max_nodes() == 12, "explicit draft_tree=12");

    InkSpecTreeConfig c3 = InkSpecTreeConfig::resolve(99, false);
    CHECK(c3.enabled() && c3.max_nodes() == kInkHybridMaxDraftNodes, "draft_tree clamps to 24");
}

static void test_suffix_matcher_and_root_pld() {
    InkSuffixMatcher m;
    // Build a prompt with a repeated structured block, then a generated block with its own continuation
    std::vector<int32_t> prompt;
    for (int i = 0; i < 40; ++i) prompt.push_back(1000 + i);
    // Pattern A in prompt at positions 10..25: 1010, 1011, 1012, 1013, 1014, 1015, ...
    m.sync_tokens(0, prompt.data(), (int)prompt.size());
    m.begin_request((int)prompt.size());
    CHECK(m.gen_start_pos() == 40, "gen_start_pos set to prompt end");

    // Append generated tokens echoing 1010..1014 -> prompt zone should match 1015..1025
    int32_t gen_echo[5] = {1010, 1011, 1012, 1013, 1014};
    for (int i = 0; i < 5; ++i) m.set_anchor_token(40 + i, gen_echo[i]);
    int32_t cont[16] = {};
    int match_n = 0;
    bool from_gen = true;
    int nc = m.find_continuation(gen_echo, 5, 44, 3, 4, 12, cont, &match_n, &from_gen);
    CHECK(nc >= 10 && match_n == 5 && !from_gen, "prompt-zone 5-gram match found");
    CHECK(cont[0] == 1015 && cont[1] == 1016 && cont[5] == 1020, "prompt-zone continuation exact");

    // Now test build_root_suffix_plan: after sustained verbatim hits (pld_consec_hits >= 2) and 7-gram prompt copy
    int32_t gen_echo7[7] = {1008, 1009, 1010, 1011, 1012, 1013, 1014};
    for (int i = 0; i < 7; ++i) m.set_anchor_token(40 + i, gen_echo7[i]);
    InkVerifyCostModel cost;
    cost.determ = true;
    cost.ema_neural_rate = 0.16;
    cost.pld_consec_hits = 3;
    InkHybridPlan plan{};
    int32_t first_c = -1;
    bool fg = false;
    bool ok = build_root_suffix_plan(m, cost, 1014, 46, 16, 15, false, plan, first_c, fg);
    CHECK(ok, "root suffix plan triggers on sustained 7-gram copy");
    CHECK(plan.used_root_suffix && plan.is_linear() && plan.M >= 8 && plan.validate(15), "root suffix plan is deep, linear, valid");
    CHECK(first_c == 1015 && plan.tok[1] == 1015 && plan.source[1] == InkDraftSource::SUFFIX_SPINE, "root suffix provenance exact");

    // Failed pair ring must block a rejected (anchor, first_cont)
    m.mark_failed(1014, 1015);
    CHECK(m.is_failed(1014, 1015), "failed pair recorded");
    nc = m.find_continuation(gen_echo, 5, 44, 3, 4, 12, cont, &match_n, &from_gen);
    CHECK(nc == 0, "failed pair blocks repeated miss");

    // Generated-zone preference over prompt-zone
    m.reset();
    std::vector<int32_t> seq;
    for (int i = 0; i < 20; ++i) seq.push_back(200 + i);  // prompt: 200..219
    m.sync_tokens(0, seq.data(), (int)seq.size());
    m.begin_request(20);
    // Generated span has [205, 206, 207, 208, 9001, 9002, 9003, 9004] then repeats [205, 206, 207, 208]
    int32_t gen2[12] = {205, 206, 207, 208, 9001, 9002, 9003, 9004, 205, 206, 207, 208};
    for (int i = 0; i < 12; ++i) m.set_anchor_token(20 + i, gen2[i]);
    int32_t key4[4] = {205, 206, 207, 208};
    nc = m.find_continuation(key4, 4, 31, 3, 4, 6, cont, &match_n, &from_gen);
    CHECK(nc >= 4 && from_gen && cont[0] == 9001 && cont[3] == 9004, "generated-zone preferred over older prompt match");

    // Truncate on rollback
    m.truncate(24);
    CHECK((int)m.history().size() == 24, "truncate resizes history cleanly");
    CHECK(m.tables_allocated(), "tables lazily allocated on first sync_tokens");

    // Mid-request 1-token sync_tokens fallback must NOT reset gen_start_pos_ or failed_
    m.begin_request(24);
    const int gs0 = m.gen_start_pos();
    m.mark_failed(500, 600);
    int32_t mid_tok = 999;
    m.sync_tokens(24, &mid_tok, 1);
    m.begin_request(25);
    CHECK(m.gen_start_pos() == gs0, "mid-request 1-token sync_tokens preserves gen_start_pos");
    CHECK(m.is_failed(500, 600), "mid-request 1-token sync_tokens preserves failed pair");

    // Fresh default matcher must allocate zero hash tables until used
    InkSuffixMatcher idle_sm;
    CHECK(!idle_sm.tables_allocated(), "idle InkSuffixMatcher allocates zero hash tables when OFF");
    idle_sm.reset();
    CHECK(!idle_sm.tables_allocated(), "reset on idle InkSuffixMatcher keeps zero hash tables");

    // Cross-conversation reset must clear prior history and failed pairs
    m.reset();
    CHECK(m.history().empty(), "reset clears prior conversation history");
    CHECK(!m.is_failed(500, 600), "reset clears prior failed pairs");
}

static void test_df2_hybrid_tree_and_post_fork_graft() {
    InkSuffixMatcher matcher;
    // Plant two distinct suffix continuations in prompt history:
    //   Branch A (primary tail): [10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503, 504]
    //   Branch B (post-fork off runner-up 99 at depth 0): [1, 2, 3, 10, 99, 801, 802, 803, 804]
    std::vector<int32_t> prompt = {
        50, 51, 52,
        10, 11, 12, 13, 14, 15, 16, 17, 501, 502, 503, 504,
        60, 61, 62,
        1, 2, 3, 10, 99, 801, 802, 803, 804,
        70, 71, 72,
        1, 2, 3, 10  // anchor_pos = 33, anchor_tok = 10
    };
    matcher.sync_tokens(0, prompt.data(), (int)prompt.size());
    matcher.begin_request((int)prompt.size());

    InkVerifyCostModel cost;
    cost.determ = true;
    cost.verify_slope_ms = 0.35;
    InkSpecTreeConfig cfg = InkSpecTreeConfig::resolve(1, true);

    // Case 1: High-entropy depth-0 fork -> runner-up 99 gets BOTH conditioned neural cont AND post-fork suffix graft (801, 802, 803, 804)!
    InkDf2TreeCand tc{};
    for (int d = 0; d < 7; ++d) {
        tc.ids[d] = 11 + d;
        tc.conf[d] = (d == 0) ? 0.52f : 0.85f;
        tc.top_ids[d][0] = tc.ids[d];
        tc.top_probs[d][0] = tc.conf[d];
        tc.top_ids[d][1] = (d == 0) ? 99 : (200 + d);
        tc.top_probs[d][1] = (d == 0) ? 0.42f : 0.05f;
        tc.top_ids[d][2] = -1;
        tc.top_ids[d][3] = -1;
    }
    tc.n_forks = 1;
    tc.fork_step[0] = 0;
    tc.fork_alt_id[0] = 99;
    tc.fork_alt_prob[0] = 0.42f;
    tc.fork_next1_id[0] = 777;
    tc.fork_next1_prob[0] = 0.30f;
    tc.fork_next2_id[0] = 778;
    tc.fork_next2_prob[0] = 0.25f;

    InkHybridPlan plan{};
    build_hybrid_tree_df2(tc, matcher, cost, cfg, 10, 33, 16, 15, false, 1.0, plan);
    CHECK(plan.validate(15), "DFlash-2 hybrid plan valid");
    CHECK(!plan.is_linear(), "high-entropy depth-0 produces branching hybrid tree");
    bool has_fork = false, has_post_fork_suffix = false;
    for (int i = 1; i < plan.M; ++i) {
        if (plan.source[i] == InkDraftSource::DFLASH2_FORK && plan.tok[i] == 99) has_fork = true;
        if (plan.source[i] == InkDraftSource::POST_FORK_SUFFIX && plan.tok[i] == 801) has_post_fork_suffix = true;
    }
    CHECK(has_fork, "runner-up fork 99 included in tree");
    CHECK(has_post_fork_suffix, "post-fork suffix-echo graft 801 attached off runner-up fork 99");

    // Case 2: Locked high-confidence spine -> stays strictly linear + extends past depth 7 via spine-tail suffix-echo!
    InkDf2TreeCand tc_lin = tc;
    for (int d = 0; d < 7; ++d) {
        tc_lin.conf[d] = 0.97f;
        tc_lin.top_probs[d][0] = 0.97f;
        tc_lin.top_probs[d][1] = 0.02f;
    }
    tc_lin.n_forks = 0;
    InkHybridPlan plan_lin{};
    build_hybrid_tree_df2(tc_lin, matcher, cost, cfg, 10, 33, 16, 15, false, 1.0, plan_lin);
    bool has_spine_suffix = false;
    for (int i = 1; i < plan_lin.M; ++i) {
        if (plan_lin.source[i] == InkDraftSource::SUFFIX_SPINE && plan_lin.tok[i] == 501) has_spine_suffix = true;
    }
    CHECK(plan_lin.validate(15) && plan_lin.is_linear() && plan_lin.M >= 8, "locked spine stays strictly linear and deep");
    CHECK(has_spine_suffix, "locked spine-tail suffix-echo 501 extended past depth 7");
}

static void test_dspark_hybrid_tree() {
    InkSuffixMatcher matcher;
    std::vector<int32_t> prompt = {
        1, 2, 3, 10, 88, 901, 902, 903, 904,
        4, 5, 6,
        1, 2, 3, 10  // anchor_pos = 15, anchor_tok = 10
    };
    matcher.sync_tokens(0, prompt.data(), (int)prompt.size());
    matcher.begin_request((int)prompt.size());

    // Synthetic DSpark beam pool: root 0(tok=10), primary spine 1->2->3 (toks 20,21,22), fork 4(tok=88, parent=0)
    int32_t ptok[6]   = {10, 20, 21, 22, 88, 89};
    int8_t  ppar[6]   = {-1,  0,  1,  2,  0,  4};
    uint8_t pdep[6]   = { 0,  1,  2,  3,  1,  2};
    float   plogp[6]  = {0.0f, std::log(0.55f), std::log(0.44f), std::log(0.35f), std::log(0.40f), std::log(0.16f)};
    InkDsparkPoolView pv{ptok, ppar, pdep, plogp, 6};

    InkVerifyCostModel cost;
    cost.determ = true;
    cost.verify_slope_ms = 0.35;
    InkSpecTreeConfig cfg = InkSpecTreeConfig::resolve(1, true);

    InkHybridPlan plan{};
    build_hybrid_tree_dspark(pv, matcher, cost, cfg, 10, 15, 16, 15, true, plan);
    CHECK(plan.validate(15) && !plan.is_linear(), "DSpark hybrid tree valid and branching");
    bool has_graft = false;
    for (int i = 1; i < plan.M; ++i) {
        if (plan.source[i] == InkDraftSource::POST_FORK_SUFFIX && plan.tok[i] == 901) has_graft = true;
    }
    CHECK(has_graft, "DSpark runner-up fork 88 gets post-fork suffix graft 901");
}

static void test_cost_model_online_adaptation() {
    InkVerifyCostModel cm_steep;
    cm_steep.determ = false;
    const double init_slope = cm_steep.verify_slope_ms;
    for (int i = 0; i < 30; ++i) {
        cm_steep.observe_timing(1, 512, false, 0.0, 12.0);
        cm_steep.observe_timing(8, 512, false, 2.0, 56.0);  // steep slope ~6.3 ms/row
    }
    CHECK(cm_steep.verify_slope_ms > init_slope + 1.0, "online cost model adapts up to steep-slope GPU");

    InkVerifyCostModel cm_flat;
    cm_flat.determ = false;
    for (int i = 0; i < 30; ++i) {
        cm_flat.observe_timing(1, 512, false, 0.0, 8.0);
        cm_flat.observe_timing(8, 512, false, 1.5, 13.5);  // flat slope ~0.8 ms/row
    }
    CHECK(cm_flat.verify_slope_ms < 1.3, "online cost model adapts down to flat-slope GPU");

    InkVerifyCostModel cm_det;
    cm_det.determ = true;
    const double det_base = cm_det.plain_base_ms;
    cm_det.observe_timing(1, 512, false, 0.0, 99.0);
    CHECK(std::fabs(cm_det.plain_base_ms - det_base) < 1e-12, "determ=true freezes timing model");
}

// 400,000-trial joint chi-squared losslessness proof for BOTH direct-draw top-K AND Leviathan multi-child rejection sampling!
static void test_400k_chi2_losslessness() {
    constexpr int V = 6;
    constexpr int kTrials = 400000;
    constexpr float kTemp = 0.8f;
    constexpr float kTopP = 1.0f;
    constexpr float kMinP = 0.0f;

    // Ground-truth logits at root (depth 0) and for each possible next token t0 in 0..5 (depth 1)
    const float root_logits[V] = {3.2f, 2.9f, 2.3f, 1.8f, 1.1f, 0.2f};
    const float next_logits[V][V] = {
        {2.8f, 2.5f, 1.9f, 1.2f, 0.5f, -0.5f},
        {2.1f, 2.9f, 2.4f, 1.5f, 0.9f, 0.0f},
        {1.7f, 2.2f, 2.8f, 2.3f, 1.0f, 0.1f},
        {2.6f, 1.8f, 1.5f, 2.4f, 1.6f, 0.3f},
        {1.9f, 2.4f, 2.0f, 1.8f, 2.3f, 0.6f},
        {2.2f, 2.0f, 1.9f, 1.7f, 1.5f, 1.2f},
    };

    // Helper: sort logits descending (matching InkTopkScratch / ink_top_k_ids) and compute exact post-filter distribution
    auto make_dist = [&](const float* lg, float out_v[V], int32_t out_id[V], double out_full_p[V]) {
        for (int i = 0; i < V; ++i) { out_v[i] = lg[i]; out_id[i] = i; }
        for (int i = 0; i < V; ++i) {
            for (int j = i + 1; j < V; ++j) {
                if (out_v[j] > out_v[i] || (out_v[j] == out_v[i] && out_id[j] < out_id[i])) {
                    std::swap(out_v[i], out_v[j]);
                    std::swap(out_id[i], out_id[j]);
                }
            }
        }
        double sp[V] = {};
        double z = 0.0;
        const int keep = compute_filtered_probs(out_v, V, kTemp, kTopP, kMinP, sp, z);
        for (int i = 0; i < V; ++i) out_full_p[i] = 0.0;
        for (int i = 0; i < keep; ++i) out_full_p[out_id[i]] = sp[i] / z;
    };

    float r_v[V]; int32_t r_id[V]; double p0[V];
    make_dist(root_logits, r_v, r_id, p0);

    float n_v[V][V]; int32_t n_id[V][V]; double p1[V][V];
    for (int t0 = 0; t0 < V; ++t0) make_dist(next_logits[t0], n_v[t0], n_id[t0], p1[t0]);

    // Build a branching tree: root(0) -> children {0 (primary), 1 (fork), 2 (fork)}, each with 2 children at depth 2
    InkHybridPlan tree{};
    tree.init_root(0);
    const int n0 = tree.add_node(0, 0, InkDraftSource::DFLASH2_SPINE, true, 0.45f, 0.45f);
    const int n1 = tree.add_node(0, 1, InkDraftSource::DFLASH2_FORK, false, 0.30f, 0.30f);
    const int n2 = tree.add_node(0, 2, InkDraftSource::DFLASH2_FORK, false, 0.15f, 0.15f);
    tree.add_node(n0, 0, InkDraftSource::DFLASH2_SPINE, true, 0.40f, 0.18f);
    tree.add_node(n0, 1, InkDraftSource::DFLASH2_FORK, false, 0.30f, 0.135f);
    tree.add_node(n1, 1, InkDraftSource::DFLASH2_FORK_CONT, false, 0.40f, 0.12f);
    tree.add_node(n1, 2, InkDraftSource::POST_FORK_SUFFIX, false, 0.30f, 0.09f);
    tree.add_node(n2, 2, InkDraftSource::DFLASH2_FORK_CONT, false, 0.40f, 0.06f);
    CHECK(tree.validate(7) && tree.M == 9, "chi2 test tree valid");

    // Prepare candidate rows [M, V] and full probability rows [M, V] for every tree node
    std::vector<float> cvals((size_t)tree.M * V);
    std::vector<int32_t> cids((size_t)tree.M * V);
    std::vector<double> node_p((size_t)tree.M * V);
    for (int u = 0; u < tree.M; ++u) {
        if (u == 0) {
            std::memcpy(&cvals[(size_t)u * V], r_v, sizeof(r_v));
            std::memcpy(&cids[(size_t)u * V], r_id, sizeof(r_id));
            std::memcpy(&node_p[(size_t)u * V], p0, sizeof(p0));
        } else {
            const int t_prev = (tree.depth[u] == 1) ? tree.tok[u] : tree.tok[tree.parent[u]];
            std::memcpy(&cvals[(size_t)u * V], n_v[t_prev], sizeof(r_v));
            std::memcpy(&cids[(size_t)u * V], n_id[t_prev], sizeof(r_id));
            std::memcpy(&node_p[(size_t)u * V], p1[t_prev], sizeof(p0));
        }
    }

    // 7a. Direct-draw top-K tree verification (400K trials) + bit-identical parity against M=1 plain & linear chain!
    {
        uint64_t counts[V * V] = {};
        uint64_t hits_d1 = 0;
        InkHybridPlan plain{};
        plain.init_root(0);
        InkHybridPlan lin{};
        lin.init_root(0);
        lin.add_node(0, 0, InkDraftSource::DFLASH2_SPINE, true, 0.45f, 0.45f);
        lin.add_node(1, 0, InkDraftSource::DFLASH2_SPINE, true, 0.40f, 0.18f);

        int parity_mismatch = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            InkTreeSampleParams sp{kTemp, V, kTopP, kMinP, 0xA11CE5EEDULL, (uint64_t)tr * 4ULL};
            int32_t path[16] = {}, emit[16] = {};
            const int ne = verify_tree_sampled_direct(tree, cvals.data(), cids.data(), V, V, sp, 2, path, emit);
            int32_t t0 = emit[0], t1 = 0;
            if (ne >= 2) {
                ++hits_d1;
                t1 = emit[1];
            } else {
                // Plain 2nd step at rng_offset + 1
                InkTreeSampleParams sp2 = sp;
                sp2.rng_offset += 1ULL;
                int32_t p2[2] = {}, e2[2] = {};
                verify_tree_sampled_direct(plain, n_v[t0], n_id[t0], V, V, sp2, 1, p2, e2);
                t1 = e2[0];
            }
            ++counts[t0 * V + t1];

            // Verify 100% bit-identical parity with M=1 plain & linear on first 2000 trials!
            if (tr < 2000) {
                int32_t pp0[2] = {}, pe0[2] = {}, pp1[2] = {}, pe1[2] = {};
                verify_tree_sampled_direct(plain, r_v, r_id, V, V, sp, 1, pp0, pe0);
                InkTreeSampleParams sp2 = sp;
                sp2.rng_offset += 1ULL;
                verify_tree_sampled_direct(plain, n_v[pe0[0]], n_id[pe0[0]], V, V, sp2, 1, pp1, pe1);
                if (pe0[0] != t0 || pe1[0] != t1) ++parity_mismatch;

                int32_t lp[4] = {}, le[4] = {};
                const int lne = verify_tree_sampled_direct(lin, cvals.data(), cids.data(), V, V, sp, 2, lp, le);
                int32_t lt1 = (lne >= 2) ? le[1] : pe1[0];
                if (le[0] != t0 || lt1 != t1) ++parity_mismatch;
            }
        }
        CHECK(parity_mismatch == 0, "direct-draw sampled tree 100% bit-identical to plain T=1 and linear");

        double chi2 = 0.0, max_z = 0.0;
        int df = -1;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double)kTrials * p0[a] * p1[a][b];
                const double obs_c = (double)counts[a * V + b];
                if (exp_c < 1e-9) {
                    CHECK(obs_c == 0.0, "zero-prob cell must have 0 observations");
                    continue;
                }
                ++df;
                const double diff = obs_c - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
            }
        }
        const double theo_hit = p0[0] + p0[1] + p0[2];
        const double emp_hit = (double)hits_d1 / (double)kTrials;
        std::printf("[chi2 direct] df=%d chi2=%.2f max_z=%.2f hit1=%.4f (theo=%.4f)\n", df, chi2, max_z, emp_hit, theo_hit);
        CHECK(chi2 < (double)df + 4.5 * std::sqrt(2.0 * (double)df), "direct-draw 400K chi2 within exact null distribution");
        CHECK(max_z < 4.0, "direct-draw 400K max |z| < 4.0");
        CHECK(std::fabs(emp_hit - theo_hit) < 0.003, "direct-draw hits exact theoretical upper bound sum p(c)");
    }

    // 7b. Multi-child Leviathan residual rejection sampling (400K trials)
    {
        std::mt19937_64 rng(20261225ULL);
        uint64_t counts[V * V] = {};
        uint64_t hits_d1 = 0;
        InkHybridPlan plain{};
        plain.init_root(0);
        for (int tr = 0; tr < kTrials; ++tr) {
            int32_t path[16] = {}, emit[16] = {};
            const int ne = verify_tree_leviathan_cpu(tree, node_p.data(), V, rng, 2, path, emit);
            int32_t t0 = emit[0], t1 = 0;
            if (ne >= 2) {
                ++hits_d1;
                t1 = emit[1];
            } else {
                int32_t p2[2] = {}, e2[2] = {};
                verify_tree_leviathan_cpu(plain, p1[t0], V, rng, 1, p2, e2);
                t1 = e2[0];
            }
            ++counts[t0 * V + t1];
        }
        double chi2 = 0.0, max_z = 0.0;
        int df = -1;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double)kTrials * p0[a] * p1[a][b];
                const double obs_c = (double)counts[a * V + b];
                if (exp_c < 1e-9) {
                    CHECK(obs_c == 0.0, "leviathan zero-prob cell must have 0 observations");
                    continue;
                }
                ++df;
                const double diff = obs_c - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
            }
        }
        const double theo_hit = p0[0] + p0[1] + p0[2];
        const double emp_hit = (double)hits_d1 / (double)kTrials;
        std::printf("[chi2 leviathan] df=%d chi2=%.2f max_z=%.2f hit1=%.4f (theo=%.4f)\n", df, chi2, max_z, emp_hit, theo_hit);
        CHECK(chi2 < (double)df + 4.5 * std::sqrt(2.0 * (double)df), "leviathan 400K chi2 within exact null distribution");
        CHECK(max_z < 4.0, "leviathan 400K max |z| < 4.0");
        CHECK(std::fabs(emp_hit - theo_hit) < 0.003, "leviathan hits exact theoretical upper bound sum p(c)");
    }

    // 7c. Filtered top_k / top_p / min_p sampled tree verification (200K chi2 + 100% T=1 parity) + verify_tree_greedy & max_emit
    {
        constexpr int kFiltTrials = 200000;
        constexpr float fTemp = 0.9f, fTopP = 0.85f, fMinP = 0.08f;
        constexpr int fTopK = 4;

        auto make_filt = [&](const float raw[V], float out_v[V], int32_t out_id[V], double out_p[V]) {
            std::vector<int> ord(V);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return (raw[a] != raw[b]) ? (raw[a] > raw[b]) : (a < b);
            });
            for (int i = 0; i < V; ++i) { out_v[i] = raw[ord[i]]; out_id[i] = ord[i]; }
            double sp[V] = {};
            double z = 0.0;
            const int keep = compute_filtered_probs(out_v, fTopK, fTemp, fTopP, fMinP, sp, z);
            for (int i = 0; i < V; ++i) out_p[i] = 0.0;
            for (int i = 0; i < keep; ++i) out_p[out_id[i]] = sp[i] / z;
        };

        float fr_v[V]; int32_t fr_id[V]; double fp0[V];
        make_filt(root_logits, fr_v, fr_id, fp0);
        float fn_v[V][V]; int32_t fn_id[V][V]; double fp1[V][V];
        for (int t0 = 0; t0 < V; ++t0) make_filt(next_logits[t0], fn_v[t0], fn_id[t0], fp1[t0]);

        std::vector<float> fcvals((size_t)tree.M * V);
        std::vector<int32_t> fcids((size_t)tree.M * V);
        for (int u = 0; u < tree.M; ++u) {
            if (u == 0) {
                std::memcpy(&fcvals[(size_t)u * V], fr_v, sizeof(fr_v));
                std::memcpy(&fcids[(size_t)u * V], fr_id, sizeof(fr_id));
            } else {
                const int t_prev = (tree.depth[u] == 1) ? tree.tok[u] : tree.tok[tree.parent[u]];
                std::memcpy(&fcvals[(size_t)u * V], fn_v[t_prev], sizeof(fr_v));
                std::memcpy(&fcids[(size_t)u * V], fn_id[t_prev], sizeof(fr_id));
            }
        }

        uint64_t fcounts[V * V] = {};
        InkHybridPlan plain{};
        plain.init_root(0);
        int f_mismatch = 0;
        for (int tr = 0; tr < kFiltTrials; ++tr) {
            InkTreeSampleParams sp{fTemp, fTopK, fTopP, fMinP, 0xF117E2EDULL, (uint64_t)tr * 4ULL};
            int32_t path[16] = {}, emit[16] = {};
            const int ne = verify_tree_sampled_direct(tree, fcvals.data(), fcids.data(), V, V, sp, 2, path, emit);
            int32_t t0 = emit[0], t1 = 0;
            if (ne >= 2) {
                t1 = emit[1];
            } else {
                InkTreeSampleParams sp2 = sp;
                sp2.rng_offset += 1ULL;
                int32_t p2[2] = {}, e2[2] = {};
                verify_tree_sampled_direct(plain, fn_v[t0], fn_id[t0], V, V, sp2, 1, p2, e2);
                t1 = e2[0];
            }
            ++fcounts[t0 * V + t1];
            if (tr < 2000) {
                int32_t pp0[2] = {}, pe0[2] = {}, pp1[2] = {}, pe1[2] = {};
                verify_tree_sampled_direct(plain, fr_v, fr_id, V, V, sp, 1, pp0, pe0);
                InkTreeSampleParams sp2 = sp;
                sp2.rng_offset += 1ULL;
                verify_tree_sampled_direct(plain, fn_v[pe0[0]], fn_id[pe0[0]], V, V, sp2, 1, pp1, pe1);
                if (pe0[0] != t0 || pe1[0] != t1) ++f_mismatch;
            }
        }
        CHECK(f_mismatch == 0, "filtered top_k/top_p/min_p tree 100% bit-identical to plain T=1");
        double fchi2 = 0.0, fmax_z = 0.0;
        int fdf = -1;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double)kFiltTrials * fp0[a] * fp1[a][b];
                const double obs_c = (double)fcounts[a * V + b];
                if (exp_c < 1e-9) {
                    CHECK(obs_c == 0.0, "filtered zero-prob cell must have 0 observations");
                    continue;
                }
                ++fdf;
                const double diff = obs_c - exp_c;
                fchi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > fmax_z) fmax_z = z;
            }
        }
        const double fcrit = (double)fdf + 4.5 * std::sqrt(2.0 * (double)std::max(1, fdf));
        std::printf("[chi2 filtered top_k=%d top_p=%.2f min_p=%.2f 200K] df=%d chi2=%.2f (crit<%.2f) max_z=%.2f\n",
                    fTopK, fTopP, fMinP, fdf, fchi2, fcrit, fmax_z);
        CHECK(fchi2 < fcrit && fmax_z < 4.5, "200K-trial filtered top_k/top_p/min_p tree chi2 passes");

        // verify_tree_greedy: spine accept, fork rescue, and max_emit truncation
        int32_t targ[16] = {};
        targ[0] = 1;   // selects fork node n1 (idx 2, tok=1)
        targ[2] = 2;   // selects post-fork suffix child of n1 (idx 7, tok=2)
        targ[7] = 5;   // bonus token after leaf
        int32_t gpath[16] = {}, gemit[16] = {};
        const int gne = verify_tree_greedy(tree, targ, 8, gpath, gemit);
        CHECK(gne == 3 && gpath[0] == 0 && gpath[1] == 2 && gpath[2] == 7, "verify_tree_greedy fork rescue path exact");
        CHECK(gemit[0] == 1 && gemit[1] == 2 && gemit[2] == 5, "verify_tree_greedy emitted tokens exact");
        const int gtrunc = verify_tree_greedy(tree, targ, 2, gpath, gemit);
        CHECK(gtrunc == 2 && gemit[0] == 1 && gemit[1] == 2, "verify_tree_greedy max_emit truncation exact");
    }
}

static void test_telemetry_contract() {
    InkSpecTelemetry t;

    // Round 1: linear suffix spine (M=10, 9 accepted)
    InkHybridPlan p_lin{};
    p_lin.init_root(1);
    for (int k = 0; k < 9; ++k) {
        p_lin.add_node(k, 100 + k, InkDraftSource::SUFFIX_SPINE, true, 0.95f, 0.90f);
    }
    int32_t path1[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    t.observe_round(p_lin, 10, path1, 0.02, 12.0, 0.15);

    // Round 2: hybrid tree where primary spine rejects at depth 0, rescued by fork node + post-fork suffix graft (3 accepted!)
    InkHybridPlan p_tree{};
    p_tree.init_root(10);
    p_tree.add_node(0, 20, InkDraftSource::DFLASH2_SPINE, true, 0.55f, 0.55f);       // node 1
    p_tree.add_node(1, 21, InkDraftSource::DFLASH2_SPINE, true, 0.80f, 0.44f);       // node 2
    p_tree.add_node(0, 30, InkDraftSource::DFLASH2_FORK, false, 0.40f, 0.40f);       // node 3 (fork!)
    p_tree.add_node(3, 31, InkDraftSource::DFLASH2_FORK_CONT, false, 0.70f, 0.28f);  // node 4
    p_tree.add_node(4, 32, InkDraftSource::POST_FORK_SUFFIX, false, 0.85f, 0.24f);   // node 5
    int32_t path2[4] = {0, 3, 4, 5};
    t.observe_round(p_tree, 4, path2, 1.5, 11.0, 0.2);

    // Round 3: primary spine accepts 1 then rejects at depth 1
    int32_t path3[2] = {0, 1};
    t.observe_round(p_tree, 2, path3, 1.4, 11.0, 0.2);

    CHECK(t.verify_rounds == 3, "verify_rounds == 3");
    CHECK(t.linear_rounds == 1 && t.tree_rounds == 2, "linear=1 tree=2");
    CHECK(t.draft_tokens_proposed == 9 + 5 + 5, "proposed == 19");
    CHECK(t.draft_tokens_accepted == 9 + 3 + 1, "accepted == 13");
    CHECK(t.primary_spine_accepted == 10 && t.fork_branch_accepted == 3, "primary=10 fork=3");
    CHECK(t.fork_rescue_rounds == 1 && t.fork_rescue_bonus_tokens == 3, "fork rescue 1 (+3 bonus)");
    CHECK(t.accepted_suffix_spine == 9, "accepted_suffix_spine == 9");
    CHECK(t.accepted_dflash2 == 3, "accepted_dflash2 == 3 (1 spine + 1 fork + 1 fork_cont)");
    CHECK(t.accepted_neural_fork_cont == 1, "accepted_neural_fork_cont == 1");
    CHECK(t.accepted_post_fork_suffix_graft == 1, "accepted_post_fork_suffix_graft == 1");
    CHECK(t.accepted_dflash2 + t.accepted_dspark + t.accepted_suffix_spine + t.accepted_post_fork_suffix_graft == t.draft_tokens_accepted,
          "source attribution sums exactly to draft_tokens_accepted");
    CHECK(t.max_accept_streak() == 9 && t.streak_percentile(0.50) == 3, "streak percentiles exact");
    CHECK(t.reject_depth_hist[1] == 1, "rejection at depth 1 counted");
    CHECK(t.top1_prob_acc_cnt > 0 && t.top1_prob_rej_cnt > 0, "top1 calibration populated");

    const std::string js = t.format_json(185.5, 42.3);
    const char* must_have[] = {
        "\"verify_rounds\":3", "\"draft_tokens_proposed\":19", "\"draft_tokens_accepted\":13",
        "\"mean_accepted_per_round\":", "\"acceptance_rate\":", "\"mean_accept_streak\":",
        "\"p50_accept_streak\":3", "\"p90_accept_streak\":9", "\"max_accept_streak\":9",
        "\"accept_streak_hist\":{", "\"linear_rounds\":1", "\"tree_rounds\":2",
        "\"mean_tree_nodes\":", "\"mean_tree_depth\":", "\"mean_branching_factor\":",
        "\"max_branching_width\":2", "\"primary_spine_accepted\":10", "\"fork_branch_accepted\":3",
        "\"fork_rescue_rounds\":1", "\"fork_rescue_bonus_tokens\":3",
        "\"accepted_dflash2\":3", "\"accepted_suffix_spine\":9",
        "\"accepted_post_fork_suffix_graft\":1", "\"reject_depth_hist\":",
        "\"mean_top1_prob_accepted\":", "\"mean_top1_prob_rejected\":",
        "\"avg_propose_ms\":", "\"avg_verify_ms\":", "\"avg_commit_ms\":",
        "\"tok_per_s\":185.50", "\"ttft_ms\":42.30"
    };
    for (const char* k : must_have) {
        CHECK(js.find(k) != std::string::npos, k);
    }
}

int main() {
    test_config();
    test_suffix_matcher_and_root_pld();
    test_df2_hybrid_tree_and_post_fork_graft();
    test_dspark_hybrid_tree();
    test_cost_model_online_adaptation();
    test_400k_chi2_losslessness();
    test_telemetry_contract();
    if (g_fails != 0) {
        std::fprintf(stderr, "ink_spec_tree_cpu_test: %d FAILURE(S)\n", g_fails);
        return 1;
    }
    std::printf("ink_spec_tree_cpu_test: ALL 7/7 SUITES PASS\n");
    return 0;
}
