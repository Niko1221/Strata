// Pure-CPU unit tests for strata-dsv41 opt-in lossless hybrid linear+tree speculative decoding & standard telemetry.
// Builds and runs with zero GPU required (-Wall -Wextra -Werror clean).
#include "ds4_spec_tree.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace strata::ds4;

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                      \
            return;                                                                        \
        }                                                                                  \
    } while (0)

void test_tree_plan_invariants() {
    TreePlan16 p;
    p.reset(100);
    const int n1 = p.add_node(0, 101, SpecSource::DSPARK_SPINE, 0.7f, 0.75f, 0.72f, true);
    const int n2 = p.add_node(n1, 102, SpecSource::DSPARK_SPINE, 0.8f, 0.80f, 0.58f, true);
    const int dup = p.add_node(0, 101, SpecSource::DSPARK_FORK, 0.2f, 0.20f, 0.20f, false);
    CHECK(dup == -1, "duplicate sibling under same parent must be rejected");
    const int f1 = p.add_node(0, 201, SpecSource::DSPARK_FORK, 0.25f, 0.25f, 0.25f, false);
    const int f2 = p.add_node(f1, 202, SpecSource::POST_FORK_SUFFIX, 0.85f, 0.85f, 0.21f, false);
    CHECK(n1 == 1 && n2 == 2 && f1 == 3 && f2 == 4, "expected topological indices");
    p.finalize();
    CHECK(p.validate(), "valid tree must pass validate()");
    CHECK(!p.is_linear(), "branched tree must not report is_linear()");
    CHECK(p.max_depth == 2 && p.max_width == 2, "expected depth 2 and width 2");
    CHECK(p.anc_mask[f2] == ((1u << 0) | (1u << f1) | (1u << f2)), "ancestor mask mismatch on fork leaf");
    CHECK(p.anc_list[f2][0] == 0 && p.anc_list[f2][1] == f1 && p.anc_list[f2][2] == f2, "ancestor list mismatch");

    TreePlan16 lin;
    lin.reset(10);
    int cur = 0;
    for (int i = 1; i < 8; ++i) cur = lin.add_node(cur, 10 + i, SpecSource::DSPARK_SPINE, 0.9f, 0.9f, 0.9f, true);
    lin.finalize();
    CHECK(lin.validate() && lin.is_linear(), "8-node chain must validate as linear");
    std::printf("PASS: test_tree_plan_invariants\n");
}

void test_engram_ancestor_hashing() {
    TreePlan16 p;
    p.reset(50);
    const int s1 = p.add_node(0, 51, SpecSource::DSPARK_SPINE, 0.6f, 0.6f, 0.6f, true);
    const int s2 = p.add_node(s1, 52, SpecSource::DSPARK_SPINE, 0.6f, 0.6f, 0.36f, true);
    const int f1 = p.add_node(0, 61, SpecSource::DSPARK_FORK, 0.3f, 0.3f, 0.3f, false);
    const int f2 = p.add_node(f1, 62, SpecSource::DSPARK_FORK_CONT, 0.7f, 0.7f, 0.21f, false);
    p.finalize();

    const std::vector<int32_t> hist = {10, 20, 30};
    const int32_t tree_ctoks[kTreeMax] = {50, 51, 52, 61, 62};
    int64_t ch[4] = {};

    // Fork leaf f2 (path: 10,20,30 -> 50 -> 61 -> 62): must NEVER see sibling 51 or 52!
    p.build_engram_chain(f2, 4, 3, hist.data(), (int64_t) hist.size(), tree_ctoks, 2, ch);
    CHECK(ch[0] == 62 && ch[1] == 61 && ch[2] == 50 && ch[3] == 30, "fork leaf Engram chain mismatch");

    // Spine leaf s2 (path: 10,20,30 -> 50 -> 51 -> 52)
    p.build_engram_chain(s2, 4, 3, hist.data(), (int64_t) hist.size(), tree_ctoks, 2, ch);
    CHECK(ch[0] == 52 && ch[1] == 51 && ch[2] == 50 && ch[3] == 30, "spine leaf Engram chain mismatch");

    // Image barrier (-1) in history stops lookback cleanly with pad_tok = 2
    const std::vector<int32_t> hist_img = {10, -1, 30};
    p.build_engram_chain(f1, 4, 3, hist_img.data(), (int64_t) hist_img.size(), tree_ctoks, 2, ch);
    CHECK(ch[0] == 61 && ch[1] == 50 && ch[2] == 30 && ch[3] == 2, "image barrier padding mismatch");
    std::printf("PASS: test_engram_ancestor_hashing\n");
}

void test_compressor_schedule_and_compaction() {
    // 8-node tree with forks at depth 1 and depth 2
    TreePlan16 p;
    p.reset(10);                                                                         // 0 (d=0)
    const int n1 = p.add_node(0, 11, SpecSource::DSPARK_SPINE, 0.7f, 0.7f, 0.7f, true);  // 1 (d=1)
    const int n2 = p.add_node(n1, 12, SpecSource::DSPARK_SPINE, 0.7f, 0.7f, 0.5f, true); // 2 (d=2)
    const int n3 = p.add_node(n2, 13, SpecSource::DSPARK_SPINE, 0.7f, 0.7f, 0.3f, true); // 3 (d=3)
    const int f1 = p.add_node(0, 21, SpecSource::DSPARK_FORK, 0.25f, 0.25f, 0.25f, false); // 4 (d=1)
    const int f2 = p.add_node(f1, 22, SpecSource::DSPARK_FORK_CONT, 0.8f, 0.8f, 0.2f, false); // 5 (d=2)
    const int f3 = p.add_node(f2, 23, SpecSource::POST_FORK_SUFFIX, 0.8f, 0.8f, 0.16f, false); // 6 (d=3)
    const int g2 = p.add_node(n1, 32, SpecSource::DSPARK_FORK, 0.2f, 0.2f, 0.14f, false); // 7 (d=2)
    p.finalize();

    for (int ratio : {1, 2, 4}) {
        for (int64_t p0 = 0; p0 < 12; ++p0) {
            TreeCompSchedule sch;
            p.build_comp_schedule(p0, ratio, sch);
            CHECK(sch.g_pre == p0 / ratio, "g_pre mismatch");
            // Verify every node u sees exact sequential group count (p0 + depth[u] + 1) / ratio
            for (int u = 0; u < p.T; ++u) {
                const int64_t want_n = (p0 + p.depth[u] + 1) / ratio;
                CHECK(sch.g_pre + sch.n_anc_groups[u] == want_n, "n_anc_groups mismatch");
                // Verify each mapped group belongs strictly to an ancestor of u
                for (int j = 0; j < sch.n_anc_groups[u]; ++j) {
                    const int m = sch.gmap[u][j];
                    CHECK(m >= 0 && m < sch.ng_tree, "gmap out of bounds");
                    const int gnode = sch.groups[m].node;
                    CHECK((p.anc_mask[u] & (1u << gnode)) != 0, "gmap references non-ancestor group");
                    CHECK(sch.groups[m].logical_g == sch.g_pre + j, "logical_g order mismatch");
                    for (int s = 0; s < ratio; ++s) {
                        const int src = sch.groups[m].slot_src[s];
                        const int64_t pos_s = (p0 + p.depth[gnode]) - (ratio - 1 - s);
                        if (pos_s < p0) CHECK(src == -1, "expected pre-tree slot_src == -1");
                        else CHECK(src == p.anc_list[gnode][pos_s - p0], "slot_src must match exact ancestor");
                    }
                }
            }
            // Verify in-place ascending compaction invariant (src_out[j] >= j and strictly increasing) for EVERY leaf path!
            for (int leaf = 0; leaf < p.T; ++leaf) {
                int path[kTreeMax];
                const int n_keep = p.depth[leaf] + 1;
                for (int k = 0; k < n_keep; ++k) path[k] = p.anc_list[leaf][k];
                int src_out[kTreeMax] = {};
                int n_out = 0;
                bool needs_compact = false;
                p.build_kv_compaction(p0, ratio, path, n_keep, src_out, n_out, needs_compact);
                CHECK(n_out == sch.n_anc_groups[leaf], "compaction count mismatch");
                for (int j = 0; j < n_out; ++j) {
                    CHECK(src_out[j] >= j, "ascending in-place compaction violated (src < dst)");
                    if (j > 0) CHECK(src_out[j] > src_out[j - 1], "src_out not strictly increasing");
                }
            }
        }
    }
    (void) n3;
    (void) f3;
    (void) g2;
    std::printf("PASS: test_compressor_schedule_and_compaction\n");
}

void test_hybrid_knapsack_workloads() {
    SpecTreeConfig cfg;
    cfg.draft_tree = 1;   // default budget 8
    cfg.adapt = true;
    SpecCostModel cost;

    // 1. Copy-edit workload: locked high-confidence DSpark spine + history suffix match extending beyond 5 drafts -> PURE LINEAR T=8!
    {
        std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 99, 98, 97, 1, 2, 3, 4, 5, 6};
        DsparkTreeCand cand;
        cand.n_spine = 5;
        for (int d = 0; d < 5; ++d) {
            cand.spine_tok[d][0] = 8 + d;   // after y=7 -> 8,9,10,11,12 (tail suffix continues 13,14!)
            cand.spine_prob[d][0] = 0.96f;
            cand.spine_tok[d][1] = 500 + d;
            cand.spine_prob[d][1] = 0.02f;
            cand.spine_conf[d] = 0.95f;
        }
        TreePlan16 p = build_hybrid_spec_tree(7, 64, cand, hist, cfg, cost, 0.5f, 0.0f, 0.0f, true);
        CHECK(p.validate(), "edit plan must validate");
        CHECK(p.is_linear(), "locked copy-edit must emit pure linear fast path");
        CHECK(p.T == 8, "edit plan should extend 5-tok DSpark spine to T=8 via suffix tail");
        CHECK(p.source[6] == SpecSource::SUFFIX_SPINE && p.tok[6] == 13, "expected suffix spine tok 13");
        CHECK(p.source[7] == SpecSource::SUFFIX_SPINE && p.tok[7] == 14, "expected suffix spine tok 14");
    }

    // 2. High-entropy prose / reasoning: uncertain depth-0 & depth-1 -> sparse runner-up fork + Markov continuation!
    {
        std::vector<int32_t> hist = {10, 20, 30, 40};
        DsparkTreeCand cand;
        cand.n_spine = 5;
        cand.spine_tok[0][0] = 100; cand.spine_prob[0][0] = 0.45f; cand.spine_conf[0] = 0.48f;
        cand.spine_tok[0][1] = 200; cand.spine_prob[0][1] = 0.35f;
        cand.spine_tok[0][2] = 300; cand.spine_prob[0][2] = 0.12f;
        for (int d = 1; d < 5; ++d) {
            cand.spine_tok[d][0] = 100 + d; cand.spine_prob[d][0] = 0.65f; cand.spine_conf[d] = 0.65f;
            cand.spine_tok[d][1] = 400 + d; cand.spine_prob[d][1] = 0.15f;
        }
        cand.n_fork_conts = 1;
        cand.fork_conts[0].parent_depth = 0;
        cand.fork_conts[0].parent_rank = 1;
        cand.fork_conts[0].cont1_tok = 201; cand.fork_conts[0].cont1_prob = 0.82f; cand.fork_conts[0].cont1_conf = 0.84f;
        cand.fork_conts[0].cont2_tok = 202; cand.fork_conts[0].cont2_prob = 0.78f; cand.fork_conts[0].cont2_conf = 0.80f;
        cand.fork_conts[0].valid = true;

        TreePlan16 p = build_hybrid_spec_tree(40, 64, cand, hist, cfg, cost, 0.5f, 0.0f, 0.8f, true);
        CHECK(p.validate(), "prose plan must validate");
        CHECK(!p.is_linear(), "high-entropy prose must branch");
        bool has_fork = false, has_fork_cont = false;
        for (int u = 1; u < p.T; ++u) {
            if (p.source[u] == SpecSource::DSPARK_FORK) has_fork = true;
            if (p.source[u] == SpecSource::DSPARK_FORK_CONT) has_fork_cont = true;
        }
        CHECK(has_fork && has_fork_cont, "prose tree must include runner-up fork AND Markov fork continuation");
    }

    // 3. Post-fork suffix-echo grafting: runner-up fork re-enters history -> grafts multi-token POST_FORK_SUFFIX!
    {
        std::vector<int32_t> hist = {5, 6, 7, 777, 778, 779, 780, 1, 2, 3, 5, 6};
        DsparkTreeCand cand;
        cand.n_spine = 4;
        cand.spine_tok[0][0] = 888; cand.spine_prob[0][0] = 0.52f; cand.spine_conf[0] = 0.54f;
        cand.spine_tok[0][1] = 777; cand.spine_prob[0][1] = 0.34f;   // matches [5, 6, 7, 777] -> 778, 779, 780!
        for (int d = 1; d < 4; ++d) {
            cand.spine_tok[d][0] = 888 + d; cand.spine_prob[d][0] = 0.60f; cand.spine_conf[d] = 0.60f;
        }
        TreePlan16 p = build_hybrid_spec_tree(7, 64, cand, hist, cfg, cost, 0.5f, 0.0f, 0.0f, true);
        CHECK(p.validate() && !p.is_linear(), "post-fork graft plan must branch and validate");
        bool has_graft = false;
        for (int u = 1; u < p.T; ++u) {
            if (p.source[u] == SpecSource::POST_FORK_SUFFIX && p.tok[u] == 778) has_graft = true;
        }
        CHECK(has_graft, "post-fork suffix graft 778 must be attached off runner-up 777");
    }

    // 4. Suffix-only multi-branch fallback (no DSpark)
    {
        std::vector<int32_t> hist = {1, 2, 3, 4, 5, 10, 11, 12, 99, 1, 2, 3, 4, 5, 20, 21, 22, 88, 1, 2, 3, 4};
        DsparkTreeCand empty;
        TreePlan16 p = build_hybrid_spec_tree(5, 64, empty, hist, cfg, cost, 0.5f, 0.0f, 0.0f, true);
        CHECK(p.validate() && p.T >= 4, "suffix-only fallback must build valid proposals");
    }

    // 5. Online cost model convergence (flat vs steep slope)
    {
        SpecCostModel cm;
        for (int i = 0; i < 40; ++i) {
            cm.observe_verify(1, false, 30.0);
            cm.observe_verify(6, false, 45.0);
            cm.observe_verify(8, false, 51.0);
            cm.observe_verify(8, true, 51.4);
        }
        CHECK(cm.base_ms > 25.0 && cm.base_ms < 35.0, "cost model base_ms out of range");
        CHECK(cm.slope_ms > 1.5 && cm.slope_ms < 4.5, "cost model slope_ms out of range");
        CHECK(cm.tree_ovh_ms >= 0.0 && cm.tree_ovh_ms < 2.0, "cost model tree_ovh_ms out of range");
    }

    std::printf("PASS: test_hybrid_knapsack_workloads\n");
}

void test_chi2_losslessness_400k() {
    // 2-step joint distribution over 6-token alphabet -> 36 joint (t1, t2) bins, df = 35.
    // Tests BOTH:
    //  (A) verify_tree_direct (direct target draw coupling — used on GPU in strata-dsv41)
    //  (B) verify_tree_leviathan_cpu (exact multi-child Leviathan residual rejection sampling)
    constexpr int V = 6;
    constexpr int kTrials = 400000;

    // Target step-1 distribution p0[V], and step-2 conditional distribution p1[t1][V]
    const std::vector<double> p0 = {0.34, 0.26, 0.16, 0.11, 0.08, 0.05};
    const std::vector<std::vector<double>> p1 = {
        {0.10, 0.38, 0.22, 0.14, 0.10, 0.06},
        {0.28, 0.12, 0.30, 0.15, 0.09, 0.06},
        {0.15, 0.25, 0.10, 0.28, 0.12, 0.10},
        {0.20, 0.18, 0.22, 0.12, 0.18, 0.10},
        {0.14, 0.16, 0.20, 0.20, 0.15, 0.15},
        {0.25, 0.20, 0.15, 0.15, 0.15, 0.10},
    };

    // Tree rooted at dummy y=0:
    //  depth-1 children: 0 (spine), 1 (fork), 2 (fork) -> total depth-1 hit prob = 0.34 + 0.26 + 0.16 = 0.76!
    //  depth-2 children: off 0 -> {1, 2}; off 1 -> {2, 0}
    TreePlan16 plan;
    plan.reset(0);
    const int c0 = plan.add_node(0, 0, SpecSource::DSPARK_SPINE, 0.34f, 0.34f, 0.34f, true);
    const int c1 = plan.add_node(0, 1, SpecSource::DSPARK_FORK, 0.26f, 0.26f, 0.26f, false);
    const int c2 = plan.add_node(0, 2, SpecSource::DSPARK_FORK, 0.16f, 0.16f, 0.16f, false);
    plan.add_node(c0, 1, SpecSource::DSPARK_SPINE, 0.38f, 0.38f, 0.13f, true);
    plan.add_node(c0, 2, SpecSource::DSPARK_FORK, 0.22f, 0.22f, 0.07f, false);
    plan.add_node(c1, 2, SpecSource::DSPARK_FORK_CONT, 0.30f, 0.30f, 0.08f, false);
    plan.add_node(c1, 0, SpecSource::POST_FORK_SUFFIX, 0.28f, 0.28f, 0.07f, false);
    plan.finalize();
    (void) c2;

    std::vector<std::vector<double>> node_p((size_t) plan.T);
    node_p[0] = p0;
    for (int u = 1; u < plan.T; ++u) {
        if (plan.depth[u] == 1) node_p[(size_t) u] = p1[(size_t) plan.tok[u]];
        else node_p[(size_t) u] = p0;   // leaf bonus not used for 2-token joint (t1, t2)
    }

    auto sample_cat = [](const std::vector<double>& p, double u) -> int {
        double cum = 0.0;
        for (int v = 0; v < (int) p.size(); ++v) {
            cum += p[(size_t) v];
            if (u < cum) return v;
        }
        return (int) p.size() - 1;
    };

    auto check_chi2 = [&](const char* name, const std::vector<int64_t>& counts, double hit1_rate) {
        double chi2 = 0.0, max_z = 0.0;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double) kTrials * p0[(size_t) a] * p1[(size_t) a][(size_t) b];
                const double diff = (double) counts[(size_t) (a * V + b)] - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
            }
        }
        std::printf("PASS: chi2 [%s] trials=%d df=35 chi2=%.2f max_z=%.2f hit1=%.4f (want 0.7600)\n", name, kTrials,
                    chi2, max_z, hit1_rate);
        CHECK(chi2 < 75.0 && max_z < 4.5, "chi2 losslessness check failed");
        CHECK(std::fabs(hit1_rate - 0.76) < 0.005, "depth-1 acceptance must achieve exact upper bound sum p(c)=0.76");
    };

    // (A) Direct target draw coupling
    {
        std::mt19937_64 rng(42);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<int64_t> counts(V * V, 0);
        int64_t hit1 = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            int draws[kTreeMax];
            // Shared depth RNG: depth 0 uses u0, depth 1 uses u1 (identical to Philox(seed, counter + depth[u])!)
            const double u0 = u01(rng), u1 = u01(rng), u2 = u01(rng);
            for (int u = 0; u < plan.T; ++u) {
                const double uu = (plan.depth[u] == 0) ? u0 : (plan.depth[u] == 1 ? u1 : u2);
                draws[u] = sample_cat(node_p[(size_t) u], uu);
            }
            int acc = 0, next = -1;
            std::vector<int> emitted;
            TreeVerifyMeta meta;
            verify_tree_direct(plan, draws, acc, next, emitted, meta);
            if (acc >= 1) ++hit1;
            const int t1 = emitted[0];
            const int t2 = (emitted.size() >= 2) ? emitted[1] : sample_cat(p1[(size_t) t1], u1);
            // Bit-identical check against sequential T=1 with the same (u0, u1)!
            const int ref_t1 = sample_cat(p0, u0);
            const int ref_t2 = sample_cat(p1[(size_t) ref_t1], u1);
            CHECK(t1 == ref_t1 && t2 == ref_t2, "direct tree draw must be 100% bit-identical to sequential T=1");
            ++counts[(size_t) (t1 * V + t2)];
        }
        check_chi2("direct_target_draw", counts, (double) hit1 / (double) kTrials);
    }

    // (B) Multi-child Leviathan residual tree rejection sampling
    {
        std::mt19937_64 rng(1337);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<int64_t> counts(V * V, 0);
        int64_t hit1 = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            int acc = 0, next = -1;
            std::vector<int> emitted;
            verify_tree_leviathan_cpu(plan, node_p, [&]() { return u01(rng); }, acc, next, emitted);
            if (acc >= 1) ++hit1;
            const int t1 = emitted[0];
            const int t2 = (emitted.size() >= 2) ? emitted[1] : sample_cat(p1[(size_t) t1], u01(rng));
            ++counts[(size_t) (t1 * V + t2)];
        }
        check_chi2("leviathan_residual_tree", counts, (double) hit1 / (double) kTrials);
    }
}

void test_telemetry_contract() {
    SpecTreeTelemetry tel;
    // Record a linear round (4 accepted) and a rescued tree round (1 spine + 2 fork branch = 3 accepted)
    TreeVerifyMeta m1;
    m1.used_tree = false; m1.tree_nodes = 6; m1.tree_depth = 5; m1.max_width = 1; m1.branching_factor = 1.0;
    m1.primary_spine_acc = 4; m1.acc_dspark_mtp = 4; m1.reject_depth = 4;
    m1.acc_top1_prob_sum = 3.6f; m1.acc_top1_prob_n = 4; m1.rej_top1_prob_sum = 0.5f; m1.rej_top1_prob_n = 1;
    m1.propose_ms = 3.5; m1.verify_ms = 42.0; m1.commit_ms = 0.2;
    tel.record_round(5, 4, m1);

    TreeVerifyMeta m2;
    m2.used_tree = true; m2.tree_nodes = 8; m2.tree_depth = 4; m2.max_width = 3; m2.branching_factor = 1.75;
    m2.primary_spine_acc = 1; m2.fork_branch_acc = 2; m2.fork_rescued = true; m2.fork_rescue_bonus = 2;
    m2.acc_dspark_mtp = 2; m2.acc_post_fork_suffix = 1; m2.reject_depth = 3;
    m2.propose_ms = 3.8; m2.verify_ms = 44.5; m2.commit_ms = 0.3;
    tel.record_round(7, 3, m2);
    tel.record_plain(36.0);

    CHECK(tel.verify_rounds == 2 && tel.plain_rounds == 1, "round counts mismatch");
    CHECK(tel.draft_tokens_proposed == 12 && tel.draft_tokens_accepted == 7, "proposed/accepted totals mismatch");
    CHECK(tel.linear_rounds == 1 && tel.tree_rounds == 1, "linear/tree round split mismatch");
    CHECK(tel.primary_spine_accepted + tel.fork_branch_accepted == tel.draft_tokens_accepted,
          "spine + fork must sum to draft_tokens_accepted");
    CHECK(tel.fork_rescue_rounds == 1 && tel.fork_rescue_bonus_tokens == 2, "fork rescue counters mismatch");
    CHECK(tel.accepted_dspark_mtp + tel.accepted_dspark_fork_cont + tel.accepted_suffix_spine +
              tel.accepted_post_fork_suffix_graft + tel.accepted_suffix_branch ==
          tel.draft_tokens_accepted,
          "source attribution must sum to draft_tokens_accepted");

    const std::string js = tel.format_json(55.25, 180.5);
    const char* req_keys[] = {
        "\"verify_rounds\":2", "\"draft_tokens_proposed\":12", "\"draft_tokens_accepted\":7",
        "\"mean_accepted_per_round\":", "\"acceptance_rate\":", "\"mean_accept_streak\":",
        "\"p50_accept_streak\":", "\"p90_accept_streak\":", "\"max_accept_streak\":4",
        "\"accept_streak_hist\":", "\"linear_rounds\":1", "\"tree_rounds\":1",
        "\"mean_tree_nodes\":", "\"mean_tree_depth\":", "\"mean_branching_factor\":",
        "\"max_branching_width\":3", "\"primary_spine_accepted\":5", "\"fork_branch_accepted\":2",
        "\"fork_rescue_rounds\":1", "\"fork_rescue_bonus_tokens\":2",
        "\"accepted_dspark_mtp\":6", "\"accepted_suffix_spine\":0", "\"accepted_post_fork_suffix_graft\":1",
        "\"reject_depth_hist\":", "\"mean_top1_prob_accepted\":", "\"mean_top1_prob_rejected\":",
        "\"avg_propose_ms\":", "\"avg_verify_ms\":", "\"avg_commit_ms\":",
        "\"tok_per_s\":55.25", "\"ttft_ms\":180.50",
    };
    for (const char* k : req_keys) {
        CHECK(js.find(k) != std::string::npos, (std::string("missing telemetry JSON key: ") + k).c_str());
    }
    std::printf("PASS: test_telemetry_contract\n");
}

}  // namespace

int main() {
    test_tree_plan_invariants();
    test_engram_ancestor_hashing();
    test_compressor_schedule_and_compaction();
    test_hybrid_knapsack_workloads();
    test_chi2_losslessness_400k();
    test_telemetry_contract();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_spec_tree_cpu_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_spec_tree_cpu_test: ALL 6 TESTS PASSED\n");
    return 0;
}
