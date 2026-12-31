// ncx_spec_tree_cpu_test.cpp - Pure-CPU unit tests for ncx hybrid linear+tree speculative decoding & standard telemetry.
// Covers:
//   1. Config parsing (opt-in default OFF, env/CLI precedence, bounds clamping, stats flags)
//   2. Exhaustive DFS 2-slot stack & exact 3-tap conv ancestor proof over ALL 5,914 labeled rooted trees of size T = 1..8
//   3. Hybrid expected-gain knapsack: edit linear protection, prose/agentic sparse forks, post-fork suffix grafting,
//      depth-0 neural fork continuation, Bayesian agreement boost, and Ultra suffix-only multi-branch tree
//   4. 400,000-trial 2-token joint chi-squared losslessness proof (Direct Target Sample Match + Leviathan Residual)
//      plus bit-identical parity against plain T=1 sampled decode at identical RNG seed
//   5. Exact EOS handling (never fed into commit_path)
//   6. Standard Speculative Telemetry Contract counter invariants & JSON schema validation
#include "ncx_spec_tree.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace ncx::spectree;

static int g_fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_fails; \
    } \
} while (0)

static void test_setenv(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void test_unsetenv(const char* k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

// 1. Config parsing
static void test_config() {
    test_unsetenv("NCX_DRAFT_TREE");
    test_unsetenv("NCX_SPEC_STATS");
    test_unsetenv("STRATA_SPEC_STATS");
    test_unsetenv("NCX_DRAFT_TREE_ADAPT");
    {
        SpecTreeConfig c = SpecTreeConfig::parse(-1, false);
        CHECK(!c.enabled(), "default draft_tree must be OFF");
        CHECK(c.mode == 0, "default mode == 0");
        CHECK(!c.stats, "default stats == false");
        CHECK(c.adapt, "default adapt == true");
    }
    test_setenv("NCX_DRAFT_TREE", "1");
    test_setenv("STRATA_SPEC_STATS", "1");
    {
        SpecTreeConfig c = SpecTreeConfig::parse(-1, false);
        CHECK(c.enabled() && c.mode == 1, "env NCX_DRAFT_TREE=1 enables auto mode");
        CHECK(c.stats, "STRATA_SPEC_STATS=1 enables stats");
        CHECK(c.max_nodes(8) == 8, "auto mode uses full engine_max_t <= 8");
        CHECK(c.max_nodes(6) == 6, "auto mode clamps to engine_max_t");
    }
    {
        SpecTreeConfig c = SpecTreeConfig::parse(0, false);
        CHECK(!c.enabled(), "CLI --draft-tree 0 overrides env");
    }
    {
        SpecTreeConfig c = SpecTreeConfig::parse(99, true);
        CHECK(c.mode == MAX_T && c.stats, "CLI clamps mode to MAX_T and enables stats");
        CHECK(c.max_nodes(1) == 1, "explicit mode must never exceed engine_max_t=1");
        CHECK(c.max_nodes(4) == 4, "explicit mode respects engine_max_t=4");
    }
    test_unsetenv("NCX_DRAFT_TREE");
    test_unsetenv("STRATA_SPEC_STATS");
}

// 2. Exhaustive DFS 2-slot stack & exact path fidelity over ALL rooted ordered trees of size 1..8
static void enumerate_parent_trees(int n, int idx, std::vector<int>& par, std::function<void(const std::vector<int>&)> cb) {
    if (idx == n) {
        cb(par);
        return;
    }
    for (int p = 0; p < idx; ++p) {
        par[idx] = p;
        enumerate_parent_trees(n, idx + 1, par, cb);
    }
}

static void verify_schedule_on_tree(const TreePlan8& plan) {
    CHECK(plan.validate(), "tree plan failed validate()");
    const GdpTreeSchedule sch = build_gdp_tree_schedule(plan);
    CHECK(sch.T == plan.T, "schedule T mismatch");
    CHECK(sch.max_stack <= MAX_DFS_STACK, "schedule exceeded MAX_DFS_STACK=2!");

    // Simulate a deterministic non-commutative state hash along the DFS schedule and compare to direct root->u replay
    auto step_state = [](uint64_t s, int node, int p1, int p2, int p3) -> uint64_t {
        uint64_t x = s * 0x9E3779B97F4A7C15ull + (uint64_t)(node + 1) * 0xBF58476D1CE4E5B9ull;
        x ^= ((uint64_t)(p1 + 2) << 11) ^ ((uint64_t)(p2 + 2) << 23) ^ ((uint64_t)(p3 + 2) << 37);
        x ^= x >> 30;
        x *= 0x94D049BB133111EBull;
        return x;
    };

    const uint64_t init_state = 0x123456789ABCDEF0ull;
    uint64_t expected[MAX_T] = {};
    for (int u = 0; u < plan.T; ++u) {
        uint64_t s = init_state;
        for (int k = 0; k <= (int)plan.depth[u]; ++k) {
            const int v = plan.anc_list[u][k];
            const int p1 = plan.parent[v];
            const int p2 = (p1 >= 0) ? plan.parent[p1] : -1;
            const int p3 = (p2 >= 0) ? plan.parent[p2] : -1;
            s = step_state(s, v, p1, p2, p3);
        }
        expected[u] = s;
    }

    uint64_t cur = init_state;
    uint64_t stk[MAX_DFS_STACK] = {};
    uint64_t got[MAX_T] = {};
    int visited[MAX_T] = {};
    for (int i = 0; i < sch.T; ++i) {
        const GdpTreeStep& st = sch.steps[i];
        CHECK(st.node < plan.T, "step node in range");
        CHECK(st.load_slot >= -1 && st.load_slot < MAX_DFS_STACK, "load_slot in range");
        CHECK(st.save_slot >= -1 && st.save_slot < MAX_DFS_STACK, "save_slot in range");
        if (st.load_slot >= 0) cur = stk[st.load_slot];
        cur = step_state(cur, st.node, st.p1, st.p2, st.p3);
        got[st.node] = cur;
        ++visited[st.node];
        if (st.save_slot >= 0) stk[st.save_slot] = cur;
    }
    for (int u = 0; u < plan.T; ++u) {
        CHECK(visited[u] == 1, "each node visited exactly once");
        CHECK(got[u] == expected[u], "DFS state hash matches exact sequential root->u replay");
    }
}

static void test_exhaustive_dfs_trees() {
    int total_trees = 0;
    for (int n = 1; n <= MAX_T; ++n) {
        std::vector<int> par((size_t)n, -1);
        enumerate_parent_trees(n, 1, par, [&](const std::vector<int>& p) {
            TreePlan8 plan;
            plan.init_root(100);
            for (int u = 1; u < n; ++u) {
                const int added = plan.add_node((int8_t)p[u], 1000 + u, NodeSource::DMTP_SPINE, 0.5f, 0.5f, u == 1);
                CHECK(added == u, "node index matches topological order");
            }
            verify_schedule_on_tree(plan);
            ++total_trees;
        });
    }
    // Total labeled parent arrays sum_{n=1}^8 (n-1)! = 1 + 1 + 2 + 6 + 24 + 120 + 720 + 5040 = 5914!
    CHECK(total_trees == 5914, "exhaustively verified all 5,914 topological trees of size T=1..8");
    std::printf("  [PASS] exhaustive DFS 2-slot stack & conv-ancestor proof (%d trees of T=1..8)\n", total_trees);
}

// 3. Hybrid knapsack: edit linear protection, sparse forks, post-fork suffix grafting, neural fork cont, Ultra multi-branch
static void test_hybrid_knapsack() {
    auto cost_lin = [](int t) { return 10.0 * (1.0 + 0.16 * (t - 1)); };
    auto cost_tree = [](int t) { return 10.0 * (1.0 + 0.165 * (t - 1)); };

    // 3a. Locked copy-edit -> must select 100% pure linear spine (zero tree overhead!)
    {
        TreeBuildInput in;
        in.y_cur = 10;
        in.max_t = 8;
        in.budget = 64;
        in.cfg.mode = 1;
        in.cfg.adapt = true;
        in.plain_rate = 1.0 / 10.0;
        in.cost_lin = cost_lin;
        in.cost_tree = cost_tree;
        in.ema_accept = 6.5;
        in.look_branches.push_back(SuffixBranch{{21, 22, 23, 24, 25, 26, 27}, 12, 0.96});
        const TreeBuildOutput out = build_hybrid_spec_tree(in);
        CHECK(out.plan.validate(), "edit plan valid");
        CHECK(out.plan.T == 8, "edit uses full 8-node spine");
        CHECK(out.plan.is_linear() && !out.chose_tree, "edit stays 100% pure linear");
    }

    // 3b. Prose / high-entropy DMTP-5 with strong runner-ups -> must fork and beat linear!
    {
        TreeBuildInput in;
        in.y_cur = 10;
        in.max_t = 8;
        in.budget = 64;
        in.cfg.mode = 1;
        in.cfg.adapt = true;
        in.plain_rate = 1.0 / 10.0;
        in.draft_ms = 0.8;
        in.cost_lin = cost_lin;
        in.cost_tree = cost_tree;
        in.dmtp.len = 4;
        for (int d = 0; d < 4; ++d) {
            in.dmtp.n_top[d] = 3;
            in.dmtp.tok[d][0] = 100 + d;
            in.dmtp.tok[d][1] = 200 + d;
            in.dmtp.tok[d][2] = 300 + d;
            in.dmtp.prob[d][0] = 0.45f;
            in.dmtp.prob[d][1] = 0.34f;
            in.dmtp.prob[d][2] = 0.14f;
            in.dmtp.q_cal[d][0] = 0.45;
            in.dmtp.q_cal[d][1] = 0.32;
            in.dmtp.q_cal[d][2] = 0.12;
        }
        // Attach a post-fork suffix graft ONLY when runner-up token 200 is chosen!
        in.look_q_fn = [](int) { return 0.92; };
        in.propose_after = [](const int32_t* extra, int extra_n, int max_k, int32_t* out_t, int& mlen) -> int {
            if (extra_n == 1 && extra[0] == 200) {
                mlen = 8;
                const int k = std::min(max_k, 3);
                for (int i = 0; i < k; ++i) out_t[i] = 500 + i;
                return k;
            }
            return 0;
        };
        const TreeBuildOutput out = build_hybrid_spec_tree(in);
        CHECK(out.plan.validate(), "prose+graft plan valid");
        CHECK(!out.plan.is_linear() && out.chose_tree, "prose+graft selects hybrid tree");
        bool found_fork = false, found_post_fork_sfx = false;
        for (int u = 1; u < out.plan.T; ++u) {
            if (out.plan.source[u] == NodeSource::DMTP_FORK && out.plan.tok[u] == 200) found_fork = true;
            if (out.plan.source[u] == NodeSource::POST_FORK_SUFFIX && out.plan.tok[u] == 500) found_post_fork_sfx = true;
        }
        CHECK(found_fork, "knapsack includes depth-0 runner-up fork 200");
        CHECK(found_post_fork_sfx, "knapsack grafts POST_FORK_SUFFIX continuation off fork 200");
    }

    // 3c. Ultra suffix-only multi-branch tree (no DMTP-5 loaded)
    {
        TreeBuildInput in;
        in.y_cur = 10;
        in.max_t = 8;
        in.budget = 64;
        in.cfg.mode = 1;
        in.cfg.adapt = true;
        in.plain_rate = 1.0 / 10.0;
        in.cost_lin = cost_lin;
        in.cost_tree = cost_tree;
        in.look_branches.push_back(SuffixBranch{{40, 41, 42}, 6, 0.72});
        in.look_branches.push_back(SuffixBranch{{50, 51, 52}, 6, 0.72});
        const TreeBuildOutput out = build_hybrid_spec_tree(in);
        CHECK(out.plan.validate(), "Ultra multi-branch suffix plan valid");
        CHECK(!out.plan.is_linear() && out.chose_tree, "Ultra suffix-only tree branches across distinct matches");
        CHECK(out.plan.find_child(0, 40) > 0 && out.plan.find_child(0, 50) > 0, "both suffix branches present under root");
    }
    std::printf("  [PASS] hybrid expected-gain knapsack (edit linear protection, forks, post-fork suffix graft, Ultra suffix-tree)\n");
}

// 4. 400,000-trial 2-token joint chi-squared losslessness proof + bit-identical T=1 parity
static void test_lossless_chi2_400k() {
    constexpr int V = 6;
    constexpr int TRIALS = 400000;
    // Non-uniform target distribution at depth 0 and conditional target distributions at depth 1
    const double p0[V] = {0.34, 0.26, 0.17, 0.11, 0.07, 0.05};
    const double p1[V][V] = {
        {0.10, 0.40, 0.20, 0.15, 0.10, 0.05},
        {0.35, 0.10, 0.25, 0.15, 0.10, 0.05},
        {0.08, 0.12, 0.35, 0.25, 0.12, 0.08},
        {0.20, 0.20, 0.20, 0.15, 0.15, 0.10},
        {0.05, 0.10, 0.15, 0.20, 0.30, 0.20},
        {0.15, 0.15, 0.15, 0.15, 0.20, 0.20},
    };

    // Use token IDs 100..105 (distinct from EOS_TOK=2) so all 6 tokens are non-EOS normal tokens
    constexpr int TOK0 = 100;
    // Build a branching tree: root(0) -> {1(tok=100), 2(tok=101), 3(tok=102)}, 1 -> {4(tok=101), 5(tok=102)}, 2 -> {6(tok=100), 7(tok=102)}
    TreePlan8 plan;
    plan.init_root(99);
    const int n1 = plan.add_node(0, TOK0 + 0, NodeSource::DMTP_SPINE, 0.34f, 0.34f, true);
    const int n2 = plan.add_node(0, TOK0 + 1, NodeSource::DMTP_FORK, 0.26f, 0.34f, false);
    plan.add_node(0, TOK0 + 2, NodeSource::DMTP_FORK, 0.17f, 0.34f, false);
    plan.add_node((int8_t)n1, TOK0 + 1, NodeSource::DMTP_SPINE, 0.136f, 0.40f, true);
    plan.add_node((int8_t)n1, TOK0 + 2, NodeSource::DMTP_FORK, 0.068f, 0.40f, false);
    plan.add_node((int8_t)n2, TOK0 + 0, NodeSource::POST_FORK_SUFFIX, 0.091f, -1.0f, false);
    plan.add_node((int8_t)n2, TOK0 + 2, NodeSource::DMTP_FORK_CONT, 0.065f, -1.0f, false);
    CHECK(plan.validate() && plan.T == 8, "chi2 test tree valid");

    auto draw_p = [](const double* p, std::mt19937_64& rng) -> int {
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        double acc = 0.0;
        for (int x = 0; x < V; ++x) {
            acc += p[x];
            if (r <= acc) return x;
        }
        return V - 1;
    };

    // (A) Direct Target Sample Match: verify 100% bit-identical parity with plain T=1 AND exact 400K chi2
    {
        std::mt19937_64 rng_tree(20261225ULL);
        std::mt19937_64 rng_plain(20261225ULL);
        uint64_t obs[V * V] = {};
        uint64_t bit_mismatches = 0;
        uint64_t hits0 = 0;
        for (int tr = 0; tr < TRIALS; ++tr) {
            // Plain T=1 draws 2 tokens (y0, y1)
            const int py0 = draw_p(p0, rng_plain);
            const int py1 = draw_p(p1[py0], rng_plain);

            // Tree walk emits 1 or 2 tokens; if 1 emitted (depth-0 miss), run plain step for y1
            const TreeWalkResult wr = walk_spec_tree(plan, 2, [&](int u) -> int {
                if (u == 0) return TOK0 + draw_p(p0, rng_tree);
                return TOK0 + draw_p(p1[plan.tok[u] - TOK0], rng_tree);
            });
            int ty0 = wr.emitted[0] - TOK0;
            int ty1 = (wr.n_emitted >= 2) ? (wr.emitted[1] - TOK0) : draw_p(p1[ty0], rng_tree);
            if (wr.n_accepted >= 1) ++hits0;
            if (ty0 != py0 || ty1 != py1) ++bit_mismatches;
            ++obs[ty0 * V + ty1];
        }
        CHECK(bit_mismatches == 0, "Direct Target Sample Match must be 100% bit-identical to plain T=1!");

        double chi2 = 0.0, max_z = 0.0;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double)TRIALS * p0[a] * p1[a][b];
                const double diff = (double)obs[a * V + b] - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
            }
        }
        const double hit_rate = (double)hits0 / (double)TRIALS;
        const double expected_hit = p0[0] + p0[1] + p0[2];  // 0.77 exact upper bound!
        CHECK(chi2 < 68.0, "Direct Target Sample Match chi2 (df=35) out of range");
        CHECK(max_z < 4.0, "Direct Target Sample Match max |z| >= 4.0");
        CHECK(std::fabs(hit_rate - expected_hit) < 0.005, "depth-0 hit rate must match exact sum p(children)=0.77");
        std::printf("  [PASS] 400K chi2 Direct Target Sample Match: chi2=%.2f (df=35), max_z=%.2f, hit0=%.4f (exact %.4f), T=1 bit-mismatches=%llu\n",
                    chi2, max_z, hit_rate, expected_hit, (unsigned long long)bit_mismatches);
    }

    // (B) Leviathan One-Hot Primary + Exact Residual Tree Rejection Sampling: 400K chi2
    {
        std::mt19937_64 rng(99887766ULL);
        uint64_t obs[V * V] = {};
        uint64_t hits0 = 0;
        for (int tr = 0; tr < TRIALS; ++tr) {
            const TreeWalkResult wr = walk_spec_tree(plan, 2, [&](int u) -> int {
                const int fc = plan.first_child(u);
                const int32_t c0 = (fc > 0) ? (plan.tok[fc] - TOK0) : -1;
                if (u == 0) return TOK0 + sample_leviathan_tree_node(p0, V, c0, rng);
                return TOK0 + sample_leviathan_tree_node(p1[plan.tok[u] - TOK0], V, c0, rng);
            });
            int ty0 = wr.emitted[0] - TOK0;
            int ty1 = (wr.n_emitted >= 2) ? (wr.emitted[1] - TOK0) : draw_p(p1[ty0], rng);
            if (wr.n_accepted >= 1) ++hits0;
            ++obs[ty0 * V + ty1];
        }
        double chi2 = 0.0, max_z = 0.0;
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                const double exp_c = (double)TRIALS * p0[a] * p1[a][b];
                const double diff = (double)obs[a * V + b] - exp_c;
                chi2 += (diff * diff) / exp_c;
                const double z = std::fabs(diff) / std::sqrt(exp_c);
                if (z > max_z) max_z = z;
            }
        }
        const double hit_rate = (double)hits0 / (double)TRIALS;
        CHECK(chi2 < 68.0, "Leviathan tree residual chi2 (df=35) out of range");
        CHECK(max_z < 4.0, "Leviathan tree residual max |z| >= 4.0");
        CHECK(std::fabs(hit_rate - 0.77) < 0.005, "Leviathan depth-0 hit rate matches exact 0.77");
        std::printf("  [PASS] 400K chi2 Leviathan Tree Residual:   chi2=%.2f (df=35), max_z=%.2f, hit0=%.4f (exact 0.7700)\n",
                    chi2, max_z, hit_rate);
    }
}

// 5. EOS handling: accepted EOS stops immediately without feeding EOS into commit_path
static void test_eos_handling() {
    TreePlan8 plan;
    plan.init_root(50);
    const int n1 = plan.add_node(0, 60, NodeSource::DMTP_SPINE, 0.8f, 0.8f, true);
    plan.add_node((int8_t)n1, EOS_TOK, NodeSource::DMTP_SPINE, 0.7f, 0.7f, true);
    plan.add_node(0, 70, NodeSource::DMTP_FORK, 0.2f, 0.8f, false);

    // Target emits 60 at root, then EOS at node 1
    const TreeWalkResult wr = walk_spec_tree(plan, 16, [&](int u) -> int {
        return (u == 0) ? 60 : EOS_TOK;
    });
    CHECK(wr.hit_eos, "EOS detected");
    CHECK(wr.n_accepted == 1, "only non-EOS draft accepted");
    CHECK(wr.commit_path.n_commit == 2 && wr.commit_path.idx[0] == 0 && wr.commit_path.idx[1] == 1,
          "commit_path stops before EOS (never feeds EOS)");
    CHECK(wr.n_emitted == 2 && wr.emitted[0] == 60 && wr.emitted[1] == EOS_TOK, "emits accepted draft + EOS bonus");
    std::printf("  [PASS] exact EOS handling (never feeds EOS into commit_path)\n");
}

// 6. Standard Speculative Telemetry Contract invariants & JSON schema
static void test_telemetry_contract() {
    SpecTreeTelemetry tel;

    // Round 1: Plain (T=1)
    {
        TreePlan8 p;
        p.init_root(1);
        auto wr = walk_spec_tree(p, 16, [](int) { return 42; });
        tel.record_round(p, wr, 0.1, 10.0, 0.0);
    }
    // Round 2: Linear PRED (3 accepted)
    {
        TreePlan8 p;
        p.init_root(1);
        p.add_node(0, 10, NodeSource::PRED, 0.9f, -1.0f, true);
        p.add_node(1, 11, NodeSource::PRED, 0.8f, -1.0f, true);
        p.add_node(2, 12, NodeSource::PRED, 0.7f, -1.0f, true);
        int picks[4] = {10, 11, 12, 99};
        auto wr = walk_spec_tree(p, 16, [&](int u) { return picks[u]; });
        tel.record_round(p, wr, 0.05, 12.0, 0.2);
    }
    // Round 3: Hybrid Tree Fork Rescue + Post-Fork Suffix Graft! (2 fork tokens accepted)
    {
        TreePlan8 p;
        p.init_root(1);
        p.add_node(0, 20, NodeSource::DMTP_SPINE, 0.50f, 0.50f, true);
        const int fk = p.add_node(0, 30, NodeSource::DMTP_FORK, 0.35f, 0.50f, false);
        p.add_node((int8_t)fk, 31, NodeSource::POST_FORK_SUFFIX, 0.30f, -1.0f, false);
        // Root picks 30 (fork rescue!), fork picks 31 (post-fork suffix!), node 3 picks 99 (bonus)
        int picks[4] = {30, 88, 31, 99};
        auto wr = walk_spec_tree(p, 16, [&](int u) { return picks[u]; });
        CHECK(wr.fork_rescued && wr.n_accepted == 2 && !wr.commit_path.is_linear, "fork rescue + non-linear commit");
        CHECK(wr.acc_dmtp == 1 && wr.acc_post_fork_suffix == 1, "exact fork + post-fork suffix attribution");
        tel.record_round(p, wr, 0.8, 13.0, 0.3);
    }
    // Round 4: Hybrid Tree Primary Spine Accept (2 spine tokens accepted: DMTP + SUFFIX_SPINE)
    {
        TreePlan8 p;
        p.init_root(1);
        const int s1 = p.add_node(0, 40, NodeSource::DMTP_SPINE, 0.92f, 0.92f, true);
        p.add_node((int8_t)s1, 41, NodeSource::SUFFIX_SPINE, 0.85f, -1.0f, true);
        p.add_node(0, 45, NodeSource::DMTP_FORK, 0.05f, 0.92f, false);
        int picks[4] = {40, 41, 77, 88};
        auto wr = walk_spec_tree(p, 16, [&](int u) { return picks[u]; });
        CHECK(!wr.fork_rescued && wr.n_accepted == 2 && wr.commit_path.is_linear, "primary spine accept is linear commit");
        tel.record_round(p, wr, 0.7, 13.0, 0.2);
    }

    CHECK(tel.check_invariants(), "telemetry invariants hold");
    CHECK(tel.verify_rounds == 3 && tel.plain_rounds == 1, "round counts");
    CHECK(tel.linear_rounds == 1 && tel.tree_rounds == 2, "linear vs tree round counts");
    CHECK(tel.draft_tokens_accepted == 7, "total accepted drafts == 3 + 2 + 2");
    CHECK(tel.primary_spine_accepted == 5 && tel.fork_branch_accepted == 2, "spine vs fork accepted");
    CHECK(tel.fork_rescue_rounds == 1 && tel.fork_rescue_bonus_tokens == 2, "fork rescue rounds & bonus tokens");
    CHECK(tel.accepted_pred == 3 && tel.accepted_dmtp == 2 && tel.accepted_suffix_spine == 1 && tel.accepted_post_fork_suffix_graft == 1,
          "exact source breakdown");
    CHECK(tel.n_top1_acc == 1 && tel.n_top1_rej == 1, "top1 confidence calibration counts");
    CHECK(tel.sum_top1_acc > tel.sum_top1_rej, "accepted top1 prob (0.92) > rejected top1 prob (0.50)");

    const std::string js = tel.to_json(95.5, 42.3, 1, true);
    const char* req_keys[] = {
        "\"verify_rounds\"", "\"draft_tokens_proposed\"", "\"draft_tokens_accepted\"",
        "\"mean_accepted_per_round\"", "\"acceptance_rate\"", "\"mean_accept_streak\"",
        "\"p50_accept_streak\"", "\"p90_accept_streak\"", "\"max_accept_streak\"",
        "\"accept_streak_hist\"", "\"4-5\"", "\"6-8\"", "\"9-12\"", "\"13-15\"", "\"16+\"",
        "\"linear_rounds\"", "\"tree_rounds\"", "\"cond_loop_rounds\"",
        "\"mean_accepted_linear_round\"", "\"mean_accepted_tree_round\"",
        "\"mean_tree_nodes\"", "\"mean_tree_depth\"", "\"mean_branching_factor\"", "\"max_branching_width\"",
        "\"primary_spine_accepted\"", "\"fork_branch_accepted\"",
        "\"fork_rescue_rounds\"", "\"fork_rescue_bonus_tokens\"",
        "\"accepted_dmtp\"", "\"accepted_suffix_spine\"", "\"accepted_post_fork_suffix_graft\"",
        "\"reject_depth_hist\"", "\"mean_top1_prob_accepted\"", "\"mean_top1_prob_rejected\"",
        "\"avg_propose_ms\"", "\"avg_verify_ms\"", "\"avg_commit_ms\"",
        "\"tok_per_s\"", "\"ttft_ms\""
    };
    for (const char* k : req_keys) {
        CHECK(js.find(k) != std::string::npos, k);
    }

    // E9 wide linear verify telemetry (K=31 > TreePlan8::MAX_T-1=7) without truncation
    SpecTreeTelemetry wide_tel;
    wide_tel.record_linear_round(31, 24, 25, 1, 0, 0.2, 22.0, 0.1);
    wide_tel.record_linear_round(10, 7, 8, 2, 4, 0.5, 14.0, 0.1);
    CHECK(wide_tel.check_invariants(), "wide E9 linear telemetry invariants hold");
    CHECK(wide_tel.verify_rounds == 2 && wide_tel.linear_rounds == 2 && wide_tel.tree_rounds == 0, "wide linear round counts");
    CHECK(wide_tel.draft_tokens_proposed == 41 && wide_tel.draft_tokens_accepted == 31, "wide linear proposed/accepted untrimmed");
    CHECK(wide_tel.max_accept_streak == 24 && wide_tel.streak_percentile(0.90) == 24, "wide streak > 16 tracked accurately");
    CHECK(wide_tel.accepted_dmtp == 4 && wide_tel.accepted_suffix_spine == 27, "wide DMTP + suffix split");
    uint64_t wh9[9];
    wide_tel.streak_histogram_9(wh9);
    CHECK(wh9[5] == 1 && wh9[8] == 1, "wide streak 7 in 6-8 bucket and 24 in 16+ bucket");

    std::printf("  [PASS] standard speculative telemetry contract & JSON schema\n");
}

int main() {
    std::printf("Running ncx_spec_tree_cpu_test...\n");
    test_config();
    test_exhaustive_dfs_trees();
    test_hybrid_knapsack();
    test_lossless_chi2_400k();
    test_eos_handling();
    test_telemetry_contract();
    if (g_fails != 0) {
        std::fprintf(stderr, "ncx_spec_tree_cpu_test FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL ncx_spec_tree_cpu_test CHECKS PASSED!\n");
    return 0;
}
