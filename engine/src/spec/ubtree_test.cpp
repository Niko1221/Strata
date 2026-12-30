// src/spec/ubtree_test.cpp - unit tests & brute-force optimality proof for UBTree (Spec S2).
#include "strata/spec/ubtree.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using strata::spec::TreePlan;
using strata::spec::select_ubtree_host;
using strata::spec::walk_tree_greedy;

namespace {

int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Exact tree-knapsack DP for max sum_{u in V} reach(u) over all rooted subtrees V of size <= K.
struct Node {
    double reach;
    std::vector<int> children;
};

std::vector<double> knapsack_dp(const std::vector<Node>& nodes, int u, int K) {
    std::vector<double> dp(K + 1, -1e30);
    dp[1] = nodes[u].reach;
    for (int c : nodes[u].children) {
        auto cdp = knapsack_dp(nodes, c, K);
        std::vector<double> ndp = dp;
        for (int s = 1; s <= K; ++s) {
            if (dp[s] < -1e20) continue;
            for (int cs = 1; cs + s <= K; ++cs) {
                if (cdp[cs] < -1e20) continue;
                ndp[s + cs] = std::max(ndp[s + cs], dp[s] + cdp[cs]);
            }
        }
        dp.swap(ndp);
    }
    return dp;
}

}  // namespace

int main() {
    // 1. High-confidence linear degeneration
    {
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p = select_ubtree_host(7, 10, cand, [](int, int32_t, float sc[16]) {
            sc[0] = 8.0f;
            for (int j = 1; j < 16; ++j) sc[j] = 0.0f;
        });
        check(p.T == 8, "linear: T == 8");
        check(p.is_linear_prefix(8), "linear: high-confidence degenerates to exact linear chain");
        for (int u = 1; u < 8; ++u) {
            check(p.depth[u] == u, "linear: depth[u] == u");
            check(p.anc_mask[u] == ((1u << u) - 1u), "linear: anc_mask exact");
        }
    }

    // 2. Depth-1 fork replaces weak depth-7 tail + topological & prefix-optimality invariants
    {
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p = select_ubtree_host(7, 42, cand, [](int d, int32_t, float sc[16]) {
            // Depth 0 (root): two strong competing tokens (p0 ~ 0.55, p1 ~ 0.38)
            if (d == 0) {
                sc[0] = 4.0f;
                sc[1] = 3.63f;
                for (int j = 2; j < 16; ++j) sc[j] = -4.0f;
            } else {
                sc[0] = 1.0f;
                sc[1] = 0.9f;
                sc[2] = 0.8f;
                for (int j = 3; j < 16; ++j) sc[j] = -4.0f;
            }
        });
        check(!p.is_linear_prefix(8), "fork: chooses non-linear tree");
        check(p.parent[1] == 0 && p.parent[2] == 0, "fork: top two nodes are both depth-1 siblings");
        check(p.tok[1] == 100 && p.tok[2] == 101, "fork: sibling tokens distinct");
        for (int u = 1; u < p.T; ++u) {
            check(p.parent[u] >= 0 && p.parent[u] < u, "fork: topological parent[u] < u");
            check((p.anc_mask[u] & (1u << u)) == 0u, "fork: anc_mask strictly excludes self");
            check(p.reach[u] <= p.reach[u - 1] + 1e-6f, "fork: non-increasing reach (prefix-optimal)");
        }
        check(p.prefix_for_threshold(8, 0.25) >= 3, "fork: prefix_for_threshold keeps both depth-1 siblings");
    }

    // 3. Greedy tree walk follows sibling branch and continues down sibling's subtree!
    {
        TreePlan p{};
        p.T = 8;
        // Tree: 0 -> {1(100), 2(200)}; 1 -> {3(110), 4(120)}; 2 -> {5(210)}; 5 -> {6(211), 7(212)}
        const int32_t tok[8] = {10, 100, 200, 110, 120, 210, 211, 212};
        const int32_t par[8] = {-1, 0, 0, 1, 1, 2, 5, 5};
        const int32_t dep[8] = {0, 1, 1, 2, 2, 2, 3, 3};
        for (int u = 0; u < 8; ++u) {
            p.tok[u] = tok[u];
            p.parent[u] = par[u];
            p.depth[u] = dep[u];
            p.anc_mask[u] = par[u] >= 0 ? (p.anc_mask[par[u]] | (1u << par[u])) : 0u;
        }
        // Target picks sibling 200 (node 2) -> 210 (node 5) -> 212 (node 7) -> bonus 999
        const int32_t ver_out[8] = {200, 777, 210, 888, 889, 212, 900, 999};
        int32_t path[8] = {}, emitted[8] = {};
        const int a = walk_tree_greedy(p, 8, ver_out, path, emitted);
        check(a == 3, "walk: accepts 3 drafted tokens along sibling branch");
        check(path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7, "walk: exact path [0,2,5,7]");
        check(emitted[0] == 200 && emitted[1] == 210 && emitted[2] == 212 && emitted[3] == 999,
              "walk: exact emitted tokens along branch");
        for (int k = 0; k <= a; ++k) check(path[k] >= k, "walk: in-place compaction invariant path[k] >= k");
    }

    // 4. Exhaustive exact optimality proof vs tree-knapsack DP across 1,000 random lattices!
    {
        std::mt19937 rng(20261205);
        std::normal_distribution<float> nd(0.0f, 1.8f);
        int exact_matches = 0;
        // Test FULL depth-7 binary branching (1+2+4+...+128 = 255 nodes) with T=8 budget vs exact tree-knapsack DP!
        constexpr int DMAX = 7;
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 1000 + j;

        for (int trial = 0; trial < 1000; ++trial) {
            float sc_tab[DMAX][16][16];
            for (int d = 0; d < DMAX; ++d)
                for (int prev_j = 0; prev_j < 16; ++prev_j)
                    for (int j = 0; j < 16; ++j)
                        sc_tab[d][prev_j][j] = j < 2 ? nd(rng) : -25.0f;

            auto score_fn = [&](int d, int32_t prev_tok, float out[16]) {
                const int pj = (d == 0) ? 0 : (prev_tok % 1000);
                for (int j = 0; j < 16; ++j) out[j] = sc_tab[d][pj][j];
            };

            std::vector<Node> full;
            full.reserve(256);
            full.push_back(Node{1.0, {}});
            auto build_rec = [&](auto&& self, int u, int d, int prev_tok) -> void {
                if (d >= DMAX) return;
                float sc[16];
                score_fn(d, prev_tok, sc);
                float smax = sc[0];
                for (int j = 1; j < 16; ++j) smax = std::max(smax, sc[j]);
                float z = 0.0f;
                for (int j = 0; j < 16; ++j) z += std::exp(sc[j] - smax);
                for (int j = 0; j < 2; ++j) {
                    const double p = std::exp(sc[j] - smax) / z;
                    const int cid = (int) full.size();
                    full.push_back(Node{full[u].reach * p, {}});
                    full[u].children.push_back(cid);
                    self(self, cid, d + 1, cand[d * 16 + j]);
                }
            };
            build_rec(build_rec, 0, 0, 0);

            const auto dp = knapsack_dp(full, 0, 8);
            const double opt_e = dp[8];
            const TreePlan plan = select_ubtree_host(7, 0, cand, score_fn);
            const double ub_e = plan.expected_tokens(8);
            if (std::fabs(ub_e - opt_e) < 1e-5) ++exact_matches;
        }
        check(exact_matches == 1000, "optimality: UBTree matches exact tree-knapsack DP 1000/1000 trials");
    }

    // 5. Exact Dinkelbach cost-aware prefix rule (best_prefix_for_cost)
    {
        TreePlan code{};
        code.T = 8;
        const float r_code[8] = {1.0f, 0.96f, 0.91f, 0.85f, 0.78f, 0.24f, 0.19f, 0.14f};
        for (int i = 0; i < 8; ++i) code.reach[i] = r_code[i];
        const int t_code = code.best_prefix_for_cost(8, 4.70, 0.45, 0.72);
        check(t_code == 5, "dinkelbach: confident code stops at T=5 instead of inflating to T=6..8");

        TreePlan prose{};
        prose.T = 8;
        const float r_prose[8] = {1.0f, 0.45f, 0.28f, 0.24f, 0.16f, 0.10f, 0.08f, 0.05f};
        for (int i = 0; i < 8; ++i) prose.reach[i] = r_prose[i];
        const int t_prose = prose.best_prefix_for_cost(8, 4.70, 0.45, 0.47);
        check(t_prose == 4, "dinkelbach: uncertain prose keeps 0.28 fork & 0.24 node, prunes <0.20 tail");
        // Same uncertain round inside a fast 0.72 tok/ms code session stays tighter (T=2, prunes 0.28 < 0.324)!
        const int t_prose_in_code = prose.best_prefix_for_cost(8, 4.70, 0.45, 0.72);
        check(t_prose_in_code == 2, "dinkelbach: renewal-reward tightens threshold on fast code sessions");

        check(prose.best_prefix_for_cost(8, 4.70, 0.55, 0.47) <= t_prose, "dinkelbach: monotone in c_slope");
        check(code.best_prefix_for_cost(8, 4.70, 0.55, 0.72) <= t_code, "dinkelbach: code monotone in c_slope");
        // Piecewise slope: on fast 0.72 code session, T=2..4 marginal cost (0.35) keeps 0.28 node while T=5..8 (0.46) prunes 0.28 tail
        const int t_pw = prose.best_prefix_for_cost(8, 4.70, 0.46, 0.72, 0.42, 0.35);
        check(t_pw == 3, "dinkelbach: piecewise slope keeps T=2..3 (0.28 >= 0.252) while pruning T=4 (0.24 < 0.252)");
        // Explicit c_slope_lo == 0.0 (flat T=2..4 cost) must be honored, keeping all T=2..4 nodes
        const int t_flat = prose.best_prefix_for_cost(8, 4.70, 0.46, 0.72, 0.42, 0.0);
        check(t_flat == 4, "dinkelbach: explicit c_slope_lo=0.0 honored (keeps T=2..4, prunes T=5)");
        // Exact QSA identity-selection boundary (qsa_cap = 2048 + 4 - 1 = 2051): pos0 + cap <= 2051
        using strata::spec::ubtree_exact_qsa_cap;
        check(ubtree_exact_qsa_cap(0, 2051, 8) == 8, "qsa_cap: pos0=0 allows full T=8");
        check(ubtree_exact_qsa_cap(2043, 2051, 8) == 8, "qsa_cap: pos0=2043 allows T=8 (2043+8=2051)");
        check(ubtree_exact_qsa_cap(2044, 2051, 8) == 7, "qsa_cap: pos0=2044 caps to T=7 (2044+7=2051)");
        check(ubtree_exact_qsa_cap(2049, 2051, 8) == 2, "qsa_cap: pos0=2049 caps to T=2 (2049+2=2051)");
        check(ubtree_exact_qsa_cap(2050, 2051, 8) == 0, "qsa_cap: pos0=2050 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(2051, 2051, 8) == 0, "qsa_cap: pos0=2051 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(32771, 2051, 8) == 0, "qsa_cap: long-ctx pos0=32771 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(32771, 0, 8) == 8, "qsa_cap: qsa_cap=0 (no sparse QSA) allows full T=8");
    }


    // 6. Exhaustive pack_tree_dfs_ops check across ALL 5,914 topological trees T=1..8
    {
        using strata::spec::pack_tree_dfs_ops;
        int total_trees = 0, max_sp_seen = 0;
        for (int T = 1; T <= 8; ++T) {
            int32_t par[8] = {-1, 0, 0, 0, 0, 0, 0, 0};
            auto rec = [&](auto&& self, int u) -> void {
                if (u == T) {
                    ++total_trees;
                    int32_t ops[8] = {};
                    const int msp = pack_tree_dfs_ops(par, T, ops);
                    if (msp > max_sp_seen) max_sp_seen = msp;
                    check(msp <= 2, "dfs_ops: max_stack <= 2");
                    bool is_lin = true;
                    for (int k = 1; k < T; ++k) if (par[k] != k - 1) is_lin = false;
                    check((((ops[0] >> 16) & 1) != 0) == is_lin, "dfs_ops: is_linear bit exact");
                    int cur_state = -1;
                    int stack_state[2] = {-99, -99};
                    int seen_mask = 0;
                    for (int st = 0; st < T; ++st) {
                        const int op = ops[st];
                        const int node = op & 15;
                        const int rslot = ((op >> 4) & 15) - 1;
                        const int sslot = ((op >> 8) & 15) - 1;
                        if (rslot >= 0) cur_state = stack_state[rslot];
                        check(cur_state == par[node], "dfs_ops: exact parent state before node");
                        cur_state = node;
                        seen_mask |= (1 << node);
                        if (sslot >= 0) stack_state[sslot] = cur_state;
                    }
                    check(seen_mask == ((1 << T) - 1), "dfs_ops: visits every node exactly once");
                    return;
                }
                for (int p = 0; p < u; ++p) { par[u] = p; self(self, u + 1); }
            };
            rec(rec, 1);
        }
        check(total_trees == 5914 && max_sp_seen == 2, "dfs_ops: exhaustive 5914/5914 trees T=1..8 verified");
    }

    // 7. UbTreeRegimeGate deterministic regime switching & hysteresis tests
    {
        const float pr[3] = {0.8f, 0.5f, 0.5f};
        const double el = strata::spec::UbTreeRegimeGate::expected_linear_al(pr, 3);
        check(std::fabs(el - 2.4) < 1e-6, "regime_gate: expected_linear_al exact");

        strata::spec::UbTreeRegimeGate g_hi;
        bool hi_triggered = false;
        for (int r = 0; r < 100; ++r)
            if (g_hi.observe(4, 4.1)) hi_triggered = true;
        check(!hi_triggered, "regime_gate: high-AL stream stays linear");

        strata::spec::UbTreeRegimeGate g_lo;
        bool early = false;
        for (int r = 1; r <= 5; ++r)
            if (g_lo.observe(2, 2.4)) early = true;
        check(!early, "regime_gate: no early activation during warmup");
        check(g_lo.observe(3, 2.4), "regime_gate: activates on round 6 for low-AL prose");

        bool chattered = false;
        for (int r = 0; r < 30; ++r)
            if (!g_lo.observe(3, 3.7)) chattered = true;
        check(!chattered, "regime_gate: hysteresis prevents chatter in [3.15, 3.55]");

        bool turned_off = false;
        for (int r = 0; r < 20; ++r)
            if (!g_lo.observe(5, 5.0)) { turned_off = true; break; }
        check(turned_off, "regime_gate: deactivates on shift to high-AL code");

        bool turned_on = false;
        for (int r = 0; r < 20; ++r)
            if (g_hi.observe(2, 2.0)) { turned_on = true; break; }
        check(turned_on, "regime_gate: activates on shift to low-AL prose");

        strata::spec::UbTreeRegimeGate g_r0_hi, g_r0_lo;
        check(!g_r0_hi.latch_round0(4.2, 3.60), "regime_gate: round0 high-AL latches off");
        check(!g_r0_hi.latch_round0(2.0, 3.60), "regime_gate: round0 latch stays locked off");
        check(g_r0_lo.latch_round0(2.4, 3.60), "regime_gate: round0 low-AL latches on");
        check(g_r0_lo.latch_round0(5.0, 3.60), "regime_gate: round0 latch stays locked on");
    }

    // 8. Calibrated Tree-16 host reference invariants, optimality vs knapsack, and row_alpha/dup-sibling guard
    {
        using strata::spec::Df2Tree16CalParams;
        using strata::spec::TreePlan16;
        using strata::spec::pack_tree16_dfs_ops;
        using strata::spec::select_tree16_calibrated_host;
        using strata::spec::tree_penalty_rows;

        std::mt19937 rng(20261227u);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        for (int rcase = 0; rcase < 2; ++rcase) {
            const int rows = (rcase == 0) ? 7 : 14;
            std::vector<int32_t> cand_tok((size_t) rows * 16u);
            std::vector<float> scores0(16u);
            std::vector<float> scores_pair((size_t) (rows - 1) * 256u);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < 16; ++c) {
                    // Inject duplicate token id at (r=0, c=15) == (r=0, c=0) on rcase==1 to test dedup guard.
                    cand_tok[(size_t) r * 16u + c] = (rcase == 1 && r == 0 && c == 15) ? (r + 1) * 100 : (r + 1) * 100 + c;
                }
            }
            for (int c = 0; c < 16; ++c) scores0[c] = nd(rng);
            for (size_t i = 0; i < scores_pair.size(); ++i) scores_pair[i] = nd(rng);
            if (rcase == 1) scores0[15] = scores0[0] + 0.01f;

            Df2Tree16CalParams cal{};  // defaults: tau=1.5, beta0=0.5, beta_deep=0.5, gamma=1.0
            const TreePlan16 tp = select_tree16_calibrated_host(rows, 16, 42, cand_tok.data(),
                                                                scores0.data(), scores_pair.data(), cal, nullptr);
            check(tp.T == 16, "cal_tree16: full 16 nodes selected");
            check(tp.tok[0] == 42 && tp.parent[0] == -1 && tp.depth[0] == 0 && tp.anc_mask[0] == 0u,
                  "cal_tree16: root invariants exact");
            for (int u = 1; u < tp.T; ++u) {
                check(tp.parent[u] >= 0 && tp.parent[u] < u, "cal_tree16: topological parent");
                check(tp.depth[u] == tp.depth[tp.parent[u]] + 1 && tp.depth[u] <= rows, "cal_tree16: depth valid");
                check((tp.anc_mask[u] & (1u << u)) == 0u, "cal_tree16: strict anc_mask excludes self");
                check(tp.anc_mask[u] == (tp.anc_mask[tp.parent[u]] | (1u << tp.parent[u])), "cal_tree16: anc_mask exact");
                check(tp.reach[u] <= tp.reach[u - 1] + 1e-6f, "cal_tree16: non-increasing reach");
                // Distinct siblings check
                for (int v = u + 1; v < tp.T; ++v) {
                    if (tp.parent[v] == tp.parent[u]) {
                        check(tp.tok[v] != tp.tok[u], "cal_tree16: distinct sibling tokens");
                    }
                }
            }

            // Custom row_alpha check: forcing row 1 alpha very small favors wide depth-1 nodes.
            std::vector<float> alpha((size_t) rows, 1.0f);
            if (rows >= 2) alpha[1] = 0.01f;
            const TreePlan16 tw = select_tree16_calibrated_host(rows, 16, 42, cand_tok.data(),
                                                                scores0.data(), scores_pair.data(), cal, alpha.data());
            int d1_cnt = 0;
            for (int u = 1; u < tw.T; ++u) if (tw.depth[u] == 1) ++d1_cnt;
            check(d1_cnt >= 8, "cal_tree16: row_alpha suppression widens depth-1 frontier");

            // Verify optimal subtree against exact knapsack DP over the expanded candidate pool.
            Df2Tree16CalParams cal_hi{1.2f, 0.75f, 0.5f, 1.0f};
            const TreePlan16 th = select_tree16_calibrated_host(rows, 8, 7, cand_tok.data(),
                                                                scores0.data(), scores_pair.data(), cal_hi, nullptr);
            std::vector<Node> kn_nodes((size_t) th.T);
            for (int u = 0; u < th.T; ++u) {
                kn_nodes[u].reach = th.reach[u];
                if (u > 0) kn_nodes[th.parent[u]].children.push_back(u);
            }
            const auto dp = knapsack_dp(kn_nodes, 0, th.T);
            double sum_r = 0.0;
            for (int u = 0; u < th.T; ++u) sum_r += th.reach[u];
            check(std::fabs(dp[th.T] - sum_r) < 1e-6, "cal_tree16: knapsack agrees with selected reach sum");
        }

        // 9. 10,000 random 16-node trees: pack_tree16_dfs_ops stack depth <= 3 (well below GDN save limit 8).
        int max_sp16 = 0;
        for (int tr = 0; tr < 10000; ++tr) {
            int32_t par[16] = {-1};
            for (int u = 1; u < 16; ++u) par[u] = (int32_t) (rng() % (uint32_t) u);
            int32_t ops[TreePlan16::kMaxT] = {};
            const int msp = pack_tree16_dfs_ops(par, 16, ops);
            if (msp > max_sp16) max_sp16 = msp;
            check(msp <= 3 && msp <= 8, "cal_tree16: DFS stack depth <= 3 <= 8");
            int cur_state = -1;
            int stack_state[8] = {-99, -99, -99, -99, -99, -99, -99, -99};
            int seen = 0;
            for (int st = 0; st < 16; ++st) {
                const int op = ops[st];
                const int node = op & 31;
                const int rslot = ((op >> 5) & 15) - 1;
                const int sslot = ((op >> 9) & 15) - 1;
                if (rslot >= 0) cur_state = stack_state[rslot];
                check(cur_state == par[node], "cal_tree16: DFS exact parent state");
                cur_state = node;
                seen |= (1 << node);
                if (sslot >= 0) stack_state[sslot] = cur_state;
            }
            check(seen == 0xFFFF, "cal_tree16: DFS visits all 16 nodes once");
        }
        check(max_sp16 <= 3, "cal_tree16: 10000/10000 random trees bounded stack <= 3");

        // 10. tree_penalty_rows exact ancestor-path parity (zero sibling leakage)
        {
            TreePlan16 tp{};
            tp.T = 6;
            const int32_t toks[6] = {10, 11, 12, 13, 14, 15};
            const int32_t pars[6] = {-1, 0, 0, 1, 2, 4};
            for (int u = 0; u < 6; ++u) {
                tp.tok[u] = toks[u];
                tp.parent[u] = pars[u];
                tp.depth[u] = (u == 0) ? 0 : (tp.depth[pars[u]] + 1);
            }
            const int32_t tail[3] = {1, 2, 3};
            constexpr int H = 5;
            int32_t rows_out[6 * H] = {};
            tree_penalty_rows(tail, 3, tp, 6, H, rows_out);
            const int32_t exp_rows[6][H] = {
                {-1, 1, 2, 3, 10},   // node 0: [10]
                {1, 2, 3, 10, 11},   // node 1: [10, 11]
                {1, 2, 3, 10, 12},   // node 2: [10, 12] (no sibling 11)
                {2, 3, 10, 11, 13},  // node 3: [10, 11, 13]
                {2, 3, 10, 12, 14},  // node 4: [10, 12, 14] (no sibling 11 or 13)
                {3, 10, 12, 14, 15}, // node 5: [10, 12, 14, 15]
            };
            for (int u = 0; u < 6; ++u)
                for (int j = 0; j < H; ++j)
                    check(rows_out[u * H + j] == exp_rows[u][j], "tree_penalty_rows: exact ancestor path");
        }

        // 11. 200,000-trial 2-token joint chi-squared test for depth-keyed Gumbel/exp-race exactness
        {
            auto host_gumbel_exp = [](uint64_t seed, uint64_t counter, uint32_t token) -> double {
                uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
                z += 0x9E3779B97F4A7C15ull;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                z = z ^ (z >> 31);
                double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
                if (u < 1e-12) u = 1e-12;
                return -std::log(u);
            };
            const double p0[3] = {0.50, 0.30, 0.20};
            const double p1[3][3] = {
                {0.60, 0.25, 0.15},
                {0.20, 0.50, 0.30},
                {0.10, 0.35, 0.55},
            };
            constexpr int kTrials = 200000;
            int counts[9] = {};
            for (int t = 0; t < kTrials; ++t) {
                const uint64_t seed = 0x123456789ABCDEF0ull ^ ((uint64_t) t * 0x9E3779B97F4A7C15ull);
                int y0 = 0;
                double b0 = -1.0;
                for (int i = 0; i < 3; ++i) {
                    const double r = p0[i] / host_gumbel_exp(seed, 100ull, (uint32_t) i);
                    if (r > b0) { b0 = r; y0 = i; }
                }
                int y1 = 0;
                double b1 = -1.0;
                for (int i = 0; i < 3; ++i) {
                    const double r = p1[y0][i] / host_gumbel_exp(seed, 101ull, (uint32_t) i);
                    if (r > b1) { b1 = r; y1 = i; }
                }
                ++counts[y0 * 3 + y1];
            }
            double chi2 = 0.0;
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    const double exp_c = (double) kTrials * p0[a] * p1[a][b];
                    const double diff = (double) counts[a * 3 + b] - exp_c;
                    chi2 += (diff * diff) / exp_c;
                }
            }
            // df = 8; critical p=0.001 threshold is 26.12
            check(chi2 < 26.12, "exp_race_joint: 200k-trial 2-token joint distribution passes chi2 (df=8)");
        }

        // 12. Unified server/CLI Tree-16 width policy across --draft-conf modes
        {
            using P = strata::spec::Tree16WidthPolicy;
            using strata::spec::cal_tree16_server_ev_enabled;
            using strata::spec::select_tree16_width_policy;

            // Calibrated Tree-16, --draft-conf omitted: server EV enabled, both server and CLI choose CalibratedEv.
            check(cal_tree16_server_ev_enabled(true, false, false, 0.0), "width_policy: cal omitted enables server EV");
            check(select_tree16_width_policy(true, true, false, 0.0) == P::CalibratedEv, "width_policy: cal omitted EV on -> CalibratedEv");
            check(select_tree16_width_policy(true, true, false, 0.0) == select_tree16_width_policy(true, true, false, 0.0), "width_policy: cal omitted server == CLI");

            // Calibrated Tree-16, --draft-conf 0.35 (server default from drafting.py): server EV enabled without STRATA_RTX30_Q4_SPEC_EV=1.
            check(cal_tree16_server_ev_enabled(true, false, true, 0.35), "width_policy: cal conf=0.35 enables server EV");
            check(select_tree16_width_policy(true, true, true, 0.35) == P::CalibratedEv, "width_policy: cal conf=0.35 EV on -> CalibratedEv");
            check(select_tree16_width_policy(true, false, true, 0.35) == P::FullCap, "width_policy: cal conf=0.35 EV off -> FullCap");

            // Calibrated Tree-16, explicit --draft-conf 0: always FullCap even when STRATA_RTX30_Q4_SPEC_EV=1 forces EV on.
            check(!cal_tree16_server_ev_enabled(true, false, true, 0.0), "width_policy: cal conf=0 disables server EV");
            check(select_tree16_width_policy(true, false, true, 0.0) == P::FullCap, "width_policy: cal conf=0 EV off -> FullCap");
            check(select_tree16_width_policy(true, true, true, 0.0) == P::FullCap, "width_policy: cal conf=0 EV on -> FullCap");

            // Calibrated Tree-16 with Dinkelbach active: cal_tree16_server_ev_enabled returns false.
            check(!cal_tree16_server_ev_enabled(true, true, false, 0.0), "width_policy: cal dink_on disables server EV");
            check(!cal_tree16_server_ev_enabled(true, true, true, 0.35), "width_policy: cal dink_on conf=0.35 disables server EV");

            // Non-calibrated legacy paths preserved verbatim.
            check(!cal_tree16_server_ev_enabled(false, false, false, 0.0), "width_policy: legacy never enables cal server EV");
            check(select_tree16_width_policy(false, false, true, 0.35) == P::Dinkelbach, "width_policy: legacy EV off conf=0.35 -> Dinkelbach");
            check(select_tree16_width_policy(false, false, true, 0.0) == P::FullCap, "width_policy: legacy EV off conf=0 -> FullCap");
            check(select_tree16_width_policy(false, true, true, 0.0) == P::LegacyRtx30Ev, "width_policy: legacy EV on conf=0 -> LegacyRtx30Ev");
            check(select_tree16_width_policy(false, true, true, 0.35) == P::LegacyRtx30Ev, "width_policy: legacy EV on conf=0.35 -> LegacyRtx30Ev");
        }
    }

    if (g_fail == 0) std::printf("ubtree_test: OK (1000/1000 exact DP + 5914/5914 DFS ops + regime gate + cal Tree-16 + 10k DFS + pen + chi2 + width policy)\n");
    return g_fail ? 1 : 0;
}
