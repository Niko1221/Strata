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

    // 8. Spec S6: Hybrid ShadowSam/SuffixDrafter + DFlash2 UBTree merge tests
    {
        auto verify_plan = [&](const strata::spec::TreePlan& pl, const char* tag) {
            check(pl.T >= 1 && pl.T <= strata::spec::TreePlan::kMaxT, tag);
            check(pl.parent[0] == -1 && pl.depth[0] == 0 && pl.anc_mask[0] == 0u, tag);
            for (int u = 1; u < pl.T; ++u) {
                const int p = pl.parent[u];
                check(p >= 0 && p < u, tag);
                check(pl.depth[u] == pl.depth[p] + 1, tag);
                check(pl.anc_mask[u] == (pl.anc_mask[p] | (1u << p)), tag);
                check(pl.reach[u] <= pl.reach[u - 1] + 1e-6f, tag);
                check(pl.reach[u] <= pl.reach[p] + 1e-6f, tag);
                for (int v = 1; v < u; ++v) {
                    check(!(pl.parent[v] == p && pl.tok[v] == pl.tok[u]), tag);
                }
            }
        };

        // (a) Mode A root-disagreement merge & duplicate-sibling deduplication
        {
            strata::spec::TreePlan base{};
            base.T = 6;
            const int32_t btok[] = {10, 20, 21, 22, 23, 30};
            const int32_t bpar[] = {-1, 0, 1, 2, 3, 0};
            const float brea[] = {1.0f, 0.55f, 0.45f, 0.30f, 0.15f, 0.12f};
            for (int i = 0; i < 6; ++i) {
                base.tok[i] = btok[i]; base.parent[i] = bpar[i];
                base.depth[i] = (i == 0) ? 0 : base.depth[bpar[i]] + 1;
                base.anc_mask[i] = (i == 0) ? 0u : (base.anc_mask[bpar[i]] | (1u << bpar[i]));
                base.reach[i] = brea[i];
            }
            // Suffix branch starts with tok 30 (already exists at slot 5 with reach 0.12 -> must deduplicate & boost!)
            const int32_t sfx_tok[] = {30, 31, 32, 33};
            strata::spec::SuffixBranch br = {0, sfx_tok, 4, 0.40f, 0.90f};
            strata::spec::TreePlan out{};
            uint32_t smask = 0u;
            const bool grafted = strata::spec::merge_suffix_into_tree(base, &br, 1, 8, out, &smask);
            check(grafted && out.T == 8, "s6 modeA: grafted T=8");
            verify_plan(out, "s6 modeA invariants");
            // Count occurrences of tok 30 under parent 0 -> MUST be exactly 1!
            int cnt30 = 0, slot30 = -1;
            for (int u = 1; u < out.T; ++u) if (out.parent[u] == 0 && out.tok[u] == 30) { ++cnt30; slot30 = u; }
            check(cnt30 == 1 && slot30 > 0 && std::fabs(out.reach[slot30] - 0.40f) < 1e-5f, "s6 modeA dedup+boost");
            check((smask & (1u << slot30)) != 0u, "s6 modeA sfx mask marks boosted node");
            // Expected tokens strictly exceeds base linear/tree!
            check(out.expected_tokens(8) > base.expected_tokens(6) + 0.8, "s6 modeA expected tokens gain");
        }

        // (b) Mode B depth-1 post-edit continuation grafting
        {
            strata::spec::TreePlan base{};
            base.T = 5;
            const int32_t btok[] = {100, 101, 102, 103, 104};
            const int32_t bpar[] = {-1, 0, 1, 2, 3};
            const float brea[] = {1.0f, 0.80f, 0.25f, 0.12f, 0.06f};
            for (int i = 0; i < 5; ++i) {
                base.tok[i] = btok[i]; base.parent[i] = bpar[i];
                base.depth[i] = i; base.anc_mask[i] = (i == 0) ? 0u : ((1u << i) - 1u); base.reach[i] = brea[i];
            }
            const int32_t cbuf[] = {201, 202, 203, 204};
            strata::spec::SuffixBranch br = {1, cbuf, 4, 0.80f * 0.65f, 0.90f};
            strata::spec::TreePlan out{};
            uint32_t smask = 0u;
            check(strata::spec::merge_suffix_into_tree(base, &br, 1, 8, out, &smask), "s6 modeB grafted");
            verify_plan(out, "s6 modeB invariants");
            // Verify greedy walk accepts full suffix continuation [100 -> 101 -> 201 -> 202 -> 203 -> 204]!
            int32_t target_next[8] = {};
            for (int u = 0; u < out.T; ++u) {
                if (out.tok[u] == 100) target_next[u] = 101;
                else if (out.tok[u] == 101) target_next[u] = 201;
                else if (out.tok[u] == 201) target_next[u] = 202;
                else if (out.tok[u] == 202) target_next[u] = 203;
                else if (out.tok[u] == 203) target_next[u] = 204;
                else target_next[u] = 999;
            }
            int32_t path[8] = {}, emitted[8] = {};
            const int acc = strata::spec::walk_tree_greedy(out, out.T, target_next, path, emitted);
            check(acc == 5 && emitted[5] == 999 && (smask & (1u << path[acc])) != 0u, "s6 modeB walk accepts grafted chain");
        }

        // (c) Mode C 3-way unified diff '\n' (' ' / '-' / '+') branch optimality
        {
            strata::spec::TreePlan base{};
            base.T = 5;
            // Anchor = '\n' (198), DFlash2 bets '+' (43) -> 500 -> 501 -> 502
            const int32_t btok[] = {198, 43, 500, 501, 502};
            const int32_t bpar[] = {-1, 0, 1, 2, 3};
            const float brea[] = {1.0f, 0.45f, 0.30f, 0.18f, 0.10f};
            for (int i = 0; i < 5; ++i) {
                base.tok[i] = btok[i]; base.parent[i] = bpar[i];
                base.depth[i] = i; base.anc_mask[i] = (i == 0) ? 0u : ((1u << i) - 1u); base.reach[i] = brea[i];
            }
            const int32_t ctx_sp[] = {32, 600, 601};   // ' ' context line
            const int32_t del_ln[] = {45, 700, 701};   // '-' deletion line
            strata::spec::SuffixBranch brs[2] = {
                {0, ctx_sp, 3, 0.38f, 0.90f},
                {0, del_ln, 3, 0.34f, 0.90f},
            };
            strata::spec::TreePlan out{};
            check(strata::spec::merge_suffix_into_tree(base, brs, 2, 8, out), "s6 modeC 3-way grafted");
            verify_plan(out, "s6 modeC invariants");
            bool has_plus = false, has_sp = false, has_minus = false;
            for (int u = 1; u < out.T; ++u) {
                if (out.parent[u] == 0) {
                    if (out.tok[u] == 43) has_plus = true;
                    if (out.tok[u] == 32) has_sp = true;
                    if (out.tok[u] == 45) has_minus = true;
                }
            }
            check(has_plus && has_sp && has_minus, "s6 modeC admits all 3 diff prefixes under root");
        }

        // (d) 500 randomized hybrid merges checking all invariants + walk_tree_greedy path[k] >= k
        {
            uint32_t rng = 0x56565656u;
            auto rnd = [&] { rng = rng * 1664525u + 1013904223u; return rng; };
            for (int it = 0; it < 500; ++it) {
                strata::spec::TreePlan base{};
                base.T = 2 + (int) (rnd() % 7u);
                base.tok[0] = (int32_t) (rnd() % 50u);
                base.parent[0] = -1; base.depth[0] = 0; base.anc_mask[0] = 0u; base.reach[0] = 1.0f;
                for (int u = 1; u < base.T; ++u) {
                    const int p = (int) (rnd() % (uint32_t) u);
                    int32_t tk = (int32_t) (rnd() % 12u);
                    // Ensure base has unique siblings
                    for (int tries = 0; tries < 20; ++tries) {
                        bool dup = false;
                        for (int v = 1; v < u; ++v) if (base.parent[v] == p && base.tok[v] == tk) dup = true;
                        if (!dup) break;
                        tk = (tk + 1) % 30;
                    }
                    base.tok[u] = tk; base.parent[u] = p; base.depth[u] = base.depth[p] + 1;
                    base.anc_mask[u] = base.anc_mask[p] | (1u << p);
                    base.reach[u] = base.reach[p] * (0.2f + 0.7f * ((float) (rnd() & 255u) / 255.0f));
                }
                int32_t bbuf[3][6];
                strata::spec::SuffixBranch brs[3];
                const int nb = 1 + (int) (rnd() % 3u);
                for (int b = 0; b < nb; ++b) {
                    const int bl = 1 + (int) (rnd() % 6u);
                    for (int j = 0; j < bl; ++j) bbuf[b][j] = (int32_t) (rnd() % 12u);
                    const int ps = (int) (rnd() % (uint32_t) base.T);
                    brs[b] = {ps, bbuf[b], bl, 0.05f + 0.6f * ((float) (rnd() & 255u) / 255.0f), 0.90f};
                }
                strata::spec::TreePlan out{};
                strata::spec::merge_suffix_into_tree(base, brs, nb, 2 + (int) (rnd() % 7u), out);
                verify_plan(out, "s6 random invariants");
                int32_t preds[8];
                for (int u = 0; u < out.T; ++u) preds[u] = (int32_t) (rnd() % 12u);
                int32_t path[8] = {}, em[8] = {};
                const int a = strata::spec::walk_tree_greedy(out, out.T, preds, path, em);
                check(a >= 0 && a < out.T && path[0] == 0, "s6 random walk bounds");
                for (int k = 0; k <= a; ++k) check(path[k] >= k, "s6 random walk path[k]>=k");
            }
        }
    }

    if (g_fail == 0) std::printf("ubtree_test: OK (1000/1000 exact DP + 5914/5914 DFS ops + regime gate)\n");
    return g_fail ? 1 : 0;
}
