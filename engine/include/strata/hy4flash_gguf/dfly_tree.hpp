#pragma once
// Cleanroom 2-branch speculative fork selector, tree verification, and lossless KV/state
// compaction planner for Hy4.1-Flash DFly2.1.
//
// Header-only, zero GPU dependencies: shared between host decode loop, CUDA/HIP/SYCL/Metal
// verify-window staging, and CPU unit tests.
//
// Guarantees 100% lossless bit-exact parity with autoregressive T=1 decoding:
//   - Greedy verification (`verify_tree_greedy`): matches exact target argmax along causal
//     root-to-node ancestor masks (`anc_mask[u] | (1u << u)`).
//   - Stochastic verification (`verify_tree_stochastic`): exact multi-branch residual
//     rejection sampling preserving the target distribution without bias.
//   - Topological compaction (`build_tree_commit_plan`): `path[k] >= k` guarantees every
//     in-place KV / indexer / capture compaction copy is safe in ascending `k` order.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::hy4_flash {

/// Compact rooted verification tree for DFly2.1 (supports both 8-row and 16-row verify graphs).
struct DflyTreePlan {
    static constexpr int kMaxNodes = 16;
    static constexpr int kMaxTopK = 16;

    int T = 1;                                    ///< active node count in [1, kMaxNodes]
    int32_t tok[kMaxNodes] = {};                  ///< tok[0] = anchor; tok[1..T-1] = drafted tokens
    int32_t parent[kMaxNodes] = {};               ///< parent[0] = -1; 0 <= parent[u] < u
    int32_t depth[kMaxNodes] = {};                ///< depth[0] = 0; depth[u] = depth[parent[u]] + 1
    uint32_t anc_mask[kMaxNodes] = {};            ///< strict ancestor bitmask (inclusive = anc_mask[u] | (1u << u))
    float reach[kMaxNodes] = {};                  ///< reach[0] = 1.0; prod of conditional probs along root->u
    float cond_prob[kMaxNodes] = {};              ///< cond_prob[u] = q(tok[u] | parent[u]); cond_prob[0] = 1.0

    int fork_depth = -1;                          ///< 0-based draft step where 2nd branch forks (-1 = pure linear)
    int fork_parent = -1;                         ///< node index where 2nd branch attaches
    int branch1_len = 0;                          ///< number of drafted tokens on primary chain
    int branch2_len = 0;                          ///< number of drafted tokens on secondary fork branch

    bool is_linear() const noexcept {
        if (parent[0] != -1) return false;
        for (int u = 1; u < T; ++u) {
            if (parent[u] != u - 1) return false;
        }
        return true;
    }

    uint32_t inclusive_mask(int u) const noexcept {
        if (u < 0 || u >= T) return 0u;
        return anc_mask[u] | (uint32_t{1} << u);
    }

    /// Expected accepted tokens (including guaranteed anchor verification) for prefix [0..n-1].
    double expected_tokens(int n = -1) const noexcept {
        const int lim = (n < 0) ? T : std::clamp(n, 1, T);
        double e = 1.0;
        for (int u = 1; u < lim; ++u) e += static_cast<double>(reach[u]);
        return e;
    }

    /// Expected accepted tokens of the primary linear chain alone (for fork-vs-linear EV gain check).
    double expected_linear_tokens() const noexcept {
        double e = 1.0;
        for (int u = 1; u <= branch1_len && u < T; ++u) {
            e += static_cast<double>(reach[u]);
        }
        return e;
    }
};

/// Tuning parameters for 2-branch fork selection.
struct DflyForkConfig {
    int max_nodes = 8;               ///< total verify budget T (1 anchor + T-1 drafts; 8 or 16)
    int max_fork_step = 2;           ///< earliest draft positions [0..max_fork_step] eligible to fork
    int max_branch2_len = 3;         ///< max continuation tokens on the secondary branch
    float max_primary_prob = 0.88f;  ///< skip forking when primary token is already >= this confident
    float min_alt_prob = 0.09f;      ///< require runner-up conditional prob >= this threshold
    float min_ev_gain = 0.06f;       ///< minimum expected extra accepted tokens required to commit fork
    float alt_cont_decay = 0.65f;    ///< fallback continuation decay when pairwise scores are absent
};

/// Build a pure linear plan of `k` drafted tokens following `anchor_tok`.
inline DflyTreePlan make_linear_tree_plan(int32_t anchor_tok, const int32_t* drafts, const float* probs,
                                          int k, int max_nodes = DflyTreePlan::kMaxNodes) noexcept {
    DflyTreePlan plan{};
    const int cap = std::clamp(max_nodes, 1, DflyTreePlan::kMaxNodes);
    const int n_draft = (drafts != nullptr) ? std::clamp(k, 0, cap - 1) : 0;
    plan.T = 1 + n_draft;
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    plan.cond_prob[0] = 1.0f;
    plan.fork_depth = -1;
    plan.fork_parent = -1;
    plan.branch1_len = n_draft;
    plan.branch2_len = 0;
    float r = 1.0f;
    for (int i = 0; i < n_draft; ++i) {
        const int u = i + 1;
        const float p = (probs != nullptr) ? std::clamp(probs[i], 0.0f, 1.0f) : 0.5f;
        r *= p;
        plan.tok[u] = drafts[i];
        plan.parent[u] = i;
        plan.depth[u] = u;
        plan.anc_mask[u] = plan.anc_mask[i] | (uint32_t{1} << i);
        plan.reach[u] = r;
        plan.cond_prob[u] = p;
    }
    return plan;
}

/// Pairwise 2-branch fork selector (host reference matching pairwise conditional selector tables).
/// `pair_scores` has layout `[1 + (rows - 1) * top_k][top_k]`:
///   - block 0: scores for draft step 0 given `anchor_tok`
///   - block `1 + step * top_k + prev_j`: scores for draft step `step + 1` given candidate `prev_j` at `step`
/// `cand_tok` has layout `[rows][top_k]`: candidate token IDs per draft position.
inline DflyTreePlan select_two_branch_fork_pairwise(int32_t anchor_tok, const float* pair_scores,
                                                    const int32_t* cand_tok, int rows, int top_k,
                                                    const DflyForkConfig& cfg = {}) noexcept {
    DflyTreePlan plan{};
    const int budget = std::clamp(cfg.max_nodes, 1, DflyTreePlan::kMaxNodes);
    const int R = std::clamp(rows, 0, budget - 1);
    const int K = std::clamp(top_k, 1, DflyTreePlan::kMaxTopK);
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    plan.cond_prob[0] = 1.0f;
    if (R == 0 || pair_scores == nullptr || cand_tok == nullptr) {
        plan.T = 1;
        return plan;
    }

    auto softmax_top2 = [&](const float* sc, const int32_t* toks, int& bj, float& p1,
                            int& aj, float& p2) noexcept {
        bj = 0;
        float bv = sc[0];
        for (int j = 1; j < K; ++j) {
            if (sc[j] > bv) { bv = sc[j]; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < K; ++j) {
            const float dv = sc[j] - bv;
            z += (dv > -80.0f) ? std::exp(dv) : 0.0f;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        p1 = inv_z;
        aj = -1;
        float av = -std::numeric_limits<float>::infinity();
        const int32_t btok = toks[bj];
        for (int j = 0; j < K; ++j) {
            if (j != bj && toks[j] != btok && (aj < 0 || sc[j] > av)) {
                av = sc[j];
                aj = j;
            }
        }
        p2 = (aj >= 0 && std::isfinite(av)) ? (std::exp(av - bv) * inv_z) : 0.0f;
    };

    // 1. Walk primary greedy chain and simultaneously track the highest-EV 2nd branch fork.
    int32_t pri_tok[DflyTreePlan::kMaxNodes] = {};
    float pri_p[DflyTreePlan::kMaxNodes] = {};
    float pri_reach[DflyTreePlan::kMaxNodes] = {};

    int best_step = -1;
    int best_alt_j = -1;
    int32_t best_alt_tok = -1;
    float best_alt_p = 0.0f;
    float best_ev = 0.0f;
    int32_t best_cont_tok[DflyTreePlan::kMaxNodes] = {};
    float best_cont_p[DflyTreePlan::kMaxNodes] = {};
    int best_cont_len = 0;

    int block = 0;
    float reach_cur = 1.0f;
    const int max_fork_step = std::min(cfg.max_fork_step, R - 1);
    for (int i = 0; i < R; ++i) {
        const float* sc = pair_scores + static_cast<std::size_t>(block) * static_cast<std::size_t>(K);
        const int32_t* toks = cand_tok + static_cast<std::size_t>(i) * static_cast<std::size_t>(K);
        int bj = 0, aj = -1;
        float p1 = 0.0f, p2 = 0.0f;
        softmax_top2(sc, toks, bj, p1, aj, p2);

        pri_tok[i] = toks[bj];
        pri_p[i] = p1;
        pri_reach[i] = reach_cur * p1;

        if (i <= max_fork_step && p1 <= cfg.max_primary_prob && aj >= 0 && p2 >= cfg.min_alt_prob) {
            // Walk continuation of the alternative branch up to cfg.max_branch2_len - 1 further tokens.
            const int max_c = std::min(cfg.max_branch2_len - 1, R - 1 - i);
            int32_t ctok[DflyTreePlan::kMaxNodes] = {};
            float cp[DflyTreePlan::kMaxNodes] = {};
            int clen = 0;
            float alt_reach = reach_cur * p2;
            float ev = alt_reach;
            int fb = 1 + i * K + aj;
            for (int c = 0; c < max_c; ++c) {
                const int s = i + 1 + c;
                const float* sc_c = pair_scores + static_cast<std::size_t>(fb) * static_cast<std::size_t>(K);
                const int32_t* toks_c = cand_tok + static_cast<std::size_t>(s) * static_cast<std::size_t>(K);
                int cj = 0, caj = -1;
                float cp1 = 0.0f, cp2 = 0.0f;
                softmax_top2(sc_c, toks_c, cj, cp1, caj, cp2);
                alt_reach *= cp1;
                if (alt_reach < 0.04f) break;
                ctok[clen] = toks_c[cj];
                cp[clen] = cp1;
                ++clen;
                ev += alt_reach;
                fb = 1 + s * K + cj;
            }
            if (ev > best_ev) {
                best_ev = ev;
                best_step = i;
                best_alt_j = aj;
                best_alt_tok = toks[aj];
                best_alt_p = p2;
                best_cont_len = clen;
                for (int c = 0; c < clen; ++c) {
                    best_cont_tok[c] = ctok[c];
                    best_cont_p[c] = cp[c];
                }
            }
        }
        reach_cur *= p1;
        block = 1 + i * K + bj;
    }

    // 2. Compare net EV of trading the tail of primary chain for the 2nd branch inside `budget`.
    // When `1 + R + (1 + best_cont_len) <= budget`, no primary tokens are sacrificed!
    // Otherwise trim the lowest-reach tail nodes of branch 1 ONLY if the fork strictly gains EV.
    const int b2_want = (best_step >= 0 && best_alt_j >= 0) ? (1 + best_cont_len) : 0;
    int b1_keep = R;
    int b2_keep = 0;
    if (b2_want > 0) {
        const int free_slots = (budget - 1) - R;
        if (free_slots >= b2_want) {
            b2_keep = (best_ev >= cfg.min_ev_gain) ? b2_want : 0;
        } else {
            // Try adding k2 in [1..b2_want] secondary nodes by trimming max(0, k2 - free_slots) tail primary nodes.
            double best_net_gain = static_cast<double>(cfg.min_ev_gain);
            for (int k2 = 1; k2 <= b2_want; ++k2) {
                const int trim = std::max(0, k2 - free_slots);
                const int cand_b1 = R - trim;
                if (cand_b1 < best_step + 1) continue;   // must keep the primary node at the fork point
                double gain = 0.0;
                double r2 = (best_step == 0 ? 1.0 : static_cast<double>(pri_reach[best_step - 1])) *
                            static_cast<double>(best_alt_p);
                gain += r2;
                for (int c = 1; c < k2; ++c) {
                    r2 *= static_cast<double>(best_cont_p[c - 1]);
                    gain += r2;
                }
                double lost = 0.0;
                for (int i = cand_b1; i < R; ++i) lost += static_cast<double>(pri_reach[i]);
                if (gain - lost > best_net_gain) {
                    best_net_gain = gain - lost;
                    b1_keep = cand_b1;
                    b2_keep = k2;
                }
            }
        }
    }

    // 3. Emit topological tree: root 0, primary branch [1..b1_keep], secondary branch [b1_keep+1..b1_keep+b2_keep].
    int u = 1;
    for (int i = 0; i < b1_keep && u < budget; ++i, ++u) {
        plan.tok[u] = pri_tok[i];
        plan.parent[u] = u - 1;
        plan.depth[u] = u;
        plan.anc_mask[u] = plan.anc_mask[u - 1] | (uint32_t{1} << (u - 1));
        plan.cond_prob[u] = pri_p[i];
        plan.reach[u] = pri_reach[i];
    }
    plan.branch1_len = u - 1;
    plan.branch2_len = 0;
    if (b2_keep > 0 && u < budget) {
        const int p0 = best_step;   // parent of draft step `best_step` is node `best_step` (0 for step 0)
        plan.fork_depth = best_step;
        plan.fork_parent = p0;
        plan.tok[u] = best_alt_tok;
        plan.parent[u] = p0;
        plan.depth[u] = plan.depth[p0] + 1;
        plan.anc_mask[u] = plan.anc_mask[p0] | (uint32_t{1} << p0);
        plan.cond_prob[u] = best_alt_p;
        plan.reach[u] = plan.reach[p0] * best_alt_p;
        int prev_u = u++;
        plan.branch2_len = 1;
        for (int c = 0; c < b2_keep - 1 && u < budget; ++c, ++u) {
            plan.tok[u] = best_cont_tok[c];
            plan.parent[u] = prev_u;
            plan.depth[u] = plan.depth[prev_u] + 1;
            plan.anc_mask[u] = plan.anc_mask[prev_u] | (uint32_t{1} << prev_u);
            plan.cond_prob[u] = best_cont_p[c];
            plan.reach[u] = plan.reach[prev_u] * best_cont_p[c];
            prev_u = u;
            ++plan.branch2_len;
        }
    }
    plan.T = u;
    return plan;
}

/// Direct top-2 candidate fork selector for DFly2.1 unary outputs (no pairwise table required).
/// `tok1[0..k-1]`, `p1[0..k-1]` = primary chain; `tok2[0..k-1]`, `p2[0..k-1]` = runner-up per position.
inline DflyTreePlan select_two_branch_fork_top2(int32_t anchor_tok, const int32_t* tok1, const float* p1,
                                                const int32_t* tok2, const float* p2, int k,
                                                const DflyForkConfig& cfg = {}) noexcept {
    const int budget = std::clamp(cfg.max_nodes, 1, DflyTreePlan::kMaxNodes);
    const int R = std::clamp(k, 0, budget - 1);
    if (R == 0 || tok1 == nullptr || p1 == nullptr) {
        return make_linear_tree_plan(anchor_tok, nullptr, nullptr, 0, budget);
    }
    if (tok2 == nullptr || p2 == nullptr) {
        return make_linear_tree_plan(anchor_tok, tok1, p1, R, budget);
    }
    float pri_reach[DflyTreePlan::kMaxNodes] = {};
    float r = 1.0f;
    int best_step = -1;
    double best_ev = 0.0;
    const int max_fork_step = std::min(cfg.max_fork_step, R - 1);
    for (int i = 0; i < R; ++i) {
        const float cp1 = std::clamp(p1[i], 0.0f, 1.0f);
        const float cp2 = std::clamp(p2[i], 0.0f, 1.0f);
        if (i <= max_fork_step && cp1 <= cfg.max_primary_prob && cp2 >= cfg.min_alt_prob &&
            tok2[i] >= 0 && tok2[i] != tok1[i]) {
            const double ev = static_cast<double>(r) * static_cast<double>(cp2);
            if (ev > best_ev) {
                best_ev = ev;
                best_step = i;
            }
        }
        r *= cp1;
        pri_reach[i] = r;
    }

    int b1_keep = R;
    int b2_keep = 0;
    if (best_step >= 0 && best_ev >= static_cast<double>(cfg.min_ev_gain)) {
        if (1 + R + 1 <= budget) {
            b2_keep = 1;
        } else if (R >= 2 && best_step < R - 1 && best_ev - static_cast<double>(pri_reach[R - 1]) > cfg.min_ev_gain) {
            b1_keep = R - 1;
            b2_keep = 1;
        }
    }
    DflyTreePlan plan = make_linear_tree_plan(anchor_tok, tok1, p1, b1_keep, budget);
    if (b2_keep > 0 && plan.T < budget) {
        const int u = plan.T;
        const int p0 = best_step;
        const float cp2 = std::clamp(p2[best_step], 0.0f, 1.0f);
        plan.fork_depth = best_step;
        plan.fork_parent = p0;
        plan.tok[u] = tok2[best_step];
        plan.parent[u] = p0;
        plan.depth[u] = plan.depth[p0] + 1;
        plan.anc_mask[u] = plan.anc_mask[p0] | (uint32_t{1} << p0);
        plan.cond_prob[u] = cp2;
        plan.reach[u] = plan.reach[p0] * cp2;
        plan.branch2_len = 1;
        plan.T = u + 1;
    }
    return plan;
}

/// Outcome of verifying a `DflyTreePlan` against target model predictions.
struct DflyTreeVerifyResult {
    int accepted_drafts = 0;                      ///< number of drafted tokens accepted (0..T-1)
    int emitted_count = 1;                        ///< total emitted tokens = accepted_drafts + 1
    int32_t path[DflyTreePlan::kMaxNodes] = {};   ///< accepted node indices: path[0]==0, strictly increasing
    int32_t emitted[DflyTreePlan::kMaxNodes] = {};///< emitted target tokens: emitted[k] from node path[k]
    bool took_secondary_branch = false;           ///< true iff accepted path entered the 2nd fork branch
};

/// 100% lossless bit-exact greedy tree verification.
/// `target_argmax[0..plan.T-1]` is the exact target argmax token predicted at each tree node `u`.
inline DflyTreeVerifyResult verify_tree_greedy(const DflyTreePlan& plan,
                                               const int32_t* target_argmax) noexcept {
    DflyTreeVerifyResult res{};
    const int T = std::clamp(plan.T, 1, DflyTreePlan::kMaxNodes);
    res.path[0] = 0;
    res.emitted[0] = target_argmax[0];
    res.accepted_drafts = 0;
    res.emitted_count = 1;
    res.took_secondary_branch = false;

    int u = 0;
    while (true) {
        const int32_t target = target_argmax[u];
        int match = -1;
        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] == u && plan.tok[v] == target) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        if (match > plan.branch1_len) res.took_secondary_branch = true;
        ++res.accepted_drafts;
        res.path[res.accepted_drafts] = match;
        res.emitted[res.accepted_drafts] = target_argmax[match];
        res.emitted_count = res.accepted_drafts + 1;
        u = match;
    }
    return res;
}

/// 100% lossless multi-branch stochastic tree verification (exact disjoint-mass tree sampling).
/// `target_probs[u * vocab + tok]` is the exact normalized target probability distribution at node `u`.
/// `u_accept[0..T-1]` are independent Uniform[0, 1) draws for each visited node `u`.
/// `u_bonus` is an independent Uniform[0, 1) draw for sampling a residual non-child token if no child matches.
///
/// Exactness proof for ANY tree plan (deterministic top-2 fork, pairwise selector, or Suffix-SAM):
///   At node `u` with distinct drafted child tokens `{c_1, ..., c_m}`, let `S = sum_j p(c_j)`.
///   Draw `r ~ Uniform[0, 1)`:
///     - If `r < S`, pick the unique child `c_k` whose cumulative mass `[sum_{j<k} p(c_j), sum_{j<=k} p(c_j))`
///       contains `r` -> `P(emit c_k) = p(c_k)` exactly, and advance to node `c_k`!
///     - Otherwise (`r >= S`, prob `1 - S`), emit a non-child token `v not in {c_1..c_m}` sampled with
///       probability `p(v) / (1 - S)` -> `P(emit v) = (1 - S) * p(v) / (1 - S) = p(v)` exactly!
///   Achieves the maximum possible acceptance rate `S = sum_j p(c_j)` with ZERO sampling bias (`TVD = 0`)
///   and reduces identically to `verify_tree_greedy` as temperature -> 0.
inline DflyTreeVerifyResult verify_tree_stochastic(const DflyTreePlan& plan, const float* target_probs,
                                                   int vocab_size, const float* u_accept,
                                                   float u_bonus) noexcept {
    DflyTreeVerifyResult res{};
    const int T = std::clamp(plan.T, 1, DflyTreePlan::kMaxNodes);
    res.path[0] = 0;
    res.accepted_drafts = 0;
    res.emitted_count = 0;
    res.took_secondary_branch = false;
    if (target_probs == nullptr || vocab_size <= 0) {
        res.emitted_count = 1;
        return res;
    }

    int u = 0;
    int step_idx = 0;
    while (true) {
        const float* p_row = target_probs + static_cast<std::size_t>(u) * static_cast<std::size_t>(vocab_size);

        // Gather distinct valid children of node `u`.
        int child_nodes[DflyTreePlan::kMaxNodes] = {};
        int32_t child_toks[DflyTreePlan::kMaxNodes] = {};
        double child_probs[DflyTreePlan::kMaxNodes] = {};
        int n_children = 0;
        double child_mass = 0.0;

        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] != u) continue;
            const int32_t ctok = plan.tok[v];
            if (ctok < 0 || ctok >= vocab_size) continue;
            bool dup = false;
            for (int j = 0; j < n_children; ++j) {
                if (child_toks[j] == ctok) { dup = true; break; }
            }
            if (dup) continue;
            const double pv = std::max(0.0, static_cast<double>(p_row[ctok]));
            child_nodes[n_children] = v;
            child_toks[n_children] = ctok;
            child_probs[n_children] = pv;
            child_mass += pv;
            ++n_children;
        }

        const double r_draw = (u_accept != nullptr)
            ? std::clamp(static_cast<double>(u_accept[step_idx++]), 0.0, 0.999999999)
            : 0.5;

        // Accept child c_k if r_draw falls inside its exact mass interval of width p(c_k).
        int accepted_child = -1;
        if (n_children > 0 && r_draw < child_mass) {
            double cum = 0.0;
            for (int j = 0; j < n_children; ++j) {
                cum += child_probs[j];
                if (r_draw < cum) {
                    accepted_child = child_nodes[j];
                    break;
                }
            }
            if (accepted_child < 0) accepted_child = child_nodes[n_children - 1];
        }

        if (accepted_child >= 0) {
            if (accepted_child > plan.branch1_len) res.took_secondary_branch = true;
            res.emitted[res.emitted_count++] = plan.tok[accepted_child];
            ++res.accepted_drafts;
            res.path[res.accepted_drafts] = accepted_child;
            u = accepted_child;
            continue;
        }

        // No child accepted: sample bonus/correction token from exact residual target distribution over non-children.
        double rem_sum = 0.0;
        for (int v = 0; v < vocab_size; ++v) {
            bool is_child = false;
            for (int j = 0; j < n_children; ++j) {
                if (child_toks[j] == v) { is_child = true; break; }
            }
            if (!is_child) rem_sum += std::max(0.0, static_cast<double>(p_row[v]));
        }
        int32_t bonus = 0;
        if (rem_sum > 0.0) {
            const double target_cdf = std::clamp(static_cast<double>(u_bonus), 0.0, 0.999999999) * rem_sum;
            double acc = 0.0;
            for (int v = 0; v < vocab_size; ++v) {
                bool is_child = false;
                for (int j = 0; j < n_children; ++j) {
                    if (child_toks[j] == v) { is_child = true; break; }
                }
                if (is_child) continue;
                const double pv = std::max(0.0, static_cast<double>(p_row[v]));
                if (pv > 0.0) {
                    acc += pv;
                    bonus = v;
                    if (acc >= target_cdf) break;
                }
            }
        } else {
            for (int v = 1; v < vocab_size; ++v) if (p_row[v] > p_row[bonus]) bonus = v;
        }
        res.emitted[res.emitted_count++] = bonus;
        break;
    }
    return res;
}

/// Safe in-place KV cache / indexer / DFly capture compaction & rollback plan.
struct DflyTreeCommitPlan {
    struct CopyOp {
        int32_t src_pos = 0;   ///< staging position `base_pos + path[k]`
        int32_t dst_pos = 0;   ///< committed position `base_pos + k`
        int32_t src_node = 0;  ///< tree node `path[k]`
        int32_t dst_slot = 0;  ///< compacted row index `k`
    };
    int32_t base_pos = 0;
    int32_t verified_end = 0;                    ///< base_pos + plan.T
    int32_t new_cache_len = 0;                   ///< base_pos + emitted_count
    int32_t last_accepted_node = 0;              ///< node index for next DFly context capture
    int copy_count = 0;                          ///< 0 when accepted path is linear prefix
    CopyOp copies[DflyTreePlan::kMaxNodes] = {}; ///< guaranteed src_pos > dst_pos, ascending dst_pos
    bool needs_compact = false;
    bool needs_rewind = false;
};

/// Construct the exact in-place KV / indexer / capture compaction & rollback plan.
/// Safe in-place because topological order enforces `path[k] >= k` for every `k`.
inline DflyTreeCommitPlan build_tree_commit_plan(const DflyTreePlan& plan,
                                                 const DflyTreeVerifyResult& vr,
                                                 int32_t base_pos) noexcept {
    DflyTreeCommitPlan cp{};
    cp.base_pos = base_pos;
    cp.verified_end = base_pos + plan.T;
    cp.new_cache_len = base_pos + vr.emitted_count;
    cp.last_accepted_node = (vr.emitted_count > 0) ? vr.path[vr.emitted_count - 1] : 0;
    cp.needs_rewind = (cp.new_cache_len < cp.verified_end);
    cp.copy_count = 0;
    for (int k = 1; k < vr.emitted_count; ++k) {
        const int32_t node = vr.path[k];
        if (node != k) {
            cp.copies[cp.copy_count++] = DflyTreeCommitPlan::CopyOp{
                base_pos + node, base_pos + k, node, k
            };
        }
    }
    cp.needs_compact = (cp.copy_count > 0);
    return cp;
}

/// Apply a `DflyTreeCommitPlan` to a contiguous host/test KV buffer (`stride_elems` elements per position).
template <typename T>
inline void apply_tree_compaction_inplace(T* buf, std::size_t stride_elems,
                                          const DflyTreeCommitPlan& cp) noexcept {
    if (!cp.needs_compact || buf == nullptr) return;
    for (int i = 0; i < cp.copy_count; ++i) {
        const auto& op = cp.copies[i];
        T* dst = buf + static_cast<std::size_t>(op.dst_pos) * stride_elems;
        const T* src = buf + static_cast<std::size_t>(op.src_pos) * stride_elems;
        for (std::size_t j = 0; j < stride_elems; ++j) dst[j] = src[j];
    }
}

/// Heavy-child-last DFS op packer for arbitrary rooted trees up to kMaxNodes=16 (max stack <= 3).
/// Packed format: bits 0..4 = node u, bits 5..8 = rslot+1, bits 9..12 = sslot+1, bit 16 on ops[0] = linear.
inline int pack_dfly_tree_dfs_ops(const DflyTreePlan& plan, int32_t* ops_out) noexcept {
    const int n = std::clamp(plan.T, 1, DflyTreePlan::kMaxNodes);
    bool linear = (plan.parent[0] == -1);
    uint32_t cmask[DflyTreePlan::kMaxNodes] = {};
    uint8_t sz[DflyTreePlan::kMaxNodes] = {};
    for (int u = 0; u < n; ++u) sz[u] = 1;
    for (int u = n - 1; u >= 1; --u) {
        const int p = std::clamp(static_cast<int>(plan.parent[u]), 0, u - 1);
        if (p != u - 1) linear = false;
        cmask[p] |= (uint32_t{1} << u);
        sz[p] = static_cast<uint8_t>(sz[p] + sz[u]);
    }
    int dfs_u[DflyTreePlan::kMaxNodes], dfs_r[DflyTreePlan::kMaxNodes], dfs_pop[DflyTreePlan::kMaxNodes];
    int top = 0, sp = 0, max_sp = 0, n_out = 0;
    dfs_u[top] = 0; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
    while (top > 0) {
        --top;
        const int u = dfs_u[top], rslot = dfs_r[top], do_pop = dfs_pop[top];
        if (do_pop) --sp;
        int sslot = -1;
        const uint32_t m = cmask[u];
        if (m == 0u) {
        } else if ((m & (m - 1u)) == 0u) {
            int c = 0;
            while (((m >> c) & 1u) == 0u) ++c;
            dfs_u[top] = c; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
        } else {
            int heavy = -1, hsz = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && static_cast<int>(sz[c]) > hsz) { hsz = static_cast<int>(sz[c]); heavy = c; }
            }
            sslot = sp++;
            if (sp > max_sp) max_sp = sp;
            dfs_u[top] = heavy; dfs_r[top] = sslot; dfs_pop[top] = 1; ++top;
            int first_light = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && c != heavy) { first_light = c; break; }
            }
            for (int c = n - 1; c >= 1; --c) {
                if (((m >> c) & 1u) && c != heavy) {
                    dfs_u[top] = c;
                    dfs_r[top] = (c == first_light) ? -1 : sslot;
                    dfs_pop[top] = 0;
                    ++top;
                }
            }
        }
        ops_out[n_out++] = (u & 31) | (((rslot + 1) & 15) << 5) | (((sslot + 1) & 15) << 9);
    }
    for (int i = n_out; i < DflyTreePlan::kMaxNodes; ++i) ops_out[i] = 0;
    if (linear && n_out > 0) ops_out[0] |= (1 << 16);
    return max_sp;
}

/// Deterministic hysteresis regime gate for activating 2-branch fork speculation.
/// Depends strictly on committed token counts and selector probabilities (zero wall-clock jitter).
struct DflyTreeRegimeGate {
    static constexpr int kWarmupRounds = 6;
    static constexpr double kOnThresh = 3.25;
    static constexpr double kOffThresh = 3.70;
    static constexpr double kAlpha = 0.125;

    int n_obs = 0;
    double sum = 0.0;
    double ema = 4.0;
    bool active = false;

    void reset() noexcept { n_obs = 0; sum = 0.0; ema = 4.0; active = false; }

    bool observe(int committed_tokens, double e_linear = 0.0) noexcept {
        const double acc = static_cast<double>(std::max(1, committed_tokens));
        const double obs = (e_linear >= 1.0) ? (0.5 * acc + 0.5 * e_linear) : acc;
        ++n_obs;
        if (n_obs <= kWarmupRounds) {
            sum += obs;
            ema = sum / static_cast<double>(n_obs);
            if (n_obs == kWarmupRounds && ema < kOnThresh) active = true;
        } else {
            ema = (1.0 - kAlpha) * ema + kAlpha * obs;
            if (!active && ema < kOnThresh) active = true;
            else if (active && ema > kOffThresh) active = false;
        }
        return active;
    }
};

}  // namespace strata::hy4_flash
