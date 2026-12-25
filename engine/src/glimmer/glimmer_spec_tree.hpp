#pragma once
// engine/src/glimmer/glimmer_spec_tree.hpp
// Cleanroom MIT lossless tree speculative decoding data structures, best-first
// DFlash-2 + SuffixDrafter tree builder, and greedy / stochastic rejection /
// exponential-race verifiers for Muse-Glimmer 1.5 (`strata-glimmer`).
//
// Host-only C++17/C++20 header: zero CUDA/HIP/SYCL/Metal runtime dependencies.
//
// Lossless stochastic tree rejection sampling design (one stochastic draw child
// per node from q(.|u) accepted with min(1, p_target / q_draft), normalized
// residual max(0, p_target - q_draft) with deterministic fallback / suffix echo
// siblings) follows the MIT-licensed algorithm in oscarsantanaarias/Sneo
// (src/drafttree.h), implemented cleanroom for Strata's DFlash-2 bilinear
// selector and SuffixDrafter.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer {

inline constexpr int kMaxSpecTreeNodes = 32;
inline constexpr int kDefaultSpecTreeNodes = 16;
inline constexpr int kSpecTreeTopK = 16;
inline constexpr int kSpecTreeMaxDepth = 15; // DFlash-2 predicts 15 successor positions

struct SpecTreeCand {
    float score = -std::numeric_limits<float>::infinity();
    int32_t id = -1;
};

// Topological verify tree (up to 32 nodes; CUDA Split-K uses 2..16 nodes).
// Invariants:
//   - 1 <= n_nodes <= kMaxSpecTreeNodes
//   - parent[0] == -1, depth[0] == 0, tree_mask[0] == 1u
//   - For all 1 <= i < n_nodes:
//       0 <= parent[i] < i
//       depth[i] == depth[parent[i]] + 1
//       tree_mask[i] == (tree_mask[parent[i]] | (1u << i))
//   - Siblings sharing a parent have distinct token_id values.
//   - If drawn_slot[u] >= 0: parent[drawn_slot[u]] == u and q_probs[u][0..q_cnt[u]-1]
//     sums to 1.0 over distinct token IDs including token_id[drawn_slot[u]].
struct SpecTree {
    int n_nodes = 0;
    std::array<int32_t, kMaxSpecTreeNodes> token_id{};
    std::array<int32_t, kMaxSpecTreeNodes> parent{};
    std::array<int32_t, kMaxSpecTreeNodes> depth{};
    std::array<uint32_t, kMaxSpecTreeNodes> tree_mask{};
    std::array<int32_t, kMaxSpecTreeNodes> drawn_slot{};
    std::array<uint8_t, kMaxSpecTreeNodes> q_cnt{};
    std::array<std::array<int32_t, kSpecTreeTopK>, kMaxSpecTreeNodes> q_ids{};
    std::array<std::array<float, kSpecTreeTopK>, kMaxSpecTreeNodes> q_probs{};
    std::array<uint8_t, kMaxSpecTreeNodes> from_suffix{};
    std::array<float, kMaxSpecTreeNodes> top1_prob{};

    void clear() noexcept {
        n_nodes = 0;
        token_id.fill(0);
        parent.fill(-1);
        depth.fill(0);
        tree_mask.fill(0u);
        drawn_slot.fill(-1);
        q_cnt.fill(0u);
        from_suffix.fill(0u);
        top1_prob.fill(0.0f);
        for (int i = 0; i < kMaxSpecTreeNodes; ++i) {
            q_ids[static_cast<size_t>(i)].fill(-1);
            q_probs[static_cast<size_t>(i)].fill(0.0f);
        }
    }

    int add_root(int32_t anchor_tok) noexcept {
        clear();
        n_nodes = 1;
        token_id[0] = anchor_tok;
        parent[0] = -1;
        depth[0] = 0;
        tree_mask[0] = 1u;
        return 0;
    }

    int add_child(int parent_idx, int32_t tok, bool suffix_node = false) noexcept {
        if (n_nodes <= 0 || n_nodes >= kMaxSpecTreeNodes) return -1;
        if (parent_idx < 0 || parent_idx >= n_nodes) return -1;
        const int existing = find_child(parent_idx, tok);
        if (existing >= 0) return existing;
        const int idx = n_nodes++;
        token_id[static_cast<size_t>(idx)] = tok;
        parent[static_cast<size_t>(idx)] = parent_idx;
        depth[static_cast<size_t>(idx)] = depth[static_cast<size_t>(parent_idx)] + 1;
        tree_mask[static_cast<size_t>(idx)] =
            tree_mask[static_cast<size_t>(parent_idx)] | (1u << static_cast<unsigned>(idx));
        drawn_slot[static_cast<size_t>(idx)] = -1;
        q_cnt[static_cast<size_t>(idx)] = 0u;
        from_suffix[static_cast<size_t>(idx)] = suffix_node ? 1u : 0u;
        return idx;
    }

    int find_child(int parent_idx, int32_t tok) const noexcept {
        if (parent_idx < 0 || parent_idx >= n_nodes) return -1;
        for (int i = parent_idx + 1; i < n_nodes; ++i) {
            if (parent[static_cast<size_t>(i)] == parent_idx &&
                token_id[static_cast<size_t>(i)] == tok) {
                return i;
            }
        }
        return -1;
    }

    bool validate() const noexcept {
        if (n_nodes < 1 || n_nodes > kMaxSpecTreeNodes) return false;
        if (parent[0] != -1 || depth[0] != 0 || tree_mask[0] != 1u) return false;
        for (int i = 1; i < n_nodes; ++i) {
            const int p = parent[static_cast<size_t>(i)];
            if (p < 0 || p >= i) return false;
            if (depth[static_cast<size_t>(i)] != depth[static_cast<size_t>(p)] + 1) return false;
            const uint32_t expected_mask =
                tree_mask[static_cast<size_t>(p)] | (1u << static_cast<unsigned>(i));
            if (tree_mask[static_cast<size_t>(i)] != expected_mask) return false;
            for (int j = p + 1; j < i; ++j) {
                if (parent[static_cast<size_t>(j)] == p &&
                    token_id[static_cast<size_t>(j)] == token_id[static_cast<size_t>(i)]) {
                    return false;
                }
            }
        }
        for (int u = 0; u < n_nodes; ++u) {
            const int ds = drawn_slot[static_cast<size_t>(u)];
            if (ds >= 0) {
                if (ds <= u || ds >= n_nodes) return false;
                if (parent[static_cast<size_t>(ds)] != u) return false;
                const int qc = static_cast<int>(q_cnt[static_cast<size_t>(u)]);
                if (qc < 1 || qc > kSpecTreeTopK) return false;
                double sum = 0.0;
                bool found_drawn = false;
                const int32_t dtok = token_id[static_cast<size_t>(ds)];
                for (int k = 0; k < qc; ++k) {
                    const float p = q_probs[static_cast<size_t>(u)][static_cast<size_t>(k)];
                    if (!std::isfinite(p) || p < 0.0f) return false;
                    sum += static_cast<double>(p);
                    if (q_ids[static_cast<size_t>(u)][static_cast<size_t>(k)] == dtok && p > 0.0f) {
                        found_drawn = true;
                    }
                }
                if (!found_drawn || std::fabs(sum - 1.0) > 1e-3) return false;
            }
        }
        return true;
    }

    float lookup_q(int u, int32_t tok) const noexcept {
        if (u < 0 || u >= n_nodes) return 0.0f;
        const int qc = static_cast<int>(q_cnt[static_cast<size_t>(u)]);
        for (int k = 0; k < qc; ++k) {
            if (q_ids[static_cast<size_t>(u)][static_cast<size_t>(k)] == tok) {
                return q_probs[static_cast<size_t>(u)][static_cast<size_t>(k)];
            }
        }
        return 0.0f;
    }
};

struct SpecTreeVerifyResult {
    std::vector<int32_t> accepted_tokens; // committed tokens emitted this round (accepted drafts + bonus)
    std::vector<int32_t> winning_slots;   // exact tree slot path [0, s1, ..., s_{K-1}]
    int accepted_drafts = 0;              // K - 1
    int32_t bonus_token = 0;              // final emitted token (next round's anchor)
    bool is_linear = true;                // true iff winning_slots[i] == i for all i < K
    bool suffix_hit = false;              // true iff any accepted slot came from a suffix graft
};

// Host-side Philox4x32-10 matching GPU philox4x32_10 in glimmer_kernels.cuh bit-for-bit.
inline std::array<uint32_t, 4> host_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                                  uint64_t seed) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return {c0, c1, c2, c3};
}

inline double host_u01_from_u32(uint32_t x) noexcept {
    return (static_cast<double>(x) + 0.5) * (1.0 / 4294967296.0);
}

struct SpecTreeBuildOptions {
    int max_nodes = kDefaultSpecTreeNodes; // 2..32
    int max_depth = kSpecTreeMaxDepth;     // 1..15
    bool stochastic = false;               // true for lossless stochastic Leviathan (temp > 0, non-ZE)
    float draft_temp = 1.0f;               // softmax temperature for draft probabilities
    int max_suffix_graft = 4;              // max suffix echo nodes grafted into tree
    int min_chain_len = 0;                 // primary-chain depth floor before spending slots on sibling forks
    uint64_t rng_seed = 0;
    uint32_t step_idx = 0;
};

// Adaptive chain-vs-branch policy shared bit-for-bit with GPU `k_dflash_selector_tree` / `TreeCondLoop`.
// `ema_acc_q8` is Q8 fixed-point EMA of accepted drafts (initialized to 4 * 256).
// - Low acceptance (prose/reasoning, ema ~ 1..3): reserves 5..6 backbone nodes, leaving 9..10 for forks.
// - Mid acceptance (code/agentic, ema ~ 4..8): reserves ceil(ema) + 3 backbone nodes + top forks.
// - High acceptance (copy-edits/boilerplate, ema >= 9.0 or prev_acc >= 11): full linear chain (zero fork tax).
inline int spec_tree_update_ema_q8(int ema_acc_q8, int accepted) noexcept {
    const int a = std::clamp(accepted, 0, kSpecTreeMaxDepth);
    return (3 * ema_acc_q8 + a * 256 + 2) >> 2;
}

inline int spec_tree_chain_floor(int ema_acc_q8, int prev_acc, int max_nodes) noexcept {
    const int max_d = std::clamp(max_nodes - 1, 1, kSpecTreeMaxDepth);
    if (ema_acc_q8 >= 9 * 256 || prev_acc >= 11) {
        return max_d;
    }
    const int ema_ceil = (std::max(0, ema_acc_q8) + 255) >> 8;
    return std::clamp(ema_ceil + 3, 5, max_d);
}

// Build a best-first hybrid spine-tree from DFlash-2 predecessor-conditioned scores + optional
// SuffixDrafter root and branch-node echo grafts.
// `score_node_fn(int step_r, int32_t pred_tok, SpecTreeCand out_cands[16]) -> int` writes up to 16 valid
// (score, token_id) candidates for step `step_r` conditioned on `pred_tok` and returns the count.
// `branch_grafts` (optional, `n_branch_grafts * 6` int32s): each 6-tuple is
// `{trigger_tok, cont_len (1..4), c0, c1, c2, c3}`; if a depth-1 node (spine or runner-up fork)
// matches `trigger_tok`, its continuation is grafted directly onto that branch node.
template <typename ScoreNodeFn>
inline SpecTree build_dflash_spec_tree(
    int32_t anchor_tok,
    ScoreNodeFn&& score_node_fn,
    const SpecTreeBuildOptions& opt,
    const int32_t* suffix_toks = nullptr,
    int suffix_len = 0,
    const int32_t* branch_grafts = nullptr,
    int n_branch_grafts = 0) {
    SpecTree tree;
    tree.add_root(anchor_tok);

    const int max_nodes = std::clamp(opt.max_nodes, 1, kMaxSpecTreeNodes);
    if (max_nodes <= 1) return tree;
    const int max_depth = std::clamp(opt.max_depth, 1, kSpecTreeMaxDepth);
    const float inv_t = (opt.draft_temp > 1e-4f) ? (1.0f / opt.draft_temp) : 1.0f;

    // Reserve optional suffix graft slots (only when suffix_len > 0 or branch grafts exist and max_nodes >= 4).
    const int branch_est = (branch_grafts && n_branch_grafts > 0 && opt.max_suffix_graft > 0 && max_nodes >= 4)
                               ? std::min(2, opt.max_suffix_graft)
                               : 0;
    const int root_suf_cap = (suffix_toks && suffix_len > 0 && max_nodes >= 4)
                                 ? std::min({suffix_len, opt.max_suffix_graft, max_nodes / 2})
                                 : 0;
    const int suf_cap = std::max(root_suf_cap, branch_est);
    const int dflash_budget = std::max(2, max_nodes - suf_cap);

    struct NodeFrontier {
        int count = 0;
        std::array<int32_t, kSpecTreeTopK> ids{};
        std::array<float, kSpecTreeTopK> probs{};   // softmax draft probability
        std::array<float, kSpecTreeTopK> q_draw{};  // pruned draw probability (stochastic mode)
        std::array<uint8_t, kSpecTreeTopK> used{};
        bool draws = false;
        int drawn_idx = -1;
        float reach = 0.0f;
        int next_cand = -1; // -1 = stochastic draw pending, >=0 = deterministic candidate index
        float worth = 0.0f;
    };

    std::array<NodeFrontier, kMaxSpecTreeNodes> frontiers{};

    auto update_offer = [](NodeFrontier& f) noexcept {
        f.next_cand = -1;
        f.worth = 0.0f;
        if (f.count <= 0) return;
        if (f.draws && f.drawn_idx < 0) {
            // Expected gain of drawing once from q_draw: approximated by sum(q * p) * reach.
            float exp_hit = 0.0f;
            for (int k = 0; k < f.count; ++k) {
                exp_hit += f.q_draw[static_cast<size_t>(k)] * f.probs[static_cast<size_t>(k)];
            }
            // Floor by max_prob so stochastic draw is always competitive at root/shallow depth.
            float max_p = 0.0f;
            for (int k = 0; k < f.count; ++k) {
                if (f.probs[static_cast<size_t>(k)] > max_p) max_p = f.probs[static_cast<size_t>(k)];
            }
            f.worth = f.reach * std::max(exp_hit, max_p);
            return;
        }
        // Remaining mass weight after an optional stochastic draw.
        const float rem_scale = (f.drawn_idx >= 0)
                                    ? std::max(0.05f, 1.0f - f.probs[static_cast<size_t>(f.drawn_idx)])
                                    : 1.0f;
        for (int k = 0; k < f.count; ++k) {
            if (f.used[static_cast<size_t>(k)]) continue;
            const float w = f.reach * rem_scale * f.probs[static_cast<size_t>(k)];
            if (w > f.worth ||
                (w == f.worth && w > 0.0f && f.next_cand >= 0 &&
                 f.ids[static_cast<size_t>(k)] < f.ids[static_cast<size_t>(f.next_cand)])) {
                f.worth = w;
                f.next_cand = k;
            }
        }
    };

    auto expand_node = [&](int u, float reach) {
        NodeFrontier& f = frontiers[static_cast<size_t>(u)];
        f = NodeFrontier{};
        f.reach = reach;
        const int d = tree.depth[static_cast<size_t>(u)];
        if (d >= max_depth) return;

        SpecTreeCand raw[kSpecTreeTopK];
        int cnt = score_node_fn(d, tree.token_id[static_cast<size_t>(u)], raw);
        cnt = std::clamp(cnt, 0, kSpecTreeTopK);
        if (cnt <= 0) return;

        // Deduplicate token IDs keeping the highest score per token.
        int uniq = 0;
        for (int i = 0; i < cnt; ++i) {
            if (raw[i].id < 0 || !std::isfinite(raw[i].score)) continue;
            int dup = -1;
            for (int j = 0; j < uniq; ++j) {
                if (f.ids[static_cast<size_t>(j)] == raw[i].id) {
                    dup = j;
                    break;
                }
            }
            if (dup >= 0) {
                if (raw[i].score > f.probs[static_cast<size_t>(dup)]) {
                    f.probs[static_cast<size_t>(dup)] = raw[i].score;
                }
            } else {
                f.ids[static_cast<size_t>(uniq)] = raw[i].id;
                f.probs[static_cast<size_t>(uniq)] = raw[i].score;
                ++uniq;
            }
        }
        if (uniq <= 0) return;

        float mx = f.probs[0];
        for (int i = 1; i < uniq; ++i) mx = std::max(mx, f.probs[static_cast<size_t>(i)]);
        double sum_p = 0.0;
        for (int i = 0; i < uniq; ++i) {
            const float w = std::exp((f.probs[static_cast<size_t>(i)] - mx) * inv_t);
            f.probs[static_cast<size_t>(i)] = w;
            sum_p += static_cast<double>(w);
        }
        if (sum_p <= 0.0) return;
        const double inv_sum = 1.0 / sum_p;
        float max_p = 0.0f;
        for (int i = 0; i < uniq; ++i) {
            f.probs[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(f.probs[static_cast<size_t>(i)]) * inv_sum);
            if (f.probs[static_cast<size_t>(i)] > max_p) max_p = f.probs[static_cast<size_t>(i)];
        }
        tree.top1_prob[static_cast<size_t>(u)] = max_p;
        f.count = uniq;

        if (opt.stochastic && uniq >= 2) {
            // Prune negligible tail (< max_p / 50) before stochastic draw.
            const float floor_p = max_p * 0.02f;
            double qsum = 0.0;
            int q_alive = 0;
            for (int i = 0; i < uniq; ++i) {
                if (f.probs[static_cast<size_t>(i)] >= floor_p) {
                    f.q_draw[static_cast<size_t>(i)] = f.probs[static_cast<size_t>(i)];
                    qsum += static_cast<double>(f.q_draw[static_cast<size_t>(i)]);
                    ++q_alive;
                } else {
                    f.q_draw[static_cast<size_t>(i)] = 0.0f;
                }
            }
            if (q_alive >= 2 && qsum > 0.0) {
                const double inv_q = 1.0 / qsum;
                for (int i = 0; i < uniq; ++i) {
                    f.q_draw[static_cast<size_t>(i)] =
                        static_cast<float>(static_cast<double>(f.q_draw[static_cast<size_t>(i)]) * inv_q);
                }
                f.draws = true;
            }
        }
        update_offer(f);
    };

    expand_node(0, 1.0f);

    // Confidence gate for automatic spine extension past `min_chain_len`: if the spine tip's
    // top-1 probability is >= 0.85 and runner-up is < 0.12 (low ambiguity), keep extending the
    // spine rather than spending slots on <12% forks. Checked BEFORE rolling RNG (100% lossless).
    auto spine_tip_confident = [&](int u) noexcept -> bool {
        if (u < 0 || u >= tree.n_nodes) return false;
        const NodeFrontier& fu = frontiers[static_cast<size_t>(u)];
        if (fu.count <= 0 || fu.worth <= 0.0f) return false;
        float top1 = 0.0f, top2 = 0.0f;
        for (int k = 0; k < fu.count; ++k) {
            const float p = fu.probs[static_cast<size_t>(k)];
            if (p >= top1) { top2 = top1; top1 = p; }
            else if (p > top2) { top2 = p; }
        }
        return (top1 >= 0.85f && top2 < 0.12f);
    };

    // Phase A (Adaptive + Confidence-Gated Spine): extend primary spine for at least `chain_rem`
    // steps AND continue while spine tip stays high-confidence (`top1 >= 0.85, top2 < 0.12`).
    int chain_rem = std::clamp(opt.min_chain_len, 0, std::min(dflash_budget - 1, max_depth));
    int chain_cur = 0;
    bool spine_active = (chain_rem > 0 || spine_tip_confident(0));

    // Best-first expansion up to dflash_budget nodes.
    // Crucially, in stochastic mode the expanding node `best_u` is chosen BEFORE rolling the RNG.
    while (tree.n_nodes < dflash_budget) {
        int best_u = -1;
        float best_w = 0.0f;
        float best_other_w = 0.0f;
        if (spine_active && chain_rem == 0) {
            for (int u = 0; u < tree.n_nodes; ++u) {
                if (u != chain_cur && frontiers[static_cast<size_t>(u)].worth > best_other_w) {
                    best_other_w = frontiers[static_cast<size_t>(u)].worth;
                }
            }
        }
        const bool extend_spine =
            spine_active && chain_cur >= 0 && chain_cur < tree.n_nodes &&
            frontiers[static_cast<size_t>(chain_cur)].worth > 0.0f &&
            (chain_rem > 0 || (spine_tip_confident(chain_cur) && best_other_w < 0.20f));
        if (extend_spine) {
            best_u = chain_cur;
            best_w = frontiers[static_cast<size_t>(chain_cur)].worth;
        } else {
            spine_active = false;
            chain_rem = 0;
            for (int u = 0; u < tree.n_nodes; ++u) {
                const float w = frontiers[static_cast<size_t>(u)].worth;
                if (w > best_w) {
                    best_w = w;
                    best_u = u;
                }
            }
        }
        if (best_u < 0 || best_w <= 0.0f) break;

        NodeFrontier& f = frontiers[static_cast<size_t>(best_u)];
        int pick = f.next_cand;
        bool is_stochastic_draw = false;
        if (pick < 0 && f.draws && f.drawn_idx < 0) {
            const auto r4 = host_philox4x32_10(
                static_cast<uint32_t>(best_u), opt.step_idx, 0x54524545u, 0u, opt.rng_seed);
            double u01 = host_u01_from_u32(r4[0]);
            int chosen = -1;
            for (int k = 0; k < f.count; ++k) {
                const float qk = f.q_draw[static_cast<size_t>(k)];
                if (qk <= 0.0f) continue;
                chosen = k;
                u01 -= static_cast<double>(qk);
                if (u01 <= 0.0) break;
            }
            if (chosen < 0) chosen = 0;
            pick = chosen;
            f.drawn_idx = chosen;
            is_stochastic_draw = true;
        }
        if (pick < 0 || pick >= f.count) {
            f.worth = 0.0f;
            if (best_u == chain_cur) { spine_active = false; chain_rem = 0; }
            continue;
        }

        f.used[static_cast<size_t>(pick)] = 1u;
        const int32_t tok = f.ids[static_cast<size_t>(pick)];
        const float child_reach = f.reach * f.probs[static_cast<size_t>(pick)];
        const int child_slot = tree.add_child(best_u, tok, /*suffix_node=*/false);
        if (child_slot < 0) break;

        if (is_stochastic_draw) {
            tree.drawn_slot[static_cast<size_t>(best_u)] = child_slot;
            uint8_t qc = 0u;
            for (int k = 0; k < f.count; ++k) {
                if (f.q_draw[static_cast<size_t>(k)] > 0.0f) {
                    tree.q_ids[static_cast<size_t>(best_u)][qc] = f.ids[static_cast<size_t>(k)];
                    tree.q_probs[static_cast<size_t>(best_u)][qc] = f.q_draw[static_cast<size_t>(k)];
                    ++qc;
                }
            }
            tree.q_cnt[static_cast<size_t>(best_u)] = qc;
        }

        update_offer(f);
        expand_node(child_slot, child_reach);
        if (extend_spine) {
            chain_cur = child_slot;
            if (chain_rem > 0) --chain_rem;
        }
    }

    // Graft optional SuffixDrafter prompt-echo chains off BOTH root AND depth-1 branch nodes
    // (deduplicating any shared prefix and marking shared nodes `from_suffix = 1`).
    int grafted_total = 0;
    const int graft_budget = std::min(opt.max_suffix_graft, max_nodes / 2);
    if (root_suf_cap > 0) {
        int cur = 0;
        for (int i = 0; i < suffix_len && grafted_total < root_suf_cap && tree.n_nodes < max_nodes; ++i) {
            if (tree.depth[static_cast<size_t>(cur)] >= max_depth) break;
            const int32_t tok = suffix_toks[i];
            if (tok < 0) break;
            const int existing = tree.find_child(cur, tok);
            if (existing >= 0) {
                tree.from_suffix[static_cast<size_t>(existing)] = 1u;
                cur = existing;
                continue;
            }
            const int next = tree.add_child(cur, tok, /*suffix_node=*/true);
            if (next < 0) break;
            cur = next;
            ++grafted_total;
        }
    }
    if (branch_grafts && n_branch_grafts > 0 && graft_budget > 0) {
        const int nb = std::min(n_branch_grafts, 2);
        for (int b = 0; b < nb && grafted_total < graft_budget && tree.n_nodes < max_nodes; ++b) {
            const int32_t trig = branch_grafts[b * 6 + 0];
            const int clen = std::clamp(branch_grafts[b * 6 + 1], 0, 4);
            if (trig < 0 || clen <= 0) continue;
            const int v = tree.find_child(0, trig);
            if (v < 0) continue;
            tree.from_suffix[static_cast<size_t>(v)] = 1u;
            int cur = v;
            for (int i = 0; i < clen && grafted_total < graft_budget && tree.n_nodes < max_nodes; ++i) {
                if (tree.depth[static_cast<size_t>(cur)] >= max_depth) break;
                const int32_t tok = branch_grafts[b * 6 + 2 + i];
                if (tok < 0) break;
                const int existing = tree.find_child(cur, tok);
                if (existing >= 0) {
                    tree.from_suffix[static_cast<size_t>(existing)] = 1u;
                    cur = existing;
                    continue;
                }
                const int next = tree.add_child(cur, tok, /*suffix_node=*/true);
                if (next < 0) break;
                cur = next;
                ++grafted_total;
            }
        }
    }

    // If suffix deduplication left unused slots before max_nodes, continue best-first DFlash expansion.
    while (tree.n_nodes < max_nodes) {
        int best_u = -1;
        float best_w = 0.0f;
        for (int u = 0; u < tree.n_nodes; ++u) {
            const float w = frontiers[static_cast<size_t>(u)].worth;
            if (w > best_w) {
                best_w = w;
                best_u = u;
            }
        }
        if (best_u < 0 || best_w <= 0.0f) break;
        NodeFrontier& f = frontiers[static_cast<size_t>(best_u)];
        int pick = f.next_cand;
        bool is_stochastic_draw = false;
        if (pick < 0 && f.draws && f.drawn_idx < 0) {
            const auto r4 = host_philox4x32_10(
                static_cast<uint32_t>(best_u), opt.step_idx, 0x54524545u, 0u, opt.rng_seed);
            double u01 = host_u01_from_u32(r4[0]);
            int chosen = -1;
            for (int k = 0; k < f.count; ++k) {
                const float qk = f.q_draw[static_cast<size_t>(k)];
                if (qk <= 0.0f) continue;
                chosen = k;
                u01 -= static_cast<double>(qk);
                if (u01 <= 0.0) break;
            }
            if (chosen < 0) chosen = 0;
            pick = chosen;
            f.drawn_idx = chosen;
            is_stochastic_draw = true;
        }
        if (pick < 0 || pick >= f.count) {
            f.worth = 0.0f;
            continue;
        }
        f.used[static_cast<size_t>(pick)] = 1u;
        const int32_t tok = f.ids[static_cast<size_t>(pick)];
        const int existing = tree.find_child(best_u, tok);
        if (existing >= 0) {
            if (is_stochastic_draw && tree.drawn_slot[static_cast<size_t>(best_u)] < 0) {
                tree.drawn_slot[static_cast<size_t>(best_u)] = existing;
                uint8_t qc = 0u;
                for (int k = 0; k < f.count; ++k) {
                    if (f.q_draw[static_cast<size_t>(k)] > 0.0f) {
                        tree.q_ids[static_cast<size_t>(best_u)][qc] = f.ids[static_cast<size_t>(k)];
                        tree.q_probs[static_cast<size_t>(best_u)][qc] = f.q_draw[static_cast<size_t>(k)];
                        ++qc;
                    }
                }
                tree.q_cnt[static_cast<size_t>(best_u)] = qc;
            }
            update_offer(f);
            continue;
        }
        const float child_reach = f.reach * f.probs[static_cast<size_t>(pick)];
        const int child_slot = tree.add_child(best_u, tok, /*suffix_node=*/false);
        if (child_slot < 0) break;
        if (is_stochastic_draw) {
            tree.drawn_slot[static_cast<size_t>(best_u)] = child_slot;
            uint8_t qc = 0u;
            for (int k = 0; k < f.count; ++k) {
                if (f.q_draw[static_cast<size_t>(k)] > 0.0f) {
                    tree.q_ids[static_cast<size_t>(best_u)][qc] = f.ids[static_cast<size_t>(k)];
                    tree.q_probs[static_cast<size_t>(best_u)][qc] = f.q_draw[static_cast<size_t>(k)];
                    ++qc;
                }
            }
            tree.q_cnt[static_cast<size_t>(best_u)] = qc;
        }
        update_offer(f);
        expand_node(child_slot, child_reach);
    }

    return tree;
}

// Walk a verify tree given one lossless target-chosen token `chosen_ids[u]` per node `u in [0..n_nodes-1]`.
// Works identically for:
//   - Greedy (chosen_ids[u] = argmax(target_logits[u])) -> 100% bit-identical to T=1 greedy
//   - Lossless stochastic Leviathan (chosen_ids[u] from k_verify_tree_leviathan) -> exact target distribution
//   - Lossless ZE exponential race (chosen_ids[u] from k_verify_exp_race keyed by pos0 + depth[u]) -> bit-identical to T=1 ZE
inline SpecTreeVerifyResult walk_spec_tree(const SpecTree& tree, const int32_t* chosen_ids) {
    SpecTreeVerifyResult out;
    if (tree.n_nodes <= 0 || !chosen_ids) return out;
    out.winning_slots.reserve(static_cast<size_t>(tree.n_nodes));
    out.accepted_tokens.reserve(static_cast<size_t>(tree.n_nodes));

    int u = 0;
    out.winning_slots.push_back(0);
    while (true) {
        const int32_t y = chosen_ids[u];
        out.accepted_tokens.push_back(y);
        out.bonus_token = y;
        const int v = tree.find_child(u, y);
        if (v < 0) break;
        if (v != static_cast<int>(out.winning_slots.size())) out.is_linear = false;
        if (tree.from_suffix[static_cast<size_t>(v)] != 0u) out.suffix_hit = true;
        out.winning_slots.push_back(v);
        u = v;
    }
    out.accepted_drafts = static_cast<int>(out.winning_slots.size()) - 1;
    return out;
}

// Host-side single-node lossless Leviathan rejection sample over a filtered probability distribution
// `target_dist` (pairs of {token_id, p} summing to 1.0).
// Mathematically guarantees Pr(return == x) == p(x) for every token x.
inline int32_t sample_tree_node_leviathan(
    const SpecTree& tree,
    int u,
    const std::vector<std::pair<int32_t, double>>& target_dist,
    std::mt19937_64& rng) {
    if (target_dist.empty()) return 0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int ds = (u >= 0 && u < tree.n_nodes) ? tree.drawn_slot[static_cast<size_t>(u)] : -1;

    if (ds >= 0) {
        const int32_t dtok = tree.token_id[static_cast<size_t>(ds)];
        const double q_d = static_cast<double>(tree.lookup_q(u, dtok));
        double p_d = 0.0;
        for (const auto& kv : target_dist) {
            if (kv.first == dtok) {
                p_d = kv.second;
                break;
            }
        }
        if (q_d > 0.0 && p_d > 0.0 && u01(rng) * q_d < p_d) {
            return dtok;
        }
        // Rejected: sample from exact normalized residual max(0, p(x) - q(x)).
        double z_res = 0.0;
        for (const auto& kv : target_dist) {
            const double qx = static_cast<double>(tree.lookup_q(u, kv.first));
            if (kv.second > qx) z_res += (kv.second - qx);
        }
        if (z_res > 1e-12) {
            const double target = u01(rng) * z_res;
            double acc = 0.0;
            int32_t last = target_dist.front().first;
            for (const auto& kv : target_dist) {
                const double w = kv.second - static_cast<double>(tree.lookup_q(u, kv.first));
                if (w > 0.0) {
                    last = kv.first;
                    acc += w;
                    if (acc > target) return last;
                }
            }
            return last;
        }
    }

    // No stochastic draw at node u (or residual mass zero): sample directly from p.
    double z_p = 0.0;
    for (const auto& kv : target_dist) {
        if (kv.second > 0.0) z_p += kv.second;
    }
    const double target = u01(rng) * z_p;
    double acc = 0.0;
    int32_t last = target_dist.front().first;
    for (const auto& kv : target_dist) {
        if (kv.second > 0.0) {
            last = kv.first;
            acc += kv.second;
            if (acc > target) return last;
        }
    }
    return last;
}

// Compute the exact compact ring slot matching GPU sw_slot_fast(pos, kv_cap, mask).
inline int spec_tree_ring_slot(int pos, int kv_cap) noexcept {
    if (kv_cap <= 0) return pos;
    if ((kv_cap & (kv_cap - 1)) == 0) return pos & (kv_cap - 1);
    const int r = pos % kv_cap;
    return (r < 0) ? (r + kv_cap) : r;
}

// Pure-CPU reference in-place winning-path KV compaction (for unit-testing linear,
// non-linear, and SWA ring wrap-around invariance against GPU k_compact_tree_kv).
template <typename RowT>
inline void compact_tree_kv_rows_inplace(
    RowT* kv_rows,
    int pos0,
    int kv_cap,
    const int32_t* win_slots,
    int keep_n) noexcept {
    if (!kv_rows || !win_slots || keep_n <= 1) return;
    for (int i = 0; i < keep_n; ++i) {
        const int src_rel = win_slots[i];
        if (src_rel == i) continue;
        const int src = spec_tree_ring_slot(pos0 + src_rel, kv_cap);
        const int dst = spec_tree_ring_slot(pos0 + i, kv_cap);
        kv_rows[dst] = kv_rows[src];
    }
}

// Lightweight, zero-allocation per-request speculative decoding metrics (emitted as single-line
// JSON on stderr only when GLIMMER_SPEC_STATS=1; zero overhead when disabled).
struct SpecMetrics {
    uint64_t verify_rounds = 0;
    uint64_t draft_tokens_proposed = 0;
    uint64_t draft_tokens_accepted = 0;
    std::array<uint64_t, 65> exact_streak_counts{}; // [0..63], [64] = 64+
    uint32_t max_accept_streak = 0;

    uint64_t linear_rounds = 0;
    uint64_t tree_rounds = 0;
    uint64_t cond_loop_rounds = 0;
    uint64_t linear_accepted = 0;
    uint64_t tree_accepted = 0;

    uint64_t sum_tree_nodes = 0;
    uint64_t sum_tree_depth = 0;
    uint64_t sum_branch_children = 0;
    uint64_t sum_internal_nodes = 0;
    uint32_t max_branching_width = 0;

    uint64_t primary_spine_accepted = 0;
    uint64_t fork_branch_accepted = 0;
    uint64_t fork_rescue_rounds = 0;
    uint64_t fork_rescue_bonus_tokens = 0;

    uint64_t accepted_dflash = 0;
    uint64_t accepted_suffix_spine = 0;
    uint64_t accepted_post_fork_suffix_graft = 0;

    std::array<uint64_t, 17> reject_depth_hist{}; // [0..15], [16] = 16+
    double sum_top1_prob_accepted = 0.0;
    uint64_t cnt_top1_prob_accepted = 0;
    double sum_top1_prob_rejected = 0.0;
    uint64_t cnt_top1_prob_rejected = 0;

    uint64_t timed_rounds = 0;
    double propose_s = 0.0;
    double verify_s = 0.0;
    double commit_s = 0.0;

    void record_streak(int accepted) noexcept {
        const int a = std::max(0, accepted);
        const int bin = std::min(a, 64);
        ++exact_streak_counts[static_cast<size_t>(bin)];
        if (static_cast<uint32_t>(a) > max_accept_streak) {
            max_accept_streak = static_cast<uint32_t>(a);
        }
    }

    void record_linear_round(int width, int offered, int accepted, bool from_suffix, bool from_cond_loop) noexcept {
        const int acc = std::max(0, accepted);
        const int off = std::max(0, offered);
        ++verify_rounds;
        ++linear_rounds;
        if (from_cond_loop) ++cond_loop_rounds;
        draft_tokens_proposed += static_cast<uint64_t>(off);
        draft_tokens_accepted += static_cast<uint64_t>(acc);
        linear_accepted += static_cast<uint64_t>(acc);
        record_streak(acc);

        const int nodes = std::max(1, width);
        const int depth = std::max(0, nodes - 1);
        sum_tree_nodes += static_cast<uint64_t>(nodes);
        sum_tree_depth += static_cast<uint64_t>(depth);
        if (depth > 0) {
            sum_branch_children += static_cast<uint64_t>(depth);
            sum_internal_nodes += static_cast<uint64_t>(depth);
            if (max_branching_width < 1u) max_branching_width = 1u;
        }
        primary_spine_accepted += static_cast<uint64_t>(acc);
        if (from_suffix) {
            accepted_suffix_spine += static_cast<uint64_t>(acc);
        } else {
            accepted_dflash += static_cast<uint64_t>(acc);
        }
        if (acc < depth) {
            ++reject_depth_hist[static_cast<size_t>(std::min(acc, 16))];
        }
    }

    void record_tree_round(const SpecTree& tree, const SpecTreeVerifyResult& vr,
                           int offered, bool from_cond_loop) noexcept {
        const int n = std::clamp(tree.n_nodes, 1, kMaxSpecTreeNodes);
        const int acc = std::max(0, vr.accepted_drafts);
        const int off = std::max(0, offered);

        std::array<uint8_t, kMaxSpecTreeNodes> child_cnt{};
        std::array<int8_t, kMaxSpecTreeNodes> first_child{};
        first_child.fill(-1);
        int max_d = 0;
        for (int i = 1; i < n; ++i) {
            const int p = tree.parent[static_cast<size_t>(i)];
            if (p >= 0 && p < i) {
                ++child_cnt[static_cast<size_t>(p)];
                if (first_child[static_cast<size_t>(p)] < 0) {
                    first_child[static_cast<size_t>(p)] = static_cast<int8_t>(i);
                }
            }
            if (tree.depth[static_cast<size_t>(i)] > max_d) {
                max_d = tree.depth[static_cast<size_t>(i)];
            }
        }
        uint32_t max_bw = 0;
        uint32_t internal_n = 0;
        uint32_t total_ch = 0;
        for (int u = 0; u < n; ++u) {
            const uint32_t c = child_cnt[static_cast<size_t>(u)];
            if (c > 0) {
                ++internal_n;
                total_ch += c;
                if (c > max_bw) max_bw = c;
            }
        }
        const bool is_branched = (max_bw > 1u);

        ++verify_rounds;
        if (from_cond_loop) ++cond_loop_rounds;
        if (is_branched) {
            ++tree_rounds;
            tree_accepted += static_cast<uint64_t>(acc);
        } else {
            ++linear_rounds;
            linear_accepted += static_cast<uint64_t>(acc);
        }
        draft_tokens_proposed += static_cast<uint64_t>(off);
        draft_tokens_accepted += static_cast<uint64_t>(acc);
        record_streak(acc);

        sum_tree_nodes += static_cast<uint64_t>(n);
        sum_tree_depth += static_cast<uint64_t>(max_d);
        sum_branch_children += static_cast<uint64_t>(total_ch);
        sum_internal_nodes += static_cast<uint64_t>(internal_n);
        if (max_bw > max_branching_width) max_branching_width = max_bw;

        bool forked = false;
        const int keep = static_cast<int>(vr.winning_slots.size());
        for (int step = 1; step < keep; ++step) {
            const int prev_u = vr.winning_slots[static_cast<size_t>(step - 1)];
            const int cur_v = vr.winning_slots[static_cast<size_t>(step)];
            if (prev_u >= 0 && prev_u < n) {
                if (!forked && first_child[static_cast<size_t>(prev_u)] != cur_v) {
                    forked = true;
                    ++fork_rescue_rounds;
                }
                const float tp = tree.top1_prob[static_cast<size_t>(prev_u)];
                if (tp > 0.0f) {
                    sum_top1_prob_accepted += static_cast<double>(tp);
                    ++cnt_top1_prob_accepted;
                }
            }
            const bool is_suf = (cur_v >= 0 && cur_v < n && tree.from_suffix[static_cast<size_t>(cur_v)] != 0u);
            if (!forked) {
                ++primary_spine_accepted;
                if (is_suf) ++accepted_suffix_spine;
                else ++accepted_dflash;
            } else {
                ++fork_branch_accepted;
                ++fork_rescue_bonus_tokens;
                if (is_suf) ++accepted_post_fork_suffix_graft;
                else ++accepted_dflash;
            }
        }
        if (keep > 0) {
            const int term_u = vr.winning_slots[static_cast<size_t>(keep - 1)];
            if (term_u >= 0 && term_u < n && child_cnt[static_cast<size_t>(term_u)] > 0) {
                ++reject_depth_hist[static_cast<size_t>(std::min(acc, 16))];
                const float tp = tree.top1_prob[static_cast<size_t>(term_u)];
                if (tp > 0.0f) {
                    sum_top1_prob_rejected += static_cast<double>(tp);
                    ++cnt_top1_prob_rejected;
                }
            }
        }
    }

    int streak_percentile(double q) const noexcept {
        if (verify_rounds == 0) return 0;
        const uint64_t target = static_cast<uint64_t>(std::ceil(q * static_cast<double>(verify_rounds)));
        uint64_t cum = 0;
        for (int i = 0; i < 65; ++i) {
            cum += exact_streak_counts[static_cast<size_t>(i)];
            if (cum >= target) return i;
        }
        return 64;
    }

    std::string format_json(double tok_s, double ttft_ms) const {
        const double vr = (verify_rounds > 0) ? static_cast<double>(verify_rounds) : 1.0;
        const double mean_acc = (verify_rounds > 0) ? static_cast<double>(draft_tokens_accepted) / vr : 0.0;
        const double acc_rate = (draft_tokens_proposed > 0)
                                    ? static_cast<double>(draft_tokens_accepted) / static_cast<double>(draft_tokens_proposed)
                                    : 0.0;
        const double mean_lin = (linear_rounds > 0) ? static_cast<double>(linear_accepted) / static_cast<double>(linear_rounds) : 0.0;
        const double mean_tree = (tree_rounds > 0) ? static_cast<double>(tree_accepted) / static_cast<double>(tree_rounds) : 0.0;
        const double mean_nodes = (verify_rounds > 0) ? static_cast<double>(sum_tree_nodes) / vr : 0.0;
        const double mean_depth = (verify_rounds > 0) ? static_cast<double>(sum_tree_depth) / vr : 0.0;
        const double mean_bf = (sum_internal_nodes > 0)
                                   ? static_cast<double>(sum_branch_children) / static_cast<double>(sum_internal_nodes)
                                   : 0.0;
        const double mean_p_acc = (cnt_top1_prob_accepted > 0)
                                      ? sum_top1_prob_accepted / static_cast<double>(cnt_top1_prob_accepted)
                                      : 0.0;
        const double mean_p_rej = (cnt_top1_prob_rejected > 0)
                                      ? sum_top1_prob_rejected / static_cast<double>(cnt_top1_prob_rejected)
                                      : 0.0;
        const double tr = (timed_rounds > 0) ? static_cast<double>(timed_rounds) : 1.0;
        const double avg_prop_ms = (timed_rounds > 0) ? (propose_s * 1000.0 / tr) : 0.0;
        const double avg_ver_ms = (timed_rounds > 0) ? (verify_s * 1000.0 / tr) : 0.0;
        const double avg_com_ms = (timed_rounds > 0) ? (commit_s * 1000.0 / tr) : 0.0;

        auto sum_range = [&](int lo, int hi) -> uint64_t {
            uint64_t s = 0;
            for (int i = lo; i <= hi && i < 65; ++i) s += exact_streak_counts[static_cast<size_t>(i)];
            return s;
        };

        char buf[2048];
        int n = std::snprintf(
            buf, sizeof(buf),
            "{\"verify_rounds\":%llu,\"draft_tokens_proposed\":%llu,\"draft_tokens_accepted\":%llu,"
            "\"mean_accepted_per_round\":%.4f,\"acceptance_rate\":%.4f,"
            "\"mean_accept_streak\":%.4f,\"p50_accept_streak\":%d,\"p90_accept_streak\":%d,\"max_accept_streak\":%u,"
            "\"streak_hist\":{\"0\":%llu,\"1\":%llu,\"2\":%llu,\"3\":%llu,\"4-5\":%llu,\"6-8\":%llu,\"9-12\":%llu,\"13-15\":%llu,\"16+\":%llu},"
            "\"linear_rounds\":%llu,\"tree_rounds\":%llu,\"cond_loop_rounds\":%llu,"
            "\"mean_accepted_linear_round\":%.4f,\"mean_accepted_tree_round\":%.4f,"
            "\"mean_tree_nodes\":%.3f,\"mean_tree_depth\":%.3f,\"mean_branching_factor\":%.4f,\"max_branching_width\":%u,"
            "\"primary_spine_accepted\":%llu,\"fork_branch_accepted\":%llu,"
            "\"fork_rescue_rounds\":%llu,\"fork_rescue_bonus_tokens\":%llu,"
            "\"accepted_dflash\":%llu,\"accepted_suffix_spine\":%llu,\"accepted_post_fork_suffix_graft\":%llu,"
            "\"mean_top1_prob_accepted\":%.4f,\"mean_top1_prob_rejected\":%.4f,"
            "\"timed_rounds\":%llu,\"avg_propose_ms\":%.3f,\"avg_verify_ms\":%.3f,\"avg_commit_ms\":%.3f,"
            "\"tok_s\":%.3f,\"ttft_ms\":%.3f,\"reject_depth_hist\":[",
            static_cast<unsigned long long>(verify_rounds),
            static_cast<unsigned long long>(draft_tokens_proposed),
            static_cast<unsigned long long>(draft_tokens_accepted),
            mean_acc, acc_rate,
            mean_acc, streak_percentile(0.50), streak_percentile(0.90), max_accept_streak,
            static_cast<unsigned long long>(exact_streak_counts[0]),
            static_cast<unsigned long long>(exact_streak_counts[1]),
            static_cast<unsigned long long>(exact_streak_counts[2]),
            static_cast<unsigned long long>(exact_streak_counts[3]),
            static_cast<unsigned long long>(sum_range(4, 5)),
            static_cast<unsigned long long>(sum_range(6, 8)),
            static_cast<unsigned long long>(sum_range(9, 12)),
            static_cast<unsigned long long>(sum_range(13, 15)),
            static_cast<unsigned long long>(sum_range(16, 64)),
            static_cast<unsigned long long>(linear_rounds),
            static_cast<unsigned long long>(tree_rounds),
            static_cast<unsigned long long>(cond_loop_rounds),
            mean_lin, mean_tree,
            mean_nodes, mean_depth, mean_bf, max_branching_width,
            static_cast<unsigned long long>(primary_spine_accepted),
            static_cast<unsigned long long>(fork_branch_accepted),
            static_cast<unsigned long long>(fork_rescue_rounds),
            static_cast<unsigned long long>(fork_rescue_bonus_tokens),
            static_cast<unsigned long long>(accepted_dflash),
            static_cast<unsigned long long>(accepted_suffix_spine),
            static_cast<unsigned long long>(accepted_post_fork_suffix_graft),
            mean_p_acc, mean_p_rej,
            static_cast<unsigned long long>(timed_rounds),
            avg_prop_ms, avg_ver_ms, avg_com_ms,
            tok_s, ttft_ms);
        std::string out(buf, (n > 0) ? static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))) : 0u);
        for (int i = 0; i < 17; ++i) {
            if (i > 0) out.push_back(',');
            out += std::to_string(reject_depth_hist[static_cast<size_t>(i)]);
        }
        out += "]}";
        return out;
    }
};

} // namespace strata::glimmer
