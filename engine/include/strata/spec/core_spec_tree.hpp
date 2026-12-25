// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/spec/core_spec_tree.hpp - Opt-in lossless expected-gain hybrid
// linear+tree speculative decoding for Strata's core engine (`-DSTRATA_GEOMETRY=q4_lite`).
//
// Architecture ("Universal Hybrid Spine + Sparse Forks"):
//   1. Confidence-shaped expected-gain allocation (`max sum reach(u)`):
//      - When MTP / suffix confidence is locked (copy-edits, boilerplate), reach stays
//        concentrated on the primary spine so all verify slots extend depth linearly
//        (and `is_linear_prefix(T)` routes through the zero-overhead native linear path).
//      - When a step is uncertain, runner-up MTP forks naturally outrank deeper low-reach
//        spine leaves, shifting only the needed slots into targeted top-2/top-3 forks.
//   2. Multi-token suffix / n-gram chain grafting off BOTH spine AND forked runner-up nodes:
//      - Probes `SuffixDrafter::propose_after` on root, high-reach spine prefixes, and
//        high-reach forked runner-up branches so a single verify pass predicts long
//        continuations even after a branch or mid-copy edit!
//   3. 100% mathematically lossless verification:
//      - Greedy (`temp == 0`): 0-ULP bit-identical to `T = 1`.
//      - Sampled (`temp > 0`) & penalties (`hist_n > 0`): exact ancestor-path penalty rows
//        (`tree_penalty_rows`) + depth-keyed GPU `sample_tokens_tree` (exact multi-child
//        target sampling or exact Leviathan rejection sampling with deterministic fallback
//        and suffix-echo siblings).
//
// Pure C++17 (no CUDA/HIP/Metal/SYCL headers): shared between CPU tests, Verifier,
// MtpDrafter, and generate.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/spec/ubtree.hpp"

namespace strata::spec {

/// Opt-in configuration for core tree speculative decoding (`--spec-tree` / `STRATA_SPEC_TREE`).
/// Default OFF (`mode == 0`) so stock linear speculative decoding is 100% unchanged.
struct CoreSpecTreeConfig {
    static constexpr int kMinTreeNodes = 2;
    static constexpr int kMaxTreeNodes = 16;
    static constexpr int kAutoDefaultNodes = 8;

    int mode = 0;         ///< 0 = off, 1 = auto adaptive width, 2..16 = explicit max tree width
    bool adaptive = true; ///< adaptive linear-vs-tree selector (prevents copy-edit regressions)

    bool enabled() const noexcept { return mode > 0; }

    /// Resolve effective maximum tree width bounded by compile-time verify window cap `window_max_t`.
    int effective_max_nodes(int window_max_t) const noexcept {
        if (mode <= 0) return 0;
        const int hw_cap = std::clamp(window_max_t, kMinTreeNodes, kMaxTreeNodes);
        if (mode == 1) return std::min(kAutoDefaultNodes, hw_cap);
        return std::clamp(mode, kMinTreeNodes, hw_cap);
    }

    static int parse_value(const char* s) noexcept {
        if (s == nullptr || s[0] == '\0') return 0;
        if (std::strcmp(s, "off") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "on") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "auto") == 0) return 1;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end != '\0' || v <= 0) return 0;
        if (v == 1) return 1;
        return (int) std::clamp<long>(v, kMinTreeNodes, kMaxTreeNodes);
    }

    /// Resolve CLI flag (if >= 0) over `STRATA_SPEC_TREE` env, plus `STRATA_SPEC_TREE_ADAPT`.
    static CoreSpecTreeConfig resolve(int cli_value, const char* env_tree, const char* env_adapt = nullptr) noexcept {
        CoreSpecTreeConfig cfg{};
        if (cli_value >= 0) {
            cfg.mode = (cli_value == 0) ? 0
                     : (cli_value == 1) ? 1
                                        : std::clamp(cli_value, kMinTreeNodes, kMaxTreeNodes);
        } else {
            cfg.mode = parse_value(env_tree);
        }
        if (env_adapt != nullptr && env_adapt[0] != '\0') {
            cfg.adaptive = (std::strcmp(env_adapt, "0") != 0 && std::strcmp(env_adapt, "false") != 0);
        }
        return cfg;
    }
};

/// Node provenance inside a hybrid spine+tree verify plan (for zero-overhead `STRATA_SPEC_STATS=1`).
enum class CoreTreeNodeOrigin : uint8_t {
    Root = 0,
    MtpPrimarySpine = 1,
    MtpForkBranch = 2,
    SuffixSpine = 3,
    PostForkSuffixGraft = 4,
};

/// Per-node stochastic verification & attribution metadata for `sample_tokens_tree` (`temp > 0`)
/// and lightweight `STRATA_SPEC_STATS=1` telemetry.
struct CoreTreeStochMeta {
    static constexpr int kMaxT = TreePlan16::kMaxT;
    int T = 1;
    int32_t depth[kMaxT] = {};      ///< depth[u] for depth-keyed Philox counter (pos0 + depth[u])
    int32_t drawn_tok[kMaxT] = {};  ///< stochastic draw child token at node u, or -1 for plain exact draw
    int32_t q_row_idx[kMaxT] = {};  ///< index into spec_q buffer for node u, or -1 if none
    uint8_t origin[kMaxT] = {};     ///< CoreTreeNodeOrigin for node u
    uint8_t on_primary_spine[kMaxT] = {}; ///< 1 iff node u and all its ancestors lie on primary spine (zero forks)

    void reset(int n_nodes) noexcept {
        T = std::clamp(n_nodes, 1, kMaxT);
        for (int i = 0; i < kMaxT; ++i) {
            depth[i] = 0;
            drawn_tok[i] = -1;
            q_row_idx[i] = -1;
            origin[i] = (uint8_t) CoreTreeNodeOrigin::Root;
            on_primary_spine[i] = (i == 0) ? 1u : 0u;
        }
    }
};

/// Optional root suffix-echo proposal to graft onto the MTP tree.
struct CoreTreeSuffixInput {
    const int32_t* toks = nullptr;
    int len = 0;
    int match_len = 0;
    bool from_sfx = false;
};

namespace detail {

struct TreePoolNode {
    int32_t tok = 0;
    int src_par = -1;
    int depth = 0;
    float reach = 0.0f;
    int q_step = -1;     ///< >= 0 iff this node is the stochastic primary draw from MTP step `q_step`
    bool is_fork = false; ///< true iff this node is a runner-up fork (not primary chain)
    uint8_t origin = (uint8_t) CoreTreeNodeOrigin::Root;
    uint8_t on_primary_spine = 1u;
};

inline float sanitize_prob(float p) noexcept {
    return (std::isfinite(p) && p > 0.0f) ? std::min(p, 1.0f) : 0.0f;
}

inline int pool_find_child(const TreePoolNode* pool, int n_pool, int par, int32_t tk) noexcept {
    for (int i = 1; i < n_pool; ++i) {
        if (pool[i].src_par == par && pool[i].tok == tk) return i;
    }
    return -1;
}

inline void pool_graft_chain(TreePoolNode* pool, int& n_pool, int pool_max,
                             int base_node, const int32_t* toks, int len,
                             float p0, float pstep, float min_reach, int max_depth,
                             uint8_t graft_origin, bool spine_continuation) noexcept {
    if (base_node < 0 || base_node >= n_pool || toks == nullptr || len <= 0) return;
    int par = base_node;
    float sr = pool[base_node].reach;
    bool cur_primary = (pool[base_node].on_primary_spine != 0) && spine_continuation;
    for (int i = 0; i < len; ++i) {
        if (pool[par].depth >= max_depth) break;
        const int32_t tk = toks[i];
        if (tk < 0) break;
        sr = std::clamp(sr * (i == 0 ? p0 : pstep), 0.0f, 0.995f);
        if (sr < min_reach) break;
        int idx = pool_find_child(pool, n_pool, par, tk);
        if (idx >= 0) {
            // Bayesian agreement boost when MTP and suffix echo predict the exact same token.
            pool[idx].reach = std::min(0.995f, std::max(pool[idx].reach, sr) + 0.12f * std::min(pool[idx].reach, sr));
            par = idx;
            sr = pool[idx].reach;
            cur_primary = (pool[idx].on_primary_spine != 0);
        } else if (n_pool < pool_max) {
            // Check whether `par` already has a primary-spine child; if so, this suffix branch forks off it.
            bool par_has_primary = false;
            if (cur_primary) {
                for (int c = 1; c < n_pool; ++c) {
                    if (pool[c].src_par == par && pool[c].on_primary_spine != 0) { par_has_primary = true; break; }
                }
            }
            const bool is_prim = cur_primary && !par_has_primary;
            const uint8_t orig = (pool[par].on_primary_spine == 0)
                                     ? (uint8_t) CoreTreeNodeOrigin::PostForkSuffixGraft
                                     : graft_origin;
            idx = n_pool++;
            pool[idx] = TreePoolNode{tk, par, pool[par].depth + 1, sr, -1, !is_prim, orig, (uint8_t) (is_prim ? 1u : 0u)};
            par = idx;
            cur_primary = is_prim;
        } else {
            break;
        }
    }
}

}  // namespace detail

/// Build a topologically ordered, expected-gain (`max sum reach(u)`) hybrid spine + sparse-fork
/// `TreePlan16`, optionally probing multi-token suffix continuations off BOTH spine prefixes AND
/// high-reach forked runner-up nodes via `propose_after_fn`.
///
/// `propose_after_fn` signature:
///   `int(const int32_t* prefix, int prefix_len, int max_k, int32_t* out_toks, int& out_match_len)`
/// Returns number of continuation tokens written to `out_toks` (0 if no match).
///
/// Guarantees:
/// - `out.T in [1, max_nodes]` (with `max_nodes <= 16`).
/// - `out.parent[0] == -1`, `0 <= out.parent[u] < u` for all `u >= 1`.
/// - `out.depth[0] == 0`, `out.depth[u] == out.depth[out.parent[u]] + 1`.
/// - `out.anc_mask[0] == 0`, `out.anc_mask[u] == out.anc_mask[out.parent[u]] | (1u << out.parent[u])`.
/// - Distinct token IDs among all children of any parent `u`.
/// - When `drawn_primary != nullptr` (`STRATA_SPEC_PROB=1`), `meta` records `(drawn_tok[u], q_row_idx[u])`
///   for each primary-chain parent `u` whose stochastic draw child was planted, while all other children
///   remain deterministic fallback / suffix siblings.
template <typename ProposeAfterFn>
inline void build_core_mtp_spec_tree_with_graft(int32_t anchor_tok,
                                                int n_steps,
                                                const int32_t* top4_tok,
                                                const float* top4_prob,
                                                int max_nodes,
                                                bool sampled_mode,
                                                const CoreTreeSuffixInput* sfx_in,
                                                const int32_t* drawn_primary,
                                                ProposeAfterFn&& propose_after_fn,
                                                TreePlan16& out,
                                                CoreTreeStochMeta* meta = nullptr) {
    out = {};
    const int cap = std::clamp(max_nodes, 1, CoreSpecTreeConfig::kMaxTreeNodes);
    out.T = 1;
    out.tok[0] = anchor_tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    if (meta != nullptr) meta->reset(1);
    if (cap <= 1) return;

    constexpr int kPoolMax = 128;
    detail::TreePoolNode pool[kPoolMax];
    int n_pool = 0;
    pool[n_pool++] = detail::TreePoolNode{anchor_tok, -1, 0, 1.0f, -1, false,
                                          (uint8_t) CoreTreeNodeOrigin::Root, 1u};

    // Confidence-shaped fork threshold: in stochastic sampling, top-2..4 forks hit at their
    // softmax probabilities; in greedy mode, only close-call top-2 runner-ups pay for the
    // tree verify step over linear fusion.
    const float fork_min_reach = sampled_mode ? 0.06f : 0.16f;
    const float greedy_fork_scale = sampled_mode ? 1.0f : 0.78f;
    const int steps_lim = std::clamp(n_steps, 0, 8);
    int cur_par = 0;
    float cur_r = 1.0f;
    for (int j = 0; j < steps_lim && cur_par >= 0; ++j) {
        if (top4_tok == nullptr || top4_prob == nullptr) break;
        int next_par = -1;
        float next_r = 0.0f;

        if (drawn_primary != nullptr && drawn_primary[j] >= 0) {
            const int32_t dtok = drawn_primary[j];
            // Use draw-independent top-1 probability for pool reach so tree shape/policy
            // never conditions on the realized stochastic draw d_j (exact Leviathan law).
            const float dp = std::max(0.15f, detail::sanitize_prob(top4_prob[j * 4 + 0]));
            const float rd = std::clamp(cur_r * dp, 0.002f, 0.995f);
            int idx = detail::pool_find_child(pool, n_pool, cur_par, dtok);
            if (idx < 0 && n_pool < kPoolMax) {
                idx = n_pool++;
                pool[idx] = detail::TreePoolNode{dtok, cur_par, pool[cur_par].depth + 1, rd, j, false,
                                                 (uint8_t) CoreTreeNodeOrigin::MtpPrimarySpine, 1u};
            } else if (idx >= 0) {
                pool[idx].reach = std::max(pool[idx].reach, rd);
                pool[idx].q_step = j;
                pool[idx].is_fork = false;
                pool[idx].origin = (uint8_t) CoreTreeNodeOrigin::MtpPrimarySpine;
                pool[idx].on_primary_spine = 1u;
            }
            next_par = idx;
            next_r = rd;
        }

        // Sampled mode proposes up to top-4 at depth 0..3; greedy mode focuses on top-2
        // close-call runner-ups to avoid spending verify slots on low-hit greedy 3rd/4th ranks.
        const int max_k = sampled_mode ? ((j < 4) ? 4 : 2) : 2;
        for (int k = 0; k < max_k; ++k) {
            const int32_t tk = top4_tok[j * 4 + k];
            const float pk = detail::sanitize_prob(top4_prob[j * 4 + k]);
            if (tk < 0 || pk <= 1e-5f) continue;
            const bool is_primary = (drawn_primary == nullptr && k == 0);
            const float rk_raw = std::clamp(cur_r * pk, 0.0f, 0.995f);
            if (!is_primary && rk_raw < fork_min_reach) continue;
            const float rk = is_primary ? rk_raw : (rk_raw * greedy_fork_scale);
            int idx = detail::pool_find_child(pool, n_pool, cur_par, tk);
            if (idx >= 0) {
                if (rk > pool[idx].reach) pool[idx].reach = rk;
                if (is_primary) {
                    next_par = idx;
                    next_r = pool[idx].reach;
                }
            } else if (n_pool < kPoolMax) {
                idx = n_pool++;
                pool[idx] = detail::TreePoolNode{
                    tk, cur_par, pool[cur_par].depth + 1, rk, -1, !is_primary,
                    (uint8_t) (is_primary ? CoreTreeNodeOrigin::MtpPrimarySpine : CoreTreeNodeOrigin::MtpForkBranch),
                    (uint8_t) (is_primary ? 1u : 0u)};
                if (is_primary) {
                    next_par = idx;
                    next_r = rk;
                }
            }
        }
        cur_par = next_par;
        cur_r = next_r;
    }

    // 1) Root suffix-echo grafting (deduplicates any shared prefix with MTP).
    if (sfx_in != nullptr && sfx_in->toks != nullptr && sfx_in->len >= 1 && sfx_in->match_len >= 2) {
        const float p0 = sfx_in->from_sfx ? 0.88f
                       : (sfx_in->match_len >= 6 ? 0.78f
                        : (sfx_in->match_len >= 4 ? 0.54f : 0.30f));
        const float pstep = (sfx_in->match_len >= 6) ? 0.90f
                          : (sfx_in->match_len >= 4 ? 0.80f : 0.68f);
        const int sfx_lim = std::min(sfx_in->len, cap - 1);
        detail::pool_graft_chain(pool, n_pool, kPoolMax, 0, sfx_in->toks, sfx_lim,
                                 p0, pstep, fork_min_reach, cap - 1,
                                 (uint8_t) CoreTreeNodeOrigin::SuffixSpine, true);
    }

    // 2) Creative multi-token suffix grafting off BOTH high-reach spine prefixes AND forked runner-up nodes!
    //    If MTP's runner-up or spine tip enters a known prompt/code/file span, graft its multi-token
    //    continuation so one target verify pass predicts deep along whichever branch wins.
    {
        const int base_n_pool = n_pool;
        int probe_nodes[10];
        int n_probes = 0;
        // Collect top-10 highest-reach candidate anchor nodes (depth 1..8, reach >= 0.08).
        for (int i = 1; i < base_n_pool; ++i) {
            if (pool[i].depth < 1 || pool[i].depth > 8) continue;
            const float min_r = pool[i].is_fork ? 0.08f : 0.14f;
            if (pool[i].reach < min_r) continue;
            if (n_probes < 10) {
                probe_nodes[n_probes++] = i;
            } else {
                int worst = 0;
                for (int w = 1; w < n_probes; ++w) {
                    if (pool[probe_nodes[w]].reach < pool[probe_nodes[worst]].reach) worst = w;
                }
                if (pool[i].reach > pool[probe_nodes[worst]].reach) probe_nodes[worst] = i;
            }
        }
        // Sort probes by reach descending (tiny insertion sort avoids GCC 14 -Warray-bounds on std::sort for N <= 10).
        for (int i = 1; i < n_probes; ++i) {
            const int key = probe_nodes[i];
            int j = i - 1;
            while (j >= 0 && pool[probe_nodes[j]].reach < pool[key].reach) {
                probe_nodes[j + 1] = probe_nodes[j];
                --j;
            }
            probe_nodes[j + 1] = key;
        }

        int32_t prefix[16];
        int32_t cont[16];
        int grafted = 0;
        for (int pi = 0; pi < n_probes && grafted < 4; ++pi) {
            const int node = probe_nodes[pi];
            int plen = 0;
            for (int cur = node; cur > 0 && plen < 16; cur = pool[cur].src_par) {
                prefix[plen++] = pool[cur].tok;
            }
            for (int i = 0; i < plen / 2; ++i) std::swap(prefix[i], prefix[plen - 1 - i]);
            if (plen <= 0) continue;

            int match_len = 0;
            const int max_k = std::min(cap - 1 - pool[node].depth, 10);
            if (max_k < 1) continue;
            const int got = propose_after_fn(prefix, plen, max_k, cont, match_len);
            if (got >= 1 && match_len >= 4) {
                const float p0 = (match_len >= 6) ? 0.82f : 0.56f;
                const float pstep = (match_len >= 6) ? 0.86f : 0.72f;
                const uint8_t gorig = (pool[node].on_primary_spine == 0)
                                          ? (uint8_t) CoreTreeNodeOrigin::PostForkSuffixGraft
                                          : (uint8_t) CoreTreeNodeOrigin::SuffixSpine;
                detail::pool_graft_chain(pool, n_pool, kPoolMax, node, cont, got,
                                         p0, pstep, fork_min_reach, cap - 1,
                                         gorig, pool[node].on_primary_spine != 0);
                ++grafted;
            }
        }
    }

    // 3) Best-first expected-gain topological extraction into `out` (`max sum reach(u)`).
    //    Every prefix {0..t-1} is a valid rooted subtree with `parent[u] < u`.
    //    When `drawn_primary != nullptr` (STRATA_SPEC_PROB=1), pin `drawn_primary[0]` unconditionally
    //    at index 1 so root Leviathan verification is never pruned or conditioned on the realized draw.
    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    map_out[0] = 0;
    int cnt = 1;
    if (drawn_primary != nullptr && drawn_primary[0] >= 0 && cnt < cap) {
        for (int i = 1; i < n_pool; ++i) {
            if (pool[i].src_par == 0 && pool[i].q_step == 0) {
                out.tok[cnt] = pool[i].tok;
                out.parent[cnt] = 0;
                out.depth[cnt] = 1;
                out.anc_mask[cnt] = 1u;
                out.reach[cnt] = pool[i].reach;
                map_out[i] = cnt;
                ++cnt;
                break;
            }
        }
    }
    while (cnt < cap) {
        int best = -1;
        float best_r = -1.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            const int sp = pool[i].src_par;
            if (sp < 0 || map_out[sp] < 0) continue;
            // Favor stochastic primary draw chain continuity AND spine-depth dominance
            // (so runner-up forks never evict high-reach spine tokens that linear would accept).
            const float spine_bonus = (pool[i].on_primary_spine != 0 && pool[i].reach >= 0.10f) ? 0.05f : 0.0f;
            const float score = pool[i].reach + spine_bonus + (pool[i].q_step >= 0 ? 1e-3f : 0.0f);
            if (best < 0 || score > best_r ||
                (score == best_r && pool[i].depth < pool[best].depth)) {
                best = i;
                best_r = score;
            }
        }
        if (best < 0 || pool[best].reach <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = pool[best].reach;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;

    if (meta != nullptr) {
        meta->reset(cnt);
        for (int u = 0; u < cnt; ++u) meta->depth[u] = out.depth[u];
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] > 0) {
                const int u_out = map_out[i];
                meta->origin[u_out] = pool[i].origin;
                meta->on_primary_spine[u_out] = pool[i].on_primary_spine;
            }
            // Record (drawn_tok, q_row_idx) for EVERY primary-chain parent in `out` unconditionally
            // (even if its drawn child was pruned), so the verification law at `u_par` never depends
            // on whether the realized draw survived pruning.
            if (pool[i].q_step >= 0) {
                const int sp = pool[i].src_par;
                const int u_par = (sp >= 0 && sp < n_pool) ? map_out[sp] : -1;
                if (u_par >= 0 && u_par < cnt && meta->drawn_tok[u_par] < 0) {
                    meta->drawn_tok[u_par] = pool[i].tok;
                    meta->q_row_idx[u_par] = pool[i].q_step;
                }
            }
        }
    }
}

/// Convenience overload without per-node `propose_after` grafting.
inline void build_core_mtp_spec_tree(int32_t anchor_tok,
                                     int n_steps,
                                     const int32_t* top4_tok,
                                     const float* top4_prob,
                                     int max_nodes,
                                     bool sampled_mode,
                                     const CoreTreeSuffixInput* sfx_in,
                                     const int32_t* drawn_primary,
                                     TreePlan16& out,
                                     CoreTreeStochMeta* meta = nullptr) {
    auto no_graft = [](const int32_t*, int, int, int32_t*, int& ml) -> int {
        ml = 0;
        return 0;
    };
    build_core_mtp_spec_tree_with_graft(anchor_tok, n_steps, top4_tok, top4_prob, max_nodes,
                                        sampled_mode, sfx_in, drawn_primary, no_graft, out, meta);
}

/// Exact ancestor-path penalty history rows for a rooted token tree (pure C++17).
///
/// Row `u in [0, T)` receives the last `hist_n` tokens of `consumed[0..n_consumed) + path(root -> u)`
/// (strictly excluding sibling branch tokens), left-padded with `-1` when fewer than `hist_n` tokens
/// exist. Mirrors `strata::kernels::penalty_rows` exactly on linear chains (`parent[u] == u - 1`).
inline void tree_penalty_rows(const int32_t* consumed, int64_t n_consumed,
                              const TreePlan16& tree, int T, int hist_n,
                              int32_t* out) {
    if (hist_n <= 0 || T <= 0 || out == nullptr) return;
    const int n = std::clamp(T, 1, tree.T);
    const int64_t c_len = (consumed != nullptr && n_consumed > 0) ? n_consumed : 0;

    int32_t path_toks[TreePlan16::kMaxT];
    for (int u = 0; u < n; ++u) {
        int plen = 0;
        for (int cur = u; cur >= 0 && plen < TreePlan16::kMaxT; cur = tree.parent[cur]) {
            path_toks[plen++] = tree.tok[cur];
        }
        for (int i = 0; i < plen / 2; ++i) std::swap(path_toks[i], path_toks[plen - 1 - i]);

        int32_t* dst = out + (size_t) u * (size_t) hist_n;
        const int64_t total = c_len + (int64_t) plen;
        const int64_t take = std::min<int64_t>((int64_t) hist_n, total);
        const int pad = hist_n - (int) take;
        for (int i = 0; i < pad; ++i) dst[i] = -1;
        const int64_t start = total - take;
        for (int64_t k = 0; k < take; ++k) {
            const int64_t idx = start + k;
            dst[pad + (int) k] = (idx < c_len) ? consumed[idx] : path_toks[(int) (idx - c_len)];
        }
    }
}

/// Unified lossless tree walk over verified target tokens `ver_out[0..active_T-1]`.
/// Works identically for greedy (`temp == 0`), exact multi-child sampled (`temp > 0`), and
/// Leviathan stochastic rejection sampled (`temp > 0` + `spec_q`) verification.
/// Returns `a` (number of accepted draft tokens; total emitted tokens = `a + 1`).
inline int walk_core_spec_tree(const TreePlan16& plan, int active_T, const int32_t* ver_out,
                               int32_t* path_out, int32_t* emitted_out) {
    return walk_tree16_greedy(plan, active_T, ver_out, path_out, emitted_out);
}

/// Adaptive expected-gain linear-vs-tree selector (`CoreSpecTreePolicy`).
///
/// Chooses between:
///   - Native linear verify (`ver.run` / `ver.commit`, zero tree overhead) when the optimal
///     expected-gain prefix is strictly linear (e.g., locked copy-edits / high-confidence code), OR
///   - Branched tree verify (`ver.run_tree16` / `ver.commit_tree16`) when targeted forks and/or
///     post-fork suffix chains raise expected committed tokens per millisecond above linear.
struct CoreSpecTreePolicy {
    static constexpr int kMaxT = CoreSpecTreeConfig::kMaxTreeNodes;

    double ms_lin[kMaxT + 1] = {};
    double ms_tree[kMaxT + 1] = {};
    int    obs_lin[kMaxT + 1] = {};
    int    obs_tree[kMaxT + 1] = {};
    int    consec_high_lin[kMaxT + 1] = {};
    int    consec_high_tree[kMaxT + 1] = {};
    double tree_overhead_ms = 0.80; ///< online EWMA of (tree_ms(T) - est_lin(T)) on this GPU
    int    obs_tree_total = 0;
    double tree_cal = 0.92;
    double lin_cal  = 0.96;
    double hyst_margin = 0.035;  ///< require >= 3.5% projected tok/ms gain over linear to branch

    CoreSpecTreePolicy() { reset(); }

    void reset() {
        for (int t = 0; t <= kMaxT; ++t) {
            // Hardware-grounded initial round-time prior (propose + verify; online regression + EWMA
            // adapts automatically to each GPU's per-row slope and tree-kernel overhead within ~3 rounds).
            ms_lin[t]  = 8.20 + 0.75 * std::max(0, t - 1);
            ms_tree[t] = 9.00 + 0.80 * std::max(0, t - 1);
            obs_lin[t] = 0;
            obs_tree[t] = 0;
            consec_high_lin[t] = 0;
            consec_high_tree[t] = 0;
        }
        tree_overhead_ms = 0.80;
        obs_tree_total = 0;
        tree_cal = 0.92;
        lin_cal = 0.96;
    }

    static bool is_tree_graph_bucket(int t, int lim) noexcept {
        // Discrete CUDA Graph buckets cap tree-graph VRAM footprint while supporting crisp T=3
        // 2-way forks (for steep-slope GPUs / --spec 2) as well as T=4, 6, 8 (and 12, 16 if opted in).
        return t == lim || t == 3 || t == 4 || t == 6 || t == 8 || t == 12 || t == 16;
    }

    /// Online linear cost regression `base + slope * (t - 1)` anchored to observed linear widths.
    /// Automatically tracks steep-slope GPUs (e.g. ~1.5 ms/row) and flat-slope GPUs (~0.6 ms/row)
    /// so unobserved wider widths are never falsely priced below observed narrow widths.
    void fit_lin_model(double& out_base, double& out_slope) const noexcept {
        int n_obs = 0;
        double sx = 0.0, sy = 0.0;
        for (int t = 1; t <= kMaxT; ++t) {
            if (obs_lin[t] > 0) {
                const double x = (double) (t - 1);
                sx += x;
                sy += ms_lin[t];
                ++n_obs;
            }
        }
        if (n_obs == 0) {
            out_base = 8.20;
            out_slope = 0.75;
            return;
        }
        const double mx = sx / (double) n_obs;
        const double my = sy / (double) n_obs;
        if (n_obs == 1) {
            out_slope = 0.85;
            out_base = std::max(1.0, my - out_slope * mx);
            return;
        }
        double num = 0.0, den = 0.0;
        for (int t = 1; t <= kMaxT; ++t) {
            if (obs_lin[t] > 0) {
                const double dx = (double) (t - 1) - mx;
                num += dx * (ms_lin[t] - my);
                den += dx * dx;
            }
        }
        out_slope = (den > 1e-6) ? std::clamp(num / den, 0.35, 3.00) : 0.85;
        out_base = std::max(1.0, my - out_slope * mx);
    }

    double est_lin(int t) const noexcept {
        const int u = std::clamp(t, 1, kMaxT);
        double base = 8.20, slope = 0.75;
        fit_lin_model(base, slope);
        const double reg = std::max(1.0, base + slope * (double) (u - 1));
        if (obs_lin[u] >= 2) return ms_lin[u];
        if (obs_lin[u] == 1) return 0.5 * ms_lin[u] + 0.5 * reg;
        return reg;
    }

    double est_tree(int t) const noexcept {
        const int u = std::clamp(t, 1, kMaxT);
        const double lin_u = est_lin(u);
        const double pred = lin_u + tree_overhead_ms;
        if (obs_tree[u] >= 2) return std::max(ms_tree[u], lin_u + 0.15 * tree_overhead_ms);
        if (obs_tree[u] == 1) return std::max(0.5 * ms_tree[u] + 0.5 * pred, lin_u + 0.25 * tree_overhead_ms);
        return pred;
    }

    void observe_round(int T, double round_ms, int accepted, double predicted_acc, bool was_tree) {
        if (T < 1 || T > kMaxT || !(round_ms > 0.05) || round_ms > 2000.0) return;
        double* ms_arr = was_tree ? ms_tree : ms_lin;
        int* obs_arr = was_tree ? obs_tree : obs_lin;
        int* hi_arr = was_tree ? consec_high_tree : consec_high_lin;
        // Reject one-off CUDA Graph capture / OS pause spikes, with a 3-consecutive-high
        // escape hatch so genuine long-context latency regime shifts never lock out updates.
        const double ref_ms = was_tree ? est_tree(T) : est_lin(T);
        const bool is_spike = (obs_arr[T] >= 1 && round_ms > 1.75 * std::max(ms_arr[T], ref_ms));
        if (is_spike && ++hi_arr[T] < 3) {
            // Transient spike: ignore latency sample.
        } else {
            const bool regime_shift = (hi_arr[T] >= 3);
            hi_arr[T] = 0;
            const double alpha = (obs_arr[T] < 4 || regime_shift) ? 0.35 : 0.12;
            ms_arr[T] = (obs_arr[T] == 0 || regime_shift) ? round_ms : ((1.0 - alpha) * ms_arr[T] + alpha * round_ms);
            ++obs_arr[T];
            if (was_tree) {
                const double delta = std::clamp(round_ms - est_lin(T), 0.0, 4.0);
                const double oa = (obs_tree_total < 4 || regime_shift) ? 0.35 : 0.15;
                tree_overhead_ms = (obs_tree_total == 0 || regime_shift)
                                       ? delta
                                       : ((1.0 - oa) * tree_overhead_ms + oa * delta);
                ++obs_tree_total;
            }
        }
        if (T >= 2 && accepted >= 0 && predicted_acc > 0.05) {
            const double ratio = std::clamp((double) accepted / predicted_acc, 0.25, 1.35);
            if (was_tree) tree_cal = 0.88 * tree_cal + 0.12 * ratio;
            else          lin_cal  = 0.88 * lin_cal  + 0.12 * ratio;
        }
    }

    struct Choice {
        bool use_tree = false;
        bool use_linear_from_tree = false; ///< true iff the best prefix is linear AND longer/better than lin_T
        int  T_tree   = 1;
        double exp_tree_acc = 0.0;
        double exp_lin_acc  = 0.0;
    };

    /// Decide whether this round should run:
    ///   - Branched tree (`use_tree == true`, width `T_tree` snapped to graph buckets),
    ///   - Extended linear spine from tree (`use_linear_from_tree == true`, width `T_tree`, zero tree overhead), or
    ///   - Stock linear path (`use_tree == false && !use_linear_from_tree`).
    Choice decide(const TreePlan16& tree, int tree_cap,
                  const float* lin_dprob, int lin_T,
                  bool strong_copy_sfx, bool adaptive,
                  bool is_prob_req = false) const {
        Choice c{};
        const int lim = std::min({tree_cap, tree.T, kMaxT});
        if (lim < 2) return c;

        const int lt = std::clamp(lin_T, 1, kMaxT);
        double lin_acc = 0.0;
        if (lin_dprob != nullptr) {
            double surv = 1.0;
            for (int d = 0; d + 1 < lt; ++d) {
                const double p = std::clamp((double) lin_dprob[d], 0.0, 1.0);
                surv *= p;
                lin_acc += surv;
            }
        }
        c.exp_lin_acc = lin_acc * lin_cal;
        const double lin_rate = (1.0 + c.exp_lin_acc) / std::max(0.5, est_lin(lt));

        double sum_reach = 0.0;
        int best_t = 1;
        double best_rate = 0.0;
        double best_acc = 0.0;
        for (int t = 2; t <= lim; ++t) {
            const double r = std::clamp((double) tree.reach[t - 1], 0.0, 1.0);
            if (r <= 1e-4) break;
            sum_reach += r;
            const bool lin_pfx = tree.is_linear_prefix(t);
            if (!lin_pfx && !is_tree_graph_bucket(t, lim)) continue;
            const double ea = sum_reach * (lin_pfx ? lin_cal : tree_cal);
            const double denom = lin_pfx ? est_lin(t) : est_tree(t);
            const double rate = (1.0 + ea) / std::max(0.5, denom);
            if (rate > best_rate) {
                best_rate = rate;
                best_t = t;
                best_acc = ea;
            }
        }
        c.T_tree = best_t;
        c.exp_tree_acc = best_acc;

        if (best_t < 2) return c;
        if (tree.is_linear_prefix(best_t)) {
            // Pure linear spine (e.g. MTP spine + grafted suffix tail): run via zero-overhead native linear path!
            // Under STRATA_SPEC_PROB=1, keep stock linear `spec_q` path so root Leviathan law stays exact.
            // Require strong tail reach (>= 0.40) and calibrated rate margin (+3%) so linear extension
            // never overrides a cost-aware linear controller (e.g. STRATA_SPEC_COST=1) on weak guesses.
            c.use_tree = false;
            c.use_linear_from_tree = (!is_prob_req && best_t > lt &&
                                      tree.reach[best_t - 1] >= 0.40f &&
                                      best_rate > lin_rate * (1.0 + 0.03));
            return c;
        }
        if (!adaptive) {
            c.use_tree = true;
            return c;
        }
        // Pure copy-edit protection: only branch over a strong linear suffix if a diverging branch
        // adds significant expected tokens/ms (e.g. mid-copy edit + post-edit suffix graft).
        if (strong_copy_sfx && lt >= 4) {
            c.use_tree = (best_rate > lin_rate * (1.0 + 0.06));
            return c;
        }
        c.use_tree = (best_rate > lin_rate * (1.0 + hyst_margin));
        return c;
    }
};

/// Multi-slot safety invariant: solo tree speculation may run ONLY on an isolated solo `GEN`
/// window (`!batch_direct_slot`), never inside a multi-slot `BGEN` `batch_step()` window.
inline bool core_spec_tree_slot_safe(bool tree_ready, bool batch_direct_slot, bool in_batch_step) noexcept {
    return tree_ready && !batch_direct_slot && !in_batch_step;
}

/// Lightweight per-request speculative decoding telemetry (`STRATA_SPEC_STATS=1`, default OFF).
/// Zero hot-path GPU syncs or allocations: pure host integer/double counters accumulated once
/// per completed verify round and formatted once at request completion.
struct CoreSpecStats {
    static constexpr int kStreakBuckets = 9; // 0, 1, 2, 3, 4-5, 6-8, 9-12, 13-15, 16+
    static constexpr int kExactCap = 32;
    static constexpr int kRejectCap = 16;

    // 1. Draft yield & accept streak length
    int64_t verify_rounds = 0;
    int64_t draft_tokens_proposed = 0;
    int64_t draft_tokens_accepted = 0;
    int64_t max_accept_streak = 0;
    int64_t streak_hist[kStreakBuckets] = {};
    int64_t streak_exact[kExactCap + 1] = {};

    // 2. Hybrid linear-vs-tree & topology
    int64_t linear_rounds = 0;
    int64_t tree_rounds = 0;
    int64_t linear_accepted_sum = 0;
    int64_t tree_accepted_sum = 0;
    int64_t tree_nodes_sum = 0;
    int64_t tree_depth_sum = 0;
    double  branching_factor_sum = 0.0;
    int64_t max_branching_width = 0;

    // 3. Branching rescue, source attribution & confidence calibration
    int64_t primary_spine_accepted = 0;
    int64_t fork_branch_accepted = 0;
    int64_t fork_rescue_rounds = 0;
    int64_t fork_rescue_bonus_tokens = 0;
    int64_t accepted_mtp = 0;
    int64_t accepted_suffix_spine = 0;
    int64_t accepted_post_fork_suffix_graft = 0;
    int64_t reject_depth_hist[kRejectCap + 1] = {};
    double  top1_prob_acc_sum = 0.0;
    int64_t top1_prob_acc_n = 0;
    double  top1_prob_rej_sum = 0.0;
    int64_t top1_prob_rej_n = 0;

    static bool env_enabled(const char* val) noexcept {
        return val != nullptr && val[0] != '\0' && std::strcmp(val, "0") != 0 && std::strcmp(val, "false") != 0;
    }

    static int streak_bucket(int a) noexcept {
        if (a <= 0) return 0;
        if (a == 1) return 1;
        if (a == 2) return 2;
        if (a == 3) return 3;
        if (a <= 5) return 4;
        if (a <= 8) return 5;
        if (a <= 12) return 6;
        if (a <= 15) return 7;
        return 8;
    }

    void reset() noexcept { *this = CoreSpecStats{}; }

    /// Observe one completed decode verify round (zero GPU syncs).
    /// - `T`: verify window width (>= 1).
    /// - `a`: accepted draft tokens in `[0, T - 1]` (total tokens emitted this round = `a + 1`).
    /// - `was_tree`: true iff `ver.run_tree16` ran this round.
    /// - `from_sfx`: true iff a linear round ran a suffix-draft proposal.
    /// - `tree`, `meta`, `path`: non-null when `was_tree == true` (or extended linear spine from tree).
    /// - `top1_prob`: step-0 top-1 draft probability (`< 0` if unavailable).
    void observe(int T, int a, bool was_tree, bool from_sfx,
                 const TreePlan16* tree, const CoreTreeStochMeta* meta,
                 const int32_t* path, float top1_prob) noexcept {
        if (T < 1) return;
        const int acc = std::clamp(a, 0, T - 1);
        ++verify_rounds;
        draft_tokens_proposed += (int64_t) (T - 1);
        draft_tokens_accepted += (int64_t) acc;
        if (acc > max_accept_streak) max_accept_streak = acc;
        ++streak_hist[streak_bucket(acc)];
        ++streak_exact[std::min(acc, kExactCap)];
        ++reject_depth_hist[std::min(acc, kRejectCap)];

        if (top1_prob >= 0.0f && std::isfinite(top1_prob)) {
            if (acc >= 1) { top1_prob_acc_sum += (double) top1_prob; ++top1_prob_acc_n; }
            else          { top1_prob_rej_sum += (double) top1_prob; ++top1_prob_rej_n; }
        }

        if (was_tree && tree != nullptr) {
            ++tree_rounds;
            tree_accepted_sum += (int64_t) acc;
            tree_nodes_sum += (int64_t) T;
            int max_d = 0;
            int child_cnt[TreePlan16::kMaxT] = {};
            const int lim = std::min(T, tree->T);
            for (int u = 1; u < lim; ++u) {
                if (tree->depth[u] > max_d) max_d = tree->depth[u];
                const int p = tree->parent[u];
                if (p >= 0 && p < lim) ++child_cnt[p];
            }
            tree_depth_sum += (int64_t) max_d;
            int internal_n = 0, edge_sum = 0, max_w = 0;
            for (int u = 0; u < lim; ++u) {
                if (child_cnt[u] > 0) {
                    ++internal_n;
                    edge_sum += child_cnt[u];
                    if (child_cnt[u] > max_w) max_w = child_cnt[u];
                }
            }
            if (internal_n > 0) branching_factor_sum += (double) edge_sum / (double) internal_n;
            if (max_w > max_branching_width) max_branching_width = max_w;

            int round_fork_toks = 0;
            for (int k = 1; k <= acc; ++k) {
                const int u = (path != nullptr) ? path[k] : k;
                const bool on_prim = (meta != nullptr && u >= 0 && u < meta->T)
                                         ? (meta->on_primary_spine[u] != 0)
                                         : (u == k);
                if (on_prim) {
                    ++primary_spine_accepted;
                } else {
                    ++fork_branch_accepted;
                    ++round_fork_toks;
                }
                const uint8_t orig = (meta != nullptr && u >= 0 && u < meta->T)
                                         ? meta->origin[u]
                                         : (uint8_t) CoreTreeNodeOrigin::MtpPrimarySpine;
                if (orig == (uint8_t) CoreTreeNodeOrigin::SuffixSpine) {
                    ++accepted_suffix_spine;
                } else if (orig == (uint8_t) CoreTreeNodeOrigin::PostForkSuffixGraft) {
                    ++accepted_post_fork_suffix_graft;
                } else {
                    ++accepted_mtp;
                }
            }
            if (round_fork_toks > 0) {
                ++fork_rescue_rounds;
                fork_rescue_bonus_tokens += (int64_t) round_fork_toks;
            }
        } else {
            ++linear_rounds;
            linear_accepted_sum += (int64_t) acc;
            primary_spine_accepted += (int64_t) acc;
            if (from_sfx) {
                accepted_suffix_spine += (int64_t) acc;
            } else if (meta != nullptr && tree != nullptr) {
                for (int k = 1; k <= acc; ++k) {
                    const uint8_t orig = (k < meta->T) ? meta->origin[k] : (uint8_t) CoreTreeNodeOrigin::MtpPrimarySpine;
                    if (orig == (uint8_t) CoreTreeNodeOrigin::SuffixSpine) ++accepted_suffix_spine;
                    else if (orig == (uint8_t) CoreTreeNodeOrigin::PostForkSuffixGraft) ++accepted_post_fork_suffix_graft;
                    else ++accepted_mtp;
                }
            } else {
                accepted_mtp += (int64_t) acc;
            }
        }
    }

    int streak_quantile(double q) const noexcept {
        if (verify_rounds <= 0) return 0;
        const int64_t target = (int64_t) std::ceil(q * (double) verify_rounds);
        int64_t cum = 0;
        for (int s = 0; s <= kExactCap; ++s) {
            cum += streak_exact[s];
            if (cum >= target) return s;
        }
        return (int) max_accept_streak;
    }

    double mean_accepted_per_round() const noexcept {
        return verify_rounds > 0 ? (double) (verify_rounds + draft_tokens_accepted) / (double) verify_rounds : 0.0;
    }
    double acceptance_rate() const noexcept {
        return draft_tokens_proposed > 0 ? (double) draft_tokens_accepted / (double) draft_tokens_proposed : 0.0;
    }
    double mean_accept_streak() const noexcept {
        return verify_rounds > 0 ? (double) draft_tokens_accepted / (double) verify_rounds : 0.0;
    }
    double mean_accepted_linear_round() const noexcept {
        return linear_rounds > 0 ? (double) (linear_rounds + linear_accepted_sum) / (double) linear_rounds : 0.0;
    }
    double mean_accepted_tree_round() const noexcept {
        return tree_rounds > 0 ? (double) (tree_rounds + tree_accepted_sum) / (double) tree_rounds : 0.0;
    }

    /// Format as one compact JSON line (for `STRATA_SPEC_STATS=1` stderr reporting).
    int format_json(char* buf, size_t cap,
                    double avg_propose_ms, double avg_verify_ms, double avg_commit_ms,
                    double tok_s, double ttft_ms) const noexcept {
        if (buf == nullptr || cap == 0) return 0;
        const double m_nodes = tree_rounds > 0 ? (double) tree_nodes_sum / (double) tree_rounds : 0.0;
        const double m_depth = tree_rounds > 0 ? (double) tree_depth_sum / (double) tree_rounds : 0.0;
        const double m_bf = tree_rounds > 0 ? branching_factor_sum / (double) tree_rounds : 0.0;
        const double p_acc = top1_prob_acc_n > 0 ? top1_prob_acc_sum / (double) top1_prob_acc_n : 0.0;
        const double p_rej = top1_prob_rej_n > 0 ? top1_prob_rej_sum / (double) top1_prob_rej_n : 0.0;
        return std::snprintf(
            buf, cap,
            "{\"verify_rounds\":%lld,\"draft_tokens_proposed\":%lld,\"draft_tokens_accepted\":%lld,"
            "\"mean_accepted_per_round\":%.3f,\"acceptance_rate\":%.4f,\"mean_accept_streak\":%.3f,"
            "\"p50_accept_streak\":%d,\"p90_accept_streak\":%d,\"max_accept_streak\":%lld,"
            "\"streak_hist\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld],"
            "\"linear_rounds\":%lld,\"tree_rounds\":%lld,"
            "\"mean_accepted_linear_round\":%.3f,\"mean_accepted_tree_round\":%.3f,"
            "\"mean_tree_nodes\":%.2f,\"mean_tree_depth\":%.2f,\"mean_branching_factor\":%.2f,"
            "\"max_branching_width\":%lld,"
            "\"primary_spine_accepted\":%lld,\"fork_branch_accepted\":%lld,"
            "\"fork_rescue_rounds\":%lld,\"fork_rescue_bonus_tokens\":%lld,"
            "\"accepted_mtp\":%lld,\"accepted_suffix_spine\":%lld,\"accepted_post_fork_suffix_graft\":%lld,"
            "\"reject_depth_hist\":[%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld],"
            "\"mean_top1_prob_accepted\":%.4f,\"mean_top1_prob_rejected\":%.4f,"
            "\"avg_propose_ms\":%.3f,\"avg_verify_ms\":%.3f,\"avg_commit_ms\":%.3f,"
            "\"tok_s\":%.2f,\"ttft_ms\":%.2f}",
            (long long) verify_rounds, (long long) draft_tokens_proposed, (long long) draft_tokens_accepted,
            mean_accepted_per_round(), acceptance_rate(), mean_accept_streak(),
            streak_quantile(0.50), streak_quantile(0.90), (long long) max_accept_streak,
            (long long) streak_hist[0], (long long) streak_hist[1], (long long) streak_hist[2],
            (long long) streak_hist[3], (long long) streak_hist[4], (long long) streak_hist[5],
            (long long) streak_hist[6], (long long) streak_hist[7], (long long) streak_hist[8],
            (long long) linear_rounds, (long long) tree_rounds,
            mean_accepted_linear_round(), mean_accepted_tree_round(),
            m_nodes, m_depth, m_bf, (long long) max_branching_width,
            (long long) primary_spine_accepted, (long long) fork_branch_accepted,
            (long long) fork_rescue_rounds, (long long) fork_rescue_bonus_tokens,
            (long long) accepted_mtp, (long long) accepted_suffix_spine, (long long) accepted_post_fork_suffix_graft,
            (long long) reject_depth_hist[0], (long long) reject_depth_hist[1], (long long) reject_depth_hist[2],
            (long long) reject_depth_hist[3], (long long) reject_depth_hist[4], (long long) reject_depth_hist[5],
            (long long) reject_depth_hist[6], (long long) reject_depth_hist[7], (long long) reject_depth_hist[8],
            (long long) reject_depth_hist[9], (long long) reject_depth_hist[10], (long long) reject_depth_hist[11],
            (long long) reject_depth_hist[12], (long long) reject_depth_hist[13], (long long) reject_depth_hist[14],
            (long long) reject_depth_hist[15], (long long) reject_depth_hist[16],
            p_acc, p_rej, avg_propose_ms, avg_verify_ms, avg_commit_ms, tok_s, ttft_ms);
    }
};

}  // namespace strata::spec
