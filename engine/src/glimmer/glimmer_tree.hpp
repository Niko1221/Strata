#pragma once
// engine/src/glimmer/glimmer_tree.hpp
// Cleanroom DFlash-2 probability-optimal 16-node draft tree builder & greedy verifier helpers.
//
// Host-only C++17 header: zero CUDA runtime dependencies so unit tests and CPU references
// can verify invariants identically across backends.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::glimmer {

inline constexpr int kTreeMaxW = 16;
inline constexpr int kTreeMaxRows = 15;
inline constexpr int kTreeTopK = 16;

// Fixed-size POD mapping compacted output positions 0..commit_n-1 to tree node indices.
// Passed by value into compaction CUDA kernels (zero H2D latency).
struct TreeCompactIndices {
    int8_t src[kTreeMaxW] = {};
    int32_t commit_n = 1;

    constexpr bool is_identity() const noexcept {
        for (int i = 0; i < commit_n; ++i) {
            if (src[i] != i) return false;
        }
        return true;
    }
};

struct DFlashTreePlan {
    int32_t token_ids[kTreeMaxW] = {};
    int32_t parent[kTreeMaxW] = {};
    int32_t depth[kTreeMaxW] = {};
    uint16_t attn_mask[kTreeMaxW] = {};
    float node_prob[kTreeMaxW] = {};
    int32_t cand_idx[kTreeMaxW] = {};
    int count = kTreeMaxW;
};

template <typename CandT>
inline void cpu_dflash_softmax_row(
    const float* raw_scores,
    const CandT* cands,
    int row_cnt,
    int vocab,
    float inv_tau,
    float* out_probs,
    bool* out_real) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    float mx = neg_inf;
    int valid_n = 0;
    for (int c = 0; c < kTreeTopK; ++c) {
        const bool ok = (c < row_cnt) && cands[c].id >= 0 && cands[c].id < vocab &&
                        !std::isnan(cands[c].score) && !std::isnan(raw_scores[c]) &&
                        std::isfinite(raw_scores[c]);
        out_real[c] = ok;
        if (ok) {
            const float z = raw_scores[c] * inv_tau;
            if (valid_n == 0 || z > mx) mx = z;
            ++valid_n;
        }
    }
    if (valid_n == 0) {
        for (int c = 0; c < kTreeTopK; ++c) out_probs[c] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int c = 0; c < kTreeTopK; ++c) {
        if (out_real[c]) {
            const float e = std::exp(raw_scores[c] * inv_tau - mx);
            out_probs[c] = e;
            sum += e;
        } else {
            out_probs[c] = 0.0f;
        }
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = 0; c < kTreeTopK; ++c) {
        out_probs[c] *= inv_s;
    }
}

// CPU reference for Expected-Acceptance Bellman DP (or log-prob Viterbi) over 15x16 lattice.
// scores0[16] holds row 0 scores given anchor_id.
// scores_pair[14][16][16] holds row r (1..14) scores for (pred=p, succ=c).
template <typename CandT>
inline void cpu_dflash_bellman_from_scores(
    const CandT* cand,        // [15 * 16]
    const uint8_t* cand_cnt,  // [15] or nullptr
    const float* scores0,     // [16]
    const float* scores_pair, // [14 * 16 * 16]
    int32_t anchor_id,
    int vocab,
    float tau,
    bool viterbi_log,
    int32_t* out_ids,         // [16]
    float* out_cand_q,        // [15 * 16] or nullptr
    float* out_surv) noexcept // [16] or nullptr
{
    const float inv_tau = 1.0f / std::max(0.1f, std::min(10.0f, tau));
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;

    bool real[kTreeMaxRows][kTreeTopK] = {};
    float p0[kTreeTopK] = {};
    float prob[kTreeMaxRows - 1][kTreeTopK][kTreeTopK] = {};

    const int cnt0 = cand_cnt ? static_cast<int>(cand_cnt[0]) : kTreeTopK;
    cpu_dflash_softmax_row(scores0, cand, cnt0, vocab, inv_tau, p0, real[0]);

    for (int r = 1; r < kTreeMaxRows; ++r) {
        const int cnt_r = cand_cnt ? static_cast<int>(cand_cnt[r]) : kTreeTopK;
        for (int p = 0; p < kTreeTopK; ++p) {
            const float* row_sc = scores_pair + ((r - 1) * kTreeTopK + p) * kTreeTopK;
            bool dummy_real[kTreeTopK] = {};
            cpu_dflash_softmax_row(row_sc, cand + r * kTreeTopK, cnt_r, vocab, inv_tau,
                                   prob[r - 1][p], dummy_real);
        }
        for (int c = 0; c < kTreeTopK; ++c) {
            real[r][c] = (c < cnt_r) && cand[r * kTreeTopK + c].id >= 0 &&
                         cand[r * kTreeTopK + c].id < vocab &&
                         !std::isnan(cand[r * kTreeTopK + c].score);
        }
    }

    float V_cur[kTreeTopK] = {};
    float V_nxt[kTreeTopK] = {};
    int arg_c[kTreeMaxRows][kTreeTopK] = {};
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int r = kTreeMaxRows - 1; r >= 1; --r) {
        for (int p = 0; p < kTreeTopK; ++p) {
            bool has_win = false;
            float best_v = neg_inf;
            int best_c = -1;
            int32_t best_id = 0;
            for (int c = 0; c < kTreeTopK; ++c) {
                if (!real[r][c]) continue;
                const float pr = prob[r - 1][p][c];
                const float val = viterbi_log
                    ? (std::log(std::max(pr, 1e-30f)) + V_cur[c])
                    : (pr * (1.0f + V_cur[c]));
                const int32_t cid = cand[r * kTreeTopK + c].id;
                if (!has_win || val > best_v || (val == best_v && cid < best_id)) {
                    has_win = true;
                    best_v = val;
                    best_c = c;
                    best_id = cid;
                }
            }
            if (!has_win) {
                V_nxt[p] = 0.0f;
                arg_c[r][p] = -1;
            } else {
                V_nxt[p] = best_v;
                arg_c[r][p] = best_c;
            }
        }
        for (int p = 0; p < kTreeTopK; ++p) V_cur[p] = V_nxt[p];
    }

    // Row 0
    bool has_w0 = false;
    float best_v0 = neg_inf;
    int c0 = -1;
    int32_t best_id0 = 0;
    for (int c = 0; c < kTreeTopK; ++c) {
        if (!real[0][c]) continue;
        const float pr = p0[c];
        const float val = viterbi_log
            ? (std::log(std::max(pr, 1e-30f)) + V_cur[c])
            : (pr * (1.0f + V_cur[c]));
        const int32_t cid = cand[c].id;
        if (!has_w0 || val > best_v0 || (val == best_v0 && cid < best_id0)) {
            has_w0 = true;
            best_v0 = val;
            c0 = c;
            best_id0 = cid;
        }
    }

    out_ids[0] = safe_anchor;
    if (out_surv) out_surv[0] = 1.0f;
    int prev_c = c0;
    float cum_p = 1.0f;
    for (int r = 0; r < kTreeMaxRows; ++r) {
        const int chosen_c = (r == 0) ? c0 : ((prev_c >= 0) ? arg_c[r][prev_c] : -1);
        const bool ok = (chosen_c >= 0 && real[r][chosen_c]);
        const int32_t tok = ok ? cand[r * kTreeTopK + chosen_c].id : 0;
        out_ids[r + 1] = (tok >= 0 && tok < vocab) ? tok : 0;
        if (out_cand_q) {
            for (int c = 0; c < kTreeTopK; ++c) {
                out_cand_q[r * kTreeTopK + c] = (ok && c == chosen_c) ? 1.0f : 0.0f;
            }
        }
        if (ok) {
            const float step_p = (r == 0) ? p0[chosen_c] : prob[r - 1][prev_c][chosen_c];
            cum_p *= step_p;
        } else {
            cum_p = 0.0f;
        }
        if (out_surv) out_surv[r + 1] = cum_p;
        prev_c = ok ? chosen_c : -1;
    }
}

// CPU reference for probability-optimal best-first 16-node draft tree expansion.
// Guarantees every prefix 0..W-1 is the optimal W-node tree maximizing E[accepted] = sum_{v!=0} P(v).
template <typename CandT>
inline DFlashTreePlan cpu_dflash_build_tree16_from_scores(
    const CandT* cand,        // [15 * 16]
    const uint8_t* cand_cnt,  // [15] or nullptr
    const float* scores0,     // [16]
    const float* scores_pair, // [14 * 16 * 16]
    int32_t anchor_id,
    int vocab,
    float tau,
    float gamma = 1.0f,
    const float* row_alpha = nullptr,
    float tau_ramp = 0.0f,
    float logz_power = 0.0f) noexcept {
    DFlashTreePlan plan{};
    const float base_tau = std::max(0.1f, std::min(10.0f, tau));
    const float tr_clamped = std::max(0.0f, std::min(1.0f, tau_ramp));
    const float lp_clamped = std::max(0.0f, std::min(2.0f, logz_power));
    const float g_clamped = std::max(0.1f, std::min(1.0f, gamma));
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;

    auto row_alpha_scale = [&](int r) -> float {
        if (!row_alpha || lp_clamped <= 0.0f) return 1.0f;
        const float a = std::max(1e-4f, std::min(1.0f, row_alpha[r]));
        if (lp_clamped == 1.0f) return a;
        if (lp_clamped == 0.5f) return std::sqrt(a);
        return std::pow(a, lp_clamped);
    };

    bool real[kTreeMaxRows][kTreeTopK] = {};
    float p0[kTreeTopK] = {};
    float prob[kTreeMaxRows - 1][kTreeTopK][kTreeTopK] = {};

    const int cnt0 = cand_cnt ? static_cast<int>(cand_cnt[0]) : kTreeTopK;
    const float inv_tau0 = 1.0f / std::max(0.1f, std::min(10.0f, base_tau));
    const float alpha0 = row_alpha_scale(0);
    cpu_dflash_softmax_row(scores0, cand, cnt0, vocab, inv_tau0, p0, real[0]);
    for (int c = 0; c < kTreeTopK; ++c) p0[c] *= alpha0;
    for (int r = 1; r < kTreeMaxRows; ++r) {
        const int cnt_r = cand_cnt ? static_cast<int>(cand_cnt[r]) : kTreeTopK;
        const float row_tau = std::max(0.1f, std::min(10.0f, base_tau + tr_clamped * static_cast<float>(r)));
        const float inv_taur = 1.0f / row_tau;
        const float alphar = row_alpha_scale(r);
        for (int p = 0; p < kTreeTopK; ++p) {
            const float* row_sc = scores_pair + ((r - 1) * kTreeTopK + p) * kTreeTopK;
            bool dummy_real[kTreeTopK] = {};
            cpu_dflash_softmax_row(row_sc, cand + r * kTreeTopK, cnt_r, vocab, inv_taur,
                                   prob[r - 1][p], dummy_real);
            for (int c = 0; c < kTreeTopK; ++c) prob[r - 1][p][c] *= alphar;
        }
        for (int c = 0; c < kTreeTopK; ++c) {
            real[r][c] = (c < cnt_r) && cand[r * kTreeTopK + c].id >= 0 &&
                         cand[r * kTreeTopK + c].id < vocab &&
                         !std::isnan(cand[r * kTreeTopK + c].score);
        }
    }

    uint16_t expanded[kTreeMaxW] = {};
    plan.token_ids[0] = safe_anchor;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.attn_mask[0] = 1u;
    plan.node_prob[0] = 1.0f;
    plan.cand_idx[0] = -1;
    plan.count = 1;

    for (int step = 1; step < kTreeMaxW; ++step) {
        bool found = false;
        float best_score = -1.0f;
        int best_u = 0;
        int best_c = 0;
        int32_t best_id = 0;

        for (int u = 0; u < step; ++u) {
            const int d = plan.depth[u];
            if (d >= kTreeMaxRows) continue;
            const float np = plan.node_prob[u];
            const int pc = plan.cand_idx[u];
            for (int c = 0; c < kTreeTopK; ++c) {
                if (((expanded[u] >> c) & 1u) != 0u) continue;
                if (!real[d][c]) continue;
                const float trans = ((d == 0) ? p0[c] : prob[d - 1][pc][c]) * g_clamped;
                const float sc = np * trans;
                const int32_t cid = cand[d * kTreeTopK + c].id;
                // Deterministic tie-break: higher score, then shallower parent index, then lowest token ID.
                if (!found || sc > best_score ||
                    (sc == best_score && (u < best_u || (u == best_u && cid < best_id)))) {
                    found = true;
                    best_score = sc;
                    best_u = u;
                    best_c = c;
                    best_id = cid;
                }
            }
        }
        if (!found) break;

        const int d = plan.depth[best_u];
        plan.token_ids[step] = (best_id >= 0 && best_id < vocab) ? best_id : 0;
        plan.parent[step] = best_u;
        plan.depth[step] = d + 1;
        plan.attn_mask[step] = static_cast<uint16_t>(plan.attn_mask[best_u] | (uint16_t(1u) << step));
        plan.node_prob[step] = best_score;
        plan.cand_idx[step] = best_c;
        expanded[best_u] = static_cast<uint16_t>(expanded[best_u] | (uint16_t(1u) << best_c));
        expanded[step] = 0u;
        plan.count = step + 1;
    }

    // Pad unused slots with parent=-2 so they can NEVER falsely match in verify_tree_greedy.
    for (int s = plan.count; s < kTreeMaxW; ++s) {
        plan.token_ids[s] = 0;
        plan.parent[s] = -2;
        plan.depth[s] = 1;
        plan.attn_mask[s] = static_cast<uint16_t>(1u | (uint16_t(1u) << s));
        plan.node_prob[s] = 0.0f;
        plan.cand_idx[s] = -1;
    }
    return plan;
}

// Greedy exact tree verification: walks from node 0 following target's argmax token among children.
// Returns accepted draft token count (excluding root and final bonus token).
inline int verify_tree_greedy(
    const int32_t* tree_toks,
    const int32_t* tree_parent,
    const int32_t* target_argmax,
    int W,
    int32_t* out_verified_tokens, // [commit_n] where commit_n = accepted + 1
    TreeCompactIndices& out_idx) noexcept {
    int cur = 0;
    int accepted = 0;
    out_idx.src[0] = 0;
    out_verified_tokens[0] = target_argmax[0];
    while (true) {
        const int32_t want = target_argmax[cur];
        int match = -1;
        for (int v = cur + 1; v < W; ++v) {
            if (tree_parent[v] == cur && tree_toks[v] == want) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        ++accepted;
        out_idx.src[accepted] = static_cast<int8_t>(match);
        out_verified_tokens[accepted] = target_argmax[match];
        cur = match;
    }
    out_idx.commit_n = accepted + 1;
    return accepted;
}

} // namespace strata::glimmer
