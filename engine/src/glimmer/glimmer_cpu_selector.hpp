#pragma once
// engine/src/glimmer/glimmer_cpu_selector.hpp
// Cleanroom C++17 deterministic Host-RAM rank-256 DFlash-2 chain selector.
//
// Reads BF16 codebook tables h_sel_pred[vocab, rank] and h_sel_succ[vocab, rank]
// directly from Host RAM (saving ~197.31 MiB VRAM at vocab=202048, rank=256).
// Uses an exact 32-lane FP32 butterfly reduction tree matching GPU
// k_dflash_selector_chain15 bit-for-bit, tie-breaking by lowest token ID and
// handling empty, out-of-range, or NaN candidate rows safely.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::glimmer {

struct CpuDraftCand {
    float score;
    int32_t id;
};
static_assert(sizeof(CpuDraftCand) == 8, "CpuDraftCand must match kernels::DraftCand (8 bytes)");

inline float cpu_bf16_to_f32(uint16_t raw) noexcept {
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Exact 32-lane FP32 butterfly dot product matching k_dflash_selector_chain15:
//   lane l accumulates k = l, l+32, l+64, ... via fmaf(pred[k]*gate[k], succ[k], lane_v[l])
//   followed by XOR-butterfly stages d = 16, 8, 4, 2, 1.
inline float cpu_dflash_bilinear_dot32(
    const uint16_t* pred_row,
    const uint16_t* succ_row,
    const float* gate_row,
    int rank) noexcept {
    if (!pred_row || !succ_row || !gate_row || rank <= 0) return 0.0f;
    float lane_v[32];
    for (int l = 0; l < 32; ++l) lane_v[l] = 0.0f;
    for (int k = 0; k < rank; ++k) {
        const float a = cpu_bf16_to_f32(pred_row[k]) * gate_row[k];
        const float b = cpu_bf16_to_f32(succ_row[k]);
        lane_v[k & 31] = std::fmaf(a, b, lane_v[k & 31]);
    }
    for (int l = 0; l < 16; ++l) lane_v[l] += lane_v[l + 16];
    for (int l = 0; l < 8;  ++l) lane_v[l] += lane_v[l + 8];
    for (int l = 0; l < 4;  ++l) lane_v[l] += lane_v[l + 4];
    for (int l = 0; l < 2;  ++l) lane_v[l] += lane_v[l + 2];
    return lane_v[0] + lane_v[1];
}

// Deterministic Host-RAM chain selector over n_steps (default 15) draft positions.
// CandT must expose `.score` (float) and `.id` (int32_t), e.g. kernels::DraftCand or CpuDraftCand.
//
// Transfer footprint for n_steps=15, topk=16, rank=256:
//   GPU->CPU: cand (1,920 B) + gate (15,360 B) + cand_cnt (15 B) = 17,295 B (~17 KiB)
//   CPU->GPU: out_ids (64 B) [+ optional out_cand_q (960 B)]
template <typename CandT>
inline void cpu_dflash_selector_chain(
    const uint16_t* h_sel_pred,        // [vocab, rank] BF16 in Host RAM
    const uint16_t* h_sel_succ,        // [vocab, rank] BF16 in Host RAM
    const CandT* cand,                 // [n_steps, 16]
    const float* gate,                 // [n_steps, rank]
    int32_t* out_ids,                  // [n_steps + 1]
    float* out_cand_q,                 // [n_steps, 16] or nullptr
    int32_t anchor_id,
    int rank,
    int vocab,
    const uint8_t* cand_cnt = nullptr, // [n_steps] or nullptr
    int n_steps = 15) noexcept {
    if (!out_ids || n_steps < 0) return;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (vocab <= 0) {
        out_ids[0] = 0;
        for (int r = 0; r < n_steps; ++r) {
            out_ids[r + 1] = 0;
            if (out_cand_q) {
                for (int c = 0; c < 16; ++c) out_cand_q[r * 16 + c] = 0.0f;
            }
        }
        return;
    }

    int32_t pred_id = anchor_id;
    if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
    out_ids[0] = pred_id;

    for (int r = 0; r < n_steps; ++r) {
        int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[r]) : 16;
        if (row_cnt < 0) row_cnt = 0;
        if (row_cnt > 16) row_cnt = 16;

        float scores[16];
        bool real_cand[16];
        const uint16_t* pred_row = (h_sel_pred && rank > 0)
            ? (h_sel_pred + static_cast<size_t>(pred_id) * static_cast<size_t>(rank))
            : nullptr;
        const float* gate_row = (gate && rank > 0)
            ? (gate + static_cast<size_t>(r) * static_cast<size_t>(rank))
            : nullptr;

        for (int c = 0; c < 16; ++c) {
            if (!cand || c >= row_cnt) {
                real_cand[c] = false;
                scores[c] = neg_inf;
                continue;
            }
            const CandT& succ = cand[r * 16 + c];
            const bool ok = (succ.id >= 0 && succ.id < vocab && !std::isnan(succ.score));
            real_cand[c] = ok;
            if (!ok) {
                scores[c] = neg_inf;
                continue;
            }
            const uint16_t* succ_row = (h_sel_succ && rank > 0)
                ? (h_sel_succ + static_cast<size_t>(succ.id) * static_cast<size_t>(rank))
                : nullptr;
            const float dot = cpu_dflash_bilinear_dot32(pred_row, succ_row, gate_row, rank);
            scores[c] = succ.score + dot;
        }

        // Exact winner reduction matching GPU warp-0 butterfly (maximize score, tie-break by lowest token ID).
        bool win_valid = false;
        float best_v = neg_inf;
        int final_lane = -1;
        int32_t final_id = 0;

        for (int c = 0; c < 16; ++c) {
            if (!real_cand[c] || std::isnan(scores[c])) continue;
            const float sc = scores[c];
            const int32_t cid = cand[r * 16 + c].id;
            if (!win_valid || sc > best_v || (sc == best_v && cid < final_id)) {
                win_valid = true;
                best_v = sc;
                final_lane = c;
                final_id = cid;
            }
        }

        bool has_q = win_valid;
        if (!win_valid) {
            // Fallback: pick lowest-index valid candidate (matches GPU __ffs(real_mask) - 1).
            for (int c = 0; c < 16; ++c) {
                if (real_cand[c]) {
                    final_lane = c;
                    final_id = cand[r * 16 + c].id;
                    has_q = true;
                    break;
                }
            }
            if (!has_q) {
                final_lane = -1;
                final_id = 0;
            }
        }

        const int32_t safe_win_id = (has_q && final_id >= 0 && final_id < vocab) ? final_id : 0;
        if (out_cand_q) {
            for (int c = 0; c < 16; ++c) {
                out_cand_q[r * 16 + c] = (has_q && c == final_lane) ? 1.0f : 0.0f;
            }
        }
        out_ids[r + 1] = safe_win_id;
        pred_id = safe_win_id;
    }
}

template <typename CandT>
inline void cpu_dflash_selector_chain15(
    const uint16_t* h_sel_pred,
    const uint16_t* h_sel_succ,
    const CandT* cand,
    const float* gate,
    int32_t* out_ids,
    float* out_cand_q,
    int32_t anchor_id,
    int rank,
    int vocab,
    const uint8_t* cand_cnt = nullptr) noexcept {
    cpu_dflash_selector_chain<CandT>(
        h_sel_pred, h_sel_succ, cand, gate, out_ids, out_cand_q,
        anchor_id, rank, vocab, cand_cnt, 15);
}

struct DraftTreePlan {
    int size = 1;
    int32_t ids[32] = {};
    int8_t parent[32] = {};
    int8_t depth[32] = {};
    uint32_t mask[32] = {};
    int max_depth_used = 0;
    float root_top1_prob = 0.0f;
};

// Fast pre-gated BF16 bilinear row scorer: computes pg[k] = pred[k] * gate[k] ONCE per parent
// (instead of 16x), then dots pg[0..rank-1] against each candidate's succ[0..rank-1].
template <typename CandT>
inline int cpu_dflash_score_row_pregated(
    const uint16_t* pred_row,
    const uint16_t* h_sel_succ,
    const float* gate_row,
    const CandT* row_cand,
    int row_cnt,
    int rank,
    int vocab,
    float* out_scores,
    int32_t* out_ids,
    float dot_scale = 1.0f) noexcept {
    if (!row_cand || row_cnt <= 0) return 0;
    if (row_cnt > 16) row_cnt = 16;
    float pg[256];
    const bool use_dot = (pred_row != nullptr && h_sel_succ != nullptr && gate_row != nullptr && rank > 0 && rank <= 256);
    if (use_dot) {
        for (int k = 0; k < rank; ++k) {
            pg[k] = cpu_bf16_to_f32(pred_row[k]) * gate_row[k];
        }
    }
    int valid_n = 0;
    for (int c = 0; c < row_cnt; ++c) {
        const CandT& succ = row_cand[c];
        if (succ.id < 0 || succ.id >= vocab || std::isnan(succ.score)) continue;
        float dot = 0.0f;
        if (use_dot) {
            const uint16_t* srow = h_sel_succ + static_cast<size_t>(succ.id) * static_cast<size_t>(rank);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            int k = 0;
            for (; k + 7 < rank; k += 8) {
                a0 = std::fmaf(pg[k + 0], cpu_bf16_to_f32(srow[k + 0]), a0);
                a1 = std::fmaf(pg[k + 1], cpu_bf16_to_f32(srow[k + 1]), a1);
                a2 = std::fmaf(pg[k + 2], cpu_bf16_to_f32(srow[k + 2]), a2);
                a3 = std::fmaf(pg[k + 3], cpu_bf16_to_f32(srow[k + 3]), a3);
                a4 = std::fmaf(pg[k + 4], cpu_bf16_to_f32(srow[k + 4]), a4);
                a5 = std::fmaf(pg[k + 5], cpu_bf16_to_f32(srow[k + 5]), a5);
                a6 = std::fmaf(pg[k + 6], cpu_bf16_to_f32(srow[k + 6]), a6);
                a7 = std::fmaf(pg[k + 7], cpu_bf16_to_f32(srow[k + 7]), a7);
            }
            dot = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            for (; k < rank; ++k) {
                dot = std::fmaf(pg[k], cpu_bf16_to_f32(srow[k]), dot);
            }
        }
        out_scores[valid_n] = succ.score + dot_scale * dot;
        out_ids[valid_n] = succ.id;
        ++valid_n;
    }
    return valid_n;
}

// Globally optimal best-first confidence tree builder (maximizes E[accepted] = sum_{v in T} P(path to v)).
// Smoothly morphs from a 15-deep chain on high-confidence code to a wide confidence-weighted tree on prose.
template <typename CandT>
inline void cpu_dflash_selector_tree(
    const uint16_t* h_sel_pred,
    const uint16_t* h_sel_succ,
    const CandT* cand,
    const float* gate,
    int32_t anchor_id,
    int rank,
    int vocab,
    const uint8_t* cand_cnt,
    int head_rows,
    int max_nodes,
    float temp,
    int max_branch,
    DraftTreePlan& out,
    const int32_t* suffix_tokens = nullptr,
    int suffix_len = 0,
    float depth_decay = 0.0f,
    int root_max_branch = 0,
    float dot_scale = 1.0f) noexcept {
    if (max_nodes < 2) max_nodes = 2;
    if (max_nodes > 32) max_nodes = 32;
    if (head_rows < 1) head_rows = 1;
    if (head_rows > 15) head_rows = 15;
    if (temp <= 1e-4f) temp = 1e-4f;
    if (max_branch < 1) max_branch = 1;
    if (max_branch > 16) max_branch = 16;
    const int eff_root_branch = (root_max_branch > 0) ? std::min(16, root_max_branch) : max_branch;

    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;
    out.size = 1;
    out.ids[0] = safe_anchor;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.mask[0] = 1u;
    out.max_depth_used = 0;
    out.root_top1_prob = 0.0f;

    struct FrontierItem {
        int8_t parent;
        int8_t depth;
        int32_t id;
        float logp;
    };
    FrontierItem frontier[512];
    int f_cnt = 0;

    const float inv_t = 1.0f / temp;
    auto expand_node = [&](int p_slot, int d, float p_logp) {
        if (d >= head_rows || p_slot < 0 || p_slot >= out.size) return;
        const int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[d]) : 16;
        const int32_t pid = out.ids[p_slot];
        const uint16_t* pred_row = (h_sel_pred && rank > 0 && pid >= 0 && pid < vocab)
            ? (h_sel_pred + static_cast<size_t>(pid) * static_cast<size_t>(rank))
            : nullptr;
        const float* gate_row = (gate && rank > 0)
            ? (gate + static_cast<size_t>(d) * static_cast<size_t>(rank))
            : nullptr;
        float sc[16];
        int32_t ids[16];
        const int n = cpu_dflash_score_row_pregated(
            pred_row, h_sel_succ, gate_row, cand + d * 16, row_cnt, rank, vocab, sc, ids, dot_scale);
        if (n <= 0) return;

        // Compute log-softmax with temperature tau.
        float max_s = sc[0];
        for (int i = 1; i < n; ++i) {
            if (sc[i] > max_s) max_s = sc[i];
        }
        float sum_e = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum_e += std::exp((sc[i] - max_s) * inv_t);
        }
        const float log_z = max_s * inv_t + std::log(sum_e > 1e-30f ? sum_e : 1e-30f);

        // Partial selection of top `take` children by score (tie-break lower token id).
        int order[16];
        for (int i = 0; i < n; ++i) order[i] = i;
        const int take = std::min(n, (d == 0) ? eff_root_branch : max_branch);
        for (int i = 0; i < take; ++i) {
            int best = i;
            for (int j = i + 1; j < n; ++j) {
                const int a = order[j], b = order[best];
                if (sc[a] > sc[b] || (sc[a] == sc[b] && ids[a] < ids[b])) best = j;
            }
            std::swap(order[i], order[best]);
            const int idx = order[i];
            const float lp = sc[idx] * inv_t - log_z - ((d > 0) ? depth_decay : 0.0f);
            if (p_slot == 0 && i == 0) {
                out.root_top1_prob = std::exp(lp);
            }
            if (f_cnt < 512) {
                frontier[f_cnt++] = FrontierItem{
                    static_cast<int8_t>(p_slot),
                    static_cast<int8_t>(d + 1),
                    ids[idx],
                    p_logp + lp
                };
            }
        }
    };

    expand_node(0, 0, 0.0f);

    // Optional high-confidence suffix branch injection (merges with existing nodes if prefix matches!).
    if (suffix_tokens != nullptr && suffix_len > 0) {
        int cur_p = 0;
        const int lim = std::min(suffix_len, std::min(head_rows, max_nodes - 1));
        for (int s = 0; s < lim && out.size < max_nodes; ++s) {
            const int32_t st = suffix_tokens[s];
            if (st < 0 || st >= vocab) break;
            // Check if already in frontier under cur_p; if so boost it, else push directly.
            int slot = out.size++;
            out.ids[slot] = st;
            out.parent[slot] = static_cast<int8_t>(cur_p);
            out.depth[slot] = static_cast<int8_t>(s + 1);
            out.mask[slot] = out.mask[cur_p] | (1u << slot);
            if (s + 1 > out.max_depth_used) out.max_depth_used = s + 1;
            // Remove duplicate from frontier if present.
            for (int i = 0; i < f_cnt; ++i) {
                if (frontier[i].parent == cur_p && frontier[i].id == st) {
                    frontier[i] = frontier[--f_cnt];
                    break;
                }
            }
            cur_p = slot;
        }
    }

    while (out.size < max_nodes && f_cnt > 0) {
        int best = 0;
        for (int i = 1; i < f_cnt; ++i) {
            const auto& a = frontier[i];
            const auto& b = frontier[best];
            if (a.logp > b.logp ||
                (a.logp == b.logp && (a.depth < b.depth ||
                 (a.depth == b.depth && (a.parent < b.parent ||
                  (a.parent == b.parent && a.id < b.id)))))) {
                best = i;
            }
        }
        const FrontierItem it = frontier[best];
        frontier[best] = frontier[--f_cnt];

        // Guard against duplicate token under same parent (e.g. if suffix injected).
        bool dup = false;
        for (int s = 1; s < out.size; ++s) {
            if (out.parent[s] == it.parent && out.ids[s] == it.id) { dup = true; break; }
        }
        if (dup) continue;

        const int slot = out.size++;
        out.ids[slot] = it.id;
        out.parent[slot] = it.parent;
        out.depth[slot] = it.depth;
        out.mask[slot] = out.mask[it.parent] | (1u << slot);
        if (it.depth > out.max_depth_used) out.max_depth_used = it.depth;

        if (out.size < max_nodes && it.depth < head_rows) {
            expand_node(slot, it.depth, it.logp);
        }
    }

    // Pad any unused slots up to max_nodes so HIP Graph width W is always exact.
    while (out.size < max_nodes) {
        const int slot = out.size++;
        out.ids[slot] = 0;
        out.parent[slot] = 0;
        out.depth[slot] = 1;
        out.mask[slot] = (1u | (1u << slot));
    }
}

// Lightweight stateful Host-RAM selector holding non-owning or owned BF16 tables.
class HostDFlashSelector {
public:
    void bind(const uint16_t* h_sel_pred, const uint16_t* h_sel_succ, int rank, int vocab) noexcept {
        owned_pred_.clear();
        owned_succ_.clear();
        pred_ = h_sel_pred;
        succ_ = h_sel_succ;
        rank_ = rank;
        vocab_ = vocab;
    }

    void assign(std::vector<uint16_t> pred_bf16, std::vector<uint16_t> succ_bf16, int rank, int vocab) {
        owned_pred_ = std::move(pred_bf16);
        owned_succ_ = std::move(succ_bf16);
        pred_ = owned_pred_.empty() ? nullptr : owned_pred_.data();
        succ_ = owned_succ_.empty() ? nullptr : owned_succ_.data();
        rank_ = rank;
        vocab_ = vocab;
    }

    bool ready() const noexcept {
        return pred_ != nullptr && succ_ != nullptr && rank_ > 0 && vocab_ > 0;
    }

    int rank() const noexcept { return rank_; }
    int vocab() const noexcept { return vocab_; }
    size_t ram_bytes() const noexcept {
        return (pred_ && succ_ && rank_ > 0 && vocab_ > 0)
            ? (2ULL * static_cast<size_t>(vocab_) * static_cast<size_t>(rank_) * sizeof(uint16_t))
            : 0ULL;
    }

    template <typename CandT>
    void select_chain15(
        const CandT* cand,
        const float* gate,
        int32_t* out_ids,
        float* out_cand_q,
        int32_t anchor_id,
        const uint8_t* cand_cnt = nullptr,
        int n_steps = 15) const noexcept {
        cpu_dflash_selector_chain<CandT>(
            pred_, succ_, cand, gate, out_ids, out_cand_q,
            anchor_id, rank_, vocab_, cand_cnt, n_steps);
    }

    template <typename CandT>
    void select_tree(
        const CandT* cand,
        const float* gate,
        int32_t anchor_id,
        const uint8_t* cand_cnt,
        int head_rows,
        int max_nodes,
        float temp,
        int max_branch,
        DraftTreePlan& out,
        const int32_t* suffix_tokens = nullptr,
        int suffix_len = 0,
        float depth_decay = 0.0f,
        int root_max_branch = 0,
        float dot_scale = 1.0f) const noexcept {
        cpu_dflash_selector_tree<CandT>(
            pred_, succ_, cand, gate, anchor_id, rank_, vocab_,
            cand_cnt, head_rows, max_nodes, temp, max_branch, out,
            suffix_tokens, suffix_len, depth_decay, root_max_branch, dot_scale);
    }

private:
    std::vector<uint16_t> owned_pred_;
    std::vector<uint16_t> owned_succ_;
    const uint16_t* pred_ = nullptr;
    const uint16_t* succ_ = nullptr;
    int rank_ = 0;
    int vocab_ = 0;
};

} // namespace strata::glimmer
