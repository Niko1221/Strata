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
    void select_chain(
        const CandT* cand,
        const float* gate,
        int32_t* out_ids,
        float* out_cand_q,
        int32_t anchor_id,
        const uint8_t* cand_cnt, int steps) const noexcept {
        cpu_dflash_selector_chain<CandT>(
            pred_, succ_, cand, gate, out_ids, out_cand_q,
            anchor_id, rank_, vocab_, cand_cnt, steps);
    }

    template <typename CandT>
    void select_chain15(
        const CandT* cand,
        const float* gate,
        int32_t* out_ids,
        float* out_cand_q,
        int32_t anchor_id,
        const uint8_t* cand_cnt = nullptr) const noexcept {
        cpu_dflash_selector_chain15<CandT>(
            pred_, succ_, cand, gate, out_ids, out_cand_q,
            anchor_id, rank_, vocab_, cand_cnt);
    }

    // Score step `r` (0..14) candidates conditioned on predecessor token `pred_id`
    // using the exact 32-lane FP32 butterfly dot product matching GPU k_dflash_selector_tree.
    template <typename CandT, typename OutCandT>
    int score_step_cands(
        int r,
        int32_t pred_id,
        const CandT* cand,
        const float* gate,
        const uint8_t* cand_cnt,
        OutCandT* out_cands) const noexcept {
        if (!out_cands || !cand || r < 0 || r >= 15 || vocab_ <= 0) return 0;
        if (pred_id < 0 || pred_id >= vocab_) pred_id = 0;
        int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[r]) : 16;
        if (row_cnt < 0) row_cnt = 0;
        if (row_cnt > 16) row_cnt = 16;
        const uint16_t* pred_row = (pred_ && rank_ > 0)
            ? (pred_ + static_cast<size_t>(pred_id) * static_cast<size_t>(rank_))
            : nullptr;
        const float* gate_row = (gate && rank_ > 0)
            ? (gate + static_cast<size_t>(r) * static_cast<size_t>(rank_))
            : nullptr;
        int out_n = 0;
        for (int c = 0; c < row_cnt; ++c) {
            const CandT& succ = cand[r * 16 + c];
            if (succ.id < 0 || succ.id >= vocab_ || std::isnan(succ.score)) continue;
            const uint16_t* succ_row = (succ_ && rank_ > 0)
                ? (succ_ + static_cast<size_t>(succ.id) * static_cast<size_t>(rank_))
                : nullptr;
            const float dot = cpu_dflash_bilinear_dot32(pred_row, succ_row, gate_row, rank_);
            out_cands[out_n].score = succ.score + dot;
            out_cands[out_n].id = succ.id;
            ++out_n;
        }
        return out_n;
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
