#pragma once
// engine/src/glimmer/glimmer_cpu_selector.hpp
// Cleanroom C++17 deterministic Host-RAM rank-256 DFlash-2 chain selector.
//
// Reads BF16 codebook tables h_sel_pred[vocab, rank] and h_sel_succ[vocab, rank]
// directly from Host RAM (saving ~197.31 MiB VRAM at vocab=202048, rank=256).
// Uses an exact 32-lane FP32 butterfly reduction tree matching GPU
// k_dflash_selector_chain15 bit-for-bit, tie-breaking by lowest token ID and
// handling empty, out-of-range, or NaN candidate rows safely.

#include "glimmer_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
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
    int n_steps = 15,
    float draft_temperature = 0.0f,
    std::mt19937_64* rng = nullptr,
    float top_p = 1.0f) noexcept {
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

        // Optional sampled draft distribution (#11602). Greedy path stays bit-exact with GPU selector;
        // temperature > 0 samples a sharpened nucleus and writes q over the 16 candidates for Leviathan verify.
        bool sampled_q = false;
        float sampled_prob[16] = {0.0f};
        int final_lane = -1;
        int32_t final_id = 0;

        if (draft_temperature > 0.0f && rng != nullptr) {
            float max_sc = neg_inf;
            for (int c = 0; c < 16; ++c) {
                if (real_cand[c] && !std::isnan(scores[c]) && scores[c] > max_sc) max_sc = scores[c];
            }
            if (max_sc > neg_inf) {
                double wsum = 0.0;
                for (int c = 0; c < 16; ++c) {
                    if (!real_cand[c] || std::isnan(scores[c])) continue;
                    const double w = std::exp(static_cast<double>(scores[c] - max_sc) /
                                              static_cast<double>(draft_temperature));
                    sampled_prob[c] = static_cast<float>(w);
                    wsum += w;
                }
                if (wsum > 0.0) {
                    for (int c = 0; c < 16; ++c) sampled_prob[c] = static_cast<float>(sampled_prob[c] / wsum);
                    if (top_p > 0.0f && top_p < 1.0f) {
                        int order[16];
                        int n_valid = 0;
                        for (int c = 0; c < 16; ++c) if (sampled_prob[c] > 0.0f) order[n_valid++] = c;
                        for (int i = 1; i < n_valid; ++i) {
                            const int k = order[i];
                            int j = i - 1;
                            while (j >= 0 && sampled_prob[order[j]] < sampled_prob[k]) { order[j + 1] = order[j]; --j; }
                            order[j + 1] = k;
                        }
                        double cum = 0.0;
                        for (int i = 0; i < n_valid; ++i) {
                            cum += sampled_prob[order[i]];
                            if (cum >= static_cast<double>(top_p)) {
                                for (int j = i + 1; j < n_valid; ++j) sampled_prob[order[j]] = 0.0f;
                                break;
                            }
                        }
                        double keep_sum = 0.0;
                        for (int c = 0; c < 16; ++c) keep_sum += sampled_prob[c];
                        if (keep_sum > 0.0) {
                            for (int c = 0; c < 16; ++c) sampled_prob[c] = static_cast<float>(sampled_prob[c] / keep_sum);
                        }
                    }
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng);
                    double acc = 0.0;
                    int pick = -1;
                    for (int c = 0; c < 16; ++c) {
                        if (sampled_prob[c] <= 0.0f) continue;
                        pick = c;
                        acc += sampled_prob[c];
                        if (acc >= u) break;
                    }
                    if (pick >= 0) {
                        final_lane = pick;
                        final_id = cand[r * 16 + pick].id;
                        sampled_q = true;
                    }
                }
            }
        }

        // Exact winner reduction matching GPU warp-0 butterfly (maximize score, tie-break by lowest token ID).
        if (!sampled_q) {
            bool win_valid = false;
            float best_v = neg_inf;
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

            if (out_cand_q) {
                for (int c = 0; c < 16; ++c) {
                    out_cand_q[r * 16 + c] = (has_q && c == final_lane) ? 1.0f : 0.0f;
                }
            }
            const int32_t safe_win_id = (has_q && final_id >= 0 && final_id < vocab) ? final_id : 0;
            out_ids[r + 1] = safe_win_id;
            pred_id = safe_win_id;
        } else {
            if (out_cand_q) {
                for (int c = 0; c < 16; ++c) out_cand_q[r * 16 + c] = sampled_prob[c];
            }
            const int32_t safe_win_id = (final_id >= 0 && final_id < vocab) ? final_id : 0;
            out_ids[r + 1] = safe_win_id;
            pred_id = safe_win_id;
        }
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
    const uint8_t* cand_cnt = nullptr,
    float draft_temperature = 0.0f,
    std::mt19937_64* rng = nullptr,
    float top_p = 1.0f) noexcept {
    cpu_dflash_selector_chain<CandT>(
        h_sel_pred, h_sel_succ, cand, gate, out_ids, out_cand_q,
        anchor_id, rank, vocab, cand_cnt, 15, draft_temperature, rng, top_p);
}

// Compute full 15x16 bilinear transition scores from BF16 codebooks using exact 32-lane butterfly dot.
template <typename CandT>
inline void cpu_dflash_compute_all_scores(
    const uint16_t* h_sel_pred,
    const uint16_t* h_sel_succ,
    const CandT* cand,
    const float* gate,
    int32_t anchor_id,
    int rank,
    int vocab,
    const uint8_t* cand_cnt,
    float* out_scores0,        // [16]
    float* out_scores_pair,    // [14 * 16 * 16]
    float beta0 = 1.0f,
    float beta_deep = 1.0f) noexcept
{
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;
    const uint16_t* a_row = (h_sel_pred && rank > 0)
        ? (h_sel_pred + static_cast<size_t>(safe_anchor) * static_cast<size_t>(rank))
        : nullptr;
    const float* g0 = (gate && rank > 0) ? gate : nullptr;
    const int cnt0 = cand_cnt ? static_cast<int>(cand_cnt[0]) : 16;
    for (int c = 0; c < 16; ++c) {
        const bool ok = cand && c < cnt0 && cand[c].id >= 0 && cand[c].id < vocab && !std::isnan(cand[c].score);
        if (!ok) {
            out_scores0[c] = neg_inf;
            continue;
        }
        const uint16_t* s_row = (h_sel_succ && rank > 0)
            ? (h_sel_succ + static_cast<size_t>(cand[c].id) * static_cast<size_t>(rank))
            : nullptr;
        out_scores0[c] = cand[c].score + beta0 * cpu_dflash_bilinear_dot32(a_row, s_row, g0, rank);
    }
    for (int r = 1; r < 15; ++r) {
        const int cnt_prev = cand_cnt ? static_cast<int>(cand_cnt[r - 1]) : 16;
        const int cnt_cur = cand_cnt ? static_cast<int>(cand_cnt[r]) : 16;
        const float* gr = (gate && rank > 0) ? (gate + static_cast<size_t>(r) * static_cast<size_t>(rank)) : nullptr;
        for (int p = 0; p < 16; ++p) {
            const bool p_ok = cand && p < cnt_prev && cand[(r - 1) * 16 + p].id >= 0 &&
                              cand[(r - 1) * 16 + p].id < vocab && !std::isnan(cand[(r - 1) * 16 + p].score);
            const uint16_t* p_row = (p_ok && h_sel_pred && rank > 0)
                ? (h_sel_pred + static_cast<size_t>(cand[(r - 1) * 16 + p].id) * static_cast<size_t>(rank))
                : nullptr;
            for (int c = 0; c < 16; ++c) {
                float* dst = out_scores_pair + ((r - 1) * 16 + p) * 16 + c;
                const bool c_ok = cand && c < cnt_cur && cand[r * 16 + c].id >= 0 &&
                                  cand[r * 16 + c].id < vocab && !std::isnan(cand[r * 16 + c].score);
                if (!p_ok || !c_ok) {
                    *dst = neg_inf;
                    continue;
                }
                const uint16_t* s_row = (h_sel_succ && rank > 0)
                    ? (h_sel_succ + static_cast<size_t>(cand[r * 16 + c].id) * static_cast<size_t>(rank))
                    : nullptr;
                *dst = cand[r * 16 + c].score + beta_deep * cpu_dflash_bilinear_dot32(p_row, s_row, gr, rank);
            }
        }
    }
}

template <typename CandT>
inline void cpu_dflash_selector_bellman15(
    const uint16_t* h_sel_pred,
    const uint16_t* h_sel_succ,
    const CandT* cand,
    const float* gate,
    int32_t* out_ids,
    float* out_cand_q,
    float* out_surv,
    int32_t anchor_id,
    int rank,
    int vocab,
    float tau,
    bool viterbi_log,
    const uint8_t* cand_cnt = nullptr,
    float beta0 = 1.0f,
    float beta_deep = 1.0f) noexcept {
    float s0[16];
    float sp[14 * 16 * 16];
    cpu_dflash_compute_all_scores(h_sel_pred, h_sel_succ, cand, gate, anchor_id, rank, vocab, cand_cnt, s0, sp,
                                  beta0, beta_deep);
    cpu_dflash_bellman_from_scores(cand, cand_cnt, s0, sp, anchor_id, vocab, tau, viterbi_log,
                                   out_ids, out_cand_q, out_surv);
}

template <typename CandT>
inline DFlashTreePlan cpu_dflash_tree_select16(
    const uint16_t* h_sel_pred,
    const uint16_t* h_sel_succ,
    const CandT* cand,
    const float* gate,
    int32_t anchor_id,
    int rank,
    int vocab,
    float tau,
    const uint8_t* cand_cnt = nullptr,
    float beta0 = 1.0f,
    float beta_deep = 1.0f,
    float gamma = 1.0f,
    const float* row_alpha = nullptr,
    float tau_ramp = 0.0f,
    float logz_power = 0.0f) noexcept {
    float s0[16];
    float sp[14 * 16 * 16];
    cpu_dflash_compute_all_scores(h_sel_pred, h_sel_succ, cand, gate, anchor_id, rank, vocab, cand_cnt, s0, sp,
                                  beta0, beta_deep);
    return cpu_dflash_build_tree16_from_scores(cand, cand_cnt, s0, sp, anchor_id, vocab, tau, gamma,
                                               row_alpha, tau_ramp, logz_power);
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
        const uint8_t* cand_cnt, int steps,
        float draft_temperature = 0.0f,
        std::mt19937_64* rng = nullptr,
        float top_p = 1.0f) const noexcept {
        cpu_dflash_selector_chain<CandT>(
            pred_, succ_, cand, gate, out_ids, out_cand_q,
            anchor_id, rank_, vocab_, cand_cnt, steps, draft_temperature, rng, top_p);
    }

    template <typename CandT>
    void select_chain15(
        const CandT* cand,
        const float* gate,
        int32_t* out_ids,
        float* out_cand_q,
        int32_t anchor_id,
        const uint8_t* cand_cnt = nullptr,
        float draft_temperature = 0.0f,
        std::mt19937_64* rng = nullptr,
        float top_p = 1.0f) const noexcept {
        cpu_dflash_selector_chain15<CandT>(
            pred_, succ_, cand, gate, out_ids, out_cand_q,
            anchor_id, rank_, vocab_, cand_cnt, draft_temperature, rng, top_p);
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
