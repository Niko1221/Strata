// =============================================================================
// engine/src/nemochonk/nemochonk_spec_graph.cu
//
// Implementation of:
//   - `DynamicDraftScreeningHead` (`51.0 MiB` L2 `32K MXFP4` + dynamic ctx tail)
//   - `Dmtp5ConditionalGraphDrafter` (single-launch Conditional Graph, 0.70x
//     D-Cut device gate, dual-threshold host harvest + SpinWait + draft_more(),
//     8-gram Prompt-Lookup Fast-Skip + AdaptiveBatchDraftPolicy, C1..C8 lazy
//     ring stores sharing one fixed working graph address)
//   - `build_dmtp5_litetree_plan` + `GdpStateRingRollbackManager` (`5.75 MiB`)
//   - `OnGpuSpecVerifier` (`Philox4x32_10` + 64 B `OnGpuVerifyPacket`)
// =============================================================================

#include "strata/nemochonk/nemochonk_spec_graph.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#define STRATA_NC_CPU_PAUSE() _mm_pause()
#else
#define STRATA_NC_CPU_PAUSE() __builtin_ia32_pause()
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define STRATA_NC_CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
#define STRATA_NC_CPU_PAUSE() std::this_thread::yield()
#endif

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_SPEC_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#else
#define STRATA_NC_SPEC_GPU 0
#endif

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. `DynamicDraftScreeningHead` Implementation
// -----------------------------------------------------------------------------
void DynamicDraftScreeningHead::clear() noexcept {
    full_vocab_size_   = 0u;
    hidden_dim_        = 0u;
    screen_vocab_size_ = 0u;
    dynamic_ctx_rows_  = 0u;
    ring_cursor_       = 0u;
    dynamic_occupied_  = 0u;
    static_hits_       = 0u;
    dynamic_hits_      = 0u;
    dynamic_injections_ = 0u;
    dynamic_evictions_ = 0u;
    w_e2m1_.clear();
    s_ue8m0_.clear();
    row_to_vocab_id_.clear();
    vocab_to_row_.clear();
    row_fp32_tmp_.clear();
}

void DynamicDraftScreeningHead::clear_dynamic_slots() noexcept {
    for (uint32_t i = 0u; i < dynamic_ctx_rows_; ++i) {
        const uint32_t row = screen_vocab_size_ + i;
        const int32_t  tid = row_to_vocab_id_[row];
        if (tid >= 0 && static_cast<size_t>(tid) < vocab_to_row_.size() &&
            vocab_to_row_[static_cast<size_t>(tid)] == static_cast<int32_t>(row)) {
            vocab_to_row_[static_cast<size_t>(tid)] = -1;
        }
        row_to_vocab_id_[row] = -1;
    }
    ring_cursor_      = 0u;
    dynamic_occupied_ = 0u;
}

bool DynamicDraftScreeningHead::init(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const uint8_t* static_w_e2m1,
    const uint8_t* static_s_ue8m0
) {
    clear();
    if (full_vocab_size == 0u || hidden_dim == 0u || (hidden_dim % kMxfp4BlockWeights) != 0u ||
        screen_vocab_size == 0u || static_top_ids_i32 == nullptr ||
        static_w_e2m1 == nullptr || static_s_ue8m0 == nullptr) {
        return false;
    }

    full_vocab_size_   = full_vocab_size;
    hidden_dim_        = hidden_dim;
    screen_vocab_size_ = screen_vocab_size;
    dynamic_ctx_rows_  = dynamic_ctx_rows;

    const size_t total_rows = static_cast<size_t>(screen_vocab_size_) + dynamic_ctx_rows_;
    const size_t row_w_bytes = hidden_dim_ / 2u;
    const size_t row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;

    w_e2m1_.assign(total_rows * row_w_bytes, 0u);
    s_ue8m0_.assign(total_rows * row_s_bytes, 127u);
    row_to_vocab_id_.assign(total_rows, -1);
    vocab_to_row_.assign(full_vocab_size_, -1);
    row_fp32_tmp_.assign(hidden_dim_, 0.0f);

    std::memcpy(w_e2m1_.data(), static_w_e2m1, static_cast<size_t>(screen_vocab_size_) * row_w_bytes);
    std::memcpy(s_ue8m0_.data(), static_s_ue8m0, static_cast<size_t>(screen_vocab_size_) * row_s_bytes);

    for (uint32_t r = 0u; r < screen_vocab_size_; ++r) {
        const int32_t tid = static_top_ids_i32[r];
        row_to_vocab_id_[r] = tid;
        if (tid >= 0 && static_cast<uint32_t>(tid) < full_vocab_size_) {
            vocab_to_row_[static_cast<size_t>(tid)] = static_cast<int32_t>(r);
        }
    }
    return true;
}

bool DynamicDraftScreeningHead::init_from_planar_blob(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const uint8_t* planar_mxfp4_blob
) {
    if (planar_mxfp4_blob == nullptr) return false;
    const size_t plane0_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / 2u);
    return init(
        full_vocab_size,
        hidden_dim,
        screen_vocab_size,
        dynamic_ctx_rows,
        static_top_ids_i32,
        planar_mxfp4_blob,
        planar_mxfp4_blob + plane0_bytes
    );
}

bool DynamicDraftScreeningHead::init_from_fp32(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const float*   static_weights_fp32
) {
    if (static_weights_fp32 == nullptr || hidden_dim == 0u ||
        (hidden_dim % kMxfp4BlockWeights) != 0u) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / 2u);
    const size_t s_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / kMxfp4BlockWeights);
    std::vector<uint8_t> w_e2m1(w_bytes);
    std::vector<uint8_t> s_ue8m0(s_bytes);
    quantize_fp32_to_mxfp4_planar(
        static_weights_fp32, screen_vocab_size, hidden_dim, w_e2m1.data(), s_ue8m0.data()
    );
    return init(
        full_vocab_size,
        hidden_dim,
        screen_vocab_size,
        dynamic_ctx_rows,
        static_top_ids_i32,
        w_e2m1.data(),
        s_ue8m0.data()
    );
}

size_t DynamicDraftScreeningHead::inject_tokens_impl(
    const int32_t*        ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    if (!ready() || ids == nullptr || n == 0u) return 0u;

    const size_t row_w_bytes = hidden_dim_ / 2u;
    const size_t row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;
    size_t injected = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= full_vocab_size_) continue;

        const int32_t existing = vocab_to_row_[static_cast<size_t>(tid)];
        if (existing >= 0) {
            if (static_cast<uint32_t>(existing) < screen_vocab_size_) {
                ++static_hits_;
            } else {
                ++dynamic_hits_;
            }
            continue;
        }

        if (dynamic_ctx_rows_ == 0u || !extract_row) continue;
        if (!extract_row(static_cast<uint32_t>(tid), row_fp32_tmp_.data())) continue;

        const uint32_t dst_row = screen_vocab_size_ + ring_cursor_;
        const int32_t  old_tid = row_to_vocab_id_[dst_row];
        if (old_tid >= 0 && static_cast<uint32_t>(old_tid) < full_vocab_size_) {
            if (vocab_to_row_[static_cast<size_t>(old_tid)] == static_cast<int32_t>(dst_row)) {
                vocab_to_row_[static_cast<size_t>(old_tid)] = -1;
            }
            ++dynamic_evictions_;
        }

        quantize_fp32_to_mxfp4_planar(
            row_fp32_tmp_.data(),
            1u,
            hidden_dim_,
            w_e2m1_.data()  + static_cast<size_t>(dst_row) * row_w_bytes,
            s_ue8m0_.data() + static_cast<size_t>(dst_row) * row_s_bytes
        );

        row_to_vocab_id_[dst_row] = tid;
        vocab_to_row_[static_cast<size_t>(tid)] = static_cast<int32_t>(dst_row);
        ring_cursor_ = (ring_cursor_ + 1u) % dynamic_ctx_rows_;
        if (dynamic_occupied_ < dynamic_ctx_rows_) {
            ++dynamic_occupied_;
        }
        ++dynamic_injections_;
        ++injected;
    }
    return injected;
}

size_t DynamicDraftScreeningHead::begin_request(
    const int32_t*        prompt_ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    if (!ready()) return 0u;
    clear_dynamic_slots();
    static_hits_        = 0u;
    dynamic_hits_       = 0u;
    dynamic_injections_ = 0u;
    dynamic_evictions_  = 0u;
    return inject_tokens_impl(prompt_ids, n, extract_row);
}

size_t DynamicDraftScreeningHead::note_committed_tokens(
    const int32_t*        committed_ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    return inject_tokens_impl(committed_ids, n, extract_row);
}

uint32_t DynamicDraftScreeningHead::project_logits(
    const float* h_fp32,
    float*       out_logits,
    int32_t*     out_token_ids
) const noexcept {
    if (!ready() || h_fp32 == nullptr || out_logits == nullptr) return 0u;
    const uint32_t n_rows      = active_rows();
    const size_t   row_w_bytes = hidden_dim_ / 2u;
    const size_t   row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        out_logits[r] = mxfp4_row_dot_fp32(
            w_e2m1_.data()  + static_cast<size_t>(r) * row_w_bytes,
            s_ue8m0_.data() + static_cast<size_t>(r) * row_s_bytes,
            h_fp32,
            hidden_dim_
        );
        if (out_token_ids != nullptr) {
            out_token_ids[r] = row_to_vocab_id_[r];
        }
    }
    return n_rows;
}

uint32_t DynamicDraftScreeningHead::project_top_k(
    const float* h_fp32,
    uint32_t     k,
    int32_t*     out_tok_ids,
    float*       out_logits,
    float*       out_probs,
    float*       out_entropy_nats,
    float        temperature
) const {
    if (!ready() || h_fp32 == nullptr || k == 0u) return 0u;
    const uint32_t n_rows = active_rows();
    std::vector<float> logits(n_rows);
    (void)project_logits(h_fp32, logits.data(), nullptr);

    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (row_to_vocab_id_[r] >= 0 && std::isfinite(logits[r])) {
            max_l = std::max(max_l, logits[r]);
        }
    }

    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
    std::vector<double> probs(n_rows, 0.0);
    double sum_p = 0.0;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (row_to_vocab_id_[r] >= 0 && std::isfinite(logits[r])) {
            const double p = std::exp(static_cast<double>(logits[r] - max_l) * static_cast<double>(inv_t));
            probs[r] = p;
            sum_p += p;
        }
    }

    double ent = 0.0;
    if (sum_p > 0.0) {
        const double inv_sum = 1.0 / sum_p;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            probs[r] *= inv_sum;
            if (probs[r] > 1e-18) {
                ent -= probs[r] * std::log(probs[r]);
            }
        }
    }
    if (out_entropy_nats != nullptr) {
        *out_entropy_nats = static_cast<float>(ent);
    }

    const uint32_t keep = std::min(k, n_rows);
    std::vector<uint32_t> order(n_rows);
    for (uint32_t r = 0u; r < n_rows; ++r) order[r] = r;
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
        [&](uint32_t a, uint32_t b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return row_to_vocab_id_[a] < row_to_vocab_id_[b];
        });

    for (uint32_t i = 0u; i < keep; ++i) {
        const uint32_t r = order[i];
        if (out_tok_ids != nullptr) out_tok_ids[i] = row_to_vocab_id_[r];
        if (out_logits  != nullptr) out_logits[i]  = logits[r];
        if (out_probs   != nullptr) out_probs[i]   = static_cast<float>(probs[r]);
    }
    return keep;
}

// -----------------------------------------------------------------------------
// 2. `LiteTree` + `D-Cut` Tree Builder
// -----------------------------------------------------------------------------
SpecTreePlan build_dmtp5_litetree_plan(
    int32_t                                   committed_anchor_token,
    const std::array<int32_t, 5>&             primary_chain_tokens,
    const std::array<float, 5>&               primary_slot_entropies,
    const std::array<float, 5>&               primary_bilinear_scores,
    const std::vector<RunnerUpForkCandidate>& fork_candidates,
    const DcutPolicy&                         policy
) {
    SpecTreePlan plan{};
    const uint32_t cap = std::clamp(policy.max_nodes, 1u, kMaxSpecTreeNodes);

    plan.nodes[0] = SpecTreeNode{committed_anchor_token, -1, 0u, 1.0f, true};
    plan.num_nodes = 1u;

    std::array<int32_t, 6> primary_tree_idx = {0, -1, -1, -1, -1, -1};
    float cum_conf = 1.0f;

    for (uint32_t k = 0u; k < 5u && plan.num_nodes < cap; ++k) {
        const uint32_t depth = k + 1u;
        if (k > 0u && primary_slot_entropies[k] > policy.entropy_cutoff) {
            break;
        }
        const float step_conf = score_litetree_confidence(
            0.0f, primary_slot_entropies[k], depth, primary_bilinear_scores[k]
        );
        const float next_cum = cum_conf * step_conf;
        if (k > 0u && next_cum < policy.min_cumulative_conf) {
            break;
        }
        const int32_t  parent = primary_tree_idx[k];
        const uint32_t idx    = plan.num_nodes++;
        plan.nodes[idx] = SpecTreeNode{primary_chain_tokens[k], parent, depth, next_cum, true};
        primary_tree_idx[depth] = static_cast<int32_t>(idx);
        cum_conf = next_cum;
    }

    struct ScoredFork {
        int32_t  token_id;
        int32_t  parent_idx;
        uint32_t depth;
        float    surv_prob;
    };
    std::vector<ScoredFork> valid_forks;
    for (const auto& fc : fork_candidates) {
        if (fc.slot_depth < 1u || fc.slot_depth > 5u) continue;
        const int32_t p_idx = primary_tree_idx[fc.slot_depth - 1u];
        if (p_idx < 0) continue;
        const float p_conf = plan.nodes[static_cast<size_t>(p_idx)].cumulative_conf;
        const float ent    = primary_slot_entropies[fc.slot_depth - 1u];
        if (fc.slot_depth > 1u && ent > policy.entropy_cutoff * 1.25f) continue;

        const float f_conf = p_conf * score_litetree_confidence(
            fc.delta_log_prob, ent, fc.slot_depth, fc.litetree_bilinear_score
        );
        if (f_conf >= policy.min_cumulative_conf * 0.5f) {
            valid_forks.push_back(ScoredFork{fc.token_id, p_idx, fc.slot_depth, f_conf});
        }
    }

    std::sort(valid_forks.begin(), valid_forks.end(), [](const ScoredFork& a, const ScoredFork& b) {
        if (a.surv_prob != b.surv_prob) return a.surv_prob > b.surv_prob;
        return a.depth < b.depth;
    });

    for (const auto& vf : valid_forks) {
        if (plan.num_nodes >= cap) break;
        const uint32_t idx = plan.num_nodes++;
        plan.nodes[idx] = SpecTreeNode{vf.token_id, vf.parent_idx, vf.depth, vf.surv_prob, false};
    }

    finalize_spec_tree_masks_and_taps(plan);
    return plan;
}

// -----------------------------------------------------------------------------
// 3. `GdpStateRingRollbackManager` (`5.75 MiB` Anchor-Immutable Delta Ring)
// -----------------------------------------------------------------------------
GdpStateRingRollbackManager::GdpStateRingRollbackManager(
    uint32_t num_gdp_layers,
    uint32_t num_heads,
    uint32_t conv_channels
)
    : num_layers_(num_gdp_layers),
      num_heads_(num_heads),
      conv_channels_(conv_channels),
      s_anchor_(static_cast<size_t>(num_gdp_layers) * num_heads * kGdpValDim * kGdpKeyDim, 0.0f),
      conv_anchor_(static_cast<size_t>(num_gdp_layers) * conv_channels * 3u, 0.0f),
      ring_decay_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads, 1.0f),
      ring_k_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads * 3u * kGdpKeyDim, 0.0f),
      ring_delta_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads * 3u * kGdpValDim, 0.0f),
      ring_qkv_tap_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * conv_channels, 0.0f) {}

void GdpStateRingRollbackManager::reset() noexcept {
    std::fill(s_anchor_.begin(), s_anchor_.end(), 0.0f);
    std::fill(conv_anchor_.begin(), conv_anchor_.end(), 0.0f);
    std::fill(ring_decay_.begin(), ring_decay_.end(), 1.0f);
    std::fill(ring_k_.begin(), ring_k_.end(), 0.0f);
    std::fill(ring_delta_.begin(), ring_delta_.end(), 0.0f);
    std::fill(ring_qkv_tap_.begin(), ring_qkv_tap_.end(), 0.0f);
    ring_base_            = 0u;
    has_uncommitted_tree_ = false;
}

void GdpStateRingRollbackManager::verify_layer_tree_forward(
    uint32_t            layer_slot,
    const SpecTreePlan& plan,
    const float*        q_tree,
    const float*        k_tree,
    const float*        v_tree,
    const float*        beta_tree,
    const float*        decay_tree,
    const float*        qkv_pre_conv,
    float*              out_tree
) noexcept {
    if (layer_slot >= num_layers_ || plan.num_nodes == 0u) return;
    const uint32_t BS = plan.num_nodes;
    for (uint32_t u = 0u; u < BS; ++u) {
        const uint32_t slot_u = ring_slot(u);
        if (qkv_pre_conv != nullptr && conv_channels_ > 0u) {
            std::copy_n(
                qkv_pre_conv + static_cast<size_t>(u) * conv_channels_,
                conv_channels_,
                qkv_tap_ptr(layer_slot, slot_u)
            );
        }
    }

    for (uint32_t h = 0u; h < num_heads_; ++h) {
        const float* s_anc = s_anchor_ptr(layer_slot, h);

        for (uint32_t u = 0u; u < BS; ++u) {
            const uint32_t slot_u = ring_slot(u);
            const float    dec_u  = decay_tree[u * num_heads_ + h];
            *decay_ptr(layer_slot, slot_u, h) = dec_u;

            float*       k_dst = k_ptr(layer_slot, slot_u, h);
            float*       d_dst = delta_ptr(layer_slot, slot_u, h);
            const float* k_src = k_tree    + (static_cast<size_t>(u) * num_heads_ + h) * (3u * kGdpKeyDim);
            const float* v_src = v_tree    + (static_cast<size_t>(u) * num_heads_ + h) * (3u * kGdpValDim);
            const float* b_src = beta_tree + (static_cast<size_t>(u) * num_heads_ + h) * 3u;
            std::copy_n(k_src, 3u * kGdpKeyDim, k_dst);

            const uint32_t m = plan.nodes[u].depth;
            float gamma_anc[kMaxSpecTreeDepth + 1u]{};
            float running = 1.0f;
            gamma_anc[m + 1u] = 1.0f;
            for (int s = static_cast<int>(m); s >= 0; --s) {
                const uint8_t anc_node = plan.ancestors[u][static_cast<size_t>(s)];
                running *= (*decay_ptr(layer_slot, ring_slot(anc_node), h));
                gamma_anc[static_cast<size_t>(s)] = running;
            }

            for (uint32_t p = 0u; p < 3u; ++p) {
                const float* kp = k_dst + p * kGdpKeyDim;
                const float* vp = v_src + p * kGdpValDim;
                const float  bp = b_src[p];
                float pred[kGdpValDim];

                const float g0 = gamma_anc[0];
                for (uint32_t r = 0u; r < kGdpValDim; ++r) {
                    const float* sr = s_anc + r * kGdpKeyDim;
                    float dot_sk = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        dot_sk += sr[c] * kp[c];
                    }
                    pred[r] = g0 * dot_sk;
                }

                for (uint32_t r_idx = 0u; r_idx < m; ++r_idx) {
                    const uint32_t anc_slot = ring_slot(plan.ancestors[u][r_idx]);
                    const float    g_r      = gamma_anc[r_idx + 1u];
                    const float*   k_anc    = k_ptr(layer_slot, anc_slot, h);
                    const float*   d_anc    = delta_ptr(layer_slot, anc_slot, h);
                    for (uint32_t q = 0u; q < 3u; ++q) {
                        const float* k_aq = k_anc + q * kGdpKeyDim;
                        const float* d_aq = d_anc + q * kGdpValDim;
                        float kk = 0.0f;
                        for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                            kk += k_aq[c] * kp[c];
                        }
                        const float coeff = g_r * kk;
                        for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                            pred[rv] += coeff * d_aq[rv];
                        }
                    }
                }

                for (uint32_t q = 0u; q < p; ++q) {
                    const float* k_uq = k_dst + q * kGdpKeyDim;
                    const float* d_uq = d_dst + q * kGdpValDim;
                    float kk = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        kk += k_uq[c] * kp[c];
                    }
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        pred[rv] += kk * d_uq[rv];
                    }
                }

                float* dp_out = d_dst + p * kGdpValDim;
                for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                    dp_out[rv] = (vp[rv] - pred[rv]) * bp;
                }
            }

            const float* qu = q_tree   + (static_cast<size_t>(u) * num_heads_ + h) * kGdpKeyDim;
            float*       ou = out_tree + (static_cast<size_t>(u) * num_heads_ + h) * kGdpValDim;
            const float  g0 = gamma_anc[0];
            for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                const float* sr = s_anc + rv * kGdpKeyDim;
                float dot_sq = 0.0f;
                for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                    dot_sq += sr[c] * qu[c];
                }
                ou[rv] = g0 * dot_sq;
            }
            for (uint32_t r_idx = 0u; r_idx <= m; ++r_idx) {
                const uint32_t anc_slot = ring_slot(plan.ancestors[u][r_idx]);
                const float    g_r      = gamma_anc[r_idx + 1u];
                const float*   k_anc    = k_ptr(layer_slot, anc_slot, h);
                const float*   d_anc    = delta_ptr(layer_slot, anc_slot, h);
                for (uint32_t q = 0u; q < 3u; ++q) {
                    const float* k_aq = k_anc + q * kGdpKeyDim;
                    const float* d_aq = d_anc + q * kGdpValDim;
                    float kq = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        kq += k_aq[c] * qu[c];
                    }
                    const float coeff = g_r * kq;
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        ou[rv] += coeff * d_aq[rv];
                    }
                }
            }
        }
    }
    has_uncommitted_tree_ = true;
}

void GdpStateRingRollbackManager::commit_accepted_path(
    const uint8_t* nodes,
    size_t         count
) noexcept {
    if (nodes == nullptr || count == 0u) {
        rollback_to_anchor();
        return;
    }
    const size_t K_acc = std::min<size_t>(count, kMaxSpecTreeDepth);

    for (uint32_t l = 0u; l < num_layers_; ++l) {
        for (uint32_t h = 0u; h < num_heads_; ++h) {
            float gamma_post[kMaxSpecTreeDepth + 1u]{};
            float running = 1.0f;
            gamma_post[K_acc] = 1.0f;
            for (int idx = static_cast<int>(K_acc) - 1; idx >= 0; --idx) {
                const uint32_t sl = ring_slot(nodes[static_cast<size_t>(idx)]);
                running *= (*decay_ptr(l, sl, h));
                gamma_post[static_cast<size_t>(idx)] = running;
            }

            float* s_anc = s_anchor_ptr(l, h);
            const float g0 = gamma_post[0];
            for (uint32_t i = 0u; i < kGdpValDim * kGdpKeyDim; ++i) {
                s_anc[i] *= g0;
            }

            for (size_t idx = 0u; idx < K_acc; ++idx) {
                const uint32_t sl  = ring_slot(nodes[idx]);
                const float    g_r = gamma_post[idx + 1u];
                const float*   ka  = k_ptr(l, sl, h);
                const float*   da  = delta_ptr(l, sl, h);
                for (uint32_t q = 0u; q < 3u; ++q) {
                    const float* kq = ka + q * kGdpKeyDim;
                    const float* dq = da + q * kGdpValDim;
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        const float scaled_d = g_r * dq[rv];
                        float* sr = s_anc + rv * kGdpKeyDim;
                        for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                            sr[c] += scaled_d * kq[c];
                        }
                    }
                }
            }
        }

        if (conv_channels_ > 0u) {
            float* conv = conv_anchor_.data() + static_cast<size_t>(l) * conv_channels_ * 3u;
            for (size_t idx = 0u; idx < K_acc; ++idx) {
                const float* tap = qkv_tap_ptr(l, ring_slot(nodes[idx]));
                for (uint32_t ch = 0u; ch < conv_channels_; ++ch) {
                    float* c3 = conv + static_cast<size_t>(ch) * 3u;
                    c3[0] = c3[1];
                    c3[1] = c3[2];
                    c3[2] = tap[ch];
                }
            }
        }
    }

    ring_base_ = (ring_base_ + static_cast<uint32_t>(K_acc)) % kMaxSpecTreeNodes;
    has_uncommitted_tree_ = false;
}

void GdpStateRingRollbackManager::commit_accepted_path(
    const std::vector<uint32_t>& accepted_nodes
) noexcept {
    uint8_t buf[kMaxSpecTreeDepth]{};
    const size_t n = std::min<size_t>(accepted_nodes.size(), kMaxSpecTreeDepth);
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = static_cast<uint8_t>(accepted_nodes[i]);
    }
    commit_accepted_path(buf, n);
}

void GdpStateRingRollbackManager::commit_from_verify_packet(
    const OnGpuVerifyPacket& pkt
) noexcept {
    const size_t path_len = std::min<size_t>(static_cast<size_t>(pkt.accepted_len) + 1u, kMaxSpecTreeDepth);
    commit_accepted_path(pkt.accepted_tree_nodes, path_len);
}

// -----------------------------------------------------------------------------
// 4. `OnGpuSpecVerifier` (`Philox4x32_10` + 64 B `OnGpuVerifyPacket`)
// -----------------------------------------------------------------------------
namespace {

void compute_target_probs(
    const float*             logits_row,
    size_t                   vocab_size,
    const OnGpuVerifyConfig& cfg,
    std::vector<float>&      out_probs
) {
    out_probs.assign(vocab_size, 0.0f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t v = 0u; v < vocab_size; ++v) {
        if (std::isfinite(logits_row[v])) {
            max_l = std::max(max_l, logits_row[v]);
        }
    }
    if (!std::isfinite(max_l)) {
        out_probs[0] = 1.0f;
        return;
    }

    const float cut_logit = (cfg.min_p > 0.0f && cfg.min_p < 1.0f)
        ? (max_l + cfg.temperature * std::log(cfg.min_p))
        : ((cfg.min_p >= 1.0f) ? (max_l - 1e-6f) : -std::numeric_limits<float>::infinity());

    std::vector<size_t> active;
    active.reserve(256u);
    const float inv_t = 1.0f / std::max(cfg.temperature, 1e-6f);
    for (size_t v = 0u; v < vocab_size; ++v) {
        const float lv = logits_row[v];
        if (std::isfinite(lv) && lv >= cut_logit) {
            active.push_back(v);
        }
    }
    if (active.empty()) {
        for (size_t v = 0u; v < vocab_size; ++v) {
            if (logits_row[v] == max_l) {
                out_probs[v] = 1.0f;
                return;
            }
        }
        out_probs[0] = 1.0f;
        return;
    }

    if ((cfg.top_k > 0u && active.size() > cfg.top_k) || (cfg.top_p > 0.0f && cfg.top_p < 1.0f)) {
        std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
            if (logits_row[a] != logits_row[b]) return logits_row[a] > logits_row[b];
            return a < b;
        });
        if (cfg.top_k > 0u && active.size() > cfg.top_k) {
            active.resize(cfg.top_k);
        }
    }

    double sum_p = 0.0;
    for (size_t v : active) {
        const float p = std::exp((logits_row[v] - max_l) * inv_t);
        out_probs[v] = p;
        sum_p += static_cast<double>(p);
    }

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && sum_p > 0.0) {
        double cum = 0.0;
        size_t keep = active.size();
        for (size_t i = 0u; i < active.size(); ++i) {
            cum += static_cast<double>(out_probs[active[i]]) / sum_p;
            if (cum >= static_cast<double>(cfg.top_p)) {
                keep = i + 1u;
                break;
            }
        }
        for (size_t i = keep; i < active.size(); ++i) {
            out_probs[active[i]] = 0.0f;
        }
        active.resize(keep);
        sum_p = 0.0;
        for (size_t v : active) sum_p += static_cast<double>(out_probs[v]);
    }

    if (sum_p > 0.0) {
        const float inv_sum = static_cast<float>(1.0 / sum_p);
        for (size_t v : active) {
            out_probs[v] *= inv_sum;
        }
    } else {
        out_probs[active[0]] = 1.0f;
    }
}

int32_t sample_categorical(const std::vector<float>& probs, float u) noexcept {
    double acc = 0.0;
    int32_t last_nonzero = 0;
    for (size_t v = 0u; v < probs.size(); ++v) {
        if (probs[v] > 0.0f) {
            last_nonzero = static_cast<int32_t>(v);
            acc += static_cast<double>(probs[v]);
            if (static_cast<double>(u) < acc) {
                return static_cast<int32_t>(v);
            }
        }
    }
    return last_nonzero;
}

} // namespace

OnGpuVerifyPacket OnGpuSpecVerifier::verify_tree(
    const SpecTreePlan&                                     plan,
    const float*                                            target_logits,
    size_t                                                  vocab_size,
    const std::array<DraftNodeProposal, kMaxSpecTreeNodes>* draft_dists,
    const OnGpuVerifyConfig&                                cfg
) const {
    OnGpuVerifyPacket pkt{};
    std::fill_n(pkt.accepted_tokens, 6u, -1);
    std::fill_n(pkt.accepted_tree_nodes, 8u, uint8_t{0});
    pkt.bonus_token = -1;

    if (plan.num_nodes == 0u || target_logits == nullptr || vocab_size == 0u) {
        return pkt;
    }

    const bool stochastic = (cfg.temperature > 0.0f);
    if (stochastic) pkt.flags |= kVerifyFlagStochastic;

    uint32_t cur = 0u;
    pkt.accepted_tree_nodes[0] = 0u;

    std::vector<float> p_target;
    std::vector<float> p_res;

    while (true) {
        const float* logits_row = target_logits + static_cast<size_t>(cur) * vocab_size;

        std::vector<uint32_t> children;
        for (uint32_t u = cur + 1u; u < plan.num_nodes; ++u) {
            if (plan.nodes[u].parent_idx == static_cast<int32_t>(cur)) {
                children.push_back(u);
            }
        }

        if (!stochastic) {
            int32_t best_tok = 0;
            float   best_val = -std::numeric_limits<float>::infinity();
            for (size_t v = 0u; v < vocab_size; ++v) {
                if (std::isfinite(logits_row[v]) && logits_row[v] > best_val) {
                    best_val = logits_row[v];
                    best_tok = static_cast<int32_t>(v);
                }
            }

            if (pkt.accepted_len < 5u && !children.empty()) {
                bool matched = false;
                for (uint32_t c : children) {
                    if (plan.nodes[c].token_id == best_tok) {
                        pkt.accepted_tokens[pkt.accepted_len] = best_tok;
                        pkt.accepted_tree_nodes[pkt.accepted_len + 1u] = static_cast<uint8_t>(c);
                        pkt.accepted_conf_sum += plan.nodes[c].cumulative_conf;
                        ++pkt.accepted_len;
                        if (!plan.nodes[c].is_primary_chain) {
                            pkt.flags |= kVerifyFlagTreeForkPicked;
                        }
                        cur = c;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }

            pkt.bonus_token = best_tok;
            break;
        }

        // Lossless SpecInfer verification (`temperature > 0, min_p = 0.005`)
        compute_target_probs(logits_row, vocab_size, cfg, p_target);
        p_res = p_target;

        bool accepted_child = false;
        if (pkt.accepted_len < 5u && !children.empty()) {
            for (size_t idx = 0u; idx < children.size(); ++idx) {
                const uint32_t c   = children[idx];
                const int32_t  t_c = plan.nodes[c].token_id;
                const bool     has_q = (draft_dists != nullptr && (*draft_dists)[c].num_entries > 0u);

                float q_tc = 0.0f;
                if (has_q) {
                    const auto& qd = (*draft_dists)[c];
                    for (uint32_t j = 0u; j < qd.num_entries; ++j) {
                        if (qd.token_ids[j] == t_c) {
                            q_tc = qd.probs[j];
                            break;
                        }
                    }
                } else {
                    q_tc = 1.0f;
                }

                const float p_tc = (t_c >= 0 && static_cast<size_t>(t_c) < vocab_size)
                    ? p_res[static_cast<size_t>(t_c)]
                    : 0.0f;
                const float u = Philox4x32_10::uniform_f32(
                    cfg.seed, cfg.counter, static_cast<uint32_t>(cur * 16u + idx * 4u)
                );

                if (q_tc > 0.0f && u * q_tc < p_tc) {
                    pkt.accepted_tokens[pkt.accepted_len] = t_c;
                    pkt.accepted_tree_nodes[pkt.accepted_len + 1u] = static_cast<uint8_t>(c);
                    pkt.accepted_conf_sum += plan.nodes[c].cumulative_conf;
                    ++pkt.accepted_len;
                    if (!plan.nodes[c].is_primary_chain) {
                        pkt.flags |= kVerifyFlagTreeForkPicked;
                    }
                    cur = c;
                    accepted_child = true;
                    break;
                }

                // Subtract rejected draft distribution q_c from residual p_res
                if (has_q) {
                    const auto& qd = (*draft_dists)[c];
                    for (uint32_t j = 0u; j < qd.num_entries; ++j) {
                        const int32_t tid = qd.token_ids[j];
                        if (tid >= 0 && static_cast<size_t>(tid) < vocab_size) {
                            p_res[static_cast<size_t>(tid)] =
                                std::max(0.0f, p_res[static_cast<size_t>(tid)] - qd.probs[j]);
                        }
                    }
                } else if (t_c >= 0 && static_cast<size_t>(t_c) < vocab_size) {
                    p_res[static_cast<size_t>(t_c)] = 0.0f;
                }

                double rem_sum = 0.0;
                for (float pv : p_res) rem_sum += static_cast<double>(pv);
                if (rem_sum > 1e-12) {
                    const float inv_rem = static_cast<float>(1.0 / rem_sum);
                    for (float& pv : p_res) pv *= inv_rem;
                } else {
                    p_res = p_target;
                }
            }
        }

        if (accepted_child) continue;

        const float u_bonus = Philox4x32_10::uniform_f32(
            cfg.seed, cfg.counter, static_cast<uint32_t>(cur * 16u + 15u)
        );
        pkt.bonus_token = sample_categorical(p_res, u_bonus);
        break;
    }

    if (pkt.accepted_len == 5u) {
        pkt.flags |= kVerifyFlagAllAccepted;
    }
    return pkt;
}

// -----------------------------------------------------------------------------
// 5. `AdaptiveBatchDraftPolicy` & `Dmtp5ConditionalGraphDrafter`
// -----------------------------------------------------------------------------
void AdaptiveBatchDraftPolicy::observe_outcome(
    uint32_t slot_id,
    bool     used_lookup_skip,
    uint32_t drafted,
    uint32_t accepted,
    double   round_ms
) noexcept {
    (void)round_ms;
    ++total_windows;
    const uint32_t acc = std::min(accepted, drafted);
    const double   rate = (drafted > 0u)
        ? (static_cast<double>(acc) / static_cast<double>(drafted))
        : 0.0;

    constexpr double kAlpha = 0.12;
    if (used_lookup_skip) {
        ++lookup_skipped_windows;
        lookup_drafts_proposed += drafted;
        lookup_drafts_accepted += acc;
        if (drafted > 0u) {
            lookup_accept_ema = (1.0 - kAlpha) * lookup_accept_ema + kAlpha * rate;
        }
    } else {
        ++mtp_windows;
        total_drafts_proposed += drafted;
        total_drafts_accepted += acc;
        if (drafted > 0u) {
            mtp_accept_ema = (1.0 - kAlpha) * mtp_accept_ema + kAlpha * rate;
        }
    }

    if (slot_id < kMaxRunningSlots) {
        const double eff_rate = used_lookup_skip ? lookup_accept_ema : mtp_accept_ema;
        uint32_t cap = 5u;
        if (eff_rate < 0.35) cap = 2u;
        else if (eff_rate < 0.55) cap = 3u;
        else if (eff_rate < 0.72) cap = 4u;
        slot_draft_cap[slot_id] = cap;
    }
}

uint32_t AdaptiveBatchDraftPolicy::recommended_steps(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return 5u;
    return slot_draft_cap[slot_id];
}

struct Dmtp5ConditionalGraphDrafter::GraphState {
    uint32_t cond_handles[5]{1u, 0u, 0u, 0u, 0u};
#if STRATA_NC_SPEC_GPU && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaGraph_t                root_graph        = nullptr;
    cudaGraphExec_t            graph_exec        = nullptr;
    cudaGraphConditionalHandle cuda_handles[5]{};
    cudaStream_t               stream            = nullptr;
#endif
    ~GraphState() {
#if STRATA_NC_SPEC_GPU && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if (graph_exec != nullptr) { (void)cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (root_graph != nullptr) { (void)cudaGraphDestroy(root_graph); root_graph = nullptr; }
#endif
    }
};

Dmtp5ConditionalGraphDrafter::Dmtp5ConditionalGraphDrafter()
    : graph_state_(std::make_unique<GraphState>()),
      pinned_out_(std::make_unique<PinnedDraftOutput>()) {}

Dmtp5ConditionalGraphDrafter::~Dmtp5ConditionalGraphDrafter() = default;
Dmtp5ConditionalGraphDrafter::Dmtp5ConditionalGraphDrafter(Dmtp5ConditionalGraphDrafter&&) noexcept = default;
Dmtp5ConditionalGraphDrafter& Dmtp5ConditionalGraphDrafter::operator=(Dmtp5ConditionalGraphDrafter&&) noexcept = default;

bool Dmtp5ConditionalGraphDrafter::init_synthetic(
    const Dmtp5DrafterConfig&  cfg,
    DynamicDraftScreeningHead* screen_head,
    uint64_t                   seed
) {
    if (cfg.dim == 0u || (cfg.dim % kMxfp4BlockWeights) != 0u ||
        cfg.lora_rank == 0u || (cfg.lora_rank % kMxfp4BlockWeights) != 0u) {
        return false;
    }

    const uint32_t D = cfg.dim;
    const uint32_t R = cfg.lora_rank;

    auto det_val = [&](uint64_t idx) -> float {
        const uint32_t bits = Philox4x32_10::generate(seed, idx, 77u)[0];
        const float u = static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
        return (u - 0.5f) * 0.25f;
    };

    std::vector<float> p1_fp32(static_cast<size_t>(D) * D, 0.0f);
    for (uint32_t i = 0u; i < D; ++i) {
        p1_fp32[static_cast<size_t>(i) * D + i] = 0.85f;
        p1_fp32[static_cast<size_t>(i) * D + ((i + 1u) % D)] += det_val(i);
    }

    std::vector<uint8_t> p1_w(static_cast<size_t>(D) * (D / 2u));
    std::vector<uint8_t> p1_s(static_cast<size_t>(D) * (D / kMxfp4BlockWeights));
    quantize_fp32_to_mxfp4_planar(p1_fp32.data(), D, D, p1_w.data(), p1_s.data());

    std::vector<float> la_fp32(static_cast<size_t>(4u) * D * R, 0.0f);
    std::vector<float> lb_fp32(static_cast<size_t>(4u) * R * D, 0.0f);
    std::vector<float> pos_emb(static_cast<size_t>(4u) * D, 0.0f);
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t r = 0u; r < R; ++r) {
            la_fp32[(static_cast<size_t>(s) * D + (r % D)) * R + r] = 0.20f;
            lb_fp32[(static_cast<size_t>(s) * R + r) * D + (r % D)] = 0.20f;
        }
        for (uint32_t d = 0u; d < D; ++d) {
            pos_emb[static_cast<size_t>(s) * D + d] = det_val(10000ull + s * D + d) * 0.1f;
        }
    }

    std::vector<uint8_t> la_w(static_cast<size_t>(4u) * D * (R / 2u));
    std::vector<uint8_t> la_s(static_cast<size_t>(4u) * D * (R / kMxfp4BlockWeights));
    std::vector<uint8_t> lb_w(static_cast<size_t>(4u) * R * (D / 2u));
    std::vector<uint8_t> lb_s(static_cast<size_t>(4u) * R * (D / kMxfp4BlockWeights));
    quantize_fp32_to_mxfp4_planar(la_fp32.data(), 4u * D, R, la_w.data(), la_s.data());
    quantize_fp32_to_mxfp4_planar(lb_fp32.data(), 4u * R, D, lb_w.data(), lb_s.data());

    return init_with_mxfp4_weights(
        cfg,
        screen_head,
        p1_w.data(),
        p1_s.data(),
        la_w.data(),
        la_s.data(),
        lb_w.data(),
        lb_s.data(),
        pos_emb.data()
    );
}

bool Dmtp5ConditionalGraphDrafter::init_with_mxfp4_weights(
    const Dmtp5DrafterConfig&  cfg,
    DynamicDraftScreeningHead* screen_head,
    const uint8_t*             pass1_w_e2m1,
    const uint8_t*             pass1_s_ue8m0,
    const uint8_t*             lora_a_e2m1,
    const uint8_t*             lora_a_ue8m0,
    const uint8_t*             lora_b_e2m1,
    const uint8_t*             lora_b_ue8m0,
    const float*               slot_pos_emb
) {
    if (cfg.dim == 0u || (cfg.dim % kMxfp4BlockWeights) != 0u ||
        cfg.lora_rank == 0u || (cfg.lora_rank % kMxfp4BlockWeights) != 0u ||
        pass1_w_e2m1 == nullptr || pass1_s_ue8m0 == nullptr) {
        return false;
    }

    cfg_         = cfg;
    screen_head_ = screen_head;

    const uint32_t D = cfg_.dim;
    const uint32_t R = cfg_.lora_rank;

    pass1_w_e2m1_.assign(pass1_w_e2m1, pass1_w_e2m1 + static_cast<size_t>(D) * (D / 2u));
    pass1_s_ue8m0_.assign(pass1_s_ue8m0, pass1_s_ue8m0 + static_cast<size_t>(D) * (D / kMxfp4BlockWeights));

    const size_t la_w_sz = static_cast<size_t>(4u) * D * (R / 2u);
    const size_t la_s_sz = static_cast<size_t>(4u) * D * (R / kMxfp4BlockWeights);
    const size_t lb_w_sz = static_cast<size_t>(4u) * R * (D / 2u);
    const size_t lb_s_sz = static_cast<size_t>(4u) * R * (D / kMxfp4BlockWeights);

    if (lora_a_e2m1 != nullptr && lora_a_ue8m0 != nullptr) {
        lora_a_e2m1_.assign(lora_a_e2m1, lora_a_e2m1 + la_w_sz);
        lora_a_ue8m0_.assign(lora_a_ue8m0, lora_a_ue8m0 + la_s_sz);
    } else {
        lora_a_e2m1_.assign(la_w_sz, 0u);
        lora_a_ue8m0_.assign(la_s_sz, 127u);
    }

    if (lora_b_e2m1 != nullptr && lora_b_ue8m0 != nullptr) {
        lora_b_e2m1_.assign(lora_b_e2m1, lora_b_e2m1 + lb_w_sz);
        lora_b_ue8m0_.assign(lora_b_ue8m0, lora_b_ue8m0 + lb_s_sz);
    } else {
        lora_b_e2m1_.assign(lb_w_sz, 0u);
        lora_b_ue8m0_.assign(lb_s_sz, 127u);
    }

    if (slot_pos_emb != nullptr) {
        slot_pos_emb_.assign(slot_pos_emb, slot_pos_emb + static_cast<size_t>(4u) * D);
    } else {
        slot_pos_emb_.assign(static_cast<size_t>(4u) * D, 0.0f);
    }

    litetree_proj_.assign(static_cast<size_t>(D) * cfg_.litetree_proj_dim, 0.0f);
    for (uint32_t d = 0u; d < std::min(D, cfg_.litetree_proj_dim); ++d) {
        litetree_proj_[static_cast<size_t>(d) * cfg_.litetree_proj_dim + d] = 1.0f;
    }

    // Single fixed working graph arena shared across C1..C8 slots
    const size_t ring_floats = static_cast<size_t>(std::max(1u, cfg_.mtp_window)) * 32u;
    working_kv_ring_.assign(ring_floats, 0.0f);
    working_h_cur_.assign(D, 0.0f);
    working_h_next_.assign(D, 0.0f);
    working_logits_.assign(screen_head_ ? screen_head_->active_rows() : 0u, 0.0f);

    for (auto& sl : slot_stores_) {
        sl.allocated = false;
        sl.cursor    = 0u;
        sl.filled    = 0u;
        sl.kv_ring.clear();
        sl.deferred_tokens.clear();
        sl.deferred_hidden.clear();
    }
    active_slot_id_   = 0u;
    cond_graph_ready_ = true;
    graph_launches_   = 0u;
    lookup_skips_     = 0u;
    policy_           = AdaptiveBatchDraftPolicy{};
    return true;
}

void Dmtp5ConditionalGraphDrafter::reset() noexcept {
    for (auto& sl : slot_stores_) {
        sl.cursor = 0u;
        sl.filled = 0u;
        if (sl.allocated) {
            std::fill(sl.kv_ring.begin(), sl.kv_ring.end(), 0.0f);
        }
        sl.deferred_tokens.clear();
        sl.deferred_hidden.clear();
    }
    std::fill(working_kv_ring_.begin(), working_kv_ring_.end(), 0.0f);
    std::fill(working_h_cur_.begin(), working_h_cur_.end(), 0.0f);
    std::fill(working_h_next_.begin(), working_h_next_.end(), 0.0f);
    active_slot_id_ = 0u;
}

uintptr_t Dmtp5ConditionalGraphDrafter::fixed_working_graph_address() const noexcept {
    return reinterpret_cast<uintptr_t>(working_kv_ring_.data());
}

bool Dmtp5ConditionalGraphDrafter::is_slot_allocated(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return false;
    return slot_stores_[slot_id].allocated;
}

bool Dmtp5ConditionalGraphDrafter::ensure_slot_allocated(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return false;
    auto& sl = slot_stores_[slot_id];
    if (!sl.allocated) {
        sl.kv_ring.assign(working_kv_ring_.size(), 0.0f);
        sl.cursor    = 0u;
        sl.filled    = 0u;
        sl.allocated = true;
    }
    return true;
}

void Dmtp5ConditionalGraphDrafter::sync_slot_into_working_arena(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return;
    auto& sl = slot_stores_[slot_id];
    if (sl.allocated && sl.kv_ring.size() == working_kv_ring_.size()) {
        std::copy(sl.kv_ring.begin(), sl.kv_ring.end(), working_kv_ring_.begin());
    } else {
        std::fill(working_kv_ring_.begin(), working_kv_ring_.end(), 0.0f);
    }
    active_slot_id_ = slot_id;
}

void Dmtp5ConditionalGraphDrafter::sync_working_arena_back_to_slot(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return;
    if (ensure_slot_allocated(slot_id)) {
        std::copy(working_kv_ring_.begin(), working_kv_ring_.end(), slot_stores_[slot_id].kv_ring.begin());
    }
}

bool Dmtp5ConditionalGraphDrafter::bind_slot_store(uint32_t slot_id, bool lazy) {
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots) return false;
    if (!lazy) {
        if (!ensure_slot_allocated(slot_id)) return false;
    }
    if (active_slot_id_ != slot_id && active_slot_id_ < kMaxRunningSlots &&
        slot_stores_[active_slot_id_].allocated) {
        sync_working_arena_back_to_slot(active_slot_id_);
    }
    sync_slot_into_working_arena(slot_id);
    return true;
}

bool Dmtp5ConditionalGraphDrafter::defer_catchup_rows(
    uint32_t       slot_id,
    const int32_t* token_ids,
    const float*   hidden_rows,
    size_t         count
) {
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots || count == 0u ||
        token_ids == nullptr || hidden_rows == nullptr) {
        return false;
    }
    auto& sl = slot_stores_[slot_id];
    sl.deferred_tokens.insert(sl.deferred_tokens.end(), token_ids, token_ids + count);
    sl.deferred_hidden.insert(
        sl.deferred_hidden.end(),
        hidden_rows,
        hidden_rows + count * static_cast<size_t>(cfg_.dim)
    );
    return true;
}

size_t Dmtp5ConditionalGraphDrafter::deferred_catchup_count(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return 0u;
    return slot_stores_[slot_id].deferred_tokens.size();
}

bool Dmtp5ConditionalGraphDrafter::flush_deferred_catchup(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return false;
    auto& sl = slot_stores_[slot_id];
    if (sl.deferred_tokens.empty()) return true;
    if (!ensure_slot_allocated(slot_id)) return false;

    const uint32_t ring_cap = std::max(1u, cfg_.mtp_window);
    const size_t   stride   = 32u;
    const size_t   D        = cfg_.dim;

    for (size_t i = 0u; i < sl.deferred_tokens.size(); ++i) {
        const float* row = sl.deferred_hidden.data() + i * D;
        float* dst = sl.kv_ring.data() + static_cast<size_t>(sl.cursor) * stride;
        const size_t copy_n = std::min(stride, D);
        for (size_t c = 0u; c < copy_n; ++c) {
            dst[c] = row[c] + 0.001f * static_cast<float>(sl.deferred_tokens[i] & 0xFF);
        }
        sl.cursor = (sl.cursor + 1u) % ring_cap;
        if (sl.filled < ring_cap) ++sl.filled;
    }

    sl.deferred_tokens.clear();
    sl.deferred_hidden.clear();
    if (active_slot_id_ == slot_id) {
        sync_slot_into_working_arena(slot_id);
    }
    return true;
}

bool Dmtp5ConditionalGraphDrafter::find_prompt_lookup_match(
    const int32_t*        history,
    size_t                n,
    uint32_t              ngram_len,
    uint32_t              max_drafts,
    std::vector<int32_t>& out_drafts
) {
    out_drafts.clear();
    if (history == nullptr || ngram_len == 0u || max_drafts == 0u || n <= static_cast<size_t>(ngram_len)) {
        return false;
    }

    const size_t suffix_start = n - ngram_len;
    // Scan backward from most recent valid match start (`suffix_start - 1`) down to 0
    for (size_t pos = suffix_start; pos > 0u; --pos) {
        const size_t start = pos - 1u;
        bool match = true;
        for (size_t k = 0u; k < ngram_len; ++k) {
            if (history[start + k] != history[suffix_start + k]) {
                match = false;
                break;
            }
        }
        if (match) {
            const size_t avail = suffix_start - start;
            const size_t take  = std::min<size_t>(max_drafts, std::min<size_t>(avail, n - (start + ngram_len)));
            if (take == 0u) continue;
            out_drafts.reserve(take);
            for (size_t j = 0u; j < take; ++j) {
                out_drafts.push_back(history[start + ngram_len + j]);
            }
            return true;
        }
    }
    return false;
}

void Dmtp5ConditionalGraphDrafter::run_device_conditional_step(
    uint32_t     step_idx,
    const float* in_h,
    int32_t      in_tok,
    float*       out_h,
    float&       cum_conf_io
) {
    const uint32_t D = cfg_.dim;
    const uint32_t R = cfg_.lora_rank;
    const size_t   p1_w_stride = D / 2u;
    const size_t   p1_s_stride = D / kMxfp4BlockWeights;

    // 1. Base MXFP4 projection (`Pass 1` exact `mtp_layers.0`)
    for (uint32_t d = 0u; d < D; ++d) {
        float y = mxfp4_row_dot_fp32(
            pass1_w_e2m1_.data()  + static_cast<size_t>(d) * p1_w_stride,
            pass1_s_ue8m0_.data() + static_cast<size_t>(d) * p1_s_stride,
            in_h,
            D
        );
        // Deterministic token conditioning residual
        if (in_tok >= 0) {
            const uint32_t bucket = static_cast<uint32_t>(in_tok) % D;
            if (d == bucket) {
                y += 0.15f;
            }
        }
        out_h[d] = y;
    }

    // 2. For Pass-2 steps (1..4), add `slot_pos_emb` + rank-64 LoRA continuation delta
    if (step_idx >= 1u && step_idx <= 4u) {
        const uint32_t s = step_idx - 1u;
        const uint8_t* la_w = lora_a_e2m1_.data()  + static_cast<size_t>(s) * D * (R / 2u);
        const uint8_t* la_s = lora_a_ue8m0_.data() + static_cast<size_t>(s) * D * (R / kMxfp4BlockWeights);
        const uint8_t* lb_w = lora_b_e2m1_.data()  + static_cast<size_t>(s) * R * (D / 2u);
        const uint8_t* lb_s = lora_b_ue8m0_.data() + static_cast<size_t>(s) * R * (D / kMxfp4BlockWeights);
        const float*   pe   = slot_pos_emb_.data() + static_cast<size_t>(s) * D;

        // Compute low-rank latent z[R] = A^T @ in_h (accumulated over R)
        std::vector<float> z_lora(R, 0.0f);
        for (uint32_t d = 0u; d < D; ++d) {
            const float x_d = in_h[d];
            const uint8_t* aw = la_w + static_cast<size_t>(d) * (R / 2u);
            const uint8_t* as = la_s + static_cast<size_t>(d) * (R / kMxfp4BlockWeights);
            for (uint32_t b = 0u; b < R / kMxfp4BlockWeights; ++b) {
                const float hsc = std::ldexp(1.0f, static_cast<int>(as[b]) - 128);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t byte_v = aw[b * 16u + j];
                    z_lora[b * 32u + 2u * j + 0u] +=
                        x_d * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[byte_v & 0x0Fu]);
                    z_lora[b * 32u + 2u * j + 1u] +=
                        x_d * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[(byte_v >> 4) & 0x0Fu]);
                }
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const float zr = z_lora[r];
            const uint8_t* bw = lb_w + static_cast<size_t>(r) * (D / 2u);
            const uint8_t* bs = lb_s + static_cast<size_t>(r) * (D / kMxfp4BlockWeights);
            for (uint32_t b = 0u; b < D / kMxfp4BlockWeights; ++b) {
                const float hsc = std::ldexp(1.0f, static_cast<int>(bs[b]) - 128);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t byte_v = bw[b * 16u + j];
                    out_h[b * 32u + 2u * j + 0u] +=
                        zr * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[byte_v & 0x0Fu]);
                    out_h[b * 32u + 2u * j + 1u] +=
                        zr * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[(byte_v >> 4) & 0x0Fu]);
                }
            }
        }
        for (uint32_t d = 0u; d < D; ++d) {
            out_h[d] += pe[d];
        }
    }

    // RMS-normalize out_h before screening head projection
    double mean_sq = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        mean_sq += static_cast<double>(out_h[d]) * static_cast<double>(out_h[d]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(mean_sq / D) + 1e-5f);
    for (uint32_t d = 0u; d < D; ++d) {
        out_h[d] *= inv_rms;
    }

    // Write compact tap into shared working KV ring
    if (!working_kv_ring_.empty()) {
        const size_t copy_n = std::min<size_t>(32u, D);
        const size_t slot_off = (static_cast<size_t>(step_idx) * 32u) % working_kv_ring_.size();
        for (size_t c = 0u; c < copy_n && (slot_off + c) < working_kv_ring_.size(); ++c) {
            working_kv_ring_[slot_off + c] = out_h[c];
        }
    }

    int32_t top2_ids[2]{0, 1};
    float   top2_logits[2]{0.0f, -1.0f};
    float   top2_probs[2]{0.5f, 0.5f};
    float   ent = 0.0f;

    if (screen_head_ != nullptr && screen_head_->ready()) {
        (void)screen_head_->project_top_k(out_h, 2u, top2_ids, top2_logits, top2_probs, &ent, 1.0f);
    }

    cum_conf_io *= std::max(0.0f, std::min(1.0f, top2_probs[0]));

    pinned_out_->probs[step_idx]     = top2_probs[0];
    pinned_out_->entropies[step_idx] = ent;
    pinned_out_->cum_conf[step_idx]  = cum_conf_io;

    pinned_out_->runner_up_tokens[step_idx] = top2_ids[1];
    pinned_out_->runner_up_delta_lp[step_idx] =
        std::log(std::max(top2_probs[1], 1e-9f)) - std::log(std::max(top2_probs[0], 1e-9f));
    pinned_out_->runner_up_bilinear[step_idx] = std::tanh(top2_logits[1] * 0.1f);

    if (step_idx + 1u < 5u) {
        const float device_cum_th = kDeviceCutoffScale * cfg_.dcut_min_cum_conf;
        const bool keep_next = (cum_conf_io >= device_cum_th) && (ent <= cfg_.dcut_entropy_thresh);
        graph_state_->cond_handles[step_idx + 1u] = keep_next ? 1u : 0u;
        if (keep_next) {
            pinned_out_->cond_handles_mask |= (1u << (step_idx + 1u));
        } else {
            pinned_out_->cond_handles_mask &= ~(1u << (step_idx + 1u));
            pinned_out_->tokens[step_idx + 1u] = -2;
        }
    }

    std::atomic_thread_fence(std::memory_order_release);
    // Publish token ID last so SpinWait sees a fully initialized step slot
    pinned_out_->tokens[step_idx] = top2_ids[0];
    pinned_out_->device_steps_executed = step_idx + 1u;
}

bool Dmtp5ConditionalGraphDrafter::launch_conditional_graph(
    uint32_t     slot_id,
    int32_t      anchor_token,
    const float* h_target,
    uint32_t     max_steps
) {
    if (!cond_graph_ready_ || h_target == nullptr || slot_id >= cfg_.num_slots) return false;
    if (!bind_slot_store(slot_id, /*lazy=*/false)) return false;
    (void)flush_deferred_catchup(slot_id);

    const uint32_t steps_cap = std::clamp(max_steps, 1u, 5u);
    for (uint32_t j = 0u; j < 5u; ++j) {
        pinned_out_->tokens[j]             = -1;
        pinned_out_->probs[j]              = 0.0f;
        pinned_out_->entropies[j]          = 0.0f;
        pinned_out_->cum_conf[j]           = 0.0f;
        pinned_out_->runner_up_tokens[j]   = -1;
        pinned_out_->runner_up_delta_lp[j] = 0.0f;
        pinned_out_->runner_up_bilinear[j] = 0.0f;
        graph_state_->cond_handles[j]      = (j == 0u) ? 1u : 0u;
    }
    pinned_out_->device_steps_executed = 0u;
    pinned_out_->cond_handles_mask     = 1u;
    pinned_out_->done_flag             = 0u;
    std::atomic_thread_fence(std::memory_order_release);

    std::copy_n(h_target, cfg_.dim, working_h_cur_.begin());
    int32_t cur_tok  = anchor_token;
    float   cum_conf = 1.0f;

    // Single-launch Conditional Graph execution:
    //   step 0 -> IF cond[1] step 1 -> IF cond[2] step 2 -> IF cond[3] step 3 -> IF cond[4] step 4
    for (uint32_t step = 0u; step < steps_cap; ++step) {
        if (step > 0u && graph_state_->cond_handles[step] == 0u) {
            break;
        }
        run_device_conditional_step(
            step, working_h_cur_.data(), cur_tok, working_h_next_.data(), cum_conf
        );
        std::swap(working_h_cur_, working_h_next_);
        cur_tok = pinned_out_->tokens[step];
    }

    pinned_out_->done_flag = 1u;
    std::atomic_thread_fence(std::memory_order_release);
    ++graph_launches_;
    sync_working_arena_back_to_slot(slot_id);
    return true;
}

bool Dmtp5ConditionalGraphDrafter::SpinWait(uint32_t step_idx) const noexcept {
    if (step_idx >= 5u || !pinned_out_) return false;
    while (true) {
        const int32_t tok = pinned_out_->tokens[step_idx];
        if (tok >= 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
        if (tok == -2) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return false;
        }
        if (pinned_out_->done_flag != 0u && pinned_out_->tokens[step_idx] < 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return false;
        }
        STRATA_NC_CPU_PAUSE();
    }
}

bool Dmtp5ConditionalGraphDrafter::harvest_host(DraftHarvestResult& out_result) const {
    out_result = DraftHarvestResult{};
    if (!pinned_out_) return false;

    for (uint32_t j = 0u; j < 5u; ++j) {
        if (j > 0u) {
            const float prev_cum = out_result.cum_conf[j - 1u];
            const float prev_ent = out_result.entropies[j - 1u];
            if (prev_cum < cfg_.host_th || prev_ent > cfg_.dcut_entropy_thresh) {
                break;
            }
        }
        if (!SpinWait(j)) break;

        out_result.tokens[j]    = pinned_out_->tokens[j];
        out_result.probs[j]     = pinned_out_->probs[j];
        out_result.entropies[j] = pinned_out_->entropies[j];
        out_result.cum_conf[j]  = pinned_out_->cum_conf[j];
        out_result.host_waited_steps = j + 1u;
        out_result.count             = j + 1u;

        if (pinned_out_->runner_up_tokens[j] >= 0) {
            out_result.forks.push_back(RunnerUpForkCandidate{
                j + 1u,
                pinned_out_->runner_up_tokens[j],
                pinned_out_->runner_up_delta_lp[j],
                pinned_out_->runner_up_bilinear[j]
            });
        }
    }
    return out_result.count > 0u;
}

uint32_t Dmtp5ConditionalGraphDrafter::draft_more(DraftHarvestResult& out_result) const {
    if (!pinned_out_ || out_result.used_prompt_lookup) return 0u;
    std::atomic_thread_fence(std::memory_order_acquire);

    uint32_t swept = 0u;
    for (uint32_t j = out_result.count; j < 5u; ++j) {
        const int32_t tok = pinned_out_->tokens[j];
        if (tok < 0) break; // Not ready yet or stopped with -2: NEVER wait!
        const float cum = pinned_out_->cum_conf[j];
        const float ent = pinned_out_->entropies[j];
        if (cum < cfg_.cum_th || ent > cfg_.dcut_entropy_thresh) {
            break;
        }
        out_result.tokens[j]    = tok;
        out_result.probs[j]     = pinned_out_->probs[j];
        out_result.entropies[j] = ent;
        out_result.cum_conf[j]  = cum;
        out_result.count        = j + 1u;
        ++out_result.opportunistic_steps;
        ++swept;

        if (pinned_out_->runner_up_tokens[j] >= 0) {
            out_result.forks.push_back(RunnerUpForkCandidate{
                j + 1u,
                pinned_out_->runner_up_tokens[j],
                pinned_out_->runner_up_delta_lp[j],
                pinned_out_->runner_up_bilinear[j]
            });
        }
    }
    return swept;
}

bool Dmtp5ConditionalGraphDrafter::draft_for_slot(
    uint32_t            slot_id,
    int32_t             anchor_token,
    const float*        h_target,
    const int32_t*      history_tokens,
    size_t              history_len,
    DraftHarvestResult& out_result
) {
    out_result = DraftHarvestResult{};
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots) return false;

    const uint32_t policy_cap = std::clamp(policy_.recommended_steps(slot_id), 1u, 5u);

    // 1. Prompt-Lookup 8-gram Fast-Skip check
    std::vector<int32_t> lookup_toks;
    if (history_tokens != nullptr && history_len > cfg_.prompt_lookup_ngram &&
        find_prompt_lookup_match(
            history_tokens, history_len, cfg_.prompt_lookup_ngram, policy_cap, lookup_toks
        )) {
        // Still bind lazy slot store (with zero graph launch!)
        (void)bind_slot_store(slot_id, /*lazy=*/true);
        out_result.used_prompt_lookup = true;
        out_result.graph_launched     = false;
        out_result.count              = static_cast<uint32_t>(std::min<size_t>(lookup_toks.size(), 5u));
        float cum = 1.0f;
        for (uint32_t j = 0u; j < out_result.count; ++j) {
            cum *= 0.90f;
            out_result.tokens[j]    = lookup_toks[j];
            out_result.probs[j]     = 0.90f;
            out_result.entropies[j] = 0.25f;
            out_result.cum_conf[j]  = cum;
        }
        ++lookup_skips_;
        return true;
    }

    // 2. Single-launch Conditional Graph + dual-threshold host harvest
    if (!launch_conditional_graph(slot_id, anchor_token, h_target, policy_cap)) {
        return false;
    }
    (void)harvest_host(out_result);
    (void)draft_more(out_result);
    out_result.graph_launched = true;
    return out_result.count > 0u;
}

void Dmtp5ConditionalGraphDrafter::observe_verify_outcome(
    uint32_t slot_id,
    bool     used_lookup_skip,
    uint32_t drafted,
    uint32_t accepted,
    double   round_ms
) noexcept {
    policy_.observe_outcome(slot_id, used_lookup_skip, drafted, accepted, round_ms);
}

SpecTreePlan Dmtp5ConditionalGraphDrafter::build_litetree_from_harvest(
    int32_t                   committed_anchor_token,
    const DraftHarvestResult& harvest,
    const DcutPolicy&         policy
) const {
    std::array<int32_t, 5> toks{};
    std::array<float, 5>   ents{10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    std::array<float, 5>   bilin{};
    for (uint32_t j = 0u; j < std::min(harvest.count, 5u); ++j) {
        toks[j]  = harvest.tokens[j];
        ents[j]  = harvest.entropies[j];
        bilin[j] = std::log(std::max(harvest.probs[j], 1e-6f)) * 0.25f + 1.0f;
    }
    return build_dmtp5_litetree_plan(
        committed_anchor_token, toks, ents, bilin, harvest.forks, policy
    );
}

} // namespace strata::nemochonk
