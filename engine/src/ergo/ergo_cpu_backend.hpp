#include "strata/kernels/trunk_project.hpp"
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_cpu_backend.hpp - Exact FP32 CPU reference engine for Amazon-FMR/Ergo.
// Used for --cpu execution and as the ground-truth numerical parity oracle for the 12 GB CUDA engine.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "ergo_config.hpp"
#include "ergo_mxfp4.hpp"
#include "ergo_weight_store.hpp"

namespace strata::ergo {

class ErgoCpuEngine {
public:
    bool init(ErgoWeightStore* store, const ErgoRuntimeOpts& opts, std::string& err) {
        store_ = store;
        opts_ = opts;
        cfg_ = store_->config();

        if (!store_->read_final_norm(final_norm_, err)) return false;

        // Allocate hybrid KV cache (FP32 for CPU reference):
        // SWA layers use a fixed ring of local_attention_window tokens; Global layers use max_seq_len.
        const int L = cfg_.num_hidden_layers;
        const size_t kv_dim = static_cast<size_t>(cfg_.kv_dim());
        kv_k_.resize(static_cast<size_t>(L));
        kv_v_.resize(static_cast<size_t>(L));
        for (int il = 0; il < L; ++il) {
            const size_t cap = cfg_.is_swa_layer(il)
                ? static_cast<size_t>(cfg_.local_attention_window)
                : static_cast<size_t>(opts_.max_seq_len);
            kv_k_[il].assign(cap * kv_dim, 0.0f);
            kv_v_[il].assign(cap * kv_dim, 0.0f);
        }
        return true;
    }

    // Run one decode step at sequence position `pos` for `token_id`, outputting `logits` [vocab_size].
    bool forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err) {
        const int H   = cfg_.hidden_size;
        const int L   = cfg_.num_hidden_layers;
        const int Q   = cfg_.q_dim();
        const int KV  = cfg_.kv_dim();
        const int QKV = cfg_.qkv_dim();
        const int HD  = cfg_.head_dim;
        const int NH  = cfg_.num_attention_heads;
        const int NKV = cfg_.num_key_value_heads;
        const int GRP = cfg_.num_kv_groups();

        std::vector<float> x(H), cur(H), qkv(QKV), attn_out(Q), ffn_inp(H), ffn_out(H);
        if (!store_->read_token_embedding(token_id, x.data(), err)) return false;

        ErgoLayerTrunkHost trunk;
        for (int il = 0; il < L; ++il) {
            if (!store_->load_layer_trunk(il, trunk, err)) return false;

            // 1. Attention RMSNorm
            rmsnorm(x.data(), trunk.attn_norm.data(), cur.data(), H, cfg_.rms_norm_eps);

            // 2. QKV projection: [QKV, H] * [H] -> [QKV]
            bf16_gemv(trunk.wqkv_bf16.data(), cur.data(), qkv.data(), QKV, H);

            float* q_ptr = qkv.data();
            float* k_ptr = qkv.data() + Q;
            float* v_ptr = qkv.data() + Q + KV;

            // 3. Per-head Q/K RMSNorm
            for (int h = 0; h < NH; ++h) {
                rmsnorm_inplace(q_ptr + h * HD, trunk.q_norm.data(), HD, cfg_.rms_norm_eps);
            }
            for (int h = 0; h < NKV; ++h) {
                rmsnorm_inplace(k_ptr + h * HD, trunk.k_norm.data(), HD, cfg_.rms_norm_eps);
            }

            // 4. Conditional RoPE: ONLY on SWA layers; Global layers are NoPE!
            const bool is_swa = cfg_.is_swa_layer(il);
            if (is_swa) {
                apply_rope_neox(q_ptr, NH, HD, pos, cfg_.rope_theta);
                apply_rope_neox(k_ptr, NKV, HD, pos, cfg_.rope_theta);
            }

            // 5. Write K, V to cache
            const int kv_cap = is_swa ? cfg_.local_attention_window : opts_.max_seq_len;
            const int slot = is_swa ? (pos % kv_cap) : pos;
            if (slot >= kv_cap) {
                err = "Position exceeds KV cache capacity";
                return false;
            }
            std::memcpy(kv_k_[il].data() + static_cast<size_t>(slot) * KV, k_ptr, static_cast<size_t>(KV) * sizeof(float));
            std::memcpy(kv_v_[il].data() + static_cast<size_t>(slot) * KV, v_ptr, static_cast<size_t>(KV) * sizeof(float));

            // 6. GQA Attention (SWA-512 window or full Global NoPE)
            const int start_p = is_swa ? std::max(0, pos - cfg_.local_attention_window + 1) : 0;
            const int n_ctx = pos - start_p + 1;
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            std::vector<float> scores(static_cast<size_t>(n_ctx));

            for (int h = 0; h < NH; ++h) {
                const int kvh = h / GRP;
                const float* qh = q_ptr + h * HD;
                float max_s = -1e30f;
                for (int t = 0; t < n_ctx; ++t) {
                    const int p_abs = start_p + t;
                    const int s_idx = is_swa ? (p_abs % kv_cap) : p_abs;
                    const float* kh = kv_k_[il].data() + static_cast<size_t>(s_idx) * KV + kvh * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
                    scores[t] = dot * scale;
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum_e = 0.0f;
                for (int t = 0; t < n_ctx; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_e += scores[t];
                }
                const float inv_sum = 1.0f / sum_e;
                float* oh = attn_out.data() + h * HD;
                std::fill(oh, oh + HD, 0.0f);
                for (int t = 0; t < n_ctx; ++t) {
                    const float w = scores[t] * inv_sum;
                    const int p_abs = start_p + t;
                    const int s_idx = is_swa ? (p_abs % kv_cap) : p_abs;
                    const float* vh = kv_v_[il].data() + static_cast<size_t>(s_idx) * KV + kvh * HD;
                    for (int d = 0; d < HD; ++d) oh[d] += w * vh[d];
                }
            }

            // 7. Output projection + folded post-attention RMSNorm + residual gate
            bf16_gemv(trunk.wo_bf16.data(), attn_out.data(), cur.data(), H, Q);
            rmsnorm_inplace(cur.data(), trunk.post_attn_norm.data(), H, cfg_.rms_norm_eps);
            for (int i = 0; i < H; ++i) {
                ffn_inp[i] = cur[i] + x[i] * trunk.attn_resid_scale[i];
            }

            // 8. FFN RMSNorm
            rmsnorm(ffn_inp.data(), trunk.ffn_norm.data(), cur.data(), H, cfg_.rms_norm_eps);

            // 9. Dense FFN (Layer 0, streamed in chunks) OR Sparse MoE + Shared Expert (Layers 1..63)
            if (trunk.is_dense) {
                std::fill(ffn_out.begin(), ffn_out.end(), 0.0f);
                const int I_dense = cfg_.first_dense_intermediate_size;
                const int chunk = std::max(1, std::min(opts_.dense_ffn_chunk, I_dense));
                std::vector<uint16_t> up_c, dn_c;
                std::vector<float> hid(static_cast<size_t>(chunk));
                std::vector<float> part(H);
                for (int r0 = 0; r0 < I_dense; r0 += chunk) {
                    const int rc = std::min(chunk, I_dense - r0);
                    if (!store_->read_dense_ffn_chunk(il, r0, rc, up_c, dn_c, err)) return false;
                    bf16_gemv(up_c.data(), cur.data(), hid.data(), rc, H);
                    for (int i = 0; i < rc; ++i) {
                        const float v = hid[i] > 0.0f ? hid[i] : 0.0f;
                        hid[i] = v * v;  // ReLU^2
                    }
                    bf16_gemv(dn_c.data(), hid.data(), part.data(), H, rc);
                    for (int i = 0; i < H; ++i) ffn_out[i] += part[i];
                }
            } else {
                // 9a. Router: sigmoid_topk + router_bias (selection with bias, weights without bias)
                const int E = cfg_.num_experts;
                const auto [K_sel, K_den] = moe_topk_plan(cfg_);
                std::vector<float> rlogits(E), rscores(E);
                bf16_gemv(trunk.gate_kernel_bf16.data(), cur.data(), rlogits.data(), E, H);
                std::vector<int> idx(E);
                std::iota(idx.begin(), idx.end(), 0);
                for (int e = 0; e < E; ++e) {
                    rscores[e] = 1.0f / (1.0f + std::exp(-rlogits[e]));
                }
                std::partial_sort(idx.begin(), idx.begin() + K_sel, idx.end(), [&](int a, int b) {
                    return (rscores[a] + trunk.router_bias[a]) > (rscores[b] + trunk.router_bias[b]);
                });

                float w_sum = 0.0f;
                std::vector<float> topw(K_sel);
                for (int k = 0; k < K_sel; ++k) {
                    topw[k] = rscores[idx[k]];
                }
                for (int k = 0; k < K_den; ++k) w_sum += topw[k];
                const float norm_scale = (w_sum > 0.0f ? (cfg_.moe_routed_scaling_factor / w_sum) : 0.0f);
                for (int k = 0; k < K_sel; ++k) topw[k] *= norm_scale;

                // 9b. Routed experts (MXFP4 or BF16) + per-expert output RMSNorm
                std::fill(ffn_out.begin(), ffn_out.end(), 0.0f);
                const int I_moe = cfg_.moe_intermediate_size;
                std::vector<float> e_hid(I_moe), e_out(H);
                for (int k = 0; k < K_sel; ++k) {
                    const int eid = idx[k];
                    const ErgoExpertHost* exp = nullptr;
                    if (!store_->get_expert(il, eid, exp, err)) return false;

                    if (exp->is_mxfp4) {
                        const uint8_t* up_p = exp->flat_bytes.data() + exp->up_packed_off;
                        const uint8_t* up_s = exp->flat_bytes.data() + exp->up_scale_off;
                        const uint8_t* dn_p = exp->flat_bytes.data() + exp->down_packed_off;
                        const uint8_t* dn_s = exp->flat_bytes.data() + exp->down_scale_off;
                        mxfp4_gemv(up_p, up_s, cur.data(), e_hid.data(), I_moe, H);
                        for (int i = 0; i < I_moe; ++i) {
                            const float v = e_hid[i] > 0.0f ? e_hid[i] : 0.0f;
                            e_hid[i] = v * v;
                        }
                        mxfp4_gemv(dn_p, dn_s, e_hid.data(), e_out.data(), H, I_moe);
                    } else {
                        const uint16_t* up_b = reinterpret_cast<const uint16_t*>(exp->flat_bytes.data() + exp->up_packed_off);
                        const uint16_t* dn_b = reinterpret_cast<const uint16_t*>(exp->flat_bytes.data() + exp->down_packed_off);
                        bf16_gemv(up_b, cur.data(), e_hid.data(), I_moe, H);
                        for (int i = 0; i < I_moe; ++i) {
                            const float v = e_hid[i] > 0.0f ? e_hid[i] : 0.0f;
                            e_hid[i] = v * v;
                        }
                        bf16_gemv(dn_b, e_hid.data(), e_out.data(), H, I_moe);
                    }

                    if (cfg_.moe_expert_output_rms_norm) {
                        const float* en = reinterpret_cast<const float*>(exp->flat_bytes.data() + exp->out_norm_off);
                        rmsnorm_inplace(e_out.data(), en, H, cfg_.rms_norm_eps);
                    }
                    const float wk = topw[k];
                    for (int i = 0; i < H; ++i) ffn_out[i] += wk * e_out[i];
                }

                // 9c. Shared expert + shared_expert_output_norm
                const int SH = cfg_.shared_intermediate_size;
                std::vector<float> sh_hid(SH), sh_out(H);
                bf16_gemv(trunk.shared_up_bf16.data(), cur.data(), sh_hid.data(), SH, H);
                for (int i = 0; i < SH; ++i) {
                    const float v = sh_hid[i] > 0.0f ? sh_hid[i] : 0.0f;
                    sh_hid[i] = v * v;
                }
                bf16_gemv(trunk.shared_down_bf16.data(), sh_hid.data(), sh_out.data(), H, SH);
                rmsnorm_inplace(sh_out.data(), trunk.shared_out_norm.data(), H, cfg_.rms_norm_eps);
                for (int i = 0; i < H; ++i) ffn_out[i] += sh_out[i];
            }

            // 10. Folded post-FFN RMSNorm + residual gate
            rmsnorm_inplace(ffn_out.data(), trunk.post_ffn_norm.data(), H, cfg_.rms_norm_eps);
            for (int i = 0; i < H; ++i) {
                x[i] = ffn_out[i] + ffn_inp[i] * trunk.ffn_resid_scale[i];
            }
            strata::trunk_project::cpu(il, x.data());
        }

        // 11. Final RMSNorm + chunked LM head
        rmsnorm_inplace(x.data(), final_norm_.data(), H, cfg_.rms_norm_eps);
        logits.resize(static_cast<size_t>(cfg_.vocab_size));
        const int vchunk = std::max(1, std::min(opts_.lm_head_chunk, cfg_.vocab_size));
        std::vector<uint16_t> lm_buf(static_cast<size_t>(vchunk) * H);
        for (int v0 = 0; v0 < cfg_.vocab_size; v0 += vchunk) {
            const int vc = std::min(vchunk, cfg_.vocab_size - v0);
            if (!store_->read_lm_head_chunk(v0, vc, lm_buf.data(), err)) return false;
            bf16_gemv(lm_buf.data(), x.data(), logits.data() + v0, vc, H);
        }
        return true;
    }

private:
    static void rmsnorm(const float* x, const float* w, float* y, int n, float eps) noexcept {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    static void rmsnorm_inplace(float* x, const float* w, int n, float eps) noexcept {
        rmsnorm(x, w, x, n, eps);
    }

    // Standard NeoX / HuggingFace RoPE (half-split pairs: (d, d + head_dim/2)).
    static void apply_rope_neox(float* v, int n_heads, int head_dim, int pos, float theta) noexcept {
        const int half = head_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            float* vh = v + h * head_dim;
            for (int i = 0; i < half; ++i) {
                const double freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / static_cast<double>(head_dim));
                const double ang = static_cast<double>(pos) * freq;
                const float c = static_cast<float>(std::cos(ang));
                const float s = static_cast<float>(std::sin(ang));
                const float x0 = vh[i];
                const float x1 = vh[i + half];
                vh[i]        = x0 * c - x1 * s;
                vh[i + half] = x0 * s + x1 * c;
            }
        }
    }

    static void bf16_gemv(const uint16_t* w, const float* x, float* y, int rows, int cols) noexcept {
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + static_cast<size_t>(r) * cols;
            float sum = 0.0f;
            for (int c = 0; c < cols; ++c) sum += bf16_to_f32(wr[c]) * x[c];
            y[r] = sum;
        }
    }

    static void mxfp4_gemv(const uint8_t* packed, const uint8_t* scales, const float* x, float* y, int rows, int cols) noexcept {
        const size_t p_stride = static_cast<size_t>(cols / 2);
        const size_t s_stride = static_cast<size_t>(cols / 32);
        for (int r = 0; r < rows; ++r) {
            y[r] = mxfp4_dot_row_f32(packed + static_cast<size_t>(r) * p_stride,
                                     scales + static_cast<size_t>(r) * s_stride, x, cols);
        }
    }

    ErgoWeightStore* store_ = nullptr;
    ErgoRuntimeOpts opts_{};
    ErgoConfig cfg_{};
    std::vector<float> final_norm_;
    std::vector<std::vector<float>> kv_k_;
    std::vector<std::vector<float>> kv_v_;
};

}  // namespace strata::ergo
