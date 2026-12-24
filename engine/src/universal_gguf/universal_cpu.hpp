// engine/src/universal_gguf/universal_cpu.hpp
// Pure-native C++20 + C11 multi-ISA CPU Universal GGUF Forward Engine.
// Supports ALL 27 GGUF quant formats (including GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0, TQ2_0),
// Dense & MoE Transformers, QSA (Query-Sparse Attention), Mamba-2 (SSD), and Hybrid layers.
#pragma once

#include "universal_config.hpp"
#include "universal_cpu_isa.h"
#include <memory>
#include "universal_ple.hpp"
#include "strata/kernels/qsa_indexer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::universal {

struct RawTensorView {
    const uint8_t* data = nullptr;
    int32_t qtype = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    size_t row_bytes = 0;
    // For 3D stacked expert tensors [cols, rows_per_exp, n_experts]:
    int64_t n_slices = 1;
    size_t slice_bytes = 0;

    bool valid() const noexcept { return data != nullptr && rows > 0 && cols > 0 && row_bytes > 0; }
    const uint8_t* slice_ptr(int64_t e) const noexcept { return data + static_cast<size_t>(e) * slice_bytes; }
};

class CpuUniversalRunner {
public:
    CpuUniversalRunner(const GgufModel& model, const ModelConfig& cfg, int64_t max_ctx, int n_threads = 0)
        : model_(model), cfg_(cfg), max_ctx_(max_ctx) {
        strata_cpu_isa_init();
        n_threads_ = (n_threads > 0) ? n_threads : std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency()));
        if (n_threads_ > 16) n_threads_ = 16;

        // Resolve core tensors
        emb_ = view_mat("token_embd.weight");
        if (!emb_.valid()) throw std::runtime_error("universal_gguf: missing token_embd.weight");
        out_norm_w_ = load_vec_opt("output_norm.weight", cfg_.n_embd);
        out_norm_b_ = load_vec_opt("output_norm.bias", cfg_.n_embd);
        lm_head_ = view_mat("output.weight");
        if (!lm_head_.valid()) lm_head_ = emb_;
        rope_freq_factors_ = load_vec_opt("rope_freqs.weight", cfg_.rope_dim / 2);

        if (cfg_.is_mla) {
            for (int cycle = 0; cycle < 2; ++cycle) {
                const std::string gate = "loop_gate_" + std::to_string(cycle);
                gates_[cycle] = load_vec_opt(gate + ".weight");
                if (gates_[cycle].size() != static_cast<size_t>(cfg_.n_embd))
                    throw std::runtime_error("glm-loop: invalid " + gate);
                const auto bias = load_vec_opt(gate + ".bias");
                if (!bias.empty()) gate_bias_[cycle] = bias.front();
            }
        }
        // Allocate per-layer weights & state
        layers_.resize(static_cast<size_t>(cfg_.n_layers));
        for (int64_t l = 0; l < cfg_.n_layers; ++l) {
            init_layer(l, layers_[static_cast<size_t>(l)]);
        }
        reset_state();
    }

    const ModelConfig& config() const noexcept { return cfg_; }
    int64_t max_ctx() const noexcept { return max_ctx_; }

    // Logit-oracle diagnostics: when set, forward_token writes the hidden state after every stage
    // (embed, per-layer mixer/FFN residual, final norm) as little-endian f32 files.
    void set_hidden_dump_dir(const std::string& dir) { dump_dir_ = dir; }

    void attach_ple(std::shared_ptr<PleSidecar> table) {
        if (cfg_.is_mla && table && table->fits(cfg_.n_embd)) ple_ = std::move(table);
    }

    void reset_state() {
        history_.clear();
        for (auto& lw : layers_) {
            std::fill(lw.index_keys.begin(), lw.index_keys.end(), 0.0f);
            lw.loop_selection.clear();
            std::fill(lw.k_cache.begin(), lw.k_cache.end(), 0.0f);
            std::fill(lw.v_cache.begin(), lw.v_cache.end(), 0.0f);
            std::fill(lw.qsa_tail.begin(), lw.qsa_tail.end(), 0.0f);
            std::fill(lw.qsa_pooled.begin(), lw.qsa_pooled.end(), 0.0f);
            std::fill(lw.conv_state.begin(), lw.conv_state.end(), 0.0f);
            std::fill(lw.ssm_state.begin(), lw.ssm_state.end(), 0.0f);
            std::fill(lw.gdn_conv_hist.begin(), lw.gdn_conv_hist.end(), 0.0f);
            std::fill(lw.gdn_state.begin(), lw.gdn_state.end(), 0.0f);
        }
    }

    // Run one token at sequence position `pos` and write vocab logits into `logits_out`.
    void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out) {
        if (token_id < 0 || token_id >= cfg_.n_vocab) {
            throw std::runtime_error("universal_gguf: token_id out of range: " + std::to_string(token_id));
        }
        if (pos < 0 || pos >= max_ctx_) {
            throw std::runtime_error("universal_gguf: position exceeds context limit");
        }
        std::vector<float> x(static_cast<size_t>(cfg_.n_embd), 0.0f);
        std::vector<float> xn(static_cast<size_t>(cfg_.n_embd), 0.0f);
        std::vector<float> delta(static_cast<size_t>(cfg_.n_embd), 0.0f);
        std::vector<float> x0(static_cast<size_t>(cfg_.n_embd), 0.0f);

        auto dump_stage = [&](const char* name, const float* v) {
            if (dump_dir_.empty()) return;
            std::FILE* f = std::fopen((dump_dir_ + "/" + name + ".f32").c_str(), "wb");
            if (f) { std::fwrite(v, sizeof(float), static_cast<size_t>(cfg_.n_embd), f); std::fclose(f); }
        };

        // 1. Token embedding lookup (dequantized directly via pure C11 kernel)
        strata_cpu_dequant_row(emb_.qtype, emb_.data + static_cast<size_t>(token_id) * emb_.row_bytes,
                               x.data(), cfg_.n_embd);
        if (cfg_.emb_scale != 1.0f) {
            for (float& v : x) v *= cfg_.emb_scale;
        }
        dump_stage("00_embed", x.data());

        // 2. Layer stack (Attention / QSA / Mamba-2 + Dense/MoE FFN)
        const int64_t width = cfg_.is_mla ? cfg_.loop_end - cfg_.loop_start : 0;
        const int64_t visits = cfg_.n_layers + width;
        std::vector<int32_t> selection;
        std::vector<float> ple_values;
        if (ple_) {
            history_.resize(pos + 1, -1);
            history_[pos] = token_id;
            std::vector<uint64_t> rows(ple_->heads());
            ple_->row_indices(history_.data(), pos, token_id, rows.data());
            std::vector<float> scratch;
            if (!ple_->gather(rows.data(), ple_values, scratch)) ple_values.clear();
        }
        float beta = 0.0f;
        for (int64_t visit = 0; visit < visits; ++visit) {
            const bool second = visit >= cfg_.loop_end && visit < cfg_.loop_end + width;
            const int64_t l = visit < cfg_.loop_end ? visit : visit - width;
            const LayerSpec& ls = cfg_.layers[static_cast<size_t>(l)];
            LayerRuntime& lw = layers_[static_cast<size_t>(l)];
            if (!second && !ple_values.empty() && ple_->layer_enabled(l))
                strata_cpu_axpy_f32(x.data(), ple_values.data(), 1.0f, cfg_.n_embd);
            if (width && l == cfg_.loop_start) {
                x0 = x;
                strata_cpu_rmsnorm_f32(x.data(), nullptr, xn.data(), cfg_.n_embd, cfg_.loop_gate_eps, 0);
                const int cycle = second ? 1 : 0;
                const float gate = std::inner_product(xn.begin(), xn.end(), gates_[cycle].begin(), gate_bias_[cycle]);
                beta = 1.0f / (1.0f + std::exp(-gate));
            }

            // gptneox parallel residual: attention & FFN deltas both read the same pre-block x.
            const bool parallel_residual = (cfg_.use_parallel_residual &&
                                            ls.mixer == LayerMixer::Attention &&
                                            ls.has_ffn && !ls.has_moe);
            if (parallel_residual) {
                std::memcpy(x0.data(), x.data(), static_cast<size_t>(cfg_.n_embd) * sizeof(float));
            }

            // Pre-mixer norm
            if (ls.mixer != LayerMixer::None) {
                apply_norm(x.data(), lw.attn_norm_w, lw.attn_norm_b, xn.data(), cfg_.n_embd);
                std::fill(delta.begin(), delta.end(), 0.0f);
                if (cfg_.is_mla) {
                    run_mla(lw, xn.data(), pos, second, selection, delta.data());
                } else if (ls.mixer == LayerMixer::Attention || ls.mixer == LayerMixer::QSA) {
                    run_attention_layer(ls, lw, xn.data(), pos, delta.data());
                } else if (ls.mixer == LayerMixer::GDN) {
                    run_gdn_layer(ls, lw, xn.data(), delta.data());
                } else if (ls.mixer == LayerMixer::Mamba2) {
                    run_mamba2_layer(ls, lw, xn.data(), delta.data());
                }
                // Residual FIRST, unnormalized: post_attention_norm belongs to the FFN block below
                // (it normalizes the residual sum = the FFN input, per llama.cpp qwen3next/qwen35/gemma).
                strata_cpu_axpy_f32(x.data(), delta.data(), cfg_.residual_scale, cfg_.n_embd);
                char nm[32];
                std::snprintf(nm, sizeof(nm), "L%02lld_mixer", (long long)visit);
                dump_stage(nm, x.data());
            }

            // FFN / MoE block
            if (ls.has_ffn) {
                if (ls.has_post_attn_norm && !lw.post_attn_norm_w.empty()) {
                    // post_attention_norm normalizes the residual sum (the FFN input).
                    apply_norm(x.data(), lw.post_attn_norm_w, {}, xn.data(), cfg_.n_embd);
                } else {
                    const auto& nw = ls.has_ffn_norm ? lw.ffn_norm_w : lw.attn_norm_w;
                    const auto& nb = ls.has_ffn_norm ? lw.ffn_norm_b : lw.attn_norm_b;
                    apply_norm(parallel_residual ? x0.data() : x.data(), nw, nb, xn.data(), cfg_.n_embd);
                }
                std::fill(delta.begin(), delta.end(), 0.0f);
                if (ls.has_moe) {
                    run_moe_layer(ls, lw, xn.data(), delta.data());
                } else {
                    run_dense_ffn_layer(ls, lw, xn.data(), delta.data());
                }
                if (ls.has_post_ffn_norm && !lw.post_ffn_norm_w.empty()) {
                    apply_norm(delta.data(), lw.post_ffn_norm_w, {}, delta.data(), cfg_.n_embd);
                }
                strata_cpu_axpy_f32(x.data(), delta.data(), cfg_.residual_scale, cfg_.n_embd);
                char nm[32];
                std::snprintf(nm, sizeof(nm), "L%02lld_ffn", (long long)visit);
                dump_stage(nm, x.data());
            }
            if (width && l + 1 == cfg_.loop_end) {
                for (size_t i = 0; i < x.size(); ++i) x[i] = x0[i] + (x[i] - x0[i]) * beta;
            }
        }

        // 3. Final norm + LM head
        apply_norm(x.data(), out_norm_w_, out_norm_b_, xn.data(), cfg_.n_embd);
        dump_stage("99_finalnorm", xn.data());
        logits_out.resize(static_cast<size_t>(cfg_.n_vocab));
        gemv(lm_head_, xn.data(), logits_out.data(), nullptr);
        if (cfg_.logit_scale != 1.0f) {
            for (float& v : logits_out) v *= cfg_.logit_scale;
        }
        if (cfg_.final_logit_softcap > 0.0f) {
            const float cap = cfg_.final_logit_softcap;
            for (float& v : logits_out) v = cap * std::tanh(v / cap);
        }
    }

private:
    std::shared_ptr<PleSidecar> ple_;
    std::vector<int32_t> history_;
    std::vector<float> gates_[2];
    float gate_bias_[2] = {};

    struct LayerRuntime {
        RawTensorView q_a, q_b, kv_a, k_b, v_b;
        std::vector<float> index_keys, index_bias;
        std::vector<int32_t> loop_selection;
        std::vector<float> attn_norm_w, attn_norm_b;
        std::vector<float> post_attn_norm_w;
        std::vector<float> ffn_norm_w, ffn_norm_b;
        std::vector<float> post_ffn_norm_w;

        // Attention weights
        RawTensorView wq, wk, wv, wqkv, wo, wgate;
        std::vector<float> bq, bk, bv, bqkv, bo;
        std::vector<float> q_norm_w, k_norm_w;

        // QSA indexer weights & cache
        RawTensorView idx_q_proj, idx_k_proj, idx_w_proj;
        std::vector<float> idx_q_norm, idx_k_norm;
        std::vector<float> qsa_tail;    // [(idx_block - 1) * idx_dim]
        std::vector<float> qsa_pooled;  // [(max_ctx / idx_block + 2) * idx_dim]

        // KV cache [n_head_kv, max_ctx, head_dim]
        std::vector<float> k_cache, v_cache;

        // Mamba-2 weights & state
        RawTensorView ssm_in, ssm_out;
        std::vector<float> ssm_conv_w, ssm_conv_b;
        std::vector<float> ssm_a, ssm_d, ssm_dt_bias, ssm_norm_w;
        std::vector<float> conv_state;  // [(d_conv - 1) * conv_dim]
        std::vector<float> ssm_state;   // [n_heads * head_dim * d_state]

        // Dense FFN weights
        RawTensorView ffn_gate, ffn_up, ffn_down;
        std::vector<float> ffn_gate_b, ffn_up_b, ffn_down_b;

        // MoE weights
        RawTensorView moe_router;
        std::vector<float> moe_router_b;
        RawTensorView gate_exps, up_exps, down_exps; // 3D stacked
        std::vector<RawTensorView> exp_gate, exp_up, exp_down; // per-expert 2D fallback
        RawTensorView shexp_gate, shexp_up, shexp_down, shexp_gate_inp;

        // GDN (Gated DeltaNet) weights & state
        RawTensorView gdn_qkv, gdn_zg, gdn_out, gdn_alpha_w, gdn_beta_w;
        std::vector<float> gdn_dt, gdn_a, gdn_conv_w, gdn_gamma;
        std::vector<float> gdn_conv_hist; // [conv_channels][3]
        std::vector<float> gdn_state;     // [hv][d_state][d_state]
    };

    RawTensorView view_mat(const std::string& name) const {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (!t || t->shape.empty()) return {};
        RawTensorView v;
        v.qtype = static_cast<int32_t>(t->type);
        v.cols = static_cast<int64_t>(t->shape[0]);
        if (t->shape.size() == 3) {
            v.rows = static_cast<int64_t>(t->shape[1]);
            v.n_slices = static_cast<int64_t>(t->shape[2]);
        } else {
            v.rows = 1;
            for (size_t i = 1; i < t->shape.size(); ++i) v.rows *= static_cast<int64_t>(t->shape[i]);
            v.n_slices = 1;
        }
        v.row_bytes = strata_cpu_quant_row_bytes(v.qtype, v.cols);
        v.slice_bytes = static_cast<size_t>(v.rows) * v.row_bytes;
        v.data = model_.shard(shard).tensor_data(*t);
        return v;
    }

    std::vector<float> load_vec_opt(const std::string& name, int64_t expected_n = -1) const {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (!t) return {};
        int64_t total = static_cast<int64_t>(t->elements());
        if (expected_n > 0 && total != expected_n) {
            // Allow matching total anyway for 2D conv weights etc.
        }
        std::vector<float> out(static_cast<size_t>(total));
        const uint8_t* ptr = model_.shard(shard).tensor_data(*t);
        if (t->shape.size() <= 1 || static_cast<int64_t>(t->shape[0]) == total) {
            strata_cpu_dequant_row(static_cast<int>(t->type), ptr, out.data(), total);
        } else {
            int64_t cols = static_cast<int64_t>(t->shape[0]);
            int64_t rows = total / cols;
            size_t rb = strata_cpu_quant_row_bytes(static_cast<int>(t->type), cols);
            for (int64_t r = 0; r < rows; ++r) {
                strata_cpu_dequant_row(static_cast<int>(t->type), ptr + static_cast<size_t>(r) * rb,
                                       out.data() + static_cast<size_t>(r * cols), cols);
            }
        }
        return out;
    }

    void init_layer(int64_t l, LayerRuntime& lw) {
        const LayerSpec& ls = cfg_.layers[static_cast<size_t>(l)];
        const std::string lp = "blk." + std::to_string(l) + ".";

        lw.attn_norm_w = load_vec_opt(lp + "attn_norm.weight", cfg_.n_embd);
        lw.attn_norm_b = load_vec_opt(lp + "attn_norm.bias", cfg_.n_embd);
        lw.post_attn_norm_w = load_vec_opt(lp + "post_attention_norm.weight", cfg_.n_embd);
        lw.ffn_norm_w = load_vec_opt(lp + "ffn_norm.weight", cfg_.n_embd);
        lw.ffn_norm_b = load_vec_opt(lp + "ffn_norm.bias", cfg_.n_embd);
        lw.post_ffn_norm_w = load_vec_opt(lp + "post_ffw_norm.weight", cfg_.n_embd);

        if (cfg_.is_mla) {
            init_mla(l, lp, lw);
        } else if (ls.mixer == LayerMixer::Attention || ls.mixer == LayerMixer::QSA) {
            if (ls.has_fused_qkv) {
                lw.wqkv = view_mat(lp + "attn_qkv.weight");
                lw.bqkv = load_vec_opt(lp + "attn_qkv.bias");
            } else {
                lw.wq = view_mat(lp + "attn_q.weight");
                lw.wk = view_mat(lp + "attn_k.weight");
                lw.wv = view_mat(lp + "attn_v.weight");
                lw.bq = load_vec_opt(lp + "attn_q.bias");
                lw.bk = load_vec_opt(lp + "attn_k.bias");
                lw.bv = load_vec_opt(lp + "attn_v.bias");
            }
            lw.wo = view_mat(lp + "attn_output.weight");
            lw.bo = load_vec_opt(lp + "attn_output.bias");
            if (ls.has_attn_gate) lw.wgate = view_mat(lp + "attn_gate.weight");
            if (ls.has_qk_norm) {
                lw.q_norm_w = load_vec_opt(lp + "attn_q_norm.weight");
                lw.k_norm_w = load_vec_opt(lp + "attn_k_norm.weight");
            }
            lw.k_cache.resize(static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_k), 0.0f);
            lw.v_cache.resize(static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_v), 0.0f);

            if (ls.mixer == LayerMixer::QSA) {
                lw.idx_q_proj = view_mat(lp + "indexer.q_proj.weight");
                lw.idx_k_proj = view_mat(lp + "indexer.k_proj.weight");
                lw.idx_w_proj = view_mat(lp + "indexer.w_proj.weight");
                lw.idx_q_norm = load_vec_opt(lp + "indexer.q_norm.weight");
                lw.idx_k_norm = load_vec_opt(lp + "indexer.k_norm.weight");
                const int64_t tail_len = std::max<int64_t>(1, ls.qsa_idx_block - 1);
                const int64_t max_blk = max_ctx_ / std::max<int64_t>(1, ls.qsa_idx_block) + 2;
                lw.qsa_tail.resize(static_cast<size_t>(tail_len * ls.qsa_idx_dim), 0.0f);
                lw.qsa_pooled.resize(static_cast<size_t>(max_blk * ls.qsa_idx_dim), 0.0f);
            }
        } else if (ls.mixer == LayerMixer::Mamba2) {
            lw.ssm_in  = view_mat(lp + "ssm_in.weight");
            lw.ssm_out = view_mat(lp + "ssm_out.weight");
            lw.ssm_conv_w = load_vec_opt(lp + "ssm_conv1d.weight");
            lw.ssm_conv_b = load_vec_opt(lp + "ssm_conv1d.bias");
            lw.ssm_a = load_vec_opt(lp + "ssm_a");
            lw.ssm_d = load_vec_opt(lp + "ssm_d");
            lw.ssm_dt_bias = load_vec_opt(lp + "ssm_dt.bias");
            lw.ssm_norm_w = load_vec_opt(lp + "ssm_norm.weight");
            const int64_t conv_dim = ls.ssm_d_inner + 2 * ls.ssm_n_groups * ls.ssm_d_state;
            lw.conv_state.resize(static_cast<size_t>(std::max<int64_t>(1, ls.ssm_d_conv - 1) * conv_dim), 0.0f);
            lw.ssm_state.resize(static_cast<size_t>(ls.ssm_n_heads * ls.ssm_head_dim * ls.ssm_d_state), 0.0f);
        } else if (ls.mixer == LayerMixer::GDN) {
            lw.gdn_qkv     = view_mat(lp + "attn_qkv.weight");
            lw.gdn_zg      = view_mat(lp + "attn_gate.weight");
            lw.gdn_out     = view_mat(lp + "ssm_out.weight");
            lw.gdn_alpha_w = view_mat(lp + "ssm_alpha.weight");
            lw.gdn_beta_w  = view_mat(lp + "ssm_beta.weight");
            lw.gdn_dt      = load_vec_opt(lp + "ssm_dt.bias", ls.gdn_hv);
            lw.gdn_a       = load_vec_opt(lp + "ssm_a", ls.gdn_hv);
            lw.gdn_conv_w  = load_vec_opt(lp + "ssm_conv1d.weight"); // [channels][4]
            lw.gdn_gamma   = load_vec_opt(lp + "ssm_norm.weight", ls.gdn_d_state);
            lw.gdn_conv_hist.resize(static_cast<size_t>(3 * ls.gdn_conv_channels), 0.0f);
            lw.gdn_state.resize(static_cast<size_t>(ls.gdn_hv * ls.gdn_d_state * ls.gdn_d_state), 0.0f);
        }

        if (ls.has_moe) {
            lw.moe_router = view_mat(lp + "ffn_gate_inp.weight");
            lw.moe_router_b = load_vec_opt(lp + "ffn_gate_inp.bias");
            if (cfg_.is_mla && lw.moe_router_b.empty()) lw.moe_router_b = load_vec_opt(lp + "exp_probs_b.bias");
            lw.gate_exps = view_mat(lp + "ffn_gate_exps.weight");
            lw.up_exps   = view_mat(lp + "ffn_up_exps.weight");
            lw.down_exps = view_mat(lp + "ffn_down_exps.weight");
            if (!lw.gate_exps.valid()) {
                lw.exp_gate.resize(static_cast<size_t>(cfg_.n_expert));
                lw.exp_up.resize(static_cast<size_t>(cfg_.n_expert));
                lw.exp_down.resize(static_cast<size_t>(cfg_.n_expert));
                for (int64_t e = 0; e < cfg_.n_expert; ++e) {
                    const std::string es = "." + std::to_string(e) + ".weight";
                    lw.exp_gate[static_cast<size_t>(e)] = view_mat(lp + "ffn_gate" + es);
                    lw.exp_up[static_cast<size_t>(e)]   = view_mat(lp + "ffn_up" + es);
                    lw.exp_down[static_cast<size_t>(e)] = view_mat(lp + "ffn_down" + es);
                }
            }
            if (ls.has_shared_expert) {
                lw.shexp_gate = view_mat(lp + "ffn_gate_shexp.weight");
                lw.shexp_up   = view_mat(lp + "ffn_up_shexp.weight");
                lw.shexp_down = view_mat(lp + "ffn_down_shexp.weight");
                lw.shexp_gate_inp = view_mat(lp + "ffn_gate_inp_shexp.weight");
            }
        } else if (ls.has_ffn) {
            lw.ffn_gate   = view_mat(lp + "ffn_gate.weight");
            lw.ffn_up     = view_mat(lp + "ffn_up.weight");
            lw.ffn_down   = view_mat(lp + "ffn_down.weight");
            lw.ffn_gate_b = load_vec_opt(lp + "ffn_gate.bias");
            lw.ffn_up_b   = load_vec_opt(lp + "ffn_up.bias");
            lw.ffn_down_b = load_vec_opt(lp + "ffn_down.bias");
        }
    }

    int64_t mla_window() const {
        return cfg_.sliding_window > 0 ? cfg_.sliding_window : 128;
    }

    void init_mla(int64_t layer, const std::string& prefix, LayerRuntime& lw) {
        const auto& c = cfg_;
        auto matrix = [&](const char* name, int64_t cols, int64_t rows, int64_t slices = 1) {
            auto mat = view_mat(prefix + name + ".weight");
            if (!mat.valid() || mat.cols != cols || mat.rows != rows || mat.n_slices != slices)
                throw std::runtime_error("glm-loop: invalid matrix " + prefix + name);
            return mat;
        };
        auto vector = [&](const char* name, int64_t n) {
            auto values = load_vec_opt(prefix + name);
            if (values.size() != static_cast<size_t>(n))
                throw std::runtime_error("glm-loop: invalid vector " + prefix + name);
            return values;
        };
        lw.q_a = matrix("attn_q_a", c.n_embd, c.mla_q_lora);
        lw.q_b = matrix("attn_q_b", c.mla_q_lora, c.n_head * (c.mla_qk_nope + c.mla_rope));
        lw.q_norm_w = vector("attn_q_a_norm.weight", c.mla_q_lora);
        lw.kv_a = matrix("attn_kv_a_mqa", c.n_embd, c.head_dim_k);
        lw.k_norm_w = vector("attn_kv_a_norm.weight", c.mla_kv_lora);
        lw.k_b = matrix("attn_k_b", c.mla_qk_nope, c.mla_kv_lora, c.n_head);
        lw.v_b = matrix("attn_v_b", c.mla_kv_lora, c.mla_v_head, c.n_head);
        lw.wo = matrix("attn_output", c.n_head * c.mla_v_head, c.n_embd);
        lw.k_cache.resize(max_ctx_ * c.head_dim_k);
        if (layer >= c.loop_start && layer < c.loop_end) lw.v_cache.resize(mla_window() * c.head_dim_k);
        if (!c.indexer_full[layer]) return;
        if (c.idx_dim < c.mla_rope || c.idx_top_k <= 0) throw std::runtime_error("glm-loop: invalid index dimensions");
        lw.idx_q_proj = matrix("indexer.attn_q_b", c.mla_q_lora, c.idx_heads * c.idx_dim);
        lw.idx_k_proj = matrix("indexer.attn_k", c.n_embd, c.idx_dim);
        lw.idx_w_proj = matrix("indexer.proj", c.n_embd, c.idx_heads);
        lw.idx_k_norm = vector("indexer.k_norm.weight", c.idx_dim);
        lw.index_bias = vector("indexer.k_norm.bias", c.idx_dim);
        lw.index_keys.resize(max_ctx_ * c.idx_dim);
    }

    void mla_rope(float* data, int64_t pos) const {
        strata_cpu_rope_f32(data, 1, cfg_.mla_rope, cfg_.mla_rope, pos, cfg_.rope_freq_base,
                            cfg_.rope_freq_scale, 0, nullptr, 1.0f, 0, 0, 0);
    }

    std::vector<int32_t> select_mla(LayerRuntime& lw, const float* x, const float* qr, int64_t pos) {
        const int64_t dim = cfg_.idx_dim;
        const int64_t heads = cfg_.idx_heads;
        float* key = lw.index_keys.data() + pos * dim;
        gemv(lw.idx_k_proj, x, key, nullptr);
        strata_cpu_layernorm_f32(key, lw.idx_k_norm.data(), lw.index_bias.data(), key, dim, cfg_.rms_eps);
        mla_rope(key, pos);
        std::vector<float> query(heads * dim), weights(heads), scores(pos + 1);
        gemv(lw.idx_q_proj, qr, query.data(), nullptr);
        gemv(lw.idx_w_proj, x, weights.data(), nullptr);
        for (int64_t h = 0; h < heads; ++h) {
            float* q = query.data() + h * dim;
            mla_rope(q, pos);
            const float weight = weights[h] / std::sqrt(float(heads * dim));
            for (int64_t p = 0; p <= pos; ++p) {
                const float* k = lw.index_keys.data() + p * dim;
                scores[p] += weight * std::inner_product(q, q + dim, k, 0.0f);
            }
        }
        return strata::kernels::qsa::top_k_indices(scores.data(), pos + 1, cfg_.idx_top_k);
    }

    // FP32 oracle. The second loop visit reuses pass-one selection, then appends
    // its own window. The K-only latent rows also supply the attention values.
    void run_mla(LayerRuntime& lw, const float* x, int64_t pos, bool second,
                 std::vector<int32_t>& selection, float* delta) {
        const auto& c = cfg_;
        const int64_t rank = c.mla_kv_lora;
        const int64_t stride = c.head_dim_k;
        const int64_t qdim = c.mla_qk_nope + c.mla_rope;
        std::vector<float> qr(c.mla_q_lora), qb(c.n_head * qdim);
        gemv(lw.q_a, x, qr.data(), nullptr);
        apply_norm(qr.data(), lw.q_norm_w, {}, qr.data(), c.mla_q_lora);
        if (!second) {
            if (lw.idx_k_proj.valid()) selection = select_mla(lw, x, qr.data(), pos);
            if (!lw.v_cache.empty()) lw.loop_selection = selection;
        }
        const auto& chosen = second ? lw.loop_selection : selection;
        if (chosen.empty()) throw std::runtime_error("glm-loop: no indexer selection");
        gemv(lw.q_b, qr.data(), qb.data(), nullptr);
        float* key = second ? lw.v_cache.data() + (pos % mla_window()) * stride : lw.k_cache.data() + pos * stride;
        gemv(lw.kv_a, x, key, nullptr);
        apply_norm(key, lw.k_norm_w, {}, key, rank);
        mla_rope(key + rank, pos);
        std::vector<const float*> rows;
        for (int32_t p : chosen) rows.push_back(lw.k_cache.data() + p * stride);
        if (second) {
            const auto start = std::max<int64_t>(0, pos + 1 - mla_window());
            for (int64_t p = start; p <= pos; ++p) rows.push_back(lw.v_cache.data() + (p % mla_window()) * stride);
        }
        std::vector<float> q(stride), scores(rows.size()), latent(rank), heads(c.n_head * c.mla_v_head);
        for (int64_t h = 0; h < c.n_head; ++h) {
            const float* qh = qb.data() + h * qdim;
            gemv_slice(lw.k_b, h, qh, q.data(), nullptr);
            std::copy(qh + c.mla_qk_nope, qh + qdim, q.data() + rank);
            mla_rope(q.data() + rank, pos);
            for (size_t i = 0; i < rows.size(); ++i)
                scores[i] = std::inner_product(q.begin(), q.end(), rows[i], 0.0f) / std::sqrt(float(qdim));
            strata_cpu_softmax_f32(scores.data(), scores.size());
            std::fill(latent.begin(), latent.end(), 0.0f);
            for (size_t i = 0; i < rows.size(); ++i)
                strata_cpu_axpy_f32(latent.data(), rows[i], scores[i], rank);
            gemv_slice(lw.v_b, h, latent.data(), heads.data() + h * c.mla_v_head, nullptr);
        }
        gemv(lw.wo, heads.data(), delta, nullptr);
    }

    void apply_norm(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                    float* y, int64_t n) const {
        const float* wp = w.empty() ? nullptr : w.data();
        const float* bp = b.empty() ? nullptr : b.data();
        if (cfg_.use_layernorm) {
            strata_cpu_layernorm_f32(x, wp, bp, y, n, cfg_.rms_eps);
        } else {
            strata_cpu_rmsnorm_f32(x, wp, y, n, cfg_.rms_eps, cfg_.norm_add_one ? 1 : 0);
        }
    }

    void gemv_slice(const RawTensorView& W, int64_t slice, const float* x, float* y, const float* bias) const {
        const uint8_t* base = W.slice_ptr(slice);
        const int64_t rows = W.rows;
        const int64_t cols = W.cols;
        const size_t rb = W.row_bytes;
        const int qt = W.qtype;

        if (n_threads_ <= 1 || rows < 64) {
            for (int64_t r = 0; r < rows; ++r) {
                float v = strata_cpu_vec_dot_q(qt, base + static_cast<size_t>(r) * rb, x, cols);
                y[r] = bias ? (v + bias[r]) : v;
            }
            return;
        }
        const int nt = static_cast<int>(std::min<int64_t>(n_threads_, rows));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nt - 1));
        auto work = [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                float v = strata_cpu_vec_dot_q(qt, base + static_cast<size_t>(r) * rb, x, cols);
                y[r] = bias ? (v + bias[r]) : v;
            }
        };
        const int64_t chunk = (rows + nt - 1) / nt;
        for (int t = 1; t < nt; ++t) {
            const int64_t r0 = t * chunk;
            const int64_t r1 = std::min<int64_t>(rows, r0 + chunk);
            if (r0 < r1) workers.emplace_back(work, r0, r1);
        }
        work(0, std::min<int64_t>(rows, chunk));
        for (auto& w : workers) w.join();
    }

    void gemv(const RawTensorView& W, const float* x, float* y, const float* bias) const {
        gemv_slice(W, 0, x, y, bias);
    }

    void run_attention_layer(const LayerSpec& ls, LayerRuntime& lw, const float* xn, int64_t pos, float* out) {
        const int64_t q_dim = ls.n_head * ls.head_dim_k;
        const int64_t k_dim = ls.n_head_kv * ls.head_dim_k;
        const int64_t v_dim = ls.n_head_kv * ls.head_dim_v;
        std::vector<float> q(static_cast<size_t>(q_dim));
        std::vector<float> k(static_cast<size_t>(k_dim));
        std::vector<float> v(static_cast<size_t>(v_dim));
        std::vector<float> gate;

        if (ls.has_fused_qkv) {
            std::vector<float> qkv(static_cast<size_t>(q_dim + k_dim + v_dim));
            gemv(lw.wqkv, xn, qkv.data(), lw.bqkv.empty() ? nullptr : lw.bqkv.data());
            std::memcpy(q.data(), qkv.data(), static_cast<size_t>(q_dim) * sizeof(float));
            std::memcpy(k.data(), qkv.data() + q_dim, static_cast<size_t>(k_dim) * sizeof(float));
            std::memcpy(v.data(), qkv.data() + q_dim + k_dim, static_cast<size_t>(v_dim) * sizeof(float));
        } else {
            if (ls.has_q_gate_interleaved) {
                std::vector<float> qg(static_cast<size_t>(2 * q_dim));
                gemv(lw.wq, xn, qg.data(), lw.bq.empty() ? nullptr : lw.bq.data());
                gate.resize(static_cast<size_t>(q_dim));
                for (int64_t h = 0; h < ls.n_head; ++h) {
                    const float* src = qg.data() + static_cast<size_t>(h * 2 * ls.head_dim_k);
                    std::memcpy(q.data() + static_cast<size_t>(h * ls.head_dim_k), src, static_cast<size_t>(ls.head_dim_k) * sizeof(float));
                    std::memcpy(gate.data() + static_cast<size_t>(h * ls.head_dim_k), src + ls.head_dim_k, static_cast<size_t>(ls.head_dim_k) * sizeof(float));
                }
            } else {
                gemv(lw.wq, xn, q.data(), lw.bq.empty() ? nullptr : lw.bq.data());
            }
            gemv(lw.wk, xn, k.data(), lw.bk.empty() ? nullptr : lw.bk.data());
            gemv(lw.wv, xn, v.data(), lw.bv.empty() ? nullptr : lw.bv.data());
            if (ls.has_attn_gate && lw.wgate.valid()) {
                gate.resize(static_cast<size_t>(ls.n_head * ls.head_dim_v));
                gemv(lw.wgate, xn, gate.data(), nullptr);
            }
        }

        // QK-Norm (Qwen3 / Gemma3 / QSA)
        if (ls.has_qk_norm) {
            const int add1 = cfg_.norm_add_one ? 1 : 0;
            for (int64_t h = 0; h < ls.n_head; ++h) {
                float* qh = q.data() + static_cast<size_t>(h * ls.head_dim_k);
                strata_cpu_rmsnorm_f32(qh, lw.q_norm_w.data(), qh, ls.head_dim_k, cfg_.rms_eps, add1);
            }
            for (int64_t h = 0; h < ls.n_head_kv; ++h) {
                float* kh = k.data() + static_cast<size_t>(h * ls.head_dim_k);
                strata_cpu_rmsnorm_f32(kh, lw.k_norm_w.data(), kh, ls.head_dim_k, cfg_.rms_eps, add1);
            }
        }

        // RoPE (interleaved / NeoX / partial / YaRN / Gemma3 local base)
        const float rbase = (cfg_.arch == "gemma3" && ls.use_sliding_window) ? cfg_.rope_freq_base_local : cfg_.rope_freq_base;
        const float* rfac = rope_freq_factors_.empty() ? nullptr : rope_freq_factors_.data();
        const int rdim = static_cast<int>(cfg_.rope_dim > 0 ? cfg_.rope_dim : ls.head_dim_k);
        strata_cpu_rope_f32(q.data(), static_cast<int>(ls.n_head), static_cast<int>(ls.head_dim_k), rdim,
                            static_cast<int>(pos), rbase, cfg_.rope_freq_scale, cfg_.rope_neox ? 1 : 0, rfac,
                            cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));
        strata_cpu_rope_f32(k.data(), static_cast<int>(ls.n_head_kv), static_cast<int>(ls.head_dim_k), rdim,
                            static_cast<int>(pos), rbase, cfg_.rope_freq_scale, cfg_.rope_neox ? 1 : 0, rfac,
                            cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));

        // Append K, V into KV cache
        for (int64_t h = 0; h < ls.n_head_kv; ++h) {
            std::memcpy(lw.k_cache.data() + static_cast<size_t>((h * max_ctx_ + pos) * ls.head_dim_k),
                        k.data() + static_cast<size_t>(h * ls.head_dim_k),
                        static_cast<size_t>(ls.head_dim_k) * sizeof(float));
            std::memcpy(lw.v_cache.data() + static_cast<size_t>((h * max_ctx_ + pos) * ls.head_dim_v),
                        v.data() + static_cast<size_t>(h * ls.head_dim_v),
                        static_cast<size_t>(ls.head_dim_v) * sizeof(float));
        }

        // QSA Lightning Indexer sparse cell selection (if LayerMixer::QSA)
        std::vector<int32_t> qsa_sel;
        const bool use_qsa_sel = (ls.mixer == LayerMixer::QSA);
        if (use_qsa_sel) {
            const int64_t r = ls.qsa_idx_block;
            const int64_t idim = ls.qsa_idx_dim;
            const int64_t inh = ls.qsa_idx_n_head;
            std::vector<float> iq(static_cast<size_t>(inh * idim));
            std::vector<float> ik(static_cast<size_t>(idim));
            gemv(lw.idx_q_proj, xn, iq.data(), nullptr);
            gemv(lw.idx_k_proj, xn, ik.data(), nullptr);

            // Pool completed block of `r` indexer keys
            const int64_t rem = pos % r;
            const int64_t blk_id = pos / r;
            if (rem < r - 1) {
                std::memcpy(lw.qsa_tail.data() + static_cast<size_t>(rem * idim), ik.data(), static_cast<size_t>(idim) * sizeof(float));
            } else {
                float* pooled = lw.qsa_pooled.data() + static_cast<size_t>(blk_id * idim);
                for (int64_t d = 0; d < idim; ++d) {
                    float s = ik[static_cast<size_t>(d)];
                    for (int64_t t = 0; t < r - 1; ++t) s += lw.qsa_tail[static_cast<size_t>(t * idim + d)];
                    pooled[d] = s / static_cast<float>(r);
                }
                if (!lw.idx_k_norm.empty()) {
                    strata_cpu_rmsnorm_f32(pooled, lw.idx_k_norm.data(), pooled, idim, cfg_.rms_eps, 0);
                }
                const int idx_rdim = static_cast<int>(std::min<int64_t>(rdim, idim));
                strata_cpu_rope_f32(pooled, 1, static_cast<int>(idim), idx_rdim,
                                    static_cast<int>(blk_id * r), rbase, cfg_.rope_freq_scale, 1, nullptr,
                                    cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));
            }

            const int64_t n_kv = pos + 1;
            const int64_t width = std::min<int64_t>(n_kv, ls.qsa_idx_top_k + r - 1);
            if (width >= n_kv) {
                qsa_sel.resize(static_cast<size_t>(n_kv));
                std::iota(qsa_sel.begin(), qsa_sel.end(), 0);
            } else {
                if (!lw.idx_q_norm.empty()) {
                    for (int64_t ih = 0; ih < inh; ++ih) {
                        float* iqh = iq.data() + static_cast<size_t>(ih * idim);
                        strata_cpu_rmsnorm_f32(iqh, lw.idx_q_norm.data(), iqh, idim, cfg_.rms_eps, 0);
                    }
                }
                const int idx_rdim = static_cast<int>(std::min<int64_t>(rdim, idim));
                strata_cpu_rope_f32(iq.data(), static_cast<int>(inh), static_cast<int>(idim), idx_rdim,
                                    static_cast<int>(pos), rbase, cfg_.rope_freq_scale, 1, nullptr,
                                    cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));
                std::vector<float> iw;
                if (lw.idx_w_proj.valid()) {
                    iw.resize(static_cast<size_t>(inh));
                    gemv(lw.idx_w_proj, xn, iw.data(), nullptr);
                }
                const int64_t n_complete = n_kv / r;
                std::vector<float> scored;
                scored.reserve(static_cast<size_t>(n_kv));
                for (int64_t b = 0; b < n_complete; ++b) {
                    const float* kp = lw.qsa_pooled.data() + static_cast<size_t>(b * idim);
                    float sc = 0.0f;
                    for (int64_t ih = 0; ih < inh; ++ih) {
                        const float d = strata_cpu_dot_f32(iq.data() + static_cast<size_t>(ih * idim), kp, idim);
                        const float rval = (d > 0.0f) ? d : 0.0f;
                        sc += iw.empty() ? rval : (iw[static_cast<size_t>(ih)] * rval);
                    }
                    scored.insert(scored.end(), static_cast<size_t>(r), sc);
                }
                // Incomplete tail tokens always selected with high bias (exact QSA contract)
                scored.resize(static_cast<size_t>(n_kv), 1e9f);
                qsa_sel = strata::kernels::qsa::top_k_indices(scored.data(), n_kv, width, false);
            }
        }

        // Attention compute (GQA / sliding window / softcap / QSA sparse cells)
        const int64_t start_pos = (ls.use_sliding_window && cfg_.sliding_window > 0)
                                      ? std::max<int64_t>(0, pos - cfg_.sliding_window + 1)
                                      : 0;
        const int64_t n_ctx_span = use_qsa_sel ? static_cast<int64_t>(qsa_sel.size()) : (pos - start_pos + 1);
        const float scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : (1.0f / std::sqrt(static_cast<float>(ls.head_dim_k)));
        const int64_t gqa_ratio = ls.n_head / ls.n_head_kv;

        std::vector<float> attn_out(static_cast<size_t>(ls.n_head * ls.head_dim_v), 0.0f);
        std::vector<float> scores(static_cast<size_t>(n_ctx_span));

        for (int64_t h = 0; h < ls.n_head; ++h) {
            const int64_t kv_h = h / gqa_ratio;
            const float* qh = q.data() + static_cast<size_t>(h * ls.head_dim_k);
            const float* kh_base = lw.k_cache.data() + static_cast<size_t>(kv_h * max_ctx_ * ls.head_dim_k);
            const float* vh_base = lw.v_cache.data() + static_cast<size_t>(kv_h * max_ctx_ * ls.head_dim_v);

            for (int64_t i = 0; i < n_ctx_span; ++i) {
                const int64_t t = use_qsa_sel ? static_cast<int64_t>(qsa_sel[static_cast<size_t>(i)]) : (start_pos + i);
                float s = strata_cpu_dot_f32(qh, kh_base + static_cast<size_t>(t * ls.head_dim_k), ls.head_dim_k) * scale;
                if (cfg_.attn_logit_softcap > 0.0f) {
                    s = cfg_.attn_logit_softcap * std::tanh(s / cfg_.attn_logit_softcap);
                }
                scores[static_cast<size_t>(i)] = s;
            }
            strata_cpu_softmax_f32(scores.data(), n_ctx_span);

            float* oh = attn_out.data() + static_cast<size_t>(h * ls.head_dim_v);
            for (int64_t i = 0; i < n_ctx_span; ++i) {
                const int64_t t = use_qsa_sel ? static_cast<int64_t>(qsa_sel[static_cast<size_t>(i)]) : (start_pos + i);
                strata_cpu_axpy_f32(oh, vh_base + static_cast<size_t>(t * ls.head_dim_v), scores[static_cast<size_t>(i)], ls.head_dim_v);
            }
        }

        if (!gate.empty()) {
            for (size_t i = 0; i < attn_out.size(); ++i) {
                attn_out[i] *= (1.0f / (1.0f + std::exp(-gate[i])));
            }
        }
        gemv(lw.wo, attn_out.data(), out, lw.bo.empty() ? nullptr : lw.bo.data());
    }

    void run_mamba2_layer(const LayerSpec& ls, LayerRuntime& lw, const float* xn, float* out) {
        const int64_t d_inner  = ls.ssm_d_inner;
        const int64_t d_state  = ls.ssm_d_state;
        const int64_t d_conv   = ls.ssm_d_conv;
        const int64_t n_heads  = ls.ssm_n_heads;
        const int64_t head_dim = ls.ssm_head_dim;
        const int64_t n_groups = ls.ssm_n_groups;
        const int64_t conv_dim = d_inner + 2 * n_groups * d_state;
        const int64_t in_proj_dim = d_inner + conv_dim + n_heads;

        std::vector<float> zxbcdt(static_cast<size_t>(in_proj_dim));
        gemv(lw.ssm_in, xn, zxbcdt.data(), nullptr);

        const float* z_in   = zxbcdt.data();
        const float* xbc_in = zxbcdt.data() + d_inner;
        const float* dt_raw = zxbcdt.data() + d_inner + conv_dim;

        // Causal depthwise Conv1D + SiLU
        std::vector<float> xbc_act(static_cast<size_t>(conv_dim));
        for (int64_t ch = 0; ch < conv_dim; ++ch) {
            const float* w = lw.ssm_conv_w.data() + static_cast<size_t>(ch * d_conv);
            float acc = lw.ssm_conv_b.empty() ? 0.0f : lw.ssm_conv_b[static_cast<size_t>(ch)];
            for (int64_t k = 0; k < d_conv - 1; ++k) {
                acc += lw.conv_state[static_cast<size_t>(k * conv_dim + ch)] * w[k];
                if (k + 1 < d_conv - 1) {
                    lw.conv_state[static_cast<size_t>(k * conv_dim + ch)] =
                        lw.conv_state[static_cast<size_t>((k + 1) * conv_dim + ch)];
                }
            }
            const float cur = xbc_in[ch];
            if (d_conv > 1) lw.conv_state[static_cast<size_t>((d_conv - 2) * conv_dim + ch)] = cur;
            acc += cur * w[d_conv - 1];
            xbc_act[static_cast<size_t>(ch)] = acc / (1.0f + std::exp(-acc));
        }

        // SSD State Update + output with skip D and SiLU(z) gating
        std::vector<float> y(static_cast<size_t>(d_inner), 0.0f);
        const int64_t heads_per_group = std::max<int64_t>(1, n_heads / n_groups);
        for (int64_t h = 0; h < n_heads; ++h) {
            const int64_t g = h / heads_per_group;
            const float* B_g = xbc_act.data() + d_inner + g * d_state;
            const float* C_g = xbc_act.data() + d_inner + (n_groups + g) * d_state;

            float dt_pre = dt_raw[h] + (lw.ssm_dt_bias.empty() ? 0.0f : lw.ssm_dt_bias[static_cast<size_t>(h)]);
            float dt = (dt_pre > 20.0f) ? dt_pre : std::log1p(std::exp(dt_pre));
            float a_val = lw.ssm_a[static_cast<size_t>(h)];
            if (a_val > 0.0f) a_val = -std::exp(a_val);
            const float dA = std::exp(dt * a_val);
            const float d_skip = lw.ssm_d.empty() ? 0.0f : lw.ssm_d[static_cast<size_t>(h)];

            for (int64_t p = 0; p < head_dim; ++p) {
                const int64_t idx = h * head_dim + p;
                const float x_hp = xbc_act[static_cast<size_t>(idx)];
                float* S_hp = lw.ssm_state.data() + static_cast<size_t>(idx * d_state);
                float yh = d_skip * x_hp;
                for (int64_t n = 0; n < d_state; ++n) {
                    const float s_new = dA * S_hp[n] + (dt * B_g[n]) * x_hp;
                    S_hp[n] = s_new;
                    yh += s_new * C_g[n];
                }
                const float zv = z_in[idx];
                y[static_cast<size_t>(idx)] = yh * (zv / (1.0f + std::exp(-zv)));
            }
        }

        // Gated Group RMSNorm
        if (!lw.ssm_norm_w.empty()) {
            const int64_t gsize = d_inner / n_groups;
            for (int64_t g = 0; g < n_groups; ++g) {
                float* yg = y.data() + static_cast<size_t>(g * gsize);
                const float* wg = lw.ssm_norm_w.data() + static_cast<size_t>(g * gsize);
                strata_cpu_rmsnorm_f32(yg, wg, yg, gsize, cfg_.rms_eps, 0);
            }
        }

        gemv(lw.ssm_out, y.data(), out, nullptr);
    }

    // Gated DeltaNet step (Qwen3-Next / Qwen3.5 hybrid linear attention), mirroring Strata's fused_gdn contract:
    //   conv: 4-tap causal Conv1D + SiLU over all channels, then per-head L2 norm of the q and k channels
    //   gate[hv] = exp(softplus(alpha.x + dt[hv]) * ssm_a[hv]),  beta[hv] = sigmoid(beta.x)
    //   S <- g S + k (beta (v - g S^T k))^T ;  o = (S^T q) / sqrt(d) ;  y = rmsnorm(o) * gamma * silu(z)
    void run_gdn_layer(const LayerSpec& ls, LayerRuntime& lw, const float* xn, float* out) {
        const int64_t C = ls.gdn_conv_channels;
        const int64_t D = ls.gdn_d_state;
        const int64_t HK = ls.gdn_hk;
        const int64_t HV = ls.gdn_hv;

        std::vector<float> qkv(static_cast<size_t>(C));
        gemv(lw.gdn_qkv, xn, qkv.data(), nullptr);
        std::vector<float> z(static_cast<size_t>(HV * D));
        gemv(lw.gdn_zg, xn, z.data(), nullptr);

        std::vector<float> gate(static_cast<size_t>(HV));
        std::vector<float> beta(static_cast<size_t>(HV));
        {
            std::vector<float> ar(static_cast<size_t>(HV));
            std::vector<float> br(static_cast<size_t>(HV));
            gemv(lw.gdn_alpha_w, xn, ar.data(), nullptr);
            gemv(lw.gdn_beta_w, xn, br.data(), nullptr);
            for (int64_t h = 0; h < HV; ++h) {
                const float dt = lw.gdn_dt.empty() ? 0.0f : lw.gdn_dt[static_cast<size_t>(h)];
                const float a = lw.gdn_a.empty() ? 0.0f : lw.gdn_a[static_cast<size_t>(h)];
                const float sp = (ar[static_cast<size_t>(h)] + dt > 20.0f)
                                     ? (ar[static_cast<size_t>(h)] + dt)
                                     : std::log1p(std::exp(ar[static_cast<size_t>(h)] + dt));
                gate[static_cast<size_t>(h)] = std::exp(sp * a);
                const float b = br[static_cast<size_t>(h)];
                beta[static_cast<size_t>(h)] = 1.0f / (1.0f + std::exp(-b));
            }
        }

        // 4-tap causal conv + SiLU, history [channel][3] (oldest first), taps contiguous per channel.
        std::vector<float> hc(static_cast<size_t>(C));
        for (int64_t c = 0; c < C; ++c) {
            const float* w = lw.gdn_conv_w.data() + static_cast<size_t>(c * 4);
            float* hist = lw.gdn_conv_hist.data() + static_cast<size_t>(c * 3);
            const float cur = qkv[static_cast<size_t>(c)];
            const float acc = hist[0] * w[0] + hist[1] * w[1] + hist[2] * w[2] + cur * w[3];
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = cur;
            hc[static_cast<size_t>(c)] = acc / (1.0f + std::exp(-acc));  // SiLU
        }
        // Per-head L2 norm over the q and k channels (the first 2*HK heads), eps as the native l2_norm.
        const int64_t qk_chans = 2 * HK * D;
        for (int64_t h = 0; h < qk_chans / D; ++h) {
            float* head = hc.data() + static_cast<size_t>(h * D);
            float s = 0.0f;
            for (int64_t j = 0; j < D; ++j) s += head[j] * head[j];
            const float r = 1.0f / std::sqrt(s + cfg_.rms_eps);
            for (int64_t j = 0; j < D; ++j) head[j] *= r;
        }

        // Gated delta rule per value head; key head kh = hv * HK / HV (repeat-interleave sharing).
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> y(static_cast<size_t>(HV * D), 0.0f);
        std::vector<float> o(static_cast<size_t>(D));
        std::vector<float> u(static_cast<size_t>(D));
        for (int64_t hv = 0; hv < HV; ++hv) {
            const int64_t kh = (hv * HK) / HV;
            const float* q = hc.data() + static_cast<size_t>(hv * D);
            const float* k = hc.data() + static_cast<size_t>(HK * D + kh * D);
            const float* v = hc.data() + static_cast<size_t>(qk_chans + hv * D);
            const float g = gate[static_cast<size_t>(hv)];
            const float b = beta[static_cast<size_t>(hv)];
            float* S = lw.gdn_state.data() + static_cast<size_t>(hv * D * D);

            for (int64_t j = 0; j < D; ++j) {  // u = b * (v - g * S^T k), then S <- g S + k u^T
                float dot = 0.0f;
                for (int64_t dk = 0; dk < D; ++dk) dot += S[static_cast<size_t>(dk * D + j)] * k[dk];
                u[static_cast<size_t>(j)] = b * (v[j] - g * dot);
            }
            for (int64_t dk = 0; dk < D; ++dk) {
                const float kv = k[dk];
                float* Srow = S + static_cast<size_t>(dk * D);
                for (int64_t j = 0; j < D; ++j) Srow[j] = g * Srow[j] + kv * u[j];
            }
            for (int64_t j = 0; j < D; ++j) {  // o = (S^T q) / sqrt(D)
                float dot = 0.0f;
                for (int64_t dk = 0; dk < D; ++dk) dot += q[dk] * S[static_cast<size_t>(dk * D + j)];
                o[static_cast<size_t>(j)] = dot * inv_sqrt_d;
            }
            // Per-head RMS norm * gamma * silu(z)
            float s = 0.0f;
            for (int64_t j = 0; j < D; ++j) s += o[static_cast<size_t>(j)] * o[static_cast<size_t>(j)];
            const float r = 1.0f / std::sqrt(s / static_cast<float>(D) + cfg_.rms_eps);
            const float* gam = lw.gdn_gamma.empty() ? nullptr : lw.gdn_gamma.data();
            const float* zh = z.data() + static_cast<size_t>(hv * D);
            float* yh = y.data() + static_cast<size_t>(hv * D);
            for (int64_t j = 0; j < D; ++j) {
                const float zg = zh[j];
                yh[j] = o[static_cast<size_t>(j)] * r * (gam ? gam[j] : 1.0f) *
                        (zg / (1.0f + std::exp(-zg)));  // SiLU(z)
            }
        }
        gemv(lw.gdn_out, y.data(), out, nullptr);
    }

    void run_dense_ffn_layer(const LayerSpec& ls, LayerRuntime& lw, const float* xn, float* out) {
        const int64_t n_ff = ls.n_ff;
        std::vector<float> act(static_cast<size_t>(n_ff));

        const bool no_gate = !lw.ffn_gate.valid();
        if (no_gate && lw.ffn_up.valid()) {
            // Gate-less dense FFN (gptneox / Pythia / StarCoder2): plain GeLU on the up projection.
            gemv(lw.ffn_up, xn, act.data(), lw.ffn_up_b.empty() ? nullptr : lw.ffn_up_b.data());
            if (cfg_.use_gelu_plain) {
                // StarCoder2: exact (erf) GeLU, matching HF activation="gelu".
                for (float& v : act) {
                    v = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f));
                }
            } else {
                // gptneox / Pythia: gelu_new (tanh approximation), matching HF GPTNeoX.
                for (float& v : act) {
                    v = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                }
            }
        } else if (ls.has_fused_gate_up) {
            std::vector<float> gu(static_cast<size_t>(2 * n_ff));
            gemv(lw.ffn_up, xn, gu.data(), lw.ffn_up_b.empty() ? nullptr : lw.ffn_up_b.data());
            if (cfg_.use_geglu) strata_cpu_gelu_mul_f32(gu.data(), gu.data() + n_ff, act.data(), n_ff);
            else                strata_cpu_silu_mul_f32(gu.data(), gu.data() + n_ff, act.data(), n_ff);
        } else {
            std::vector<float> gate(static_cast<size_t>(n_ff));
            std::vector<float> up(static_cast<size_t>(n_ff));
            gemv(lw.ffn_gate, xn, gate.data(), lw.ffn_gate_b.empty() ? nullptr : lw.ffn_gate_b.data());
            gemv(lw.ffn_up,   xn, up.data(),   lw.ffn_up_b.empty()   ? nullptr : lw.ffn_up_b.data());
            if (cfg_.use_geglu) strata_cpu_gelu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
            else                strata_cpu_silu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
        }
        gemv(lw.ffn_down, act.data(), out, lw.ffn_down_b.empty() ? nullptr : lw.ffn_down_b.data());
    }

    void run_moe_layer(const LayerSpec& ls, LayerRuntime& lw, const float* xn, float* out) {
        const int64_t ne = cfg_.n_expert;
        const int64_t k = std::min<int64_t>(cfg_.n_expert_used, ne);
        std::vector<float> rlogits(static_cast<size_t>(ne));
        gemv(lw.moe_router, xn, rlogits.data(), lw.moe_router_b.empty() ? nullptr : lw.moe_router_b.data());

        if (cfg_.moe_sigmoid_gate) {
            for (float& v : rlogits) v = 1.0f / (1.0f + std::exp(-v));
        } else {
            strata_cpu_softmax_f32(rlogits.data(), ne);
        }

        std::vector<int64_t> idx(static_cast<size_t>(ne));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int64_t a, int64_t b) { return rlogits[static_cast<size_t>(a)] > rlogits[static_cast<size_t>(b)]; });

        std::vector<float> weights(static_cast<size_t>(k));
        float wsum = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            weights[static_cast<size_t>(i)] = rlogits[static_cast<size_t>(idx[static_cast<size_t>(i)])];
            wsum += weights[static_cast<size_t>(i)];
        }
        if (cfg_.norm_topk_prob && wsum > 0.0f) {
            for (float& w : weights) w = (w / wsum) * cfg_.moe_weights_scale;
        }

        const int64_t n_ff = ls.n_ff;
        std::vector<float> gate(static_cast<size_t>(n_ff));
        std::vector<float> up(static_cast<size_t>(n_ff));
        std::vector<float> act(static_cast<size_t>(n_ff));
        std::vector<float> eout(static_cast<size_t>(cfg_.n_embd));

        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = idx[static_cast<size_t>(i)];
            const float w = weights[static_cast<size_t>(i)];
            if (lw.gate_exps.valid()) {
                gemv_slice(lw.gate_exps, e, xn, gate.data(), nullptr);
                gemv_slice(lw.up_exps,   e, xn, up.data(),   nullptr);
                if (cfg_.use_geglu) strata_cpu_gelu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
                else                strata_cpu_silu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
                gemv_slice(lw.down_exps, e, act.data(), eout.data(), nullptr);
            } else {
                gemv(lw.exp_gate[static_cast<size_t>(e)], xn, gate.data(), nullptr);
                gemv(lw.exp_up[static_cast<size_t>(e)],   xn, up.data(),   nullptr);
                if (cfg_.use_geglu) strata_cpu_gelu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
                else                strata_cpu_silu_mul_f32(gate.data(), up.data(), act.data(), n_ff);
                gemv(lw.exp_down[static_cast<size_t>(e)], act.data(), eout.data(), nullptr);
            }
            strata_cpu_axpy_f32(out, eout.data(), w, cfg_.n_embd);
        }

        // Optional shared expert (Qwen2-MoE / DeepSeek2)
        if (ls.has_shared_expert && lw.shexp_gate.valid() && lw.shexp_down.valid()) {
            const int64_t sff = lw.shexp_gate.rows;
            std::vector<float> sg(static_cast<size_t>(sff)), su(static_cast<size_t>(sff)), sa(static_cast<size_t>(sff));
            gemv(lw.shexp_gate, xn, sg.data(), nullptr);
            gemv(lw.shexp_up,   xn, su.data(), nullptr);
            if (cfg_.use_geglu) strata_cpu_gelu_mul_f32(sg.data(), su.data(), sa.data(), sff);
            else                strata_cpu_silu_mul_f32(sg.data(), su.data(), sa.data(), sff);
            gemv(lw.shexp_down, sa.data(), eout.data(), nullptr);
            float sscale = 1.0f;
            if (lw.shexp_gate_inp.valid()) {
                float gv = 0.0f;
                gemv(lw.shexp_gate_inp, xn, &gv, nullptr);
                sscale = 1.0f / (1.0f + std::exp(-gv));
            }
            strata_cpu_axpy_f32(out, eout.data(), sscale, cfg_.n_embd);
        }
    }

    const GgufModel& model_;
    ModelConfig cfg_;
    int64_t max_ctx_ = 4096;
    int n_threads_ = 1;
    std::string dump_dir_;

    RawTensorView emb_;
    RawTensorView lm_head_;
    std::vector<float> out_norm_w_, out_norm_b_;
    std::vector<float> rope_freq_factors_;
    std::vector<LayerRuntime> layers_;
};

}  // namespace strata::universal
