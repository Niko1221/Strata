// engine/src/universal_gguf/universal_config.hpp
// Dynamic GGUF architecture & per-layer configuration parser for Strata's Universal Native Runner.
// Supports dense/MoE Transformers (Llama, Qwen2/3, Qwen2/3-MoE, Gemma/2/3, Phi3, Mistral3,
// InternLM2, StarCoder2, Command-R, Granite, OLMo2, Mixtral, etc.), QSA (Query-Sparse Attention),
// and Mamba-2 (SSD) / Hybrid Mamba-2+Attention+MoE architectures (mamba2, jamba, nemotron_h,
// bamba, granitehybrid, plamo2).
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "universal_cpu_isa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::universal {

enum class LayerMixer : uint8_t {
    None = 0,
    Attention = 1,
    QSA = 2,
    Mamba2 = 3,
    GDN = 4,   // Gated DeltaNet (Qwen3-Next / Qwen3.5 hybrid linear-attention layers)
};

struct LayerSpec {
    LayerMixer mixer = LayerMixer::None;
    bool has_ffn = false;
    bool has_moe = false;
    bool has_shared_expert = false;
    bool has_fused_qkv = false;
    bool has_fused_gate_up = false;
    bool has_attn_gate = false;
    bool has_q_gate_interleaved = false;
    bool has_qk_norm = false;
    bool has_post_attn_norm = false;
    bool has_post_ffn_norm = false;
    bool has_ffn_norm = false;
    bool use_sliding_window = false;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim_k = 0;
    int64_t head_dim_v = 0;
    int64_t n_ff = 0;
    // QSA per-layer parameters
    int64_t qsa_idx_n_head = 0;
    int64_t qsa_idx_dim = 0;
    int64_t qsa_idx_block = 4;
    int64_t qsa_idx_top_k = 2048;
    // Mamba-2 per-layer parameters
    int64_t ssm_d_inner = 0;
    int64_t ssm_d_state = 0;
    int64_t ssm_d_conv = 4;
    int64_t ssm_n_heads = 0;
    int64_t ssm_head_dim = 0;
    int64_t ssm_n_groups = 1;
    bool ssm_dt_b_c_rms = false;
    // GDN (Gated DeltaNet) per-layer parameters
    int64_t gdn_hk = 0;             // key heads (ssm.group_count)
    int64_t gdn_hv = 0;             // value heads (ssm.time_step_rank)
    int64_t gdn_d_state = 0;        // square head width (ssm.state_size)
    int64_t gdn_conv_channels = 0;  // 2*hk*d + hv*d (the fused qkv rows)
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim_k = 0;
    int64_t head_dim_v = 0;
    int64_t n_ff = 0;
    int64_t n_vocab = 0;
    int64_t n_ctx_train = 4096;

    // GLM Loop (GLM-5.x "loop transformer"): MLA + DSA indexer + repeated block region.
    bool is_mla = false;             // DeepSeek-style absorbed-MLA attention (K-only cache)
    int64_t mla_q_lora = 0;          // attn.q_lora_rank
    int64_t mla_kv_lora = 0;         // attn.kv_lora_rank
    int64_t mla_qk_nope = 0;         // decompressed qk head without rope part
    int64_t mla_rope = 0;            // rope width inside the MLA head
    int64_t mla_v_head = 0;          // decompressed v head
    int64_t idx_heads = 0;           // DSA lightning indexer heads
    int64_t idx_dim = 0;             // DSA indexer head width
    int64_t idx_top_k = 0;           // DSA indexer top-k
    int64_t loop_start = 0;          // first looped physical block
    int64_t loop_end = 0;            // one past the last looped physical block
    int64_t loop_count = 0;          // total passes over the looped region (2 for GLM-5.4)
    int64_t n_visits = 0;            // physical blocks + repeated window slots
    float loop_gate_eps = 1.1920929e-7f; // the loop gate normalizes with FLT_EPSILON
    std::vector<uint8_t> indexer_full;   // per physical block: 1 = layer owns the indexer

    // Norm & activation
    float rms_eps = 1e-5f;
    bool use_layernorm = false;
    bool use_parallel_residual = false; // gptneox: attn & FFN deltas both from the same pre-block x
    bool norm_add_one = false;       // Gemma / Gemma2 / Gemma3: (1 + weight)
    bool use_geglu = false;          // Gemma / Gemma2 / Gemma3: GeLU-tanh(gate) * up
    bool use_gelu_plain = false;     // StarCoder2: plain GeLU(up) with no gate

    // Scaling & softcaps
    float emb_scale = 1.0f;          // Gemma: sqrt(n_embd)
    float attn_scale = 0.0f;         // 0 => 1/sqrt(head_dim_k); Gemma2 uses 1/sqrt(query_pre_attn_scalar)
    float attn_logit_softcap = 0.0f; // Gemma2: 50.0
    float final_logit_softcap = 0.0f;// Gemma2: 30.0
    float residual_scale = 1.0f;     // Granite: residual_multiplier
    float logit_scale = 1.0f;        // Granite / Command-R: logit_scale

    // Sliding window
    int64_t sliding_window = 0;
    int64_t sliding_window_pattern = 0; // Gemma2: 2 (even layers sliding), Gemma3: 6 (every 6th full)

    // RoPE
    int64_t rope_dim = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_base_local = 10000.0f; // Gemma3 local sliding layers
    float rope_freq_scale = 1.0f;
    bool rope_neox = false;
    float yarn_attn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int64_t yarn_orig_ctx = 0;

    // MoE defaults
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;
    int64_t n_ff_exp = 0;
    int64_t n_ff_shexp = 0;
    bool norm_topk_prob = false;
    bool moe_sigmoid_gate = false;
    float moe_weights_scale = 1.0f;

    // Mamba-2 defaults
    int64_t ssm_d_inner = 0;
    int64_t ssm_d_state = 0;
    int64_t ssm_d_conv = 4;
    int64_t ssm_n_heads = 0;
    int64_t ssm_n_groups = 1;
    bool ssm_dt_b_c_rms = false;

    // Tokenizer / EOS defaults
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    bool tied_embeddings = false;

    std::vector<LayerSpec> layers;
};

inline int64_t meta_i64(const GgufFile& f, const std::string& key, int64_t def = 0) {
    const MetaValue* v = f.get(key);
    if (!v || !v->is_num()) return def;
    if (v->type == MetaType::F32 || v->type == MetaType::F64) return static_cast<int64_t>(v->f);
    return static_cast<int64_t>(v->u);
}

inline int64_t meta_arr_or_i64(const GgufFile& f, const std::string& key, int64_t idx, int64_t def = 0) {
    const MetaValue* v = f.get(key);
    if (!v) return def;
    if (v->type == MetaType::ARRAY) {
        if (idx >= 0 && static_cast<size_t>(idx) < v->items.size() && v->items[static_cast<size_t>(idx)].is_num()) {
            const auto& it = v->items[static_cast<size_t>(idx)];
            return (it.type == MetaType::F32 || it.type == MetaType::F64) ? static_cast<int64_t>(it.f)
                                                                          : static_cast<int64_t>(it.u);
        }
        return def;
    }
    if (v->is_num()) {
        return (v->type == MetaType::F32 || v->type == MetaType::F64) ? static_cast<int64_t>(v->f)
                                                                      : static_cast<int64_t>(v->u);
    }
    return def;
}

inline float meta_f32(const GgufFile& f, const std::string& key, float def = 0.0f) {
    const MetaValue* v = f.get(key);
    if (!v || !v->is_num()) return def;
    return static_cast<float>(v->num());
}

inline bool meta_bool(const GgufFile& f, const std::string& key, bool def = false) {
    const MetaValue* v = f.get(key);
    if (!v || !v->is_num()) return def;
    return v->u != 0;
}

inline std::string meta_str(const GgufFile& f, const std::string& key, const std::string& def = "") {
    const MetaValue* v = f.get(key);
    if (!v || v->type != MetaType::STRING) return def;
    return v->s;
}

inline bool arch_uses_neox_rope(const std::string& arch) {
    return arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" || arch == "qwen3moe" ||
           arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
           arch == "gemma" || arch == "gemma2" || arch == "gemma3" || arch == "gemma3n" ||
           arch == "phi2" || arch == "phi3" || arch == "phimoe" ||
           arch == "starcoder2" || arch == "gptneox" || arch == "olmo2" || arch == "olmoe" ||
           arch == "smollm3" || arch == "stablelm" || arch == "nemotron" || arch == "nemotron_h" ||
           arch == "bamba" || arch == "granitehybrid" || arch == "plamo2" || arch == "jamba" ||
           arch == "internlm2" || arch == "cohere2" || arch == "command-r";
}

inline ModelConfig parse_universal_config(const GgufModel& model) {
    const GgufFile& m = model.meta();
    ModelConfig c;
    c.arch = meta_str(m, "general.architecture", "llama");
    c.name = meta_str(m, "general.name", c.arch);
    const std::string p = c.arch + ".";

    c.n_layers    = meta_i64(m, p + "block_count", 0);
    c.n_embd      = meta_i64(m, p + "embedding_length", 0);
    c.n_head      = meta_arr_or_i64(m, p + "attention.head_count", 0, 0);
    c.n_head_kv   = meta_arr_or_i64(m, p + "attention.head_count_kv", 0, c.n_head);
    c.n_ff        = meta_arr_or_i64(m, p + "feed_forward_length", 0, 0);
    c.n_ctx_train = meta_i64(m, p + "context_length", 4096);
    c.n_vocab     = meta_i64(m, p + "vocab_size", 0);

    // Infer vocab & embedding dims from token_embd.weight if omitted in metadata.
    if (const TensorInfo* emb = model.find("token_embd.weight")) {
        if (emb->shape.size() >= 2) {
            if (c.n_embd <= 0) c.n_embd = static_cast<int64_t>(emb->shape[0]);
            if (c.n_vocab <= 0) c.n_vocab = static_cast<int64_t>(emb->shape[1]);
        }
    }
    if (c.n_layers <= 0 || c.n_embd <= 0 || c.n_vocab <= 0) {
        throw std::runtime_error("universal_gguf: incomplete model metadata (layers=" +
                                 std::to_string(c.n_layers) + ", embd=" + std::to_string(c.n_embd) +
                                 ", vocab=" + std::to_string(c.n_vocab) + ")");
    }

    c.head_dim_k = meta_i64(m, p + "attention.key_length",
                            (c.n_head > 0) ? (c.n_embd / c.n_head) : 0);
    c.head_dim_v = meta_i64(m, p + "attention.value_length", c.head_dim_k);

    if (m.get(p + "attention.layer_norm_rms_epsilon")) {
        c.rms_eps = meta_f32(m, p + "attention.layer_norm_rms_epsilon", 1e-5f);
        c.use_layernorm = false;
    } else if (m.get(p + "attention.layer_norm_epsilon")) {
        c.rms_eps = meta_f32(m, p + "attention.layer_norm_epsilon", 1e-5f);
        c.use_layernorm = (model.find("output_norm.bias") != nullptr ||
                           model.find("blk.0.attn_norm.bias") != nullptr);
    } else {
        c.rms_eps = 1e-5f;
        c.use_layernorm = (model.find("output_norm.bias") != nullptr);
    }

    // Architecture-specific normalization, activation, scaling, softcap defaults.
    const bool is_gemma_family = (c.arch == "gemma" || c.arch == "gemma2" || c.arch == "gemma3");
    if (is_gemma_family) {
        // In GGUF, Gemma norm weights already have +1 baked in by convert_hf_to_gguf.py!
        // Only add_one if a custom GGUF explicitly signals it (standard GGUF stores w+1).
        c.norm_add_one = false;
        c.use_geglu = true;
        c.emb_scale = std::sqrt(static_cast<float>(c.n_embd));
        if (c.arch == "gemma2") {
            const float pre_scalar = meta_f32(m, p + "attention.key_length", static_cast<float>(c.head_dim_k));
            c.attn_scale = (pre_scalar > 0.0f) ? (1.0f / std::sqrt(pre_scalar)) : 0.0f;
            c.attn_logit_softcap = meta_f32(m, p + "attn_logit_softcapping", 50.0f);
            c.final_logit_softcap = meta_f32(m, p + "final_logit_softcapping", 30.0f);
            c.sliding_window = meta_i64(m, p + "attention.sliding_window", 4096);
            c.sliding_window_pattern = 2;
        } else if (c.arch == "gemma3") {
            c.sliding_window = meta_i64(m, p + "attention.sliding_window", 1024);
            c.sliding_window_pattern = meta_i64(m, p + "attention.sliding_window_pattern", 6);
            c.rope_freq_base_local = meta_f32(m, p + "rope.local_freq_base", 10000.0f);
        }
    }
    if (c.arch == "starcoder2") {
        c.use_gelu_plain = true;
    }
    // gptneox (GPT-NeoX / Pythia): parallel residual by default, metadata may override.
    if (c.arch == "gptneox") {
        c.use_parallel_residual = meta_bool(m, p + "use_parallel_residual", true);
    }
    if (c.arch == "granite" || c.arch == "granitehybrid") {
        c.emb_scale = meta_f32(m, p + "embedding_scale", 1.0f);
        c.residual_scale = meta_f32(m, p + "residual_scale", 1.0f);
        c.logit_scale = meta_f32(m, p + "logit_scale", 1.0f);
        if (c.logit_scale > 0.0f) c.logit_scale = 1.0f / c.logit_scale; // GGUF stores divisor
        const float as = meta_f32(m, p + "attention.scale", 0.0f);
        if (as > 0.0f) c.attn_scale = as;
    }
    if (c.arch == "command-r" || c.arch == "cohere2") {
        const float ls = meta_f32(m, p + "logit_scale", 0.0f);
        if (ls > 0.0f) c.logit_scale = ls;
    }

    if (c.sliding_window == 0) {
        c.sliding_window = meta_i64(m, p + "attention.sliding_window", 0);
    }

    // RoPE parameters
    c.rope_dim = meta_i64(m, p + "rope.dimension_count", c.head_dim_k);
    c.rope_freq_base = meta_f32(m, p + "rope.freq_base", 10000.0f);
    const std::string rope_scaling_type = meta_str(m, p + "rope.scaling.type", "none");
    const float rope_factor = meta_f32(m, p + "rope.scaling.factor", 1.0f);
    if (rope_factor > 0.0f && rope_scaling_type != "none") {
        c.rope_freq_scale = 1.0f / rope_factor;
    } else {
        c.rope_freq_scale = meta_f32(m, p + "rope.scale_linear", 1.0f);
        if (c.rope_freq_scale > 1.0f) c.rope_freq_scale = 1.0f / c.rope_freq_scale;
    }
    if (rope_scaling_type == "yarn") {
        c.yarn_orig_ctx = meta_i64(m, p + "rope.scaling.original_context_length", 0);
        c.yarn_attn_factor = meta_f32(m, p + "rope.scaling.attn_factor", 1.0f);
        c.yarn_beta_fast = meta_f32(m, p + "rope.scaling.beta_fast", 32.0f);
        c.yarn_beta_slow = meta_f32(m, p + "rope.scaling.beta_slow", 1.0f);
    }
    c.rope_neox = arch_uses_neox_rope(c.arch);

    // MoE defaults
    c.n_expert      = meta_i64(m, p + "expert_count", 0);
    c.n_expert_used = meta_i64(m, p + "expert_used_count", 0);
    c.n_ff_exp      = meta_i64(m, p + "expert_feed_forward_length", c.n_ff);
    c.n_ff_shexp    = meta_i64(m, p + "expert_shared_feed_forward_length",
                               c.n_ff_exp * std::max<int64_t>(1, meta_i64(m, p + "expert_shared_count", 1)));
    c.norm_topk_prob = (c.arch == "qwen3moe" || c.arch == "mixtral" || c.arch == "deepseek2" ||
                        c.arch == "phimoe" || meta_bool(m, p + "expert_weights_norm", false));
    c.moe_sigmoid_gate = (meta_i64(m, p + "expert_gating_func", 1) == 2);
    c.moe_weights_scale = meta_f32(m, p + "expert_weights_scale", 1.0f);

    // Mamba-2 defaults
    c.ssm_d_inner  = meta_i64(m, p + "ssm.inner_size", 0);
    c.ssm_d_state  = meta_i64(m, p + "ssm.state_size", 0);
    c.ssm_d_conv   = meta_i64(m, p + "ssm.conv_kernel", 4);
    c.ssm_n_heads  = meta_i64(m, p + "ssm.time_step_rank", 0);
    c.ssm_n_groups = meta_i64(m, p + "ssm.group_count", 1);
    c.ssm_dt_b_c_rms = meta_bool(m, p + "ssm.dt_b_c_rms", false);

    c.bos_id = static_cast<int32_t>(meta_i64(m, "tokenizer.ggml.bos_token_id", -1));
    c.eos_id = static_cast<int32_t>(meta_i64(m, "tokenizer.ggml.eos_token_id", -1));
    c.tied_embeddings = (model.find("output.weight") == nullptr);

    // GLM Loop (glm-loop): MLA + DSA lightning indexer + a block region that runs twice.
    if (c.arch == "glm-loop") {
        c.is_mla = true;
        c.mla_q_lora  = meta_i64(m, p + "attention.q_lora_rank", 0);
        c.mla_kv_lora = meta_i64(m, p + "attention.kv_lora_rank", 0);
        c.mla_rope    = meta_i64(m, p + "rope.dimension_count", 64);
        c.mla_v_head  = meta_i64(m, p + "attention.value_length_mla", c.head_dim_v);
        // key_length = kv_lora + rope (the K-only cache row); key_length_mla = decompressed qk head.
        const int64_t klen_mla = meta_i64(m, p + "attention.key_length_mla", 0);
        c.mla_qk_nope = (klen_mla > 0) ? (klen_mla - c.mla_rope) : 0;
        if (c.mla_q_lora <= 0 || c.mla_kv_lora <= 0 || c.mla_qk_nope <= 0) {
            // fall back to the tensor shapes: attn_k_b is {qk_nope, kv_lora, n_head}
            if (const TensorInfo* tkb = model.find("blk.0.attn_k_b.weight"); tkb && tkb->shape.size() >= 3) {
                if (c.mla_qk_nope <= 0)  c.mla_qk_nope  = static_cast<int64_t>(tkb->shape[0]);
                if (c.mla_kv_lora <= 0)  c.mla_kv_lora = static_cast<int64_t>(tkb->shape[1]);
                if (c.n_head <= 0)       c.n_head      = static_cast<int64_t>(tkb->shape[2]);
            }
        }
        c.head_dim_k = c.mla_kv_lora + c.mla_rope;  // K-only cache row width
        c.head_dim_v = c.mla_v_head;
        c.idx_heads  = meta_i64(m, p + "attention.indexer.head_count", 0);
        c.idx_dim    = meta_i64(m, p + "attention.indexer.key_length", 0);
        c.idx_top_k  = meta_i64(m, p + "attention.indexer.top_k", 2048);
        c.n_head_kv  = 1;  // absorbed MLA: one latent KV "head"
        c.loop_start = meta_i64(m, p + "loop.start", 0);
        c.loop_end   = meta_i64(m, p + "loop.end", 0);
        c.loop_count = meta_i64(m, p + "loop.count", 0);
        if (c.mla_qk_nope <= 0 || c.mla_v_head <= 0 || c.idx_heads <= 0 || c.idx_dim <= 0) {
            throw std::runtime_error("universal_gguf: unresolvable glm-loop MLA/indexer dims");
        }
        if (c.loop_count != 2 || c.loop_start <= 0 || c.loop_end <= c.loop_start || c.loop_end > c.n_layers) {
            throw std::runtime_error("universal_gguf: invalid glm-loop loop.* metadata");
        }
        c.n_visits = c.n_layers + (c.loop_end - c.loop_start);
        c.indexer_full.assign(static_cast<size_t>(c.n_layers), 1);
        if (const MetaValue* it = m.get(p + "attention.indexer.types");
            it && it->type == MetaType::ARRAY) {
            for (int64_t l = 0; l < c.n_layers; ++l) {
                if (l >= static_cast<int64_t>(it->items.size())) break;
                const auto& e = it->items[static_cast<size_t>(l)];
                const bool full = e.is_num() ? (e.u != 0) : (e.s == "full");
                c.indexer_full[static_cast<size_t>(l)] = full ? 1 : 0;
            }
        }
    }

    // Per-layer auto-detection (handles dense, MoE, QSA, Mamba-2, and Hybrid Mamba-2+Attn+MoE!).
    c.layers.resize(static_cast<size_t>(c.n_layers));
    for (int64_t l = 0; l < c.n_layers; ++l) {
        LayerSpec& ls = c.layers[static_cast<size_t>(l)];
        const std::string lp = "blk." + std::to_string(l) + ".";

        const bool has_ssm = (model.find(lp + "ssm_in.weight") != nullptr &&
                              model.find(lp + "ssm_out.weight") != nullptr);
        // DeepSeek-style absorbed MLA (GLM-5.x / glm-loop): q_a + kv_a_mqa projections.
        const bool has_mla = (model.find(lp + "attn_q_a.weight") != nullptr &&
                              model.find(lp + "attn_kv_a_mqa.weight") != nullptr);
        const bool has_q = (model.find(lp + "attn_q.weight") != nullptr ||
                            model.find(lp + "attn_qkv.weight") != nullptr);
        const bool has_qsa_idx = (model.find(lp + "indexer.q_proj.weight") != nullptr &&
                                  model.find(lp + "indexer.k_proj.weight") != nullptr);

        // GDN (Qwen3-Next / Qwen3.5): fused in-projection lives in attn_qkv, so ssm_in is absent while
        // ssm_out + ssm_a are present.  Must be tested before the plain-attention branch.
        const bool has_gdn = (!has_ssm &&
                              model.find(lp + "ssm_out.weight") != nullptr &&
                              model.find(lp + "ssm_a") != nullptr &&
                              model.find(lp + "attn_qkv.weight") != nullptr);
        if (has_gdn) {
            ls.mixer = LayerMixer::GDN;
            if (const TensorInfo* t_a = model.find(lp + "ssm_a")) {
                if (!t_a->shape.empty()) ls.gdn_hv = static_cast<int64_t>(t_a->shape[0]);
            }
            if (const TensorInfo* t_g = model.find(lp + "ssm_norm.weight")) {
                if (!t_g->shape.empty()) ls.gdn_d_state = static_cast<int64_t>(t_g->shape[0]);
            }
            if (const TensorInfo* t_qkv = model.find(lp + "attn_qkv.weight")) {
                if (t_qkv->shape.size() >= 2) ls.gdn_conv_channels = static_cast<int64_t>(t_qkv->shape[1]);
            }
            if (ls.gdn_d_state > 0 && ls.gdn_hv > 0) {
                ls.gdn_hk = (ls.gdn_conv_channels / ls.gdn_d_state - ls.gdn_hv) / 2;
            }
            if (ls.gdn_hk <= 0 || ls.gdn_hv <= 0 || ls.gdn_d_state <= 0 || ls.gdn_conv_channels <= 0) {
                throw std::runtime_error("universal_gguf: unresolvable GDN dims at " + lp +
                                         " (hk=" + std::to_string(ls.gdn_hk) +
                                         ", hv=" + std::to_string(ls.gdn_hv) +
                                         ", d=" + std::to_string(ls.gdn_d_state) +
                                         ", C=" + std::to_string(ls.gdn_conv_channels) + ")");
            }
        } else if (has_mla) {
            ls.mixer = LayerMixer::Attention;
            ls.n_head = c.n_head;
            ls.n_head_kv = 1;
            ls.head_dim_k = c.head_dim_k;   // kv_lora_rank + rope (the K-only cache row)
            ls.head_dim_v = c.mla_v_head;
        } else if (has_ssm) {
            ls.mixer = LayerMixer::Mamba2;
            ls.ssm_d_inner  = c.ssm_d_inner;
            ls.ssm_d_state  = c.ssm_d_state;
            ls.ssm_d_conv   = c.ssm_d_conv;
            ls.ssm_n_heads  = c.ssm_n_heads;
            ls.ssm_n_groups = std::max<int64_t>(1, c.ssm_n_groups);
            ls.ssm_dt_b_c_rms = c.ssm_dt_b_c_rms;
            // Infer exact Mamba-2 dims from tensors if metadata is absent or per-layer.
            if (const TensorInfo* t_out = model.find(lp + "ssm_out.weight")) {
                if (t_out->shape.size() >= 2) ls.ssm_d_inner = static_cast<int64_t>(t_out->shape[0]);
            }
            if (const TensorInfo* t_a = model.find(lp + "ssm_a")) {
                if (t_a->elements() > 0) ls.ssm_n_heads = static_cast<int64_t>(t_a->elements());
            }
            if (const TensorInfo* t_conv = model.find(lp + "ssm_conv1d.weight")) {
                if (t_conv->shape.size() >= 2) {
                    ls.ssm_d_conv = static_cast<int64_t>(t_conv->shape[0]);
                    const int64_t conv_dim = static_cast<int64_t>(t_conv->shape[1]);
                    if (ls.ssm_d_state <= 0 && conv_dim > ls.ssm_d_inner) {
                        ls.ssm_d_state = (conv_dim - ls.ssm_d_inner) / (2 * ls.ssm_n_groups);
                    }
                }
            }
            if (ls.ssm_n_heads > 0 && ls.ssm_d_inner > 0) {
                ls.ssm_head_dim = ls.ssm_d_inner / ls.ssm_n_heads;
            }
        } else if (has_q) {
            ls.mixer = has_qsa_idx ? LayerMixer::QSA : LayerMixer::Attention;
            ls.has_fused_qkv = (model.find(lp + "attn_qkv.weight") != nullptr &&
                                model.find(lp + "attn_q.weight") == nullptr);
            ls.n_head = meta_arr_or_i64(m, p + "attention.head_count", l, c.n_head);
            ls.n_head_kv = meta_arr_or_i64(m, p + "attention.head_count_kv", l, c.n_head_kv);
            if (ls.n_head_kv <= 0) ls.n_head_kv = ls.n_head;
            ls.head_dim_k = c.head_dim_k;
            ls.head_dim_v = c.head_dim_v;
            if (const TensorInfo* tq = model.find(lp + "attn_q.weight")) {
                if (tq->shape.size() >= 2 && ls.n_head > 0) {
                    const int64_t q_rows = static_cast<int64_t>(tq->shape[1]);
                    if (q_rows == 2 * ls.n_head * ls.head_dim_k) {
                        ls.has_q_gate_interleaved = true;
                    } else if (ls.head_dim_k <= 0) {
                        ls.head_dim_k = q_rows / ls.n_head;
                        ls.head_dim_v = ls.head_dim_k;
                    }
                }
            }
            ls.has_attn_gate = (model.find(lp + "attn_gate.weight") != nullptr);
            ls.has_qk_norm = (model.find(lp + "attn_q_norm.weight") != nullptr &&
                              model.find(lp + "attn_k_norm.weight") != nullptr);
            if (c.sliding_window > 0) {
                if (c.sliding_window_pattern == 2) {
                    ls.use_sliding_window = ((l % 2) == 0);
                } else if (c.sliding_window_pattern > 2) {
                    ls.use_sliding_window = (((l + 1) % c.sliding_window_pattern) != 0);
                } else {
                    ls.use_sliding_window = true;
                }
            }
            if (has_qsa_idx) {
                const TensorInfo* iq = model.find(lp + "indexer.q_proj.weight");
                const TensorInfo* ik = model.find(lp + "indexer.k_proj.weight");
                ls.qsa_idx_dim = (ik && ik->shape.size() >= 2) ? static_cast<int64_t>(ik->shape[1]) : 128;
                const int64_t iq_rows = (iq && iq->shape.size() >= 2) ? static_cast<int64_t>(iq->shape[1]) : 512;
                ls.qsa_idx_n_head = (ls.qsa_idx_dim > 0) ? (iq_rows / ls.qsa_idx_dim) : 4;
                ls.qsa_idx_block = meta_arr_or_i64(m, p + "attention.compress_ratios", l,
                                                   meta_i64(m, p + "qsa.block_size", 4));
                if (ls.qsa_idx_block <= 0) ls.qsa_idx_block = 4;
                ls.qsa_idx_top_k = meta_i64(m, p + "attention.index_topk",
                                            meta_i64(m, p + "qsa.top_k", 2048));
            }
        }

        ls.has_post_attn_norm = (model.find(lp + "post_attention_norm.weight") != nullptr);
        ls.has_post_ffn_norm  = (model.find(lp + "post_ffw_norm.weight") != nullptr);
        ls.has_ffn_norm       = (model.find(lp + "ffn_norm.weight") != nullptr);

        // Detect MoE vs Dense FFN vs no-FFN (hybrid layers)
        const bool has_router = (model.find(lp + "ffn_gate_inp.weight") != nullptr);
        const bool has_exps = (model.find(lp + "ffn_gate_exps.weight") != nullptr ||
                               model.find(lp + "ffn_gate.0.weight") != nullptr);
        if (has_router && has_exps && c.n_expert > 0) {
            ls.has_moe = true;
            ls.has_ffn = true;
            ls.has_shared_expert = (model.find(lp + "ffn_gate_shexp.weight") != nullptr &&
                                    model.find(lp + "ffn_down_shexp.weight") != nullptr);
            ls.n_ff = c.n_ff_exp;
        } else if (model.find(lp + "ffn_down.weight") != nullptr) {
            ls.has_ffn = true;
            const TensorInfo* td = model.find(lp + "ffn_down.weight");
            ls.n_ff = (td && !td->shape.empty()) ? static_cast<int64_t>(td->shape[0]) : c.n_ff;
            ls.has_fused_gate_up = (model.find(lp + "ffn_gate.weight") == nullptr &&
                                    model.find(lp + "ffn_up.weight") != nullptr &&
                                    model.find(lp + "ffn_up.weight")->shape.size() >= 2 &&
                                    static_cast<int64_t>(model.find(lp + "ffn_up.weight")->shape[1]) == 2 * ls.n_ff);
        }
    }
    return c;
}

}  // namespace strata::universal
