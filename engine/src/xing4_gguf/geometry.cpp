// src/xing4_gguf/geometry.cpp - Xing4.0-29B-A4B's geometry from its `xing4_0.*` metadata.
#include "strata/xing4_gguf/geometry.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cinttypes>
#include <cstdio>
#include <string>

namespace strata::xing4_0 {
namespace {

const MetaValue* get(const GgufFile& f, const char* suffix) {
    return f.get(std::string("xing4_0.") + suffix);
}

uint64_t u_or(const GgufFile& f, const char* suffix, uint64_t missing) {
    const MetaValue* v = get(f, suffix);
    return v != nullptr && v->is_num() ? v->u : missing;
}

double fl_or(const GgufFile& f, const char* suffix, double missing) {
    const MetaValue* v = get(f, suffix);
    return v != nullptr && v->is_num() ? v->num() : missing;
}

uint64_t u(const GgufFile& f, const char* suffix) {
    const MetaValue* v = get(f, suffix);
    return v != nullptr ? v->u : 0;
}

float fl(const GgufFile& f, const char* suffix) {
    const MetaValue* v = get(f, suffix);
    return v != nullptr ? (float) v->num() : 0.f;
}

}  // namespace

std::string read_geometry(const GgufFile& f, Geometry& g, int32_t max_context) {
    g = Geometry{};

    const std::string guard = check_architecture_xing4_0(f);
    if (!guard.empty()) return "guard: " + guard;

    g.block_count = (int32_t) u(f, "block_count");
    g.n_mtp_blocks = (int32_t) u(f, "nextn_predict_layers");
    g.trunk_blocks = g.block_count - g.n_mtp_blocks;
    g.dense_blocks = (int32_t) u(f, "leading_dense_block_count");

    g.hidden_dim = (int32_t) u(f, "embedding_length");
    g.dense_ff = (int32_t) u_or(f, "feed_forward_length", 0);
    g.vocab_size = (int32_t) u_or(f, "vocab_size", 0);
    g.rms_norm_eps = fl(f, "attention.layer_norm_rms_epsilon");

    // mHC: four streams, Sinkhorn-combined.  The post gate's magnitude is the reference's constant 2 (the file
    // carries no key for it; `hyper_connection.epsilon` is the Sinkhorn denominator's epsilon only).
    g.hc_mult = (int32_t) u(f, "hyper_connection.count");
    g.hc_eps = fl(f, "hyper_connection.epsilon");
    g.hc_magnitude = 2.0f;
    g.sinkhorn_iters = (int32_t) u(f, "hyper_connection.sinkhorn_iterations");
    g.hc_clamp_min = -30.0f;  // config.json mhc_h_res_clamp_min / max; the GGUF carries no key for them
    g.hc_clamp_max = 30.0f;

    // MoE: standard experts on the hidden state.  expert_dim == 0 is this family's marker (see the header).
    g.expert_dim = 0;
    g.expert_ff = (int32_t) u(f, "expert_feed_forward_length");
    g.n_experts = (int32_t) u(f, "expert_count");
    g.top_k = (int32_t) u(f, "expert_used_count");
    g.n_shared_experts = (int32_t) u(f, "expert_shared_count");
    g.swiglu_clamp = 0;
    g.gating_func = (int32_t) u(f, "expert_gating_func");
    g.routed_scale = fl(f, "expert_weights_scale");
    g.routed_scale_normalized = u_or(f, "expert_weights_norm", 0) != 0;

    g.rope_dim = (int32_t) u(f, "rope.dimension_count");
    g.rope_theta_sparse = fl(f, "rope.freq_base");
    g.rope_theta_sliding = g.rope_theta_sparse;
    g.rope_factor = fl_or(f, "rope.scaling.factor", 0);
    g.rope_orig_ctx = (double) u_or(f, "rope.scaling.original_context_length", 0);
    g.rope_beta_fast = fl_or(f, "rope.scaling.yarn_beta_fast", 0);
    g.rope_beta_slow = fl_or(f, "rope.scaling.yarn_beta_slow", 0);
    g.rope_log_multiplier = fl_or(f, "rope.scaling.yarn_log_multiplier", 0);

    g.q_lora_rank = (int32_t) u(f, "attention.q_lora_rank");
    g.kv_lora_rank = (int32_t) u(f, "attention.kv_lora_rank");
    g.qk_head_dim = (int32_t) u_or(f, "attention.key_length_mla", 0);
    g.v_head_dim = (int32_t) u_or(f, "attention.value_length_mla", 0);
    g.kv_a_width = (int32_t) u_or(f, "attention.key_length", 0);

    g.sliding_window = 0;
    g.idx_heads = g.idx_key_dim = g.idx_kpool = g.idx_top_k = 0;
    g.idx_select_tail = false;
    g.engram_heads = g.engram_head_dim = g.engram_ngram_size = g.engram_heads_per_ngram = 0;
    g.engram_pad_token = -1;
    g.engram_total_rows = 0;
    g.engram_table_type = 0;
    g.engram_row_bytes = 0;
    g.engram_tables.clear();

    // Turn terminators, from the tokenizer block (not under the xing4_0 prefix).
    const MetaValue* eos = f.get("tokenizer.ggml.eos_token_id");
    g.eos_token_id = eos && eos->is_num() ? (int32_t) eos->u : -1;
    for (const char* k : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                          "tokenizer.ggml.eom_token_id"}) {
        const MetaValue* v = f.get(k);
        if (v == nullptr || !v->is_num()) continue;
        const int32_t id = (int32_t) v->u;
        if (id < 0) continue;
        bool seen = false;
        for (int32_t have : g.stop_tokens) seen = seen || have == id;
        if (!seen) g.stop_tokens.push_back(id);
    }

    // The file carries one head count (and no window / indexer pattern): every block is full attention, the
    // last one is the draft, and the trunk's first `dense_blocks` blocks carry a plain FFN.
    const int32_t heads = (int32_t) u(f, "attention.head_count");
    g.layers.resize((size_t) g.block_count);
    int32_t ordinal = 0;
    for (int32_t b = 0; b < g.block_count; ++b) {
        LayerSpec& s = g.layers[(size_t) b];
        s.block_id = b;
        s.is_mtp = b >= g.trunk_blocks;
        s.attention = Attention::Full;
        s.n_heads = heads;
        s.expert_ordinal = (!s.is_mtp && b < g.dense_blocks) ? -1 : ordinal++;
        s.engram_table = -1;
        s.has_indexer = false;
    }
    if (ordinal != g.n_expert_ordinals())
        return "xing4_0: built " + std::to_string(ordinal) + " expert ordinals, expected " +
               std::to_string(g.n_expert_ordinals());

    g.max_context = max_context > 0 ? max_context : (int32_t) u_or(f, "context_length", 0);
    return {};
}

std::string describe(const Geometry& g) {
    char b[1600];
    std::snprintf(b, sizeof b,
                  "  blocks         %d trunk + %d draft; all full attention; %d dense FFN of %d\n"
                  "  widths         hidden %d, residual %d (%d hyper-connection streams), vocab %d\n"
                  "  attention      q_lora %d, kv_lora %d, qk %d, v %d, one shared key of %d; YaRN x%.0f (trained %d)\n"
                  "  experts        %d x top-%d, ff %d, %d shared, %d ordinals; %s scale %.3f, gate sigmoid, no clamp\n"
                  "  mHC            %d streams, Sinkhorn %d rounds; context %d",
                  g.trunk_blocks, g.n_mtp_blocks, g.dense_blocks, g.dense_ff, g.hidden_dim, g.hc_width(),
                  g.hc_mult, g.vocab_size, g.q_lora_rank, g.kv_lora_rank, g.qk_head_dim, g.v_head_dim,
                  g.kv_a_width, g.rope_factor, (int) g.rope_orig_ctx, g.n_experts, g.top_k, g.expert_ff,
                  g.n_shared_experts, g.n_expert_ordinals(), g.routed_scale_normalized ? "normalised," : "unnormalised,",
                  (double) g.routed_scale, g.hc_mult, g.sinkhorn_iters, g.max_context);
    return b;
}

}  // namespace strata::xing4_0
