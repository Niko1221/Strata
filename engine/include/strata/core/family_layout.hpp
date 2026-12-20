// include/strata/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep Flash-Next's values (the struct defaults, which every published qwen4exp file matches); for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe), no blk.* tensor the table does not name.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
    err = strata::check_architecture(meta);
    if (!err.empty()) return false;
    const strata::ModelFamily family = strata::model_family(meta);
    const std::string p = std::string(strata::model_family_arch(family)) + ".";
    g = ModelGeometry{};
    g.family = family;
    // a key the file carries replaces the default; `required` keys were checked present by the guard
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(p + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    top_k = 10;
    num("expert_used_count", top_k);
    g.n_expert_used = top_k;
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    // qwen4exp can carry its own MTP block (Qwen4-35B-A3B); qwen35moe reads the same key below
    num("nextn_predict_layers", g.n_mtp_layers);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    g.head_dim = key_length;
    // An in-file MTP block is not a Qwen3.6-only thing: Qwen4-35B-A3B (`qwen4exp`, released 2026-12-03) carries
    // its single MTP layer as blk.<block_count-1>, announced by the same key.  Flash-Next files do not carry the
    // key, so n_mtp_layers stays 0 there.  Only a build whose compiled shape has an in-file MTP block (q4_lite) reads
    // it for qwen4exp; every other shape keeps the code it had.
    if (family == strata::ModelFamily::Qwen35Moe || kCompiledGeometry.n_mtp_layers > 0)
        num("nextn_predict_layers", g.n_mtp_layers);
    if (family == strata::ModelFamily::Qwen35Moe) {
        // #6522: Ollama/llama.cpp GGUFs may encode attention.head_count_kv (and head_count) as a per-layer array
        // (e.g. [0,0,0,2] x 10); resolve via the shared helper so we never fall back to entry 0 or defaults.
        std::string per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count", block_count,
                                                               g.n_mtp_layers, g.qsa_interval, g.n_head);
        if (!per_err.empty()) { err = per_err; return false; }
        per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count_kv", block_count,
                                                  g.n_mtp_layers, g.qsa_interval, g.n_head_kv);
        if (!per_err.empty()) { err = per_err; return false; }
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
    } else {
        num("hyper_connection.count", g.hc);
        num("hyper_connection.low_rank", g.hc_lr);
        num("attention.indexer.head_count", g.idx_q_heads);
        num("attention.indexer.key_length", g.idx_key_dim);
    }
    if (family == strata::ModelFamily::NemoChonk) {
        // NemoChonk's layer types are explicit per-layer lists (check_architecture_nemochonk read and
        // validated them): full attention on a few blocks, the GDN mixer everywhere else, and a dense FFN,
        // the latent MoE, or no FFN at all after the mixer.
        std::vector<int64_t> hkv, ff, eff;
        auto per_layer = [&](const char* key, std::vector<int64_t>& out) {
            const std::string e = strata::read_per_layer_int(meta, key, block_count, out);
            if (!e.empty()) err = e;
            return e.empty();
        };
        if (!per_layer("nemochonk.attention.head_count_kv", hkv) ||
            !per_layer("nemochonk.feed_forward_length", ff) ||
            !per_layer("nemochonk.expert_feed_forward_length", eff))
            return false;
        int64_t kv = 0, dense_ff = 0, moe_ff = 0, n_attn = 0;
        for (int64_t l = 0; l < block_count; ++l) {
            if (hkv[(size_t) l] > 0) { g.attn_layer_mask |= 1ull << l; if (!kv) kv = hkv[(size_t) l]; ++n_attn; }
            if (ff[(size_t) l] > 0) { g.dense_ffn_layer_mask |= 1ull << l; dense_ff = ff[(size_t) l]; }
            if (eff[(size_t) l] > 0) { g.moe_layer_mask |= 1ull << l; moe_ff = eff[(size_t) l]; }
        }
        g.layer_masks_explicit = true;
        g.n_head_kv = kv;
        g.n_ff = moe_ff;
        g.n_ff_dense = dense_ff;
        g.n_ff_shexp = moe_ff;   // this file's shared expert is as wide as the routed experts
        num("moe_latent_size", g.n_ff_latent);
        num("expert_shared_count", g.n_expert_shared);
        // the interval is derived from the explicit mask, so n_qsa_layers() still counts the attention blocks
        if (n_attn > 0 && block_count % n_attn == 0) g.qsa_interval = block_count / n_attn;
        // the SSM conv reads the q, k and v projections: q is N wide, k 3N and v 3x the value width
        g.ssm_conv_channels = g.n_embd + 3 * g.n_embd + 3 * g.ssm_value_dim;
    }
    if (family == strata::ModelFamily::MuseGlimmer) {
        // One attention block a layer, and one SwiGLU FFN: dense, or the expertified MoE (a router and the
        // routed experts) when the file carries expert_count.  Only the attention's reach changes (3
        // sliding-window layers, then 1 full): check_architecture_muse_glimmer validated the explicit
        // pattern, so the interval rule (full attention at layer 3, 7, ...) is its split.
        g.qsa_interval = 4;
        if (meta.get(p + "expert_count") != nullptr) {
            // the expert width was read above (expert_feed_forward_length), else the dense key; the top-k
            // defaults to 1
            if (!meta.get(p + "expert_feed_forward_length")) num("feed_forward_length", g.n_ff);
            top_k = 1;
            num("expert_used_count", top_k);
            g.n_expert_used = top_k;
            g.n_ff_shexp = g.n_ff;
        } else {
            num("feed_forward_length", g.n_ff);
            g.n_expert = 1;             // no routed experts: the MoE fields are not part of this family's layout
            g.n_expert_used = 1;
            top_k = 1;
            g.n_ff_shexp = g.n_ff;
        }
        if (const strata::MetaValue* v = meta.get(p + "attention.layer_norm_rms_epsilon")) g.rms_eps = v->num();
    }
    g.n_layers = block_count - g.n_mtp_layers;
    if (family != strata::ModelFamily::NemoChonk)   // its value width is not state x heads (SSM conv input)
        g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_expert <= 0 ||
        top_k <= 0 || top_k > g.n_expert || g.n_ff <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 ||
        g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 || g.qsa_interval < 2)
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (family != strata::ModelFamily::NemoChonk && g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads)
        return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.n_layers % g.qsa_interval) return bad("the layer count is not a multiple of full_attention_interval");
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for (ModelGeometry's
/// defaults, Flash-Next's), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    const ModelGeometry& c = kCompiledGeometry;
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
    };
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    // n_mtp_layers is file layout, not a kernel shape, where the compiled shape has an in-file MTP block (q4_lite): a
    // trunk view (no MTP block) and the published file (blk.40) are the same 40-layer model and both run there.
    // Every other shape still compares it, as before.
    if constexpr (kCompiledGeometry.n_mtp_layers == 0) {
        if (g.n_mtp_layers != c.n_mtp_layers) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", "the in-file MTP layers",
                          (long long) g.n_mtp_layers, (long long) c.n_mtp_layers);
            return buf;
        }
    }
    return {};
}

enum class LayerKind { Gdn, Attention, Mtp };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
};

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    if (g.family == strata::ModelFamily::NemoChonk) {
        // NemoChonk (AtomicChat, `nemochonk`): a hybrid Mamba/GDN + full-attention stack with hyper-connections,
        // a sparse-attention indexer on the full-attention blocks, and a latent MoE.  The set below is the
        // published IQ1_S's tensor directory, one branch per per-layer list read in geometry_from_gguf.
        const int64_t V = g.ssm_value_dim, K = g.ssm_k_heads, HC = g.hc, L = g.n_ff_latent;
        add("attn_norm.weight", {N});
        add("hc_attn_mix.weight", {HC, HC});
        add("hc_attn_read.weight", {HC});
        add("hc_attn_write.weight", {HC});
        if (kind == LayerKind::Attention) {
            add("attn_q.weight", {N, g.n_head * g.head_dim});
            add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
            add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
            add("attn_output.weight", {g.n_head * g.head_dim, N});
            add("indexer.attn_k.weight", {N, g.idx_key_dim});
            add("indexer.attn_q_b.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.proj.weight", {N, g.idx_q_heads});
            add("indexer.q_norm.weight", {N});
            add("indexer.q_norm.bias", {N});
            add("indexer.k_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.bias", {g.idx_key_dim});
        } else {
            // the GDN mixer: q/k/v projections, their conv, and the state-space taps
            add("attn_q.weight", {N, N});
            add("attn_k.weight", {N, 3 * N});
            add("attn_v.weight", {N, 3 * V});
            add("attn_gate.weight", {N, V});
            add("attn_output.weight", {V, N});
            add("ssm_a.weight", {g.ssm_v_heads});
            add("ssm_alpha.weight", {N, K});
            add("ssm_beta.weight", {N, 3 * K});
            add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
            add("ssm_dt.bias", {g.ssm_v_heads});
            add("ssm_norm.weight", {V});
        }
        const bool moe = (g.moe_layer_mask >> layer) & 1ull;
        const bool dense = (g.dense_ffn_layer_mask >> layer) & 1ull;
        if (moe || dense) {
            add("ffn_norm.weight", {N});
            add("hc_ffn_mix.weight", {HC, HC});
            add("hc_ffn_read.weight", {HC});
            add("hc_ffn_write.weight", {HC});
        }
        if (moe) {
            add("hc_moe_read.weight", {HC});
            add("exp_probs_b.bias", {NE});
            add("ffn_gate_inp.weight", {N, NE});
            add("ffn_latent_down.weight", {N, L});
            add("ffn_latent_up.weight", {L, N});
            add("ffn_pre_exp_norm.weight", {N});
            add("ffn_routed_norm.weight", {L});
            add("ffn_up_exps.weight", {L, FF, NE});
            add("ffn_down_exps.weight", {FF, L, NE});
            add("ffn_up_shexp.weight", {N, FS});
            add("ffn_down_shexp.weight", {FS, N});
        }
        if (dense) {
            add("ffn_up.weight", {N, g.n_ff_dense});
            add("ffn_down.weight", {g.n_ff_dense, N});
        }
        return t;
    }
    if (g.family == strata::ModelFamily::MuseGlimmer) {
        // Muse-Glimmer (AtomicChat, `muse-glimmer`): one dense GQA block with q/k RMSNorm, an output gate and
        // sandwich post-norms, then a SwiGLU FFN, on every layer; only the attention's reach differs (the
        // 3 sliding : 1 full pattern).  The set is the published IQ2_XXS's tensor directory.
        add("attn_norm.weight", {N});
        add("attn_q.weight", {N, g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_gate.weight", {N, g.n_head * g.head_dim});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("post_attention_norm.weight", {N});
        add("ffn_norm.weight", {N});
        if (g.n_expert > 1) {
            // the expertified FFN: a router and the routed SwiGLU experts (NE experts of FF a layer)
            add("ffn_gate_inp.weight", {N, NE});
            add("ffn_gate_exps.weight", {N, FF, NE});
            add("ffn_up_exps.weight", {N, FF, NE});
            add("ffn_down_exps.weight", {FF, N, NE});
        } else {
            add("ffn_gate.weight", {N, FF});
            add("ffn_up.weight", {N, FF});
            add("ffn_down.weight", {FF, N});
        }
        add("post_ffw_norm.weight", {N});
        return t;
    }
    // MoE, every layer (the MTP block's too)
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp_shexp.weight", {N});
    add("ffn_gate_shexp.weight", {N, FS});
    add("ffn_up_shexp.weight", {N, FS});
    add("ffn_down_shexp.weight", {FS, N});
    add("ffn_gate_exps.weight", {N, FF, NE});
    add("ffn_up_exps.weight", {N, FF, NE});
    add("ffn_down_exps.weight", {FF, N, NE});
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && (kind == LayerKind::Attention || kind == LayerKind::Mtp)) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        if (g.has_hyper_connections()) {
            const int64_t H = g.hc_dim();
            add("nextn.hnorm.weight", {H});
            add("nextn.hc_head_norm.weight", {H});
            add("nextn.hc_head_down.weight", {H, g.hc_lr});
            add("nextn.hc_head_up.weight", {g.hc_lr, H});
        } else {
            add("nextn.hnorm.weight", {N});
            add("nextn.shared_head_norm.weight", {N});
        }
    }
    return t;
}

/// A tensor of layer `layer` the layout does not require but a file may carry: its absence is not an
/// error, its shape is checked when it is there (and it is a named tensor for the completeness check).
inline std::vector<TensorWant> optional_layer_tensors(const ModelGeometry& g, int64_t layer) {
    (void) layer;
    std::vector<TensorWant> t;
    // Muse-Glimmer's expertified FFN: the router's bias, when the converter wrote one
    if (g.family == strata::ModelFamily::MuseGlimmer && g.n_expert > 1) t.push_back({"exp_probs_b.bias", {g.n_expert}});
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    if (g.family == strata::ModelFamily::NemoChonk) {
        // the hyper-connection head is a 3-vector, not a 3 x hidden projection
        t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
        t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
        t.push_back({"output_norm.weight", {g.n_embd}});
        t.push_back({"hc_head_read.weight", {g.hc}});
        return t;
    }
    if (g.family == strata::ModelFamily::MuseGlimmer) {
        t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
        t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
        t.push_back({"output_norm.weight", {g.n_embd}});
        return t;
    }
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) {
    return g.family == strata::ModelFamily::Qwen35Moe || g.family == strata::ModelFamily::NemoChonk ||
           g.family == strata::ModelFamily::MuseGlimmer;
}

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape, bool required = true) {
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            if (!required) return true;
            err = "missing " + name;
            return false;
        }
        bool same = t->shape.size() == shape.size();
        for (size_t i = 0; same && i < shape.size(); ++i) same = t->shape[i] == (uint64_t) shape[i];
        if (!same && (g.family == strata::ModelFamily::NemoChonk || g.family == strata::ModelFamily::MuseGlimmer)) {
            // AtomicChat's converter pads every tensor to four dimensions ([N, M, 1, 1]); the table names the
            // dimensions that carry data, so compare with trailing 1s filled in on either side.
            same = true;
            for (size_t i = 0; same && i < std::max(t->shape.size(), shape.size()); ++i)
                same = (i < t->shape.size() ? t->shape[i] : 1u) == (i < shape.size() ? (uint64_t) shape[i] : 1u);
        }
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l) {
        for (const TensorWant& w : layer_tensors(g, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
        for (const TensorWant& w : optional_layer_tensors(g, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape, /*required*/ false)) return false;
    }
    if (layout_table_complete(g)) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) {
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
                    return false;
                }
    }
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
