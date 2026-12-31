// weights: bind the Nemotron 3.5 Lightning trunk tensors and validate shapes.
// src/nemotron/nemotron_weights.cpp - bind the Nemotron 3.5 Lightning trunk tensors and validate shapes.
#include "weights/weights.hpp"

#include <cstdio>
#include <string>

namespace strata::nemotron {

namespace {

std::string shape_str(const TensorInfo& t) {
    std::string s;
    for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(t.shape[i]);
    }
    return "[" + s + "]";
}

// Finds `name`, requires exactly `dims` (GGUF order) and returns it; appends to `err` on failure.
const TensorInfo* want(const GgufFile& f, const std::string& name, std::vector<uint64_t> dims, std::string& err) {
    const TensorInfo* t = f.find(name);
    if (!t) {
        err += "missing tensor " + name + "\n";
        return nullptr;
    }
    if (t->shape != dims) {
        err += "tensor " + name + " has shape " + shape_str(*t) + ", expected " + shape_str(TensorInfo{name, std::move(dims), 0, 0}) + "\n";
        return nullptr;
    }
    return t;
}

}  // namespace

std::string bind_weights(const GgufFile& f, const Geometry& g, Weights& w) {
    w = Weights{};
    w.file = &f;
    std::string err;

    const uint64_t e = g.n_embd;
    const uint64_t d_inner = g.ssm_inner;
    const uint64_t d_state = g.ssm_state;
    const uint64_t n_group = g.ssm_group;
    const uint64_t n_ssm_head = g.ssm_dt_rank;
    const uint64_t d_conv = g.ssm_conv;
    const uint64_t conv_dim = d_inner + 2 * n_group * d_state;
    const uint64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;
    const uint64_t key_dim = g.n_head * g.key_len;

    w.token_embd = want(f, "token_embd.weight", {e, g.n_vocab}, err);
    w.output_norm = want(f, "output_norm.weight", {e}, err);
    w.output = want(f, "output.weight", {e, g.n_vocab}, err);

    w.layers.resize((size_t)g.n_trunk);
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        LayerWeights& lw = w.layers[(size_t)il];
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.is_attn = g.is_attn[(size_t)il] != 0;
        lw.is_moe = g.is_moe[(size_t)il] != 0;
        lw.is_mamba = !lw.is_attn && !lw.is_moe;

        lw.attn_norm = want(f, p + "attn_norm.weight", {e}, err);
        if (lw.is_mamba) {
            lw.ssm_in = want(f, p + "ssm_in.weight", {e, d_in_proj}, err);
            lw.ssm_conv1d = want(f, p + "ssm_conv1d.weight", {d_conv, conv_dim}, err);
            lw.ssm_conv1d_b = want(f, p + "ssm_conv1d.bias", {conv_dim}, err);
            lw.ssm_dt_b = want(f, p + "ssm_dt.bias", {n_ssm_head}, err);
            lw.ssm_a = want(f, p + "ssm_a", {1, n_ssm_head}, err);
            lw.ssm_d = want(f, p + "ssm_d", {1, n_ssm_head}, err);
            lw.ssm_norm = want(f, p + "ssm_norm.weight", {d_inner / n_group, n_group}, err);
            lw.ssm_out = want(f, p + "ssm_out.weight", {d_inner, e}, err);
        }
        if (lw.is_attn) {
            const uint64_t kvh = g.kv_heads[(size_t)il];
            lw.attn_q = want(f, p + "attn_q.weight", {e, key_dim}, err);
            lw.attn_k = want(f, p + "attn_k.weight", {e, kvh * g.key_len}, err);
            lw.attn_v = want(f, p + "attn_v.weight", {e, kvh * g.value_len}, err);
            lw.attn_output = want(f, p + "attn_output.weight", {key_dim, e}, err);
        }
        if (lw.is_moe) {
            lw.ffn_gate_inp = want(f, p + "ffn_gate_inp.weight", {e, g.n_expert}, err);
            lw.exp_probs_b = want(f, p + "exp_probs_b.bias", {g.n_expert}, err);
            lw.ffn_up_exps = want(f, p + "ffn_up_exps.weight", {e, g.expert_ff, g.n_expert}, err);
            lw.ffn_down_exps = want(f, p + "ffn_down_exps.weight", {g.expert_ff, e, g.n_expert}, err);
            lw.ffn_up_shexp = want(f, p + "ffn_up_shexp.weight", {e, g.shared_ff}, err);
            lw.ffn_down_shexp = want(f, p + "ffn_down_shexp.weight", {g.shared_ff, e}, err);
        }
        if (!err.empty()) {
            err += "(layer " + std::to_string(il) + ")\n";
            return err;
        }
    }

    // The nextn (MTP) block lives at index n_trunk: the same block layout as the trunk layers (attention
    // plus MoE here), the extra post-attention norm and the nextn.* head tensors.  Bound as layers[n_trunk]
    // only when the model carries one (g.nextn == 1); the decode path uses it for the draft token.
    if (g.nextn > 0) {
        if (g.nextn != 1 || g.n_trunk >= g.n_layers) {
            err += "nextn: only one nextn block is supported (nextn=" + std::to_string(g.nextn) + ")\n";
            return err;
        }
        w.layers.push_back(LayerWeights{});
        LayerWeights& lw = w.layers.back();
        const uint64_t il = g.n_trunk;
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.is_attn = il < g.is_attn.size() ? g.is_attn[(size_t)il] != 0 : false;
        lw.is_moe = il < g.is_moe.size() ? g.is_moe[(size_t)il] != 0 : false;
        lw.is_mamba = !lw.is_attn && !lw.is_moe;
        lw.attn_norm = want(f, p + "attn_norm.weight", {e}, err);
        if (lw.is_attn) {
            const uint64_t kvh = g.kv_heads[(size_t)il];
            lw.attn_q = want(f, p + "attn_q.weight", {e, key_dim}, err);
            lw.attn_k = want(f, p + "attn_k.weight", {e, kvh * g.key_len}, err);
            lw.attn_v = want(f, p + "attn_v.weight", {e, kvh * g.value_len}, err);
            lw.attn_output = want(f, p + "attn_output.weight", {key_dim, e}, err);
        }
        if (lw.is_moe) {
            lw.ffn_gate_inp = want(f, p + "ffn_gate_inp.weight", {e, g.n_expert}, err);
            lw.exp_probs_b = want(f, p + "exp_probs_b.bias", {g.n_expert}, err);
            lw.ffn_up_exps = want(f, p + "ffn_up_exps.weight", {e, g.expert_ff, g.n_expert}, err);
            lw.ffn_down_exps = want(f, p + "ffn_down_exps.weight", {g.expert_ff, e, g.n_expert}, err);
            lw.ffn_up_shexp = want(f, p + "ffn_up_shexp.weight", {e, g.shared_ff}, err);
            lw.ffn_down_shexp = want(f, p + "ffn_down_shexp.weight", {g.shared_ff, e}, err);
        }
        lw.post_attn_norm = want(f, p + "post_attention_norm.weight", {e}, err);
        lw.nextn_eh_proj = want(f, p + "nextn.eh_proj.weight", {2 * e, e}, err);
        lw.nextn_enorm = want(f, p + "nextn.enorm.weight", {e}, err);
        lw.nextn_hnorm = want(f, p + "nextn.hnorm.weight", {e}, err);
        lw.nextn_shared_head_norm = want(f, p + "nextn.shared_head_norm.weight", {e}, err);
        if (!err.empty()) {
            err += "(nextn block " + std::to_string(il) + ")\n";
            return err;
        }
        w.has_nextn = true;
    }
    return err;
}

}  // namespace strata::nemotron
