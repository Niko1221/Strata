// geometry: read the nemotron_h_moe geometry from the GGUF metadata.
// src/nemotron/nemotron_geometry.cpp - read the nemotron_h_moe geometry from the GGUF metadata.
#include "geometry/geometry.hpp"

#include <cstdio>

namespace strata::nemotron {
namespace {

uint64_t uget(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    return v ? v->u : 0;
}

double fget(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    return v ? v->num() : 0.0;
}

}  // namespace

std::string read_geometry(const GgufFile& g, Geometry& out) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "nemotron_h_moe") return "not a nemotron_h_moe file";
    out = Geometry{};
    out.n_layers = uget(g, "nemotron_h_moe.block_count");
    out.nextn = uget(g, "nemotron_h_moe.nextn_predict_layers");
    out.n_trunk = out.n_layers > out.nextn ? out.n_layers - out.nextn : out.n_layers;
    out.n_embd = uget(g, "nemotron_h_moe.embedding_length");
    out.n_vocab = uget(g, "nemotron_h_moe.vocab_size");
    out.context_length = uget(g, "nemotron_h_moe.context_length");
    out.n_head = uget(g, "nemotron_h_moe.attention.head_count");
    out.key_len = uget(g, "nemotron_h_moe.attention.key_length");
    out.value_len = uget(g, "nemotron_h_moe.attention.value_length");
    out.rope_dim = uget(g, "nemotron_h_moe.rope.dimension_count");
    out.rope_freq_base = fget(g, "nemotron_h_moe.rope.freq_base");
    out.eps = fget(g, "nemotron_h_moe.attention.layer_norm_rms_epsilon");
    if (out.eps == 0.0) out.eps = fget(g, "nemotron_h_moe.attention.layer_norm_epsilon");
    out.ssm_state = uget(g, "nemotron_h_moe.ssm.state_size");
    out.ssm_group = uget(g, "nemotron_h_moe.ssm.group_count");
    out.ssm_dt_rank = uget(g, "nemotron_h_moe.ssm.time_step_rank");
    out.ssm_inner = uget(g, "nemotron_h_moe.ssm.inner_size");
    out.ssm_conv = uget(g, "nemotron_h_moe.ssm.conv_kernel");
    out.n_expert = uget(g, "nemotron_h_moe.expert_count");
    out.n_expert_used = uget(g, "nemotron_h_moe.expert_used_count");
    out.n_expert_shared = uget(g, "nemotron_h_moe.expert_shared_count");
    out.expert_ff = uget(g, "nemotron_h_moe.expert_feed_forward_length");
    out.shared_ff = uget(g, "nemotron_h_moe.expert_shared_feed_forward_length");
    out.expert_group = uget(g, "nemotron_h_moe.expert_group_count");
    out.expert_weights_norm = uget(g, "nemotron_h_moe.expert_weights_norm");
    out.expert_weights_scale = fget(g, "nemotron_h_moe.expert_weights_scale");
    if (out.n_layers == 0 || out.n_embd == 0) return "nemotron_h_moe: block_count / embedding_length are 0";
    const MetaValue* kv = g.get("nemotron_h_moe.attention.head_count_kv");
    const MetaValue* ff = g.get("nemotron_h_moe.feed_forward_length");
    if (!kv || kv->items.size() < out.n_layers || !ff || ff->items.size() < out.n_layers)
        return "nemotron_h_moe: per-layer arrays (head_count_kv / feed_forward_length) are short";
    out.is_attn.assign((size_t) out.n_layers, 0);
    out.is_moe.assign((size_t) out.n_layers, 0);
    out.kv_heads.assign((size_t) out.n_layers, 0);
    out.ff.assign((size_t) out.n_layers, 0);
    for (uint64_t l = 0; l < out.n_layers; ++l) {
        const uint32_t h = (uint32_t) kv->items[(size_t) l].u;
        const uint32_t f = (uint32_t) ff->items[(size_t) l].u;
        out.kv_heads[(size_t) l] = h;
        out.ff[(size_t) l] = f;
        if (h > 0) {
            out.is_attn[(size_t) l] = 1;
            ++out.n_attn_layers;
        } else {
            ++out.n_mamba_layers;
        }
        if (f > 0) {
            out.is_moe[(size_t) l] = 1;
            ++out.n_moe_layers;
        }
    }
    return {};
}

std::string summary(const Geometry& g) {
    char buf[1024];
    unsigned long long kv0 = 0;
    for (size_t i = 0; i < g.kv_heads.size(); ++i)
        if (g.kv_heads[i] > 0) {
            kv0 = g.kv_heads[i];
            break;
        }
    std::snprintf(buf, sizeof buf,
                  "nemotron_h_moe: NVIDIA Nemotron 3.5 Lightning\n"
                  "  layers: %llu (%llu trunk + %llu nextn); attention %llu, mamba-2 %llu, MoE %llu\n"
                  "  attention: heads %llu, kv %llu (per layer), k/v %llu/%llu, rope %llu, base %.0f, eps %.1e\n"
                  "  mamba-2: state %llu, groups %llu, dt_rank %llu, inner %llu, conv %llu\n"
                  "  moe: experts %llu, used %llu, shared %llu, ff %llu, shared_ff %llu, group %llu, norm %llu, scale %.2f\n"
                  "  embd %llu, vocab %llu, context %llu\n",
                  (unsigned long long) g.n_layers, (unsigned long long) g.n_trunk, (unsigned long long) g.nextn,
                  (unsigned long long) g.n_attn_layers, (unsigned long long) g.n_mamba_layers,
                  (unsigned long long) g.n_moe_layers, (unsigned long long) g.n_head, kv0,
                  (unsigned long long) g.key_len, (unsigned long long) g.value_len, (unsigned long long) g.rope_dim,
                  g.rope_freq_base, g.eps, (unsigned long long) g.ssm_state, (unsigned long long) g.ssm_group,
                  (unsigned long long) g.ssm_dt_rank, (unsigned long long) g.ssm_inner, (unsigned long long) g.ssm_conv,
                  (unsigned long long) g.n_expert, (unsigned long long) g.n_expert_used,
                  (unsigned long long) g.n_expert_shared, (unsigned long long) g.expert_ff,
                  (unsigned long long) g.shared_ff, (unsigned long long) g.expert_group,
                  (unsigned long long) g.expert_weights_norm, g.expert_weights_scale, (unsigned long long) g.n_embd,
                  (unsigned long long) g.n_vocab, (unsigned long long) g.context_length);
    return buf;
}

}  // namespace strata::nemotron
