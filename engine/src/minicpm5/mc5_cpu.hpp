// mc5_cpu.hpp — Portable CPU reference forward pass & sampler for MiniCPM5-15B-A2.5B.
// Also provides the cold-expert execution helper used by the HIP hybrid offload backend.
#pragma once

#include "mc5_model.hpp"
#include "strata/core/lora_adapter.hpp"
#include "strata/core/minicpm5_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace strata::mc5 {

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float repeat_penalty = 1.0f;
    int seed = -1;
};

struct KvCache {
    int max_ctx = 0;
    int n_layers = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    std::vector<float> k; // [layer][pos][kv_head * head_dim]
    std::vector<float> v;

    void init(const ModelConfig& cfg, int ctx) {
        max_ctx = ctx;
        n_layers = cfg.n_layers;
        n_head_kv = cfg.n_head_kv;
        head_dim = cfg.head_dim;
        const size_t total = (size_t)n_layers * max_ctx * n_head_kv * head_dim;
        k.assign(total, 0.0f);
        v.assign(total, 0.0f);
    }

    size_t kv_dim() const noexcept { return (size_t)n_head_kv * head_dim; }

    float* k_ptr(int layer, int pos) noexcept {
        return k.data() + ((size_t)layer * max_ctx + pos) * kv_dim();
    }
    const float* k_ptr(int layer, int pos) const noexcept {
        return k.data() + ((size_t)layer * max_ctx + pos) * kv_dim();
    }
    float* v_ptr(int layer, int pos) noexcept {
        return v.data() + ((size_t)layer * max_ctx + pos) * kv_dim();
    }
    const float* v_ptr(int layer, int pos) const noexcept {
        return v.data() + ((size_t)layer * max_ctx + pos) * kv_dim();
    }
};

inline void rms_norm(const float* x, const float* w, int n, float eps, float* out) noexcept {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void apply_rope(float* vec, int n_heads, int head_dim, int n_rot, int pos, float theta) noexcept {
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(theta, (float)(2 * i) / (float)n_rot);
            const float angle = (float)pos * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float v0 = vh[i];
            const float v1 = vh[i + half];
            vh[i] = v0 * c - v1 * s;
            vh[i + half] = v0 * s + v1 * c;
        }
    }
}

inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoidf_fast(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

inline void run_swiglu_cpu(
    const uint8_t* gate_w, uint32_t gate_t,
    const uint8_t* up_w, uint32_t up_t,
    const uint8_t* down_w, uint32_t down_t,
    int n_embd, int n_ff,
    const float* x, float* gate_buf, float* up_buf, float* out_buf) noexcept {
    matvec(gate_w, gate_t, n_ff, n_embd, x, gate_buf);
    matvec(up_w, up_t, n_ff, n_embd, x, up_buf);
    for (int i = 0; i < n_ff; ++i) gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
    matvec(down_w, down_t, n_embd, n_ff, gate_buf, out_buf);
}

inline void apply_lora_cpu(
    const std::vector<strata::core::LoraAdapter>* loras,
    const std::string& canon_name,
    const float* x, float* y,
    int in_dim, int out_dim) noexcept {
    if (!loras || loras->empty()) return;
    for (const auto& adapter : *loras) {
        const auto* lp = adapter.find(canon_name);
        if (!lp || lp->in_features != in_dim || lp->out_features != out_dim || lp->rank <= 0) continue;
        const int r = lp->rank;
        const float sc = lp->scale;
        float stack_h[256];
        std::vector<float> heap_h;
        float* h = (r <= 256) ? stack_h : (heap_h.resize(r), heap_h.data());
        for (int k = 0; k < r; ++k) {
            const float* ar = lp->a.data() + (size_t)k * in_dim;
            float s = 0.0f;
            for (int i = 0; i < in_dim; ++i) s += ar[i] * x[i];
            h[k] = s * sc;
        }
        for (int o = 0; o < out_dim; ++o) {
            const float* br = lp->b.data() + (size_t)o * r;
            float s = 0.0f;
            for (int k = 0; k < r; ++k) s += br[k] * h[k];
            y[o] += s;
        }
    }
}

inline void run_single_expert_cpu(
    const LayerWeights& lw, const ModelConfig& cfg, int layer_idx, int expert_id,
    const float* x_norm, float* gate_buf, float* up_buf, float* out_buf,
    const std::vector<strata::core::LoraAdapter>* loras = nullptr) noexcept {
    const uint8_t* gw = lw.ffn_gate_exps.expert_ptr(expert_id);
    const uint8_t* uw = lw.ffn_up_exps.expert_ptr(expert_id);
    const uint8_t* dw = lw.ffn_down_exps.expert_ptr(expert_id);
    matvec(gw, lw.ffn_gate_exps.type, cfg.n_ff, cfg.n_embd, x_norm, gate_buf);
    matvec(uw, lw.ffn_up_exps.type, cfg.n_ff, cfg.n_embd, x_norm, up_buf);
    if (loras && !loras->empty()) {
        const std::string epfx = "blk." + std::to_string(layer_idx) + ".exp." + std::to_string(expert_id) + ".";
        apply_lora_cpu(loras, epfx + "ffn_gate", x_norm, gate_buf, cfg.n_embd, cfg.n_ff);
        apply_lora_cpu(loras, epfx + "ffn_up", x_norm, up_buf, cfg.n_embd, cfg.n_ff);
    }
    for (int i = 0; i < cfg.n_ff; ++i) gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
    matvec(dw, lw.ffn_down_exps.type, cfg.n_embd, cfg.n_ff, gate_buf, out_buf);
    if (loras && !loras->empty()) {
        const std::string epfx = "blk." + std::to_string(layer_idx) + ".exp." + std::to_string(expert_id) + ".";
        apply_lora_cpu(loras, epfx + "ffn_down", gate_buf, out_buf, cfg.n_ff, cfg.n_embd);
    }
}

/// Forward one token at position `pos`, updating `kv`. Writes logits[n_vocab].
inline void forward_token_cpu(
    const Mc5Model& model, int32_t token_id, int pos, KvCache& kv, std::vector<float>& logits,
    const std::vector<strata::core::LoraAdapter>* loras = nullptr,
    const std::vector<int>* tap_layers = nullptr,
    std::vector<float>* taps_out = nullptr) {
    const auto& cfg = model.cfg;
    const int N = cfg.n_embd;
    const int H = cfg.n_head;
    const int HKV = cfg.n_head_kv;
    const int HD = cfg.head_dim;
    const int QDIM = H * HD;
    const int KVDIM = HKV * HD;
    const int group = H / HKV;
    const float attn_scale = 1.0f / std::sqrt((float)HD);

    if (taps_out) taps_out->clear();

    std::vector<float> x(N, 0.0f);
    std::vector<float> xn(N, 0.0f);
    std::vector<float> q(QDIM, 0.0f);
    std::vector<float> gate(QDIM, 0.0f);
    std::vector<float> attn_out(QDIM, 0.0f);
    std::vector<float> proj(N, 0.0f);
    std::vector<float> scores(pos + 1, 0.0f);

    const int max_ff = std::max({cfg.n_ff_dense, cfg.n_ff, cfg.n_ff_shexp});
    std::vector<float> ffn_g(max_ff, 0.0f);
    std::vector<float> ffn_u(max_ff, 0.0f);
    std::vector<float> ffn_acc(N, 0.0f);
    std::vector<float> ffn_tmp(N, 0.0f);
    std::vector<float> router_logits(cfg.n_expert, 0.0f);
    std::vector<int32_t> top_ids(cfg.top_k, 0);
    std::vector<float> top_w(cfg.top_k, 0.0f);

    // 1. Token embedding lookup
    const int32_t tid = std::clamp(token_id, 0, cfg.n_vocab - 1);
    const size_t emb_rb = row_bytes(model.token_embd.type, N);
    dequant_row(model.token_embd.data + (size_t)tid * emb_rb, model.token_embd.type, N, x.data());

    // 2. Transformer layers
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& lw = model.layers[l];
        const std::string pfx = "blk." + std::to_string(l) + ".";

        // Pre-attention RMSNorm
        rms_norm(x.data(), lw.attn_norm.data(), N, cfg.rms_eps, xn.data());

        // Q, K, V, and separate attention gate (no Q/K norm in MiniCPM5!)
        matvec(lw.attn_q.data, lw.attn_q.type, QDIM, N, xn.data(), q.data());
        float* k_cur = kv.k_ptr(l, pos);
        float* v_cur = kv.v_ptr(l, pos);
        matvec(lw.attn_k.data, lw.attn_k.type, KVDIM, N, xn.data(), k_cur);
        matvec(lw.attn_v.data, lw.attn_v.type, KVDIM, N, xn.data(), v_cur);
        matvec(lw.attn_gate.data, lw.attn_gate.type, QDIM, N, xn.data(), gate.data());

        apply_lora_cpu(loras, pfx + "attn_q", xn.data(), q.data(), N, QDIM);
        apply_lora_cpu(loras, pfx + "attn_k", xn.data(), k_cur, N, KVDIM);
        apply_lora_cpu(loras, pfx + "attn_v", xn.data(), v_cur, N, KVDIM);
        apply_lora_cpu(loras, pfx + "attn_gate", xn.data(), gate.data(), N, QDIM);

        // RoPE
        apply_rope(q.data(), H, HD, cfg.n_rot, pos, cfg.rope_theta);
        apply_rope(k_cur, HKV, HD, cfg.n_rot, pos, cfg.rope_theta);

        // Grouped-Query Attention with causal mask
        for (int h = 0; h < H; ++h) {
            const int kvh = h / group;
            const float* qh = q.data() + (size_t)h * HD;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int t = 0; t <= pos; ++t) {
                const float* kt = kv.k_ptr(l, t) + (size_t)kvh * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; ++d) s += qh[d] * kt[d];
                s *= attn_scale;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            const float inv_e = 1.0f / sum_e;
            float* oh = attn_out.data() + (size_t)h * HD;
            std::fill(oh, oh + HD, 0.0f);
            for (int t = 0; t <= pos; ++t) {
                const float p = scores[t] * inv_e;
                const float* vt = kv.v_ptr(l, t) + (size_t)kvh * HD;
                for (int d = 0; d < HD; ++d) oh[d] += p * vt[d];
            }
        }

        // Separate attention gate: attn_out *= sigmoid(gate)
        for (int i = 0; i < QDIM; ++i) attn_out[i] *= sigmoidf_fast(gate[i]);

        // Output projection + residual
        matvec(lw.attn_output.data, lw.attn_output.type, N, QDIM, attn_out.data(), proj.data());
        apply_lora_cpu(loras, pfx + "attn_output", attn_out.data(), proj.data(), QDIM, N);
        for (int i = 0; i < N; ++i) x[i] += proj[i];

        // Pre-FFN RMSNorm
        rms_norm(x.data(), lw.ffn_norm.data(), N, cfg.rms_eps, xn.data());

        if (lw.is_dense) {
            matvec(lw.ffn_gate.data, lw.ffn_gate.type, cfg.n_ff_dense, N, xn.data(), ffn_g.data());
            matvec(lw.ffn_up.data, lw.ffn_up.type, cfg.n_ff_dense, N, xn.data(), ffn_u.data());
            apply_lora_cpu(loras, pfx + "ffn_gate", xn.data(), ffn_g.data(), N, cfg.n_ff_dense);
            apply_lora_cpu(loras, pfx + "ffn_up", xn.data(), ffn_u.data(), N, cfg.n_ff_dense);
            for (int i = 0; i < cfg.n_ff_dense; ++i) ffn_g[i] = silu(ffn_g[i]) * ffn_u[i];
            matvec(lw.ffn_down.data, lw.ffn_down.type, N, cfg.n_ff_dense, ffn_g.data(), ffn_acc.data());
            apply_lora_cpu(loras, pfx + "ffn_down", ffn_g.data(), ffn_acc.data(), cfg.n_ff_dense, N);
            for (int i = 0; i < N; ++i) x[i] += ffn_acc[i];
        } else {
            // Router logits [n_expert]
            for (int e = 0; e < cfg.n_expert; ++e) {
                const float* rw = lw.router_weight.data() + (size_t)e * N;
                float s = 0.0f;
                for (int i = 0; i < N; ++i) s += rw[i] * xn[i];
                router_logits[e] = s;
            }
            strata::core::minicpm5_router(
                router_logits.data(),
                lw.router_bias.empty() ? nullptr : lw.router_bias.data(),
                1, cfg.n_expert, cfg.top_k,
                cfg.expert_weights_scale, cfg.expert_weights_norm,
                top_ids.data(), top_w.data());

            std::fill(ffn_acc.begin(), ffn_acc.end(), 0.0f);
            for (int r = 0; r < cfg.top_k; ++r) {
                run_single_expert_cpu(lw, cfg, l, top_ids[r], xn.data(), ffn_g.data(), ffn_u.data(), ffn_tmp.data(), loras);
                const float w = top_w[r];
                for (int i = 0; i < N; ++i) ffn_acc[i] += w * ffn_tmp[i];
            }

            // Ungated shared expert
            matvec(lw.ffn_gate_shexp.data, lw.ffn_gate_shexp.type, cfg.n_ff_shexp, N, xn.data(), ffn_g.data());
            matvec(lw.ffn_up_shexp.data, lw.ffn_up_shexp.type, cfg.n_ff_shexp, N, xn.data(), ffn_u.data());
            apply_lora_cpu(loras, pfx + "ffn_gate_shexp", xn.data(), ffn_g.data(), N, cfg.n_ff_shexp);
            apply_lora_cpu(loras, pfx + "ffn_up_shexp", xn.data(), ffn_u.data(), N, cfg.n_ff_shexp);
            for (int i = 0; i < cfg.n_ff_shexp; ++i) ffn_g[i] = silu(ffn_g[i]) * ffn_u[i];
            matvec(lw.ffn_down_shexp.data, lw.ffn_down_shexp.type, N, cfg.n_ff_shexp, ffn_g.data(), ffn_tmp.data());
            apply_lora_cpu(loras, pfx + "ffn_down_shexp", ffn_g.data(), ffn_tmp.data(), cfg.n_ff_shexp, N);
            for (int i = 0; i < N; ++i) x[i] += ffn_acc[i] + ffn_tmp[i];
        }

        if (tap_layers && taps_out) {
            for (int tidx : *tap_layers) {
                if (tidx == l) {
                    taps_out->insert(taps_out->end(), x.begin(), x.end());
                    break;
                }
            }
        }
    }

    // 3. Final norm & LM head
    rms_norm(x.data(), model.output_norm.data(), N, cfg.rms_eps, xn.data());
    logits.resize(cfg.n_vocab);
    matvec(model.output_weight.data, model.output_weight.type, cfg.n_vocab, N, xn.data(), logits.data());
    apply_lora_cpu(loras, "output", xn.data(), logits.data(), N, cfg.n_vocab);
}

inline int32_t sample_token(
    std::vector<float>& logits,
    const std::vector<int32_t>& history,
    const SamplingParams& sp,
    std::mt19937& rng) {
    const int V = (int)logits.size();
    if (sp.repeat_penalty > 1.0f && !history.empty()) {
        const size_t start = history.size() > 64 ? history.size() - 64 : 0;
        for (size_t i = start; i < history.size(); ++i) {
            const int32_t t = history[i];
            if (t >= 0 && t < V) {
                if (logits[t] > 0.0f) logits[t] /= sp.repeat_penalty;
                else logits[t] *= sp.repeat_penalty;
            }
        }
    }
    if (sp.temperature <= 0.0f) {
        return (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    const float inv_t = 1.0f / sp.temperature;
    for (float& l : logits) l *= inv_t;

    const int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    const float max_l = logits[idx[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(logits[idx[i]] - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int keep = k;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= sp.top_p) { keep = i + 1; break; }
        }
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.begin() + keep);
    return idx[dist(rng)];
}

inline double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace strata::mc5
