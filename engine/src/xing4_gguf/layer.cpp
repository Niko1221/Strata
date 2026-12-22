// src/xing4_gguf/layer.cpp - host reference for Xing4.0's decoder layer composition.
#include "strata/xing4_gguf/layer.hpp"

#include <algorithm>
#include <cmath>

#include "strata/xing4_gguf/hc.hpp"
#include "strata/xing4_gguf/moe.hpp"
#include "strata/xing4_gguf/router.hpp"

namespace strata::xing4_0 {
namespace {

void rms_norm_rows(float* x, const float* weight, int rows, int n, float eps) {
    for (int t = 0; t < rows; ++t) {
        float* row = x + (long long) t * n;
        float mean = 0.0f;
        for (int i = 0; i < n; ++i) mean += row[i] * row[i];
        const float inv = 1.0f / std::sqrt(mean / (float) n + eps);
        for (int i = 0; i < n; ++i) row[i] = row[i] * inv * weight[i];
    }
}

bool valid(const LayerShape& s) {
    return s.n_tok > 0 && s.n_embd > 0 && s.hc > 0 && s.rms_eps > 0.0f && s.n_ff > 0 &&
           s.mla.n_tok == s.n_tok && s.mla.n_embd == s.n_embd &&
           (s.n_expert == 0 || (s.n_expert > 0 && s.top_k > 0 && s.top_k <= s.n_expert));
}

}  // namespace

long long layer_workspace_floats(const LayerShape& shape) {
    if (!valid(shape)) return 0;
    const long long n = shape.n_tok, h = shape.hc, d = shape.n_embd;
    const long long n_out = 2 * h + h * h;
    const long long mla_ws = mla_workspace_floats(shape.mla);
    if (mla_ws <= 0) return 0;
    const long long moe_scratch = std::max(shape.n_ff, shape.n_shared_ff);
    const long long logits = shape.n_expert > 0 ? (long long) shape.n_tok * shape.n_expert : 0;
    return 2 * n * h + n * h * h + 2 * n * d + n * h * d + (h * d + n_out) + mla_ws + moe_scratch + logits;
}

long long layer_router_slots(const LayerShape& shape) {
    if (!valid(shape) || shape.n_expert == 0) return 0;
    return (long long) shape.n_tok * shape.top_k;
}

bool layer_forward(const float* streams, const float* cos, const float* sin, const LayerWeights& w,
                   const LayerShape& s, float* out_streams, float* workspace, int32_t* ids, float* topk_weights) {
    if (!valid(s) || streams == nullptr || cos == nullptr || sin == nullptr || out_streams == nullptr ||
        workspace == nullptr || w.attn_hc_fn == nullptr || w.attn_hc_base == nullptr || w.attn_hc_scale == nullptr ||
        w.attn_norm == nullptr || w.q_a_weight == nullptr || w.q_a_norm == nullptr || w.q_b_weight == nullptr ||
        w.kv_a_weight == nullptr || w.kv_a_norm == nullptr || w.kv_b_weight == nullptr || w.o_weight == nullptr ||
        w.ffn_hc_fn == nullptr || w.ffn_hc_base == nullptr || w.ffn_hc_scale == nullptr || w.ffn_norm == nullptr)
        return false;
    if (s.n_expert > 0 && (ids == nullptr || topk_weights == nullptr || w.router_weight == nullptr ||
                           w.router_bias == nullptr || w.expert_gate == nullptr || w.expert_up == nullptr ||
                           w.expert_down == nullptr))
        return false;
    if (s.n_expert > 0 && s.n_shared_ff > 0 &&
        (w.shared_gate == nullptr || w.shared_up == nullptr || w.shared_down == nullptr))
        return false;
    if (s.n_expert == 0 && (w.dense_gate == nullptr || w.dense_up == nullptr || w.dense_down == nullptr))
        return false;

    const int n = s.n_tok, h = s.hc, d = s.n_embd;
    const int n_out = 2 * h + h * h;
    float* pre = workspace;
    float* post = pre + (long long) n * h;
    float* comb = post + (long long) n * h;
    float* collapsed = comb + (long long) n * h * h;
    float* y = collapsed + (long long) n * d;
    float* tmp_streams = y + (long long) n * d;
    float* hc_scratch = tmp_streams + (long long) n * h * d;
    float* mla_ws = hc_scratch + h * d + n_out;
    float* moe_scratch = mla_ws + mla_workspace_floats(s.mla);
    float* logits = moe_scratch + std::max(s.n_ff, s.n_shared_ff);

    hc_pre_streams(streams, w.attn_hc_fn, w.attn_hc_base, w.attn_hc_scale, h, d, n, s.rms_eps, s.sinkhorn_iters,
                   s.hc_eps, s.clamp_min, s.clamp_max, pre, post, comb, collapsed, hc_scratch);
    rms_norm_rows(collapsed, w.attn_norm, n, d, s.rms_eps);
    if (!mla_attention(collapsed, cos, sin, w.q_a_weight, w.q_a_norm, w.q_b_weight, w.kv_a_weight, w.kv_a_norm,
                       w.kv_b_weight, w.o_weight, s.mla, y, mla_ws))
        return false;
    hc_post_streams(post, comb, y, streams, h, d, n, tmp_streams);

    hc_pre_streams(tmp_streams, w.ffn_hc_fn, w.ffn_hc_base, w.ffn_hc_scale, h, d, n, s.rms_eps, s.sinkhorn_iters,
                   s.hc_eps, s.clamp_min, s.clamp_max, pre, post, comb, collapsed, hc_scratch);
    rms_norm_rows(collapsed, w.ffn_norm, n, d, s.rms_eps);
    if (s.n_expert == 0) {
        dense_mlp(collapsed, w.dense_gate, w.dense_up, w.dense_down, n, d, s.n_ff, y, moe_scratch);
    } else {
        for (int t = 0; t < n; ++t)
            for (int e = 0; e < s.n_expert; ++e) {
                float v = 0.0f;
                for (int i = 0; i < d; ++i) v += w.router_weight[(long long) e * d + i] * collapsed[(long long) t * d + i];
                logits[(long long) t * s.n_expert + e] = v;
            }
        if (!router_topk_sigmoid(logits, w.router_bias, s.n_expert, s.top_k, n, s.routed_scale, ids, topk_weights))
            return false;
        if (!standard_moe(collapsed, w.expert_gate, w.expert_up, w.expert_down, w.shared_gate, w.shared_up,
                          w.shared_down, ids, topk_weights, n, d, s.n_ff, s.n_expert, s.top_k, s.n_shared_ff, y,
                          moe_scratch))
            return false;
    }
    hc_post_streams(post, comb, y, tmp_streams, h, d, n, out_streams);
    return true;
}

}  // namespace strata::xing4_0
