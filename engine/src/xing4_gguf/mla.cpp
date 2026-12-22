// src/xing4_gguf/mla.cpp - host reference for Xing4.0's MLA attention.
#include "strata/xing4_gguf/mla.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace strata::xing4_0 {
namespace {

bool valid(const MlaShape& s) {
    return s.n_tok > 0 && s.n_embd > 0 && s.n_head > 0 && s.q_lora > 0 && s.kv_lora > 0 && s.qk_nope > 0 &&
           s.qk_rope > 0 && s.v_head > 0 && (s.qk_rope % 2) == 0 && s.rms_eps > 0.0f && s.scale != 0.0f;
}

// y[out] = W[out][in] * x[in]
void matvec(const float* w, const float* x, int out, int in, float* y) {
    for (int i = 0; i < out; ++i) {
        const float* row = w + (long long) i * in;
        float v = 0.0f;
        for (int d = 0; d < in; ++d) v += row[d] * x[d];
        y[i] = v;
    }
}

// Xing4_0RMSNorm: x * rsqrt(mean(x^2) + eps) * weight, all in float32.
void rms_norm_inplace(float* x, const float* weight, int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(mean / (float) n + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * inv * weight[i];
}

// rope_interleave: pairs (x0, x1), (x2, x3), ... each rotated by one angle.
void rope_interleaved(float* x, const float* cos, const float* sin, int dim) {
    for (int p = 0, n = dim / 2; p < n; ++p) {
        const float x1 = x[2 * p], x2 = x[2 * p + 1];
        x[2 * p] = x1 * cos[p] - x2 * sin[p];
        x[2 * p + 1] = x2 * cos[p] + x1 * sin[p];
    }
}

float dot(const float* a, const float* b, int n) {
    float v = 0.0f;
    for (int i = 0; i < n; ++i) v += a[i] * b[i];
    return v;
}

}  // namespace

long long mla_workspace_floats(const MlaShape& shape) {
    if (!valid(shape)) return 0;
    const long long qk_head = shape.qk_nope + shape.qk_rope;
    const long long qk = (long long) shape.n_tok * shape.n_head * qk_head;
    const long long v = (long long) shape.n_tok * shape.n_head * shape.v_head;
    const long long attn = (long long) shape.n_tok * shape.n_head * shape.v_head;
    const long long tmp = std::max<long long>({shape.q_lora, shape.kv_lora + shape.qk_rope, shape.n_tok}) +
                          (shape.qk_nope + shape.v_head);
    return qk + qk + v + attn + tmp;
}

bool mla_attention(const float* x, const float* cos, const float* sin, const float* q_a_weight, const float* q_a_norm,
                   const float* q_b_weight, const float* kv_a_weight, const float* kv_a_norm, const float* kv_b_weight,
                   const float* o_weight, const MlaShape& shape, float* out, float* workspace) {
    if (!valid(shape) || x == nullptr || cos == nullptr || sin == nullptr || q_a_weight == nullptr ||
        q_a_norm == nullptr || q_b_weight == nullptr || kv_a_weight == nullptr || kv_a_norm == nullptr ||
        kv_b_weight == nullptr || o_weight == nullptr || out == nullptr || workspace == nullptr)
        return false;

    const int qk_head = shape.qk_nope + shape.qk_rope;
    const long long qk_n = (long long) shape.n_tok * shape.n_head * qk_head;
    const long long v_n = (long long) shape.n_tok * shape.n_head * shape.v_head;

    float* q = workspace;
    float* k = q + qk_n;
    float* v = k + qk_n;
    float* attn = v + v_n;
    float* tmp = attn + v_n;
    const int tmp_head = std::max({shape.q_lora, shape.kv_lora + shape.qk_rope, shape.n_tok});
    float* proj = tmp + tmp_head;  // [qk_nope + v_head]

    // Pass 1: the per-token q/k/v.  k_rot comes from the raw kv tail and is rotated once, then shared by heads.
    for (int t = 0; t < shape.n_tok; ++t) {
        const float* xr = x + (long long) t * shape.n_embd;
        matvec(q_a_weight, xr, shape.q_lora, shape.n_embd, tmp);
        rms_norm_inplace(tmp, q_a_norm, shape.q_lora, shape.rms_eps);
        for (int h = 0; h < shape.n_head; ++h) {
            float* qh = q + ((long long) t * shape.n_head + h) * qk_head;
            matvec(q_b_weight + (long long) h * qk_head * shape.q_lora, tmp, qk_head, shape.q_lora, qh);
            rope_interleaved(qh + shape.qk_nope, cos + (long long) t * (shape.qk_rope / 2),
                             sin + (long long) t * (shape.qk_rope / 2), shape.qk_rope);
        }

        matvec(kv_a_weight, xr, shape.kv_lora + shape.qk_rope, shape.n_embd, tmp);
        float* krot = tmp + shape.kv_lora;
        rope_interleaved(krot, cos + (long long) t * (shape.qk_rope / 2),
                         sin + (long long) t * (shape.qk_rope / 2), shape.qk_rope);
        rms_norm_inplace(tmp, kv_a_norm, shape.kv_lora, shape.rms_eps);
        for (int h = 0; h < shape.n_head; ++h) {
            matvec(kv_b_weight + (long long) h * (shape.qk_nope + shape.v_head) * shape.kv_lora, tmp,
                   shape.qk_nope + shape.v_head, shape.kv_lora, proj);
            float* kh = k + ((long long) t * shape.n_head + h) * qk_head;
            float* vh = v + ((long long) t * shape.n_head + h) * shape.v_head;
            for (int i = 0; i < shape.qk_nope; ++i) kh[i] = proj[i];
            for (int i = 0; i < shape.qk_rope; ++i) kh[shape.qk_nope + i] = krot[i];
            for (int i = 0; i < shape.v_head; ++i) vh[i] = proj[shape.qk_nope + i];
        }
    }

    // Pass 2: causal softmax attention per head, then o_proj over the concatenated heads.
    for (int t = 0; t < shape.n_tok; ++t) {
        float* orow = out + (long long) t * shape.n_embd;
        for (int h = 0; h < shape.n_head; ++h) {
            const float* qh = q + ((long long) t * shape.n_head + h) * qk_head;
            float best = -std::numeric_limits<float>::infinity();
            for (int s = 0; s <= t; ++s) {
                tmp[s] = dot(qh, k + ((long long) s * shape.n_head + h) * qk_head, qk_head) * shape.scale;
                best = std::max(best, tmp[s]);
            }
            float sum = 0.0f;
            for (int s = 0; s <= t; ++s) {
                tmp[s] = std::exp(tmp[s] - best);
                sum += tmp[s];
            }
            const float inv = 1.0f / sum;
            float* ah = attn + ((long long) t * shape.n_head + h) * shape.v_head;
            for (int d = 0; d < shape.v_head; ++d) {
                float acc = 0.0f;
                for (int s = 0; s <= t; ++s)
                    acc += tmp[s] * inv * v[((long long) s * shape.n_head + h) * shape.v_head + d];
                ah[d] = acc;
            }
        }
        matvec(o_weight, attn + (long long) t * shape.n_head * shape.v_head, shape.n_embd,
               shape.n_head * shape.v_head, orow);
    }
    return true;
}

}  // namespace strata::xing4_0
