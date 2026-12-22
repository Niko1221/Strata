// src/xing4_gguf/hc.cpp - host reference for Xing4.0's mHC gates, Sinkhorn comb and residual update.
#include "strata/xing4_gguf/hc.hpp"

#include <cmath>

namespace strata::xing4_0 {

void hc_gates(const float* mixes, int n_out, const float* scale, const float* base, int hc, int n_tok,
              float* pre, float* post) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || pre == nullptr || hc <= 0 || n_tok <= 0) return;
    for (int t = 0; t < n_tok; ++t) {
        const float* col = mixes + (long long) t * n_out;
        for (int k = 0; k < hc; ++k) {
            const float p = col[k] * scale[0] + base[k];
            const float q = col[hc + k] * scale[1] + base[hc + k];
            pre[(long long) t * hc + k] = 1.0f / (1.0f + std::exp(-p));
            if (post != nullptr) {
                const float ps = 1.0f / (1.0f + std::exp(-q));
                post[(long long) t * hc + k] = 2.0f * ps;
            }
        }
    }
}

void hc_pre_streams(const float* streams, const float* hc_fn, const float* hc_base, const float* hc_scale, int hc,
                    int hidden, int n_tok, float rms_eps, int sinkhorn_iters, float sink_eps, float clamp_min,
                    float clamp_max, float* pre, float* post, float* comb, float* collapsed, float* scratch) {
    if (streams == nullptr || hc_fn == nullptr || hc_base == nullptr || hc_scale == nullptr || pre == nullptr ||
        post == nullptr || comb == nullptr || collapsed == nullptr || scratch == nullptr || hc <= 0 || hidden <= 0 ||
        n_tok <= 0)
        return;
    const int n_out = 2 * hc + hc * hc;
    const int flat_n = hc * hidden;
    float* flat = scratch;
    float* mixes = scratch + flat_n;
    for (int t = 0; t < n_tok; ++t) {
        const float* srow = streams + (long long) t * flat_n;
        float mean = 0.0f;
        for (int i = 0; i < flat_n; ++i) mean += srow[i] * srow[i];
        const float inv = 1.0f / std::sqrt(mean / (float) flat_n + rms_eps);
        for (int i = 0; i < flat_n; ++i) flat[i] = srow[i] * inv;
        for (int o = 0; o < n_out; ++o) {
            const float* row = hc_fn + (long long) o * flat_n;
            float v = 0.0f;
            for (int i = 0; i < flat_n; ++i) v += row[i] * flat[i];
            mixes[o] = v;
        }
        hc_gates(mixes, n_out, hc_scale, hc_base, hc, 1, pre + (long long) t * hc, post + (long long) t * hc);
        // The comb logits take their own scale and base before the clamp (modeling_xing4_0.py:476).
        for (int i = 0, n = hc * hc; i < n; ++i) mixes[2 * hc + i] = mixes[2 * hc + i] * hc_scale[2] + hc_base[2 * hc + i];
        sinkhorn_comb(mixes + 2 * hc, hc, sinkhorn_iters, sink_eps, clamp_min, clamp_max,
                      comb + (long long) t * hc * hc);
        for (int d = 0; d < hidden; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < hc; ++k) acc += pre[(long long) t * hc + k] * srow[(long long) k * hidden + d];
            collapsed[(long long) t * hidden + d] = acc;
        }
    }
}

void sinkhorn_comb(const float* logits, int hc, int iters, float eps, float clamp_min, float clamp_max,
                   float* comb) {
    if (logits == nullptr || comb == nullptr || hc <= 0) return;
    if (iters < 0) iters = 0;

    for (int k = 0; k < hc; ++k) {
        const float* row = logits + (long long) k * hc;
        float* out = comb + (long long) k * hc;
        float top = -INFINITY;
        for (int j = 0; j < hc; ++j) {
            float v = row[j];
            if (v < clamp_min) v = clamp_min;
            if (v > clamp_max) v = clamp_max;
            out[j] = v;
            if (v > top) top = v;
        }
        for (int j = 0; j < hc; ++j) out[j] = std::exp(out[j] - top);
    }

    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < hc; ++k) {
            float* row = comb + (long long) k * hc;
            float sum = 0.0f;
            for (int j = 0; j < hc; ++j) sum += row[j];
            const float den = sum + eps;
            for (int j = 0; j < hc; ++j) row[j] /= den;
        }
        for (int j = 0; j < hc; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < hc; ++k) sum += comb[(long long) k * hc + j];
            const float den = sum + eps;
            for (int k = 0; k < hc; ++k) comb[(long long) k * hc + j] /= den;
        }
    }
}

void hc_post_streams(const float* post, const float* comb, const float* y, const float* residual, int hc,
                     int hidden, int n_tok, float* out) {
    if (post == nullptr || comb == nullptr || y == nullptr || residual == nullptr || out == nullptr || hc <= 0 ||
        hidden <= 0 || n_tok <= 0)
        return;
    for (int t = 0; t < n_tok; ++t) {
        const float* yr = y + (long long) t * hidden;
        const float* postr = post + (long long) t * hc;
        const float* combr = comb + (long long) t * hc * hc;
        const float* res = residual + (long long) t * hc * hidden;
        float* o = out + (long long) t * hc * hidden;
        for (int k = 0; k < hc; ++k) {
            for (int d = 0; d < hidden; ++d) {
                float acc = postr[k] * yr[d];
                for (int j = 0; j < hc; ++j) acc += combr[k * hc + j] * res[(long long) j * hidden + d];
                o[(long long) k * hidden + d] = acc;
            }
        }
    }
}

}  // namespace strata::xing4_0
