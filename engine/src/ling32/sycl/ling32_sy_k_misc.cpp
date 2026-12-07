// src/ling32/sycl/ling32_sy_k_misc.cpp - small kernels of ling32_layers.cu on SYCL: argmax over rows of logits (ties: lower index).
#include "ling32_sy.hpp"

#include <cfloat>

namespace strata::ling32::gpu {

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) {
    sy::launch(s, N, 256, (32 * 2) * 4, [=](sy::Blk b, char* smem) {
        float* sv = reinterpret_cast<float*>(smem);
        int* si = reinterpret_cast<int*>(smem + 32 * 4);
        const float* r = logits + static_cast<size_t>(b.bid()) * V;
        float bv = -FLT_MAX;
        int bi = 0;
        for (int i = b.tid(); i < V; i += b.bdim())
            if (r[i] > bv) { bv = r[i]; bi = i; }
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = b.shfl_xor(bv, o);
            const int oi = b.shfl_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (b.lane() == 0) { sv[b.warp()] = bv; si[b.warp()] = bi; }
        b.sync();
        if (b.tid() == 0) {
            float bb = sv[0];
            int ii = si[0];
            for (int w = 1; w < (b.bdim() >> 5); ++w)
                if (sv[w] > bb || (sv[w] == bb && si[w] < ii)) { bb = sv[w]; ii = si[w]; }
            out[b.bid()] = ii;
        }
    });
}

// Dynamic expert skip (--skip-tau, opt-in, NOT exact; port of prune_experts_kernel of ling32_layers.cu, one token per thread, the same arithmetic): a routed expert whose share of the token's routing
// weight is below tau is dropped (its slot gets the top expert's id with weight 0), the others are rescaled so that the weight sum stays the same.
void prune_experts(int* ridx, float* rw, int N, int top_k, float tau, cudaStream_t s) {
    sy::launch(s, (N + 31) / 32, 32, 0, [=](sy::Blk b, char*) {
        const int t = b.bid() * b.bdim() + b.tid();
        if (t >= N) return;
        int* ix = ridx + static_cast<size_t>(t) * top_k;
        float* w = rw + static_cast<size_t>(t) * top_k;
        float sum = 0.0f, wmax = -1.0f;
        int imax = 0;
        for (int j = 0; j < top_k; ++j) {
            sum += w[j];
            if (w[j] > wmax) { wmax = w[j]; imax = j; }
        }
        if (!(sum > 0.0f)) return;
        float kept = 0.0f;
        int drops = 0;
        for (int j = 0; j < top_k; ++j) {
            if (j != imax && w[j] < tau * sum) ++drops; else kept += w[j];
        }
        if (drops == 0 || !(kept > 0.0f)) return;
        const float scale = sum / kept;
        const int top_id = ix[imax];
        for (int j = 0; j < top_k; ++j) {
            if (j != imax && w[j] < tau * sum) { ix[j] = top_id; w[j] = 0.0f; }
            else w[j] *= scale;
        }
    });
}

void loop_rms_stack(const float* src, float* dst, int rows, int D, cudaStream_t s) {
    if (rows <= 0) return;
    sy::launch(s, rows, 256, 8 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        const float* xr = src + static_cast<size_t>(b.bid()) * D;
        float* yr = dst + static_cast<size_t>(b.bid()) * D;
        float ss = 0.0f;
        for (int i = b.tid(); i < D; i += 256) ss += xr[i] * xr[i];
        for (int o = 16; o >= 1; o >>= 1) ss += b.shfl_xor(ss, o);
        if (b.lane() == 0) sm[b.warp()] = ss;
        b.sync();
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        const float inv = sycl::rsqrt(tot / static_cast<float>(D) + 1e-6f);
        for (int i = b.tid(); i < D; i += 256) yr[i] = xr[i] * inv;
    });
}

void loop_depth_read(const float* prev_states, const float* key_stack, const float* msg_query,
                     float* out_attn, float* out_ffn, int core_len, int N, int D, cudaStream_t s) {
    if (N <= 0 || core_len <= 0) return;
    sy::launch(s, N * 2, 256, (8 + 64) * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        float* wts = sm + 8;
        const int t = b.bid() % N, site = b.bid() / N, tid = b.tid();
        const float* q = msg_query + static_cast<size_t>(site) * D;
        const float scale = sycl::rsqrt(static_cast<float>(D));
        for (int s_idx = 0; s_idx < core_len; ++s_idx) {
            const float* ks = key_stack + (static_cast<size_t>(s_idx) * N + t) * D;
            float dot = 0.0f;
            for (int i = tid; i < D; i += 256) dot += ks[i] * q[i];
            for (int o = 16; o >= 1; o >>= 1) dot += b.shfl_xor(dot, o);
            if (b.lane() == 0) sm[b.warp()] = dot;
            b.sync();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sm[w];
                wts[s_idx] = tot * scale;
            }
            b.sync();
        }
        if (tid == 0) {
            float mx = wts[0];
            for (int s_idx = 1; s_idx < core_len; ++s_idx) mx = sycl::fmax(mx, wts[s_idx]);
            float sum = 0.0f;
            for (int s_idx = 0; s_idx < core_len; ++s_idx) { wts[s_idx] = sycl::exp(wts[s_idx] - mx); sum += wts[s_idx]; }
            const float inv = 1.0f / sum;
            for (int s_idx = 0; s_idx < core_len; ++s_idx) wts[s_idx] *= inv;
        }
        b.sync();
        float* dst = (site == 0 ? out_attn : out_ffn) + static_cast<size_t>(t) * D;
        for (int i = tid; i < D; i += 256) {
            float acc = 0.0f;
            for (int s_idx = 0; s_idx < core_len; ++s_idx) acc += wts[s_idx] * prev_states[(static_cast<size_t>(s_idx) * N + t) * D + i];
            dst[i] = acc;
        }
    });
}

void loop_gate_prep(const float* x, const float* msg, float* cat, int N, int D, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N * 2, 256, 8 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        const int t = b.bid() % N, which = b.bid() / N;
        const float* xr = (which == 0 ? x : msg) + static_cast<size_t>(t) * D;
        float* yr = cat + static_cast<size_t>(t) * (2 * D) + static_cast<size_t>(which) * D;
        float ss = 0.0f;
        for (int i = b.tid(); i < D; i += 256) ss += xr[i] * xr[i];
        for (int o = 16; o >= 1; o >>= 1) ss += b.shfl_xor(ss, o);
        if (b.lane() == 0) sm[b.warp()] = ss;
        b.sync();
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        const float inv = sycl::rsqrt(tot / static_cast<float>(D) + 1e-6f);
        for (int i = b.tid(); i < D; i += 256) yr[i] = xr[i] * inv;
    });
}

void loop_gate_apply(const float* x, const float* msg, const float* gain_pre, const float* forget_pre, float* out, int n, cudaStream_t s) {
    if (n <= 0) return;
    sy::launch(s, (n + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= n) return;
        const float xv = x[i];
        const float g = sycl::tanh(gain_pre[i]);
        const float f = sycl::tanh(forget_pre[i]);
        out[i] = (xv - f * xv) + g * msg[i];
    });
}

}  // namespace strata::ling32::gpu
