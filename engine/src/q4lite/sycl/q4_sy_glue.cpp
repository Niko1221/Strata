// src/q4lite/sycl/q4_sy_glue.cpp - SYCL port of q4_glue.cu (hyper-connection, router, shared-expert merge, PLE).
// Same work-group layouts and butterfly reduction order as q4_glue.cu.
#include "../q4_glue.hpp"
#include "sycl/ling32_sy.hpp"

#include <cstdint>
#include <limits>

namespace strata::q4lite::gpu {

namespace sy = strata::ling32::gpu::sy;

namespace {

inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + sycl::exp(-x)); }

inline float block_sum(const sy::Blk& b, float v, float* sh) {
    for (int off = 16; off >= 1; off >>= 1) v += b.shfl_xor(v, off);
    const int w = b.tid() >> 5, nw = (b.bdim() + 31) >> 5;
    b.sync();
    if ((b.tid() & 31) == 0) sh[w] = v;
    b.sync();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

}  // namespace

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N * hc, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const int bx = b.bid() / hc, by = b.bid() % hc;
        const size_t base = (static_cast<size_t>(bx) * hc + by) * D;
        const size_t wb = static_cast<size_t>(by) * D;
        float ss = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) {
            const float v = h[base + d];
            ss += v * v;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
    });
}

void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    if (total <= 0) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) t[i] = siluf_(t[i] * inv_hc);
    });
}

void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
            acc += sigmoidf_(u[at]) * hn[at];
        }
        x[static_cast<size_t>(t) * D + d] = acc / static_cast<float>(hc);
    });
}

void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        const float yv = y[static_cast<size_t>(t) * D + d];
        for (int c = 0; c < hc; ++c) {
            const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc));
            h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
        }
    });
}

void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        const float v = x[static_cast<size_t>(t) * D + d];
        for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
    });
}

void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    if (N <= 0) return;
    const int thr = ((E + 31) / 32) * 32;
    const int nrm = norm_topk ? 1 : 0;
    sy::launch(s, N, thr, static_cast<size_t>(E + 64) * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        float* p = sm;
        float* redv = sm + E;
        int* redi = reinterpret_cast<int*>(sm + E + 32);
        const int t = b.bid(), e = b.tid();
        const int nw = (b.bdim() + 31) >> 5;
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : kNegInf;
        float m = v;
        for (int off = 16; off >= 1; off >>= 1) m = sycl::fmax(m, b.shfl_xor(m, off));
        if ((e & 31) == 0) redv[e >> 5] = m;
        b.sync();
        m = kNegInf;
        for (int i = 0; i < nw; ++i) m = sycl::fmax(m, redv[i]);
        b.sync();
        const float ex = e < E ? sycl::exp(v - m) : 0.0f;
        float ssum = ex;
        for (int off = 16; off >= 1; off >>= 1) ssum += b.shfl_xor(ssum, off);
        if ((e & 31) == 0) redv[e >> 5] = ssum;
        b.sync();
        ssum = 0.0f;
        for (int i = 0; i < nw; ++i) ssum += redv[i];
        b.sync();
        if (e < E) p[e] = ex / ssum;
        b.sync();
        float chosen_sum = 0.0f;
        float outv[16];
        for (int k = 0; k < top_k; ++k) {
            float mv = e < E ? p[e] : -1.0f;
            int mi = e;
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = b.shfl_xor(mv, off);
                const int oi = b.shfl_xor(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
            b.sync();
            mv = -2.0f; mi = 0x7fffffff;
            for (int i = 0; i < nw; ++i)
                if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
            b.sync();
            if (e == 0) { idx[t * top_k + k] = mi; outv[k] = mv; }
            if (e == mi) p[e] = -1.0f;
            chosen_sum += mv;
            b.sync();
        }
        if (e == 0)
            for (int k = 0; k < top_k; ++k) w[t * top_k + k] = nrm ? outv[k] / chosen_sum : outv[k];
    });
}

void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) acc += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        y[at] = acc + sigmoidf_(sg[t]) * sh[at];
    });
}

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, hc * N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const int c = b.bid() % hc, t = b.bid() / hc;
        const size_t base = (static_cast<size_t>(t) * hc + c) * D;
        float acc = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) acc += key_n[base + d] * q_n[base + d];
        acc = block_sum(b, acc, sh);
        float gate = acc / sycl::sqrt(static_cast<float>(D));
        const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
        gate = sycl::sqrt(sycl::fmax(sycl::fabs(gate), 1e-6f)) * sgn;
        const float sg = sigmoidf_(gate);
        for (int d = b.tid(); d < D; d += b.bdim()) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
    });
}

void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    if (N <= 0) return;
    const int H = (K - 1) * dil;
    const int gx = (ch + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int c = (b.bid() % gx) * b.bdim() + b.tid(), t = b.bid() / gx;
        if (c >= ch) return;
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            const int src = t - (K - 1 - j) * dil;
            const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
            acc += w[static_cast<size_t>(c) * K + j] * x;
        }
        const size_t at = static_cast<size_t>(t) * ch + c;
        h[at] += gv[at] + siluf_(acc);
    });
    const int total_h = ch * H;
    sy::launch(s, (total_h + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total_h) return;
        const int c = i / H, k = i % H;
        const int p = N + k - H;
        scratch[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    });
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(total_h) * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void ple_hist_advance(const float* gvn, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    if (N <= 0) return;
    const int H = (K - 1) * dil;
    const int total_h = ch * H;
    sy::launch(s, (total_h + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total_h) return;
        const int c = i / H, k = i % H;
        const int p = N + k - H;
        scratch[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    });
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(total_h) * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void rmsnorm_1pw(const float* x, const float* w_raw, int N, int D, float eps, float* y, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const size_t base = static_cast<size_t>(b.bid()) * D;
        float ss = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) {
            const float v = x[base + d];
            ss += v * v;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) y[base + d] = x[base + d] * r * (1.0f + w_raw[d]);
    });
}

void mtp_add_emb(float* r_m, const float* e2, int N, int hc, int D, cudaStream_t s) {
    const int total = N * hc * D;
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total) return;
        const int t = i / (hc * D), d = i % D;
        r_m[i] += e2[static_cast<size_t>(t) * D + d];
    });
}

void swiglu_f32(const float* g, const float* u, int total, float* out, cudaStream_t s) {
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) out[i] = siluf_(g[i]) * u[i];
    });
}

void argmax_rows(const float* logits, int N, int V, int* out_ids, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 64 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sv = reinterpret_cast<float*>(smem);
        int* si = reinterpret_cast<int*>(sv + 32);
        const float* row = logits + static_cast<size_t>(b.bid()) * V;
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        float mv = kNegInf;
        int mi = 0x7fffffff;
        for (int i = b.tid(); i < V; i += b.bdim()) {
            const float v = row[i];
            if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = b.shfl_xor(mv, off);
            const int oi = b.shfl_xor(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((b.tid() & 31) == 0) { sv[b.tid() >> 5] = mv; si[b.tid() >> 5] = mi; }
        b.sync();
        if (b.tid() == 0) {
            const int nw = b.bdim() >> 5;
            mv = kNegInf; mi = 0x7fffffff;
            for (int w = 0; w < nw; ++w) {
                if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
            }
            out_ids[b.bid()] = mi;
        }
    });
}

void loop_delta_rmsnorm(const float* r_exit, const float* r_entry, const float* w_raw, int N, int HD, float eps, float* dn, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const size_t base = static_cast<size_t>(b.bid()) * HD;
        float ss = 0.0f;
        for (int d = b.tid(); d < HD; d += b.bdim()) {
            const float diff = r_exit[base + d] - r_entry[base + d];
            ss += diff * diff;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(HD) + eps);
        for (int d = b.tid(); d < HD; d += b.bdim()) {
            dn[base + d] = (r_exit[base + d] - r_entry[base + d]) * r * (1.0f + w_raw[d]);
        }
    });
}

void loop_silu(float* x, int total, cudaStream_t s) {
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) x[i] = siluf_(x[i]);
    });
}

void loop_gate_add(const float* r_entry, const float* upd, const float* gate_w, int N, int HD, float* r_mixed, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * HD;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const int d = static_cast<int>(i % HD);
        r_mixed[i] = r_entry[i] + sigmoidf_(gate_w[d]) * upd[i];
    });
}

void loop_scale_add(float* y, const float* dy, const float* d_omega, float fixed_scale, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const size_t t = i / D;
        const float om = d_omega ? d_omega[t] : 1.0f;
        y[i] += dy[i] * (fixed_scale * om);
    });
}

void bias_gelu_erf(float* x, const float* b, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk bk, char*) {
        const size_t i = static_cast<size_t>(bk.bid()) * bk.bdim() + bk.tid();
        if (i >= total) return;
        const float v = x[i] + b[i % D];
        x[i] = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865476f));
    });
}

void bias_add(float* x, const float* b, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk bk, char*) {
        const size_t i = static_cast<size_t>(bk.bid()) * bk.bdim() + bk.tid();
        if (i < total) x[i] += b[i % D];
    });
}

}  // namespace strata::q4lite::gpu
