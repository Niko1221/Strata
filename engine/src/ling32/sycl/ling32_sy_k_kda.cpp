// src/ling32/sycl/ling32_sy_k_kda.cpp - KDA (kimi delta attention) on SYCL: causal conv + SiLU + L2 norm, the delta-rule recurrence with a per-channel decay vector, the conv-history update.
// Port of kda_prep_kernel / kda_hist_kernel / kda_step_fused_kernel / kda_step_kernel of ling32_layers.cu, same arithmetic and order.
// Decode / verify batches use the sequential recurrence; prefill batches (N > 1, no snapshot) the chunk-parallel float32 form with chunks of 8 tokens (two kernels).
// TODO(perf): the state column s[HD] lives in registers (CUDA: 128 floats per thread); with a 32-wide sub-group that needs 256 GRFs, so it spills on Xe: keep the state in SLM (HD x HD floats = 64 KiB
// per head) or split a column over two lanes, and port the chunk-parallel form (kda_chunk_pre / kda_chunk_seq) for prefill.
#include "ling32_sy.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

// sm: >= 33 floats.  Every thread of the block must call; all get the sum (ling32_layers.cu block_sum)
inline float block_sum(const sy::Blk& b, float v, float* sm) {
    const int lane = b.lane(), w = b.warp(), nw = (b.bdim() + 31) >> 5;
    v = sy::warp_sum_xor(b, v);
    b.sync();
    if (lane == 0) sm[w] = v;
    b.sync();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : 0.0f;
        r = sy::warp_sum_xor(b, r);
        if (lane == 0) sm[32] = r;
    }
    b.sync();
    return sm[32];
}

template <int HD>
void launch_prep(const float* proj, int ps, const float* qw, const float* kw, const float* vw, const float* hist, float* qn, float* kn, float* vc, int N, int H, cudaStream_t s) {
    sy::launch(s, N * H, HD, 40 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        const int t = b.bid() % N, h = b.bid() / N, C = H * HD, c = h * HD + b.tid();
        float y[3];
        for (int which = 0; which < 3; ++which) {
            const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
            float acc = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
                acc += w[j] * x;
            }
            y[which] = siluf(acc);
        }
        const float qs = block_sum(b, y[0] * y[0], sm), ks = block_sum(b, y[1] * y[1], sm);
        const size_t o = static_cast<size_t>(t) * C + c;
        qn[o] = y[0] * (1.0f / sycl::sqrt(qs + 1e-6f)) * sycl::rsqrt(static_cast<float>(HD));
        kn[o] = y[1] * (1.0f / sycl::sqrt(ks + 1e-6f));
        vc[o] = y[2];
    });
}

template <int HD>
void launch_step_fused(float* S, const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias,
                       const float* o_norm, float lower_bound, float eps, float* out, int N, int H, float* snap, float* ext, int ext_len, const float* bw, const float* hv, int Dm, cudaStream_t st) {
    const size_t smem = (3 * HD + 40 + 1) * sizeof(float);
    sy::launch(st, H, HD, smem, [=](sy::Blk b, char* smemp) {
        float* sk = reinterpret_cast<float*>(smemp);
        float* sq = sk + HD;
        float* sg = sq + HD;
        float* sm = sg + HD;
        float* sbeta = sm + 40;
        const int h = b.bid(), v = b.tid(), C = H * HD, c = h * HD + v;
        float s[HD];
        float* Sh = S + static_cast<size_t>(h) * HD * HD;
        for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
        const float a_exp = sycl::exp(A_log[h]);
        for (int t = 0; t < N; ++t) {
            if (bw && v < 32) {   // this head's beta logit of token t = row h of b_proj . h_t in the arithmetic of the float GEMV (warp 0: 4 floats per lane, ascending, butterfly)
                const float* wr = bw + static_cast<size_t>(h) * Dm;
                const float* xr = hv + static_cast<size_t>(t) * Dm;
                float acc = 0.0f;
                for (int i = v; i < (Dm >> 2); i += 32) {
                    const float w0 = wr[4 * i], w1 = wr[4 * i + 1], w2 = wr[4 * i + 2], w3 = wr[4 * i + 3];
                    acc += w0 * xr[4 * i] + w1 * xr[4 * i + 1] + w2 * xr[4 * i + 2] + w3 * xr[4 * i + 3];
                }
                for (int off = 16; off >= 1; off >>= 1) acc += b.shfl_xor(acc, off);
                if (v == 0) *sbeta = acc;
            }
            float y[3];
            for (int which = 0; which < 3; ++which) {
                const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int idx = t - 3 + j;
                    const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
                    acc += w[j] * x;
                }
                y[which] = siluf(acc);
            }
            const float qs = block_sum(b, y[0] * y[0], sm), ks = block_sum(b, y[1] * y[1], sm);
            sq[v] = y[0] * (1.0f / sycl::sqrt(qs + 1e-6f)) * sycl::rsqrt(static_cast<float>(HD));
            sk[v] = y[1] * (1.0f / sycl::sqrt(ks + 1e-6f));
            sg[v] = sycl::exp(lower_bound * sigmoidf(a_exp * (proj[static_cast<size_t>(t) * ps + 3 * C + c] + dt_bias[c])));
            b.sync();
            const float beta = sigmoidf(bw ? *sbeta : beta_raw[static_cast<size_t>(t) * H + h]);
            const float vt = y[2];
            float pred = 0.0f;
            for (int d = 0; d < HD; ++d) {
                s[d] *= sg[d];
                pred += sk[d] * s[d];
            }
            const float delta = beta * (vt - pred);
            float o = 0.0f;
            for (int d = 0; d < HD; ++d) {
                s[d] += sk[d] * delta;
                o += sq[d] * s[d];
            }
            if (snap && t < N - 1) {   // speculative verify: S after token t
                float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
                for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
            }
            const float ss = block_sum(b, o * o, sm);
            const float r = 1.0f / sycl::sqrt(ss / static_cast<float>(HD) + eps);
            out[static_cast<size_t>(t) * C + c] = o * r * o_norm[v] * sigmoidf(proj[static_cast<size_t>(t) * ps + 4 * C + c]);
            b.sync();
        }
        for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
        // conv history: the last 3 raw projections of this channel (only this thread reads and writes them)
        for (int which = 0; which < 3; ++which) {
            float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
            const float old[3] = {hp[0], hp[1], hp[2]};
            if (ext) {
                float* e = ext + (static_cast<size_t>(which) * C + c) * ext_len;
                e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
                for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
            }
            for (int j = 0; j < 3; ++j) {
                const int idx = N - 3 + j;
                hp[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
            }
        }
    });
}

template <int HD>
void launch_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int fs, const float* g_raw, int gs, const float* beta_raw, const float* A_log, const float* dt_bias,
                 const float* o_norm, float lower_bound, float eps, float* out, int N, int H, float* snap, cudaStream_t st) {
    const size_t smem = (3 * HD + 40) * sizeof(float);
    sy::launch(st, H, HD, smem, [=](sy::Blk b, char* smemp) {
        float* sk = reinterpret_cast<float*>(smemp);
        float* sq = sk + HD;
        float* sg = sq + HD;
        float* sm = sg + HD;
        const int h = b.bid(), v = b.tid(), C = H * HD;
        float s[HD];
        float* Sh = S + static_cast<size_t>(h) * HD * HD;
        for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
        const float a_exp = sycl::exp(A_log[h]);
        for (int t = 0; t < N; ++t) {
            sk[v] = kn[static_cast<size_t>(t) * C + h * HD + v];
            sq[v] = qn[static_cast<size_t>(t) * C + h * HD + v];
            sg[v] = sycl::exp(lower_bound * sigmoidf(a_exp * (f_raw[static_cast<size_t>(t) * fs + h * HD + v] + dt_bias[h * HD + v])));
            b.sync();
            const float beta = sigmoidf(beta_raw[static_cast<size_t>(t) * H + h]);
            const float vt = vc[static_cast<size_t>(t) * C + h * HD + v];
            float pred = 0.0f;
            for (int d = 0; d < HD; ++d) {
                s[d] *= sg[d];
                pred += sk[d] * s[d];
            }
            const float delta = beta * (vt - pred);
            float o = 0.0f;
            for (int d = 0; d < HD; ++d) {
                s[d] += sk[d] * delta;
                o += sq[d] * s[d];
            }
            if (snap && t < N - 1) {
                float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
                for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
            }
            const float ss = block_sum(b, o * o, sm);
            const float r = 1.0f / sycl::sqrt(ss / static_cast<float>(HD) + eps);
            out[static_cast<size_t>(t) * C + h * HD + v] = o * r * o_norm[v] * sigmoidf(g_raw[static_cast<size_t>(t) * gs + h * HD + v]);
            b.sync();
        }
        for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
    });
}


// ---------------------------------------------------------------------------------------------- chunk-parallel form (prefill batches), chunk length 8
// The state-independent part of a chunk (cumulative gate G, the A / Aq matrices, k e^G, q e^G, k e^(Gl - G), beta, e^Gl) is computed by one work-group per (head, chunk) into a scratch buffer; a second
// kernel walks the chunks of a head in order (U, outputs, state update).  Port of kda_chunk_pre_kernel / kda_chunk_seq_kernel (CH = 8), same expressions and summation order.
constexpr int kChunk = 8;
template <int HD, int CH>
constexpr size_t kda_chunk_scr_floats() { return 3ull * CH * HD + 2ull * CH * CH + CH + HD; }

template <int HD, int CH>
void launch_chunk_pre(const float* qn, const float* kn, const float* f_raw, int fs, const float* beta_raw, const float* A_log, const float* dt_bias, float lower_bound, int N, int H, float* scr, cudaStream_t st) {
    constexpr int LD = HD + 1;
    const int nch = (N + CH - 1) / CH;
    const size_t smem = (5ull * CH * LD + 2ull * CH * CH + CH + HD) * sizeof(float);
    sy::launch(st, nch * H, HD, smem, [=](sy::Blk b, char* smemp) {
        const int h = b.bid() % H, ci = b.bid() / H, v = b.tid(), C = H * HD;
        const int s0 = ci * CH, c = sycl::min(CH, N - s0);
        float* k_s = reinterpret_cast<float*>(smemp);
        float* q_s = k_s + CH * LD;
        float* G_s = q_s + CH * LD;
        float* kE_s = G_s + CH * LD;
        float* qE_s = kE_s + CH * LD;
        float* A_s = qE_s + CH * LD;
        float* Aq_s = A_s + CH * CH;
        float* b_s = Aq_s + CH * CH;
        float* eGl = b_s + CH;
        const float a_exp = sycl::exp(A_log[h]);
        float run = 0.0f;
        for (int t = 0; t < CH; ++t) {
            if (t < c) {
                const size_t tok = static_cast<size_t>(s0 + t);
                k_s[t * LD + v] = kn[tok * C + h * HD + v];
                q_s[t * LD + v] = qn[tok * C + h * HD + v];
                run += lower_bound * sigmoidf(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
                G_s[t * LD + v] = run;
            }
        }
        if (v < c) b_s[v] = sigmoidf(beta_raw[static_cast<size_t>(s0 + v) * H + h]);
        b.sync();
        for (int p = v; p < c * c; p += HD) {
            const int t = p / c, i = p % c;
            if (i > t) continue;
            float a = 0.0f, aq = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float kk = k_s[i * LD + d] * sycl::exp(G_s[t * LD + d] - G_s[i * LD + d]);
                a += k_s[t * LD + d] * kk;
                aq += q_s[t * LD + d] * kk;
            }
            A_s[t * CH + i] = (i < t) ? a : 0.0f;
            Aq_s[t * CH + i] = aq;
        }
        b.sync();
        {
            const float Gl = G_s[(c - 1) * LD + v];
            eGl[v] = sycl::exp(Gl);
            for (int t = 0; t < c; ++t) {
                const float e = sycl::exp(G_s[t * LD + v]), kv = k_s[t * LD + v];
                kE_s[t * LD + v] = kv * e;
                qE_s[t * LD + v] = q_s[t * LD + v] * e;
                k_s[t * LD + v] = kv * sycl::exp(Gl - G_s[t * LD + v]);
            }
        }
        b.sync();
        float* dst = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
        for (int t = 0; t < c; ++t) {
            dst[t * HD + v] = kE_s[t * LD + v];
            dst[CH * HD + t * HD + v] = qE_s[t * LD + v];
            dst[2 * CH * HD + t * HD + v] = k_s[t * LD + v];
        }
        float* dA = dst + 3 * CH * HD;
        for (int p = v; p < c * CH; p += HD) {
            dA[p] = A_s[p];
            dA[CH * CH + p] = Aq_s[p];
        }
        float* dB = dA + 2 * CH * CH;
        if (v < c) dB[v] = b_s[v];
        dB[CH + v] = eGl[v];
    });
}

template <int HD, int CH>
void launch_chunk_seq(float* S, const float* vc, const float* g_raw, int gs, const float* o_norm, float eps, float* out, int N, int H, const float* scr, cudaStream_t st) {
    constexpr int LD = HD + 1, NW = HD / 32;
    const size_t smem = (4ull * CH * LD + 2ull * CH * CH + CH + HD + CH * NW + CH) * sizeof(float);
    sy::launch(st, H, HD, smem, [=](sy::Blk b, char* smemp) {
        const int h = b.bid(), v = b.tid(), C = H * HD, w = v >> 5, lane = v & 31;
        float* kE_s = reinterpret_cast<float*>(smemp);
        float* qE_s = kE_s + CH * LD;
        float* k_s = qE_s + CH * LD;
        float* vc_s = k_s + CH * LD;
        float* A_s = vc_s + CH * LD;
        float* Aq_s = A_s + CH * CH;
        float* b_s = Aq_s + CH * CH;
        float* eGl = b_s + CH;
        float* parts = eGl + HD;
        float* ssv = parts + CH * NW;
        float s[HD];
        float* Sh = S + static_cast<size_t>(h) * HD * HD;
        for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
        for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
            const int c = sycl::min(CH, N - s0);
            const float* src = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    kE_s[t * LD + v] = src[t * HD + v];
                    qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                    k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                    vc_s[t * LD + v] = vc[static_cast<size_t>(s0 + t) * C + h * HD + v];
                }
            const float* sA = src + 3 * CH * HD;
            for (int p = v; p < c * CH; p += HD) {
                A_s[p] = sA[p];
                Aq_s[p] = sA[CH * CH + p];
            }
            const float* sB = sA + 2 * CH * CH;
            if (v < c) b_s[v] = sB[v];
            eGl[v] = sB[CH + v];
            b.sync();
            float U[CH];
            {
                float accd[CH];
                for (int t = 0; t < CH; ++t) accd[t] = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    const float sd = s[d];
                    for (int t = 0; t < CH; ++t) accd[t] += kE_s[t * LD + d] * sd;   // rows t >= c hold stale tiles: their results are never used
                }
                for (int t = 0; t < CH; ++t) {
                    U[t] = 0.0f;
                    if (t < c) {
                        float sub = 0.0f;
                        for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                        const float bt = b_s[t];
                        U[t] = bt * (vc_s[t * LD + v] - accd[t]) - bt * sub;
                    }
                }
            }
            float O[CH];
            {
                for (int t = 0; t < CH; ++t) O[t] = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    const float sd = s[d];
                    for (int t = 0; t < CH; ++t) O[t] += qE_s[t * LD + d] * sd;
                }
                for (int t = 0; t < CH; ++t) {
                    if (t < c) {
                        float o = O[t];
                        for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                        O[t] = o;
                        const float wsum = sy::warp_sum_xor(b, o * o);
                        if (lane == 0) parts[t * NW + w] = wsum;
                    }
                }
            }
            b.sync();
            for (int t = w; t < c; t += NW) {   // the cross-warp sum of block_sum, per row
                float r = lane < NW ? parts[t * NW + lane] : 0.0f;
                r = sy::warp_sum_xor(b, r);
                if (lane == 0) ssv[t] = r;
            }
            b.sync();
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    const float r = 1.0f / sycl::sqrt(ssv[t] / static_cast<float>(HD) + eps);
                    const size_t tok = static_cast<size_t>(s0 + t);
                    out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
                }
            for (int d = 0; d < HD; ++d) {
                float acc = eGl[d] * s[d];
                for (int i = 0; i < CH; ++i)
                    if (i < c) acc += k_s[i * LD + d] * U[i];
                s[d] = acc;
            }
            b.sync();
        }
        for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
    });
}

[[noreturn]] void bad_hd(int hd) {
    std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd);
    std::abort();
}

}  // namespace

void kda_prep(const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, float* qn, float* kn, float* vc, int N, int H, int hd, cudaStream_t s, float* hist_ext,
              int ext_len) {
    if (hd == 128) launch_prep<128>(proj, ps, qw, kw, vw, hist, qn, kn, vc, N, H, s);
    else if (hd == 64) launch_prep<64>(proj, ps, qw, kw, vw, hist, qn, kn, vc, N, H, s);
    else bad_hd(hd);
    const int C = H * hd;
    const int gx = (C + 127) / 128;
    sy::launch(s, gx * 3, 128, 0, [=](sy::Blk b, char*) {
        const int c = (b.bid() % gx) * b.bdim() + b.tid(), which = b.bid() / gx;
        if (c >= C) return;
        float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
        const float old[3] = {hp[0], hp[1], hp[2]};
        if (hist_ext) {
            float* e = hist_ext + (static_cast<size_t>(which) * C + c) * ext_len;
            e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
            for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
        }
        float nw[3];
        for (int j = 0; j < 3; ++j) {
            const int idx = N - 3 + j;
            nw[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
        }
        hp[0] = nw[0]; hp[1] = nw[1]; hp[2] = nw[2];
    });
}

void kda_step_fused(float* S, const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias,
                    const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, cudaStream_t s, float* snap, float* hist_ext, int ext_len, const float* b_proj, const float* hvec, int Dm) {
    if (hd == 128) launch_step_fused<128>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm, s);
    else if (hd == 64) launch_step_fused<64>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm, s);
    else bad_hd(hd);
}

void kda_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int fs, const float* g_raw, int gs, const float* beta_raw, const float* A_log, const float* dt_bias,
              const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, bool chunked, cudaStream_t s, float* snap, float* scratch, size_t scratch_floats) {
    if (chunked && N > 1 && !snap && scratch) {   // the two-kernel chunk-parallel form (chunks of 8 tokens)
        const int nch = (N + kChunk - 1) / kChunk;
        const size_t need = static_cast<size_t>(nch) * H * (hd == 64 ? kda_chunk_scr_floats<64, kChunk>() : kda_chunk_scr_floats<128, kChunk>());
        if (need > scratch_floats) { std::fprintf(stderr, "ling32: KDA chunk scratch too small\n"); std::abort(); }
        if (hd == 128) { launch_chunk_pre<128, kChunk>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch, s); launch_chunk_seq<128, kChunk>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch, s); }
        else if (hd == 64) { launch_chunk_pre<64, kChunk>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch, s); launch_chunk_seq<64, kChunk>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch, s); }
        else bad_hd(hd);
        return;
    }
    if (hd == 128) launch_step<128>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, s);
    else if (hd == 64) launch_step<64>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, s);
    else bad_hd(hd);
}

size_t kda_chunk_scratch_floats(int N, int H, int hd) {
    const size_t nch = (static_cast<size_t>(N) + kChunk - 1) / kChunk;
    return nch * H * (hd == 64 ? kda_chunk_scr_floats<64, kChunk>() : kda_chunk_scr_floats<128, kChunk>());
}

}  // namespace strata::ling32::gpu
