// Xing4.0's decoder layer on CUDA against the host composition: mHC -> MLA -> mHC -> dense/MoE -> mHC,
// plus the same layer fed one token at a time through a real KV cache.
//
// Attention itself is a shared hy4-flash path (already covered by its own tests); here the projections and the
// KV append are ours, so the comparison is against the host Xing4 layer with exactly the dequantised weights.
#include "strata/xing4_gguf/attention.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/mat.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "strata/xing4_gguf/layer.hpp"
#include "strata/xing4_gguf/mla.hpp"
#include "strata/xing4_gguf/layer_gpu.hpp"
#include "strata/xing4_gguf/prefill_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double worst(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs((double) a[i] - (double) b[i]));
    return w;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

struct Q8 {
    std::vector<unsigned char> bytes;
    std::vector<float> deq;
};

Q8 quantize_q8(const std::vector<float>& src, int n_out, int n_in) {
    const int blocks = n_in / 32;
    Q8 q;
    q.bytes.assign((std::size_t) n_out * blocks * 34, 0);
    q.deq.assign(src.size(), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const float* x = src.data() + (std::size_t) r * n_in + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const __half dh = __float2half_rn(amax / 127.0f);
            const float d = __half2float(dh);
            unsigned char* p = q.bytes.data() + ((std::size_t) r * blocks + b) * 34;
            const std::uint16_t bits = __half_as_ushort(dh);
            p[0] = (unsigned char) (bits & 0xff);
            p[1] = (unsigned char) (bits >> 8);
            for (int i = 0; i < 32; ++i) {
                const int v = d > 0.0f ? std::max(-127, std::min(127, (int) std::lrintf(x[i] / d))) : 0;
                p[2 + i] = (unsigned char) (std::uint8_t) (std::int8_t) v;
                q.deq[(std::size_t) r * n_in + b * 32 + i] = d * (float) v;
            }
        }
    }
    return q;
}

float dot_row(const float* w, const float* x, int n) {
    float v = 0.0f;
    for (int i = 0; i < n; ++i) v += w[i] * x[i];
    return v;
}

std::vector<float> randn(std::mt19937& rng, std::size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

struct Case {
    int n_tok = 0, n_embd = 0, hc = 0, n_head = 0, q_lora = 0, kv_lora = 0, qk_nope = 0, qk_rope = 0,
        v_head = 0, n_ff = 0, n_expert = 0, top_k = 0, n_shared_ff = 0;
};

void layer_case(const Case& c, int mode /*0 chunk, 1 cache*/, bool moe) {
    const int n = c.n_tok, d = c.n_embd, h = c.hc, nh = c.n_head, ql = c.q_lora, kl = c.kv_lora,
              qkn = c.qk_nope, qkr = c.qk_rope, vh = c.v_head, ff = c.n_ff, ne = moe ? c.n_expert : 0,
              tk = moe ? c.top_k : 0, sf = moe ? c.n_shared_ff : 0;
    const int qk = qkn + qkr, n_out = 2 * h + h * h;
    std::mt19937 rng(424242u + (unsigned) n * 7u + (unsigned) moe * 101u + (unsigned) mode);

    std::vector<float> x = randn(rng, (std::size_t) n * h * d, 0.6f);
    std::vector<float> ahc = randn(rng, (std::size_t) n_out * h * d, 0.05f);
    std::vector<float> ahb = randn(rng, (std::size_t) n_out, 0.08f);
    std::vector<float> ahs(3);
    for (float& v : ahs) v = 0.9f + 0.2f * std::fabs(v);
    std::vector<float> anorm = randn(rng, (std::size_t) d, 0.03f);
    for (float& v : anorm) v = 1.0f + v;
    std::vector<float> qa = randn(rng, (std::size_t) ql * d, 0.09f);
    std::vector<float> qan = randn(rng, (std::size_t) ql, 0.03f);
    for (float& v : qan) v = 1.0f + v;
    std::vector<float> qb = randn(rng, (std::size_t) nh * qk * ql, 0.09f);
    std::vector<float> kva = randn(rng, (std::size_t) (kl + qkr) * d, 0.09f);
    std::vector<float> kvan = randn(rng, (std::size_t) kl, 0.03f);
    for (float& v : kvan) v = 1.0f + v;
    // GGUF attn_k_b is the absorbed form: [head][kv_lora][qk_nope] (rows of width qk_nope).
    std::vector<float> kb = randn(rng, (std::size_t) nh * kl * qkn, 0.09f);
    std::vector<float> vb = randn(rng, (std::size_t) nh * vh * kl, 0.09f);
    std::vector<float> o = randn(rng, (std::size_t) d * nh * vh, 0.09f);
    std::vector<float> fhc = randn(rng, (std::size_t) n_out * h * d, 0.05f);
    std::vector<float> fhb = randn(rng, (std::size_t) n_out, 0.08f);
    std::vector<float> fhs = ahs;
    std::vector<float> fnorm = randn(rng, (std::size_t) d, 0.03f);
    for (float& v : fnorm) v = 1.0f + v;
    std::vector<float> dg, du, dd, rw, rb, eg, eu, ed, sg, su, sd;
    if (!moe) {
        dg = randn(rng, (std::size_t) ff * d, 0.09f);
        du = randn(rng, (std::size_t) ff * d, 0.09f);
        dd = randn(rng, (std::size_t) d * ff, 0.09f);
    } else {
        rw = randn(rng, (std::size_t) ne * d, 0.12f);
        rb = randn(rng, (std::size_t) ne, 0.04f);
        eg = randn(rng, (std::size_t) ne * ff * d, 0.09f);
        eu = randn(rng, (std::size_t) ne * ff * d, 0.09f);
        ed = randn(rng, (std::size_t) ne * d * ff, 0.09f);
        sg = randn(rng, (std::size_t) sf * d, 0.09f);
        su = randn(rng, (std::size_t) sf * d, 0.09f);
        sd = randn(rng, (std::size_t) d * sf, 0.09f);
    }

    const Q8 qqa = quantize_q8(qa, ql, d), qqb = quantize_q8(qb, nh * qk, ql), qkva = quantize_q8(kva, kl + qkr, d),
        qkb = quantize_q8(kb, nh * kl, qkn), qvb = quantize_q8(vb, nh * vh, kl), qo = quantize_q8(o, d, nh * vh);
    Q8 qdg, qdu, qdd, qeg, qeu, qed, qsg, qsu, qsd;
    if (!moe) {
        qdg = quantize_q8(dg, ff, d);
        qdu = quantize_q8(du, ff, d);
        qdd = quantize_q8(dd, d, ff);
    } else {
        qeg = quantize_q8(eg, ne * ff, d);
        qeu = quantize_q8(eu, ne * ff, d);
        qed = quantize_q8(ed, ne * d, ff);
        if (sf > 0) {
            qsg = quantize_q8(sg, sf, d);
            qsu = quantize_q8(su, sf, d);
            qsd = quantize_q8(sd, d, sf);
        }
    }

    // Host view: kv_b is the per-head concatenation of k_nope and v rows.
    std::vector<float> kvb((std::size_t) nh * (qkn + vh) * kl);
    for (int hh = 0; hh < nh; ++hh) {
        for (int j = 0; j < qkn; ++j)
            for (int i = 0; i < kl; ++i)
                kvb[((std::size_t) hh * (qkn + vh) + j) * kl + i] = qkb.deq[((std::size_t) hh * kl + i) * qkn + j];
        std::copy_n(qvb.deq.data() + (std::size_t) hh * vh * kl, (std::size_t) vh * kl,
                    kvb.data() + ((std::size_t) hh * (qkn + vh) + qkn) * kl);
    }

    strata::xing4_0::MlaShape ms;
    ms.n_tok = n;
    ms.n_embd = d;
    ms.n_head = nh;
    ms.q_lora = ql;
    ms.kv_lora = kl;
    ms.qk_nope = qkn;
    ms.qk_rope = qkr;
    ms.v_head = vh;
    ms.rms_eps = 1e-6f;
    ms.scale = 1.0f / std::sqrt((float) qk);

    strata::xing4_0::LayerShape ls;
    ls.n_tok = n;
    ls.n_embd = d;
    ls.hc = h;
    ls.rms_eps = 1e-6f;
    ls.sinkhorn_iters = 20;
    ls.hc_eps = 1e-6f;
    ls.clamp_min = -30.0f;
    ls.clamp_max = 30.0f;
    ls.n_ff = ff;
    ls.n_expert = ne;
    ls.top_k = tk;
    ls.n_shared_ff = sf;
    ls.routed_scale = 2.0f;
    ls.mla = ms;

    strata::xing4_0::LayerWeights lw;
    lw.attn_hc_fn = ahc.data();
    lw.attn_hc_base = ahb.data();
    lw.attn_hc_scale = ahs.data();
    lw.attn_norm = anorm.data();
    lw.q_a_weight = qqa.deq.data();
    lw.q_a_norm = qan.data();
    lw.q_b_weight = qqb.deq.data();
    lw.kv_a_weight = qkva.deq.data();
    lw.kv_a_norm = kvan.data();
    lw.kv_b_weight = kvb.data();
    lw.o_weight = qo.deq.data();
    lw.ffn_hc_fn = fhc.data();
    lw.ffn_hc_base = fhb.data();
    lw.ffn_hc_scale = fhs.data();
    lw.ffn_norm = fnorm.data();
    if (!moe) {
        lw.dense_gate = qdg.deq.data();
        lw.dense_up = qdu.deq.data();
        lw.dense_down = qdd.deq.data();
    } else {
        lw.router_weight = rw.data();
        lw.router_bias = rb.data();
        lw.expert_gate = qeg.deq.data();
        lw.expert_up = qeu.deq.data();
        lw.expert_down = qed.deq.data();
        lw.shared_gate = sf > 0 ? qsg.deq.data() : nullptr;
        lw.shared_up = sf > 0 ? qsu.deq.data() : nullptr;
        lw.shared_down = sf > 0 ? qsd.deq.data() : nullptr;
    }

    const bool no_rope = std::getenv("XING4_TEST_NO_ROPE") != nullptr;
    std::vector<float> cos((std::size_t) n * (qkr / 2)), sin((std::size_t) n * (qkr / 2));
    for (int t = 0; t < n; ++t)
        for (int p = 0; p < qkr / 2; ++p) {
            const double theta = (double) (no_rope ? 0 : t) * std::pow(1.0e4, -2.0 * p / qkr);
            cos[(std::size_t) t * (qkr / 2) + p] = (float) std::cos(theta);
            sin[(std::size_t) t * (qkr / 2) + p] = (float) std::sin(theta);
        }

    const long long ws = strata::xing4_0::layer_workspace_floats(ls);
    const long long slots = strata::xing4_0::layer_router_slots(ls);
    std::vector<float> ref((std::size_t) n * h * d), workspace((std::size_t) ws);
    std::vector<std::int32_t> hids((std::size_t) std::max<long long>(slots, 1));
    std::vector<float> hw((std::size_t) std::max<long long>(slots, 1));
    const bool ok = strata::xing4_0::layer_forward(x.data(), cos.data(), sin.data(), lw, ls, ref.data(),
                                                   workspace.data(), hids.data(), hw.data());
    if (!ok) {
        check(false, "the host layer refused the shape");
        return;
    }

    // Device copies: every pointer the CUDA layer reads has to be device memory.
    float* dahc = upload(ahc);
    float* dahb = upload(ahb);
    float* dahs = upload(ahs);
    float* danorm = upload(anorm);
    float* dqan = upload(qan);
    float* dkvan = upload(kvan);
    float* dfhc = upload(fhc);
    float* dfhb = upload(fhb);
    float* dfhs = upload(fhs);
    float* dfnorm = upload(fnorm);
    void* dqa = upload(qqa.bytes);
    void* dqb = upload(qqb.bytes);
    void* dkva = upload(qkva.bytes);
    void* dkb = upload(qkb.bytes);
    void* dvb = upload(qvb.bytes);
    void* dov = upload(qo.bytes);
    void* ddg = nullptr;
    void* ddu = nullptr;
    void* ddd = nullptr;
    float* drw = nullptr;
    float* drb = nullptr;
    void* deg = nullptr;
    void* deu = nullptr;
    void* ded = nullptr;
    void* dsg = nullptr;
    void* dsu = nullptr;
    void* dsd = nullptr;
    if (!moe) {
        ddg = upload(qdg.bytes);
        ddu = upload(qdu.bytes);
        ddd = upload(qdd.bytes);
    } else {
        drw = upload(rw);
        drb = upload(rb);
        deg = upload(qeg.bytes);
        deu = upload(qeu.bytes);
        ded = upload(qed.bytes);
        if (sf > 0) {
            dsg = upload(qsg.bytes);
            dsu = upload(qsu.bytes);
            dsd = upload(qsd.bytes);
        }
    }

    strata::xing4_0::LayerGpuWeights gw;
    gw.attn_hc_fn = dahc;
    gw.attn_hc_fn_type = strata::xing4_0::own::kTypeF32;
    gw.attn_hc_base = dahb;
    gw.attn_hc_scale = dahs;
    gw.attn_norm = danorm;
    gw.q_a_weight = dqa;
    gw.q_a_type = strata::xing4_0::own::kTypeQ8_0;
    gw.q_a_norm = dqan;
    gw.q_b_weight = dqb;
    gw.q_b_type = strata::xing4_0::own::kTypeQ8_0;
    gw.kv_a_weight = dkva;
    gw.kv_a_type = strata::xing4_0::own::kTypeQ8_0;
    gw.kv_a_norm = dkvan;
    gw.k_b_weight = dkb;
    gw.k_b_type = strata::xing4_0::own::kTypeQ8_0;
    gw.v_b_weight = dvb;
    gw.v_b_type = strata::xing4_0::own::kTypeQ8_0;
    gw.o_weight = dov;
    gw.o_type = strata::xing4_0::own::kTypeQ8_0;
    gw.ffn_hc_fn = dfhc;
    gw.ffn_hc_fn_type = strata::xing4_0::own::kTypeF32;
    gw.ffn_hc_base = dfhb;
    gw.ffn_hc_scale = dfhs;
    gw.ffn_norm = dfnorm;
    if (!moe) {
        gw.dense_gate = ddg;
        gw.dense_up = ddu;
        gw.dense_down = ddd;
        gw.dense_type = strata::xing4_0::own::kTypeQ8_0;
    } else {
        gw.moe.router = drw;
        gw.moe.router_type = strata::xing4_0::own::kTypeF32;
        gw.moe.router_bias = drb;
        gw.moe.expert_gate = deg;
        gw.moe.expert_up = deu;
        gw.moe.expert_down = ded;
        gw.moe.expert_type = strata::xing4_0::own::kTypeQ8_0;
        if (sf > 0) {
            gw.moe.shared_gate = dsg;
            gw.moe.shared_up = dsu;
            gw.moe.shared_down = dsd;
            gw.moe.shared_type = strata::xing4_0::own::kTypeQ8_0;
        }
    }

    // Device side.  The cache path runs the same layer one token at a time through a real KvCache.
    strata::xing4_0::KvCache cache;
    std::string err;
    void* cache_cmpr = nullptr;
    void* cache_pe = nullptr;
    int kv_format = strata::xing4_0::kKvF32;
    if (mode == 1) {
        if (!strata::xing4_0::kv_cache_init(cache, 1, kl, qkr, n, strata::xing4_0::kKvF32, err)) {
            check(false, "the KV cache refused to allocate: " + err);
            return;
        }
        cache_cmpr = cache.kv_cmpr[0];
        cache_pe = cache.k_pe[0];
        kv_format = strata::xing4_0::kv_format(cache);
    }

    strata::xing4_0::own::mmvq_set_rows_per_warp(0);
    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    float* dx = upload(x);
    const std::vector<int32_t> posv{0, 1, 2, 3};
    const std::vector<int32_t> ropev = no_rope ? std::vector<int32_t>{0, 0, 0, 0} : posv;
    int32_t* dpos = upload(posv);
    int32_t* drope = upload(ropev);
    strata::xing4_0::LayerGpuShape one{};
    one.n_tok = 1;
    one.n_embd = d;
    one.hc = h;
    one.n_head = nh;
    one.q_lora = ql;
    one.kv_lora = kl;
    one.qk_nope = qkn;
    one.qk_rope = qkr;
    one.v_head = vh;
    one.n_ff = ff;
    one.n_expert = ne;
    one.top_k = tk;
    one.n_shared_ff = sf;
    one.routed_scale = 2.0f;
    one.rope_base = 1.0e4f;
    one.n_kv = n;
    // The serve loop reserves a long context and then asks for a short prompt; the attention split count follows
    // the RESERVE, so the scratch must be sized from it too (2026-12-18: a live-length size wrote part/pmd past
    // the scratch and an illegal access surfaced at the next expert upload).  A stride far above n_kv covers it.
    one.kv_stride = 256;
    strata::xing4_0::LayerGpuShape all = one;
    all.n_tok = n;
    // The launch takes its split count from kv_stride (serve's --context), so a long reserve must grow the
    // attention scratch.  Sized from the live length instead, nothing was reserved for part/pmd and the kernel
    // wrote past the scratch (2026-12-18).
    strata::xing4_0::LayerGpuShape live = one;
    live.kv_stride = 0;
    const std::size_t live_bytes = strata::xing4_0::layer_gpu_scratch_bytes(live);
    const std::size_t reserve_bytes = strata::xing4_0::layer_gpu_scratch_bytes(one);
    check(reserve_bytes > live_bytes, "a kv_stride of 256 reserves more attention scratch than the live length (" +
                                          std::to_string(reserve_bytes) + " vs " + std::to_string(live_bytes) + ")");
    const std::size_t scratch_bytes = std::max(strata::xing4_0::layer_gpu_scratch_bytes(one),
                                               strata::xing4_0::layer_gpu_scratch_bytes(all));
    float* dscratch = nullptr;
    cudaMalloc(&dscratch, scratch_bytes);
    std::int32_t* dids = nullptr;
    float* dw = nullptr;
    cudaMalloc(&dids, (std::size_t) std::max<long long>(slots, 1) * sizeof(std::int32_t));
    cudaMalloc(&dw, (std::size_t) std::max<long long>(slots, 1) * sizeof(float));

    std::vector<float> got((std::size_t) n * h * d, 0.0f);
    float* dout = nullptr;
    cudaMalloc(&dout, (std::size_t) n * h * d * sizeof(float));
    if (mode == 0) {
        strata::xing4_0::LayerGpuShape s{};
        s.n_tok = n;
        s.n_embd = d;
        s.hc = h;
        s.n_head = nh;
        s.q_lora = ql;
        s.kv_lora = kl;
        s.qk_nope = qkn;
        s.qk_rope = qkr;
        s.v_head = vh;
        s.n_ff = ff;
        s.n_expert = ne;
        s.top_k = tk;
        s.n_shared_ff = sf;
        s.routed_scale = 2.0f;
        s.rope_base = 1.0e4f;
        s.n_kv = n;
        s.kv_stride = 0;
        int32_t* dkv = upload(posv);
        const bool gok = strata::xing4_0::layer_forward(dx, drope, dkv, nullptr, nullptr, strata::xing4_0::kKvF32,
                                                        n, 0, gw, s, dout, dids, dw, dscratch, stream);
        cudaStreamSynchronize(stream);
        cudaFree(dkv);
        if (!gok) {
            check(false, "the GPU layer refused the shape");
            return;
        }
    } else {
        for (int t = 0; t < n; ++t) {
            strata::xing4_0::LayerGpuShape s{};
            s.n_tok = 1;
            s.n_embd = d;
            s.hc = h;
            s.n_head = nh;
            s.q_lora = ql;
            s.kv_lora = kl;
            s.qk_nope = qkn;
            s.qk_rope = qkr;
            s.v_head = vh;
            s.n_ff = ff;
            s.n_expert = ne;
            s.top_k = tk;
            s.n_shared_ff = sf;
            s.routed_scale = 2.0f;
            s.rope_base = 1.0e4f;
            s.n_kv = n;
            s.kv_stride = 256;   // a reserve longer than the four cached tokens, as serve's --context gives
            const bool gok = strata::xing4_0::layer_forward(dx + (std::size_t) t * h * d, dpos + t, dpos,
                                                            cache_cmpr, cache_pe, kv_format, t + 1, 0, gw, s,
                                                            dout + (std::size_t) t * h * d, dids, dw, dscratch,
                                                            stream);
            cudaStreamSynchronize(stream);
            if (!gok) {
                check(false, "the GPU layer refused the shape at token " + std::to_string(t));
                return;
            }
        }
    }

    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    const std::string tag = "tok=" + std::to_string(n) + " d=" + std::to_string(d) + " hc=" + std::to_string(h) +
                            " heads=" + std::to_string(nh) + (moe ? " moe" : " dense") +
                            (mode == 0 ? " chunk" : " cache");
    for (int t = 0; t < n; ++t) {
        std::vector<float> a(got.begin() + (std::size_t) t * h * d, got.begin() + (std::size_t) (t + 1) * h * d);
        std::vector<float> b(ref.begin() + (std::size_t) t * h * d, ref.begin() + (std::size_t) (t + 1) * h * d);
        std::printf("    token %d worst %.6f\n", t, worst(a, b));
    }
    const double w = worst(got, ref);
    double rmax = 0.0;
    for (float v : ref) rmax = std::max(rmax, (double) std::fabs(v));
    check(w < 3.5e-2 * std::max(1.0, rmax), tag + ": layer output matches the host (worst " + std::to_string(w) +
                                               ", max |ref| " + std::to_string(rmax) + ")");

    cudaFree(dsd);
    cudaFree(dsu);
    cudaFree(dsg);
    cudaFree(ded);
    cudaFree(deu);
    cudaFree(deg);
    cudaFree(drb);
    cudaFree(drw);
    cudaFree(ddd);
    cudaFree(ddu);
    cudaFree(ddg);
    cudaFree(dov);
    cudaFree(dvb);
    cudaFree(dkb);
    cudaFree(dkva);
    cudaFree(dqb);
    cudaFree(dqa);
    cudaFree(dfnorm);
    cudaFree(dfhs);
    cudaFree(dfhb);
    cudaFree(dfhc);
    cudaFree(dkvan);
    cudaFree(dqan);
    cudaFree(danorm);
    cudaFree(dahs);
    cudaFree(dahb);
    cudaFree(dahc);
    cudaFree(drope);
    cudaFree(dout);
    cudaFree(dw);
    cudaFree(dids);
    cudaFree(dscratch);
    cudaFree(dpos);
    cudaFree(dx);
    cudaStreamDestroy(stream);
}

void attention_case(int n_tok) {
    const int n = n_tok, d = 64, nh = 2, ql = 32, kl = 64, qkn = 32, qkr = 16, vh = 16;
    const int qk = qkn + qkr;
    std::mt19937 rng(9191u + (unsigned) n);
    std::vector<float> x = randn(rng, (std::size_t) n * d, 0.8f);
    std::vector<float> qa = randn(rng, (std::size_t) ql * d, 0.09f);
    std::vector<float> qan = randn(rng, (std::size_t) ql, 0.03f);
    for (float& v : qan) v = 1.0f + v;
    std::vector<float> qb = randn(rng, (std::size_t) nh * qk * ql, 0.09f);
    std::vector<float> kva = randn(rng, (std::size_t) (kl + qkr) * d, 0.09f);
    std::vector<float> kvan = randn(rng, (std::size_t) kl, 0.03f);
    for (float& v : kvan) v = 1.0f + v;
    // GGUF attn_k_b is the absorbed form: [head][kv_lora][qk_nope] (rows of width qk_nope).
    std::vector<float> kb = randn(rng, (std::size_t) nh * kl * qkn, 0.09f);
    std::vector<float> vb = randn(rng, (std::size_t) nh * vh * kl, 0.09f);
    std::vector<float> o = randn(rng, (std::size_t) d * nh * vh, 0.09f);
    const Q8 qqa = quantize_q8(qa, ql, d), qqb = quantize_q8(qb, nh * qk, ql), qkva = quantize_q8(kva, kl + qkr, d),
        qkb = quantize_q8(kb, nh * kl, qkn), qvb = quantize_q8(vb, nh * vh, kl), qo = quantize_q8(o, d, nh * vh);
    std::vector<float> kvb((std::size_t) nh * (qkn + vh) * kl);
    for (int hh = 0; hh < nh; ++hh) {
        for (int j = 0; j < qkn; ++j)
            for (int i = 0; i < kl; ++i)
                kvb[((std::size_t) hh * (qkn + vh) + j) * kl + i] = qkb.deq[((std::size_t) hh * kl + i) * qkn + j];
        std::copy_n(qvb.deq.data() + (std::size_t) hh * vh * kl, (std::size_t) vh * kl,
                    kvb.data() + ((std::size_t) hh * (qkn + vh) + qkn) * kl);
    }

    std::vector<float> cos((std::size_t) n * (qkr / 2)), sin((std::size_t) n * (qkr / 2));
    for (int t = 0; t < n; ++t)
        for (int p = 0; p < qkr / 2; ++p) {
            const double th = (double) t * std::pow(1.0e4, -2.0 * p / qkr);
            cos[(std::size_t) t * (qkr / 2) + p] = (float) std::cos(th);
            sin[(std::size_t) t * (qkr / 2) + p] = (float) std::sin(th);
        }
    strata::xing4_0::MlaShape ms;
    ms.n_tok = n;
    ms.n_embd = d;
    ms.n_head = nh;
    ms.q_lora = ql;
    ms.kv_lora = kl;
    ms.qk_nope = qkn;
    ms.qk_rope = qkr;
    ms.v_head = vh;
    ms.rms_eps = 1e-6f;
    ms.scale = 1.0f / std::sqrt((float) qk);
    std::vector<float> ref((std::size_t) n * d);
    std::vector<float> hostws((std::size_t) strata::xing4_0::mla_workspace_floats(ms));
    strata::xing4_0::mla_attention(x.data(), cos.data(), sin.data(), qqa.deq.data(), qan.data(), qqb.deq.data(),
                                   qkva.deq.data(), kvan.data(), kvb.data(), qo.deq.data(), ms, ref.data(),
                                   hostws.data());

    float* dx = upload(x);
    const std::vector<int32_t> pv = [] (int nn) {
        std::vector<int32_t> v(nn);
        for (int i = 0; i < nn; ++i) v[(std::size_t) i] = i;
        return v;
    }(n);
    int32_t* dpos = upload(pv);
    void* dqa = upload(qqa.bytes);
    void* dqb = upload(qqb.bytes);
    void* dkva = upload(qkva.bytes);
    void* dkb = upload(qkb.bytes);
    void* dvb = upload(qvb.bytes);
    void* dov = upload(qo.bytes);
    float* dqan = upload(qan);
    float* dkvan = upload(kvan);
    void* projsc = nullptr;
    cudaMalloc(&projsc, strata::xing4_0::mla_project_scratch_bytes(d, ql, kl, qk, qkr, nh, n));
    void* absbsc = nullptr;
    cudaMalloc(&absbsc, strata::xing4_0::mla_absorb_scratch_bytes(qkn, n, nh));
    void* attnsc = nullptr;
    cudaMalloc(&attnsc, strata::xing4_0::mla_attention_scratch_bytes(kl, vh, nh, n, n));
    void* q8cur = nullptr;
    cudaMalloc(&q8cur, strata::xing4_0::own::act_size(d, n));
    float* dabs = nullptr;
    cudaMalloc(&dabs, (std::size_t) kl * n * nh * sizeof(float));
    float* dkqv = nullptr;
    cudaMalloc(&dkqv, (std::size_t) vh * nh * n * sizeof(float));
    void* q8kqv = nullptr;
    cudaMalloc(&q8kqv, strata::xing4_0::own::act_size(vh * nh, n));
    float* dout = nullptr;
    cudaMalloc(&dout, (std::size_t) n * d * sizeof(float));
    cudaStream_t stream{};
    cudaStreamCreate(&stream);

    // Host replication of mla_project/absorb on the same dequantised weights, for locating a mismatch.
    std::vector<float> hq((std::size_t) n * nh * qk), hqpe((std::size_t) n * nh * qkr),
        hkv((std::size_t) n * kl), hkpe((std::size_t) n * qkr), habs((std::size_t) nh * n * kl);
    for (int t = 0; t < n; ++t) {
        const float* xr = x.data() + (std::size_t) t * d;
        std::vector<float> qa_t((std::size_t) ql), kvrow((std::size_t) kl + qkr);
        for (int i = 0; i < ql; ++i) qa_t[(std::size_t) i] = dot_row(qa.data() + (std::size_t) i * d, xr, d);
        float ss = 0.0f;
        for (float v : qa_t) ss += v * v;
        const float inv = 1.0f / std::sqrt(ss / (float) ql + 1e-6f);
        for (int i = 0; i < ql; ++i) qa_t[(std::size_t) i] *= inv * qan[(std::size_t) i];
        for (int hh = 0; hh < nh; ++hh) {
            float* qh = hq.data() + ((std::size_t) t * nh + hh) * qk;
            for (int i = 0; i < qk; ++i)
                qh[i] = dot_row(qb.data() + ((std::size_t) hh * qk + i) * ql, qa_t.data(), ql);
            for (int pp = 0; pp < qkr / 2; ++pp) {
                const float c = cos[(std::size_t) t * (qkr / 2) + pp], sn = sin[(std::size_t) t * (qkr / 2) + pp];
                const float x0 = qh[qkn + 2 * pp], x1 = qh[qkn + 2 * pp + 1];
                qh[qkn + 2 * pp] = x0 * c - x1 * sn;
                qh[qkn + 2 * pp + 1] = x1 * c + x0 * sn;
                hqpe[((std::size_t) t * nh + hh) * qkr + 2 * pp] = qh[qkn + 2 * pp];
                hqpe[((std::size_t) t * nh + hh) * qkr + 2 * pp + 1] = qh[qkn + 2 * pp + 1];
            }
            for (int i = 0; i < qkn; ++i) habs[((std::size_t) hh * n + t) * kl + i] = 0.0f;
        }
        for (int i = 0; i < kl + qkr; ++i) kvrow[(std::size_t) i] = dot_row(kva.data() + (std::size_t) i * d, xr, d);
        for (int pp = 0; pp < qkr / 2; ++pp) {
            const float c = cos[(std::size_t) t * (qkr / 2) + pp], sn = sin[(std::size_t) t * (qkr / 2) + pp];
            const float x0 = kvrow[(std::size_t) kl + 2 * pp], x1 = kvrow[(std::size_t) kl + 2 * pp + 1];
            hkpe[(std::size_t) t * qkr + 2 * pp] = x0 * c - x1 * sn;
            hkpe[(std::size_t) t * qkr + 2 * pp + 1] = x1 * c + x0 * sn;
        }
        ss = 0.0f;
        for (int i = 0; i < kl; ++i) ss += kvrow[(std::size_t) i] * kvrow[(std::size_t) i];
        const float kinv = 1.0f / std::sqrt(ss / (float) kl + 1e-6f);
        for (int i = 0; i < kl; ++i) hkv[(std::size_t) t * kl + i] = kvrow[(std::size_t) i] * kinv * kvan[(std::size_t) i];
        for (int hh = 0; hh < nh; ++hh)
            for (int i = 0; i < kl; ++i) {
                float v = 0.0f;
                for (int j = 0; j < qkn; ++j) v += kb[((std::size_t) hh * kl + i) * qkn + j] *
                                                hq[((std::size_t) t * nh + hh) * qk + j];
                habs[((std::size_t) hh * n + t) * kl + i] = v;
            }
    }

    // A second reference: attention from OUR host projections, to pin the host mla_attention itself.
    std::vector<float> mref((std::size_t) n * d);
    {
        std::vector<float> attn((std::size_t) n * nh * vh);
        for (int t = 0; t < n; ++t)
            for (int hh = 0; hh < nh; ++hh) {
                std::vector<float> sc((std::size_t) t + 1);
                float best = -INFINITY;
                for (int sq = 0; sq <= t; ++sq) {
                    float s_ = 0.0f;
                    for (int i = 0; i < kl; ++i)
                        s_ += habs[((std::size_t) hh * n + t) * kl + i] * hkv[(std::size_t) sq * kl + i];
                    for (int i = 0; i < qkr; ++i)
                        s_ += hqpe[((std::size_t) t * nh + hh) * qkr + i] * hkpe[(std::size_t) sq * qkr + i];
                    sc[(std::size_t) sq] = s_ * ms.scale;
                    best = std::max(best, sc[(std::size_t) sq]);
                }
                float sum = 0.0f;
                for (float& v : sc) { v = std::exp(v - best); sum += v; }
                for (float v : sc) {
                    (void) v;
                }
                for (int dv = 0; dv < vh; ++dv) {
                    float acc = 0.0f;
                    for (int sq = 0; sq <= t; ++sq) {
                        float vv = 0.0f;
                        for (int i = 0; i < kl; ++i)
                            vv += kvb[(std::size_t) hh * (qkn + vh) * kl + (std::size_t) (qkn + dv) * kl + i] *
                                  hkv[(std::size_t) sq * kl + i];
                        acc += sc[(std::size_t) sq] / sum * vv;
                    }
                    attn[((std::size_t) t * nh + hh) * vh + dv] = acc;
                }
            }
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < d; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < nh * vh; ++j) acc += o[(std::size_t) i * nh * vh + j] * attn[(std::size_t) t * nh * vh + j];
                mref[(std::size_t) t * d + i] = acc;
            }
        const double mw = worst(ref, mref);
        double mmax = 0.0;
        for (float v : ref) mmax = std::max(mmax, (double) std::fabs(v));
        check(mw < 3.5e-2 * std::max(1.0, mmax), "attention sub-chain: manual absorption agrees with the host MLA " +
                                                      std::string("(worst ") + std::to_string(mw) + ")");
    }

    strata::xing4_0::own::quantize_act(dx, q8cur, d, n, stream);
    const strata::xing4_0::MatIn cur = strata::xing4_0::mat_staged(nullptr, dx, q8cur, d, n, stream);
    strata::xing4_0::MlaProjected pj{};
    strata::xing4_0::mla_project(dx, dqa, strata::xing4_0::own::kTypeQ8_0, dqan, dqb,
                                   strata::xing4_0::own::kTypeQ8_0, dkva, strata::xing4_0::own::kTypeQ8_0,
                                   dkvan, d, ql, kl, qk, qkr, nh, n, dpos, 1e-6f, 1.0e4f, projsc, pj, cur,
                                   stream);
    strata::xing4_0::mla_absorb(pj.q, dkb, strata::xing4_0::own::kTypeQ8_0, qk, qkn, kl, nh, n, dabs,
                                  absbsc, stream);
    const float kq = 1.0f / std::sqrt((float) qk);
    strata::xing4_0::mla_attention(dabs, pj.q_pe, pj.kv_cmpr, pj.k_pe, strata::xing4_0::kKvF32, nullptr, dvb,
                                     strata::xing4_0::own::kTypeQ8_0, kl, qkr, vh, nh, n, n, dpos, dpos, 0, kq,
                                     dkqv, attnsc, stream, 0);
    strata::xing4_0::own::quantize_act(dkqv, q8kqv, vh * nh, n, stream);
    strata::xing4_0::own::mmvq(strata::xing4_0::own::kTypeQ8_0, dov, q8kqv, dout, vh * nh, d, n, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> got((std::size_t) n * d);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> gqpe(hqpe.size()), gkv(hkv.size()), gkpe(hkpe.size()), gabs(habs.size());
    cudaMemcpy(gqpe.data(), pj.q_pe, gqpe.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gkv.data(), pj.kv_cmpr, gkv.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gkpe.data(), pj.k_pe, gkpe.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gabs.data(), dabs, gabs.size() * 4, cudaMemcpyDeviceToHost);
    double proj_w = 0.0;
    for (int t = 0; t < n; ++t) {
        auto sl = [&](const std::vector<float>& v, std::size_t w) {
            return std::vector<float>(v.begin() + (std::size_t) t * w, v.begin() + (std::size_t) (t + 1) * w);
        };
        proj_w = std::max(proj_w, worst(sl(hqpe, nh * qkr), sl(gqpe, nh * qkr)));
        proj_w = std::max(proj_w, worst(sl(hkv, kl), sl(gkv, kl)));
        proj_w = std::max(proj_w, worst(sl(hkpe, qkr), sl(gkpe, qkr)));
    }
    std::printf("    project   worst %.6f\n", proj_w);
    double abs_w = 0.0, abs_max = 0.0;
    for (std::size_t i = 0; i < habs.size(); ++i) {
        abs_w = std::max(abs_w, (double) std::fabs((double) habs[i] - gabs[i]));
        abs_max = std::max(abs_max, (double) std::fabs(habs[i]));
    }
    std::printf("    absorb    worst %.6f (max |abs| %.3f)\n", abs_w, abs_max);
    const double w = worst(got, ref);
    double rmax = 0.0;
    for (float v : ref) rmax = std::max(rmax, (double) std::fabs(v));
    std::printf("    attention worst %.6f (max |ref| %.3f)\n", w, rmax);
    check(w < 3.5e-2 * std::max(1.0, rmax), "attention tok=" + std::to_string(n) + ": matches the host (worst " +
                                              std::to_string(w) + ", max |ref| " + std::to_string(rmax) + ")");
    cudaFree(dout); cudaFree(q8kqv); cudaFree(dkqv); cudaFree(dabs); cudaFree(q8cur); cudaFree(attnsc);
    cudaFree(absbsc); cudaFree(projsc); cudaFree(dkvan); cudaFree(dqan); cudaFree(dov); cudaFree(dvb);
    cudaFree(dkb); cudaFree(dkva); cudaFree(dqb); cudaFree(dqa); cudaFree(dpos); cudaFree(dx);
    cudaStreamDestroy(stream);
}


// The per-head grouped product picks its tile from the row count. Above 192 rows the 128x128 tile is the
// default, but some cards (the T4's 64 KiB dynamic shared memory) cannot opt into it. A failed launch used to
// leave the destination untouched and still report success; 197 tokens is the first length on that path.
void grouped_mmq_case() {
    const int n_in = 128, n_out = 512, n_group = 4, n_tok = 197;
    std::mt19937 rng(20261218u);
    std::vector<float> w = randn(rng, (std::size_t) n_out * n_in, 0.09f);
    const Q8 qw = quantize_q8(w, n_out, n_in);
    const std::size_t head_bytes = qw.bytes.size();
    std::vector<unsigned char> weights(head_bytes * n_group);
    for (int g = 0; g < n_group; ++g)
        std::copy(qw.bytes.begin(), qw.bytes.end(), weights.begin() + (std::size_t) g * head_bytes);
    std::vector<float> x = randn(rng, (std::size_t) n_group * n_tok * n_in, 0.8f);

    const std::size_t scratch_bytes = strata::xing4_0::grouped_mmq_scratch_bytes(
        strata::xing4_0::own::kTypeQ8_0, n_in, n_group, n_tok);
    check(scratch_bytes > 0, "grouped MMQ sizes a 197-token prompt");
    void* dw = upload(weights);
    float* dx = upload(x);
    void* dscratch = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dscratch, scratch_bytes);
    cudaMalloc(&dy, (std::size_t) n_group * n_tok * n_out * sizeof(float));
    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    const bool launched = strata::xing4_0::grouped_product_mmq(
        dw, strata::xing4_0::own::kTypeQ8_0, head_bytes, dx, n_in, n_out, n_group, n_tok, dy, dscratch,
        scratch_bytes, stream);
    check(launched, "grouped MMQ launches at 197 tokens on this card");
    cudaStreamSynchronize(stream);
    std::vector<float> got((std::size_t) n_group * n_tok * n_out, 0.0f);
    cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double worst_diff = 0.0, mag = 1e-9;
    for (int g = 0; g < n_group; ++g) {
        for (int t = 0; t < n_tok; ++t) {
            const float* xr = x.data() + ((std::size_t) g * n_tok + t) * n_in;
            const float* yr = got.data() + ((std::size_t) g * n_tok + t) * n_out;
            for (int r = 0; r < n_out; ++r) {
                const float ref = dot_row(qw.deq.data() + (std::size_t) r * n_in, xr, n_in);
                worst_diff = std::max(worst_diff, (double) std::fabs((double) yr[r] - (double) ref));
                mag = std::max(mag, (double) std::fabs((double) ref));
            }
        }
    }
    check(worst_diff < 3.5e-2 * std::max(1.0, mag),
          "grouped MMQ 197 tokens matches the dequantised weights (worst " + std::to_string(worst_diff) +
              ", max |ref| " + std::to_string(mag) + ")");
    cudaFree(dy);
    cudaFree(dscratch);
    cudaFree(dx);
    cudaFree(dw);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    std::printf("Xing4.0 decoder layer on CUDA vs the host composition\n");
    attention_case(2);
    grouped_mmq_case();
    Case dense;
    dense.n_tok = 2;
    dense.n_embd = 64;
    dense.hc = 4;
    dense.n_head = 2;
    dense.q_lora = 32;
    dense.kv_lora = 64;
    dense.qk_nope = 32;
    dense.qk_rope = 16;
    dense.v_head = 16;
    dense.n_ff = 64;
    layer_case(dense, 0, false);
    layer_case(dense, 1, false);

    // The layer scratch sizes the absorbed query and the attention head output by n_head; the hyper-connection
    // stream count is a different number. Eight heads over four streams is the shape that catches the mix-up.
    Case wide = dense;
    wide.n_tok = 2;
    wide.n_head = 8;
    layer_case(wide, 0, false);
    layer_case(wide, 1, false);

    Case moe = dense;
    moe.n_expert = 4;
    moe.top_k = 2;
    moe.n_shared_ff = 32;
    layer_case(moe, 0, true);
    layer_case(moe, 1, true);

    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
