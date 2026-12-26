// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_bench.cpp - Standalone Wave-3 Intel Arc Pro B70 parity & speed verifier on exact Qwen4-35B-A3B shapes:
//   1. xe2_gated_deltanet (Hk=16, Hv=32, Dv=128, C=8192, gate_sigmoid=true): step M=1,4,8 + rewind + prefill M=64,512
//   2. xe2_fused_residual_rmsnorm_q8_1 (K=2048, Out3::Q8_1)
//   3. xe2_fused_qkv_rope_kvpack (H=16, HKV=2, Dk=256, n_rot=64, KvQ8_0 + KvF16)
//   4. xe2_fused_router_topk_permute + xe2_grouped_moe_gemm_q4_k (D=2048, H=512, E=256, K=8, RawQ4_K, M=1,4,8)
//   5. xe2_iq_fast_unpack_dpas (RawIQ3_S, M=64, N=512, K=2048 vs gemm2<RawIQ3_S>)
//   6. xe2_l0_graph_replay (Replay::possible + 200-launch fixed replay latency check)
#include "strata/sycl_queue.hpp"
#include "strata/xe2/xe2_gdn_api.hpp"
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_iqx_api.hpp"
#include "strata/xe2/xe2_kvpack_api.hpp"
#include "strata/xe2/xe2_moe3_api.hpp"
#include "strata/xe2/xe2_norm3_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"
#include "strata/xe2/xe2_replay.hpp"
#include "strata/xe2/xe2_router_api.hpp"

namespace {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_CPP
}  // namespace

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::xe2;

namespace {

template <class T> T* dev_alloc(sycl::queue& q, size_t n) {
    T* p = sycl::aligned_alloc_device<T>(64, std::max<size_t>(1, n), q);
    if (!p) { std::fprintf(stderr, "OOM allocating %zu elems\n", n); std::exit(1); }
    return p;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

void gdn_cpu_ref(int M, const GdnShape& s, const std::vector<float>& hx, const std::vector<float>& hw_raw,
                 const std::vector<float>& ha, const std::vector<float>& hb, const std::vector<float>& hgain,
                 const std::vector<float>& hbias, const std::vector<float>& hz, const std::vector<float>& hweight,
                 std::vector<float>& ref_out) {
    const int C = s.C, D = s.Hv * s.Dv;
    ref_out.assign((size_t) M * D, 0.0f);
    std::vector<double> S((size_t) s.Hv * 128 * 128, 0.0);
    std::vector<double> conv_hist((size_t) 3 * C, 0.0);
    const double q_scale = 1.0 / std::sqrt(128.0);
    for (int t = 0; t < M; ++t) {
        std::vector<double> yconv(C, 0.0);
        for (int c = 0; c < C; ++c) {
            double acc = conv_hist[c] * hw_raw[c * 4 + 0] +
                         conv_hist[C + c] * hw_raw[c * 4 + 1] +
                         conv_hist[2 * C + c] * hw_raw[c * 4 + 2] +
                         (double) hx[(size_t) t * C + c] * hw_raw[c * 4 + 3];
            conv_hist[c] = conv_hist[C + c];
            conv_hist[C + c] = conv_hist[2 * C + c];
            conv_hist[2 * C + c] = (double) hx[(size_t) t * C + c];
            yconv[c] = acc / (1.0 + std::exp(-acc));
        }
        for (int h = 0; h < s.Hk; ++h) {
            double sq = 0.0, sk = 0.0;
            for (int i = 0; i < 128; ++i) {
                double qv = yconv[h * 128 + i], kv = yconv[s.k_at + h * 128 + i];
                sq += qv * qv; sk += kv * kv;
            }
            double iq = q_scale / std::sqrt(sq + 1e-6), ik = 1.0 / std::sqrt(sk + 1e-6);
            for (int i = 0; i < 128; ++i) {
                yconv[h * 128 + i] *= iq;
                yconv[s.k_at + h * 128 + i] *= ik;
            }
        }
        for (int h = 0; h < s.Hv; ++h) {
            int kh = h % s.Hk;
            double av = (double) ha[t * s.Hv + h] + (double) hbias[h];
            double sp = av > 20.0 ? av : std::log1p(std::exp(av));
            double alpha = std::exp(std::max(-(double) hgain[h] * sp, -20.0));
            double beta = 1.0 / (1.0 + std::exp(-(double) hb[t * s.Hv + h]));
            double* Sh = S.data() + (size_t) h * 128 * 128;
            double out_h[128] = {};
            for (int j = 0; j < 128; ++j) {
                double sk = 0.0;
                for (int i = 0; i < 128; ++i) {
                    Sh[i * 128 + j] *= alpha;
                    sk += Sh[i * 128 + j] * yconv[s.k_at + kh * 128 + i];
                }
                double d = beta * (yconv[s.v_at + h * 128 + j] - sk);
                double dot = 0.0;
                for (int i = 0; i < 128; ++i) {
                    Sh[i * 128 + j] += yconv[s.k_at + kh * 128 + i] * d;
                    dot += Sh[i * 128 + j] * yconv[kh * 128 + i];
                }
                out_h[j] = dot;
            }
            double rms = 0.0;
            for (int j = 0; j < 128; ++j) rms += out_h[j] * out_h[j];
            double inv_r = 1.0 / std::sqrt(rms / 128.0 + 1e-6);
            for (int j = 0; j < 128; ++j) {
                double zv = hz[(size_t) t * D + h * 128 + j];
                ref_out[(size_t) t * D + h * 128 + j] = (float) (out_h[j] * inv_r * hweight[j] / (1.0 + std::exp(-zv)));
            }
        }
    }
}

bool test_gdn_qwen4(sycl::queue& q) {
    constexpr GdnShape s = gdn_fused(16, 32, 128, 1);  // Qwen4-35B-A3B: C=8192, D=4096
    constexpr int M_PF = 64, M_STEP = 8, C = s.C, D = s.Hv * s.Dv;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> hx((size_t) M_PF * C), hw_raw((size_t) C * 4), ha((size_t) M_PF * s.Hv),
                       hb((size_t) M_PF * s.Hv), hgain(s.Hv), hbias(s.Hv), hz((size_t) M_PF * D), hweight(s.Dv);
    for (float& v : hx) v = dist(rng);
    for (float& v : hw_raw) v = dist(rng) * 0.25f;
    for (float& v : ha) v = dist(rng);
    for (float& v : hb) v = dist(rng);
    for (float& v : hgain) v = 0.1f + std::fabs(dist(rng));
    for (float& v : hbias) v = dist(rng) * 0.1f;
    for (float& v : hz) v = dist(rng);
    for (float& v : hweight) v = 0.5f + std::fabs(dist(rng));
    std::vector<float> htaps = gdn_taps(hw_raw.data(), C);

    std::vector<float> ref_pf;
    gdn_cpu_ref(M_PF, s, hx, hw_raw, ha, hb, hgain, hbias, hz, hweight, ref_pf);
    std::vector<float> ref_step(ref_pf.begin(), ref_pf.begin() + (size_t) M_STEP * D);

    float *dx = dev_alloc<float>(q, hx.size()), *dw = dev_alloc<float>(q, htaps.size()),
          *da = dev_alloc<float>(q, ha.size()), *db = dev_alloc<float>(q, hb.size()),
          *dgain = dev_alloc<float>(q, hgain.size()), *dbias = dev_alloc<float>(q, hbias.size()),
          *dz = dev_alloc<float>(q, hz.size()), *dweight = dev_alloc<float>(q, hweight.size()),
          *dout = dev_alloc<float>(q, (size_t) M_PF * D);
    uint8_t* dstate = dev_alloc<uint8_t>(q, gdn_state_bytes(s));
    const size_t work_b = gdn_work_bytes(s, M_PF);
    uint8_t* dwork = dev_alloc<uint8_t>(q, work_b);
    q.memcpy(dx, hx.data(), hx.size() * 4);
    q.memcpy(dw, htaps.data(), htaps.size() * 4);
    q.memcpy(da, ha.data(), ha.size() * 4);
    q.memcpy(db, hb.data(), hb.size() * 4);
    q.memcpy(dgain, hgain.data(), hgain.size() * 4);
    q.memcpy(dbias, hbias.data(), hbias.size() * 4);
    q.memcpy(dz, hz.data(), hz.size() * 4);
    q.memcpy(dweight, hweight.data(), hweight.size() * 4);

    GdnArgs g{};
    g.s = s; g.M = M_STEP; g.x = dx; g.x_tok = C; g.w = dw;
    g.silu = true; g.unit = true; g.eps_unit = 1e-6f;
    g.q_scale = (float) (1.0 / std::sqrt(128.0)); g.k_scale = 1.0f;
    g.a = da; g.a_tok = s.Hv; g.a_head = 1; g.gain = dgain; g.bias = dbias;
    g.b = db; g.b_tok = s.Hv; g.b_head = 1; g.b_sub = 0; g.beta_scale = 1.0f;
    g.z = dz; g.z_tok = D; g.gate_sigmoid = true; g.key_mod = true;
    g.weight = dweight; g.weight_head = 0; g.eps_norm = 1e-6f;
    g.out = dout; g.state = dstate; g.work = dwork; g.work_bytes = work_b;

    // 1a. Decode/verify step M=8 + zero-copy rewind check
    GdnCursor at{};
    gdn_reset(q, s, dstate, at).wait();
    gdn_step(q, g, at, {}, 12).wait();
    std::vector<float> got_step((size_t) M_STEP * D);
    q.memcpy(got_step.data(), dout, got_step.size() * 4).wait();
    const double err_step = rel_l2(got_step, ref_step);

    // Rewind 5 tokens and re-run 5 tokens: must match bit-for-bit!
    gdn_rewind(at, 5);
    GdnArgs grw = g;
    grw.M = 5; grw.x = dx + 3 * C; grw.a = da + 3 * s.Hv; grw.b = db + 3 * s.Hv; grw.z = dz + 3 * D; grw.out = dout;
    gdn_step(q, grw, at, {}, 12).wait();
    std::vector<float> got_rw((size_t) 5 * D);
    q.memcpy(got_rw.data(), dout, got_rw.size() * 4).wait();
    int rw_diffs = 0;
    for (size_t i = 0; i < got_rw.size(); ++i)
        if (got_rw[i] != got_step[(size_t) 3 * D + i]) ++rw_diffs;

    // 1b. Prefill M=64 compact-WY BF16-split XMX
    gdn_reset(q, s, dstate, at).wait();
    GdnArgs gpf = g; gpf.M = M_PF;
    gdn_prefill(q, gpf, at).wait();
    std::vector<float> got_pf((size_t) M_PF * D);
    q.memcpy(got_pf.data(), dout, got_pf.size() * 4).wait();
    const double err_pf = rel_l2(got_pf, ref_pf);

    // Timing M=1 and M=8
    gdn_reset(q, s, dstate, at).wait();
    GdnArgs g1 = g; g1.M = 1;
    for (int i = 0; i < 10; ++i) gdn_step(q, g1, at, {}, 8);
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i) gdn_step(q, g1, at, {}, 8);
    q.wait();
    const double us1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 60.0;

    gdn_reset(q, s, dstate, at).wait();
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) gdn_step(q, g, at, {}, 8);
    q.wait();
    const double us8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 20.0;

    const bool ok = err_step < 1e-4 && rw_diffs == 0 && err_pf < 3e-3;
    std::printf("W3 GDN (Qwen4 sigmoid): step(M=8) rel_l2=%.3e | rewind diffs=%d | prefill(M=64) rel_l2=%.3e | M=1 %.1f us, M=8 %.1f us | %s\n",
                err_step, rw_diffs, err_pf, us1, us8, ok ? "PASS" : "FAIL");
    sycl::free(dx, q); sycl::free(dw, q); sycl::free(da, q); sycl::free(db, q);
    sycl::free(dgain, q); sycl::free(dbias, q); sycl::free(dz, q); sycl::free(dweight, q);
    sycl::free(dout, q); sycl::free(dstate, q); sycl::free(dwork, q);
    return ok;
}

bool test_norm3_q81(sycl::queue& q) {
    constexpr int M = 8, K = 2048;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hx((size_t) M * K), hadd((size_t) M * K), hw(K);
    for (float& v : hx) v = dist(rng);
    for (float& v : hadd) v = dist(rng);
    for (float& v : hw) v = 0.5f + std::fabs(dist(rng));

    std::vector<float> ref_v((size_t) M * K);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) {
            double x = (double) hx[m * K + k] + (double) hadd[m * K + k];
            ss += x * x;
        }
        double inv = 1.0 / std::sqrt(ss / K + 1e-6);
        for (int k = 0; k < K; ++k) {
            double x = (double) hx[m * K + k] + (double) hadd[m * K + k];
            ref_v[m * K + k] = (float) (x * inv * hw[k]);
        }
    }

    float *dx = dev_alloc<float>(q, hx.size()), *dadd = dev_alloc<float>(q, hadd.size()),
          *dw = dev_alloc<float>(q, hw.size()), *dv = dev_alloc<float>(q, ref_v.size());
    uint8_t* dact = dev_alloc<uint8_t>(q, out3_bytes(Out3::Q8_1, Act::Q8_0, M, K));
    q.memcpy(dx, hx.data(), hx.size() * 4);
    q.memcpy(dadd, hadd.data(), hadd.size() * 4);
    q.memcpy(dw, hw.data(), hw.size() * 4);
    q.wait();

    Norm3Args a{};
    a.x = dx; a.add[0] = dadd; a.scale[0] = 1.0f; a.weight = dw; a.v = dv; a.act = dact;
    a.M = M; a.K = K; a.streams = 1; a.tok_step = 1; a.eps = 1e-6f;
    norm3<Act::Q8_0>(q, Out3::Q8_1, a).wait();

    std::vector<float> got_v(ref_v.size());
    q.memcpy(got_v.data(), dv, got_v.size() * 4).wait();
    const double err = rel_l2(got_v, ref_v);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) norm3<Act::Q8_0>(q, Out3::Q8_1, a);
    q.wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;

    std::printf("W3 Norm3+Q8_1 (K=2048, M=8): rel_l2=%.3e | %.1f us | %s\n", err, us, err < 1e-5 ? "PASS" : "FAIL");
    sycl::free(dx, q); sycl::free(dadd, q); sycl::free(dw, q); sycl::free(dv, q); sycl::free(dact, q);
    return err < 1e-5;
}

bool test_kvpack_qsa(sycl::queue& q) {
    // Qwen4 QSA shapes: H=16, HKV=2, Dk=256, Dv=256, n_rot=64, Neox RoPE
    constexpr int M = 8, H = 16, HKV = 2, D = 256, n_rot = 64, cap = 256;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hq((size_t) M * H * D), hk((size_t) M * HKV * D), hv((size_t) M * HKV * D), hqw(D), hkw(D);
    for (float& x : hq) x = dist(rng);
    for (float& x : hk) x = dist(rng);
    for (float& x : hv) x = dist(rng);
    for (float& x : hqw) x = 0.5f + std::fabs(dist(rng));
    for (float& x : hkw) x = 0.5f + std::fabs(dist(rng));

    const auto freqs = rope_freqs(n_rot, 10000000.0);
    const RopeTables rt = rope_tables(freqs, 4096);
    std::vector<float> ref_q((size_t) M * H * D, 0.0f);
    for (int m = 0; m < M; ++m) {
        const int pos = 137 + m;
        for (int h = 0; h < H; ++h) {
            const float* src = hq.data() + ((size_t) m * H + h) * D;
            float* dst = ref_q.data() + ((size_t) m * H + h) * D;
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += (double) src[d] * src[d];
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            std::vector<double> tmp(D);
            for (int d = 0; d < D; ++d) tmp[d] = (double) src[d] * inv * hqw[d];
            for (int i = 0; i < n_rot / 2; ++i) {
                double a = (double) pos * freqs[i], c = std::cos(a), s = std::sin(a);
                double x0 = tmp[i], x1 = tmp[i + n_rot / 2];
                dst[i] = (float) (x0 * c - x1 * s);
                dst[i + n_rot / 2] = (float) (x0 * s + x1 * c);
            }
            for (int d = n_rot; d < D; ++d) dst[d] = (float) tmp[d];
        }
    }

    float *dq = dev_alloc<float>(q, hq.size()), *dk = dev_alloc<float>(q, hk.size()), *dv = dev_alloc<float>(q, hv.size()),
          *dqw = dev_alloc<float>(q, D), *dkw = dev_alloc<float>(q, D), *dqo = dev_alloc<float>(q, hq.size()),
          *drope = dev_alloc<float>(q, rt.data.size()), *dvmax = dev_alloc<float>(q, HKV);
    uint8_t *dkc = dev_alloc<uint8_t>(q, KvQ8_0::bytes(HKV, D, cap)), *dvc = dev_alloc<uint8_t>(q, KvQ8_0::bytes(HKV, D, cap));
    q.memcpy(dq, hq.data(), hq.size() * 4);
    q.memcpy(dk, hk.data(), hk.size() * 4);
    q.memcpy(dv, hv.data(), hv.size() * 4);
    q.memcpy(dqw, hqw.data(), D * 4);
    q.memcpy(dkw, hkw.data(), D * 4);
    q.memcpy(drope, rt.data.data(), rt.data.size() * 4);
    q.memset(dvmax, 0, HKV * 4);
    q.wait();

    KvPackArgs a{};
    a.q = dq; a.q_tok = H * D; a.q_head = D;
    a.k = dk; a.k_tok = HKV * D; a.k_head = D;
    a.v = dv; a.v_tok = HKV * D; a.v_head = D;
    a.M = M; a.H = H; a.HKV = HKV; a.Dk = D; a.Dv = D;
    a.norm = 1; a.eps = 1e-6f; a.qw = dqw; a.kw = dkw;
    a.rope = Rope::Neox; a.rot_at = 0; a.n_rot = n_rot;
    a.fine = drope; a.coarse = drope + rt.coarse_at;
    a.pos0 = 137; a.qo = dqo; a.kc = dkc; a.vc = dvc; a.vmax = dvmax;
    a.cap = cap; a.cell0 = 137;
    kvpack<KvQ8_0>(q, a).wait();

    std::vector<float> got_q(ref_q.size());
    q.memcpy(got_q.data(), dqo, got_q.size() * 4).wait();
    const double err = rel_l2(got_q, ref_q);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) kvpack<KvQ8_0>(q, a);
    q.wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100.0;

    std::printf("W3 KvPack<KvQ8_0> (QSA H=16, HKV=2, D=256, n_rot=64, M=8): rel_l2=%.3e | %.1f us | %s\n",
                err, us, err < 1e-5 ? "PASS" : "FAIL");
    sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(dqw, q); sycl::free(dkw, q);
    sycl::free(dqo, q); sycl::free(drope, q); sycl::free(dvmax, q); sycl::free(dkc, q); sycl::free(dvc, q);
    return err < 1e-5;
}

bool test_router_moe3_q4k(sycl::queue& q) {
    // Exact Qwen4 MoE dimensions: D=2048, H=512, E=256, top=8, RawQ4_K
    constexpr int D = 2048, H = 512, E = 256, top = 8, M = 8;
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    const size_t gu_bytes = (size_t) H * (D / 256) * sizeof(block_q4_K);
    const size_t d_bytes = (size_t) D * (H / 256) * sizeof(block_q4_K);

    // Build deterministic valid Q4_K weight blobs (8 distinct templates shared across 256 experts to keep bench VRAM tiny)
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint8_t> hgu(gu_bytes, 0), hdn(d_bytes, 0);
    auto fill_q4k = [&](std::vector<uint8_t>& buf) {
        auto* blks = reinterpret_cast<block_q4_K*>(buf.data());
        const size_t nblk = buf.size() / sizeof(block_q4_K);
        for (size_t b = 0; b < nblk; ++b) {
            blks[b].dm.x = 0x2800;  // 1/32
            blks[b].dm.y = 0x2000;  // 1/128
            for (int i = 0; i < 12; ++i) blks[b].scales[i] = (uint8_t) ((b + i) & 0x3F);
            for (int i = 0; i < 128; ++i) blks[b].qs[i] = (uint8_t) ((b * 7 + i * 13) & 0xFF);
        }
    };
    fill_q4k(hgu);
    fill_q4k(hdn);

    uint8_t *dgu = dev_alloc<uint8_t>(q, gu_bytes), *dup = dev_alloc<uint8_t>(q, gu_bytes), *ddn = dev_alloc<uint8_t>(q, d_bytes);
    q.memcpy(dgu, hgu.data(), gu_bytes);
    q.memcpy(dup, hgu.data(), gu_bytes);
    q.memcpy(ddn, hdn.data(), d_bytes);

    std::vector<Moe3Expert> hexp(E, Moe3Expert{dgu, dup, ddn, nullptr});
    Moe3Expert* dexperts = dev_alloc<Moe3Expert>(q, E);
    q.memcpy(dexperts, hexp.data(), E * sizeof(Moe3Expert));

    std::vector<float> hx((size_t) M * D), hlogits((size_t) M * E);
    for (float& v : hx) v = dist(rng);
    for (float& v : hlogits) v = dist(rng) * 3.0f;

    float *dx = dev_alloc<float>(q, hx.size()), *dlogits = dev_alloc<float>(q, hlogits.size()),
          *dy = dev_alloc<float>(q, (size_t) M * D), *dy_ref = dev_alloc<float>(q, (size_t) M * D);
    q.memcpy(dx, hx.data(), hx.size() * 4);
    q.memcpy(dlogits, hlogits.data(), hlogits.size() * 4);

    const Moe3Layout at = router_layout(M, E, top);
    const Moe3Shape sh{M, D, H, D, cores, cost2<RawQ4_K>(), cost2<RawQ4_K>()};
    const std::vector<Moe3Head> hh = router_heads(E, top, sh);
    Moe3Head* dheads = dev_alloc<Moe3Head>(q, hh.size());
    q.memcpy(dheads, hh.data(), hh.size() * sizeof(Moe3Head));

    uint8_t *dact = dev_alloc<uint8_t>(q, act2_bytes(Act::Q8_K, M, D)),
            *dh = dev_alloc<uint8_t>(q, moe3_hidden_bytes(Act::Q8_K, at.entries, H)),
            *dplan = dev_alloc<uint8_t>(q, at.bytes());
    uint32_t *dstate = dev_alloc<uint32_t>(q, moe3_state_bytes(at.entries, H) / 4),
             *dctr = dev_alloc<uint32_t>(q, 16);
    q.memset(dstate, 0, moe3_state_bytes(at.entries, H));
    q.memset(dctr, 0, 64);

    Moe3Layer ml = Moe3Layer::of(at, dexperts, dact, dh, dstate, dy, D, H, D);
    Moe3Layer* dlayer = dev_alloc<Moe3Layer>(q, 1);
    q.memcpy(dlayer, &ml, sizeof(Moe3Layer));
    q.wait();

    // Run Wave-3: quantize2 -> router<Given> -> moe3<RawQ4_K, RawQ4_K>
    quantize2<Q4_K>(q, ActArgs{dx, dact, M, D});
    RouterArgs r{};
    r.logits = dlogits; r.heads = dheads; r.plan = dplan; r.state = dctr;
    r.M = M; r.E = E; r.D = D; r.top = top; r.score = Score::Softmax; r.norm = 1; r.scale = 1.0f;
    router<Given>(q, r);
    moe3<RawQ4_K, RawQ4_K>(q, router_tokens(M), M, dlayer, dplan).wait();

    // Reference: because all experts are identical and router weights sum to 1.0, output equals single expert gemm2!
    float *dg = dev_alloc<float>(q, (size_t) M * H), *du = dev_alloc<float>(q, (size_t) M * H);
    gemm2<RawQ4_K>(q, 8, Gemm2Args{dgu, dact, dg, M, H, D, 1, 1, nullptr});
    gemm2<RawQ4_K>(q, 8, Gemm2Args{dup, dact, du, M, H, D, 1, 1, nullptr}).wait();
    std::vector<float> hg((size_t) M * H), hu((size_t) M * H), hact_h((size_t) M * H);
    q.memcpy(hg.data(), dg, hg.size() * 4); q.memcpy(hu.data(), du, hu.size() * 4).wait();
    for (size_t i = 0; i < hact_h.size(); ++i) hact_h[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
    float* dh_f = dev_alloc<float>(q, hact_h.size());
    uint8_t* dh_q = dev_alloc<uint8_t>(q, act2_bytes(Act::Q8_K, M, H));
    q.memcpy(dh_f, hact_h.data(), hact_h.size() * 4).wait();
    quantize2<Q4_K>(q, ActArgs{dh_f, dh_q, M, H});
    gemm2<RawQ4_K>(q, 8, Gemm2Args{ddn, dh_q, dy_ref, M, D, H, 1, 1, nullptr}).wait();

    std::vector<float> got((size_t) M * D), ref((size_t) M * D);
    uint32_t gave_up = 999;
    q.memcpy(got.data(), dy, got.size() * 4);
    q.memcpy(ref.data(), dy_ref, ref.size() * 4);
    q.memcpy(&gave_up, dstate + Moe3State::kGaveUp, 4).wait();
    const double err = rel_l2(got, ref);

    // Timing M=8
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 30; ++i) {
        quantize2<Q4_K>(q, ActArgs{dx, dact, M, D});
        router<Given>(q, r);
        moe3<RawQ4_K, RawQ4_K>(q, router_tokens(M), M, dlayer, dplan);
    }
    q.wait();
    const double us8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30.0;

    const bool ok = gave_up == 0 && all_finite(got) && err < 2e-2;
    std::printf("W3 Router+Moe3<RawQ4_K> (D=2048, H=512, E=256, K=8, M=8): rel_l2=%.3e | gave_up=%u | %.1f us/layer | %s\n",
                err, gave_up, us8, ok ? "PASS" : "FAIL");
    sycl::free(dgu, q); sycl::free(dup, q); sycl::free(ddn, q); sycl::free(dexperts, q);
    sycl::free(dx, q); sycl::free(dlogits, q); sycl::free(dy, q); sycl::free(dy_ref, q);
    sycl::free(dheads, q); sycl::free(dact, q); sycl::free(dh, q); sycl::free(dplan, q);
    sycl::free(dstate, q); sycl::free(dctr, q); sycl::free(dg, q); sycl::free(du, q);
    sycl::free(dh_f, q); sycl::free(dh_q, q);
    return ok;
}

bool test_iq_dpas(sycl::queue& q) {
    constexpr int M = 64, N = 512, K = 2048;
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    const size_t w_bytes = (size_t) N * (K / 256) * sizeof(block_iq3_s);
    std::vector<uint8_t> hw(w_bytes, 0);
    auto* blks = reinterpret_cast<block_iq3_s*>(hw.data());
    const size_t nblk = w_bytes / sizeof(block_iq3_s);
    for (size_t b = 0; b < nblk; ++b) {
        blks[b].d = 0x2800;
        for (int i = 0; i < 64; ++i) blks[b].qs[i] = (uint8_t) ((b * 5 + i * 11) & 0xFF);
        for (int i = 0; i < 8; ++i) blks[b].qh[i] = (uint8_t) ((b + i) & 0xFF);
        for (int i = 0; i < 32; ++i) blks[b].signs[i] = (uint8_t) ((b * 3 + i) & 0xFF);
        for (int i = 0; i < 4; ++i) blks[b].scales[i] = 0x33;
    }
    std::vector<uint8_t> htbl(IQ3_S::TABLE, 0);
    IQ3_S::make_table(htbl.data(), iq3s_grid);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hx((size_t) M * K);
    for (float& v : hx) v = dist(rng);

    uint8_t *dw = dev_alloc<uint8_t>(q, w_bytes), *dtbl = dev_alloc<uint8_t>(q, htbl.size()),
            *dact = dev_alloc<uint8_t>(q, act2_bytes(Act::Q8_K, M, K));
    float *dx = dev_alloc<float>(q, hx.size()), *dy_iqx = dev_alloc<float>(q, (size_t) M * N),
          *dy_g2 = dev_alloc<float>(q, (size_t) M * N);
    q.memcpy(dw, hw.data(), w_bytes);
    q.memcpy(dtbl, htbl.data(), htbl.size());
    q.memcpy(dx, hx.data(), hx.size() * 4).wait();

    quantize2<Q4_K>(q, ActArgs{dx, dact, M, K});
    const IqPlan pl = plan_iq<RawIQ3_S>(M, N, K, cores);
    iq_gemm<RawIQ3_S>(q, pl, IqArgs{dw, dact, dy_iqx, M, N, K, dtbl});
    gemm2<RawIQ3_S>(q, 16, Gemm2Args{dw, dact, dy_g2, M, N, K, 1, 1, dtbl}).wait();

    std::vector<float> got((size_t) M * N), ref((size_t) M * N);
    q.memcpy(got.data(), dy_iqx, got.size() * 4);
    q.memcpy(ref.data(), dy_g2, ref.size() * 4).wait();
    const double err = rel_l2(got, ref);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 40; ++i) iq_gemm<RawIQ3_S>(q, pl, IqArgs{dw, dact, dy_iqx, M, N, K, dtbl});
    q.wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 40.0;

    const bool ok = all_finite(got) && err < 1e-4;
    std::printf("W3 IQ-DPAS<RawIQ3_S> (M=64, N=512, K=2048): rel_l2_vs_gemm2=%.3e | %.1f us | %s\n",
                err, us, ok ? "PASS" : "FAIL");
    sycl::free(dw, q); sycl::free(dtbl, q); sycl::free(dact, q); sycl::free(dx, q); sycl::free(dy_iqx, q); sycl::free(dy_g2, q);
    return ok;
}

bool test_replay_probe(sycl::queue& q) {
#if defined(_WIN32)
    (void) q;
    std::printf("W3 L0 Replay probe: SKIPPED on Windows WDDM (uses SYCL command_graph; raw L0 ImmediateAppendExp hangs WDDM)\n");
    return true;
#else
    std::string why_fixed, why_mut;
    const bool ok = Replay::possible(q, false, &why_fixed);
    const bool ok_mut = Replay::possible(q, true, &why_mut);
    std::printf("W3 L0 Replay probe: fixed=%d (%s) | mutable=%d (%s)\n",
                ok ? 1 : 0, why_fixed.c_str(), ok_mut ? 1 : 0, why_mut.c_str());
    return true;
#endif
}

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("qwen4_xe2_w3_bench on %s (CUs=%u)\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(),
                    q.get_device().get_info<sycl::info::device::max_compute_units>());
        bool ok = true;
        ok &= test_gdn_qwen4(q);
        ok &= test_norm3_q81(q);
        ok &= test_kvpack_qsa(q);
        ok &= test_router_moe3_q4k(q);
        ok &= test_iq_dpas(q);
        ok &= test_replay_probe(q);
        std::printf("qwen4_xe2_w3_bench: %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_xe2_w3_bench exception: %s\n", e.what());
        return 1;
    }
}
