// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_bench_gdn.cpp - Standalone Wave-3 Qwen4 GDN (`gate_sigmoid=true, key_mod=true`) silicon parity & timing test.
#include "strata/xe2/xe2_gdn_api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

}  // namespace

bool bench_test_gdn_qwen4(sycl::queue& q) {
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

    GdnCursor at{};
    gdn_reset(q, s, dstate, at).wait();
    gdn_step(q, g, at, {}, 12).wait();
    std::vector<float> got_step((size_t) M_STEP * D);
    q.memcpy(got_step.data(), dout, got_step.size() * 4).wait();
    const double err_step = rel_l2(got_step, ref_step);

    gdn_rewind(at, 5);
    GdnArgs grw = g;
    grw.M = 5; grw.x = dx + 3 * C; grw.a = da + 3 * s.Hv; grw.b = db + 3 * s.Hv; grw.z = dz + 3 * D; grw.out = dout;
    gdn_step(q, grw, at, {}, 12).wait();
    std::vector<float> got_rw((size_t) 5 * D);
    q.memcpy(got_rw.data(), dout, got_rw.size() * 4).wait();
    int rw_diffs = 0;
    for (size_t i = 0; i < got_rw.size(); ++i)
        if (got_rw[i] != got_step[(size_t) 3 * D + i]) ++rw_diffs;

    gdn_reset(q, s, dstate, at).wait();
    GdnArgs gpf = g; gpf.M = M_PF;
    gdn_prefill(q, gpf, at).wait();
    std::vector<float> got_pf((size_t) M_PF * D);
    q.memcpy(got_pf.data(), dout, got_pf.size() * 4).wait();
    const double err_pf = rel_l2(got_pf, ref_pf);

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
    std::printf("W3 GDN (Qwen4 sigmoid+key_mod): step(M=8) rel_l2=%.3e | rewind diffs=%d | prefill(M=64) rel_l2=%.3e | M=1 %.1f us, M=8 %.1f us | %s\n",
                err_step, rw_diffs, err_pf, us1, us8, ok ? "PASS" : "FAIL");
    sycl::free(dx, q); sycl::free(dw, q); sycl::free(da, q); sycl::free(db, q);
    sycl::free(dgain, q); sycl::free(dbias, q); sycl::free(dz, q); sycl::free(dweight, q);
    sycl::free(dout, q); sycl::free(dstate, q); sycl::free(dwork, q);
    return ok;
}
