// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_bench.cpp - Standalone Wave-3 Intel Arc Pro B70 parity & speed verifier on exact Qwen4-35B-A3B shapes.
#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_iqx_api.hpp"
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

bool bench_test_gdn_qwen4(sycl::queue& q);
bool bench_test_kvpack_qsa(sycl::queue& q);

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

struct BenchBlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BenchBlockQ4K) == 144);

struct BenchBlockIQ3S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(BenchBlockIQ3S) == 110);

bool test_router_moe3_q4k_m(sycl::queue& q, int M) {
    constexpr int D = 2048, H = 512, E = 256, top = 8;
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    const size_t gu_bytes = (size_t) H * (D / 256) * sizeof(BenchBlockQ4K);
    const size_t d_bytes = (size_t) D * (H / 256) * sizeof(BenchBlockQ4K);

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint8_t> hgu(gu_bytes, 0), hdn(d_bytes, 0);
    auto fill_q4k = [&](std::vector<uint8_t>& buf) {
        auto* blks = reinterpret_cast<BenchBlockQ4K*>(buf.data());
        const size_t nblk = buf.size() / sizeof(BenchBlockQ4K);
        for (size_t b = 0; b < nblk; ++b) {
            blks[b].d = 0x2800;
            blks[b].dmin = 0x2000;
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

    quantize2<Q4_K>(q, ActArgs{dx, dact, M, D});
    RouterArgs r{};
    r.logits = dlogits; r.heads = dheads; r.plan = dplan; r.state = dctr;
    r.M = M; r.E = E; r.D = D; r.top = top; r.score = Score::Softmax; r.norm = 1; r.scale = 1.0f;
    router<Given>(q, r);
    moe3<RawQ4_K, RawQ4_K>(q, router_tokens(M), M, dlayer, dplan).wait();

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

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 30; ++i) {
        quantize2<Q4_K>(q, ActArgs{dx, dact, M, D});
        router<Given>(q, r);
        moe3<RawQ4_K, RawQ4_K>(q, router_tokens(M), M, dlayer, dplan);
    }
    q.wait();
    const double us8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 30.0;

    const bool ok = gave_up == 0 && all_finite(got) && err < 2e-2;
    std::printf("W3 Router+Moe3<RawQ4_K> (D=2048, H=512, E=256, K=8, M=%d): rel_l2=%.3e | gave_up=%u | %.1f us/layer | %s\n",
                M, err, gave_up, us8, ok ? "PASS" : "FAIL");
    sycl::free(dgu, q); sycl::free(dup, q); sycl::free(ddn, q); sycl::free(dexperts, q);
    sycl::free(dx, q); sycl::free(dlogits, q); sycl::free(dy, q); sycl::free(dy_ref, q);
    sycl::free(dheads, q); sycl::free(dact, q); sycl::free(dh, q); sycl::free(dplan, q);
    sycl::free(dstate, q); sycl::free(dctr, q); sycl::free(dg, q); sycl::free(du, q);
    sycl::free(dh_f, q); sycl::free(dh_q, q);
    return ok;
}

bool test_router_moe3_q4k(sycl::queue& q) {
    return test_router_moe3_q4k_m(q, 1) && test_router_moe3_q4k_m(q, 8);
}

bool test_iq_dpas(sycl::queue& q) {
    constexpr int M = 64, N = 512, K = 2048;
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    const size_t w_bytes = (size_t) N * (K / 256) * sizeof(BenchBlockIQ3S);
    std::vector<uint8_t> hw(w_bytes, 0);
    auto* blks = reinterpret_cast<BenchBlockIQ3S*>(hw.data());
    const size_t nblk = w_bytes / sizeof(BenchBlockIQ3S);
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

    const bool ok_raw = all_finite(got) && err < 1e-4;
    // Also exercise the exact zero-env Qwen4 prefill Gemm::native adapter (qwen4_xe2_w3_try_iq_gemm_f16)
    std::vector<uint16_t> hx_f16(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) {
        const sycl::half h(hx[i]);
        std::memcpy(&hx_f16[i], &h, 2);
    }
    uint16_t* dx_f16 = dev_alloc<uint16_t>(q, hx_f16.size());
    float* dy_api = dev_alloc<float>(q, (size_t) M * N);
    q.memcpy(dx_f16, hx_f16.data(), hx_f16.size() * 2).wait();
    const bool api_dispatched = strata::kernels::qwen4_xe2_w3_try_iq_gemm_f16(
        21 /*IQ3_S*/, dw, dx_f16, dy_api, M, N, K, &q);
    q.wait();
    std::vector<float> got_api((size_t) M * N);
    q.memcpy(got_api.data(), dy_api, got_api.size() * 4).wait();
    const double err_api = api_dispatched ? rel_l2(got_api, ref) : 1.0;
    const bool ok = ok_raw && (!strata::kernels::qwen4_xe2_w3_iq_dpas_enabled(&q) || (api_dispatched && all_finite(got_api) && err_api < 5e-3));
    std::printf("W3 IQ-DPAS<RawIQ3_S> (M=64, N=512, K=2048): rel_l2_vs_gemm2=%.3e | api_f16=%d rel_l2=%.3e | %.1f us | %s\n",
                err, api_dispatched ? 1 : 0, err_api, us, ok ? "PASS" : "FAIL");
    sycl::free(dx_f16, q); sycl::free(dy_api, q);
    sycl::free(dw, q); sycl::free(dtbl, q); sycl::free(dact, q); sycl::free(dx, q); sycl::free(dy_iqx, q); sycl::free(dy_g2, q);
    return ok;
}

bool test_gemm2_jobs(sycl::queue& q) {
    const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
    constexpr int K = 2048, N0 = 512, N1 = 512;
    auto run_pair = [&](auto tag, const char* name, int M, const std::vector<uint8_t>& w0,
                        const std::vector<uint8_t>& w1, const std::vector<uint8_t>& htbl) -> bool {
        using F = decltype(tag);
        std::mt19937 rng(701 + M);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> hx((size_t) M * K);
        for (float& v : hx) v = dist(rng);
        uint8_t *dw0 = dev_alloc<uint8_t>(q, w0.size() + 64), *dw1 = dev_alloc<uint8_t>(q, w1.size() + 64);
        uint8_t* dtbl = htbl.empty() ? nullptr : dev_alloc<uint8_t>(q, htbl.size());
        uint8_t* dact = dev_alloc<uint8_t>(q, act2_bytes(F::A, M, K));
        float *dx = dev_alloc<float>(q, hx.size()),
              *dy0_j = dev_alloc<float>(q, (size_t) M * N0), *dy1_j = dev_alloc<float>(q, (size_t) M * N1),
              *dy0_r = dev_alloc<float>(q, (size_t) M * N0), *dy1_r = dev_alloc<float>(q, (size_t) M * N1);
        q.memcpy(dw0, w0.data(), w0.size());
        q.memcpy(dw1, w1.data(), w1.size());
        if (dtbl) q.memcpy(dtbl, htbl.data(), htbl.size());
        q.memcpy(dx, hx.data(), hx.size() * 4).wait();

        if constexpr (F::A == Act::Q8_0) quantize2<Q4_0>(q, ActArgs{dx, dact, M, K});
        else quantize2<Q4_K>(q, ActArgs{dx, dact, M, K});

        std::vector<Gemm2Job> hj = {
            Gemm2Job{dw0, dact, dy0_j, M, N0, K, 1, 1, {}},
            Gemm2Job{dw1, dact, dy1_j, M, N1, K, 1, 1, {}},
        };
        const JobPlan2 plan = plan_jobs2(hj.data(), 2, cores);
        const int groups = gemm2_place(hj.data(), 2, plan.tokens, nullptr);
        std::vector<Gemm2Place> hp((size_t) groups);
        gemm2_place(hj.data(), 2, plan.tokens, hp.data());
        Gemm2Job* dj = dev_alloc<Gemm2Job>(q, 2);
        Gemm2Place* dp = dev_alloc<Gemm2Place>(q, (size_t) groups);
        q.memcpy(dj, hj.data(), 2 * sizeof(Gemm2Job));
        q.memcpy(dp, hp.data(), (size_t) groups * sizeof(Gemm2Place)).wait();

        const Gemm2Jobs desc{dj, dp, dtbl};
        gemm2_jobs<F>(q, plan, desc, groups);
        gemm2<F>(q, plan.tokens, Gemm2Args{dw0, dact, dy0_r, M, N0, K, 1, 1, dtbl});
        gemm2<F>(q, plan.tokens, Gemm2Args{dw1, dact, dy1_r, M, N1, K, 1, 1, dtbl}).wait();

        std::vector<float> g0((size_t) M * N0), g1((size_t) M * N1), r0((size_t) M * N0), r1((size_t) M * N1);
        q.memcpy(g0.data(), dy0_j, g0.size() * 4); q.memcpy(g1.data(), dy1_j, g1.size() * 4);
        q.memcpy(r0.data(), dy0_r, r0.size() * 4); q.memcpy(r1.data(), dy1_r, r1.size() * 4).wait();
        const double err = std::max(rel_l2(g0, r0), rel_l2(g1, r1));

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 60; ++i) gemm2_jobs<F>(q, plan, desc, groups);
        q.wait();
        const double us_j = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 60.0;

        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 60; ++i) {
            gemm2<F>(q, plan.tokens, Gemm2Args{dw0, dact, dy0_r, M, N0, K, 1, 1, dtbl});
            gemm2<F>(q, plan.tokens, Gemm2Args{dw1, dact, dy1_r, M, N1, K, 1, 1, dtbl});
        }
        q.wait();
        const double us_r = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 60.0;

        const bool ok = all_finite(g0) && all_finite(g1) && err < 1e-4;
        std::printf("W3 Gemm2Jobs<%-10s> [512,512]x2048 M=%2d: rel_l2=%.3e | 2xGemm2=%.1f us -> Jobs=%.1f us (%.2fx) | %s\n",
                    name, M, err, us_r, us_j, us_r / std::max(us_j, 1e-6), ok ? "PASS" : "FAIL");
        sycl::free(dw0, q); sycl::free(dw1, q); if (dtbl) sycl::free(dtbl, q);
        sycl::free(dact, q); sycl::free(dx, q); sycl::free(dy0_j, q); sycl::free(dy1_j, q);
        sycl::free(dy0_r, q); sycl::free(dy1_r, q); sycl::free(dj, q); sycl::free(dp, q);
        return ok;
    };

    bool ok = true;
    // RawQ8_0 (34 B / 32)
    {
        const size_t bytes = (size_t) N0 * (K / 32) * 34;
        std::vector<uint8_t> w0(bytes, 0), w1(bytes, 0);
        for (size_t b = 0; b < bytes / 34; ++b) {
            const uint16_t d = 0x2800;
            std::memcpy(&w0[b * 34], &d, 2); std::memcpy(&w1[b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) {
                w0[b * 34 + 2 + i] = (uint8_t) (int8_t) (((b * 7 + i * 5) % 91) - 45);
                w1[b * 34 + 2 + i] = (uint8_t) (int8_t) (((b * 11 + i * 3) % 91) - 45);
            }
        }
        ok &= run_pair(RawQ8_0{}, "RawQ8_0", 1, w0, w1, {});
        ok &= run_pair(RawQ8_0{}, "RawQ8_0", 8, w0, w1, {});
    }
    // RawQ4_K (144 B / 256)
    {
        const size_t bytes = (size_t) N0 * (K / 256) * sizeof(BenchBlockQ4K);
        std::vector<uint8_t> w0(bytes, 0), w1(bytes, 0);
        auto fill = [&](std::vector<uint8_t>& buf, uint32_t seed) {
            auto* blks = reinterpret_cast<BenchBlockQ4K*>(buf.data());
            for (size_t b = 0; b < bytes / sizeof(BenchBlockQ4K); ++b) {
                blks[b].d = 0x2800; blks[b].dmin = 0x2000;
                for (int i = 0; i < 12; ++i) blks[b].scales[i] = (uint8_t) ((b + i + seed) & 0x3F);
                for (int i = 0; i < 128; ++i) blks[b].qs[i] = (uint8_t) ((b * 7 + i * 13 + seed) & 0xFF);
            }
        };
        fill(w0, 1); fill(w1, 17);
        ok &= run_pair(RawQ4_K{}, "RawQ4_K", 1, w0, w1, {});
        ok &= run_pair(RawQ4_K{}, "RawQ4_K", 8, w0, w1, {});
    }
    // RawIQ3_S (110 B / 256)
    {
        const size_t bytes = (size_t) N0 * (K / 256) * sizeof(BenchBlockIQ3S);
        std::vector<uint8_t> w0(bytes, 0), w1(bytes, 0), htbl(IQ3_S::TABLE, 0);
        IQ3_S::make_table(htbl.data(), iq3s_grid);
        auto fill = [&](std::vector<uint8_t>& buf, uint32_t seed) {
            auto* blks = reinterpret_cast<BenchBlockIQ3S*>(buf.data());
            for (size_t b = 0; b < bytes / sizeof(BenchBlockIQ3S); ++b) {
                blks[b].d = 0x2800;
                for (int i = 0; i < 64; ++i) blks[b].qs[i] = (uint8_t) ((b * 5 + i * 11 + seed) & 0xFF);
                for (int i = 0; i < 8; ++i) blks[b].qh[i] = (uint8_t) ((b + i + seed) & 0xFF);
                for (int i = 0; i < 32; ++i) blks[b].signs[i] = (uint8_t) ((b * 3 + i + seed) & 0xFF);
                for (int i = 0; i < 4; ++i) blks[b].scales[i] = 0x33;
            }
        };
        fill(w0, 3); fill(w1, 29);
        ok &= run_pair(RawIQ3_S{}, "RawIQ3_S", 1, w0, w1, htbl);
        ok &= run_pair(RawIQ3_S{}, "RawIQ3_S", 8, w0, w1, htbl);
    }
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
        strata::kernels::qwen4_xe2_w3_print_startup_features(&q);
        bool ok = true;
        ok &= bench_test_gdn_qwen4(q);
        ok &= test_norm3_q81(q);
        ok &= bench_test_kvpack_qsa(q);
        ok &= test_router_moe3_q4k(q);
        ok &= test_iq_dpas(q);
        ok &= test_gemm2_jobs(q);
        ok &= test_replay_probe(q);
        strata::kernels::qwen4_xe2_w3_release();
        std::printf("qwen4_xe2_w3_bench: %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_xe2_w3_bench exception: %s\n", e.what());
        return 1;
    }
}
