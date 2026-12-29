// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_bench_kv.cpp - Standalone Wave-3 Qwen4 QSA KvPack (`H=16, HKV=2, D=256, n_rot=64`) parity & timing test.
#include "strata/xe2/xe2_kvpack_api.hpp"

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

}  // namespace

bool bench_test_kvpack_qsa(sycl::queue& q) {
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
