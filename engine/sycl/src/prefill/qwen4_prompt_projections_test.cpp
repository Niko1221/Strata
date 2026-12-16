// Check the two optional projection pairs, including the last partial tile.
#include "qwen4_gdn_mixer.hpp"
#include "qwen4_hc_read_panels.hpp"

#include "strata/prefill/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::prefill;
constexpr int rows = 527;
struct Buffers {
    sycl::queue& q;
    std::vector<void*> owned;
    std::mt19937 rng{260419};
    template <typename T> T* get(size_t count) {
        auto* p = sycl::aligned_alloc_shared<T>(64, count, q);
        if (!p) throw std::bad_alloc();
        owned.push_back(p);
        return p;
    }
    uint16_t* sample(size_t n) {
        auto* p = get<uint16_t>(n);
        std::uniform_real_distribution<float> value(-.125f, .125f);
        for (size_t i = 0; i < n; i++)
            p[i] = bmg_gdn_residual::bf(value(rng));
        return p;
    }
    ~Buffers() {
        for (void* p : owned)
            sycl::free(p, q);
    }
};
float expand(uint16_t bits) { return sycl::bit_cast<float>(uint32_t(bits) << 16); }
double reference(const uint16_t* x, const uint16_t* w, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += double(expand(x[i])) * expand(w[i]);
    return sum;
}

bool gates(Buffers& b) {
    constexpr int k = 2048, heads = 32;
    auto* x = b.sample(rows * k);
    auto* a = b.sample(heads * k);
    auto* beta = b.sample(heads * k);
    auto* out = b.get<float>((rows + 1) * heads * 2);
    std::fill_n(out, (rows + 1) * heads * 2, 55.f);
    if (qwen4_gdn_mixer::project_gates(b.q, x, a, beta, out, 511) ||
        qwen4_gdn_mixer::project_gates(b.q, x + 1, a, beta, out, rows) ||
        !qwen4_gdn_mixer::project_gates(b.q, x, a, beta, out, rows))
        return false;
    b.q.wait_and_throw();
    bool ok = true;
    for (int t : {0, 15, 16, rows - 2, rows - 1})
        for (int i = 0; i < heads * 2; i++) {
            double want = reference(x + t * k, (i < heads ? a : beta) + (i % heads) * k, k);
            ok &= std::abs(out[t * 2 * heads + i] - want) < 2.e-5;
        }
    for (int i = 0; i < 2 * heads; i++)
        ok &= out[rows * 2 * heads + i] == 55.f;
    std::printf("GDN alpha/beta %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

#ifndef STRATA_SYCL_NO_ONEMKL
template <int rows> bool hc(Buffers& b) {
    constexpr int k = 8192, n = 256, c = 4;
    auto* x = b.sample(rows * k);
    auto* down = b.sample(n * k);
    auto* inject = b.sample(c * k);
    constexpr int total = rows * (n + c);
    auto* temp = b.get<float>(total + 128);
    std::fill_n(temp + total, 128, 42.f);
    auto* y = b.get<uint16_t>((rows + 1) * n);
    auto* inj = b.get<float>((rows + 1) * c);
    std::fill_n(y, (rows + 1) * n, uint16_t{0xbeef});
    std::fill_n(inj, (rows + 1) * c, 55.f);
    Gemm small, gm;
    std::string error;
    if (!small.init(&b.q, 0, error) || !gm.init(&b.q, (n + c) * k, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    bool tiled = false;
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if constexpr (rows >= 2048) {
        auto* partial = reinterpret_cast<float*>(gm.scratch());
        if constexpr (rows >= 4095) {
            if (hc_read_panels::project_down(b.q, x, down, inject, temp, partial, 3072)) return false;
        }
        if constexpr (rows >= 16352) {
            // Leaving a full 32-row tile unused keeps the projection on the GEMM path.
            if (hc_read_panels::project_down(b.q, x, down, inject, temp, partial, 16352)) return false;
        }
        if (hc_read_panels::project_down(b.q, x + 1, down, inject, temp, partial, rows) ||
            !hc_read_panels::project_down(b.q, x, down, inject, temp, partial, rows))
            return false;
        b.q.wait_and_throw();
        tiled = true;
    }
#endif
    if (hc_read_panels::combined(small, x, down, inject, temp, y, inj, rows) ||
        !hc_read_panels::combined(gm, x, down, inject, temp, y, inj, rows, tiled))
        return false;
    b.q.wait_and_throw();
    double se = 0, ss = 0;
    bool ok = true;
    for (int t : {0, 15, 16, rows - 2, rows - 1}) {
        for (int i = 0; i < n; i++) {
            double z = reference(x + t * k, down + i * k, k) / c;
            double want = z / (1. + std::exp(-z));
            double err = expand(y[t * n + i]) - want;
            se += err * err;
            ss += want * want;
        }
        for (int i = 0; i < c; i++)
            ok &= std::abs(inj[t * c + i] - reference(x + t * k, inject + i * k, k)) < 2.e-5;
    }
    for (int i = 0; i < 128; ++i)
        ok &= temp[total + i] == 42.f;
    for (int i = 0; i < n; i++)
        ok &= y[rows * n + i] == 0xbeef;
    for (int i = 0; i < c; i++)
        ok &= inj[rows * c + i] == 55.f;
    const double rel = std::sqrt(se / ss);
    ok &= rel < .003;
    std::printf("HC down/inject rows=%d relative L2 %.4g %s\n", rows, rel, ok ? "PASS" : "FAIL");
    return ok;
}
#endif
#ifdef STRATA_HAS_TLA_HC_UPMIX
// Sweep the significands near one and around the normal/subnormal
// reciprocal boundary, including the largest finite denominators.
bool reciprocal(Buffers& b) {
    constexpr int values = 1 << 23, threads = 256, groups = values / threads;
    auto* errors = b.get<uint32_t>(groups);
    uint64_t total = 0;
    for (uint32_t exponent : {127u, 128u, 252u, 253u, 254u}) {
        b.q.parallel_for(sycl::nd_range<1>{values, threads}, [=](sycl::nd_item<1> it) {
            const float d = sycl::bit_cast<float>((exponent << 23) + uint32_t(it.get_global_id(0)));
            const uint32_t error = hc_read_panels::gate_reciprocal(d) != 1.f / d;
            const auto n = sycl::reduce_over_group(it.get_group(), error, sycl::plus<uint32_t>());
            if (it.get_local_id(0) == 0) errors[it.get_group(0)] = n;
        }).wait_and_throw();
        for (int i = 0; i < groups; ++i) total += errors[i];
    }
    b.q.single_task([=] {
        errors[0] = hc_read_panels::gate_reciprocal(std::numeric_limits<float>::infinity()) != 0.f;
    }).wait_and_throw();
    total += errors[0];
    std::printf("HC gate reciprocal %s\n", total == 0 ? "PASS" : "FAIL");
    return total == 0;
}

bool image_mix(Buffers& b) {
    constexpr int k = 8192, n = 256, width = 2048;
    auto* x = b.sample(rows * k);
    auto* low = b.sample(rows * n);
    auto* up = b.sample(n * k);
    auto* residual = b.get<float>(rows * k);
    auto* weight = b.get<float>(k);
    auto* scale = b.get<float>(rows * 4);
    std::transform(x, x + rows * k, residual, expand);
    std::fill_n(weight, k, 1.f);
    std::fill_n(scale, rows * 4, 1.f);
    constexpr int count = (rows + 1) * width;
    auto init = [&] {
        auto* v = b.get<uint16_t>(count);
        std::fill_n(v, count, uint16_t{0xbeef});
        return v;
    };
    auto *bf = init(), *fp = init(), *got_bf = init(), *got_fp = init();
    strata::qwen4_bmg::resident_serving = true;
    if (!gr_upmix(low, up, residual, scale, weight, nullptr, bf, fp, rows, &b.q) ||
        hc_read_panels::upmix_image(low, up, x + 1, got_bf, got_fp, rows, &b.q) ||
        !hc_read_panels::upmix_image(low, up, x, got_bf, got_fp, rows, &b.q))
        return false;
    b.q.wait_and_throw();
    bool ok = std::equal(bf, bf + count, got_bf) && std::equal(fp, fp + count, got_fp);
    for (int i = rows * width; i < count; ++i)
        ok &= got_bf[i] == 0xbeef && got_fp[i] == 0xbeef;
    std::printf("HC normalized BF16 upmix %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
#endif
} // namespace
int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (!strata::qwen4_bmg::supported(q.get_device())) return 77;
    Buffers b{q, {}};
    if (!gates(b)) return 1;
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if (!reciprocal(b) || !image_mix(b)) return 1;
#endif
#ifndef STRATA_SYCL_NO_ONEMKL
    if (!hc<rows>(b)) return 1;
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if (!hc<2547>(b) || !hc<4095>(b) || !hc<8191>(b) || !hc<12288>(b) || !hc<16383>(b)) return 1;
#endif
#endif
    return 0;
}
