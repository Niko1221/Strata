// Check the two optional projection pairs, including the last partial tile.
#include "qwen4_gdn_mixer.hpp"
#include "qwen4_hc_read_panels.hpp"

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
bool hc(Buffers& b) {
    constexpr int k = 8192, n = 256, c = 4;
    auto* x = b.sample(rows * k);
    auto* down = b.sample(n * k);
    auto* inject = b.sample(c * k);
    auto* temp = b.get<float>(rows * (n + c));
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
    if (hc_read_panels::combined(small, x, down, inject, temp, y, inj, rows) ||
        !hc_read_panels::combined(gm, x, down, inject, temp, y, inj, rows))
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
    for (int i = 0; i < n; i++)
        ok &= y[rows * n + i] == 0xbeef;
    for (int i = 0; i < c; i++)
        ok &= inj[rows * c + i] == 55.f;
    const double rel = std::sqrt(se / ss);
    ok &= rel < .003;
    std::printf("HC down/inject relative L2 %.4g %s\n", rel, ok ? "PASS" : "FAIL");
    return ok;
}
#endif
} // namespace
int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (!qwen4_gdn_mixer::supports(q.get_device())) return 77;
    Buffers b{q, {}};
    if (!gates(b)) return 1;
#ifndef STRATA_SYCL_NO_ONEMKL
    if (!hc(b)) return 1;
#endif
    return 0;
}
