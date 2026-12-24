// Check Qwen4 prompt projections, including the last partial tile.
#include "qwen4_gdn_mixer.hpp"
#include "qwen4_hc_read_panels.hpp"
#include "strata/prefill/kernels.hpp"

#include <cmath>
#include <cstring>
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

template<bool Packed = false>
bool routed_write(Buffers& b, bool low) {
    constexpr int count = 259, n = 2048, hc = 4;
    constexpr int elements = count * n, pitch = hc * n + 16;
    const auto fill = [&](int size) {
        auto* f = b.get<float>(size);
        std::uniform_real_distribution<float> value(-1.f, 1.f);
        for (int i = 0; i < size; ++i) f[i] = value(b.rng);
        return f;
    };
    auto *dm = fill(8 * elements), *shared = fill(elements), *gate = fill(count);
    auto *weights = fill(8 * count), *w = fill(hc * n), *inj = fill(count * hc);
    auto *a = fill(elements * hc), *z = b.get<float>(elements * hc), *bo = b.get<float>(elements);
    std::copy_n(a, elements * hc, z);
    auto *ids = b.get<int32_t>(count * 8);
    for (int i = 0; i < count * 8; ++i) ids[i] = count * 8 - 1 - i;
    auto *sa = b.get<float>(count * hc), *sz = b.get<float>(count * hc);
    const auto image = [&] {
        auto* ptr = b.get<uint16_t>(count * pitch);
        std::fill_n(ptr, count * pitch, uint16_t{0xbeef});
        return ptr;
    };
    auto *ha = image(), *hz = image(), *la = low ? image() : nullptr, *lz = low ? image() : nullptr;
    float* rows = dm;
    if constexpr (Packed) {
        auto* half = b.get<sycl::half>(elements * 8);
        for (int j = 0; j < elements * 8; ++j) {
            half[j] = sycl::half(dm[j]);
            dm[j] = float(half[j]);
        }
        rows = reinterpret_cast<float*>(half);
    }
    moe_combine(dm, ids, weights, shared, gate, bo, count, &b.q);
    if constexpr (Packed) {
        float* result = b.get<float>(elements);
        bmg_gdn_residual::combine_half(b.q, {rows, ids, weights, shared, gate}, result, count);
        b.q.wait_and_throw();
        if (std::memcmp(result, bo, elements * sizeof(float))) return false;
    }
    gr_write_norm_rs(a, bo, inj, hc, w, 1.e-6f, sa, ha, count, &b.q, la, pitch);
    bmg_gdn_residual::write_norm<true, Packed>(b.q, z, nullptr, inj, hc, w, 1.e-6f, sz, hz, lz, count, pitch,
                                        {rows, ids, weights, shared, gate});
    b.q.wait_and_throw();
    const bool ok = !std::memcmp(a, z, elements * hc * sizeof(float)) &&
        !std::memcmp(sa, sz, count * hc * sizeof(float)) &&
        std::equal(ha, ha + count * pitch, hz) && (!low || std::equal(la, la + count * pitch, lz));
    std::printf("Q4S MoE combine and write-norm, packed=%d low=%d %s\n", int(Packed), int(low), ok ? "PASS" : "FAIL");
    return ok;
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
#ifdef STRATA_HAS_TLA_HC_UPMIX
// Test every finite FP32 denominator >= 1 and the overflow case.
bool reciprocal(Buffers& b) {
    constexpr int values = 1 << 23, threads = 256, groups = values / threads;
    auto* errors = b.get<uint32_t>(groups);
    uint64_t total = 0;
    for (uint32_t exponent = 127; exponent < 255; ++exponent) {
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
    std::printf("HC gate reciprocal over all float denominators from one to infinity %s\n", total == 0 ? "PASS" : "FAIL");
    return total == 0;
}
#endif

bool upmix(Buffers& b, int rows) {
    constexpr int n = 2048, k = 256, d = 4 * n;
    const int count = rows * n;
    Gemm gm;
    std::string error;
    if (!gm.init(&b.q, 0, error)) return false;
    auto* low = b.sample(rows * k);
    auto* up = b.sample(d * k);
    std::uniform_real_distribution<float> draw(-1.f, 1.f);
    auto samples = [&](int size) {
        auto* a = b.get<float>(size);
        std::generate_n(a, size, [&] { return draw(b.rng); });
        return a;
    };
    auto* r = samples(rows * d);
    auto* rs = samples(rows * 4);
    auto* norm = samples(d);
    auto* gates = b.get<float>(rows * d);
    auto* ref = b.get<float>(count);
    auto* ref_bf = b.get<uint16_t>(count);
    auto* ref_h = b.get<uint16_t>(count);
    auto* y = b.get<float>(count + n);
    auto* bf = b.get<uint16_t>(count + n);
    auto* h = b.get<uint16_t>(count + n);
    std::fill_n(y + count, n, 55.f);
    std::fill_n(bf + count, n, uint16_t{0xbeef});
    std::fill_n(h + count, n, uint16_t{0xbeef});
    gm.bf16(low, up, gates, rows, d, k);
    gr_mix_r(r, rs, norm, gates, ref, ref_bf, rows, &b.q, ref_h);
    if (hc_read_panels::upmix(b.q, low, up, r, rs, norm, y, bf, h, 255) ||
        hc_read_panels::upmix(b.q, low + 1, up, r, rs, norm, y, bf, h, rows) ||
        !hc_read_panels::upmix(b.q, low, up, r, rs, norm, y, bf, h, rows)) return false;
    b.q.wait_and_throw();
    bool ok = !std::memcmp(ref, y, count * sizeof(float)) && std::equal(ref_bf, ref_bf + count, bf) &&
              std::equal(ref_h, ref_h + count, h);
    for (int i = count; i < count + n; ++i)
        ok &= y[i] == 55.f && bf[i] == 0xbeef && h[i] == 0xbeef;
    std::printf("HC upmix vs BF16 projection and residual mix, %d rows %s\n", rows, ok ? "PASS" : "FAIL");
    // Compute an independent reference with the BF16 input expanded to FP32
    // and unit scales. Keep the original, unrelated residual on the test path.
    auto* normalized = b.sample(rows * d);
    auto* expanded = b.get<float>(rows * d);
    auto* unit = b.get<float>(std::max(d, rows * 4));
    std::fill_n(unit, std::max(d, rows * 4), 1.f);
    for (int i = 0; i < rows * d; ++i) expanded[i] = expand(normalized[i]);
    gr_mix_r(expanded, unit, unit, gates, ref, ref_bf, rows, &b.q, ref_h);
    if (!hc_read_panels::upmix(b.q, low, up, r, rs, norm, y, bf, h, rows, normalized)) return false;
    b.q.wait_and_throw();
    ok &= !std::memcmp(ref, y, count * sizeof(float)) && std::equal(ref_bf, ref_bf + count, bf) &&
          std::equal(ref_h, ref_h + count, h);
    for (int i = count; i < count + n; ++i)
        ok &= y[i] == 55.f && bf[i] == 0xbeef && h[i] == 0xbeef;
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if (rows >= 512 && !b.q.get_device().has(sycl::aspect::ext_oneapi_is_integrated_gpu)) {
        std::fill_n(y, count, 55.f);
        std::fill_n(bf, count, uint16_t{0xbeef});
        std::fill_n(h, count, uint16_t{0xbeef});
        strata::qwen4_bmg::resident_serving.store(true);
        const bool ran =
            !hc_read_panels::upmix_image(low + 1, up, normalized, y, bf, h, rows, &b.q) &&
            !hc_read_panels::upmix_image(low, up + 1, normalized, y, bf, h, rows, &b.q) &&
            !hc_read_panels::upmix_image(low, up, normalized + 1, y, bf, h, rows, &b.q) &&
            !hc_read_panels::upmix_image(low, up, normalized, y + 1, bf, h, rows, &b.q) &&
            !hc_read_panels::upmix_image(low, up, normalized, y, bf, h, 511, &b.q) &&
            hc_read_panels::upmix_image(low, up, normalized, y, bf, h, rows, &b.q);
        strata::qwen4_bmg::resident_serving.store(false);
        if (!ran) return false;
        b.q.wait_and_throw();
        ok &= !std::memcmp(ref, y, count * sizeof(float)) && std::equal(ref_bf, ref_bf + count, bf) &&
              std::equal(ref_h, ref_h + count, h);
        for (int i = count; i < count + n; ++i)
            ok &= y[i] == 55.f && bf[i] == 0xbeef && h[i] == 0xbeef;
        std::printf("HC TLA normalized FP32/BF16/FP16, %d rows %s\n", rows, ok ? "PASS" : "FAIL");
    }
#endif
    std::printf("HC normalized BF16 reuse, %d rows %s\n", rows, ok ? "PASS" : "FAIL");
    return ok;
}

bool hc(Buffers& b, int rows) {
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
    const bool direct = rows == 2048 || rows == 2688 || rows == 4095 || rows == 4096;
    if (hc_read_panels::project_down(b.q, x, down, inject, temp,
            reinterpret_cast<float*>(gm.scratch()), rows) != direct ||
        hc_read_panels::project_down(b.q, x + 1, down, inject, temp,
            reinterpret_cast<float*>(gm.scratch()), rows))
        return false;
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
    std::printf("HC down/inject %d rows relative L2 %.4g %s\n", rows, rel, ok ? "PASS" : "FAIL");
    return ok;
}
#endif
} // namespace
int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (!qwen4_gdn_mixer::supports(q.get_device())) return 77;
    Buffers b{q, {}};
    if (!gates(b) || !routed_write(b, false) || !routed_write(b, true) ||
        !routed_write<true>(b, false) || !routed_write<true>(b, true)) return 1;
#ifndef STRATA_SYCL_NO_ONEMKL
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if (!reciprocal(b)) return 1;
#endif
    for (int n : {256, 257, 527, 1024, 2048, 4095, 4096}) {
        Buffers test{q, {}};
        if (!upmix(test, n)) return 1;
    }
    for (int n : {527, 2048, 2688, 4095, 4096}) {
        Buffers test{q, {}};
        if (!hc(test, n)) return 1;
    }
#endif
    return 0;
}
