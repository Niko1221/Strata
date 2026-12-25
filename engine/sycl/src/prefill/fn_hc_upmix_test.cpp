// Check Flash-Next HC projection, including the last partial tile.
#include "fn_hc_read_panels.hpp"
#include "strata/prefill/kernels.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::prefill;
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
bool upmix(Buffers& b, int rows) {
    constexpr int n = 2560, k = 320, d = 4 * n;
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
    if (fn_hc_read_panels::upmix(b.q, low, up, r, rs, norm, y, bf, h, 255) ||
        fn_hc_read_panels::upmix(b.q, low + 1, up, r, rs, norm, y, bf, h, rows) ||
        !fn_hc_read_panels::upmix(b.q, low, up, r, rs, norm, y, bf, h, rows)) return false;
    b.q.wait_and_throw();
    bool ok = !std::memcmp(ref, y, count * sizeof(float)) && std::equal(ref_bf, ref_bf + count, bf) &&
              std::equal(ref_h, ref_h + count, h);
    for (int i = count; i < count + n; ++i)
        ok &= y[i] == 55.f && bf[i] == 0xbeef && h[i] == 0xbeef;
    std::fill_n(bf, count, uint16_t{0xffff});
    std::fill_n(h, count, uint16_t{0xffff});
    if (!fn_hc_read_panels::upmix(b.q, low, up, r, rs, norm, nullptr, bf, h, rows)) return false;
    b.q.wait_and_throw();
    ok &= std::equal(ref_bf, ref_bf + count, bf) && std::equal(ref_h, ref_h + count, h);
    for (int i = count; i < count + n; ++i)
        ok &= bf[i] == 0xbeef && h[i] == 0xbeef;
    std::printf("HC upmix vs oneMKL BF16 projection and residual mix, %d rows %s\n", rows, ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace
int main() {
    auto& q = dpct::get_in_order_queue();
    if (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage) return 77;
    for (int n : {527,2047,4095,8191}) {
        Buffers b{q,{}};
        if (!upmix(b,n)) return 1;
    }
    return 0;
}
