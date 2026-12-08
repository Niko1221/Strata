// tests/cuda/prefill_86q_parity.cpp - gr_upmix's grouped block order (STRATA_UC_SWZ, sm_86, q4_lite) against the default order, bit for bit.
// Exit 77 (skip) where the build or the card does not have it.
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace P = strata::prefill;
constexpr auto G = strata::core::kCompiledGeometry;
constexpr int64_t N = G.n_embd, D = N * G.hc;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
template <class T> struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t n_) : n(n_) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc"); ck(cudaMemset(p, 0x5a, n * sizeof(T)), "fill"); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { cudaFree(p); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "put"); }
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "get"); return v; }
};
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
template <class F> std::vector<float> floats(size_t n, F f) { std::vector<float> v(n); for (auto& x : v) x = f(); return v; }
}  // namespace

int main() {
    if (!P::gr_upmix_swz(1)) {
        std::printf("prefill_86q_parity: needs an sm_86 card, the q4_lite build and sm_86 code in this binary, skipped\n");
        return 77;
    }
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(86);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> un(0.0f, 1.0f);
    int bad = 0;
    const int64_t LR = G.hc_lr;
    auto bf = [&](float f) { union { float f; uint32_t u; } x{f}; return (uint16_t) (x.u >> 16); };
    for (const int64_t T : {1, 127, 129, 1000, 4096}) {
        Buf<uint16_t> lo((size_t) (T * LR)), wu((size_t) (D * LR));
        Buf<float> R((size_t) (T * D)), rs((size_t) (T * G.hc)), w((size_t) D);
        std::vector<uint16_t> l(lo.n), u(wu.n);
        for (auto& x : l) x = bf(0.5f * nd(rng));
        for (auto& x : u) x = bf(0.12f * nd(rng));
        lo.put(l); wu.put(u);
        R.put(floats(R.n, [&] { return 3.0f * nd(rng); }));
        rs.put(floats(rs.n, [&] { return 0.2f + 0.3f * un(rng); }));
        w.put(floats(w.n, [&] { return 1.0f + 0.1f * nd(rng); }));
        std::vector<float> m[2];
        std::vector<uint16_t> b[2], f[2];
        for (int on = 0; on < 2; ++on) {
            Buf<float> mb((size_t) (T * N));
            Buf<uint16_t> bb((size_t) (T * N)), fb((size_t) (T * N));
            P::gr_upmix_swz(on);
            if (!P::gr_upmix(lo.p, wu.p, R.p, rs.p, w.p, mb.p, bb.p, fb.p, T, st)) { std::printf("FAIL gr_upmix declined\n"); return 1; }
            ck(cudaStreamSynchronize(st), "upmix");
            m[on] = mb.get(); b[on] = bb.get(); f[on] = fb.get();
        }
        const bool ok = same(m[0], m[1]) && same(b[0], b[1]) && same(f[0], f[1]);
        std::printf("%s gated mix, grouped order T=%lld\n", ok ? "ok  " : "FAIL", (long long) T);
        bad += !ok;
    }
    std::printf("prefill_86q_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
