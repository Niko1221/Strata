// Standalone timing and check of the dense prompt GEMM (xmx_dense_gemm.dp.cpp) on the card: ms and TFLOP/s per shape, and the max error
// against a double-precision reference on sampled outputs.  Not part of the engine build (built by hand, see the lane's scripts).
//   xmx_dense_gemm_bench [bf16|f16] [iters]
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "strata/prefill/xmx_dense_gemm.hpp"

static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t) (u >> 16); }
static float bf2f(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
static float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }

int main(int argc, char** argv) {
    const bool bf = !(argc > 1 && std::strcmp(argv[1], "f16") == 0);
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;
    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
    std::printf("device %s, %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), bf ? "bf16" : "f16");
    struct Shape { const char* what; int T, N, K; };
    const Shape shapes[] = {
        {"gdn qkv-like   ", 4096, 8192, 2560}, {"gdn z-like     ", 4096, 4096, 2560}, {"out proj       ", 4096, 2560, 4096},
        {"hc down        ", 4096, 320, 10240},  {"hc up          ", 4096, 10240, 320},  {"hc inject      ", 4096, 4, 10240},
        {"qsa q proj     ", 4096, 8192, 2560},  {"square 4096    ", 4096, 4096, 4096},  {"T=512 8192x2560 ", 512, 8192, 2560},
    };
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    int bad = 0;
    for (const Shape& s : shapes) {
        const size_t nw = (size_t) s.N * s.K, nx = (size_t) s.T * s.K, ny = (size_t) s.T * s.N;
        std::vector<uint16_t> w(nw), x(nx);
        for (auto& v : w) { const float f = U(rng) * 0.1f; v = bf ? f2bf(f) : f2h(f); }
        for (auto& v : x) { const float f = U(rng); v = bf ? f2bf(f) : f2h(f); }
        uint16_t* dw = sycl::malloc_device<uint16_t>(nw, q);
        uint16_t* dx = sycl::malloc_device<uint16_t>(nx, q);
        float* dy = sycl::malloc_device<float>(ny, q);
        q.memcpy(dw, w.data(), nw * 2); q.memcpy(dx, x.data(), nx * 2); q.memset(dy, 0, ny * 4).wait();
        using strata::prefill::xmxd::Elem;
        const Elem e = bf ? Elem::bf16 : Elem::f16;
        for (int i = 0; i < 3; ++i) strata::prefill::xmxd::gemm_tn(q, e, dw, s.K, dx, s.K, dy, s.N, s.N, s.T, s.K, 1.0f, 0.0f);
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) strata::prefill::xmxd::gemm_tn(q, e, dw, s.K, dx, s.K, dy, s.N, s.N, s.T, s.K, 1.0f, 0.0f);
        q.wait();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::vector<float> y(ny);
        q.memcpy(y.data(), dy, ny * 4).wait();
        double maxrel = 0;
        for (int k = 0; k < 64; ++k) {
            const int t = (int) (rng() % s.T), n = (int) (rng() % s.N);
            double ref = 0;
            for (int kk = 0; kk < s.K; ++kk) ref += (double) (bf ? bf2f(x[(size_t) t * s.K + kk]) : h2f(x[(size_t) t * s.K + kk])) *
                                                    (double) (bf ? bf2f(w[(size_t) n * s.K + kk]) : h2f(w[(size_t) n * s.K + kk]));
            const double got = y[(size_t) t * s.N + n];
            maxrel = std::fmax(maxrel, std::fabs(got - ref) / (std::fabs(ref) + 1e-3 * std::sqrt((double) s.K)));
        }
        if (maxrel > 2e-3) ++bad;
        const double tf = 2.0 * s.T * s.N * s.K / (ms * 1e-3) / 1e12;
        std::printf("%s T=%5d N=%5d K=%5d  %8.3f ms  %6.1f TFLOP/s  max rel err %.2e%s\n", s.what, s.T, s.N, s.K, ms, tf, maxrel,
                    maxrel > 2e-3 ? "  <-- WRONG" : "");
        sycl::free(dw, q); sycl::free(dx, q); sycl::free(dy, q);
    }
    std::printf(bad ? "RESULT: %d shapes wrong\n" : "RESULT: all ok\n", bad);
    return bad ? 1 : 0;
}
