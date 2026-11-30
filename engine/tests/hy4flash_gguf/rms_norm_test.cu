// own::rms_norm_block / rms_norm_weighted_wide against the float64 definition, in place, and row independence.
// out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1).  (exit 77: no GPU)
#include "strata/hy4flash_gguf/own.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace own = strata::hy4_flash::own;

namespace {
int g_checks = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        ++g_checks;                                                                                               \
        if (!(cond)) { ++g_fail; if (g_fail <= 30) { std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } \
    } while (0)

void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); } }

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n ? n : 1)); }
    ~Dev() { cudaFree(p); }
    float* f() const { return static_cast<float*>(p); }
};

std::mt19937 rng(5);

std::vector<float> make(size_t n, float scale) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng) * scale;
    return v;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int cases = 0;
    for (int cols : {32, 33, 64, 100, 127, 192, 255, 256, 257, 512, 1000, 1536, 2048, 2049, 3072, 4097, 8192, 12288, 16384})
        for (int rows : {1, 5, 9}) {
            for (float scale : {1.0f, 1e-3f, 300.0f}) {
                const float eps = 1e-5f;
                auto x = make((size_t) rows * cols, scale);
                auto w = make(cols, 1.0f);
                Dev dx(x.size() * 4), dw(w.size() * 4), dout(x.size() * 4);
                ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
                ck(cudaMemcpy(dw.p, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
                for (int weighted = 0; weighted < 2; ++weighted) {
                    own::rms_norm_block(dx.f(), weighted ? dw.f() : nullptr, dout.f(), rows, cols, eps, s);
                    ck(cudaStreamSynchronize(s));
                    std::vector<float> out(x.size());
                    ck(cudaMemcpy(out.data(), dout.p, out.size() * 4, cudaMemcpyDeviceToHost));
                    int bad = 0;
                    for (int r = 0; r < rows; ++r) {
                        double ss = 0;
                        for (int c = 0; c < cols; ++c) ss += (double) x[(size_t) r * cols + c] * x[(size_t) r * cols + c];
                        const double inv = 1.0 / std::sqrt(ss / cols + (double) eps);
                        for (int c = 0; c < cols; ++c) {
                            const double t = (double) x[(size_t) r * cols + c] * inv * (weighted ? (double) w[c] : 1.0);
                            const double mag = std::fabs((double) x[(size_t) r * cols + c] * inv * (weighted ? (double) w[c] : 1.0));
                            bad += !(std::fabs(out[(size_t) r * cols + c] - t) <= 1e-5 * mag + 1e-30);
                        }
                    }
                    CHECK(bad == 0, "cols %d rows %d scale %g weighted %d: %d values off", cols, rows, scale, weighted, bad);
                    // row independence: each row alone has the same bits
                    for (int r = 0; r < rows; ++r) {
                        Dev one(cols * 4);
                        own::rms_norm_block(dx.f() + (size_t) r * cols, weighted ? dw.f() : nullptr, one.f(), 1, cols, eps, s);
                        ck(cudaStreamSynchronize(s));
                        std::vector<float> o1(cols);
                        ck(cudaMemcpy(o1.data(), one.p, cols * 4, cudaMemcpyDeviceToHost));
                        CHECK(std::memcmp(o1.data(), &out[(size_t) r * cols], cols * 4) == 0, "row %d alone differs (cols %d rows %d)", r, cols, rows);
                    }
                    ++cases;
                }
                // in place, weighted: same bits as out of place
                own::rms_norm_block(dx.f(), dw.f(), dout.f(), rows, cols, eps, s);
                own::rms_norm_weighted_wide(dx.f(), dw.f(), rows, cols, eps, s);
                ck(cudaStreamSynchronize(s));
                std::vector<float> a(x.size()), b(x.size());
                ck(cudaMemcpy(a.data(), dout.p, a.size() * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(b.data(), dx.p, b.size() * 4, cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "in place differs (cols %d rows %d)", cols, rows);
            }
        }
    ck(cudaStreamDestroy(s));
    std::printf("rms_norm_test: %d cases, %d checks, %d failures\n", cases, g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
