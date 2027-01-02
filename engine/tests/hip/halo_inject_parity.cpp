// Qwen4 HC inject. Exercise the check and fast calls on identical inputs, then
// change values without changing the shape. Runs without any model or service.
#include <hip/hip_runtime.h>
#include "strata/prefill/gemm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::prefill::Gemm;
#define CHECK(call) do { const auto e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(2); } } while (0)

namespace {
constexpr int k = 8192, n = 4;
uint32_t seed = 0x37591a42;
uint16_t draw(int range) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    const int exponent = 127 - range + int((seed >> 8) % (2 * range + 1));
    return uint16_t(((seed & 1) << 15) | (exponent << 7) | ((seed >> 1) & 127));
}
float widen(uint16_t value) {
    const uint32_t bits = uint32_t(value) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
// Independent CPU check of the split order, sampled at the ends and in the middle.
float reference(const uint16_t* x, const uint16_t* w) {
    float a[3] = {};
    for (int i = 0; i < k; ++i) {
        float& acc = a[(i / 16) % 3];
        acc = std::fma(widen(x[i]), widen(w[i]), acc);
    }
    return (a[0] + a[1]) + a[2];
}
int run(hipStream_t stream) {
    Gemm g;
    std::string error;
    if (!g.init(stream, 0, error)) { std::fprintf(stderr, "%s\n", error.c_str()); return 2; }
    uint16_t *x, *w;
    float *y, *alt, *lib;
    CHECK(hipMalloc(&x, 4096 * (k + 64) * sizeof(*x)));
    CHECK(hipMalloc(&w, n * k * sizeof(*w)));
    CHECK(hipMalloc(&y, (4096 + 1) * n * sizeof(*y)));
    CHECK(hipMalloc(&alt, 4096 * n * sizeof(*alt)));
    CHECK(hipMalloc(&lib, 4096 * n * sizeof(*lib)));
    auto skips = [&](int t, int ld, const uint16_t* input, float* other) {
        return g.halo_inject(input, ld, w, y, other, t, error) == Gemm::Inject::skip;
    };
    if (!skips(0, k, x, alt) || !skips(4097, k, x, alt) || !skips(32, k + 8, x, alt) ||
        !skips(32, k, x + 1, alt) || !skips(32, k, x, y) || !skips(32, k, x, nullptr) ||
        g.halo_inject(x, k, w + 1, y, alt, 32, error) != Gemm::Inject::skip) return 1;
    g.set_f16_io(true);
    if (!skips(32, k, x, alt)) return 1;
    g.set_f16_io(false);
    // The first eligible call needs a host comparison, which cannot run inside a graph.
    hipGraph_t graph = nullptr;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    const bool declined = skips(32, k, x, alt);
    CHECK(hipStreamEndCapture(stream, &graph));
    if (graph) CHECK(hipGraphDestroy(graph));
    if (!declined) return 1;
    int trials = 0, values = 0, sampled = 0;
    for (int ld : {k, k + 64}) {
        std::vector<uint16_t> hx(4096 * ld), hw(n * k);
        for (int t : {1, 7, 16, 31, 32, 33, 63, 64, 65, 127, 128, 130, 255, 512, 1024, 2048, 4089, 4095, 4096}) {
            for (int pattern : {0, 1, 2}) {
                const int scale = pattern == 1 ? 40 : 5;
                std::generate_n(hx.begin(), t * ld, [&] { return draw(scale); });
                std::generate(hw.begin(), hw.end(), [&] { return draw(scale); });
                if (pattern == 2) {
                    // Large cancelling pairs interleaved with small terms. Make
                    // the final partial round essential to every output.
                    for (int i = 0; i < n * k; i += 2) hw[i + 1] = hw[i];
                    for (int r = 0; r < t; ++r)
                        for (int i = 0; i < k - 32; i += 2) hx[r * ld + i + 1] = hx[r * ld + i] ^ 0x8000;
                }
                CHECK(hipMemcpyAsync(x, hx.data(), t * ld * sizeof(*x), hipMemcpyHostToDevice, stream));
                CHECK(hipMemcpyAsync(w, hw.data(), n * k * sizeof(*w), hipMemcpyHostToDevice, stream));
                CHECK(hipMemsetAsync(y, 0, (t + 1) * n * sizeof(*y), stream));
                g.bf16(x, w, lib, t, n, k, n, 0.0f, ld);
                if (g.halo_inject(x, ld, w, y, alt, t, error) != Gemm::Inject::ready) {
                    std::fprintf(stderr, "HC inject refused T=%d ld=%d %s\n", t, ld, error.c_str());
                    return 1;
                }
                std::vector<float> out((t + 1) * n), expected(t * n);
                CHECK(hipMemcpyAsync(out.data(), y, out.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                CHECK(hipMemcpyAsync(expected.data(), lib, expected.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                CHECK(hipStreamSynchronize(stream));
                if (std::memcmp(out.data(), expected.data(), expected.size() * sizeof(float)) ||
                    std::any_of(out.begin() + t * n, out.end(), [](float v) { return v != 0; })) {
                    std::fprintf(stderr, "mismatch T=%d ld=%d pattern=%d\n", t, ld, pattern);
                    return 1;
                }
                for (int r : {0, t / 2, t - 1})
                    for (int c = 0; c < n; ++c) {
                        const float cpu = reference(hx.data() + r * ld, hw.data() + c * k);
                        if (!std::isfinite(cpu) || std::memcmp(&cpu, &out[n * r + c], sizeof(float))) {
                            std::fprintf(stderr, "CPU mismatch T=%d ld=%d pattern=%d row=%d col=%d\n", t, ld, pattern, r, c);
                            return 1;
                        }
                        ++sampled;
                    }
                ++trials;
                values += t * n;
            }
        }
    }
    CHECK(hipFree(x)); CHECK(hipFree(w)); CHECK(hipFree(y)); CHECK(hipFree(alt)); CHECK(hipFree(lib));
    std::printf("PASS %d trials, %d FP32 outputs bitwise equal, %d CPU samples\n", trials, values, sampled);
    return 0;
}
}  // namespace

int main() {
    if (!Gemm::halo_inject_mode()) {
        std::puts("SKIP: requires STRATA_HALO_Q4=1, eligible gfx1151, matching rocBLAS and injection mode 1 or 2");
        return 77;
    }
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const int result = run(stream);
    CHECK(hipStreamDestroy(stream));
    return result;
}
