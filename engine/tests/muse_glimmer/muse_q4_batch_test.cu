// Deterministic, model-free A/B check. Compares the exact engine MMVQ with
// the integer Tensor Core path. Timings exclude allocation, I/O and quantization.
#include "muse_q4_batch.cuh"
#include "strata/kernels/iq_kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>

#define TRY(expr)                                                                                              \
    do {                                                                                                       \
        auto err = (expr);                                                                                     \
        if (err) {                                                                                             \
            fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err));                                       \
            std::exit(2);                                                                                      \
        }                                                                                                      \
    } while (0)
int main() {
    int count = 0;
    TRY(cudaGetDeviceCount(&count));
    if (!count)
        return 77;
    bool ok = true;
    int devices = 0;
    for (int dev = 0; dev < count; ++dev) {
        TRY(cudaSetDevice(dev));
        cudaDeviceProp p{};
        TRY(cudaGetDeviceProperties(&p, dev));
        const int sm = p.major * 10 + p.minor;
        if (sm != 86 && sm != 120)
            continue;
        ++devices;
        for (auto [in, out] : std::vector<std::pair<int, int>>{
                 {256, 16}, {768, 64}, {256, 39936}, {19968, 256}, {6656, 2048}, {19968, 1024}}) {
            std::mt19937 gen(2911234 + in);
            std::vector<unsigned char> W(size_t(in / 256) * 144 * out);
            for (auto& v : W)
                v = gen() % 256;
            for (size_t i = 0; i < W.size(); i += 144) {
                __half h[2] = {__float2half(float(gen() % 1024) / 16384.f),
                               __float2half(float(gen() % 1024) / 8192.f)};
                std::memcpy(W.data() + i, h, 4);
            }
            std::vector<float> X(in * 8), original(out * 8), candidate(out * 8);
            for (auto& v : X)
                v = float(int(gen() % 511) - 255) / 256.f;
            void *w = nullptr, *xq = nullptr;
            float *x = nullptr, *y = nullptr, *z = nullptr;
            TRY(cudaMalloc(&w, W.size()));
            TRY(cudaMalloc(&xq, in / 32 * 36 * 8));
            TRY(cudaMalloc(&x, 4 * X.size()));
            TRY(cudaMalloc(&y, 4 * original.size()));
            TRY(cudaMalloc(&z, 4 * original.size()));
            TRY(cudaMemcpy(w, W.data(), W.size(), cudaMemcpyHostToDevice));
            TRY(cudaMemcpy(x, X.data(), 4 * X.size(), cudaMemcpyHostToDevice));
            strata::kernels::quantize_q8_1_rows(x, 8, in, xq, nullptr);
            auto run = [&](int mode) {
                if (mode == 0)
                    strata::kernels::iq_mmvq(12, w, xq, y, in, out, 8, nullptr);
                else if (!strata::muse_glimmer::q4_batch::tensor8(w, xq, z, in, out, sm, nullptr))
                    std::exit(3);
            };
            using strata::muse_glimmer::q4_batch::tensor8;
            if (tensor8(w, xq, z, in - 1, out, sm, nullptr) || tensor8(w, xq, z, in, out - 1, sm, nullptr) ||
                tensor8(w, xq, z, in, out, 75, nullptr) ||
                tensor8(static_cast<char*>(w) + 1, xq, z, in, out, sm, nullptr))
                return 4;
            run(0);
            run(1);
            TRY(cudaGetLastError());
            TRY(cudaMemcpy(original.data(), y, 4 * original.size(), cudaMemcpyDeviceToHost));
            TRY(cudaMemcpy(candidate.data(), z, 4 * original.size(), cudaMemcpyDeviceToHost));
            int bad = 0;
            float err = 0;
            for (size_t i = 0; i < original.size(); ++i) {
                if (!std::isfinite(original[i]) || !std::isfinite(candidate[i]) ||
                    std::memcmp(&original[i], &candidate[i], 4)) {
                    if (!bad)
                        std::fprintf(stderr, "first mismatch %zu %.9g %.9g\n", i, original[i], candidate[i]);
                    ++bad;
                    err = std::max(err, std::abs(original[i] - candidate[i]));
                }
            }
            ok &= bad == 0;
            std::printf("sm%d %dx%d mismatch %d/%zu max %.9g", sm, out, in, bad, original.size(), err);
            if (in >= 6656 || out >= 2048) {
                cudaEvent_t a, b;
                TRY(cudaEventCreate(&a));
                TRY(cudaEventCreate(&b));
                std::vector<float> samples[2];
                const int rounds = 24;
                for (int round = -2; round < 9; round++)
                    for (int j = 0; j < 2; j++) {
                        int mode = (round + j) & 1;
                        TRY(cudaEventRecord(a));
                        for (int i = 0; i < rounds; i++)
                            run(mode);
                        TRY(cudaEventRecord(b));
                        TRY(cudaEventSynchronize(b));
                        float ms;
                        TRY(cudaEventElapsedTime(&ms, a, b));
                        if (round >= 0)
                            samples[mode].push_back(1000.f * ms / rounds);
                    }
                for (auto& s : samples)
                    std::sort(s.begin(), s.end());
                std::printf(" MMVQ %.3fus IMMA %.3fus ratio %.3fx", samples[0][4], samples[1][4],
                            samples[0][4] / samples[1][4]);
                TRY(cudaEventDestroy(a));
                TRY(cudaEventDestroy(b));
            }
            std::puts("");
            std::fflush(stdout);
            TRY(cudaFree(w));
            TRY(cudaFree(xq));
            TRY(cudaFree(x));
            TRY(cudaFree(y));
            TRY(cudaFree(z));
        }
    }
    return devices ? (ok ? 0 : 1) : 77;
}
