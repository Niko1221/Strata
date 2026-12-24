#include "ncx_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

int main() {
    constexpr int K = 2048;
    constexpr size_t SCRATCH = 2052 + 262144;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::printf("no CUDA device\n"); return 77; }
    uint32_t* scratch = nullptr;
    cudaStream_t st;
    if (cudaMalloc(&scratch, SCRATCH * 4) != cudaSuccess || cudaStreamCreate(&st) != cudaSuccess) { std::printf("FAIL scratch or stream allocation\n"); return 1; }
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    int cases = 0, bad = 0;
    for (int pos : {16384, 16385, 20479, 20480, 40001, 65536, 131071, 200003, 240000, 262136, 1048568})
        for (int T : {1, 3, 8})
            for (int kind = 0; kind < 6; ++kind) {
                const int stride = pos + T;
                std::vector<float> h((size_t)stride * T);
                for (float& x : h) {
                    const float v = nd(rng);
                    switch (kind) {
                        case 0: x = v; break;
                        case 1: x = std::round(v * 4) / 4; break;
                        case 2: x = 1.5f; break;
                        case 3: x = 1.f + v * 1e-4f; break;
                        case 4: x = rng() % 100 ? -5.f : v; break;
                        default: x = rng() % 2 ? 0.f : -0.f;
                    }
                }
                float* s = nullptr;
                int32_t *a = nullptr, *b = nullptr;
                const size_t out = (size_t)T * K * 4;
                if (cudaMalloc(&s, h.size() * 4) != cudaSuccess || cudaMalloc(&a, out) != cudaSuccess || cudaMalloc(&b, out) != cudaSuccess) {
                    std::printf("FAIL pos %d T %d kind %d: device allocation\n", pos, T, kind);
                    return 1;
                }
                cudaMemcpy(s, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(a, 0xee, out); cudaMemset(b, 0xdd, out);
                ncx::launch_topk_det_fast(s, stride, a, pos, T, K, st);
                const bool ran = ncx::launch_topk_par(s, stride, b, pos, T, K, scratch, SCRATCH, st);
                cudaStreamSynchronize(st);
                std::vector<int32_t> x((size_t)T * K), y((size_t)T * K);
                cudaMemcpy(x.data(), a, out, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), b, out, cudaMemcpyDeviceToHost);
                bool cpu = true;
                for (int t = 0; t < T; ++t) {
                    const float* q = h.data() + (size_t)t * stride;
                    auto key = [&](int i) { uint32_t u; std::memcpy(&u, q + i, 4); return (u >> 31) ? ~u : (u ^ 0x80000000u); };
                    std::vector<int32_t> id((size_t)pos + t + 1);
                    std::iota(id.begin(), id.end(), 0);
                    std::nth_element(id.begin(), id.begin() + K - 1, id.end(), [&](int i, int j) { const uint32_t p = key(i), r = key(j); return p != r ? p > r : i < j; });
                    std::sort(id.begin(), id.begin() + K);
                    cpu &= std::equal(id.begin(), id.begin() + K, y.begin() + (size_t)t * K);
                }
                ++cases;
                if (!ran || x != y || !cpu) { ++bad; std::printf("FAIL pos %d T %d kind %d: ran %d, as det_fast %d, as CPU %d\n", pos, T, kind, ran, x == y, cpu); }
                if (kind == 0 && (pos == 16384 || pos == 65536 || pos == 240000))
                    for (int par = 0; par < 2; ++par) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < 300; ++i)
                            if (par) ncx::launch_topk_par(s, stride, b, pos, T, K, scratch, SCRATCH, st);
                            else ncx::launch_topk_det_fast(s, stride, a, pos, T, K, st);
                        cudaStreamSynchronize(st);
                        std::printf("pos %6d T %d %s %7.1f us\n", pos, T, par ? "par     " : "det_fast", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 300 * 1e6);
                    }
                cudaFree(s); cudaFree(a); cudaFree(b);
            }
    struct { int pos, T, topk; size_t words; } refused[] = {{16383, 1, K, SCRATCH}, {16384, 9, K, SCRATCH}, {16384, 0, K, SCRATCH}, {16384, -1, K, SCRATCH},
                                                            {16384, 1, 0, SCRATCH}, {16384, 1, -1, SCRATCH}, {16384, 8, K, 2052 + 16392}, {1048576, 1, K, SCRATCH}};
    for (const auto& r : refused) {
        ++cases;
        if (ncx::launch_topk_par(nullptr, r.pos + r.T, nullptr, r.pos, r.T, r.topk, scratch, r.words, st)) { ++bad; std::printf("FAIL pos %d T %d topk %d words %zu: not refused\n", r.pos, r.T, r.topk, r.words); }
    }
    const cudaError_t e = cudaGetLastError();
    std::printf("%d cases, %d failed, CUDA: %s\n", cases, bad, cudaGetErrorString(e));
    return bad || e != cudaSuccess;
}
