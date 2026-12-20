// nvcc -std=c++20 -Iengine/include engine/tests/greedy_top1_test.cu -o greedy_top1_test
#include "strata/kernels/greedy_top1.cuh"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <limits>
#include <vector>

#define CHECK(call) do { if ((call) != cudaSuccess) { std::fprintf(stderr, "CUDA failure at %d\n", __LINE__); return 1; } } while (0)
int main() {
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (!count) return 77;
    for (int d = 0; d < count; ++d) {
        CHECK(cudaSetDevice(d));
        float* x = nullptr;
        int* y = nullptr;
        cudaStream_t stream;
        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop, d));
        const int sm = prop.major * 10 + prop.minor;
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        float* score = nullptr;
        CHECK(cudaMalloc(&x, 262144 * sizeof(float)));
        CHECK(cudaMalloc(&score, sizeof(float)));
        CHECK(cudaMalloc(&y, 257 * sizeof(int)));
        for (int n : {1, 7, 255, 256, 257, 4097, 65535, 65536, 65537, 151936, 202048, 248320, 262144}) {
            std::vector<float> row(n, -2.f);
            for (int mode = 0; mode < 9; ++mode) {
                if (mode == 1) row.back() = 5;
                if (mode == 2) row[n / 2] = 5;
                if (mode == 3) row.back() = std::numeric_limits<float>::quiet_NaN();
                if (mode == 4) row.front() = std::numeric_limits<float>::quiet_NaN();
                if (mode == 5) std::fill(row.begin(), row.end(), -std::numeric_limits<float>::infinity());
                if (mode == 6) row[n-1] = std::numeric_limits<float>::infinity();
                if (mode == 7) row.back() = row[n/3] = 42.f;
                if (mode == 8) { row.front() = -0.f; if (n > 1) row.back() = 0.f; }
                int expected = 0, got = -1;
                for (int i = 1; i < n; ++i) if (row[i] > row[expected]) expected = i;
                const int blocks = strata_greedy_blocks(sm, n, 256);
                const int guard = 0x13579;
                int after = 0;
                float value = 0.f;
                CHECK(cudaMemcpyAsync(x, row.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
                CHECK(cudaMemcpyAsync(y + blocks, &guard, sizeof(int), cudaMemcpyHostToDevice, stream));
                strata::greedy::launch_top1(x, n, y, blocks, stream, score);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpyAsync(&got, y, sizeof(int), cudaMemcpyDeviceToHost, stream));
                CHECK(cudaMemcpyAsync(&after, y + blocks, sizeof(int), cudaMemcpyDeviceToHost, stream));
                CHECK(cudaMemcpyAsync(&value, score, sizeof(float), cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
                const float want = row[expected];
                if (got != expected || after != guard ||
                    (std::isnan(want) ? !std::isnan(value) : value != want || std::signbit(value) != std::signbit(want))) {
                    std::fprintf(stderr, "GPU %d n=%d mode=%d expected=%d got=%d\n", d,n,mode,expected,got);
                    return 1;
                }
            }
        }
        std::printf("sm%d 117 stream, score and scratch checks passed\n", sm);
        CHECK(cudaStreamDestroy(stream));
        CHECK(cudaFree(score));
        CHECK(cudaFree(x));
        CHECK(cudaFree(y));
    }
    return 0;
}
