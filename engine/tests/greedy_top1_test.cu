// nvcc -std=c++20 -Iengine/include engine/tests/greedy_top1_test.cu -o greedy_top1_test
#include "strata/kernels/greedy_top1.cuh"
#include <algorithm>
#include <cstdio>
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
        CHECK(cudaMalloc(&x, 202048 * sizeof(float)));
        CHECK(cudaMalloc(&y, sizeof(int)));
        for (int n : {1, 7, 255, 256, 257, 4097, 202048}) {
            std::vector<float> row(n, -2.f);
            for (int mode = 0; mode < 5; ++mode) {
                if (mode == 1) row.back() = 5;
                if (mode == 2) row[n / 2] = 5;
                if (mode == 3) row.back() = std::numeric_limits<float>::quiet_NaN();
                if (mode == 4) row.front() = std::numeric_limits<float>::quiet_NaN();
                int expected = 0, got = -1;
                for (int i = 1; i < n; ++i) if (row[i] > row[expected]) expected = i;
                CHECK(cudaMemcpy(x, row.data(), n * sizeof(float), cudaMemcpyHostToDevice));
                strata::greedy::k_top1<<<1, 256>>>(x, n, y);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(&got, y, sizeof(int), cudaMemcpyDeviceToHost));
                if (got != expected) {
                    std::fprintf(stderr, "GPU %d n=%d mode=%d expected=%d got=%d\n", d,n,mode,expected,got);
                    return 1;
                }
            }
        }
        CHECK(cudaFree(x));
        CHECK(cudaFree(y));
    }
    return 0;
}
