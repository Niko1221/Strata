#include "strata/kernels/greedy_top1.cuh"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#define CHECK(x) do { auto rc = (x); if (rc != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(rc)); return 1; } } while (0)

int main() {
    constexpr int n = 202048;
    int devices;
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) return 1;
    for (int d = 0; d < devices; ++d) {
        CHECK(cudaSetDevice(d));
        cudaDeviceProp p{};
        CHECK(cudaGetDeviceProperties(&p, d));
        const int sm = p.major * 10 + p.minor;
        float* data;
        int* scratch;
        CHECK(cudaMalloc(&data, n * sizeof(float)));
        CHECK(cudaMalloc(&scratch, 256 * sizeof(int)));
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        std::mt19937 gen(53);
        std::vector<float> h(n);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        for (int test = 0; test < 64; ++test) {
            for (auto& v : h) v = float(gen() % 32768);
            if (test == 0) h[0] = nan;
            if (test == 1) h[1] = nan;
            if (test == 2) std::fill(h.begin(), h.end(), -inf);
            if (test == 3) h[n-1] = inf;
            if (test == 4) h[65536] = h[511] = inf;
            if (test == 5) std::fill(h.begin(), h.end(), 0.f);
            int expected = 0;
            for (int i = 1; i < n; ++i) if (h[i] > h[expected]) expected = i;
            CHECK(cudaMemcpy(data, h.data(), n*sizeof(float), cudaMemcpyHostToDevice));
            for (int blocks : {1, 64, 128, 256}) {
                strata::greedy::launch_top1(data, n, scratch, blocks);
                int got;
                CHECK(cudaMemcpy(&got, scratch, sizeof(int), cudaMemcpyDeviceToHost));
                if (got != expected) { fprintf(stderr,"mismatch %d %d %d\n", test, expected, got); return 2; }
            }
        }
        for (int blocks : {1, 64, 128, 256}) {
            std::vector<float> us;
            for (int r=0; r<8; ++r) {
                CHECK(cudaEventRecord(start));
                for (int i=0; i<200; ++i) strata::greedy::launch_top1(data,n,scratch,blocks);
                CHECK(cudaEventRecord(stop));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,stop));
                if (r) us.push_back(1000*ms/200);
            }
            std::sort(us.begin(),us.end());
            printf("%s sm%d blocks=%d median_us=%.4f selected=%d\n", p.name, sm, blocks, us[3], strata_greedy_blocks(sm,n,6656));
        }
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        CHECK(cudaFree(scratch));
        CHECK(cudaFree(data));
    }
}
