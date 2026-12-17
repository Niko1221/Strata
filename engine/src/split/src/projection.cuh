#pragma once
#include "projection.hpp"
#include "kernels.hpp"
#include <cuda_runtime.h>
namespace fnx {
// One block per token and HC stream, on each rank's reduced replica.
static __global__ void project_stream(float* r, const float* v, float scale) {
    __shared__ float sums[256];
    const int x = threadIdx.x;
    r += size_t(blockIdx.x) * N;
    float dot = 0;
    for (int i = x; i < N; i += 256) dot += r[i] * v[i];
    sums[x] = dot;
    __syncthreads();
    for (int n = 128; n; n /= 2) {
        if (x < n) sums[x] += sums[x + n];
        __syncthreads();
    }
    for (int i = x; i < N; i += 256) r[i] -= scale * sums[0] * v[i];
}
static inline void project_ffn(int l, int count, float* r, float* bo, const float* inj, const float* table, cudaStream_t s) {
    if (!projection().selected(l)) return;
    hc_write(r, bo, inj, count, s);
    // HC reads and draft taps still accept a pending term. Consume it once.
    if (cudaMemsetAsync(bo, 0, size_t(count) * N * sizeof(float), s) != cudaSuccess)
        throw std::runtime_error("projection: clearing pending FFN failed");
    project_stream<<<count * HC, 256, 0, s>>>(r, table + size_t(l) * N, projection().scale);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("projection launch failed");
}
} // namespace fnx
