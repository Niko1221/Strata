#pragma once
#include <cuda_runtime.h>
namespace strata::greedy {
// Match the host strict-greater scan, including ties and a NaN at index zero.
// Launch one block of 256 threads, with a distinct output slot.
static __global__ void k_top1(const float* scores, int n, int* result, float* score = nullptr) {
    __shared__ int ids[256];
    __shared__ float values[256];
    const int t = threadIdx.x;
    int best = 0;
    float high = scores[0];
    for (int i = t; i < n; i += 256) {
        const float v = scores[i];
        if (v > high) { high = v; best = i; }
    }
    ids[t] = best;
    values[t] = high;
    for (int stride = 256 / 2; stride; stride >>= 1) {
        __syncthreads();
        if (t < stride) {
            const int b = t + stride;
            if (values[b] > values[t] || (values[b] == values[t] && ids[b] < ids[t])) {
                values[t] = values[b];
                ids[t] = ids[b];
            }
        }
    }
    if (!t) { *result = ids[0]; if (score) *score = values[0]; }
}
}
