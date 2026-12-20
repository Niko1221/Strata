#pragma once
#include <cuda_runtime.h>
#include "greedy_plan.h"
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

// Stage one saves only indices. The second pass reads the winning scores
// from the original vector before overwriting scratch[0].
template<bool Final>
static __global__ void top1_pass(const float* scores, int count, int* scratch, float* score) {
    const int t = threadIdx.x;
    int id = 0;
    float high = scores[0];
    for (int j = blockIdx.x * 256 + t; j < count; j += gridDim.x * 256) {
        const int i = Final ? scratch[j] : j;
        const float v = scores[i];
        if (v > high || (v == high && i < id)) { high = v; id = i; }
    }
    __shared__ int ids[8];
    __shared__ float values[8];
    for (int pass = 0; pass < 2; ++pass) {
        for (int offset = 16; offset; offset >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, high, offset);
            const int i = __shfl_xor_sync(0xffffffffu, id, offset);
            if (v > high || (v == high && i < id)) { high = v; id = i; }
        }
        if (pass == 0) {
            if ((t & 31) == 0) { ids[t / 32] = id; values[t / 32] = high; }
            __syncthreads();
            if (t >= 32) return;
            high = values[t & 7];
            id = ids[t & 7];
        }
    }
    if (t == 0) {
        scratch[blockIdx.x] = id;
        if (Final && score) *score = high;
    }
}

// scratch contains at least blocks int32s. Keep both passes on the caller's stream.
static inline void launch_top1(const float* scores, int n, int* scratch, int blocks,
                               cudaStream_t stream = nullptr, float* score = nullptr) {
    if (blocks == 1) {
        k_top1<<<1, 256, 0, stream>>>(scores, n, scratch, score);
    } else {
        top1_pass<false><<<blocks, 256, 0, stream>>>(scores, n, scratch, nullptr);
        top1_pass<true><<<1, 256, 0, stream>>>(scores, blocks, scratch, score);
    }
}
}
