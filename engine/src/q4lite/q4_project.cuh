#pragma once
#include <cuda_runtime.h>

namespace q4_project {
// Each token/HC stream is a separate D-vector, never a flattened HC*D dot.
static __global__ void remove_component(float* h, const float* v, int d) {
    __shared__ float sum[256];
    const int lane = threadIdx.x;
    h += size_t(blockIdx.x) * d;
    float dot = 0;
    for (int j = lane; j < d; j += 256) dot += h[j] * v[j];
    sum[lane] = dot;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) sum[lane] += sum[lane + stride];
        __syncthreads();
    }
    for (int j = lane; j < d; j += 256) h[j] -= sum[0] * v[j];
}

inline cudaError_t apply(float* h, const float* table, int layer, int first, int last,
                         int tokens, int hc, int d, cudaStream_t stream) {
    if (!table || layer < first || layer > last) return cudaSuccess;
    remove_component<<<tokens * hc, 256, 0, stream>>>(h, table + size_t(layer - first) * d, d);
    return cudaGetLastError();
}
}
