#pragma once
#include <cuda_fp16.h>

namespace strata::kernels::kv_ext_detail {

// Native RoPE and its gate use fast math. Keep the intervening Hadamard
// steps in precise FP32, including subnormals, as in fwht256_cuda.
static __device__ __forceinline__ float butterfly(float a, float b, bool subtract) {
    float value;
    if (subtract) asm("sub.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(a), "f"(b));
    else asm("add.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(a), "f"(b));
    return value;
}

static __device__ __forceinline__ void rotate(const float* row, float (&v)[8]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(v[i]) : "f"(row[32 * i + lane]), "f"(0.0625f));
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
            v[i] = lane & bit ? butterfly(other, v[i], true) : butterfly(v[i], other, false);
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
#pragma unroll
        for (int i = 0; i < 8; i += 2 * step) {
#pragma unroll
            for (int j = 0; j < step; ++j) {
                const float a = v[i + j], b = v[i + j + step];
                v[i + j] = butterfly(a, b, false);
                v[i + j + step] = butterfly(a, b, true);
            }
        }
    }
}

// A producer CTA owns one complete query. Only the first warp consumes
// the normalized, position-encoded shared row.
static __device__ __forceinline__ void finish_query(const float* row, float* out) {
    __syncthreads();
    if (threadIdx.x < 32) {
        float v[8];
        rotate(row, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[32 * i + threadIdx.x] = v[i];
    }
}

template<class Output>
static __global__ void rotate_gate(const float* attn, const float* q_full, Output* out,
                                    int64_t rows, int heads, int64_t stride) {
    const int64_t row = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    float v[8];
    rotate(attn + row * 256, v);
    const int64_t base = row / heads * stride + (row % heads) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + (threadIdx.x & 31);
        const float gate = q_full[row * 512 + 256 + d];
        const float value = v[i] * (1.0f / (1.0f + expf(-gate)));
        if constexpr (sizeof(Output) == 2) out[base + d] = __half_as_ushort(__float2half_rn(value));
        else out[base + d] = value;
    }
}

} // namespace strata::kernels::kv_ext_detail
