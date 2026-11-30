// RMS normalisation for the Hy4-Flash GGUF engine. Clean-room: the textbook definition, one block a row.
#include "strata/hy4flash_gguf/own.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::hy4_flash::own {
namespace {

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    rms_row_kernel(const float* x, const float* w, float* out, long long cols, float eps) {
    const long long row = blockIdx.x;
    const float* xr = x + row * cols;
    float* orow = out + row * cols;
    float acc = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += kThreads) {
        const float v = xr[c];
        acc = fmaf(v, v, acc);
    }
    // warp sum, then the warps' partials summed by the first warp
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 32);
    __shared__ float part[32];
    __shared__ float inv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = lane < kThreads / 32 ? part[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
        if (lane == 0) inv = rsqrtf(v / (float) cols + eps);
    }
    __syncthreads();
    const float s = inv;
    // each thread rewrites exactly the elements it read, so out == x is safe
    for (long long c = threadIdx.x; c < cols; c += kThreads) {
        const float v = xr[c] * s;
        orow[c] = w != nullptr ? v * w[c] : v;
    }
}

}  // namespace

void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>(rows);
    if (cols <= 256) rms_row_kernel<32><<<grid, 32, 0, s>>>(x, w, out, cols, eps);
    else if (cols <= 1024) rms_row_kernel<128><<<grid, 128, 0, s>>>(x, w, out, cols, eps);
    else if (cols <= 4096) rms_row_kernel<256><<<grid, 256, 0, s>>>(x, w, out, cols, eps);
    else rms_row_kernel<1024><<<grid, 1024, 0, s>>>(x, w, out, cols, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("rms_norm_block: ") + cudaGetErrorString(e));
}

void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    rms_norm_block(x, w, x, rows, cols, eps, stream);
}

}  // namespace strata::hy4_flash::own
