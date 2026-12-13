// Strata's own RMS norm for the Hy4-Flash GGUF engine, written from the contract in own.hpp alone:
//   out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1).
// One block a row. The sum of squares is a fixed-shape reduction: thread t adds elements t, t+T, t+2T, ... with fma in
// that order (T a function of `cols` only), the warp partials are added by an xor butterfly and the warp sums in warp
// order, so a row's bits depend on neither `rows` nor the launch. `out` may be `x`: every element is read by the thread
// that later writes it, after the reduction.
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "strata/hy4flash_gguf/own.hpp"

namespace strata::hy4_flash::own {
namespace {

int threads_for(std::int64_t cols) { return cols <= 256 ? 64 : cols <= 2048 ? 256 : 512; }

__global__ void rms_norm_k(const float* x, const float* w, float* out, long long cols, float eps) {
    __shared__ float warp_sum[32];
    const long long r = blockIdx.x;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float acc = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = xr[c];
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, (float) cols);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __fmul_rn(xr[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        orow[c] = v;
    }
}

}  // namespace

void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream) {
    if (stream == nullptr) throw std::invalid_argument("rms_norm_block: a non-null stream is required");
    if (rows < 0 || cols < 1) throw std::invalid_argument("rms_norm_block: bad shape");
    if (rows == 0) return;
    rms_norm_k<<<(unsigned) rows, threads_for(cols), 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, cols, eps);
}

void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    rms_norm_block(x, w, x, rows, cols, eps, stream);
}

}  // namespace strata::hy4_flash::own
