// ncx_df2_kernels.cu - small HIP/CUDA capture-safe adapters for NCX DFlash2.
#include "ncx_df2_kernels.hpp"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ncx::df2 {
namespace {

__device__ __forceinline__ float df2_bf16_to_f32(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}

__global__ void gather_raw_rows_kernel(const uint8_t* __restrict__ table,
                                       const int32_t* __restrict__ ids, int rows, size_t row_bytes,
                                       uint8_t* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t base = (size_t)ids[row] * row_bytes;
    const size_t out_base = (size_t)row * row_bytes;
    for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x)
        out[out_base + i] = table[base + i];
}

__global__ void mask_rows_kernel(const uint16_t* __restrict__ mask, const int32_t* __restrict__ ids,
                                 int mask_token, int rows, int cols, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= rows || ids[row] != mask_token) return;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[(size_t)row * cols + c] = df2_bf16_to_f32(mask[c]);
}

__global__ void bf16_to_f32_strided_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst,
    int rows, int cols, int64_t dst_stride) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        dst[(int64_t)row * dst_stride + c] = df2_bf16_to_f32(src[(size_t)row * cols + c]);
}

__global__ void copy_i32_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void bf16_round_f32_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
    x[i] = __uint_as_float((uint32_t)b << 16);
}

}  // namespace

void launch_gather_raw_rows(const uint8_t* table, const int32_t* ids, int rows, size_t row_bytes,
                            uint8_t* out, cudaStream_t stream) {
    gather_raw_rows_kernel<<<rows, 256, 0, stream>>>(table, ids, rows, row_bytes, out);
}

void launch_mask_rows(const uint16_t* mask, const int32_t* ids, int mask_token, int rows, int cols,
                      float* out, cudaStream_t stream) {
    mask_rows_kernel<<<rows, 256, 0, stream>>>(mask, ids, mask_token, rows, cols, out);
}

void launch_bf16_to_f32_strided(const uint16_t* src, float* dst, int rows, int cols,
                                int64_t dst_stride, cudaStream_t stream) {
    bf16_to_f32_strided_kernel<<<rows, 256, 0, stream>>>(src, dst, rows, cols, dst_stride);
}

void launch_bf16_round_f32_inplace(float* x, int64_t n, cudaStream_t stream) {
    int64_t blocks = (n + 255) / 256;
    if (blocks < 1) blocks = 1;
    bf16_round_f32_kernel<<<(unsigned)blocks, 256, 0, stream>>>(x, n);
}

void copy_i32_from_mapped_ncx(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t stream) {
    int64_t blocks = (n + 127) / 128;
    if (blocks < 1) blocks = 1;
    copy_i32_mapped_kernel<<<(unsigned)blocks, 128, 0, stream>>>(dst, src, n);
}

}  // namespace ncx::df2
