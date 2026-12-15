#include <cuda_fp16.h>
#include "strata/kernels/qsa.hpp"

namespace strata::prefill {
namespace {
template<typename Out, typename In>
__global__ void copy_rows(Out* dst, int ds, const In* src, int ss, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) dst[blockIdx.y * ds + i] = static_cast<Out>(src[blockIdx.y * ss + i]);
}

__global__ void identity_rows(int32_t* ids, int cap, const int32_t* steps) {
    const int width = steps[blockIdx.x * kernels::kStepCount + kernels::kStepWidth];
    for (int i = threadIdx.x; i < width; i += blockDim.x) ids[blockIdx.x * cap + i] = i;
}
}  // namespace

cudaError_t split_copy_rows(void* dst, int ds, const void* src, int ss, int width, int rows,
                            bool pack_half, bool unpack_half, cudaStream_t stream) {
    const dim3 grid((width + 255) / 256, rows);
    if (pack_half)
        copy_rows<<<grid, 256, 0, stream>>>((__half*)dst, ds, (const float*)src, ss, width);
    else if (unpack_half)
        copy_rows<<<grid, 256, 0, stream>>>((float*)dst, ds, (const __half*)src, ss, width);
    else
        copy_rows<<<grid, 256, 0, stream>>>((float*)dst, ds, (const float*)src, ss, width);
    return cudaGetLastError();
}

cudaError_t split_identity(int32_t* ids, int cap, const int32_t* steps, int rows, cudaStream_t stream) {
    identity_rows<<<rows, 256, 0, stream>>>(ids, cap, steps);
    return cudaGetLastError();
}
}  // namespace strata::prefill
