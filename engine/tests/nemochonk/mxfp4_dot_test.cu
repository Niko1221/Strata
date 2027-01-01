// No pack needed. From the repository root:
// nvcc -O3 -std=c++17 -arch=sm_121a -Iengine/include engine/tests/nemochonk/mxfp4_dot_test.cu -o mxfp4_dot_test
// nvcc -O3 -std=c++17 -arch=sm_121 -Iengine/include engine/tests/nemochonk/mxfp4_dot_test.cu -o mxfp4_dot_generic_test
#include "../../src/nemochonk/ncx/ncx_codec.cuh"
#include <cstdio>

namespace {
__global__ void compare_dots(int* mismatches) {
    // Every byte value in every pair position, with distinct neighbours and activations.
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned bits = threadIdx.x * 0x01010101u ^ (blockIdx.x * 0x9e3779b9u);
    const ncx::SbRaw w{0.125f, bits, 0, 0};
    float x[8];
    float ref = 0.f;
    for (int j = 0; j < 8; ++j) {
        x[j] = float(int((i + 47 * j) * 0xf675183u)) * 0x1.34p-27f;
        ref = fmaf(ncx::kE2M1[(bits >> (4 * j)) & 15], x[j], ref);
    }
    const float dot = ncx::sb_dot_x(ncx::DC_MX, w, x);
    if (__float_as_uint(dot) != __float_as_uint(ref * w.eff)) atomicAdd(mismatches, 1);
}
}  // namespace

int main() {
    int *device = nullptr, mismatches = 0;
    cudaError_t err = cudaMalloc(&device, sizeof(int));
    if (err == cudaSuccess) err = cudaMemset(device, 0, sizeof(int));
    if (err == cudaSuccess) {
        compare_dots<<<4096, 256>>>(device);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaMemcpy(&mismatches, device, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(device);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        return 2;
    }
    std::printf("MXFP4: %d / 1048576 dot products differ\n", mismatches);
    return mismatches != 0;
}
