// Standalone CUDA check. The generated blocks and activations stay on the GPU.
#include "../../src/muse_glimmer/muse_compact.cuh"
#include <cstdio>

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (0)

namespace {
constexpr unsigned rows = 6656, words = 36;
__global__ void fixture(unsigned* src, float* g, float* u) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * 80 * words; i += gridDim.x * blockDim.x) {
        const unsigned e = i / (rows * 20 * words);
        const unsigned b = i / words % 20;
        src[i] = e >= 2 && b == 19 ? 0 : (i % words == 0 ? 0x40003c00u : i);
        if (i < 20480) {
            g[i] = 1.0f;
            u[i] = float(i + 1);
        }
    }
}
__global__ void validate(const unsigned* dst, const float* fg, unsigned* invalid) {
    const unsigned row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < 78 * words; i += blockDim.x) {
        const unsigned b = i / words;
        const unsigned e = b < 20 ? 0 : b < 40 ? 1 : b < 59 ? 2 : 3;
        const unsigned orig = ((e * rows + row) * 20 + b - (e == 3 ? 59 : 20 * e)) * words + i % words;
        const unsigned expected = i % words == 0 ? 0x38003400u : orig;
        if (dst[row * 78 * words + i] != expected) atomicExch(invalid, 1u);
    }
    const unsigned i = row * blockDim.x + threadIdx.x;
    if (i < 19968) {
        const float expected = (1.0f / (1.0f + expf(-1.0f))) * float(i + 1 + (i >= 15104 ? 256 : 0));
        if (fabsf(fg[i] - expected) > 0.002f) atomicExch(invalid, 1u);
    }
}
}  // namespace

int main() {
    using namespace strata::muse_glimmer;
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (!count) return 1;
    for (int dev = 0; dev < count; ++dev) {
        CHECK(cudaSetDevice(dev));
        unsigned *src, *dst, *bad;
        float *g, *u, *fg;
        CHECK(cudaMalloc(&src, rows * 80 * words * sizeof(unsigned)));
        CHECK(cudaMalloc(&dst, rows * 78 * words * sizeof(unsigned)));
        CHECK(cudaMalloc(&bad, sizeof(unsigned)));
        CHECK(cudaMalloc(&g, 20480 * sizeof(float)));
        CHECK(cudaMalloc(&u, 20480 * sizeof(float)));
        CHECK(cudaMalloc(&fg, 19968 * sizeof(float)));
        CHECK(cudaMemset(bad, 0, sizeof(unsigned)));
        fixture<<<rows, 256>>>(src, g, u);
        k_pack_down<<<rows, 256>>>(src, dst, bad);
        k_compact_swiglu<<<78, 256>>>(g, u, fg);
        validate<<<rows, 256>>>(dst, fg, bad);
        CHECK(cudaGetLastError());
        unsigned error = 0;
        CHECK(cudaMemcpy(&error, bad, sizeof(error), cudaMemcpyDeviceToHost));
        if (error) return 2;
        CHECK(cudaMemset(src + (2 * rows * 20 + 19) * words, 1, sizeof(unsigned)));
        k_pack_down<<<rows, 256>>>(src, dst, bad);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(&error, bad, sizeof(error), cudaMemcpyDeviceToHost));
        if (!error) return 3;
        std::printf("GPU %d: 6656 rows, 78 Q4_K blocks, 19968 activations and invalid padding passed\n", dev);
        CHECK(cudaFree(src)); CHECK(cudaFree(dst)); CHECK(cudaFree(bad));
        CHECK(cudaFree(g)); CHECK(cudaFree(u)); CHECK(cudaFree(fg));
    }
}
