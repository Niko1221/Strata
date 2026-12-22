// Minimal pinned-memory PCIe bandwidth probe: H2D, D2H, D2D.  Build:
//   nvcc -O2 -o /tmp/pcie_bw pcie_bw_test.cu
// Usage: /tmp/pcie_bw [MiB]
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const std::size_t mib = argc > 1 ? (std::size_t) std::atoi(argv[1]) : 256;
    const std::size_t bytes = mib << 20;
    void *h = nullptr, *d0 = nullptr, *d1 = nullptr;
    CK(cudaSetDevice(0));
    CK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
    CK(cudaMalloc(&d0, bytes));
    CK(cudaMalloc(&d1, bytes));
    CK(cudaMemset(d0, 1, bytes));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int reps = 5;
    float best[3] = {1e9f, 1e9f, 1e9f};
    for (int r = 0; r < reps; ++r) {
        // warm-up each direction so power management does not skew the first rep
        CK(cudaMemcpy(d0, h, bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(h, d0, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(d1, d0, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaEventRecord(a));
        CK(cudaMemcpy(d0, h, bytes, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&best[0], a, b));
        CK(cudaEventRecord(a));
        CK(cudaMemcpy(h, d0, bytes, cudaMemcpyDeviceToHost));
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&best[1], a, b));
        CK(cudaEventRecord(a));
        CK(cudaMemcpy(d1, d0, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&best[2], a, b));
    }
    std::printf("%zu MiB  H2D %.1f GB/s   D2H %.1f GB/s   D2D %.1f GB/s\n",
                mib, bytes / best[0] / 1e6, bytes / best[1] / 1e6, bytes / best[2] / 1e6);
    int link_gen = 0, link_w = 0;
    CK(cudaDeviceGetAttribute(&link_gen, cudaDevAttrComputeCapabilityMajor, 0)); (void) link_gen;
    return 0;
}
