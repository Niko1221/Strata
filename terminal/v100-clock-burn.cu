// One short full-SM burn on the given CUDA devices.
// Idle V100s sit at 135 MHz and a following load often settles at 1230 instead of 1380.
// A full burn raises them to 1380, and they stay there while the next load is running.
// Build: nvcc -arch=sm_70 -O2 -o v100-clock-burn v100-clock-burn.cu
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

__global__ void burn(float* p, int niter) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    float x = p[i];
    for (int k = 0; k < niter; ++k) x = fmaf(x, 1.0000001f, 1e-7f);
    p[i] = x;
}

static int burn_ms(int dev, int ms) {
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "device %d: %s\n", dev, cudaGetErrorString(e));
        return 1;
    }
    const int n = 256 * 1024;
    float* p = nullptr;
    e = cudaMalloc(&p, (size_t)n * sizeof(float));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "malloc %d: %s\n", dev, cudaGetErrorString(e));
        return 1;
    }
    cudaMemset(p, 0, (size_t)n * sizeof(float));
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < ms) {
        burn<<<1024, 256>>>(p, 8000);
        cudaDeviceSynchronize();
    }
    cudaFree(p);
    return 0;
}

int main(int argc, char** argv) {
    int ms = argc > 1 ? std::atoi(argv[1]) : 1500;
    if (ms < 200) ms = 200;
    if (ms > 5000) ms = 5000;
    std::vector<int> devs;
    for (int i = 2; i < argc; ++i) devs.push_back(std::atoi(argv[i]));
    if (devs.empty()) devs = {0, 3, 4};
    int rc = 0;
    std::vector<std::thread> ts;
    std::vector<int> codes(devs.size(), 0);
    for (size_t i = 0; i < devs.size(); ++i)
        ts.emplace_back([&, i] { codes[i] = burn_ms(devs[i], ms); });
    for (auto& t : ts) t.join();
    for (int c : codes) rc |= c;
    return rc;
}
