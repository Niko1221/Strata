// nc_lbench: kernel launch latency on this HIP runtime/driver (Windows WDDM vs Linux KFD differ a lot):
//   - back-to-back empty kernels on one stream (async, then synchronize)
//   - the same 100 kernels as one graph replay
//   - a small memory-bound kernel (reads 64 MiB) to show the GPU-side floor
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>

__global__ void k_empty(int* p) { if (threadIdx.x == 9999) p[0] = 1; }
__global__ void k_read(const uint4* __restrict__ a, int n, unsigned* out) {
    unsigned s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint4 v = a[i];
        s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345678u) out[0] = s;
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    int* d = nullptr;
    cudaMalloc(&d, 64);
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    for (int i = 0; i < 200; ++i) k_empty<<<80, 128, 0, st>>>(d);
    cudaStreamSynchronize(st);
    const int N = 5000;
    double t0 = now_us();
    for (int i = 0; i < N; ++i) k_empty<<<80, 128, 0, st>>>(d);
    double t1 = now_us();
    cudaStreamSynchronize(st);
    double t2 = now_us();
    std::printf("empty kernels: %d launches: issue %.2f us/launch, total (with sync) %.2f us/kernel\n", N, (t1 - t0) / N, (t2 - t0) / N);

    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < 100; ++i) k_empty<<<80, 128, 0, st>>>(d);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiateWithFlags(&ge, g, 0);
    for (int i = 0; i < 5; ++i) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    t0 = now_us();
    for (int i = 0; i < 50; ++i) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    t1 = now_us();
    std::printf("graph of 100 empty kernels: %.2f us/kernel (replayed 50x)\n", (t1 - t0) / (50.0 * 100.0));

    const size_t bytes = 64ull << 20;
    uint4* a = nullptr;
    unsigned* o = nullptr;
    cudaMalloc(&a, bytes);
    cudaMalloc(&o, 16);
    cudaMemset(a, 1, bytes);
    const int n = (int)(bytes / 16);
    for (int i = 0; i < 5; ++i) k_read<<<512, 256, 0, st>>>(a, n, o);
    cudaStreamSynchronize(st);
    t0 = now_us();
    for (int i = 0; i < 50; ++i) k_read<<<512, 256, 0, st>>>(a, n, o);
    cudaStreamSynchronize(st);
    t1 = now_us();
    std::printf("read 64 MiB kernel: %.1f us = %.0f GB/s\n", (t1 - t0) / 50.0, (double)bytes / ((t1 - t0) / 50.0 * 1e-6) / 1e9);
    return 0;
}
