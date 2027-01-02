// nc_dbg: step-by-step CPU/GPU init probe for the HIP build (prints before every step, so a crash site is visible).
#include "nc_cpu_mxfp4.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cuda_runtime.h>

using namespace strata::nemochonk;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("step1 avx2 %d isa %s\n", (int)nc_cpu_has_avx2(), active_mxfp4_cpu_isa());
    std::vector<float> src(1029, 1.5f);
    std::vector<uint16_t> dst(1029, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), src.size());
    std::printf("step2 f32->bf16 ok dst[0]=%04x\n", dst[0]);
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    std::printf("step3 deviceCount %d (err %d)\n", n, (int)e);
    for (int i = 0; i < n; ++i) {
        std::printf("step4 setDevice %d\n", i);
        cudaSetDevice(i);
        std::printf("step5 props\n");
        cudaDeviceProp p{};
        e = cudaGetDeviceProperties(&p, i);
        std::printf("  err %d name %s arch %s CUs %d integrated %d\n", (int)e, p.name, p.gcnArchName, p.multiProcessorCount, p.integrated);
        size_t f = 0, t = 0;
        std::printf("step6 hipMemGetInfo (runtime)\n");
        e = hipMemGetInfo(&f, &t);
        std::printf("  err %d vram %.2f GiB free %.2f GiB\n", (int)e, t / 1073741824.0, f / 1073741824.0);
        std::printf("step7 cudaMemGetInfo (WDDM budget helper)\n");
        e = cudaMemGetInfo(&f, &t);
        std::printf("  err %d vram %.2f GiB free %.2f GiB\n", (int)e, t / 1073741824.0, f / 1073741824.0);
        void* d = nullptr;
        std::printf("step8 hipMalloc 256 MiB\n");
        e = hipMalloc(&d, 256u << 20);
        std::printf("  err %d ptr %p\n", (int)e, d);
        if (d) hipFree(d);
    }
    return 0;
}
