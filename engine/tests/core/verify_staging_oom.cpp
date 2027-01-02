// Linux CUDA fault injection for tools/validate_verify_staging.py only.
// Build with c++ -std=c++17 -shared -fPIC -I/usr/local/cuda/include verify_staging_oom.cpp -ldl -o staging.so
// Start a dedicated dynamically linked engine with LD_PRELOAD=/absolute/path/staging.so
// and STRATA_TEST_STAGING_ARM pointing to an absent file in a private directory.
// The validator creates the file only while requests are running.
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

extern "C" cudaError_t cudaMalloc(void** ptr, size_t bytes) {
    static const auto allocate = reinterpret_cast<decltype(&cudaMalloc)>(dlsym(RTLD_NEXT, "cudaMalloc"));
    const char* marker = std::getenv("STRATA_TEST_STAGING_ARM");
    // Exact Qwen4 UD-Q5_K_XL staging request (39.375 MiB).
    if (bytes == 41287680 && marker && access(marker, F_OK) == 0) {
        std::fprintf(stderr, "verify staging test: denied %zu bytes\n", bytes);
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return allocate(ptr, bytes);
}
