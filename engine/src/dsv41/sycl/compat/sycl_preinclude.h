#pragma once
// engine/src/dsv41/sycl/compat/sycl_preinclude.h
// Force-included ONLY when compiling ds4_model.cu as C++ for Intel SYCL strata-dsv41.
// Allows ds4_model.cu and ds4_pcie.cuh to compile verbatim with ZERO edits outside engine/src/dsv41/sycl/.

// Include standard library headers BEFORE defining any compatibility macros so STL stays untouched.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_runtime.h>
#include <cublas_v2.h>
#ifndef STRATA_DS4_SYCL
#define STRATA_DS4_SYCL 1
#endif

// CUDA qualifier macros for parsing ds4_model.cu's pred_proj_k and ds4_pcie.cuh's stream_fetch_kernel
#define __shared__ static
#define __launch_bounds__(...)

namespace strata::ds4::sycl_compat {
struct Dim3Stub {
    unsigned int x = 0, y = 0, z = 0;
};
inline Dim3Stub blockIdx{0, 0, 0};
inline Dim3Stub threadIdx{0, 0, 0};
inline Dim3Stub blockDim{1, 1, 1};
inline Dim3Stub gridDim{1, 1, 1};

inline void __syncthreads() noexcept {}
inline void __threadfence() noexcept {}
inline void __threadfence_system() noexcept {}
inline unsigned int atomicAdd(unsigned int* p, unsigned int v) noexcept {
    const unsigned int old = *p;
    *p = old + v;
    return old;
}
inline float rsqrtf(float x) noexcept { return 1.0f / std::sqrt(x); }
}  // namespace strata::ds4::sycl_compat

using strata::ds4::sycl_compat::blockIdx;
using strata::ds4::sycl_compat::threadIdx;
using strata::ds4::sycl_compat::blockDim;
using strata::ds4::sycl_compat::gridDim;
using strata::ds4::sycl_compat::__syncthreads;
using strata::ds4::sycl_compat::__threadfence;
using strata::ds4::sycl_compat::__threadfence_system;
using strata::ds4::sycl_compat::atomicAdd;
#if !defined(__GLIBC__) || (__GLIBC__ < 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ < 41)
using strata::ds4::sycl_compat::rsqrtf;
#endif

// Neutralize the single PTX inline assembly statement in ds4_pcie.cuh::pull_clock()
// (function-like volatile(...) ONLY matches when immediately followed by '('; type qualifier volatile is untouched).
#define asm
#define volatile(...) (t = 0ull)

// Metal-compat helper names referenced in ds4_launch.h / ds4_model.cu
inline void ds4_metal_flush() noexcept {}
namespace strata::gpu {
inline void* host_view(const void* p) noexcept { return const_cast<void*>(p); }
}

namespace strata::ds4::sycl_w4 {
bool w4_prompt_moe_set_esimd(cudaStream_t s,
                             const uint8_t* wbase, size_t stride, const size_t tr[3],
                             int tg, int td,
                             const int* d_bounds, int row0, int nrows, int n_exp,
                             int T, int top_k, int D, int H, float limit,
                             const float* x, const int* pos, const float* rw, float* acc);
void w4_prepack_q5k_device(cudaStream_t s, const uint8_t* w, int N, int K);
void w4_release_pack_scratch(int dev) noexcept;
}  // namespace strata::ds4::sycl_w4

// SYCL dispatch targets for the two kernels launched via strata_ds4_launch inside ds4_model.cu / ds4_pcie.cuh
namespace strata::ds4::sycl_rt {
void launch_pred_proj(int T, const float* x, int D, float* out, cudaStream_t s) noexcept;
void launch_stream_fetch(void* pull, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride,
                         size_t off0, size_t off1, size_t off2, size_t bytes0, size_t bytes1, size_t bytes2,
                         int copy, unsigned long long* plan, unsigned long long* plan2, int k,
                         unsigned long long* wplan, int went, int blocks, cudaStream_t s) noexcept;
}  // namespace strata::ds4::sycl_rt

namespace strata::ds4::sycl_compat {
template <class Fn>
inline void dispatch_launch(Fn*, dim3 grid, dim3 /*block*/, size_t /*shared*/, cudaStream_t stream,
                            const float* x, int D, float* out) noexcept {
    strata::ds4::sycl_rt::launch_pred_proj(static_cast<int>(grid.x), x, D, out, stream);
}

template <class Fn, class PullT, class MatsT>
inline void dispatch_launch(Fn*, dim3 grid, dim3 /*block*/, size_t /*shared*/, cudaStream_t stream,
                            PullT* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, MatsT m,
                            int copy, unsigned long long* plan, unsigned long long* plan2, int k,
                            unsigned long long* wplan, int went) noexcept {
    strata::ds4::sycl_rt::launch_stream_fetch(p, seq, dflag, vram, stride,
                                              m.off[0], m.off[1], m.off[2],
                                              m.bytes[0], m.bytes[1], m.bytes[2],
                                              copy, plan, plan2, k, wplan, went,
                                              static_cast<int>(grid.x), stream);
}
}  // namespace strata::ds4::sycl_compat

#define strata_ds4_launch(kernel, grid, block, shared, stream, ...) \
    strata::ds4::sycl_compat::dispatch_launch(&(kernel), dim3(grid), dim3(block), (shared), (stream), __VA_ARGS__)
