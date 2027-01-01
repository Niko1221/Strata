// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/prefill/gemm.hpp"
#if !defined(__HIPCC__)
#include "dense_dp4a.cuh"
#endif
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#if defined(STRATA_HALO_Q4_BUILD)
#include "strata/core/halo_q4.hpp"
#endif
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif
#if !defined(__HIPCC__) || defined(STRATA_PREFILL_MMQ)
#include "strata/kernels/native_mmvq.hpp"   // native_q8_0_is_inplace
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// After <cuda_runtime.h>: gemm_r9700.inc uses the CUDA names (cudaGetDevice, cudaSuccess, cudaStream_t and
// the <<<>>> launch). In a HIP build those come from platform/hip_compat/strata_hip.h, which
// <cuda_runtime.h> pulls in - so included before it, the file does not compile in ANY HIP build.
#include "gemm_r9700.inc"
#if !defined(__HIPCC__)
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/prefill/dense_fp4_tc.hpp"
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
#ifdef STRATA_RTX30_CUDA
#include "gemm_ampere_i8.cuh"
#endif  // STRATA_RTX30_CUDA
#include "gemm_mxfp8.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <set>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <set>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Per-row symmetric FP16 -> INT8 quantization + in-place INT32 -> FP32 rescale for STRATA_PF_GEMM_W8A8=1.
__device__ __forceinline__ unsigned f16x2_nonfinite(uint32_t u) {
    return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

__global__ void quant_f16_to_i8_rows_kernel(const __half* __restrict__ src, int8_t* __restrict__ dst,
                                            float* __restrict__ scales, int64_t rows, int64_t cols) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __half* sr = src + r * cols;
    int8_t* dr = dst + r * cols;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (cols == 2048 || cols == 4096) {
        // Fast single-pass register path: 256 threads x 8 (or 16) halves via uint4 loads (halves DRAM reads).
        const int n_u4 = (cols == 2048) ? 1 : 2;
        const uint4* sr8 = reinterpret_cast<const uint4*>(sr);
        uint2* dr8 = reinterpret_cast<uint2*>(dr);
        float v[16];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            const uint4 raw = sr8[k * 256 + threadIdx.x];
            bad |= f16x2_nonfinite(raw.x) | f16x2_nonfinite(raw.y) | f16x2_nonfinite(raw.z) | f16x2_nonfinite(raw.w);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            v[k * 8 + 0] = f0.x; v[k * 8 + 1] = f0.y; v[k * 8 + 2] = f1.x; v[k * 8 + 3] = f1.y;
            v[k * 8 + 4] = f2.x; v[k * 8 + 5] = f2.y; v[k * 8 + 6] = f3.x; v[k * 8 + 7] = f3.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm[warp] = amax;
            sm_bad[warp] = warp_bad;
        }
        __syncthreads();
        if (warp == 0) {
            amax = lane < 8 ? sm[lane] : 0.0f;
            const unsigned b = lane < 8 ? sm_bad[lane] : 0u;
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
            if (lane == 0) {
                sm[0] = amax;
                sm_bad[0] = row_bad;
            }
        }
        __syncthreads();
        const bool nonfinite = sm_bad[0] != 0u;
        const float row_amax = sm[0];
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
        const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) scales[r] = scale;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            uint2 out = make_uint2(0u, 0u);
            if (!nonfinite) {
                char4 c0, c1;
                c0.x = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 0] * inv)));
                c0.y = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 1] * inv)));
                c0.z = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 2] * inv)));
                c0.w = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 3] * inv)));
                c1.x = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 4] * inv)));
                c1.y = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 5] * inv)));
                c1.z = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 6] * inv)));
                c1.w = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 7] * inv)));
                out.x = *reinterpret_cast<const uint32_t*>(&c0);
                out.y = *reinterpret_cast<const uint32_t*>(&c1);
            }
            dr8[k * 256 + threadIdx.x] = out;
        }
        return;
    }
    float amax = 0.0f;
    unsigned bad = 0u;
    const int64_t cols2 = cols >> 1;
    const uint32_t* sr2u = reinterpret_cast<const uint32_t*>(sr);
    for (int64_t i = threadIdx.x; i < cols2; i += blockDim.x) {
        const uint32_t raw = sr2u[i];
        bad |= f16x2_nonfinite(raw);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm[warp] = amax;
        sm_bad[warp] = warp_bad;
    }
    __syncthreads();
    if (warp == 0) {
        amax = lane < 8 ? sm[lane] : 0.0f;
        const unsigned b = lane < 8 ? sm_bad[lane] : 0u;
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm[0] = amax;
            sm_bad[0] = row_bad;
        }
    }
    __syncthreads();
    const bool nonfinite = sm_bad[0] != 0u;
    const float row_amax = sm[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) scales[r] = scale;
    const int64_t cols4 = cols >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);
    for (int64_t i = threadIdx.x; i < cols4; i += blockDim.x) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const uint2 raw = sr4[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out.x = (signed char) max(-127, min(127, __float2int_rn(f0.x * inv)));
            out.y = (signed char) max(-127, min(127, __float2int_rn(f0.y * inv)));
            out.z = (signed char) max(-127, min(127, __float2int_rn(f1.x * inv)));
            out.w = (signed char) max(-127, min(127, __float2int_rn(f1.y * inv)));
        }
        dr4[i] = out;
    }
}

__global__ void w8a8_rescale_i32_to_f32_kernel(float* __restrict__ Y, const float* __restrict__ w_scale,
                                               const float* __restrict__ x_scale, int64_t T, int64_t N, int64_t ldy) {
    const int64_t n4 = N >> 2;
    const int64_t c4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 ws = reinterpret_cast<const float4*>(w_scale)[c4];
    for (int64_t t = blockIdx.y; t < T; t += gridDim.y) {
        const float xs = x_scale[t];
        float* row = Y + t * ldy + (c4 << 2);
        const int4 iv = *reinterpret_cast<const int4*>(row);
        float4 fv;
        fv.x = (float) iv.x * ws.x * xs;
        fv.y = (float) iv.y * ws.y * xs;
        fv.z = (float) iv.z * ws.z * xs;
        fv.w = (float) iv.w * ws.w * xs;
        *reinterpret_cast<float4*>(row) = fv;
    }
}

bool w8a8_arch_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];   // 0 = unchecked, 1 = ok (sm_75+), -1 = unsupported
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        (major > 7 || (major == 7 && minor >= 5));
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

bool run_w8a8_f16_prequant(cublasHandle_t handle, cudaStream_t stream, const int8_t* X_i8, const float* X_scale,
                           const int8_t* W_i8, const float* W_scale, float* Y, int64_t T, int64_t N, int64_t K,
                           int64_t ldy) {
    if (handle == nullptr || X_i8 == nullptr || X_scale == nullptr || W_i8 == nullptr || W_scale == nullptr ||
        Y == nullptr)
        return false;
    if (T <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0) return false;
    if (ldy <= 0) ldy = N;
    if ((ldy & 3) != 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX) return false;
    if ((((uintptr_t) X_i8 | (uintptr_t) X_scale | (uintptr_t) W_i8 | (uintptr_t) W_scale | (uintptr_t) Y) & 15u) != 0)
        return false;
    const int32_t i1 = 1, i0 = 0;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &i1,
        W_i8, CUDA_R_8I, (int) K, X_i8, CUDA_R_8I, (int) K, &i0, Y, CUDA_R_32I, (int) ldy,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        return false;
    }
    const int64_t n4 = N >> 2;
    const dim3 grid((unsigned) ((n4 + 255) / 256), (unsigned) std::min<int64_t>(T, 65535));
    w8a8_rescale_i32_to_f32_kernel<<<grid, 256, 0, stream>>>(Y, W_scale, X_scale, T, N, ldy);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool run_w8a8_f16(cublasHandle_t handle, cudaStream_t stream, const uint16_t* X, const int8_t* W_i8,
                  const float* W_scale, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* x_scratch,
                  size_t x_scratch_bytes) {
    if (handle == nullptr || X == nullptr || W_i8 == nullptr || W_scale == nullptr || Y == nullptr ||
        x_scratch == nullptr)
        return false;
    if (T <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0) return false;
    if (ldy <= 0) ldy = N;
    if ((ldy & 3) != 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX) return false;
    if ((((uintptr_t) X | (uintptr_t) W_i8 | (uintptr_t) W_scale | (uintptr_t) Y | (uintptr_t) x_scratch) & 15u) != 0)
        return false;
    const size_t x_i8_bytes = ((size_t) T * (size_t) K + 255u) & ~size_t(255u);
    const size_t x_s_bytes = (size_t) T * sizeof(float);
    if (x_i8_bytes + x_s_bytes > x_scratch_bytes) return false;
    int8_t* X_i8 = static_cast<int8_t*>(x_scratch);
    float* X_scale = reinterpret_cast<float*>(static_cast<uint8_t*>(x_scratch) + x_i8_bytes);
    quant_f16_to_i8_rows_kernel<<<(unsigned) T, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(X), X_i8, X_scale, T, K);
    if (cudaGetLastError() != cudaSuccess) return false;
    return run_w8a8_f16_prequant(handle, stream, X_i8, X_scale, W_i8, W_scale, Y, T, N, K, ldy);
}
#endif
#if defined(__HIPCC__)
// STRATA_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16 -
// an output rocBLAS wrote as FP16 is Inf there, not saturated).  As the activation counter in kernels.cu.
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (g_f16_range_on_g) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif
}  // namespace

void gemm_set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on_g, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    unsigned bits[2] = {0, 0}; unsigned long long o[2] = {0, 0};
    if (cudaMemcpyFromSymbol(bits, g_f16_range_max_g, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(o, g_f16_range_over_g, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) { union { unsigned u; float f; } c; c.u = bits[k]; max_abs[k] = c.f; over[k] = o[k]; }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2] = {0, 0};
        cudaMemcpyToSymbol(g_f16_range_max_g, z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over_g, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::prefill::hipblaslt::TuningTable table;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    std::map<HipLtCallKey, HipLtCachedAlgo> bf16_out_cache;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> tuned_shapes;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;
    bool summary_logged = false;

    ~HipLtState() {
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }

    bool init_bf16_out(int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_16BF, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

// The engine package's own tuning folder (<engine folder>/tuning), for a start that did not come through the launcher (a hand-made
// config, a CLI run): without a table the prompt GEMMs fall back to plain hipBLAS and a Strix Halo reads prompts at half speed
// (340 against 690 tok/s, IQ3_S 4K).  The launcher sets STRATA_HIPBLASLT_TUNING itself; this is the same table found by the engine.
std::string own_tuning_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#endif
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    std::string path_own;
    const char* path = std::getenv("STRATA_HIPBLASLT_TUNING");
    bool from_package = false, table_forced = false;
    if (!path || !*path) {
        const char* sw = std::getenv("STRATA_HIPBLASLT_TABLE");     // the launcher's switch (strata_control/hipblaslt_tuning.py): off / on / auto
        std::string low = sw != nullptr ? sw : "";                   // trimmed and lower case, as the launcher reads it
        while (!low.empty() && std::isspace((unsigned char) low.back())) low.pop_back();
        while (!low.empty() && std::isspace((unsigned char) low.front())) low.erase(low.begin());
        for (char& ch : low) ch = (char) std::tolower((unsigned char) ch);
        const auto word = [&](std::initializer_list<const char*> ws) {
            for (const char* w : ws) if (low == w) return true;
            return false;
        };
        if (word({"off", "0", "no", "false", "none", "disable", "disabled"})) return nullptr;   // never the packaged table
        table_forced = word({"on", "1", "yes", "true", "force", "enable", "enabled"});          // any card that has a table beside the engine
        from_package = true;                                          // the file is found below, once the card and the version are known
    }

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    // ROCm 10.2.0 Known Issue: hipBLASLt 1.5.0 workspace sizes > UINT32_MAX trigger 32-bit internal overflow / UB.
    state->workspace_bytes = std::min<size_t>(workspace_bytes, static_cast<size_t>(UINT32_MAX));
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    bool cwsr_safe = true;
#if defined(__linux__)
    if (arch == "gfx1103") {
        auto read_small = [](const char* file) -> std::string {
            std::ifstream in(file);
            if (!in) return {};
            std::ostringstream os;
            os << in.rdbuf();
            return os.str();
        };
        const int cwsr_val = strata::prefill::hipblaslt::parse_cwsr_enable_value(
            read_small("/sys/module/amdgpu/parameters/cwsr_enable"));
        const bool cmd_off = strata::prefill::hipblaslt::cmdline_has_cwsr_disabled(read_small("/proc/cmdline"));
        cwsr_safe = strata::prefill::hipblaslt::gfx1103_hipblaslt_cwsr_safe(arch, true, cwsr_val, cmd_off);
    }
#endif

    if (from_package) {
        // Unset or "auto": gfx11 matrix-core parts (RX 7000 discrete RDNA3 + Strix Halo / 780M / 890M gfx1150) and
        // gfx12 parts (RX 9070 / RX 9060 / R9700) take a matching packaged tuning table automatically unless their
        // architecture default switch (STRATA_GFX11_DEFAULTS=0 / STRATA_GFX12_DEFAULTS=0) or STRATA_HIPBLASLT_TABLE=off disables it.
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        const bool g11_auto = !(off11 != nullptr && off11[0] == '0') && strata::kernels::gfx_arch_is_gfx11_wmma(arch.c_str());
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        const bool g12_auto = !(off12 != nullptr && off12[0] == '0') && strata::kernels::gfx_arch_is_gfx12(arch.c_str());
        const bool r9700_auto = strata::core::r9700_pf_fast(device) && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LT", true);
        if (!table_forced && arch != "gfx1151" && !g11_auto && !g12_auto && !r9700_auto) return nullptr;
        if (!table_forced && !cwsr_safe) {
            std::fprintf(stderr, "prefill gemm: gfx1103 hipBLASLt tuning table skipped because amdgpu.cwsr_enable is not 0 "
                                 "(#6132/#6574); add amdgpu.cwsr_enable=0 to kernel cmdline or set STRATA_HIPBLASLT_TABLE=on "
                                 "to force; using hipBLASEx\n");
            return nullptr;
        }
        const std::string dir = own_tuning_dir();
        if (dir.empty()) return nullptr;
        path_own = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
        std::FILE* f = std::fopen(path_own.c_str(), "rb");
        if (f != nullptr) {
            std::fclose(f);
        } else {
            // ROCm 10.2+ (hipBLASLt >= 100500): allow a V2 kernel-name table calibrated on >= 100500 when no exact version file exists.
            path_own.clear();
            int best_v = -1;
            const std::string prefix = arch + "-hipblaslt-";
            std::error_code ec;
            if (version >= 100500) {
                for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    const std::string nm = ent.path().filename().string();
                    if (nm.rfind(prefix, 0) != 0 || nm.size() <= prefix.size() + 4 || nm.substr(nm.size() - 4) != ".txt") continue;
                    const int fv = std::atoi(nm.c_str() + prefix.size());
                    if (fv < 100500 || fv <= best_v) continue;
                    strata::prefill::hipblaslt::TuningTable probe;
                    std::string perr;
                    if (probe.load(ent.path().string(), arch, version, perr) && probe.format_version() == 2) {
                        best_v = fv;
                        path_own = ent.path().string();
                    }
                }
            }
            if (path_own.empty()) return nullptr;
        }
        path = path_own.c_str();
    }
    if (!cwsr_safe) {
        std::fprintf(stderr, "prefill gemm: WARNING: loading hipBLASLt tuning table on gfx1103 while amdgpu.cwsr_enable is not 0 "
                             "(#6132/#6574); if warm-up resets the GPU, add amdgpu.cwsr_enable=0 to kernel cmdline\n");
    }
    std::string error;
    if (!state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{row->solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    auto algo = candidates.front().algo;
#if defined(HIPBLASLT_VERSION_MAJOR) && (HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH >= 100500)
    if (!row->kernel_name.empty()) {
        const std::string actual_name = hipblaslt_ext::getKernelNameFromAlgo(state.handle, algo);
        if (!actual_name.empty() && actual_name != row->kernel_name) {
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d kernel '%s' != V2 expected '%s'\n",
                             row->solution_id, actual_name.c_str(), row->kernel_name.c_str());
            }
            return state.cache.emplace(key, resolved).first->second;
        }
    }
#endif

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        state->tuned_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d for T=%lld N=%lld K=%lld ldy=%lld; "
                         "dropping shape and falling back to hipBLASEx\n",
                 (int) status, (long long) t, (long long) n, (long long) k, (long long) ldy);
    if (beta != 0.0f && !strata::prefill::hipblaslt::hipblaslt_prelaunch_error((int) status)) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}

bool try_hipblaslt_bf16_out(void* opaque_state, const uint16_t* x, const uint16_t* w, uint16_t* y_bf16,
                            int64_t t, int64_t n, int64_t k, void* stream) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX) return false;
    const HipLtCallKey key{strata::prefill::hipblaslt::InputType::bf16, (int) t, (int) n, (int) k, (int) n, 0u};
    auto it = state->bf16_out_cache.find(key);
    HipLtDescriptors desc;
    if (!desc.init_bf16_out((int) t, (int) n, (int) k, (int) n, (int) k)) return false;
    if (it == state->bf16_out_cache.end()) {
        HipLtCachedAlgo res{};
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
            size_t ws = state->workspace_bytes;
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            constexpr int kMaxCand = 16;
            hipblasLtMatmulHeuristicResult_t heur[kMaxCand]{};
            int returned = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(state->handle, desc.op, desc.a, desc.b, desc.c, desc.c,
                                                pref, kMaxCand, heur, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                const float alpha_t = 1.0f, beta_t = 0.0f;
                hipStream_t hst = (hipStream_t) stream;
                hipEvent_t ev0 = nullptr, ev1 = nullptr;
                const bool can_time = (t >= 1024) &&
                                      (hipEventCreate(&ev0) == hipSuccess) &&
                                      (hipEventCreate(&ev1) == hipSuccess);
                float best_ms = 1e30f;
                int best_idx = -1;
                if (can_time) (void) hipStreamSynchronize(hst);
                for (int i = 0; i < returned; ++i) {
                    if (heur[i].state != HIPBLAS_STATUS_SUCCESS || heur[i].workspaceSize > state->workspace_bytes) continue;
                    if (!can_time) {
                        res.supported = true;
                        res.algo = heur[i].algo;
                        res.workspace_bytes = heur[i].workspaceSize;
                        best_idx = i;
                        break;
                    }
                    // Safe to time into y_bf16 because beta=0.0f overwrites y_bf16 and w,x are immutable.
                    if (hipblasLtMatmul(state->handle, desc.op, &alpha_t, w, desc.a, x, desc.b, &beta_t,
                                        y_bf16, desc.c, y_bf16, desc.c, &heur[i].algo,
                                        state->workspace, state->workspace_bytes, hst) != HIPBLAS_STATUS_SUCCESS)
                        continue;
                    (void) hipEventRecord(ev0, hst);
                    bool ok_run = true;
                    for (int rep = 0; rep < 2; ++rep) {
                        if (hipblasLtMatmul(state->handle, desc.op, &alpha_t, w, desc.a, x, desc.b, &beta_t,
                                            y_bf16, desc.c, y_bf16, desc.c, &heur[i].algo,
                                            state->workspace, state->workspace_bytes, hst) != HIPBLAS_STATUS_SUCCESS) {
                            ok_run = false;
                            break;
                        }
                    }
                    if (!ok_run) continue;
                    (void) hipEventRecord(ev1, hst);
                    (void) hipEventSynchronize(ev1);
                    float ms = 1e30f;
                    if (hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                        res.supported = true;
                        res.algo = heur[i].algo;
                        res.workspace_bytes = heur[i].workspaceSize;
                    }
                }
                if (ev0) (void) hipEventDestroy(ev0);
                if (ev1) (void) hipEventDestroy(ev1);
                if (res.supported && std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
                    std::fprintf(stderr, "prefill gemm: bf16_out auto-pick T=%lld N=%lld K=%lld -> cand=%d/%d (%.3f ms/call)\n",
                                 (long long) t, (long long) n, (long long) k, best_idx, returned, best_ms * 0.5f);
                }
            }
            hipblasLtMatmulPreferenceDestroy(pref);
        }
        it = state->bf16_out_cache.emplace(key, res).first;
    }
    if (!it->second.supported) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const hipblasStatus_t st = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta,
                                               y_bf16, desc.c, y_bf16, desc.c, &it->second.algo,
                                               state->workspace, state->workspace_bytes, (hipStream_t) stream);
    if (st == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }
    it->second.supported = false;
    return false;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
// The rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    std::map<std::tuple<int, int, int, int>, Pick> cache;   // (T, N, K, ldy) -> the solution to run, or the default
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<int, int, int, int>> tuned_shapes;
    std::set<std::tuple<int, int, int, int>> fallback_shapes;
    bool summary_logged = false;

    ~RocBlasState() {
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream) {
    std::string path_own;
    const char* path = std::getenv("STRATA_ROCBLAS_TUNING");
#if defined(STRATA_Q4_LITE)
    if (path && (std::strcmp(path, "0") == 0 || std::strcmp(path, "off") == 0)) return nullptr;
    if (!path || !*path) {
        // L8 (q4_lite): auto-discover packaged rocBLAS tuning tables in <engine_dir>/tuning/ with zero env vars.
        path_own = own_tuning_dir();
        if (path_own.empty()) return nullptr;
        path = path_own.c_str();
    }
#else
    if (!path || !*path) return nullptr;
#endif
    auto state = std::make_unique<RocBlasState>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, (hipStream_t) stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    // The community-made tables (strata/core/amd_community.hpp) load only with STRATA_AMD_COMMUNITY_TUNING on (the default).
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) hipFree(tiny);
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

// Gemm::f16_inplace's product through the table's solution for its shape.  False when the shape has no row, or the
// launch was refused (then the default kernel runs, and for that shape from now on).
bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldy);
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        RocBlasState::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
        }
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            if (pick.tuned)
                std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                             pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
            else
                std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                             (long long) T, (long long) N, (long long) K, (long long) ldy);
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) {
        ++state->fallbacks;
        state->fallback_shapes.insert(key);
        return false;
    }
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        state->tuned_shapes.insert(key);
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    state->fallback_shapes.insert(key);
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", it->second.solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        it->second.tuned = false;
    } else if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", it->second.solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

}  // namespace

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // (#835) STRATA_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of each 16-bit GEMM's output), so a card
    // gets it unasked only where it was measured: the Radeon 780M (gfx1103, integrated, Linux) and the discrete RX 6000 cards (gfx1030 / 1031 / 1032, #5151;
    // strata::core::prompt_f16_resolve), where =0 is the way back.
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; p.integrated = 0; }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.gcnArchName, p.integrated != 0, kWin);
    if (on && e != nullptr) std::fprintf(stderr, "strata prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (on && std::strncmp(p.gcnArchName, "gfx103", 6) == 0)
        std::fprintf(stderr, "strata prefill: HIP device %d %s - the prompt's 16-bit GEMMs run FP16 in and out by default here (rocBLAS is tuned for that on "
                             "gfx103x; STRATA_HIP_PROMPT_F16=0 keeps the old route)%s", dev, p.gcnArchName, "\n");
    // (#5151: the start-up tip that asked gfx103x owners to set STRATA_HIP_PROMPT_F16=1 is gone: users never set variables.  On a discrete RX 6000 card the
    // FP16 route is the default now (prompt_f16_resolve): against the exact FP32 products it is no further from exact than the old route and 11-14 % faster.)
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from STRATA_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) { cudaFree(unpadded_x_); unpadded_x_ = nullptr; unpadded_x_elems_ = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
#endif
}

Gemm::~Gemm() {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    for (W16Entry& e : w16_) if (e.d && e.owned) (void) cudaFree(e.d);
#else
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
#endif
    for (WCatEntry& e : wcat_) if (e.d) (void) cudaFree(e.d);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    for (W8A8Entry& e : w8a8_) if (e.wi8 && e.owned) (void) cudaFree(e.wi8);
#else
    for (W8A8Entry& e : w8a8_) if (e.wi8) (void) cudaFree(e.wi8);
#endif
    if (w8a8_x_buf_) (void) cudaFree(w8a8_x_buf_);
#endif
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    delete static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
#ifdef STRATA_RTX30_CUDA
    delete static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
#endif  // STRATA_RTX30_CUDA
#endif
#ifdef STRATA_RTX30_CUDA
    if (q81_buf_) cudaFree(q81_buf_);
#endif  // STRATA_RTX30_CUDA
    if (handle_nows_) cublasDestroy((cublasHandle_t) handle_nows_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);
    if (tc_x_) cudaFree(tc_x_);
    if (unpadded_x_) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    return true;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
void Gemm::invalidate_x_cache() {
    ++x_epoch_;
#ifdef STRATA_RTX30_CUDA
    q81_x_ = nullptr;
#endif  // STRATA_RTX30_CUDA
    w8a8_x_ptr_ = nullptr;
#if defined(STRATA_CUBLASLT_MXFP8)
#ifdef STRATA_RTX30_CUDA
    if (ampere_i8_state_) {
        static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_)->invalidate_x();
    }
#endif  // STRATA_RTX30_CUDA
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->invalidate_x();
    }
#endif
}
#endif

void Gemm::set_stream(void* stream, void* side_override) {
    stream_ = stream;
    side_stream_override_ = side_override;
    invalidate_x_cache();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (handle_ != nullptr) {
        auto h = (cublasHandle_t) handle_;
        note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
        // cublasSetStream resets the workspace on both entry and return.
        note(cublasSetWorkspace(h, workspace_, ws_bytes_), "cublasSetWorkspace");
    }
#endif
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    invalidate_x_cache();
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#ifdef STRATA_RTX30_CUDA
    if (ampere_i8_state_) {
        static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#endif  // STRATA_RTX30_CUDA
#endif
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
void Gemm::share_weights(Gemm& other, bool slab) {
    for (; adopted_w16_ < other.w16_.size(); ++adopted_w16_) {
        W16Entry e = other.w16_[adopted_w16_];
        if (!e.owned) continue;   // it came from here
        e.owned = false;
        w16_.push_back(e);
    }
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    for (; adopted_w8a8_ < other.w8a8_.size(); ++adopted_w8a8_) {
        W8A8Entry e = other.w8a8_[adopted_w8a8_];
        if (!e.owned) continue;
        e.owned = false;
        w8a8_.push_back(e);
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    using MxState = strata::prefill::mxfp8::State;
    if (!strata::prefill::mxfp8::enabled()) return;
    if (other.mxfp8_state_ == nullptr) other.mxfp8_state_ = new MxState();
    if (mxfp8_state_ == nullptr) mxfp8_state_ = new MxState();
    auto* const mine = static_cast<MxState*>(mxfp8_state_);
    auto* const theirs = static_cast<MxState*>(other.mxfp8_state_);
    if (slab && mine->slab_from == nullptr) {
        (void) theirs->init(other.workspace_, other.ws_bytes_, vram_reserve_bytes());   // its slab, as its first product would make it
        mine->slab_from = theirs;
        mine->slab_tried = true;   // none of its own
        mine->logged = true;       // (the other one's line names the slab)
    }
    mine->adopt(*theirs);
#else
    (void) slab;
#endif
}
#endif

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {   // once: the stream and the four events outlive every rebind
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // both scratches are free once what the compute stream holds now is done (a rebind follows a stream sync, so
    // this is belt and braces; a wait on an event never recorded would pass anyway)
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = strata::cc_of(major, minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections, the 2560-row output projections (6144 and 4096
// columns) and the two q4_lite input projections below, each from a T where the FP32 route (its conversions
// included) is the faster one or within ~7% of the FP16 call (the gate projection below ~1300 tokens, the
// 4096-column output projection near 4096) and well above the T where the two stop agreeing bitwise.  Every other
// shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    // Qwen4-35B-A3B (q4_lite, n_embd 2048): the GDN / QSA input projections - attn_qkv and attn_q at 8192 rows,
    // attn_gate at 4096.  Measured with gemm_f32_parity --quick --bench on a Tesla P40 (sm_61, cuBLAS 12.4.5.8), the
    // conversions included, FP32 route / FP16 call, three runs: 8192x2048 is 1.00 at T 560 and 1.05-1.20 from 2048;
    // 4096x2048 is 0.95-0.99 at 2048, 1.11-1.18 at 4096 and 7040, and 0.97-0.98 at 7041.  Each starts at the first
    // benchmarked size where the route is the faster one, and elsewhere stays inside the ~7% tolerance above.  The
    // output projections (ssm_out / attn_output, 2048x4096) measured 0.86-1.00 over 560 to 7041, never faster, so
    // they keep the FP16 call.
    if (K == 2048 && N == 8192) return 2048;
    if (K == 2048 && N == 4096) return 4096;
    return 0;
}

// ---- Tesla P100 (sm_60 only), opt-in (STRATA_HGEMM_SM60=1|2|3): native 18.7 TFLOPS HFMA2 cublasHgemm ----------------
__device__ unsigned long long g_hgemm_nonfinite_sm60 = 0;

__global__ void widen_rows_f16_inplace_sm60(float* __restrict__ Y, int N, int ldy, int check_nf) {
    float* row = Y + (int64_t) blockIdx.x * ldy;
    const uint4* h4 = reinterpret_cast<const uint4*>(row);
    float4* f4 = reinterpret_cast<float4*>(row);
    const int n8 = N >> 3;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    uint4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) v[k] = h4[idx];
    }
    __syncthreads();
    int bad = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v[k]);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            if (check_nf) {
                bad += (!isfinite(a.x)) + (!isfinite(a.y)) + (!isfinite(b.x)) + (!isfinite(b.y)) +
                       (!isfinite(c.x)) + (!isfinite(c.y)) + (!isfinite(d.x)) + (!isfinite(d.y));
            }
            f4[2 * idx + 0] = make_float4(a.x, a.y, b.x, b.y);
            f4[2 * idx + 1] = make_float4(c.x, c.y, d.x, d.y);
        }
    }
    if (check_nf && bad) atomicAdd(&g_hgemm_nonfinite_sm60, (unsigned long long) bad);
}

template<int S>
__global__ void reduce_widen_sm60(const __half* __restrict__ partials, float* __restrict__ Y, int N, int ldy,
                                  int64_t stride_h, int check_nf) {
    const int row = blockIdx.x;
    float4* dst4 = reinterpret_cast<float4*>(Y + (int64_t) row * ldy);
    const int n8 = N >> 3;
    int bad = 0;
    for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) {
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const uint4* src4 = reinterpret_cast<const uint4*>(partials + s * stride_h + (int64_t) row * N);
            const uint4 v = src4[idx];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            s0.x += a.x; s0.y += a.y; s0.z += b.x; s0.w += b.y;
            s1.x += c.x; s1.y += c.y; s1.z += d.x; s1.w += d.y;
        }
        if (check_nf) {
            bad += (!isfinite(s0.x)) + (!isfinite(s0.y)) + (!isfinite(s0.z)) + (!isfinite(s0.w)) +
                   (!isfinite(s1.x)) + (!isfinite(s1.y)) + (!isfinite(s1.z)) + (!isfinite(s1.w));
        }
        dst4[2 * idx + 0] = s0;
        dst4[2 * idx + 1] = s1;
    }
    if (check_nf && bad) atomicAdd(&g_hgemm_nonfinite_sm60, (unsigned long long) bad);
}

int hgemm_sm60_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HGEMM_SM60");
        return v ? std::atoi(v) : 0;
    }();
    if (env <= 0 || current_cc() != 60) return 0;
    return env;
}

int hgemm_sm60_check() {
    static const int chk = [] {
        const char* v = std::getenv("STRATA_HGEMM_CHECK");
        const int on = v && std::atoi(v) != 0 ? 1 : 0;
        if (on) {
            std::atexit([] {
                unsigned long long nf = 0;
                if (cudaMemcpyFromSymbol(&nf, g_hgemm_nonfinite_sm60, sizeof nf) == cudaSuccess)
                    std::fprintf(stderr, "prefill hgemm sm60: total non-finite FP16 outputs = %llu\n", nf);
            });
        }
        return on;
    }();
    return chk;
}

bool hgemm_sm60_takes_dense(int mode, int64_t T, int64_t N, int64_t K) {
    if (mode >= 1) {
        if (K == 2560 && (N == 10240 || N == 12288 || N == 6144)) return T >= 128;
        if (N == 2560 && (K == 6144 || K == 4096)) return T >= 256;
        if (K == 2048 && (N == 8192 || N == 4096)) return T >= 128;                  // q4_lite GDN/QSA/gate
        if (N == 2048 && K == 4096) return T >= 256;                                 // q4_lite Out proj
    }
    if (mode >= 3) {
        if ((N == 320 && K == 10240) || (N == 10240 && K == 320)) return T >= 256;
        if ((N == 256 && K == 8192) || (N == 8192 && K == 256)) return T >= 256;     // q4_lite HC down/up
    }
    return false;
}

int hgemm_sm60_moe_splitk(int mode, int64_t T, int64_t N, int64_t K) {
    if (mode < 2) return 0;
    if ((N == 1280 && K == 2560) || (N == 1024 && K == 2048)) {
        if (T < 48) return 0;
        if (T < 256) return 8;
        if (T < 768) return 4;
        return 2;
    }
    if ((N == 2560 && K == 640) || (N == 2048 && K == 512)) {
        if (T < 48) return 0;
        if (T < 224) return 4;
        if (T < 448) return 2;
        return 1;
    }
    return 0;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif
#if defined(STRATA_HALO_Q4_BUILD)
#include "halo_inject.inc"
#endif

bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA1 (gfx1010/1011/1012): opt-in native 2x-rate packed FP16 (v_pk_fma_f16) double-buffered LDS tiled GEMM ----
// ROCm ships no tuned Tensile kernels for gfx1010 (16-bit HS/BS GEMMs fall back to generic kernels).
// Computes Y[T, ldy] = X[T, ldx] * W[N, K]^T + beta * Y (row-major FP16, or BF16 clamped to FP16 on load) using
// 2x-rate v_pk_fma_f16 (__hfma2) with 32-element FP16->FP32 chunked accumulation, zero-bank-conflict XOR LDS swizzle,
// L2 M-strip tile swizzle, and CU-aware tile dispatch (BM=16, 32, 64, 128 x BN=64 x BK=32).
// Strictly opt-in: STRATA_RDNA1_PKF16_GEMM=1 enables on gfx101x; default OFF leaves rocBLAS untouched.
namespace rdna1_pkf16 {

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
    auto cvt2 = [](uint32_t b2) -> uint32_t {
        const float f0 = fminf(fmaxf(__uint_as_float(b2 << 16), -65504.0f), 65504.0f);
        const float f1 = fminf(fmaxf(__uint_as_float(b2 & 0xFFFF0000u), -65504.0f), 65504.0f);
        const __half2 h = __floats2half2_rn(f0, f1);
        uint32_t out;
        __builtin_memcpy(&out, &h, 4);
        return out;
    };
    return make_uint4(cvt2(v.x), cvt2(v.y), cvt2(v.z), cvt2(v.w));
}

template <int BM, bool IS_BF16>
__global__ void __launch_bounds__((BM / 4) * 16, 2) k_gemm_pkf16_r1(
    const uint16_t* __restrict__ X, int64_t ldx,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y, int64_t ldy,
    int T, int N, int K, float beta) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    constexpr int BN = 64;
    constexpr int NTH = (BM / 4) * 16;   // 64 (BM=16), 128 (BM=32), 256 (BM=64)
    constexpr int SA_STRIDE = (BM < 32) ? 32 : BM;  // power-of-2 >= 32 -> 0-conflict XOR LDS swizzle
    constexpr int SW_STRIDE = 64;
    constexpr int W_ITERS = (BN * 4) / NTH;  // 4 (BM=16), 2 (BM=32), 1 (BM=64)

    const int tid = (int) threadIdx.x;
    const int tm = tid >> 4;             // 0 .. BM/4 - 1
    const int tn = tid & 15;             // 0 .. 15

    // L2 M-strip tile swizzle (kGrpM=8 keeps A-strip hot in L2 across N-tiles)
    constexpr int kGrpM = 8;
    const int n_grid = (int) gridDim.x;
    const int m_grid = (int) gridDim.y;
    const int lin = (int) blockIdx.y * n_grid + (int) blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin - grp_id * grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * BM;
    const int n0 = (in_grp / m_in_grp) * BN;

    alignas(16) __shared__ uint32_t sa[2][16][SA_STRIDE];
    alignas(16) __shared__ uint32_t sw[2][16][SW_STRIDE];

    const int lr_a = tid >> 2;           // 0 .. BM-1
    const int lc = (tid & 3) * 8;        // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;       // 0, 4, 8, 12
    const int wswiz = (kp0 & 12) << 1;   // 0, 8, 16, 24 -> 32 distinct LDS banks per wave on ds_write_b32 & 16B-aligned ds_read_b128
    const int gm = m0 + lr_a;

    auto load_a = [&](int k0) -> uint4 {
        if (gm < T && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(X + (int64_t) gm * ldx + k0 + lc);
            if constexpr (IS_BF16) v = bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0, uint4 (&vw)[W_ITERS]) {
        #pragma unroll
        for (int p = 0; p < W_ITERS; ++p) {
            const int lr_w = lr_a + p * BM;
            const int gn = n0 + lr_w;
            if (gn < N && k0 + lc < K) {
                uint4 v = *reinterpret_cast<const uint4*>(W + (int64_t) gn * K + k0 + lc);
                if constexpr (IS_BF16) v = bf16x8_to_f16x8(v);
                vw[p] = v;
            } else {
                vw[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_a = [&](uint4 v, uint32_t (&s)[16][SA_STRIDE]) {
        const int col = lr_a ^ wswiz;
        s[kp0 + 0][col] = v.x;
        s[kp0 + 1][col] = v.y;
        s[kp0 + 2][col] = v.z;
        s[kp0 + 3][col] = v.w;
    };
    auto store_w = [&](const uint4 (&vw)[W_ITERS], uint32_t (&s)[16][SW_STRIDE]) {
        #pragma unroll
        for (int p = 0; p < W_ITERS; ++p) {
            const int col = (lr_a + p * BM) ^ wswiz;
            s[kp0 + 0][col] = vw[p].x;
            s[kp0 + 1][col] = vw[p].y;
            s[kp0 + 2][col] = vw[p].z;
            s[kp0 + 3][col] = vw[p].w;
        }
    };

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (K > 0) {
        uint4 va_nxt = load_a(0);
        uint4 vw_nxt[W_ITERS];
        load_w(0, vw_nxt);
        store_a(va_nxt, sa[0]);
        store_w(vw_nxt, sw[0]);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va_nxt = load_a(k0 + 32);
                load_w(k0 + 32, vw_nxt);
            }
            __half2 hacc[4][4];
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int rswiz = (ks & 12) << 1;
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][ks][(tm * 4) ^ rswiz]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][ks][(tn * 4) ^ rswiz]);
                __half2 va[4], vb[4];
                __builtin_memcpy(va, &a4, 16);
                __builtin_memcpy(vb, &b4, 16);
                if (ks == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hmul2(va[i], vb[j]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hfma2(va[i], vb[j], hacc[i][j]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            if (has_nxt) {
                store_a(va_nxt, sa[buf ^ 1]);
                store_w(vw_nxt, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + tm * 4 + i;
        if (t >= T) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = n0 + tn * 4 + j;
            if (r < N) {
                float* dst = Y + (int64_t) t * ldy + r;
                *dst = (beta == 0.0f) ? acc[i][j] : (acc[i][j] + beta * (*dst));
            }
        }
    }
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) ldy; (void) T; (void) N; (void) K; (void) beta;
#endif
}

// High-throughput 128x64x32 (8x4/thread, 256 threads) RDNA1 v_pk_fma_f16 GEMM folding every 16 half2 pairs (32 elems).
template <bool IS_BF16>
__global__ void __launch_bounds__(256, 2) k_gemm_pkf16_r1_128x64(
    const uint16_t* __restrict__ X, int64_t ldx,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y, int64_t ldy,
    int T, int N, int K, float beta) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    const int tid = (int) threadIdx.x;
    const int tm = tid >> 4;             // 0..15
    const int tn = tid & 15;             // 0..15

    // L2 M-strip tile swizzle (kGrpM=4 keeps 512 rows of A resident in L2 across N-tiles)
    constexpr int kGrpM = 4;
    const int n_grid = (int) gridDim.x;
    const int m_grid = (int) gridDim.y;
    const int lin = (int) blockIdx.y * n_grid + (int) blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin - grp_id * grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * 128;
    const int n0 = (in_grp / m_in_grp) * 64;

    alignas(16) __shared__ uint32_t sa[2][16][128];
    alignas(16) __shared__ uint32_t sw[2][16][64];

    const int lr = tid >> 2;             // 0..63
    const int lc = (tid & 3) * 8;        // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;       // 0, 4, 8, 12
    const int wswiz = (kp0 & 12) << 1;   // 0, 8, 16, 24 -> 0 bank conflicts on both ds_write_b32 and ds_read_b128
    const int lr_sw = lr ^ wswiz;
    const int gn = n0 + lr;

    auto load_a = [&](int k0, int p) -> uint4 {
        const int gm = m0 + lr + p * 64;
        if (gm < T && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(X + (int64_t) gm * ldx + k0 + lc);
            if constexpr (IS_BF16) v = bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0) -> uint4 {
        if (gn < N && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(W + (int64_t) gn * K + k0 + lc);
            if constexpr (IS_BF16) v = bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](uint4 v0, uint4 v1, uint32_t (&s)[16][128]) {
        s[kp0 + 0][lr_sw] = v0.x;      s[kp0 + 1][lr_sw] = v0.y;      s[kp0 + 2][lr_sw] = v0.z;      s[kp0 + 3][lr_sw] = v0.w;
        s[kp0 + 0][64 + lr_sw] = v1.x; s[kp0 + 1][64 + lr_sw] = v1.y; s[kp0 + 2][64 + lr_sw] = v1.z; s[kp0 + 3][64 + lr_sw] = v1.w;
    };
    auto store_w = [&](uint4 v, uint32_t (&s)[16][64]) {
        s[kp0 + 0][lr_sw] = v.x; s[kp0 + 1][lr_sw] = v.y; s[kp0 + 2][lr_sw] = v.z; s[kp0 + 3][lr_sw] = v.w;
    };

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (K > 0) {
        uint4 va0 = load_a(0, 0), va1 = load_a(0, 1), vw = load_w(0);
        store_a(va0, va1, sa[0]);
        store_w(vw, sw[0]);
        __syncthreads();

        __half2 hacc[8][4];
        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va0 = load_a(k0 + 32, 0);
                va1 = load_a(k0 + 32, 1);
                vw = load_w(k0 + 32);
            }
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int rswiz = (ks & 12) << 1;
                const int a_col = (tm * 4) ^ rswiz;
                const int b_col = (tn * 4) ^ rswiz;
                const uint4 a4_0 = *reinterpret_cast<const uint4*>(&sa[buf][ks][a_col]);
                const uint4 a4_1 = *reinterpret_cast<const uint4*>(&sa[buf][ks][64 + a_col]);
                const uint4 b4   = *reinterpret_cast<const uint4*>(&sw[buf][ks][b_col]);
                __half2 va[8], vb[4];
                __builtin_memcpy(&va[0], &a4_0, 16);
                __builtin_memcpy(&va[4], &a4_1, 16);
                __builtin_memcpy(vb, &b4, 16);
                if (ks == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hmul2(va[i], vb[j]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hfma2(va[i], vb[j], hacc[i][j]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            if (has_nxt) {
                store_a(va0, va1, sa[buf ^ 1]);
                store_w(vw, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = m0 + p * 64 + tm * 4 + i;
            if (t >= T) continue;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n0 + tn * 4 + j;
                if (r < N) {
                    float* dst = Y + (int64_t) t * ldy + r;
                    *dst = (beta == 0.0f) ? acc[p * 4 + i][j] : (acc[p * 4 + i][j] + beta * (*dst));
                }
            }
        }
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) ldy; (void) T; (void) N; (void) K; (void) beta;
#endif
}

int device_cu_count() {
    static std::atomic<int> cus[64] = {};   // 0 unknown, -1 not gfx101x, >0 physical CU count (2 * WGP count)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return -1; }
    int v = cus[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return -1; }
        // On RDNA1 (gfx101x), hipDeviceProp_t.multiProcessorCount reports WGPs (e.g. 18 on RX 5600 XT = 36 CUs).
        v = (std::strncmp(prop.gcnArchName, "gfx101", 6) == 0) ? std::max(1, prop.multiProcessorCount * 2) : -1;
        cus[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

bool enabled_on_device() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_RDNA1_PKF16_GEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (!env) return false;
    return device_cu_count() > 0;
}

template <bool IS_BF16>
bool try_launch(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t ldy,
                int64_t T, int64_t N, int64_t K, float beta, void* stream) {
    if (!enabled_on_device()) return false;
    if (T <= 0 || N <= 0 || K <= 0 || (K & 7) != 0) return false;
    const int64_t x_stride = (ldx > 0) ? ldx : K;
    if ((x_stride & 7) != 0) return false;
    if ((((uintptr_t) X | (uintptr_t) W) & 15u) != 0u) return false;
    if (N < 16 && T < 16) return false;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "prefill gemm: RDNA1 opt-in native v_pk_fma_f16 double-buffered LDS GEMM active (STRATA_RDNA1_PKF16_GEMM=1)\n");
    }
    // CU-aware tile dispatch: target >= 2 WG/CU (e.g. 72 blocks on 36-CU RX 5600 XT) before stepping up BM.
    const int num_cus = device_cu_count();
    const int target = 2 * num_cus;
    const int64_t bn = (N + 63) / 64;
    int bm;
    if (T >= 96 && bn * ((T + 127) / 128) >= target) bm = 128;
    else if (T > 32 && bn * ((T + 63) / 64) >= target) bm = 64;
    else if (T > 16 && bn * ((T + 31) / 32) >= target) bm = 32;
    else if (T > 32 && bn * ((T + 63) / 64) >= num_cus) bm = 64;
    else if (T > 16 && bn * ((T + 31) / 32) >= num_cus) bm = 32;
    else bm = 16;

    cudaStream_t st = (cudaStream_t) stream;
    if (bm == 16) {
        dim3 grid((unsigned) bn, (unsigned) ((T + 15) / 16));
        k_gemm_pkf16_r1<16, IS_BF16><<<grid, 64, 0, st>>>(X, x_stride, W, Y, ldy, (int) T, (int) N, (int) K, beta);
    } else if (bm == 32) {
        dim3 grid((unsigned) bn, (unsigned) ((T + 31) / 32));
        k_gemm_pkf16_r1<32, IS_BF16><<<grid, 128, 0, st>>>(X, x_stride, W, Y, ldy, (int) T, (int) N, (int) K, beta);
    } else if (bm == 64) {
        dim3 grid((unsigned) bn, (unsigned) ((T + 63) / 64));
        k_gemm_pkf16_r1<64, IS_BF16><<<grid, 256, 0, st>>>(X, x_stride, W, Y, ldy, (int) T, (int) N, (int) K, beta);
    } else {
        dim3 grid((unsigned) bn, (unsigned) ((T + 127) / 128));
        k_gemm_pkf16_r1_128x64<IS_BF16><<<grid, 256, 0, st>>>(X, x_stride, W, Y, ldy, (int) T, (int) N, (int) K, beta);
    }
    return true;
}

}  // namespace rdna1_pkf16

// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: STRATA_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("STRATA_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// `have`, `want`: FP32 elements (the buffers are the instance's 2-byte tc_ buffers, sized in 2-byte elements)
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
// the same for a count of 16-bit elements (the FP16 copies: two bytes each)
bool rdna2_grow_u16(uint16_t*& p, int64_t& have_u16, int64_t want) {
    if (have_u16 >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
void Gemm::log_tuning_summary_once() {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (auto* st = static_cast<HipLtState*>(hipblaslt_state_); st != nullptr && !st->summary_logged) {
        const size_t n_tuned = st->tuned_shapes.size();
        const size_t n_fall = st->fallback_shapes.size();
        const size_t n_tot = n_tuned + n_fall;
        if (n_tot > 0) {
            st->summary_logged = true;
            std::fprintf(stderr,
                         "prefill gemm: hipBLASLt tuning: %zu of %zu shapes tuned (%zu fallback shapes, %llu tuned launches, %llu fallbacks)\n",
                         n_tuned, n_tot, n_fall, (unsigned long long) st->lt_launches, (unsigned long long) st->fallbacks);
        }
    }
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    if (auto* st = static_cast<RocBlasState*>(rocblas_state_); st != nullptr && !st->summary_logged) {
        const size_t n_tuned = st->tuned_shapes.size();
        const size_t n_fall = st->fallback_shapes.size();
        const size_t n_tot = n_tuned + n_fall;
        if (n_tot > 0) {
            st->summary_logged = true;
            std::fprintf(stderr,
                         "prefill gemm: rocBLAS tuning: %zu of %zu shapes tuned (%zu fallback shapes, %llu tuned launches, %llu fallbacks)\n",
                         n_tuned, n_tot, n_fall, (unsigned long long) st->tuned_launches, (unsigned long long) st->fallbacks);
        }
    }
#endif
}
#endif

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::hip_sgemm_copy(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                          float beta, bool bf16, bool force) {
    if (K <= 0 || T <= 0 || N <= 0) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    const bool grow_w = tc_w_elems_ < 2 * N * K;
    const bool grow_x = tc_x_elems_ < 2 * rows * K;
    if (grow_w || grow_x) {
        if (force) {
            const int64_t w_more = grow_w ? (2 * N * K - tc_w_elems_) * 2 : 0;
            const int64_t x_more = grow_x ? (2 * rows * K - tc_x_elems_) * 2 : 0;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            if ((int64_t) free_b < w_more + x_more + (16ll << 20)) return false;
        }
        // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
        (void) hipStreamSynchronize((hipStream_t) stream_);
    }
    if (!rdna2_grow(tc_w_, tc_w_elems_, N * K) || !rdna2_grow(tc_x_, tc_x_elems_, rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        const hipblasStatus_t st = hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n,
                                                (int) K, &alpha, wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            if (force && t0 == 0) return false;
            ck(st, "hipblasSgemm (FP32 copy)");
        }
    }
    return true;
}

bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16, bool force) {
    if (K <= 0 || T <= 0 || N <= 0 || !(force || rdna2_sgemm_on(N))) return false;
    return hip_sgemm_copy(X, W, Y, T, N, K, ldy, beta, bf16, force);
}

bool Gemm::bf16_sgemm_f32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                          int64_t ldy, float beta, int64_t ldx) {
    if (f16_io_ || (ldx != 0 && ldx != K)) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;
    return rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true, true);
}

bool Gemm::bf16_f16o_f32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                         int64_t ldy, int64_t ldx) {
    if (f16_io_ || (ldx != 0 && ldx != K)) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    const bool grow_w = tc_w_elems_ < N * K;
    const bool grow_x = tc_x_elems_ < rows * K;
    if (grow_w || grow_x) {
        const int64_t w_more = grow_w ? (N * K - tc_w_elems_) * 2 : 0;
        const int64_t x_more = grow_x ? (rows * K - tc_x_elems_) * 2 : 0;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if ((int64_t) free_b < w_more + x_more + (16ll << 20)) return false;
        (void) hipStreamSynchronize((hipStream_t) stream_);
    }
    if (!rdna2_grow_u16(tc_w_, tc_w_elems_, N * K) || !rdna2_grow_u16(tc_x_, tc_x_elems_, rows * K)) return false;
    bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W, reinterpret_cast<__half*>(tc_w_), N * K);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(X + t0 * K, reinterpret_cast<__half*>(tc_x_), n * K);
        f16_inplace(tc_x_, tc_w_, Y + t0 * ldy, n, N, K, ldy);
    }
    return true;
}

void Gemm::release_sgemm_scratch() {
    if (tc_w_ == nullptr && tc_x_ == nullptr) return;
    (void) hipStreamSynchronize((hipStream_t) stream_);
    if (tc_w_ != nullptr) { (void) cudaFree(tc_w_); tc_w_ = nullptr; tc_w_elems_ = 0; }
    if (tc_x_ != nullptr) { (void) cudaFree(tc_x_); tc_x_ = nullptr; tc_x_elems_ = 0; }
}
#else
bool Gemm::bf16_sgemm_f32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                          int64_t ldy, float beta, int64_t ldx) {
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) ldx;
    return false;
}
void Gemm::release_sgemm_scratch() {}
bool Gemm::bf16_f16o_f32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                         int64_t ldy, int64_t ldx) {
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) ldx;
    return false;
}
#endif

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1; STRATA_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before
    // hipBLASLt; it returns false for shapes it does not take (and off gfx11) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (!f16_io_ && wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // a padded X (STRATA_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;
#endif
#if !defined(__HIPCC__)
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow(tc_w_, tc_w_elems_, mult * w_rows * K) && grow(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
        if (ms->init(workspace_, ws_bytes_, vram_reserve_bytes()) &&
            ms->run_16(X, !x_f16, w_key, -2, W, true, Y, T, N, K, ldy, beta, (cudaStream_t) stream_, nullptr, nullptr,
                       nullptr)) {
            return;
        }
    }
#ifdef STRATA_RTX30_CUDA
    if ((ldx == 0 || ldx == K) && T >= 64 && N >= 64 && K >= 128) {
        int a86_dev = 0;
        if (cudaGetDevice(&a86_dev) == cudaSuccess && strata::prefill::ampere_i8::enabled_for_device(a86_dev)) {
            auto* as = static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
            if (as == nullptr) {
                as = new strata::prefill::ampere_i8::State();
                ampere_i8_state_ = as;
            }
            if (as->init(workspace_, ws_bytes_)) {
                const auto dm = strata::prefill::ampere_i8::parse_dense_mode();
                bool ok = false;
                if (dm == strata::prefill::ampere_i8::DenseMode::Int8) {
                    ok = as->run_i8(X, !x_f16, x_epoch_, nullptr, W, true, Y, T, N, K, ldy, beta,
                                    (cudaStream_t) stream_);
                } else if (dm == strata::prefill::ampere_i8::DenseMode::F16Acc ||
                           dm == strata::prefill::ampere_i8::DenseMode::Hybrid) {
                    ok = as->run_f16acc((cublasHandle_t) handle_, X, !x_f16, W, true, Y, T, N, K, ldy, beta,
                                        (cudaStream_t) stream_);
                }
                if (ok) return;
            }
        }
    }
#endif  // STRATA_RTX30_CUDA
#endif
#if defined(__HIPCC__)
    if (!x_f16 && N >= 8192 && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GEMM_BF16", true) &&
        r9700_gemm::try_launch<true>(X, ldx ? ldx : K, W, Y, ldy, T, N, K, beta, stream_)) return;
    if (!x_f16 && rdna1_pkf16::try_launch<true>(X, ldx ? ldx : K, W, Y, ldy, T, N, K, beta, stream_)) return;
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

bool Gemm::bf16_mxfp8_prequant(const uint8_t* X_fp8, const uint8_t* X_sf, const uint16_t* W, float* Y,
                               int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (T < 256 || N < 128 || K < 256 || (N & 15) != 0 || (K & 31) != 0 || !strata::prefill::mxfp8::enabled())
        return false;
    auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
    if (ms == nullptr) {
        ms = new strata::prefill::mxfp8::State();
        mxfp8_state_ = ms;
    }
    const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
    return ms->init(workspace_, ws_bytes_, vram_reserve_bytes()) &&
           ms->run_prequant_bf16(X_fp8, X_sf, w_key, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
#else
    (void) X_fp8; (void) X_sf; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
    return false;
#endif
}

void* Gemm::make_f16_handle(void* stream) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasSetStream(h, (cudaStream_t) stream) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        return nullptr;
    }
    return (void*) h;
}
void Gemm::destroy_f16_handle(void* h) {
    if (h) cublasDestroy((cublasHandle_t) h);
}
void Gemm::f16_with_handle(void* h, const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K) {
    if (T <= 0 || N <= 0 || !h) return;
    const float alpha = 1.0f, beta = 0.0f;
    ck(cublasGemmEx((cublasHandle_t) h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W, CUDA_R_16F,
                    (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx(f16_with_handle)");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx(f16_with_handle)");
}
void* Gemm::ensure_handle_nows() {
    if (handle_nows_) return handle_nows_;
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    cublasHandle_t h0 = nullptr;
    if (cublasCreate(&h0) == CUBLAS_STATUS_SUCCESS) {
        note(cublasSetStream(h0, (cudaStream_t) stream_), "cublasSetStream (nows)");
        note(cublasSetWorkspace(h0, nullptr, 0), "cublasSetWorkspace (nows)");
        note(cublasSetMathMode(h0, CUBLAS_DEFAULT_MATH), "cublasSetMathMode (nows)");
        handle_nows_ = h0;
    }
#endif
    return handle_nows_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    f16_impl(X, W, Y, T, N, K, ldy, beta, false);
}

void Gemm::f16_impl(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                    float beta, bool from_native) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
#if defined(__HIPCC__)
    if (!f16_io_ && r9700_gemm::try_launch<false>(X, K, W, Y, ldy, T, N, K, beta, stream_)) return;
#endif
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if ((!strata::core::r9700_pf_active() || K <= 2048 || std::getenv("STRATA_HIPBLASLT_TUNING") != nullptr || (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LT", true))) &&
        try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Tesla P100 (sm_60 only), opt-in STRATA_HGEMM_SM60=1|2|3: native 18.7 TFLOPS HFMA2 cublasHgemm
    if (const int hm = beta == 0.0f ? hgemm_sm60_mode() : 0;
        hm > 0 && N <= 16384 && (N & 7) == 0 && (ldy & 3) == 0 && ((uintptr_t) Y & 15u) == 0) {
        const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
        if (!from_native) {
            if (int S = hgemm_sm60_moe_splitk(hm, T, N, K); S > 0) {
                if (cublasHandle_t h0 = (cublasHandle_t) ensure_handle_nows(); h0 != nullptr) {
                    static bool said_moe = false;
                    if (!said_moe) {
                        said_moe = true;
                        std::fprintf(stderr, "prefill gemm: Tesla P100 DMA-free Split-K HFMA2 MoE active (STRATA_HGEMM_SM60=%d)\n", hm);
                    }
                    const bool ws_ok = workspace_ != nullptr && (((uintptr_t) workspace_ & 15u) == 0);
                    while (S > 1 && (!ws_ok || (size_t) S * (size_t) N * (size_t) T * 2 > ws_bytes_)) S >>= 1;
                    if (S > 1) {
                        const int64_t ks = K / S;
                        const int64_t stride_h = N * T;
                        ck(cublasHgemmStridedBatched(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) ks, &ha1,
                                                     reinterpret_cast<const __half*>(W), (int) K, (long long) ks,
                                                     reinterpret_cast<const __half*>(X), (int) K, (long long) ks, &hb0,
                                                     reinterpret_cast<__half*>(workspace_), (int) N, (long long) stride_h, S),
                           "cublasHgemmStridedBatched (STRATA_HGEMM_SM60)");
                        const unsigned threads = (unsigned) std::min<int64_t>(512, (((N >> 3) + 31) & ~31));
                        const int chk = hgemm_sm60_check();
                        if (S == 8)
                            reduce_widen_sm60<8><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        else if (S == 4)
                            reduce_widen_sm60<4><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        else
                            reduce_widen_sm60<2><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        return;
                    }
                    cublasStatus_t st1 = cublasGemmEx(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1, W,
                                                      CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &hb0, Y, CUDA_R_16F,
                                                      (int) (2 * ldy), CUBLAS_COMPUTE_16F, CUBLAS_GEMM_ALGO1);
                    if (st1 != CUBLAS_STATUS_SUCCESS) {
                        st1 = cublasHgemm(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1,
                                          reinterpret_cast<const __half*>(W), (int) K, reinterpret_cast<const __half*>(X),
                                          (int) K, &hb0, reinterpret_cast<__half*>(Y), (int) (2 * ldy));
                    }
                    ck(st1, "cublasGemmEx/Hgemm f16 no-ws (STRATA_HGEMM_SM60)");
                    const unsigned blk = (N <= 2048) ? 256u : 512u;
                    widen_rows_f16_inplace_sm60<<<(unsigned) T, blk, 0, (cudaStream_t) stream_>>>(Y, (int) N, (int) ldy, hgemm_sm60_check());
                    return;
                }
            }
        } else if (hgemm_sm60_takes_dense(hm, T, N, K)) {
            static bool said_h = false;
            if (!said_h) {
                said_h = true;
                std::fprintf(stderr, "prefill gemm: Tesla P100 native HFMA2 dense cublasHgemm + in-place widen active (STRATA_HGEMM_SM60=%d)\n", hm);
            }
            ck(cublasHgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1,
                           reinterpret_cast<const __half*>(W), (int) K, reinterpret_cast<const __half*>(X), (int) K, &hb0,
                           reinterpret_cast<__half*>(Y), (int) (2 * ldy)),
               "cublasHgemm (STRATA_HGEMM_SM60)");
            const unsigned blk = (N <= 2048) ? 256u : 512u;
            widen_rows_f16_inplace_sm60<<<(unsigned) T, blk, 0, (cudaStream_t) stream_>>>(Y, (int) N, (int) ldy, hgemm_sm60_check());
            return;
        }
    }
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0; min_t > 0 && T >= min_t && dense_f32_on()) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;
    if (rdna1_pkf16::try_launch<false>(X, K, W, Y, ldy, T, N, K, beta, stream_)) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    bool use_sgemm_fallback = false;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { use_sgemm_fallback = true; break; }
    if (use_sgemm_fallback && hip_sgemm_copy(X, W, Y, T, N, K, ldy, beta, false)) return;
    const cublasStatus_t st = cublasGemmEx(
        (cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    const hipError_t he = hipPeekAtLastError();
    if (st != CUBLAS_STATUS_SUCCESS || he == hipErrorInvalidDeviceFunction) {
        (void) hipGetLastError();
        if (f16_algo_n_ < kF16AlgoSlots && !use_sgemm_fallback) f16_algo_shape_[f16_algo_n_++] = shape;
        static bool logged_f16_fb = false;
        if (!logged_f16_fb) {
            logged_f16_fb = true;
            std::fprintf(stderr,
                         "prefill gemm: hipBLAS f16 GEMM unavailable (st=%d, hip=%d, N=%lld, K=%lld, T=%lld); "
                         "falling back to hipblasSgemm on FP32 copies (#11654)\n",
                         (int) st, (int) he, (long long) N, (long long) K, (long long) T);
        }
        if (hip_sgemm_copy(X, W, Y, T, N, K, ldy, beta, false)) return;
    }
    ck(st, "cublasGemmEx f16");
#endif
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // STRATA_Q8_INPLACE=1: the matrix holds packed planes, not the GGUF blocks MMQ reads (dequant_f16 reads the planes)
    if (type == 8 && strata::kernels::native_q8_0_is_inplace(W)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    // The row table is read past its end by llama.cpp's MMQ (mul_mat_q: a whole J-column tile from the start of each tile, J up to 128; the stream-k fixup:
    // up to roundup(max_rows, J) from the expert's first row): kRows + the margin of mmq_ids_margin.hpp (max_rows <= kRows), the identity written over all of it.
    // Exact, with only the 256 bytes of the bounds after it, a tile of 112 columns on a full chunk read 384 bytes past the table, 128 past the allocation.
    const size_t ids_rows = (size_t) mmq::mmq_ids_table_rows((uint64_t) kRows, (uint64_t) kRows);
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up(ids_rows * 4);
    if (!mmq_buf_) {
        if (cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), (int64_t) ids_rows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

#if defined(__HIPCC__)
__global__ void f16_to_bf16_inplace_r9700_kernel(uint16_t* __restrict__ p, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        uint2 v = *reinterpret_cast<const uint2*>(p + i);
        auto cvt = [](uint16_t h) -> uint16_t {
            const float f = __half2float(__ushort_as_half(h));
            const uint32_t u = __float_as_uint(f);
            if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) ((u >> 16) | ((u & 0xffffu) ? 1u : 0u));
            return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        };
        const uint16_t b0 = cvt((uint16_t) (v.x & 0xffffu));
        const uint16_t b1 = cvt((uint16_t) (v.x >> 16));
        const uint16_t b2 = cvt((uint16_t) (v.y & 0xffffu));
        const uint16_t b3 = cvt((uint16_t) (v.y >> 16));
        *reinterpret_cast<uint2*>(p + i) = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16),
                                                      (uint32_t) b2 | ((uint32_t) b3 << 16));
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) {
            const float f = __half2float(__ushort_as_half(p[j]));
            const uint32_t u = __float_as_uint(f);
            p[j] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }
}
#endif

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, const uint16_t* X_bf16) {
#ifdef STRATA_USE_HIP
    // S23 (opt-in STRATA_PF_PAD=1, with STRATA_PF_GEMM=1 on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    static const bool pad_on = [] { const char* v = std::getenv("STRATA_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
    // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef STRATA_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy)) return;
#endif
#if !defined(__HIPCC__)
    const bool q8_inplace = (ggml_type == 8) && strata::kernels::native_q8_0_is_inplace(W_blocks);
    if (!q8_inplace &&
        strata::prefill::dense_dp4a::try_run(X, ggml_type, W_blocks, Y, T, N, K, ldy, beta, ldx,
                                             scratch_, scratch_elems_, stream_)) {
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
#endif
#if !defined(__HIPCC__)
    if (ggml_type == 40 && (ldx == 0 || ldx == K) &&
        strata::prefill::dense_fp4_tc::gemm_f16_nvfp4(X, W_blocks, Y, T, N, K, ldy, beta, stream_, 1.0f)) {
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        N * K <= scratch_elems_ && strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        struct DeqCtx {
            int type;
            const void* w;
            int64_t n, k;
            void* st;
            void* side_ready;
            void* side_free;
            bool used_scratch = false;
        } dctx{ggml_type, W_blocks, N, K, stream_, side_scratch_ ? side_ready_[0] : nullptr,
               side_scratch_ ? side_free_[0] : nullptr, false};
        auto deq_fn = [](void* p, uint16_t* dst) -> bool {
            auto* c = static_cast<DeqCtx*>(p);
            if (c->side_ready) (void) cudaStreamWaitEvent((cudaStream_t) c->st, (cudaEvent_t) c->side_ready, 0);
            strata::kernels::dequant_f16(c->type, c->w, 0, c->n, c->k, dst, c->st);
            c->used_scratch = true;
            return true;
        };
        // In-place Q8_0 SoA weights have split qs/d planes, not raw 34B blocks: pass w_type=-8 to skip
        // raw-block direct_dequant_to_mxfp8 and dequant via dequant_f16 (which reads SoA planes directly).
        const int mxfp8_w_type = q8_inplace ? -8 : ggml_type;
        if (ms->init(workspace_, ws_bytes_, vram_reserve_bytes()) &&
            ms->run_16(X, false, W_blocks, mxfp8_w_type, nullptr, false, Y, T, N, K, ldy, beta, (cudaStream_t) stream_,
                       deq_fn, &dctx, scratch_, x_epoch_)) {
            if (dctx.used_scratch && dctx.side_free)
                (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
            return;
        }
        if (dctx.used_scratch && dctx.side_free)
            (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
    }
#ifdef STRATA_RTX30_CUDA
    if ((ldx == 0 || ldx == K) && T >= 64 && N >= 64 && K >= 128) {
        int a86_dev = 0;
        if (cudaGetDevice(&a86_dev) == cudaSuccess && strata::core::rtx30_q4_fast(a86_dev)) {
            // Block-32 Q8_1 dense_i8_tc path with shared Q8_1 activation reuse within the same HC step
            // (STRATA_RTX30_Q4_PF_DENSE_MODE=block32):
            static const bool use_b32 = [] {
                const char* v = std::getenv("STRATA_RTX30_Q4_PF_DENSE_MODE");
                return v != nullptr && std::strcmp(v, "block32") == 0;
            }();
            if (use_b32 && !q8_inplace && strata::kernels::dense_i8_tc_type_ok(ggml_type)) {
                const size_t need_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K);
                constexpr size_t kMaxQ81Cache = 80ull << 20;   // fits T=32K, K=2048 (72 MiB) & T=16K, K=4096 (72 MiB)!
                if (need_bytes > 0 && need_bytes <= kMaxQ81Cache) {
                    const bool hit = (q81_buf_ != nullptr && q81_x_ == X && q81_T_ == T && q81_K_ == K &&
                                      q81_epoch_ == x_epoch_ && q81_stream_ == stream_);
                    bool q81_ok = hit;
                    if (!hit) {
                        if (need_bytes > q81_cap_) {
                            if (q81_buf_) {
                                (void) cudaStreamSynchronize((cudaStream_t) stream_);
                                cudaFree(q81_buf_);
                                q81_buf_ = nullptr;
                                q81_cap_ = 0;
                            }
                            const size_t alloc = (need_bytes + 65535u) & ~(size_t) 65535u;
                            if (cudaMalloc(&q81_buf_, alloc) == cudaSuccess) {
                                q81_cap_ = alloc;
                            } else {
                                (void) cudaGetLastError();
                            }
                        }
                        if (q81_buf_ != nullptr && q81_cap_ >= need_bytes) {
                            const auto qst = strata::kernels::dense_i8_tc_prefill_quantize_x(
                                X, T, K, q81_buf_, q81_cap_, stream_);
                            if (qst == strata::kernels::DenseI8PrefillStatus::Submitted) {
                                q81_x_ = X;
                                q81_T_ = T;
                                q81_K_ = K;
                                q81_epoch_ = x_epoch_;
                                q81_stream_ = stream_;
                                q81_ok = true;
                            } else if (qst == strata::kernels::DenseI8PrefillStatus::CudaError) {
                                std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_quantize_x CUDA launch error\n");
                                std::exit(1);
                            }
                        }
                    }
                    if (q81_ok) {
                        const auto st = strata::kernels::dense_i8_tc_prefill_from_q8(
                            q81_buf_, ggml_type, W_blocks, Y, T, N, K, ldy > 0 ? ldy : N, beta, stream_);
                        if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
                        if (st == strata::kernels::DenseI8PrefillStatus::CudaError) {
                            std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_from_q8 CUDA launch error\n");
                            std::exit(1);
                        }
                    }
                }
                const size_t scratch_bytes = scratch_elems_ > 0 ? (size_t) scratch_elems_ * sizeof(uint16_t) : 0u;
                if (need_bytes > 0 && scratch_bytes >= need_bytes) {
                    if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                    const auto st = strata::kernels::dense_i8_tc_prefill_ex(
                        X, ggml_type, W_blocks, Y, T, N, K, ldy > 0 ? ldy : N, beta,
                        scratch_, scratch_bytes, stream_);
                    if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
                    if (st == strata::kernels::DenseI8PrefillStatus::CudaError) {
                        std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_ex CUDA launch error\n");
                        std::exit(1);
                    }
                }
            }
            if (strata::prefill::ampere_i8::enabled_for_device(a86_dev)) {
                auto* as = static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
                if (as == nullptr) {
                    as = new strata::prefill::ampere_i8::State();
                    ampere_i8_state_ = as;
                }
                if (as->init(workspace_, ws_bytes_)) {
                    const auto dm = strata::prefill::ampere_i8::parse_dense_mode();
                    bool ok = false;
                    if (dm == strata::prefill::ampere_i8::DenseMode::Int8 ||
                        dm == strata::prefill::ampere_i8::DenseMode::Hybrid) {
#ifdef STRATA_Q4_LITE
                        const int8_t* cw_i8 = nullptr;
                        const float* cw_sc = nullptr;
                        if (strata::prefill::ampere_i8::k_group_size() <= 0 &&
                            as->lookup_wcache(W_blocks, ggml_type, N, K, cw_i8, cw_sc)) {
                            ok = as->run_i8(X, false, x_epoch_, nullptr, nullptr, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_, W_blocks, ggml_type);
                        } else if (ggml_type == 8 && !q8_inplace && (K & 31) == 0 && ((uintptr_t) W_blocks & 1u) == 0) {
                            ok = as->run_i8(X, false, x_epoch_, W_blocks, nullptr, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_, W_blocks, ggml_type);
                        } else if (N * K <= scratch_elems_) {
                            if (side_scratch_)
                                (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                            strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                            ok = as->run_i8(X, false, x_epoch_, nullptr, scratch_, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_, W_blocks, ggml_type);
                            if (side_scratch_)
                                (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                        }
#else
                        if (ggml_type == 8 && !q8_inplace && (K & 31) == 0 && ((uintptr_t) W_blocks & 1u) == 0) {
                            ok = as->run_i8(X, false, x_epoch_, W_blocks, nullptr, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                        } else if (N * K <= scratch_elems_) {
                            if (side_scratch_)
                                (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                            strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                            ok = as->run_i8(X, false, x_epoch_, nullptr, scratch_, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                            if (side_scratch_)
                                (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                        }
#endif
                    } else if (dm == strata::prefill::ampere_i8::DenseMode::F16Acc && N * K <= scratch_elems_) {
                        if (side_scratch_)
                            (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                        ok = as->run_f16acc((cublasHandle_t) handle_, X, false, scratch_, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                        if (side_scratch_)
                            (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    }
                    if (ok) return;
                }
            }
        }
    }
#endif  // STRATA_RTX30_CUDA
#endif
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    static const int w8a8_mode = [] {
        const char* v = std::getenv("STRATA_PF_GEMM_W8A8");
        return v ? std::atoi(v) : 0;
    }();
    if (w8a8_mode > 0 && beta == 0.0f && (ldx == 0 || ldx == K) && T >= 16 && N > 0 && K > 0 &&
        (N & 3) == 0 && (K & 3) == 0 && (ldy <= 0 || ((ldy & 3) == 0 && ldy <= INT_MAX)) &&
        T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        scratch_ != nullptr && handle_ != nullptr && w8a8_arch_ok() &&
        (((uintptr_t) X | (uintptr_t) Y | (uintptr_t) scratch_) & 15u) == 0) {
        const size_t scr_bytes = (size_t) scratch_elems_ * sizeof(uint16_t);
        const size_t f16_bytes = (size_t) N * (size_t) K * sizeof(uint16_t);
        const size_t wi8_bytes = (((size_t) N * (size_t) K + 255u) & ~size_t(255u));
        const size_t wsc_bytes = (((size_t) N * sizeof(float) + 255u) & ~size_t(255u));
        const size_t x_i8_bytes = (((size_t) T * (size_t) K + 255u) & ~size_t(255u));
        const size_t x_s_bytes = (((size_t) T * sizeof(float) + 255u) & ~size_t(255u));
        const size_t x_need = x_i8_bytes + x_s_bytes;

        // Persistent row-scaled W8A8 dense weight cache (default ON when VRAM headroom >= 3 GiB, opt-out STRATA_PF_W8A8_CACHE=0).
        if (w8a8_budget_ < 0) {
            const char* ce = std::getenv("STRATA_PF_W8A8_CACHE");
            if (ce != nullptr && ce[0] == '0') {
                w8a8_budget_ = 0;
            } else if (const char* mb = std::getenv("STRATA_PF_W8A8_CACHE_MIB"); mb != nullptr && mb[0] != '\0') {
                w8a8_budget_ = std::max<int64_t>(0, std::atoll(mb)) << 20;
            } else {
                w8a8_budget_ = 3ll << 30;   // 3 GiB cap (entire Qwen4-35B-A3B dense trunk is ~1.3 GiB in INT8)
            }
        }
        const int8_t* wi8_cached = nullptr;
        const float* wsc_cached = nullptr;
        if (w8a8_budget_ > 0 && W_blocks != nullptr) {
            for (const W8A8Entry& e : w8a8_) {
                if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) {
                    wi8_cached = e.wi8;
                    wsc_cached = e.wsc;
                    break;
                }
            }
            if (wi8_cached == nullptr && f16_bytes <= scr_bytes) {
                const size_t entry_bytes = wi8_bytes + wsc_bytes;
                size_t free_vram = 0, total_vram = 0;
#if defined(STRATA_Q4_LITE) && defined(_WIN32)
                // #12836: keep 4 GiB headroom on Windows WDDM so persistent W8A8 weight cache never pushes WDDM into paging mid-prefill.
                const int64_t reserve = std::max<int64_t>(4ll << 30, (int64_t) vram_reserve_bytes());
#else
                const int64_t reserve = std::max<int64_t>(3ll << 30, (int64_t) vram_reserve_bytes());
#endif
                if (w8a8_used_ + (int64_t) entry_bytes <= w8a8_budget_ &&
                    cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                    free_vram > entry_bytes + (size_t) reserve) {
                    int8_t* buf = nullptr;
                    if (cudaMalloc((void**) &buf, entry_bytes) == cudaSuccess) {
                        float* sc = reinterpret_cast<float*>(buf + wi8_bytes);
                        if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                        quant_f16_to_i8_rows_kernel<<<(unsigned) N, 256, 0, (cudaStream_t) stream_>>>(
                            reinterpret_cast<const __half*>(scratch_), buf, sc, N, K);
                        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                        if (cudaGetLastError() == cudaSuccess) {
                            w8a8_.push_back({W_blocks, ggml_type, N, K, buf, sc, entry_bytes});
                            w8a8_used_ += (int64_t) entry_bytes;
                            wi8_cached = buf;
                            wsc_cached = sc;
                            if (!w8a8_logged_) {
                                w8a8_logged_ = true;
                                std::fprintf(stderr, "prefill gemm: persistent row-scaled W8A8 dense weight cache active "
                                                     "(budget %lld MiB, reserve %lld MiB)\n",
                                             (long long) (w8a8_budget_ >> 20), (long long) (reserve >> 20));
                            }
                        } else {
                            (void) cudaFree(buf);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }

        // Shared X_i8 activation cache across projections within the same HC step (invalidated by invalidate_x_cache()).
        int8_t* x_i8_ptr = nullptr;
        float* x_sc_ptr = nullptr;
        constexpr size_t kMaxW8A8XCache = 48ull << 20;
        if (x_need <= kMaxW8A8XCache) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
            const uint64_t cur_epoch = x_epoch_;
#else
            const uint64_t cur_epoch = 0;
#endif
            const bool x_hit = (cur_epoch != 0 && w8a8_x_buf_ != nullptr && w8a8_x_ptr_ == X &&
                                w8a8_x_T_ == T && w8a8_x_K_ == K && w8a8_x_epoch_ == cur_epoch &&
                                w8a8_x_stream_ == stream_);
            if (x_hit) {
                x_i8_ptr = static_cast<int8_t*>(w8a8_x_buf_);
                x_sc_ptr = reinterpret_cast<float*>(static_cast<uint8_t*>(w8a8_x_buf_) + x_i8_bytes);
            } else if (cur_epoch != 0) {
                if (x_need > w8a8_x_cap_) {
#ifdef STRATA_Q4_LITE
                    // #12836: never call cudaStreamSynchronize + cudaFree + cudaMalloc mid-prefill once w8a8_x_buf_ is allocated
                    // (can deadlock/stall Windows WDDM when m.copy & side_stream_ are active). Pre-size initial alloc to >= 16 MiB
                    // (covers T<=4096, K<=4096) with VRAM headroom check; larger rare shapes fall back cleanly to scratch_.
                    if (w8a8_x_buf_ == nullptr) {
                        const size_t alloc = std::max<size_t>((x_need + 65535u) & ~size_t(65535u), (16ull << 20) + 65536u);
                        size_t xf = 0, xt = 0;
                        const size_t x_res = std::max<size_t>(2ull << 30, (size_t) vram_reserve_bytes());
                        if (cudaMemGetInfo(&xf, &xt) == cudaSuccess && xf > alloc + x_res &&
                            cudaMalloc(&w8a8_x_buf_, alloc) == cudaSuccess) {
                            w8a8_x_cap_ = alloc;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
#else
                    if (w8a8_x_buf_) {
                        (void) cudaStreamSynchronize((cudaStream_t) stream_);
                        (void) cudaFree(w8a8_x_buf_);
                        w8a8_x_buf_ = nullptr;
                        w8a8_x_cap_ = 0;
                    }
                    const size_t alloc = (x_need + 65535u) & ~size_t(65535u);
                    if (cudaMalloc(&w8a8_x_buf_, alloc) == cudaSuccess) {
                        w8a8_x_cap_ = alloc;
                    } else {
                        (void) cudaGetLastError();
                    }
#endif
                }
                if (w8a8_x_buf_ != nullptr && w8a8_x_cap_ >= x_need) {
                    x_i8_ptr = static_cast<int8_t*>(w8a8_x_buf_);
                    x_sc_ptr = reinterpret_cast<float*>(static_cast<uint8_t*>(w8a8_x_buf_) + x_i8_bytes);
                    quant_f16_to_i8_rows_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(
                        reinterpret_cast<const __half*>(X), x_i8_ptr, x_sc_ptr, T, K);
                    if (cudaGetLastError() == cudaSuccess) {
                        w8a8_x_ptr_ = X;
                        w8a8_x_T_ = T;
                        w8a8_x_K_ = K;
                        w8a8_x_epoch_ = cur_epoch;
                        w8a8_x_stream_ = stream_;
                    } else {
                        x_i8_ptr = nullptr;
                        x_sc_ptr = nullptr;
                    }
                }
            }
        }

        if (wi8_cached != nullptr && wsc_cached != nullptr) {
            bool ok = false;
            if (x_i8_ptr != nullptr && x_sc_ptr != nullptr) {
                ok = run_w8a8_f16_prequant((cublasHandle_t) handle_, (cudaStream_t) stream_, x_i8_ptr, x_sc_ptr,
                                           wi8_cached, wsc_cached, Y, T, N, K, ldy);
            } else if (x_need <= scr_bytes) {
                if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                ok = run_w8a8_f16((cublasHandle_t) handle_, (cudaStream_t) stream_, X, wi8_cached, wsc_cached,
                                  Y, T, N, K, ldy, scratch_, scr_bytes);
                if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            }
            if (ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=%d, "
                                         "per-row symmetric INT8, cached weights + shared X_i8)\n", w8a8_mode);
                }
                return;
            }
        }
        if (f16_bytes <= scr_bytes && wi8_bytes + wsc_bytes + x_need <= scr_bytes &&
            f16_bytes + wi8_bytes + wsc_bytes <= scr_bytes) {
            if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
            uint8_t* base = reinterpret_cast<uint8_t*>(scratch_);
            uint16_t* wf16 = reinterpret_cast<uint16_t*>(base + wi8_bytes + wsc_bytes);
            int8_t* wi8 = reinterpret_cast<int8_t*>(base);
            float* wsc = reinterpret_cast<float*>(base + wi8_bytes);
            strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, wf16, stream_);
            quant_f16_to_i8_rows_kernel<<<(unsigned) N, 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(wf16), wi8, wsc, N, K);
            const bool ok = cudaGetLastError() == cudaSuccess &&
                            ((x_i8_ptr != nullptr && x_sc_ptr != nullptr)
                                 ? run_w8a8_f16_prequant((cublasHandle_t) handle_, (cudaStream_t) stream_, x_i8_ptr,
                                                         x_sc_ptr, wi8, wsc, Y, T, N, K, ldy)
                                 : run_w8a8_f16((cublasHandle_t) handle_, (cudaStream_t) stream_, X, wi8, wsc, Y, T, N,
                                                K, ldy, wf16, scr_bytes - wi8_bytes - wsc_bytes));
            if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            if (ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=%d, "
                                         "per-row symmetric INT8, not bit-exact to FP16)\n", w8a8_mode);
                }
                return;
            }
        }
    }
#endif
#if !defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // R9700 (gfx1201, STRATA_R9700_Q4=1): unlock bit-exact FP16 dense weight cache (keeps >= 4 GiB free VRAM for 128K KV/verify!).
#if defined(STRATA_USE_HIP)
    int r97_w16_dev = 0;
    const bool r97_w16_on = (cudaGetDevice(&r97_w16_dev) == cudaSuccess) &&
                            strata::core::r9700_pf_active(r97_w16_dev) &&
                            strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_CACHE", true);
    if (r97_w16_on) {
        if (w16_budget_ < 0) {
            w16_budget_ = 6ll << 30;
            w16_reserve_ = 4ll << 30;
        }
#if !defined(STRATA_Q4_LITE)
    } else if (w16_budget_ < 0) {
        w16_budget_ = 0;
#endif
    }
#endif
    // The FP16 weight kept on the device after its first dequant.  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
#if defined(__HIPCC__)
            const bool r97_w16 = strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_CACHE", true);
            w16_budget_ = (w16_auto_default_().load() || r97_w16) ? (16ll << 30) : 0;
#ifdef STRATA_RTX30_CUDA
            w16_reserve_ = kW16AutoReserve;
#endif  // STRATA_RTX30_CUDA
#else
#ifdef STRATA_RTX30_CUDA
            int rtx30_dev = 0;
            const bool rtx30_w16 = (cudaGetDevice(&rtx30_dev) == cudaSuccess) &&
                                   strata::core::rtx30_q4_active(rtx30_dev);
            if (w16_auto_default_().load()) {
                w16_budget_ = 16ll << 30;
                w16_reserve_ = kW16AutoReserve;
            } else if (rtx30_w16) {
                // Bit-exact FP16 dense weight cache on sm_86 when free VRAM stays >= 3 GiB (zero stolen expert slots).
                w16_budget_ = 6ll << 30;
                w16_reserve_ = 3ll << 30;
            } else {
                w16_budget_ = 0;
                w16_reserve_ = kW16AutoReserve;
            }
#else  // not STRATA_RTX30_CUDA: the base text
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
#endif  // STRATA_RTX30_CUDA
#endif
#ifdef STRATA_RTX30_CUDA
#else  // not STRATA_RTX30_CUDA: the base text
            w16_reserve_ = kW16AutoReserve;
#endif  // STRATA_RTX30_CUDA
        }
    }
#ifdef STRATA_RTX30_CUDA
#if defined(__HIPCC__)
    const bool w16_fits = true;   // the scratch-size condition below is an RTX 30 (STRATA_RTX30_Q4) rule only: every other path keeps its old condition
#else
    const bool w16_fits = !strata::core::rtx30_q4_active() || N * K <= scratch_elems_;
#endif
    if (w16_budget_ > 0 && !side_scratch_ && w16_fits) {
#else  // not STRATA_RTX30_CUDA: the base text
    if (w16_budget_ > 0 && !side_scratch_) {
#endif  // STRATA_RTX30_CUDA
        const int64_t bytes = N * K * 2;
#if defined(__HIPCC__)
        static const bool r97_w16_bf16_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
        const bool want_bf16 = (X_bf16 != nullptr) && !f16_io_ && (ldx <= K) && r97_w16_bf16_sub && strata::core::r9700_pf_fast();
#else
        const bool want_bf16 = false;
#endif
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K && e.is_bf16 == want_bf16) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            const bool got_mem = (cudaMemGetInfo(&fb, &tb) == cudaSuccess);
#if defined(STRATA_Q4_LITE) && defined(__HIPCC__)
            // 16 GB AMD cards: cap the built-in w16 floor at 1 GiB so --vram-reserve-mib governs headroom
            // instead of a 3-4 GiB R9700 reserve starving the FP16 dense cache (#12248/#12285).
            const int64_t base_w16_res = (got_mem && tb > 0 && tb <= (size_t(18) << 30))
                                             ? std::min<int64_t>(w16_reserve_, 1ll << 30)
                                             : w16_reserve_;
            const int64_t eff_w16_reserve = std::max<int64_t>(base_w16_res, (int64_t) vram_reserve_bytes());
#else
            const int64_t eff_w16_reserve = std::max<int64_t>(w16_reserve_, (int64_t) vram_reserve_bytes());
#endif
            if (got_mem && fb > (size_t) bytes + (size_t) eff_w16_reserve &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
#if defined(__HIPCC__)
                if (want_bf16) {
                    const int64_t ne = N * K;
                    f16_to_bf16_inplace_r9700_kernel<<<(unsigned) (((ne + 3) / 4 + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(cw, ne);
                }
#endif
                w16_.push_back({W_blocks, ggml_type, N, K, cw, want_bf16});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (eff_w16_reserve >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            if (want_bf16) bf16(X_bf16, cw, Y, T, N, K, ldy, beta);
            else f16_impl(X, cw, Y, T, N, K, ldy, beta, true);
            return;
        }
    }
#endif
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16_impl(X, scratch_, Y + r0, T, n, K, ldy, beta, true);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        void* const ss = side_stream_override_ != nullptr ? side_stream_override_ : side_stream_;
        (void) cudaStreamWaitEvent((cudaStream_t) ss, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, ss);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) ss);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16_impl(X, s, Y, T, N, K, ldy, beta, true);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16_impl(X, scratch_, Y, T, N, K, ldy, beta, true);
}

bool Gemm::bf16_cat2(const uint16_t* X, const uint16_t* W1, const uint16_t* W2, float* Y,
                     int64_t T, int64_t N1, int64_t N2, int64_t K) {
#if defined(__HIPCC__)
    static const bool on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_FUSE_CAT", true);
    if (!on || f16_io_ || !X || !W1 || !W2 || !strata::core::r9700_pf_fast()) return false;
    uint16_t* cw = nullptr;
    for (const WCatEntry& e : wcat_)
        if (e.p1 == W1 && e.p2 == W2 && e.p3 == nullptr && e.t1 == -1 && e.t2 == -1 && e.n1 == N1 && e.n2 == N2 && e.k == K) { cw = e.d; break; }
    if (cw == nullptr) {
        const size_t b1 = (size_t) N1 * (size_t) K * 2, b2 = (size_t) N2 * (size_t) K * 2;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb <= b1 + b2 + (4ull << 30)) return false;
        if (cudaMalloc((void**) &cw, b1 + b2) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        (void) cudaMemcpyAsync(cw, W1, b1, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
        (void) cudaMemcpyAsync(cw + N1 * K, W2, b2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
        wcat_.push_back({W1, W2, -1, -1, N1, N2, K, cw});
    }
    bf16(X, cw, Y, T, N1 + N2, K);
    return true;
#else
    (void) X; (void) W1; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
#endif
}

bool Gemm::native_bf16_cat2(const uint16_t* X_bf16, int t1, const void* W1, int t2, const void* W2, float* Y,
                            int64_t T, int64_t N1, int64_t N2, int64_t K) {
#if defined(__HIPCC__)
    static const bool on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_FUSE_CAT", true);
    static const bool wbf = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (!on || !wbf || f16_io_ || !X_bf16 || !W1 || !W2 || !strata::core::r9700_pf_fast()) return false;
    uint16_t* cw = nullptr;
    for (const WCatEntry& e : wcat_)
        if (e.p1 == W1 && e.p2 == W2 && e.p3 == nullptr && e.t1 == t1 && e.t2 == t2 && e.n1 == N1 && e.n2 == N2 && e.k == K) { cw = e.d; break; }
    if (cw == nullptr) {
        const size_t bytes = (size_t) (N1 + N2) * (size_t) K * 2;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb <= bytes + (4ull << 30)) return false;
        if (cudaMalloc((void**) &cw, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        strata::kernels::dequant_f16(t1, W1, 0, N1, K, cw, stream_);
        strata::kernels::dequant_f16(t2, W2, 0, N2, K, cw + N1 * K, stream_);
        const int64_t ne = (N1 + N2) * K;
        f16_to_bf16_inplace_r9700_kernel<<<(unsigned) (((ne + 3) / 4 + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(cw, ne);
        wcat_.push_back({W1, W2, t1, t2, N1, N2, K, cw});
    }
    bf16(X_bf16, cw, Y, T, N1 + N2, K);
    return true;
#else
    (void) X_bf16; (void) t1; (void) W1; (void) t2; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
#endif
}

bool Gemm::native_bf16_cat_rsh(const uint16_t* X_bf16, const uint16_t* W_route, int t_g, const void* W_gate,
                               int t_u, const void* W_up, const uint16_t* W_sg, float* Y,
                               int64_t T, int64_t N_route, int64_t N_ff, int64_t N_sg_pad, int64_t K) {
#if defined(__HIPCC__)
    static const bool on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_FUSE_CAT", true);
    static const bool wbf = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (!on || !wbf || f16_io_ || !X_bf16 || !W_route || !W_gate || !W_up || (N_sg_pad > 0 && !W_sg) ||
        !strata::core::r9700_pf_fast())
        return false;
    const int64_t N_tot = N_route + 2 * N_ff + N_sg_pad;
    uint16_t* cw = nullptr;
    for (const WCatEntry& e : wcat_)
        if (e.p1 == W_route && e.p2 == W_gate && e.p3 == W_up && e.p4 == W_sg &&
            e.t1 == t_g && e.t2 == t_u && e.n1 == N_route && e.n2 == N_ff && e.n3 == N_sg_pad && e.k == K) {
            cw = e.d;
            break;
        }
    if (cw == nullptr) {
        const size_t bytes = (size_t) N_tot * (size_t) K * 2;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb <= bytes + (4ull << 30)) return false;
        if (cudaMalloc((void**) &cw, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        // [0, N_route): W_route (already BF16)
        (void) cudaMemcpyAsync(cw, W_route, (size_t) N_route * (size_t) K * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
        // [N_route, N_route + 2*N_ff): dequant F16 -> BF16 in-place
        uint16_t* sh_dst = cw + N_route * K;
        strata::kernels::dequant_f16(t_g, W_gate, 0, N_ff, K, sh_dst, stream_);
        strata::kernels::dequant_f16(t_u, W_up, 0, N_ff, K, sh_dst + N_ff * K, stream_);
        const int64_t ne_sh = 2 * N_ff * K;
        f16_to_bf16_inplace_r9700_kernel<<<(unsigned) (((ne_sh + 3) / 4 + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(sh_dst, ne_sh);
        // [N_route + 2*N_ff, N_tot): row 0 = W_sg (BF16), remaining rows = 0
        if (N_sg_pad > 0) {
            uint16_t* sg_dst = cw + (N_route + 2 * N_ff) * K;
            (void) cudaMemcpyAsync(sg_dst, W_sg, (size_t) K * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
            if (N_sg_pad > 1)
                (void) cudaMemsetAsync(sg_dst + K, 0, (size_t) (N_sg_pad - 1) * (size_t) K * 2, (cudaStream_t) stream_);
        }
        wcat_.push_back({W_route, W_gate, t_g, t_u, N_route, N_ff, K, cw, W_up, W_sg, N_sg_pad, 0});
    }
    bf16(X_bf16, cw, Y, T, N_tot, K);
    return true;
#else
    (void) X_bf16; (void) W_route; (void) t_g; (void) W_gate; (void) t_u; (void) W_up; (void) W_sg;
    (void) Y; (void) T; (void) N_route; (void) N_ff; (void) N_sg_pad; (void) K;
    return false;
#endif
}

bool Gemm::bf16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__)
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y_bf16 || f16_io_ || !strata::core::r9700_pf_fast()) return false;
#if defined(STRATA_HIPBLASLT_AVAILABLE)   // try_hipblaslt_bf16_out is compiled only with hipBLASLt (see the guard above)
    if (try_hipblaslt_bf16_out(hipblaslt_state_, X, W, Y_bf16, T, N, K, stream_)) return true;
#endif
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                     CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) K, &beta, Y_bf16, CUDA_R_16BF, (int) N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    STRATA_ABSORB_HIPBLAS_STICKY("bf16_out");
    return false;
#else
    (void) X; (void) W; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
#endif
}

bool Gemm::native_bf16_out(const uint16_t* X_bf16, int ggml_type, const void* W_blocks, uint16_t* Y_bf16,
                           int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__)
    static const bool wbf = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (!wbf || f16_io_ || !X_bf16 || !W_blocks || !Y_bf16 || !strata::core::r9700_pf_fast()) return false;
    uint16_t* cw = nullptr;
    for (const auto& e : w16_) {
        if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K && e.is_bf16) { cw = e.d; break; }
    }
    if (cw == nullptr && w16_budget_ != 0) {
        const int64_t bytes = N * K * 2;
        if (w16_budget_ < 0 || w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            const bool got_mem = (cudaMemGetInfo(&fb, &tb) == cudaSuccess);
#if defined(STRATA_Q4_LITE) && defined(__HIPCC__)
            const int64_t base_w16_res = (got_mem && tb > 0 && tb <= (size_t(18) << 30))
                                             ? std::min<int64_t>(w16_reserve_, 1ll << 30)
                                             : w16_reserve_;
            const int64_t eff_w16_reserve = std::max<int64_t>(base_w16_res, (int64_t) vram_reserve_bytes());
#else
            const int64_t eff_w16_reserve = std::max<int64_t>(w16_reserve_, (int64_t) vram_reserve_bytes());
#endif
            if (got_mem && fb > (size_t) bytes + (size_t) eff_w16_reserve &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                const int64_t ne = N * K;
                f16_to_bf16_inplace_r9700_kernel<<<(unsigned) (((ne + 3) / 4 + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(cw, ne);
                w16_.push_back({W_blocks, ggml_type, N, K, cw, true});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
            }
        }
    }
    if (cw == nullptr) return false;
    return bf16_out(X_bf16, cw, Y_bf16, T, N, K);
#else
    (void) X_bf16; (void) ggml_type; (void) W_blocks; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
#endif
}

bool Gemm::w16_bf16_cached(const void* p1, const void* p2, const void* p3) const {
#if defined(__HIPCC__)
    static const bool wbf = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (!wbf || f16_io_ || !strata::core::r9700_pf_fast()) return false;
    auto has_one = [&](const void* ptr) -> bool {
        if (ptr == nullptr) return true;
        for (const W16Entry& e : w16_)
            if (e.p == ptr && e.is_bf16) return true;
        for (const WCatEntry& e : wcat_)
            if (e.p1 == ptr || e.p2 == ptr || e.p3 == ptr) return true;
        return false;
    };
    return has_one(p1) && has_one(p2) && has_one(p3);
#else
    (void) p1; (void) p2; (void) p3;
    return false;
#endif
}

}  // namespace strata::prefill
