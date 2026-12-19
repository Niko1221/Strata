// src/q4lite/q4_gdn_wmma.cu - the chunked GDN prompt scan on the HIP matrix cores (gfx11 WMMA and gfx12 WMMA), for the Qwen4 pairing.  The kernels are src/prefill/kernels.cu's gfx11 chunked-GDN kernels
// (q4_gdn_wmma_g11.inc) and src/prefill/gdn_wmma12.inc (q4_gdn_wmma_g12.inc), copied with the key-head pairing vh / VPK; FP16 operands, FP32 accumulation and state, the output norm and the z gate fused,
// the result written as FP16 (y16) and widened to the FP32 y that the output projection reads.  HIP only: the CUDA build gets the stub.
#include "q4_gdn_tc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <cuda_fp16.h>

#include "strata/core/geometry.hpp"

namespace strata::q4lite {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int64_t CONV_TILE = 64;   // (only the fused-conv kernel of the gfx12 include uses it; not launched here)
#define Q4_GDN_VH(qh, j) ((qh) * (HV / HK) + (j))   // Qwen4 (HF order): the value heads of key head qh are qh * VPK .. qh * VPK + VPK - 1
#define Q4_GDN_QH(vh) ((vh) / (HV / HK))
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }   // as src/prefill/kernels.cu
#include "q4_gdn_wmma_g11.inc"
#include "q4_gdn_wmma_g12.inc"

__global__ void k_h16_to_f32(const uint16_t* __restrict__ y16, float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__ushort_as_half(y16[i]));
}

}  // namespace

bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* scratch, int64_t T, float* y, cudaStream_t s) {
    constexpr int64_t kMinT = 64;
    constexpr size_t kVal = static_cast<size_t>(HV) * S;   // value_dim; the y16 rows are kVal halves (a multiple of 8)
    if (T < kMinT) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const bool g11 = std::strncmp(p.gcnArchName, "gfx11", 5) == 0, g12 = std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
    if (!g11 && !g12) return false;
    // scratch (the caller's oc buffer: max_n * value_dim floats = max_n * 16 KiB): T and P of every chunk at the start (T * 2 KiB at HV = 32), the FP16 output after the first T * 8 KiB
    unsigned char* base = static_cast<unsigned char*>(scratch);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(T) * kVal * 2);
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t ld16 = static_cast<int64_t>(kVal);
    if (g12) {
        gdn_w12_prep_kernel<false><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    } else {
        gdn_wmma_prep_kernel<<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h, gate, beta, tp, T);
        gdn_wmma_scan_kernel<<<HV, GW_NW * 32, 0, s>>>(state, h, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    }
    const size_t n = static_cast<size_t>(T) * kVal;
    k_h16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(y16, y, n);
    return true;
}

bool gdn_wmma_scan_y16_r9700(float* state, const float* hist, const float* qkv, const float* conv_w, const float* h_f32, const float* gate, const float* beta, const float* z, const float* gamma,
                             float eps, void* h_scratch, void* oc_scratch, int64_t T, bool use_h16, const uint16_t*& y16_out, cudaStream_t s) {
    y16_out = nullptr;
    constexpr int64_t kMinT = 64;
    constexpr size_t kVal = static_cast<size_t>(HV) * S;
    if (T < kMinT) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    if (std::strncmp(p.gcnArchName, "gfx12", 5) != 0) return false;
    unsigned char* base = static_cast<unsigned char*>(oc_scratch);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(T) * kVal * 2);
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t ld16 = static_cast<int64_t>(kVal);
    if (use_h16) {
        _Float16* hh = reinterpret_cast<_Float16*>(h_scratch);
        const dim3 cg(static_cast<unsigned>(C / 128), static_cast<unsigned>((T + CONV_TILE - 1) / CONV_TILE));
        gdn_conv_l2_h16_kernel<<<cg, 128, 0, s>>>(hist, qkv, conv_w, hh, T, eps);
        gdn_w12_prep_kernel<true><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(nullptr, hh, gate, beta, tp, T);
        gdn_w12_scan_kernel<true, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, hh, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    } else {
        gdn_w12_prep_kernel<false><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h_f32, nullptr, gate, beta, tp, T);
        gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32, 0, s>>>(state, h_f32, nullptr, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    }
    y16_out = y16;
    return true;
}

}  // namespace strata::q4lite
#else
namespace strata::q4lite {
bool gdn_wmma_scan(float*, const float*, const float*, const float*, const float*, const float*, float, void*, int64_t, float*, cudaStream_t) { return false; }
bool gdn_wmma_scan_y16_r9700(float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float, void*, void*, int64_t, bool, const uint16_t*&, cudaStream_t) { return false; }
}  // namespace strata::q4lite
#endif
