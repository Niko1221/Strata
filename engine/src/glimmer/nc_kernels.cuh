#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Cleanroom DP4A intrinsic: hardware __dp4a on SM61+, exact 4-byte software dot otherwise.
__device__ __forceinline__ int glimmer_dp4a_impl(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

#ifndef GLIMMER_DP4A
#define GLIMMER_DP4A(a, b, c) ::strata::nemochonk::glimmer_dp4a_impl((a), (b), (c))
#endif

enum class NcQuantType : uint8_t {
    BF16      = 0,
    FP8_B32   = 1,
    F32       = 2,
    F16       = 3,
    Q8_0      = 4,   // 32 elems, 34 B
    Q3_K      = 5,   // 256 elems, 110 B
    Q4_K      = 6,   // 256 elems, 144 B
    Q5_K      = 7,   // 256 elems, 176 B
    Q6_K      = 8,   // 256 elems, 210 B
    MXFP4_OCP = 9,
    MXFP4_BLK = 10,  // GGUF type 39: 32 elems, 17 B
    S4_K      = 11,
    S3_K      = 12,
    S2_K      = 13,
    IQ2_XXS   = 14,  // 256 elems, 66 B
    IQ2_XS    = 15,  // 256 elems, 74 B
    IQ3_XXS   = 16,  // 256 elems, 98 B
    Q2_K      = 17,  // 256 elems, 84 B
    IQ1_S     = 18,  // 256 elems, 50 B
    IQ4_NL    = 19,  // 32 elems, 18 B
    IQ3_S     = 20,  // 256 elems, 110 B
    IQ2_S     = 21,  // 256 elems, 82 B
    IQ4_XS    = 22,  // 256 elems, 136 B
    IQ1_M     = 23,  // 256 elems, 56 B
    Q4_0      = 24,  // 32 elems, 18 B
    Q4_1      = 25,  // 32 elems, 20 B
    Q5_0      = 26,  // 32 elems, 22 B
    Q5_1      = 27,  // 32 elems, 24 B
    S8_K      = 28,
    S6_K      = 29,
    S2_E8P    = 30,
    Q2_0      = 31,  // 64 elems, 18 B (GGUF type 42)
    NVFP4     = 32,  // 64 elems, 36 B (GGUF type 40: 4 x 16-elem UE4M3 + E2M1)
    UNKNOWN   = 255
};

inline bool nc_qtype_from_gguf(uint32_t qid, NcQuantType& out) noexcept {
    switch (qid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 2:  out = NcQuantType::Q4_0;      return true;
        case 3:  out = NcQuantType::Q4_1;      return true;
        case 6:  out = NcQuantType::Q5_0;      return true;
        case 7:  out = NcQuantType::Q5_1;      return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 10: out = NcQuantType::Q2_K;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 16: out = NcQuantType::IQ2_XXS;   return true;
        case 17: out = NcQuantType::IQ2_XS;    return true;
        case 18: out = NcQuantType::IQ3_XXS;   return true;
        case 19: out = NcQuantType::IQ1_S;     return true;
        case 20: out = NcQuantType::IQ4_NL;    return true;
        case 21: out = NcQuantType::IQ3_S;     return true;
        case 22: out = NcQuantType::IQ2_S;     return true;
        case 23: out = NcQuantType::IQ4_XS;    return true;
        case 29: out = NcQuantType::IQ1_M;     return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        case 40: out = NcQuantType::NVFP4;     return true;
        case 42: out = NcQuantType::Q2_0;      return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

__host__ __device__ inline size_t glimmer_qtype_row_bytes(int qtype, int K) noexcept {
    if (K <= 0) return 0;
    switch (qtype) {
        case 0:  return static_cast<size_t>(K) * 4u;
        case 1:  return static_cast<size_t>(K) * 2u;
        case 30: return static_cast<size_t>(K) * 2u;
        case 2:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;   // Q4_0
        case 3:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 20u;   // Q4_1
        case 6:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 22u;   // Q5_0
        case 7:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 24u;   // Q5_1
        case 8:  return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 34u;   // Q8_0
        case 10: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 84u;   // Q2_K
        case 11: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;  // Q3_K
        case 12: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 144u;  // Q4_K
        case 13: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 176u;  // Q5_K
        case 14: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 210u;  // Q6_K
        case 16: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 66u;   // IQ2_XXS
        case 17: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 74u;   // IQ2_XS
        case 18: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 98u;   // IQ3_XXS
        case 19: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 50u;   // IQ1_S
        case 20: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 18u;   // IQ4_NL
        case 21: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 110u;  // IQ3_S
        case 22: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 82u;   // IQ2_S
        case 23: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 136u;  // IQ4_XS
        case 29: return (K & 255) ? 0u : static_cast<size_t>(K >> 8) * 56u;   // IQ1_M
        case 39: return (K & 31)  ? 0u : static_cast<size_t>(K >> 5) * 17u;   // MXFP4_BLK
        case 40: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 36u;   // NVFP4
        case 42: return (K & 63)  ? 0u : static_cast<size_t>(K >> 6) * 18u;   // Q2_0
        default: return 0u;
    }
}

inline int nc_device_sm_version(int dev_id) {
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id);
    return maj * 10 + min;
}

inline bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

inline bool nc_use_fp32_prefill(int dev_id) {
    // Volta (sm_70) has FP16 Tensor Cores: use FP16 cuBLAS TC prefill without altering sm_72/sm_75.
    // Credit: @merbanan (merbanan/project-maya feat/glimmer-volta, 4bc134dd7), @cobra91.
    const int sm = nc_device_sm_version(dev_id);
    return sm < 80 && sm != 70;
}

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}

inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;
    union {
        uint8_t*   raw    = nullptr;
        uint8_t*   fp8;
    };
    uint8_t*       e8m0   = nullptr;
    int            N       = 0;
    int            K       = 0;
    bool           is_fp8  = false;
    bool           fwht128 = false;
};

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_fp8(NcQuantType qt, const uint8_t* src, __nv_fp8_e4m3* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

}  // namespace strata::nemochonk

namespace strata::glimmer {

// Direct Q8_1 (36 B/32-elem: half2(d, sum) + int8[32]) activation quantizer for arbitrary T.
void glimmer_quantize_q8_1(const float* x_f32, void* x_q8_1, int K, int T, cudaStream_t stream);

// Ultra-fast direct Q8_1 GEMV for T=1..3 (and arbitrary T via 3-token tiling), supporting all 21 GGUF quant types.
// Returns false (and logs error) only on unsupported qtype or invalid shape.
bool glimmer_gemv_q8_1(int qtype, const void* W, const void* X_q8_1, float* Y_f32,
                       int K, int N, int T, cudaStream_t stream);

// Fused heterogeneous FFN SwiGLU GEMV: Y_act = SiLU(X * W_gate^T) * (X * W_up^T).
// Supports both homogeneous (qtype_gate == qtype_up, dual-row weight MLP) and mixed GSQ-RCO pairs.
bool glimmer_gemv_ffn_swiglu_q8_1(int qtype_gate, const void* W_gate,
                                  int qtype_up, const void* W_up,
                                  const void* X_q8_1, float* Y_act,
                                  int K, int N, int T, cudaStream_t stream);

// Fused FFN SwiGLU GEMV + direct Q8_1 quantization of Y_act into Y_q8_1_out (zero DRAM round-trip
// of ffn_act when (N & 31) == 0; Y_f32_tmp is used only for gate staging when qtype_gate != qtype_up).
bool glimmer_gemv_ffn_swiglu_to_q8_1(int qtype_gate, const void* W_gate,
                                     int qtype_up, const void* W_up,
                                     const void* X_q8_1, float* Y_f32_tmp,
                                     void* Y_q8_1_out,
                                     int K, int N, int T, cudaStream_t stream);

// Fused dual-output Q8_1 GEMV for same-qtype projection pairs (e.g. attn_q + attn_gate):
// computes Y0 = X * W0^T (N0 rows) and Y1 = X * W1^T (N1 rows) in one launch, sharing X_q8_1
// (and dual-row MLP when N0 == N1).
bool glimmer_gemv_pair_q8_1(int qtype, const void* W0, const void* W1,
                            const void* X_q8_1, float* Y0_f32, float* Y1_f32,
                            int K, int N0, int N1, int T, cudaStream_t stream);

// Fused triple-output Q+KV+Gate Q8_1 GEMV:
//   - All 3 same qtype (N_q == N_g, N_kv <= 1024): 1 single launch (cuts 104 launches/token).
//   - Q & Gate same qtype: 2 launches (fused Q+Gate pair + KV).
//   - Otherwise: 3 launches.
bool glimmer_gemv_qkvg_q8_1(int qtype_q, const void* W_q, int N_q, float* Y_q,
                            int qtype_kv, const void* W_kv, int N_kv, float* Y_kv,
                            int qtype_g, const void* W_g, int N_g, float* Y_g,
                            const void* X_q8_1, int K, int T, cudaStream_t stream);

// Row-range tiled prefill unpackers (support all 24 float & quantized types including Q2_0(42) and NVFP4(40)).
bool glimmer_dequant_tile_bf16(int qtype, const void* W, __nv_bfloat16* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp16(int qtype, const void* W, __half* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp8_e4m3(int qtype, const void* W, uint8_t* dst_fp8,
                                   float* dst_scale_or_null, int row0, int n_rows,
                                   int K, float fixed_scale, cudaStream_t stream);

// Pre-SM80 safe BF16 widening helpers (bit-shift FP32 conversions, no SM80 BF16 intrinsics required).
void glimmer_widen_bf16_tile_f16(const uint16_t* src_bf16, __half* dst_f16,
                                 int64_t n, cudaStream_t stream);

void glimmer_widen_bf16_tile_f32(const uint16_t* src_bf16, float* dst_f32,
                                 int64_t n, cudaStream_t stream);

}  // namespace strata::glimmer
