#pragma once
// engine/src/glimmer/hip/glimmer_hip_quant.cuh
// Cleanroom AMD HIP declarations for quantized GEMV, fused FFN SwiGLU, QKVg, and tiled dequant (all 25 types).

#define STRATA_GLIMMER_HIP_NEED_BLAS 1
#include "glimmer_hip_compat.hpp"
#include <cstddef>
#include <cstdint>

namespace strata::glimmer {

// Direct Q8_1 (36 B/32-elem: half2(d, sum) + int8[32]) activation quantizer for arbitrary T.
void glimmer_quantize_q8_1(const float* x_f32, void* x_q8_1, int K, int T, cudaStream_t stream);

// Direct Q8_1 Wave32 DP4A GEMV for T=1..8 (and arbitrary T via tiling), supporting all 22 quantized GGUF types.
bool glimmer_gemv_q8_1(int qtype, const void* W, const void* X_q8_1, float* Y_f32,
                       int K, int N, int T, cudaStream_t stream, bool wide = false);

// Fused heterogeneous FFN SwiGLU GEMV: Y_act = SiLU(X * W_gate^T) * (X * W_up^T).
bool glimmer_gemv_ffn_swiglu_q8_1(int qtype_gate, const void* W_gate,
                                  int qtype_up, const void* W_up,
                                  const void* X_q8_1, float* Y_act,
                                  int K, int N, int T, cudaStream_t stream);

// Fused FFN SwiGLU GEMV + direct Q8_1 quantization into Y_q8_1_out.
bool glimmer_gemv_ffn_swiglu_to_q8_1(int qtype_gate, const void* W_gate,
                                     int qtype_up, const void* W_up,
                                     const void* X_q8_1, float* Y_f32_tmp,
                                     void* Y_q8_1_out,
                                     int K, int N, int T, cudaStream_t stream);

// Fused dual-output Q8_1 GEMV for same-qtype projection pairs.
bool glimmer_gemv_pair_q8_1(int qtype, const void* W0, const void* W1,
                            const void* X_q8_1, float* Y0_f32, float* Y1_f32,
                            int K, int N0, int N1, int T, cudaStream_t stream);

// Fused triple-output Q+KV+Gate Q8_1 GEMV.
bool glimmer_gemv_qkvg_q8_1(int qtype_q, const void* W_q, int N_q, float* Y_q,
                            int qtype_kv, const void* W_kv, int N_kv, float* Y_kv,
                            int qtype_g, const void* W_g, int N_g, float* Y_g,
                            const void* X_q8_1, int K, int T, cudaStream_t stream);

// Row-range tiled prefill unpackers (all 25 float & quantized types including Q2_0(42) and NVFP4(40)).
bool glimmer_dequant_tile_bf16(int qtype, const void* W, __nv_bfloat16* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp16(int qtype, const void* W, __half* dst,
                               int row0, int n_rows, int K, cudaStream_t stream);

bool glimmer_dequant_tile_fp8_e4m3(int qtype, const void* W, uint8_t* dst_fp8,
                                   float* dst_scale_or_null, int row0, int n_rows,
                                   int K, float fixed_scale, cudaStream_t stream);

// BF16 widening helpers (bit-shift FP32 conversions).
void glimmer_widen_bf16_tile_f16(const uint16_t* src_bf16, __half* dst_f16,
                                 int64_t n, cudaStream_t stream);

void glimmer_widen_bf16_tile_f32(const uint16_t* src_bf16, float* dst_f32,
                                 int64_t n, cudaStream_t stream);

// Internal 100% mathematically lossless zero-LUT repacked weight qtypes (256-elem superblocks):
//   50 = RP_Q2       (80 B/256): exact lossless unpack of IQ1_S (19) and IQ1_M (29)
//   51 = RP_Q3      (108 B/256): exact lossless unpack of IQ2_XXS (16), IQ2_XS (17), IQ2_S (22)
//   52 = RP_Q4_IQ3S (136 B/256): exact lossless unpack of IQ3_S (21)
//   53 = RP_Q4_IQ3X (136 B/256): exact lossless unpack of IQ3_XXS (18)
inline constexpr int kQtRpQ2       = 50;
inline constexpr int kQtRpQ3       = 51;
inline constexpr int kQtRpQ4Iq3s   = 52;
inline constexpr int kQtRpQ4Iq3xxs = 53;

inline int glimmer_repack_target_qtype(int src_qtype) noexcept {
    switch (src_qtype) {
        case 19: case 29: return kQtRpQ2;
        case 16: case 17: case 22: return kQtRpQ3;
        case 21: return kQtRpQ4Iq3s;
        case 18: return kQtRpQ4Iq3xxs;
        default: return 0;
    }
}

inline size_t glimmer_repack_row_bytes(int qtype, int K) noexcept {
    if (K <= 0 || (K & 255) != 0) return 0u;
    const size_t nsb = static_cast<size_t>(K >> 8);
    switch (qtype) {
        case kQtRpQ2:       return nsb * 80u;
        case kQtRpQ3:       return nsb * 108u;
        case kQtRpQ4Iq3s:   return nsb * 136u;
        case kQtRpQ4Iq3xxs: return nsb * 136u;
        default:            return 0u;
    }
}

// GPU load-time lossless IQ* -> zero-LUT block repacker (100% bit-exact, < 0.1s for full 30B model).
bool glimmer_repack_iq_gpu(int src_qtype, const void* src_W, int dst_qtype, void* dst_W,
                           int K, int N, cudaStream_t stream);

}  // namespace strata::glimmer
