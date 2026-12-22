// engine/src/universal_gguf/universal_cpu_isa.h
// Pure C11 multi-ISA CPU kernel ABI for Strata's Universal Native GGUF Runner.
// Zero external inference engine dependencies; runtime CPUID/ISA dispatch across
// x86_64 (AVX-512, AVX2+FMA+F16C, SSE4.1/SSE2), ARM64 (NEON), and portable scalar C.
#ifndef STRATA_UNIVERSAL_CPU_ISA_H
#define STRATA_UNIVERSAL_CPU_ISA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Runtime-detected CPU ISA capability bits.
enum StrataCpuIsaBits {
    STRATA_ISA_SCALAR   = 0u,
    STRATA_ISA_SSE2     = 1u << 0,
    STRATA_ISA_SSE41    = 1u << 1,
    STRATA_ISA_F16C     = 1u << 2,
    STRATA_ISA_AVX2     = 1u << 3,
    STRATA_ISA_FMA      = 1u << 4,
    STRATA_ISA_AVX512F  = 1u << 5,
    STRATA_ISA_AVX512BW = 1u << 6,
    STRATA_ISA_AVX512VL = 1u << 7,
    STRATA_ISA_NEON     = 1u << 8,
    STRATA_ISA_NEON_DOT = 1u << 9,
    STRATA_ISA_RVV      = 1u << 10
};

// GGUF tensor quant type IDs (format wire constants).
enum StrataGgufQType {
    STRATA_QTYPE_F32     = 0,
    STRATA_QTYPE_F16     = 1,
    STRATA_QTYPE_Q4_0    = 2,
    STRATA_QTYPE_Q4_1    = 3,
    STRATA_QTYPE_Q5_0    = 6,
    STRATA_QTYPE_Q5_1    = 7,
    STRATA_QTYPE_Q8_0    = 8,
    STRATA_QTYPE_Q2_K    = 10,
    STRATA_QTYPE_Q3_K    = 11,
    STRATA_QTYPE_Q4_K    = 12,
    STRATA_QTYPE_Q5_K    = 13,
    STRATA_QTYPE_Q6_K    = 14,
    STRATA_QTYPE_IQ2_XXS = 16,
    STRATA_QTYPE_IQ2_XS  = 17,
    STRATA_QTYPE_IQ3_XXS = 18,
    STRATA_QTYPE_IQ1_S   = 19,
    STRATA_QTYPE_IQ4_NL  = 20,
    STRATA_QTYPE_IQ3_S   = 21,
    STRATA_QTYPE_IQ2_S   = 22,
    STRATA_QTYPE_IQ4_XS  = 23,
    STRATA_QTYPE_IQ1_M   = 29,
    STRATA_QTYPE_BF16    = 30,
    STRATA_QTYPE_TQ1_0   = 34,
    STRATA_QTYPE_TQ2_0   = 35,
    STRATA_QTYPE_MXFP4   = 39,
    STRATA_QTYPE_NVFP4   = 40,
    STRATA_QTYPE_Q2_0    = 42
};

// Initialize and query detected CPU ISA.
void strata_cpu_isa_init(void);
uint32_t strata_cpu_isa_flags(void);
const char* strata_cpu_isa_name(void);

// Quant format geometry and support checks.
int strata_cpu_quant_supported(int qtype);
int strata_cpu_quant_block_info(int qtype, int* block_elems, int* block_bytes);
size_t strata_cpu_quant_row_bytes(int qtype, int64_t n);

// Pure C row dequantizer covering all 27 GGUF formats (returns 1 on success, 0 on unsupported/bad n).
int strata_cpu_dequant_row(int qtype, const void* src, float* dst, int64_t n);

// Runtime ISA-dispatched vector primitives.
float strata_cpu_dot_f32(const float* a, const float* b, int64_t n);
void  strata_cpu_axpy_f32(float* y, const float* x, float alpha, int64_t n);

// Fused quantized row dot product: sum_{i=0..n-1} dequant(w_row)[i] * x[i].
float strata_cpu_vec_dot_q(int qtype, const void* w_row, const float* x, int64_t n);

// Neural network primitives in C with ISA acceleration.
void strata_cpu_rmsnorm_f32(const float* x, const float* w, float* y, int64_t n, float eps, int add_one);
void strata_cpu_layernorm_f32(const float* x, const float* w, const float* b, float* y, int64_t n, float eps);
void strata_cpu_silu_mul_f32(const float* gate, const float* up, float* out, int64_t n);
void strata_cpu_gelu_mul_f32(const float* gate, const float* up, float* out, int64_t n);
void strata_cpu_softmax_f32(float* x, int64_t n);
void strata_cpu_rope_f32(float* vec, int n_heads, int head_dim, int rope_dim,
                         int pos, float freq_base, float freq_scale, int neox,
                         const float* freq_factors,
                         float yarn_attn_factor, float yarn_beta_fast,
                         float yarn_beta_slow, int yarn_orig_ctx);

// Internal per-ISA hooks (implemented in separate TUs for safe runtime dispatch).
#if defined(__x86_64__) || defined(_M_X64)
float strata_dot_f32_avx2(const float* a, const float* b, int64_t n);
void  strata_axpy_f32_avx2(float* y, const float* x, float alpha, int64_t n);
float strata_vec_dot_f16_avx2(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_bf16_avx2(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q8_0_avx2(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q4_0_avx2(const void* w_row, const float* x, int64_t n);

float strata_dot_f32_avx512(const float* a, const float* b, int64_t n);
void  strata_axpy_f32_avx512(float* y, const float* x, float alpha, int64_t n);
float strata_vec_dot_f16_avx512(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_bf16_avx512(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q8_0_avx512(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q4_0_avx512(const void* w_row, const float* x, int64_t n);
#endif

// Scalar/NEON helpers exposed to universal_cpu_quant.c.
float strata_fp16_to_f32_c(uint16_t h);
float strata_bf16_to_f32_c(uint16_t b);
float strata_vec_dot_f16_dispatch(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_bf16_dispatch(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q8_0_dispatch(const void* w_row, const float* x, int64_t n);
float strata_vec_dot_q4_0_dispatch(const void* w_row, const float* x, int64_t n);

#ifdef __cplusplus
}
#endif

#endif  // STRATA_UNIVERSAL_CPU_ISA_H
