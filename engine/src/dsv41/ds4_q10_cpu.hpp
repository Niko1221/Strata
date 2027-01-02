// Strata cleanroom Q1_0 (GGUF type 41) CPU kernels: portable scalar + AVX2 + AVX-512.
// Block layout (18 bytes / 128 values): IEEE-754 binary16 scale d (bytes 0..1), followed by
// 16 bytes of LSB-first sign bits qs[16] where bit (qs[j>>3] >> (j&7)) & 1 == 1 => +d, 0 => -d.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::ds4::gguf {

constexpr int kTypeQ1_0 = 41;
constexpr int kQ10BlockElems = 128;
constexpr int kQ10BlockBytes = 18;
constexpr int kQ80BlockElems = 32;
constexpr int kQ80BlockBytes = 34;

enum class Q10CpuTier : int {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
};

inline size_t q10_row_bytes(int64_t k) {
    return (k >= 0 && (k % kQ10BlockElems) == 0)
               ? static_cast<size_t>(k / kQ10BlockElems) * kQ10BlockBytes
               : 0;
}

/// Runtime-detected best CPU tier (Scalar / AVX2 / AVX-512).
Q10CpuTier q10_cpu_tier() noexcept;
const char* q10_cpu_tier_name(Q10CpuTier tier) noexcept;
bool q10_cpu_tier_ok(Q10CpuTier tier) noexcept;

/// Exact FP32 dequantization of a Q1_0 row of n elements (n % 128 == 0).
bool q10_dequant_row(const uint8_t* src, float* dst, int64_t n) noexcept;

/// Dequantize a Q1_0 row of n elements to BF16 (round-to-nearest-even).
bool q10_row_to_bf16(const uint8_t* src, int64_t n, uint16_t* dst) noexcept;

/// Quantize k FP32 activations (k % 32 == 0) into Q8_0 blocks (34 bytes per 32 values: fp16 d + 32 int8).
void q10_quant_act_q8_0(const float* x, int k, void* dst) noexcept;

/// Single-row dot product: Q1_0 weights (n elements) x Q8_0 activations (n elements).
float q10_dot_q8_0_scalar(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept;
float q10_dot_q8_0_avx2(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept;
float q10_dot_q8_0_avx512(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept;
float q10_dot_q8_0(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept;

/// Single-row direct FP32 dot product (for exact reference verification).
float q10_dot_f32_scalar(const uint8_t* w_row, const float* x, int n) noexcept;

/// Prebuilt activation LUT for ultra-fast multi-row Q1_0 matvec (split-byte 4-bit vpshufb LUT).
/// Alignment: 64 bytes. Build once per token/layer, reuse across all experts & threads.
size_t q10_act_lut_bytes(int n) noexcept;
void q10_prepare_act_lut(const void* act_q8_0, int n, void* lut_dst) noexcept;
void q10_rows_lut(const uint8_t* w, size_t rb, int n,
                  const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept;
void q10_gate_up_lut(const uint8_t* gate, const uint8_t* up, size_t rb, int n,
                     const void* const* luts, int nt, float* const* ff, int r0, int r1, float limit) noexcept;

/// Multi-token row-range matvec: out[t][r] = dot(w + r * rb, acts_q8_0[t]) for r in [r0, r1), t in [0, nt).
void q10_rows_tier(Q10CpuTier tier, const uint8_t* w, size_t rb, int n,
                   const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept;
void q10_rows(const uint8_t* w, size_t rb, int n,
              const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept;

// Internal tier entry points (compiled in separate TUs for safe MSVC/GCC ISA separation).
void q10_prepare_act_lut_avx2(const void* act_q8_0, int n, void* lut_dst) noexcept;
void q10_rows_lut_avx2_impl(const uint8_t* w, size_t rb, int n,
                            const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept;
void q10_rows_avx2_impl(const uint8_t* w, size_t rb, int n,
                        const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept;

void q10_prepare_act_lut_avx512(const void* act_q8_0, int n, void* lut_dst) noexcept;
void q10_rows_lut_avx512_impl(const uint8_t* w, size_t rb, int n,
                              const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept;
void q10_rows_avx512_impl(const uint8_t* w, size_t rb, int n,
                          const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept;

}  // namespace strata::ds4::gguf
