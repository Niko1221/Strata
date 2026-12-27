// Strata's own decode-side kernels for the Hy4-Flash GGUF engine: quantised matrix-vector products over Q4_K, Q6_K and
// Q8_0 weights, the activation quantisers (RULE E, see src/hy4flash_gguf/own/act_format.hpp), the clamped SwiGLU
// quantisers, the weighted expert combine, the weight dequantiser and the BF16 matvec. Clean-room: written from
// FORMAT-SPEC.md and the model's maths, not from llama.cpp / ggml code. Namespace strata::hy4_flash::own.
//
// ARITHMETIC CONTRACT (the same for every entry point, so that variants agree bit for bit).  One output is one weight
// row times one activation row.  The activation row is K/32 blocks of 32 int8 with a float scale d and float sum s each (rule E).  Integer products (weight quant
// times activation int8) are summed exactly in int32 (per 32-block for Q8_0 and Q4_K, per 16-sub-block for Q6_K), then
// scaled and added in fp32 into one of 32 lane partial sums; the lane a block belongs to and the order of the adds are
// fixed by (type, K) alone; the 32 partials are then added by a fixed butterfly (xor 16, 8, 4, 2, 1).  Nothing depends
// on the number of columns, groups, rows a block handles, or on which variant (single, multi-column, grouped, pair,
// window, striped) launched the work: a T-column call equals T single-column calls bit for bit, and a window row equals
// the same entry through the grouped path.
//
// CONVENTIONS.  All pointers are device pointers, weights at least 4-byte aligned, outputs disjoint from inputs.  Every
// call enqueues on the given non-null CUDA stream, allocates nothing, never synchronises and is graph-capturable.
// Shapes in GGUF order: n_in is the contiguous reduction dimension (a multiple of 256 for Q4_K / Q6_K, of 32 for Q8_0),
// n_out the weight row count.  Weight type ids are the GGUF ones.  A group index below zero (w_index / mask / ids)
// means "skip": that group's outputs are left untouched.
//
// THE DECODE ACTIVATION IMAGE (made by quantize_act and the swiglu quantisers, read by the matvecs; opaque to every other
// consumer: the CPU rows use the host ActBlock and the prompt GEMM has its own image).  A column of K values is a row of
// act_size(K, 1) bytes, 16-byte aligned (so the image base must be 16-byte aligned): q[K] int8 (block b at 32 b), then
// d[K/32] float at offset K, then s[K/32] float at offset K + round16(K/8); the rest of the row is padding.  Columns are
// contiguous.  Structure-of-arrays so that a warp reads the quants of 16 blocks with one fully coalesced 16-byte load a lane.
#pragma once

#include <cstddef>
#include <cstdint>

#include "own/act_format.hpp"

namespace strata::hy4_flash::own {

constexpr int kTypeF32 = 0;
constexpr int kTypeF16 = 1;
constexpr int kTypeQ4_0 = 2;
constexpr int kTypeQ4_1 = 3;
constexpr int kTypeQ5_0 = 6;
constexpr int kTypeQ5_1 = 7;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS = 17;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ1_S = 19;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ2_S = 22;
constexpr int kTypeIQ4_XS = 23;
constexpr int kTypeIQ1_M = 29;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMXFP4 = 39;
constexpr int kTypeNVFP4 = 40;
constexpr int kTypeQ1_0 = 41;
constexpr int kTypeQ2_0 = 42;

/// Bytes of one decode-image column of `n_in` values (n_in a multiple of 32): see the layout above.
constexpr std::size_t act_row_size(int n_in) { return (std::size_t) n_in + 2 * (((std::size_t) n_in / 8 + 15) / 16 * 16); }
/// Bytes of `ncols` decode-image columns of `n_in` values.
constexpr std::size_t act_size(int n_in, int ncols = 1) { return (std::size_t) ncols * act_row_size(n_in); }

/// Quantise `ncols` rows of `n_in` floats (contiguous) into decode images (rule E).
void quantize_act(const float* x, void* out, int n_in, int ncols, void* stream);

/// h = silu(gate) * up per element, then quantised (ncols rows of n_in).
void swiglu_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, void* stream);
/// The same with the model's clamp: gate = min(gate, limit); up = clamp(up, -limit, limit); then SwiGLU.
void swiglu_clamp_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                               void* stream);
/// As above for the columns whose mask[col] >= 0 only; the others leave `out` untouched.
void swiglu_clamp_quantize_act_masked(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                                      const int32_t* mask, void* stream);

/// Tests and tuning only: force R rows a warp in the matvec kernels (1, 2 or 4, clamped to what a variant has; 0 = automatic).
/// R never changes any output bit.
void mmvq_set_rows_per_warp(int r);

/// Supported quantised weight types (Q8_0, Q2_K..Q6_K, IQ2_XXS..IQ4_XS, IQ4_NL, MXFP4, NVFP4).
bool mmvq_supported(int type) noexcept;
/// Configure per-device SMEM carveout attributes for decode MV kernels (call before CUDA graph capture).
void prepare_decode_mv_device();
/// Bytes of an [n_out, n_in] weight matrix of `type` (quantised types and F32 / F16 / BF16). Throws on other types.
std::size_t mmvq_weight_bytes(int type, int n_in, int n_out);
/// Multi-column exactness is unconditional here (kept for the call sites that print it).
constexpr bool mmvq_multi_exact() { return true; }

/// y[c][o] = W[o] . x[c], c < ncols (any ncols >= 1), x = ncols activation columns, y = [ncols][n_out].
void mmvq(int type, const void* weights, const void* x, float* y, int n_in, int n_out, int ncols, void* stream);
/// mmvq(w1 -> y1) and mmvq(w2 -> y2), same type, shape and input, in one launch (bitwise the two calls).
bool mmvq_pair(int type, const void* w1, const void* w2, const void* x, float* y1, float* y2, int n_in, int n_out,
               int ncols, void* stream);
/// Fused 0-ULP single-token Q8_0 GEMV for two matrices sharing x with different output widths (n_out0, n_out1).
bool mmvq_dual_q8(const void* w0, const void* w1, const void* x, float* y0, float* y1,
                  int n_in, int n_out0, int n_out1, void* stream);

/// Whether the single-column grouped entry points take (type, ncols): Q4_K / Q6_K / Q8_0 and ncols == 1.
bool mmvq_grouped_supported(int type, int ncols);
/// Group g: matrix = weights + (w_index ? w_index[g] : g) * w_stride_bytes (skipped when negative), activation
/// x + g * x_stride_bytes (stride 0 shares one column), output y + g * n_out. `context_n_tok` is a tuning hint, ignored.
void mmvq_grouped_context(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                          std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, void* stream,
                          const int32_t* w_index, int context_n_tok);
/// mmvq_grouped_context with context_n_tok = 1.
void mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes, const void* x, std::size_t x_stride_bytes,
                  float* y, int n_in, int n_out, int n_group, void* stream, const int32_t* w_index = nullptr);
/// Gate and up from one activation per group: y1 from w1 and y2 from w2 (both indexed alike).
bool mmvq_grouped_pair(int type, const void* w1, std::size_t w1_stride_bytes, const void* w2,
                       std::size_t w2_stride_bytes, const void* x, std::size_t x_stride_bytes, float* y1, float* y2,
                       int n_in, int n_out, int n_group, void* stream, const int32_t* w_index, int context_n_tok);
/// Group g applies its matrix to `ncols` activation columns x + g*x_stride + c*act_size(n_in): output
/// y[(g*ncols + c) * n_out]. False (nothing launched) for an unsupported type or ncols > 16.
bool mmvq_grouped_multi(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                        std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, int ncols, void* stream,
                        const int32_t* w_index);
/// The compact (miss-only) forms: the same arithmetic as the grouped ones; groups with a negative index take no work.
bool mmvq_grouped_compact_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                               const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int ng,
                               void* stream, const int32_t* ids, int context_n_tok);
void mmvq_grouped_compact_miss(int type, const void* weights, std::size_t ws, const void* x, std::size_t xs, float* y,
                               int ni, int no, int ng, void* stream, const int32_t* ids, int context_n_tok);

/// Window: entries are the groups of mmvq_grouped_context; consecutive entries with the same index share each weight
/// load (up to eight at a time). `weights2` / `y2`: the up matrix of a gate/up pair. False: unsupported type.
bool mmvq_window(int type, const void* weights, std::size_t w_stride, const void* x, std::size_t x_stride, float* y,
                 int n_in, int n_out, int n_group, void* stream, const int32_t* sorted_ids,
                 const void* weights2 = nullptr, std::size_t w_stride2 = 0, float* y2 = nullptr);
bool mmvq_window_pair(int type, const void* gate, std::size_t gate_stride, const void* up, std::size_t up_stride,
                      const void* x, std::size_t x_stride, float* ygate, float* yup, int ni, int no, int entries,
                      const int32_t* indices, int tokens, void* stream);
/// Entries striped over a bounded grid of `stripes` blocks in y (same arithmetic).
bool mmvq_window_striped_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                              const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int entries,
                              void* stream, const int32_t* ids, int stripes);
bool mmvq_window_striped(int type, const void* w, std::size_t ws, const void* x, std::size_t xs, float* y, int ni,
                         int no, int entries, void* stream, const int32_t* ids, int stripes);

/// Opt-in gate for the fused gate+up+SwiGLU+Rule-E activation quantiser (STRATA_HY4_FLASH_FUSED_GU_SWIGLU=1, default 0).
bool fused_gu_swiglu_enabled() noexcept;

/// Fused gate + up + (optional clamped) SwiGLU + Rule-E decode activation quantiser: 0-ULP bit-exact with
/// mmvq_pair / mmvq_grouped_pair / mmvq_window_pair followed by swiglu[_clamp]_quantize_act[_masked], eliminating
/// intermediate gate/up DRAM writes and reads. Writes decode images into `y_q8` (row stride `act_row_size(n_out)`).
/// `clamp > 0`: gate = min(gate, clamp), up = clamp(up, -clamp, clamp); `clamp <= 0`: unclamped.
/// Negative `w_index`/`indices` entries leave `y_q8` untouched. Requires `n_out % 32 == 0` and `mmvq_supported(type)`.
bool mmvq_pair_swiglu_quant(int type, const void* w_gate, const void* w_up, const void* x, void* y_q8,
                            int n_in, int n_out, int ncols, float clamp, void* stream);
bool mmvq_grouped_pair_swiglu_quant(int type, const void* w_gate, std::size_t gate_stride,
                                    const void* w_up, std::size_t up_stride,
                                    const void* x, std::size_t x_stride, void* y_q8,
                                    int n_in, int n_out, int n_group, float clamp,
                                    const int32_t* w_index, void* stream, int grid_cap = 65535);
bool mmvq_window_pair_swiglu_quant(int type, const void* w_gate, std::size_t gate_stride,
                                   const void* w_up, std::size_t up_stride,
                                   const void* x, std::size_t x_stride, void* y_q8,
                                   int n_in, int n_out, int entries, float clamp,
                                   const int32_t* indices, int tokens, void* stream);

/// out[t][e] = sum over j < k of parts[t][j][e] * weights[t][j], then + shared[t][e] when `shared`; the first product
/// rounds, the others accumulate with fma in expert order. parts [n_tok][k][n_embd].
void moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output, std::int64_t n_embd,
                       std::int64_t k, int n_tok, void* stream);

/// Rows [row0, row0 + rows) of a [?, cols] weight matrix of `type` as F32 (all supported quant types plus F32, F16, BF16).
/// Bitwise the float32 value of the exact formula of FORMAT-SPEC. False (nothing launched) for another type.
bool dequant_f32(int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* out,
                 void* stream);

/// Gather `n_tok` rows (`d_row_ids[t]` on device, or `single_row` when `d_row_ids == nullptr && n_tok == 1`),
/// dequantise each row of `cols` values from `type` to F32, and broadcast into `hc` streams of `out` ([cols, hc, n_tok]).
/// 0-ULP bit-exact with per-token `dequant_f32` + broadcast. False (nothing launched) for unsupported type/shape.
bool dequant_f32_gather_broadcast(int type, const void* blocks, const std::int32_t* d_row_ids,
                                  std::int64_t single_row, int n_tok, std::int64_t cols, int hc,
                                  float* out, void* stream);

/// y[c][o] = sum_i x[c][i] * bf16(w[o][i]) in fp32 (one fma chain a lane, fixed tree), c < ncols. n_in even.
void bf16_gemv(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, void* stream);
void bf16_gemv_cols(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, int ncols,
                    void* stream);
/// Grouped BF16 matvec over `n_group` independent heads/matrices in a single launch.
/// Group g: w_g = w + g * w_stride_bytes, x_g = x + g * ncols * n_in, y_g = y + g * ncols * n_out.
void bf16_gemv_grouped(const float* x, const void* w, std::size_t w_stride_bytes, float* y, std::int64_t n_in,
                       std::int64_t n_out, int n_group, int ncols, void* stream);

}  // namespace strata::hy4_flash::own
