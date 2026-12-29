// Cleanroom Pascal GP100 (sm_60, Tesla P100) Native FP16x2 (__hfma2) Kernel Suite for Hy4.1-Flash:
//   - STRICTLY ZERO __dp4a / IDP4A instructions (GP100 lacks hardware __dp4a!).
//   - Exploits GP100's 2:1 fast 18.7 TFLOPS hardware __hfma2 (FP16x2) pipeline + 732 GB/s HBM2:
//       1) FP16x2 (__hfma2) MoE & Dense GEMM across all 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K)
//          + Q8_0 (+ Q4_K, Q6_K) using overflow-immune power-of-2 /128 exact s8->half2 conversion,
//          plus FP16 dequant + cublasGemmEx(CUDA_R_16F) fat-expert helper.
//       2) FP16x2 (__hfma2) Decode MMVQ (SMEM-staged half2 activation planes, zero __dp4a).
//       3) FP16x2 (__hfma2) Head-Grouped G = 8 Split-K MLA Attention with per-head [-16, +16] Q scaling,
//          5-instruction PRMT+HADD2 int8->half2 KV dequant, FP32 tile-accumulated P.V, and full
//          CUDA-Graph per-query `d_n_kv_q` support.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::sm60 {

/// Cache format constants matching strata::hy4_flash::KvFormat.
constexpr int kSm60MlaF32  = 0;
constexpr int kSm60MlaF16  = 1;
constexpr int kSm60MlaQ8_0 = 2;
constexpr int kSm60MlaQ4_0 = 4;

/// Compact tile descriptor matching prompt_gemm / pgemm_tc_legacy binary layout.
struct Sm60TileDesc {
    std::int32_t z;      ///< expert index in [0, n)
    std::int32_t tok0;   ///< starting row offset within expert z's range
};

/// Grouped MoE / dense GEMM product descriptor for Pascal GP100 (sm_60) __hfma2 prefill.
struct Sm60GemmProduct {
    const void* w = nullptr;                       ///< flat weight base (used when w_ptrs == nullptr)
    const void* const* w_ptrs = nullptr;           ///< optional device array [n] of per-expert weight pointers
    std::size_t w_ptr_byte_offset = 0;             ///< optional byte offset added to each non-null w_ptrs[z]
    int type = 0;                                  ///< quant type id (IQ2_XXS=16, IQ2_S=22, Q2_K=10, Q3_K=11, Q8_0=8, Q4_K=12, Q6_K=14)
    std::int64_t w_rows = 0;                       ///< output rows N per expert
    std::int64_t w_cols = 0;                       ///< inner dimension K (multiple of block elems)
    std::size_t expert_bytes = 0;                  ///< byte stride between experts when w_ptrs == nullptr
    int n = 1;                                     ///< number of experts / groups
    const void* xq = nullptr;                      ///< Rule-E quantized activations (ActBlock = 40 B / 32 vals), 4-byte aligned
    const std::int32_t* xq_row_map = nullptr;      ///< optional device gather map [total_rows] -> activation row index
    const std::int32_t* bounds = nullptr;          ///< device [n + 1] cumulative row boundaries per expert (optional when n == 1)
    const std::int32_t* ids = nullptr;             ///< optional device [total_rows] output row indices; nullptr = identity
    const Sm60TileDesc* tiles = nullptr;           ///< optional compact device tile list [n_tiles]
    std::int32_t n_tiles = 0;                      ///< number of entries in `tiles` when `tiles != nullptr`
    std::int64_t max_rows = 0;                     ///< largest expert row count (or token count when n == 1 & bounds == nullptr)
    std::int64_t opt_rows = 0;                     ///< typical rows/expert hint for tile selection (0 = max_rows)
    float* dst = nullptr;                          ///< F32 output buffer [*, ld_dst]
    std::int64_t ld_dst = 0;                       ///< output row stride in floats (>= w_rows)
};

/// MLA attention descriptor for Pascal GP100 (sm_60) __hfma2 Split-K attention.
struct Sm60MlaArgs {
    const float* q_absorbed = nullptr;
    std::int64_t qa_tok = 0;
    std::int64_t qa_head = 0;
    const float* q_pe = nullptr;
    std::int64_t qr_tok = 0;
    std::int64_t qr_head = 0;

    const void* kv_cmpr = nullptr;
    const void* k_pe = nullptr;
    int kv_format = kSm60MlaQ8_0;

    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;
    int n_tok = 1;
    int n_kv = 0;
    int n_kv_max = 0;
    const std::int32_t* d_n_kv = nullptr;
    const std::int32_t* d_n_kv_q = nullptr;

    const std::int32_t* q_pos = nullptr;
    const std::int32_t* kv_pos = nullptr;
    int causal_window = 0;
    float kq_scale = 1.0f;
    const std::int32_t* sel_slots = nullptr;
    int n_sel = 0;
    const std::uint32_t* sel_mask = nullptr;
    int mask_words = 0;

    const float* sinks = nullptr;
    float* part = nullptr;
    float* pmd = nullptr;
    float* latent_out = nullptr;
    int n_split = 0;
};

/// True iff `device` (default: current CUDA device) is Pascal GP100 (compute capability 6.0, Tesla P100).
bool sm60_device_is_gp100(int device = -1);

/// True iff `type` is supported by the sm_60 FP16x2 (__hfma2) GEMM & MMVQ kernels.
bool sm60_type_supported(int type);

// ---- Part 1: FP16x2 (__hfma2) MoE & Dense GEMM + GP100 FP16 cuBLAS Helper

/// True iff `p` is valid and `device` is GP100 sm_60 (or `allow_any_fp16x2` is true for cross-arch verification).
bool sm60_hfma2_gemm_can_run(const Sm60GemmProduct& p, int device = -1, bool allow_any_fp16x2 = false);

/// Execute `p` on `stream` using native FP16x2 (__hfma2) kernels (ZERO __dp4a instructions).
/// `cfg_override`: -1 = auto, 0 = 32x8 Small-T, 1 = 64x32 Med-T, 2 = 64x64 Large-T.
bool sm60_hfma2_gemm_run(const Sm60GemmProduct& p, void* stream, int cfg_override = -1);

/// Dequantize a quantized weight matrix [w_rows, w_cols] to FP16 (__half) for GP100 fast FP16 cuBLAS fat_rows path.
bool sm60_dequant_to_f16(int type, const void* w, void* dst_f16,
                         std::int64_t w_rows, std::int64_t w_cols, void* stream);

/// GP100 18.7 TFLOPS FP16 cuBLAS GEMM (`cublasGemmEx` with `CUDA_R_16F` inputs & `CUBLAS_COMPUTE_32F` accum).
bool sm60_fp16_cublas_gemm(void* cublas_handle, const void* w_f16, const void* x_f16, float* y_f32,
                           std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok,
                           std::int64_t ld_dst, void* stream);

// ---- Part 2: FP16x2 (__hfma2) Decode MMVQ (ZERO __dp4a instructions)

/// SMEM-staged FP16x2 (__hfma2) decode MMVQ: y[c * n_out + o] = W[o, :] . x_dec[c, :].
bool sm60_hfma2_mmvq(int type, const void* weights, const void* x_dec, float* y,
                     int n_in, int n_out, int ncols, void* stream);

/// Grouped expert FP16x2 (__hfma2) decode/verify MMVQ. Negative `w_index` entries are skipped cleanly.
bool sm60_hfma2_mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes,
                             const void* x_dec, std::size_t x_stride_bytes, float* y,
                             int n_in, int n_out, int n_group, int ncols,
                             const std::int32_t* w_index, void* stream);

// ---- Part 3: FP16x2 (__hfma2) Head-Grouped G = 8 Split-K MLA Attention (ZERO __dp4a instructions)

bool sm60_hfma2_mla_supported(int kv_lora, int n_rot, int n_head, int kv_format,
                              int device = -1, bool allow_any_fp16x2 = false);
int sm60_hfma2_mla_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel = 0, int device = -1);
bool sm60_hfma2_mla_partials(const Sm60MlaArgs& a, void* stream);
bool sm60_hfma2_mla_merge(const float* part, const float* pmd, const float* sinks,
                           int kv_lora, int n_head, int n_tok, int n_split,
                           float* latent_out, void* stream);
bool sm60_hfma2_mla_run(const Sm60MlaArgs& a, void* stream);

/// Zero-env dispatch telemetry counters for QA sign-off.
struct PascalSm60Hfma2Stats {
    std::uint64_t gemm_launches = 0;
    std::uint64_t fp16_cublas_launches = 0;
    std::uint64_t mmvq_launches = 0;
    std::uint64_t mla_partial_launches = 0;
    std::uint64_t mla_merge_launches = 0;
};

PascalSm60Hfma2Stats pascal_sm60_hfma2_stats();
void pascal_sm60_hfma2_reset_stats();

}  // namespace strata::hy4_flash::sm60
