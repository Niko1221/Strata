// Cleanroom Pascal sm_61 (GTX 1080 Ti / Tesla P40 / GP102-GP106) Decode & MLA Kernel Suite:
//   1) 4x4 __dp4a Multi-Row Decode MMVQ (kR = 4 rows/warp, NC = 1..4 columns) with split-16 SMEM
//      IQ codebook staging (`sGrid`) and Activation-First streaming (0 B register spills).
//   2) Head-Grouped G = 8 Shared-KV Split-K MLA Attention with hardware __dp4a Q8_0 KV scoring,
//      8x global KV bandwidth reuse, and full CUDA-Graph per-query `d_n_kv_q` support!
//
// Strictly separated from Pascal GP100 (sm_60, Tesla P100) which has NO hardware __dp4a.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Cache format constants matching strata::hy4_flash::KvFormat.
constexpr int kSm61MlaF32  = 0;
constexpr int kSm61MlaF16  = 1;
constexpr int kSm61MlaQ8_0 = 2;
constexpr int kSm61MlaQ4_0 = 4;

// ===============================================================================================================
// Part 1: sm_61 4x4 __dp4a Multi-Row Decode MMVQ (kR = 4, NC = 1..4)
// ===============================================================================================================

/// True iff `device` (default: current CUDA device) supports Pascal sm_61 __dp4a decode (sm_61/62 or non-TC sm_75).
/// Strictly false on sm_60 (Tesla P100).
bool sm61_mmvq_device_supported(int device = -1);

/// True iff `type` is supported (IQ2_XXS, IQ2_S, Q2_K, Q3_K, Q8_0, Q4_K, Q6_K).
bool sm61_mmvq_type_supported(int type);

/// Standalone Rule-E decode-image quantizer (F32 [ncols, n_in] -> decode image [ncols, act_row_size(n_in)]).
void sm61_quantize_decode_act(const float* x, void* out_dec, int n_in, int ncols, void* stream);

/// Multi-row __dp4a decode MMVQ: y[c * n_out + o] = W[o, :] . x_dec[c, :].
/// `x_dec` uses Strata's decode activation image layout (own_decode.hpp, 16-byte aligned).
/// `r_override`: 0 = auto (kR = 4), 1 = R=1 (A/B baseline), 2 = R=2, 4 = R=4.
/// Supports any `ncols >= 1` (processes in NC <= 4 register-tiled chunks). Graph-capturable.
bool sm61_mmvq(int type, const void* weights, const void* x_dec, float* y,
               int n_in, int n_out, int ncols, void* stream, int r_override = 0);

/// Fused Gate + Up __dp4a decode MMVQ (R = 2 Gate + R = 2 Up = S = 4 weight streams sharing each activation load).
bool sm61_mmvq_pair(int type, const void* w_gate, const void* w_up, const void* x_dec,
                    float* y_gate, float* y_up, int n_in, int n_out, int ncols, void* stream);

/// Grouped expert __dp4a decode/verify MMVQ (kR = 4 rows/warp, NC <= 4 columns/group).
/// Negative entries in `w_index` skip that group cleanly (output untouched). Graph-capturable.
bool sm61_mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes,
                       const void* x_dec, std::size_t x_stride_bytes, float* y,
                       int n_in, int n_out, int n_group, int ncols,
                       const std::int32_t* w_index, void* stream);

// ===============================================================================================================
// Part 2: sm_61 Head-Grouped G = 8 Shared-KV Split-K MLA Attention (CUDA-Graph Per-Query d_n_kv_q!)
// ===============================================================================================================

struct Sm61MlaArgs {
    // ---- Queries (F32)
    // Default layout (when strides == 0):
    //   q_absorbed: [n_head, n_tok, kv_lora]  (qa_head = n_tok * kv_lora, qa_tok = kv_lora)
    //   q_pe      : [n_tok, n_head, n_rot]    (qr_tok  = n_head * n_rot,  qr_head = n_rot)
    const float* q_absorbed = nullptr;
    std::int64_t qa_tok = 0;
    std::int64_t qa_head = 0;
    const float* q_pe = nullptr;
    std::int64_t qr_tok = 0;
    std::int64_t qr_head = 0;

    // ---- Compressed KV Cache
    const void* kv_cmpr = nullptr;
    const void* k_pe = nullptr;
    int kv_format = kSm61MlaQ8_0;

    // ---- Geometry & Length
    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;
    int n_tok = 1;
    int n_kv = 0;                              ///< live KV length (when d_n_kv / d_n_kv_q are null)
    int n_kv_max = 0;                          ///< static capacity upper bound (graph-safe grid sizing; 0 -> n_kv)
    const std::int32_t* d_n_kv = nullptr;      ///< optional device scalar live KV length
    const std::int32_t* d_n_kv_q = nullptr;    ///< optional device [n_tok] per-query live KV lengths (CUDA-Graph DFly!)

    // ---- Causal / Sliding Window / Sparse Visibility
    const std::int32_t* q_pos = nullptr;       ///< optional device [n_tok] query positions
    const std::int32_t* kv_pos = nullptr;      ///< optional device [n_kv_max] slot positions
    int causal_window = 0;                     ///< 0 = full causal; >0 = keep (q_pos - kv_pos < causal_window)
    float kq_scale = 1.0f;                     ///< 1 / sqrt(qk_head_dim)
    const std::int32_t* sel_slots = nullptr;   ///< optional gathered slot list [n_tok, n_sel] (-1 = padding)
    int n_sel = 0;
    const std::uint32_t* sel_mask = nullptr;   ///< optional per-query slot bitmask [n_tok, mask_words]
    int mask_words = 0;

    // ---- Outputs & Split-K Scratch (identical layout to attention.cu `mla_merge_k`)
    const float* sinks = nullptr;              ///< optional [n_head] attention-sink logits (folded in merge / direct)
    float* part = nullptr;                     ///< [n_head, n_tok, n_split, kv_lora] partials buffer
    float* pmd = nullptr;                      ///< [n_head, n_tok, n_split, 2] (max, denom) buffer
    float* latent_out = nullptr;               ///< [n_head, n_tok, kv_lora] final normalized output
    int n_split = 0;                           ///< 0 = automatic wave-aware split count
};

/// True iff `device` supports sm_61 G=8 shared-KV MLA and geometry/format are supported.
bool sm61_mla_supported(int kv_lora, int n_rot, int n_head, int kv_format, int device = -1);

/// Wave-aware split count suggestion for Pascal sm_61 (bounded by [1, 256]).
int sm61_mla_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel = 0, int device = -1);

/// Launch ONLY the G=8 shared-KV split-K partial kernel (writes `part` and `pmd`). Graph-capturable.
bool sm61_mla_partials(const Sm61MlaArgs& a, void* stream);

/// Merge split-K partials into `latent_out` ([n_head, n_tok, kv_lora]), folding optional per-head `sinks`.
bool sm61_mla_merge(const float* part, const float* pmd, const float* sinks,
                    int kv_lora, int n_head, int n_tok, int n_split,
                    float* latent_out, void* stream);

/// Full split-K attention: launches partials + merge (or single-pass direct write when n_split == 1).
bool sm61_mla_run(const Sm61MlaArgs& a, void* stream);

/// Zero-env dispatch telemetry counters for QA sign-off.
struct PascalSm61DecodeMlaStats {
    std::uint64_t mmvq_launches = 0;
    std::uint64_t mmvq_pair_launches = 0;
    std::uint64_t mmvq_grouped_launches = 0;
    std::uint64_t mla_partial_launches = 0;
    std::uint64_t mla_merge_launches = 0;
};

PascalSm61DecodeMlaStats pascal_sm61_decode_mla_stats();
void pascal_sm61_decode_mla_reset_stats();

}  // namespace strata::hy4_flash::own
