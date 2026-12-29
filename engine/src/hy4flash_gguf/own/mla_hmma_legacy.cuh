// Cleanroom FP16 HMMA Split-KV MLA Attention for Volta (sm_70) and Turing (sm_75).
//
// Replaces the slow scalar mla_attend_group_k / mla_attend_split_k path on pre-Ampere Tensor-Core GPUs:
//   - Volta  (sm_70, Tesla V100 / Titan V): mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (512 FMA/clk/SM)
//   - Turing (sm_75, RTX 20xx / TITAN RTX / Quadro RTX / Tesla T4): mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//
// Geometry: R = kv_lora = 512, P = n_rot = 64, n_head multiple of 16 (32 on Hy4.1-Flash).
// Cache formats (matching KvFormat in kv_cache.hpp):
//   - 0 = F32  (kv_cmpr: float[cap, 512],  k_pe: float[cap, 64])
//   - 1 = F16  (kv_cmpr: __half[cap, 512], k_pe: __half[cap, 64])
//   - 2 = Q8_0 (kv_cmpr: 512 int8 + 16 __half scales = 544 B/row, k_pe: __half[cap, 64])
//   - 4 = Q4_0 (kv_cmpr: 256 packed nibbles + 16 __half scales = 288 B/row, k_pe: __half[cap, 64])
//
// Outputs match Hy4.1's attention.cu `mla_merge_k` layout verbatim:
//   - part: [n_head][n_tok][n_split][512] unnormalized online-softmax latent sums
//   - pmd : [n_head][n_tok][n_split][2]   (chunk_max, chunk_denom)
//   - latent_out (optional merge / direct): [n_head][n_tok][512] final normalized latent rows
//
// Supports dense causal, sliding window (SWA), live device KV length (scalar or per-query),
// sparse gathered slot list (`sel_slots`), and sparse bitmask (`sel_mask`), with zero host syncs.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Cache format constants matching strata::hy4_flash::KvFormat.
constexpr int kMlaLegacyF32  = 0;
constexpr int kMlaLegacyF16  = 1;
constexpr int kMlaLegacyQ8_0 = 2;
constexpr int kMlaLegacyQ4_0 = 4;

struct MlaHmmaLegacyArgs {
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
    int kv_format = kMlaLegacyF16;

    // ---- Geometry & Length
    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;
    int n_tok = 1;
    int n_kv = 0;                       ///< live KV length (when d_n_kv / d_n_kv_q are null)
    int n_kv_max = 0;                   ///< reserved capacity upper bound (graph-safe grid sizing; 0 -> n_kv)
    const std::int32_t* d_n_kv = nullptr;     ///< optional device scalar live KV length
    const std::int32_t* d_n_kv_q = nullptr;   ///< optional device [n_tok] per-query live KV lengths

    // ---- Causal / Sliding Window / Sparse Visibility
    const std::int32_t* q_pos = nullptr;      ///< optional device [n_tok] query positions
    const std::int32_t* kv_pos = nullptr;     ///< optional device [n_kv_max] slot positions
    int causal_window = 0;                    ///< 0 = full causal; >0 = keep (q_pos - kv_pos < causal_window)
    float kq_scale = 1.0f;                    ///< 1 / sqrt(qk_head_dim)
    const std::int32_t* sel_slots = nullptr;  ///< optional gathered slot list [n_tok, n_sel] (-1 = padding)
    int n_sel = 0;
    const std::uint32_t* sel_mask = nullptr;  ///< optional per-query slot bitmask [n_tok, mask_words]
    int mask_words = 0;

    // ---- Outputs & Split-K Scratch
    const float* sinks = nullptr;             ///< optional [n_head] attention-sink logits (folded in merge)
    float* part = nullptr;                    ///< [n_head, n_tok, n_split, kv_lora] partials buffer
    float* pmd = nullptr;                     ///< [n_head, n_tok, n_split, 2] (max, denom) buffer
    float* latent_out = nullptr;              ///< [n_head, n_tok, kv_lora] final merged output (for _run)
    int n_split = 0;                          ///< 0 = automatic wave-aware split count
};

/// True iff the device (default: current CUDA device) is Volta sm_70 or Turing Tensor-Core sm_75
/// and the geometry/format are supported.
bool mla_hmma_legacy_supported(int kv_lora, int n_rot, int n_head, int kv_format, int device = -1);

/// Wave-aware split count suggestion (bounded by [1, 256]).
int mla_hmma_legacy_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel = 0, int device = -1);

/// Launch ONLY the split-K partial kernel (writing `part` and `pmd` in exact `mla_merge_k` layout).
/// Auto-dispatches sm_70 (m8n8k4) or sm_75 (m16n8k8). Returns true on launch.
bool mla_hmma_legacy_partials(const MlaHmmaLegacyArgs& a, void* stream);

/// Merge split-K partials into `latent_out` ([n_head, n_tok, kv_lora]), folding optional per-head `sinks`.
bool mla_hmma_legacy_merge(const float* part, const float* pmd, const float* sinks,
                           int kv_lora, int n_head, int n_tok, int n_split,
                           float* latent_out, void* stream);

/// Full split-K attention: launches partials + merge (or single-pass direct write when n_split == 1).
bool mla_hmma_legacy_run(const MlaHmmaLegacyArgs& a, void* stream);

/// Explicit arch launch entry points (for unit testing / benchmarking).
bool mla_hmma_legacy_partials_sm75(const MlaHmmaLegacyArgs& a, void* stream);
bool mla_hmma_legacy_partials_sm70(const MlaHmmaLegacyArgs& a, void* stream);

/// Zero-env dispatch telemetry counters for QA sign-off.
struct MlaHmmaLegacyStats {
    std::uint64_t sm75_launches = 0;
    std::uint64_t sm70_launches = 0;
    std::uint64_t merge_launches = 0;
};

MlaHmmaLegacyStats mla_hmma_legacy_stats();
void mla_hmma_legacy_reset_stats();

}  // namespace strata::hy4_flash::own
