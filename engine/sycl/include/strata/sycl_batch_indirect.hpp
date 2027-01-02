// engine/sycl/include/strata/sycl_batch_indirect.hpp
// SYCL-only device-side batch slot table and indirect multi-slot kernel declarations.
// Under STRATA_KQP_B70=1, all batch state kernels read per-row/per-group slot descriptors
// from a fixed device table allocated once in Verifier::init_slots(), so:
//   1. All 64/128 rows execute in ONE launch per layer (collapsing ~5,600 per-row launches).
//   2. Level-Zero command-list graphs depend only on bucket size B in {1,2,4,8,16,32,64,128},
//      never on which slots are active -> ZERO graph recaptures during slot ramp-up/down!
//   3. Plain 1-row-per-slot batch windows self-commit GDN/conv state in place -> saves 4.03 GB
//      DRAM read/window and eliminates the second commit graph and host wait.
#pragma once

#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

/// Device-side descriptor for one (slot, QSA-layer) state.
struct SyclQsaSlotDesc {
    QsaAttnPools pools{};
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    float* idx_tail = nullptr;
    float* idx_dead = nullptr;
    float* idx_pooled = nullptr;
    int32_t* idx_block_pos = nullptr;
    int32_t max_cells = 0;
    int32_t kv_kind = 0;   // 0=f16, 1=int8, 2=q4, 3=hybrid(k8v4)
};

/// Device-side per-window routing metadata copied once at the top of a bucketed batch graph.
/// Every entry with slot < 0 is a padded/inactive row in the bucket and performs no state mutation.
struct SyclBatchMeta {
    const int32_t* brow = nullptr;       ///< [B] slot id per row, or -1 for padded rows
    const int32_t* grp_slot = nullptr;   ///< [B] slot id per contiguous group, or -1 for unused
    const int32_t* grp_first = nullptr;  ///< [B] starting row index of group g
    const int32_t* grp_ntok = nullptr;   ///< [B] row count of group g (0 for unused)
    const int32_t* n_groups = nullptr;   ///< [1] number of active groups in [0, B]
};

// ---- Indirect GDN batch kernels (verify_kernels.dp.cpp) ----
void gdn_conv_l2_batch_indirect(float* const* slot_gdn_base, int64_t gdn_layer_offset, int64_t conv_offset,
                                const SyclBatchMeta& meta, int max_groups, const float* qkv, const float* conv_w,
                                float* h, int channels, int qk_heads, float eps, bool self_commit, void* stream);

void gdn_conv_commit_batch_indirect(float* const* slot_gdn_base, int64_t gdn_layer_offset, int64_t conv_offset,
                                    const SyclBatchMeta& meta, int max_groups, const float* qkv, int channels,
                                    const int32_t* commitb, int64_t commit_stride, void* stream);

void gdn_step_norm_batch_indirect(float* const* slot_gdn_base, int64_t gdn_layer_offset,
                                  const SyclBatchMeta& meta, int max_groups, const float* h, int conv_channels,
                                  const float* gate, const float* beta, const float* z, const float* gamma,
                                  float eps, float* y, int h_k, int h_v, bool self_commit, bool commit_replay,
                                  const int32_t* commitb, int64_t commit_stride, void* stream);

// ---- Indirect QSA KV / indexer / attention batch kernels ----
void kv_append_q8_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                 const int32_t* brow, int n_rows, const int32_t* steps, int step_stride,
                                 const float* kcur, const float* vcur, int cur_stride,
                                 const QsaShapes& s, void* stream);

void qsa_indexer_append_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                       const SyclBatchMeta& meta, int max_groups, const float* raw,
                                       const int32_t* steps, int step_stride, const int32_t* commitb,
                                       int64_t commit_stride, bool use_commit_pos, const float* gamma,
                                       float epsilon, const QsaShapes& s, const RopeScaling& scaling,
                                       void* stream);

void qsa_tail_copy_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                  const SyclBatchMeta& meta, int max_groups, float* tail_snap_base,
                                  int64_t tail_floats, bool restore, void* stream);

void qsa_block_scores_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                     const int32_t* brow, int n_rows, const float* q_idx,
                                     const int32_t* steps, int64_t max_blocks, const QsaShapes& s,
                                     float* scores, void* stream);

void qsa_decode_attn_batch_indirect(const SyclQsaSlotDesc* qsa_slots, int n_slots, int qi, int n_qsa,
                                    const int32_t* brow, int n_rows, const float* q, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s,
                                    float* scratch, float* attn, void* stream);

// ---- Indirect PLE batch kernels (native_ple_postops.dp.cpp & verify_kernels.dp.cpp) ----
void native_ple_postops_batch_indirect(float* key, float* hidden, const float* value, float* const* slot_ple_hist,
                                       const SyclBatchMeta& meta, int T, const PleWeights& w, float* query_norm,
                                       float* gated, float* gate, float* hist_snap, bool self_commit, void* stream);

void ple_hist_commit_batch_indirect(float* const* slot_ple_hist, const SyclBatchMeta& meta, int max_groups,
                                    const float* hist_snap, int64_t hist_floats, const int32_t* commitb,
                                    int64_t commit_stride, void* stream);

}  // namespace strata::kernels
