#pragma once

#include <cstdint>

namespace strata::kernels {

bool ep2_bf16_wire();
struct SamplerSlotRow;
// Each shard produces 64 (global id, float bits) pairs per row. Scratch
// holds one such list per 4096 logits. A negative logits_row skips the row.
void ep2_candidates(const float* logits, int width, int offset, int vocab, const SamplerSlotRow* rows,
                    int count, void* scratch, void* pairs, void* stream);
void ep2_sample(const void* local, const void* remote, const SamplerSlotRow* rows,
                int count, int vocab, int* out, void* stream);

// Each half row has up to two V ranges, plus Q and K in the conv history.
// Offsets map local columns to the corresponding full-state columns.
struct Ep2GdnTransfer {
    struct Row {
        int end[4], offset[4];
    } state[2], conv[2];
    int state_size, pitch, stride;
};

void ep2_transfer_gdn(float* full, float* local, float* staged, int layers,
                      Ep2GdnTransfer layout, bool split, void* stream);


void ep2_window_prologue(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss, void* stream);

void ep2_prologue_copy(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss,
                       int32_t* tok, const int32_t* m_tok, int n_tok,
                       int32_t* step, const int32_t* m_step, int n_step,
                       int32_t* pos, const int32_t* m_pos, int n_pos, void* stream,
                       unsigned long long* stamp_out = nullptr);

void ep2_allreduce_f32(float* x, int n_floats, float* peer_buf, const float* local_buf, int stride_floats,
                       uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                       const uint32_t* d_win_gen, uint32_t step, int rank, unsigned long long timeout_cycles,
                       void* stream, unsigned long long* spin_ns = nullptr,
                       unsigned long long* stamp_out = nullptr);

void ep2_miss_publish(const float* x, const int32_t* ids, const int32_t* res_union_layer, int n_expert,
                      int n_tok, int n_embd, int k, int layer, float* m_x, int32_t* m_ids,
                      int32_t* m_miss_layer, uint32_t* m_miss_seq, uint32_t* d_miss_seq, uint32_t* d_has_miss,
                      unsigned long long* d_miss_layers, void* stream);

void ep2_wait_miss_ack(const uint32_t* d_has_miss, const uint32_t* m_miss_ack, uint32_t* err_flag,
                       unsigned long long timeout_cycles, void* stream,
                       unsigned long long* spin_ns = nullptr);

void ep2_moe_combine_local(const float* hit_out, const int32_t* p_dst, const int32_t* p_count_entries,
                           const float* weights, const float* shared, float* bo_out, int n_tok, int n_embd, int k,
                           const float* m_ymiss, const int32_t* ids, const int32_t* res_union_layer, int n_expert,
                           const uint32_t* d_has_miss, unsigned long long* d_hit_count, void* stream);

void ep2_head_push_argmax(const float* max_val, const int32_t* max_idx, int n_tok,
                          float* peer_val_buf, int32_t* peer_idx_buf, uint32_t* peer_flag,
                          const uint32_t* d_win_gen, void* stream,
                          unsigned long long* stamp_out = nullptr);

void ep2_head_wait_argmax(const uint32_t* local_flag, uint32_t* err_flag, const uint32_t* d_win_gen,
                          unsigned long long timeout_cycles, void* stream,
                          unsigned long long* spin_ns = nullptr);

void ep2_head_wait_merge_done(const float* v0, const int32_t* i0,
                              const float* local_v1, const int32_t* local_i1,
                              int n_tok, int32_t* m_out, uint32_t* m_win_done,
                              const uint32_t* local_flag, uint32_t* err_flag,
                              const uint32_t* d_win_gen, unsigned long long timeout_cycles,
                              void* stream, unsigned long long* spin_ns = nullptr,
                              unsigned long long* stamp_out = nullptr);

void ep2_signal_done(uint32_t* m_win_done, void* stream);

size_t ep2_logits_max_sumexp_half_scratch_bytes();

void ep2_logits_max_sumexp_half(const float* logits, int n_rows, int row_offset,
                                void* scratch, float* stat_out, void* stream);

void ep2_logits_merge_select_prob(const float* stat0, const float* stat1,
                                  const float* R_src, int64_t R_stride,
                                  const int32_t* row_dev, float* R_dst,
                                  int32_t* out_ids, float* out_probs,
                                  int32_t* tok_dst, int32_t* m_out,
                                  int j, float* m_prob, void* stream);

void ep2_share_selection(int32_t* ids, const int32_t* steps, int32_t* mailbox, int width, int rows, int rank, int owner_rank,
                         uint32_t* error, const uint32_t* generation, unsigned long long timeout, void* stream);

void ep2_copy_kv_head_bytes(uint8_t* dst, const uint8_t* src, int64_t n_pages, int64_t head_stride_bytes,
                            int head_idx, bool pack_to_single, void* stream);

void ep2_scatter_rows_f32(const float* src, float* dst, int dst_off, int slice_rows, int dst_stride, int T,
                          void* stream);

void ep2_scatter_cols_f16(const uint16_t* src, uint16_t* dst, int rows, int src_stride, int dst_stride,
                          int src_col_off, int dst_col_off, int cols, void* stream);

void ep2_qsa_gate_quantize_q8_1(const float* attn, const float* q_full, void* xq_out,
                                int n_tok, int n_head, int head_dim, void* stream);

void ep2_hc_q8_pascal_multi(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                            const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
                            const uint8_t* q8_inject, const uint16_t* w_inject,
                            float eps, int n_tok, float* scratch, float* rs_out,
                            float* inject_out, float* mixed_out, void* q8_mixed_out, void* stream);

void ep2_hc_q8_split_multi(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                           const float* w_norm, const uint8_t* q8_down_half, const uint8_t* q8_up_half,
                           int up_stream_stride, const uint8_t* q8_inject, const uint16_t* w_inject,
                           float eps, int n_tok, float* scratch, float* rs_out, float* lo_out,
                           float* inject_out, float* mixed_out, void* q8_mixed_out,
                           float* peer_buf, const float* local_buf, int stride_floats,
                           uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                           const uint32_t* d_win_gen, uint32_t& step, int rank,
                           unsigned long long timeout_cycles, void* stream);

void ep2_route_plan_publish_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                                  const int32_t* res_layer, const uint8_t* cache_base,
                                  const unsigned long long* slot_off, long long blob,
                                  int32_t* plan, long long capx,
                                  const float* x, const int32_t* res_union_layer, int n_embd, int layer,
                                  float* m_x, int32_t* m_ids, int32_t* m_miss_layer, uint32_t* m_miss_seq,
                                  uint32_t* d_miss_seq, uint32_t* d_has_miss,
                                  unsigned long long* d_miss_layers, void* stream,
                                  int32_t* m_all_ids = nullptr,
                                  unsigned long long* d_group_count = nullptr,
                                  unsigned long long* stamp_out = nullptr);

void ep2_moe_combine_allreduce(const float* hit_out, const int32_t* p_dst, const int32_t* p_count_entries,
                               const float* weights, const float* shared, const float* sh_g,
                               float* bo_out, int n_tok, int n_embd, int k,
                               const float* m_ymiss, const int32_t* ids, const int32_t* res_union_layer,
                               int n_expert, const uint32_t* d_has_miss, const uint32_t* m_miss_ack,
                               unsigned long long* d_hit_count,
                               float* peer_buf, const float* local_buf, int stride_floats,
                               uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                               const uint32_t* d_win_gen, uint32_t step, int rank,
                               unsigned long long timeout_cycles, void* stream,
                               unsigned long long* spin_miss_ns = nullptr,
                               unsigned long long* spin_ar_ns = nullptr,
                               unsigned long long* stamp_out = nullptr);

}  // namespace strata::kernels
