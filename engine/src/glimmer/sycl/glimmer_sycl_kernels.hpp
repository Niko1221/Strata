#pragma once
// engine/src/glimmer/sycl/glimmer_sycl_kernels.hpp
// Declarations for all Muse-Glimmer 1.5 + DFlash-2 + C1-C64 SYCL & Xe2 ESIMD XMX kernels.

#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::sycl_kernels {

// ---- Core Norms, Activations & Q8_1 Quantization (glimmer_sycl_kernels.dp.cpp) ----

void launch_set_int(sycl::queue& q, int* dst, int val);
void launch_add_f32(sycl::queue& q, float* dst, const float* src, int64_t n);
void launch_scale_f32(sycl::queue& q, float* y, int64_t n, float scale);
void launch_f32_to_bf16(sycl::queue& q, const float* src, uint16_t* dst, int64_t n);
void launch_f32_to_f16(sycl::queue& q, const float* src, uint16_t* dst, int64_t n);
void launch_interleave_kv_rows(sycl::queue& q, const float* k, const float* v, float* kv_out, int T, int kv_dim);
void launch_copy_tap_2d(sycl::queue& q, float* taps_dst, int tap_idx, const float* res_src, int T, int H);

// A target verification window must use the same reductions and rounding
// as one decode row. Prefill and the draft model still dispatch on the full
// batch. Full-width SwiGLU already qualifies for Wave-2 with just one row.
inline constexpr int kW2QuantMinElements = 16384;
struct VerifyWindow {
    int rows = 0;
    bool allow_w2_quant(int elements) const {
        return rows == 0 || elements / rows >= kW2QuantMinElements;
    }
};

void launch_rmsnorm(sycl::queue& q, const float* x, const float* w, float* y, int T, int n_embd, float eps,
                    VerifyWindow verify = {});
void launch_rmsnorm_q8_1(sycl::queue& q, const float* x, const float* w, float* y,
                         Q81BlockRaw* y_q8, int T, int n_embd, float eps, VerifyWindow verify = {});
void launch_residual_rmsnorm(sycl::queue& q, float* res, const float* branch,
                             const float* post_w, const float* next_w, float* out_norm,
                             int T, int n_embd, float post_eps, float pre_eps,
                             VerifyWindow verify = {});
// Target Q4_K only. The packed tile omits the half-block sums and split-16 storage.
void launch_bmg_residual_f32_16(sycl::queue& q, float* res, const float* branch,
                                const float* post_w, const float* next_w, float* dst,
                                float post_eps, float pre_eps,
                                VerifyWindow verify = {});
void launch_bmg_q4k_pack16(sycl::queue& q, const float* input, const float* up, Q81Tile16* tiles,
                           VerifyWindow verify = {});
void launch_bmg_q4k_linear16(sycl::queue& q, const void* weights, const Q81Tile16* tiles,
                             float* out, int K, int N, const sycl_rt::SyclIqTables& tbl);

void launch_bmg_residual_bf16_6656(sycl::queue& q, float* res, const float* branch,
                                    const float* post_w, const float* next_w, uint16_t* dst, float* scratch,
                                    int T, float post_eps, float pre_eps);
void launch_residual_rmsnorm_q8_1(sycl::queue& q, float* res, const float* branch,
                                  const float* post_w, const float* next_w, float* out_norm,
                                  Q81BlockRaw* out_q8, int T, int n_embd, float post_eps, float pre_eps,
                                  VerifyWindow verify = {});

void launch_quantize_q8_1(sycl::queue& q, const float* x, Q81BlockRaw* y, int n_total, VerifyWindow verify = {});
void launch_attn_gate(sycl::queue& q, float* attn_out, const float* gate, int n_total);
void launch_attn_gate_quant_q8_1(sycl::queue& q, const float* attn_out, const float* gate,
                                 Q81BlockRaw* y_q8, int n_total, VerifyWindow verify = {});
void launch_swiglu_bf16(sycl::queue& q, const float* gate, const float* up, uint16_t* dst, int n_total);
void launch_swiglu_inplace(sycl::queue& q, float* gate_io, const float* up, int n_total);
void launch_swiglu_quant_q8_1(sycl::queue& q, float* gate_io, const float* up,
                              Q81BlockRaw* y_q8, int n_total, bool write_f32, VerifyWindow verify = {});

// ---- QK-Norm + RoPE + KV Writers (Solo, Stacked, Paged; All 6 KV Formats) ----

void launch_qk_norm_rope_kv(sycl::queue& q, KvCacheFmt fmt,
                            float* q_buf, const float* k_buf, const float* v_buf, bool kv_stacked,
                            const float* q_norm, const float* k_norm,
                            void* cache_k, void* cache_v,
                            const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                            float eps, float rope_base, bool use_rope, int kv_cap,
                            bool interleaved_rope = true);

void launch_qk_norm_rope_kv_paged(sycl::queue& q, KvCacheFmt fmt,
                                  float* q_buf, const float* kv_stacked_buf,
                                  const float* q_norm, const float* k_norm,
                                  void* cache_k, void* cache_v,
                                  const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                  const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                  int B, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int swa_cap);

// ---- Attention Suite (Solo Split-KV Decode/Verify, Tiled Prefill, DFlash GQA-4, Paged C1..C64) ----

// Optional BMG scratch holds two FP32 planes of length * 256 elements from
// position first. Direct Q4_K tiles cover all 16 rows of a 4096-wide output.
void launch_solo_attention(sycl::queue& q, KvCacheFmt fmt,
                           const float* q_buf, const void* cache_k, const void* cache_v,
                           float* out, float* part_o, float* part_m, float* part_l,
                           const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                           int sw_win, int kv_cap, float scale, int num_splits,
                           const float* fused_attn_gate = nullptr,
                           Q81BlockRaw* fused_out_q8_1 = nullptr,
                           float* stage = nullptr, int first = 0, int length = 0, Q81Tile16* tiles = nullptr);

void launch_dflash_attention_fp16(sycl::queue& q,
                                  const float* q_buf, const void* cache_k, const void* cache_v,
                                  float* out, float* part_o, float* part_m, float* part_l,
                                  const int* d_kv_len, int T, int n_head, int n_kv, int head_dim,
                                  int sw_win, int kv_cap, float scale, int num_splits);

void launch_gqa_paged_batched_decode(sycl::queue& q, KvCacheFmt fmt,
                                     const float* q_buf, const void* cache_k, const void* cache_v,
                                     const float* attn_gate, float* out,
                                     const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                     const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                     int B, int n_head, int n_kv, int head_dim,
                                     int sw_win, int swa_cap, float scale,
                                     Q81BlockRaw* fused_out_q8_1 = nullptr,
                                     float* part_o = nullptr, float* part_m = nullptr, float* part_l = nullptr,
                                     int num_splits = 1);

// Fetch a live span of the two-head FP16 KV cache (128 elements per head).
void launch_bmg_prefetch_kv(sycl::queue& q, const void* cache_k, const void* cache_v,
                            int first, int end, int kv_cap);

// Xe2 ESIMD FP16 XMX FlashAttention-2 Prefill (GQA-16, head_dim=128, T > 64, 0 B spill).
bool launch_esimd_flash_prefill_gqa16(sycl::queue& q, KvCacheFmt fmt,
                                      const float* q_buf, const void* cache_k, const void* cache_v,
                                      float* out, const int* d_pos, int T,
                                      int n_head, int n_kv, int head_dim,
                                      int sw_win, int kv_cap, float scale);

// ---- DFlash-2 Conv & Selector Chain15 ----

void launch_fill_mask_rows(sycl::queue& q, float* df_x, const float* df_mask_emb, int M, int H);
void launch_dflash_conv_q8_1(sycl::queue& q, const float* x, const float* delta, const float* base,
                             float* out_f32, Q81BlockRaw* out_q8_1, int rows, int H, int side);
void launch_dflash_conv_add_rmsnorm_q8_1(sycl::queue& q, float* res_io, const float* branch,
                                         const float* delta, const float* base, const float* norm_w,
                                         float* out_norm, Q81BlockRaw* out_q8_1,
                                         int rows, int H, int side, float eps, int norm_row_start = 0);
void launch_dflash_selector_chain15(sycl::queue& q,
                                    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                    const DraftCand* cand, const float* gate,
                                    int32_t* out_ids, float* out_cand_q, const int32_t* d_anchor,
                                    int rank, int vocab, const uint8_t* cand_cnt);

// ---- Logits Epilogue, Argmax, TopK-16, Sparse Penalties ----

void launch_softcap_scale(sycl::queue& q, float* logits, int64_t total, float scale, float softcap);
void launch_logits_epilogue_argmax(sycl::queue& q, const float* raw_logits, DraftCand* part_scratch,
                                   int32_t* out_ids, int T, int vocab, float scale, float softcap);
void launch_argmax_plain(sycl::queue& q, const float* logits, DraftCand* part_scratch,
                         int32_t* out_ids, int T, int vocab);
void launch_logits_epilogue_topk16(sycl::queue& q, const float* raw_logits,
                                   DraftCand* part_scratch, uint8_t* part_cnt_scratch,
                                   DraftCand* out_cands, uint8_t* out_cnt,
                                   int T, int vocab, float scale, float softcap);
void launch_apply_penalties_sparse(sycl::queue& q, float* logits, int vocab,
                                   const int32_t* rows, const int32_t* ids, const int32_t* cnts,
                                   int n_entries, float pen_rep, float pen_freq, float pen_pres);

// ---- Universal Quantized GEMV (All 22 Quant Types) & Tiled Dequant (All 25 Types) (glimmer_sycl_kquant.dp.cpp) ----

bool launch_gemv_q8_1(sycl::queue& q, int qtype, const void* W, const Q81BlockRaw* X_q8_1,
                      float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl);

bool launch_gemv_ffn_swiglu_q8_1(sycl::queue& q,
                                 int qt_gate, const void* W_gate,
                                 int qt_up, const void* W_up,
                                 const Q81BlockRaw* X_q8_1,
                                 float* Y_f32, Q81BlockRaw* Y_q8_out,
                                 int K, int N, int T, const sycl_rt::SyclIqTables& tbl);

bool launch_dequant_tile_bf16(sycl::queue& q, int qtype, const void* W, uint16_t* dst_bf16,
                              int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl);

bool launch_dequant_tile_bf16_soa16(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_bf16,
                                    int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl);

bool launch_dequant_tile_f16(sycl::queue& q, int qtype, const void* W, uint16_t* dst_f16,
                             int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl);

// ---- Pure-ESIMD Xe2 XMX Dense GEMM & Quantized INT8 DPAS Verify/Batch (glimmer_sycl_xmx_esimd.dp.cpp) ----

void launch_xmx_dense_gemm_bf16(sycl::queue& q, const uint16_t* W, int lda,
                                const uint16_t* X, int ldx, float* Y, int ldy,
                                int N, int T, int K, float alpha, float beta);

void launch_xmx_dense_gemm_f16(sycl::queue& q, const uint16_t* W, int lda,
                               const uint16_t* X, int ldx, float* Y, int ldy,
                               int N, int T, int K, float alpha, float beta);

void launch_xmx_dense_gemm_f32(sycl::queue& q, const float* W, int lda,
                               const float* X, int ldx, float* Y, int ldy,
                               int N, int T, int K, float alpha, float beta);

// Load-time in-place SOA-16 tile repacking (+0.0 MiB extra VRAM) & activation tile packer.
bool is_soa16_qtype(int qtype) noexcept;
bool launch_repack_soa16(sycl::queue& q, int qtype, void* W, void* scratch, size_t scratch_bytes, int K, int N);

// Lossless VRAM-headroom IQ* -> Fast Native SOA-16 repacking (0 quality loss, 0 SLM grid at runtime!).
int fast_iq_target_qtype(int src_qtype) noexcept;
size_t fast_iq_bytes(int fast_qtype, int K, int N) noexcept;
bool launch_repack_iq_to_fast_soa16(sycl::queue& q, int src_qtype, const void* W_raw, void* W_fast_soa16,
                                    int K, int N, const sycl_rt::SyclIqTables& tbl);

// Pure-ESIMD vectorized SOA-16 -> row-major or zero-transpose XMX-VNNI BF16 tile dequantizer (for fast T > 64 prefill).
bool launch_esimd_dequant_tile_bf16_soa16(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_bf16,
                                          int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl);
bool launch_esimd_dequant_tile_bf16_vnni(sycl::queue& q, int qtype, const void* W_soa16, uint16_t* dst_vnni,
                                         int row0, int tile_n, int K, const sycl_rt::SyclIqTables& tbl);
void launch_xmx_dense_gemm_bf16_vnni(sycl::queue& q, const uint16_t* W_vnni,
                                     const uint16_t* X, int ldx, float* Y, int ldy,
                                     int N, int T, int K, float alpha, float beta, bool prefetch_x = false);

void launch_pack_q8_1_tiles(sycl::queue& q, const Q81BlockRaw* X_q8_1,
                            Q81Tile16* dst_tiles, Q81Tile16Split* dst_split, int T, int nb32);

// Project K and V into the same row layout as a stacked KV weight.
// The input tile is the query projection's BF16 activation.
void launch_bmg_q4k_kv_prefill(sycl::queue& q, const void* wk, const void* wv, const uint16_t* x,
                               uint16_t* tile, float* kv, int T);

// BMG Q4_K FFN prefill, hidden size 6656, intermediate size 19968.
// tmp is the existing T x 19968 FP32 gate workspace.
void launch_bmg_q4k_gate_up(sycl::queue& q, const void* gate, const void* up,
                            const uint16_t* input, uint16_t* hidden, uint16_t* deq, float* tmp, int T);
void launch_bmg_q4k_down(sycl::queue& q, const void* weights, const uint16_t* hidden,
                         uint16_t* deq, float* out, int T);

// BMG target Q4_K, K=6656, widths 4096/256/256/4096, 9..16 tokens.
void launch_bmg_q4k_qkvg(sycl::queue& q, const void* wq, const void* wk, const void* wv, const void* wg,
                          const Q81BlockRaw* x, const Q81Tile16* tiles, const Q81Tile16Split* split,
                          float* yq, float* yk, float* yv, float* yg, int T);

// Pure-ESIMD Xe2 INT8 DPAS (8x16x32) quantized projection on SOA-16 repacked weights (T=1..64, 1-pass up to T=32!).
bool launch_esimd_xmx_q8_1_soa16(sycl::queue& q, int qtype, const void* W_soa16,
                                 const Q81BlockRaw* X_q8_1, const Q81Tile16* X_tiles,
                                 const Q81Tile16Split* X_split,
                                 float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl);

// Fallback non-repacked ESIMD XMX entry point (returns false -> callers use gemv_q8_1).
bool launch_esimd_xmx_q8_1(sycl::queue& q, int qtype, const void* W, const Q81BlockRaw* X_q8_1,
                           float* Y_f32, int K, int N, int T, const sycl_rt::SyclIqTables& tbl);

// Wave-2 native ESIMD INT8 XMX DPAS prefill v2 directly on SOA-16 tiles (GRF128, 0 B spill)
bool w2_prefill_active() noexcept;
size_t w2_q8k_act2_bytes(int M, int K) noexcept;
bool launch_w2_quantize_q8k(sycl::queue& q, const float* x_f32, void* act2_buf, size_t act2_cap_bytes,
                            int M, int K);
bool launch_w2_kquant_prefill_soa16(sycl::queue& q, int qtype, const void* W_soa16, const void* act2_buf,
                                    float* Y_f32, int M, int N, int K, float alpha = 1.0f);

// Wave-2 1-pass ESIMD GRF128 fused norms & Q8_1 quantizers (0 B spill)
bool launch_w2_rmsnorm_q8_1(sycl::queue& q, const float* x, const float* w, float* y,
                            Q81BlockRaw* y_q8, int T, int n_embd, float eps);
bool launch_w2_residual_rmsnorm_q8_1(sycl::queue& q, float* res, const float* branch,
                                     const float* post_w, const float* next_w, float* out_norm,
                                     Q81BlockRaw* out_q8, int T, int n_embd, float post_eps, float pre_eps);
bool launch_w2_q4k_pack16(sycl::queue& q, const float* input, const float* up, Q81Tile16* tiles);
bool launch_w2_quantize_q8_1(sycl::queue& q, const float* x, Q81BlockRaw* y, int n_total);
bool launch_w2_swiglu_quant_q8_1(sycl::queue& q, float* gate_io, const float* up,
                                 Q81BlockRaw* y_q8, int n_total, bool write_f32);
bool launch_w2_attn_gate_quant_q8_1(sycl::queue& q, const float* attn_out, const float* gate,
                                    Q81BlockRaw* y_q8, int n_total);

// Wave-2 ESIMD Q5_0 Split-KV Flash Attention (488 GB/s, GRF128, 0 B spill)
bool w2_kv5_active() noexcept;
size_t w2_kv5_cache_bytes(int n_kv, int head_dim, int cap) noexcept;
void launch_qk_norm_rope_only(sycl::queue& q, float* q_buf, float* k_buf, bool kv_stacked,
                              const float* q_norm, const float* k_norm,
                              const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                              float eps, float rope_base, bool use_rope, bool interleaved_rope = true);
void launch_w2_kv5_append(sycl::queue& q, const float* k_buf, const float* v_buf, bool kv_stacked,
                          void* cache_k, void* cache_v, int T, int n_kv, int head_dim, int cap, int pos0);
bool launch_w2_kv5_solo_attention(sycl::queue& q, const float* q_buf, const void* cache_k, const void* cache_v,
                                  float* out, int pos0, int T, int n_head, int n_kv, int head_dim,
                                  int sw_win, int cap, float scale);

// ---- Pure-ESIMD Xe2 Exact 2-Stage Bitplane LM Head (glimmer_sycl_bitplane_esimd.dp.cpp) ----

class SyclBitplaneHead {
public:
    static constexpr int kMaxT = 64;
    static constexpr int kRhoGroups = 8;

    SyclBitplaneHead() = default;
    ~SyclBitplaneHead() { reset(); }
    SyclBitplaneHead(const SyclBitplaneHead&) = delete;
    SyclBitplaneHead& operator=(const SyclBitplaneHead&) = delete;

    static bool supports_qtype(int qtype) noexcept { return qtype == 8 || qtype == 14; }
    bool ready() const noexcept { return built_; }
    size_t bytes() const noexcept { return alloc_bytes_; }

    bool build(sycl::queue& q, int qtype, const void* W, int K, int N,
               const sycl_rt::SyclIqTables& tbl);
    void reset();

    bool exact_argmax(sycl::queue& q, const void* W, int qtype,
                      const float* x_f32, const Q81BlockRaw* x_q8_1,
                      int T, int32_t* out_ids, const sycl_rt::SyclIqTables& tbl);

private:
    bool built_ = false;
    bool is_q8_ = false;
    int K_ = 0;
    int N_ = 0;
    int n_tiles_ = 0;
    int nb32_ = 0;
    size_t alloc_bytes_ = 0;
    sycl::queue* q_ = nullptr;

    uint32_t* hi_tiled_ = nullptr;
    uint16_t* d_tiled_ = nullptr;
    uint16_t* rho_sb_ = nullptr;
    float* x_norm_sb_ = nullptr;
    float* x_sum_ = nullptr;
    float* tile_hi_ = nullptr;
    float* tile_lo_ = nullptr;
    float* tile_val_ = nullptr;
    uint32_t* tile_row_ = nullptr;
    float* best_lo_ = nullptr;
    uint32_t* best_row_ = nullptr;
    uint32_t* surv_tiles_ = nullptr;
    uint32_t* surv_cnt_ = nullptr;
    Q81BlockRaw* local_q8_ = nullptr;
};

} // namespace strata::glimmer::sycl_kernels
