// ncx_kernels.hpp - host-callable launchers of the ncx kernels (ncx_kernels.cu)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ncx {

struct ExpDesc {
    const uint8_t* base;  // device pointer to the expert slab (w1 at +0, w2 at +w2off)
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // bit0 w1 fwht128, bit1 w2 fwht128
};

struct ExpertScratch {
    float* zp = nullptr;  // [T,768]
    float* zh = nullptr;  // [T,768]
    float* h = nullptr;   // [P,4096]
    float* a = nullptr;   // [P,4096] (unused since the activation is fused into the w2 kernel)
    const __nv_bfloat16* z = nullptr;  // latent input of the current call
    float* y = nullptr;   // [P,768]
    int8_t* aq = nullptr; // [P,8192] activation planes of the second matrix (Ampere int8 expert path, ncx_sm86_experts.cuh)
    float* as = nullptr;  // [P,32] its per-128 scales
};

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st);
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p, float* out,
                       cudaStream_t st);
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st);
extern void (*g_probe)(const char*);
extern int g_expert_mode;
extern int g_trunk_dp;  // Ampere class: dp4a single-token trunk GEMV (ncx_sm86_trunk.cuh)
extern int g_expert_i8;  // Ampere class (ncx_sm86_experts.cuh): 1 = int8 activations, 2 = 16-bit activations (two int8 planes); needs ExpertScratch::aq / as
void set_expert_shapes(int w1r, int w2p, int int8);
void set_grouped_prefill(bool on);
void set_grouped_dp4a(int mode);
void set_grouped_i8(int mode);  // sp-pp: 0 TF32 grouped experts, 1 / 2 INT8 mma grouped experts (ncx_expert_grouped_i8.inc)
void set_expert_f16(bool on);  // sm_60 FP16 HFMA2 decode experts (ncx_s60_decode.cuh)
void set_grouped_f16(bool on);  // sp-pp-old: FP16 wmma grouped experts (sm_70 / sm_75)
void set_bw_experts(bool on);  // sp-pp-bw: sm_120 block-scaled MXFP4 MMA experts for the grouped prefill path (no-op elsewhere)
void set_expert_rows(int t);  // rows of the forward call about to launch experts (grouped TF32 path: only chunks of >= 32 rows)
void set_grouped_prefill_override(int active_experts, const int8_t* pre_zq, const float* pre_zs);
void prequant_grouped_zq(const __nv_bfloat16* z, int M_tot, int8_t* out_zq, float* out_zs, cudaStream_t st);
bool reserve_expert_verify();  // current device: allocate the T = 2..8 GGUF verify buffers now; cudaMalloc inside a graph capture invalidates it
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st);
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st);
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st);
void launch_expert_combine_accum(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                 float* z_acc, bool first_group, cudaStream_t st);
void launch_expert_combine_accum_f64(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                     double* z_acc, bool first_group, cudaStream_t st);
bool launch_gemv_iq_argmax_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                               float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st);
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st);
void launch_f64_to_bf16(const double* src, __nv_bfloat16* dst, size_t n, cudaStream_t st);
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st);
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st);
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st);
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st);
bool gemv_fused_supported(int K);
int gemv_bench_main();
void set_gemm_wmma(bool on);  // AMD: native Wave32 INT8 WMMA / RDNA2 fdot2 GEMM for M > 8 (ncx_hip_gemm.cuh)
void set_hip_lds_tb(int mode);  // AMD: LDS-staged TB=8 multi-token decode trunk GEMV (0=off, 1=M>=2, 2=M>=1)
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q8_wmma_act_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q4_wmma_bf16(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q8_wmma_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
bool launch_gemm_q4_wmma_f32(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
void launch_gdp_fused(const __nv_bfloat16* fused_in, int T,
                      __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                      __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                      __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                      const float* A_log, const float* dt_bias, float* ssm_state,
                      const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                      int n_heads, float decay_lower_bound, float eps,
                      __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                      __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st,
                      int8_t* xq_out = nullptr, float* xsc_out = nullptr);
bool gemv_dm_supported(int K);
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act = false, float cs = 0.f);
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st);
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st);
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st);
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st);
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st, bool act = false, float cs = 0.f);
// sp-trunk: GEMV whose epilogue applies the residual write of the 3 wide streams (T == 1; streams [3][N], N = hidden size), same arithmetic as nc_wide_write
struct WrArgs {
    float* streams = nullptr;
    const float* wp = nullptr;   // write_logit [3]
    const float* rp = nullptr;   // retention_logit [3]
    const __nv_bfloat16* extra = nullptr;  // optional second update row, added in float before the update
    float mf = 0.f;              // max_forget
};
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st);
void dm_init_slots(cudaStream_t second_st);  // sp-trunk: plane scratch of the dp4a trunk GEMV
void dm_set_global(bool on);                 // arch table dm_global / NCX_DM_SMEM=1: false keeps the shared-memory kernel
// sp-pp-trunk: INT8 tensor-core prefill GEMM of the S8_K trunk (M >= 32 rows, sm_80+). Needs pp_trunk_init once (plane scratch for max_rows x max_k).
bool pp_trunk_init(int max_rows, int max_k, int x16);
bool pp_trunk_ready(int M, int K);
int pp_trunk_tile_rows(int M, int K);
size_t pp_trunk_borrow_bytes(int max_rows, int max_k);
void pp_trunk_push_borrowed(void* buf, int max_rows, int max_k);
void pp_trunk_pop_borrowed();
void launch_pp_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                         __nv_bfloat16* y, cudaStream_t st);
// DP4A S8_K prefill (sm_61+). K must be a multiple of 128. Scratch holds the activation planes and scales.
inline size_t pp_dp4a_bytes(int M, int K, bool x16) {
    const size_t elems = (size_t)M * K;
    return elems * (x16 ? 2 : 1) + elems / 128 * sizeof(float);
}
void launch_pp_dp4a_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                              __nv_bfloat16* y, bool x16, void* scratch, cudaStream_t st);
void launch_pp_dp4a_gemm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht,
                             float* y, bool x16, void* scratch, cudaStream_t st);
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st);
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st);
// Native sub-byte trunk QLin kernels (S4_K, S3_K, MXFP4; ncx_qsub_trunk.cuh)
void launch_relayout_s4(const uint8_t* raw, size_t nsb, uint8_t* q4, uint16_t* sd, uint32_t* su, cudaStream_t st);
void launch_relayout_s3(const uint8_t* raw, size_t nsb, uint8_t* q3_lo, uint8_t* q3_hi, uint16_t* sd, uint32_t* su, cudaStream_t st);
void launch_dequant_qsub(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                         int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st);
void launch_gemv_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                          const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act = false, float cs = 0.f);
void launch_pp_gemm_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                              const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_pp_gemm_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                             const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
// sp-pp-old (sm_70 / sm_75, NVIDIA): FP16 tensor-core prefill of the trunk (ncx_oldtc.cuh)
#if !defined(STRATA_USE_HIP)
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st);
void launch_dequant_qsub_h(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           int N, int K, bool fwht, __half* out, cudaStream_t st);
#endif
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st);
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st);
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st);
#if defined(STRATA_USE_HIP)
void launch_slice_out_h_bf16(const __half* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st);
void launch_slice_out_h_f32(const __half* c, int M, int nn, int N, int n0, float* y, cudaStream_t st);
#endif
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st);
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
bool launch_dsa_indexer_scores_fast(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const __nv_bfloat16* idx_k_cache, float* scores,
                                    int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st);
bool launch_dsa_indexer_topk_filtered(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                      const __nv_bfloat16* idx_k_cache, float* score_scratch, size_t score_scratch_elems,
                                      int32_t* topk_out, int pos_start, int T, int idx_heads, int idx_dim, int topk,
                                      int sm_ver, cudaStream_t st);
bool launch_topk_par(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
                     uint32_t* scratch, size_t scratch_words, cudaStream_t st);
void launch_topk_det_fast(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
bool launch_topk_det_fast_mb(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
bool launch_mqa_prefill_whole_row(const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
                                  const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                  int pos_start, int T, int n_heads, int sm_ver, int kv_fmt, cudaStream_t st);
// build38: dense causal MQA prefill (cuBLAS fp16 GEMMs, BF16 KV + sparse mask; returns leading tokens handled)
int launch_mqa_prefill_dense(void* cublas_handle, const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                             const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                             int pos_start, int T, int n_heads, cudaStream_t st);
// RDNA2, Q8_0 K/V, prompt chunks (ncx_hip_mqa_r2.cuh); false when it does not apply
bool launch_mqa_prefill_r2_q8(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                              int pos_start, int T, int n_heads, cudaStream_t st);
bool launch_mqa_prefill_whole_row_q8(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                                     const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                     int pos_start, int T, int n_heads, cudaStream_t st);
bool reserve_gdp_halo(int T);  // pre-allocate GDP halo buffers before any stream capture (#11047)
void launch_gdp_prefill_fused(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                              const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                              float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                              void* wy_ws, size_t wy_ws_bytes,
                              int T, int H, float decay_lower_bound, float eps, cudaStream_t st);
// Milestone 4: zero-history speculative verify (read-only on live state) + single-launch 2D-grid multi-layer GDP commit
struct GdpCommitDesc {
    const __nv_bfloat16* ver_fused;
    __nv_bfloat16* q_conv;
    __nv_bfloat16* k_conv;
    __nv_bfloat16* v_conv;
    const __nv_bfloat16* conv_w;
    const float* A_log;
    const float* dt_bias;
    float* ssm;
};
void launch_gdp_verify_ro(const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                          int8_t* xq_out = nullptr, float* xsc_out = nullptr);
void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, int n_commit, int H, float decay_lower_bound, cudaStream_t st);
// Fused wide-residual write + 0/1/2 wide-read+RMSNorm in one PDL-overlapped launch (R=3, H%4==0, bit-exact with nc_wide_write + nc_wide_read_rmsnorm)
void launch_wide_step(float* streams,
                      const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                      const float* write_param, const float* ret_param, float max_forget,
                      const float* read_param0, const __nv_bfloat16* norm_w0, __nv_bfloat16* out0,
                      const float* read_param1, const __nv_bfloat16* norm_w1, __nv_bfloat16* out1,
                      int T, int H, float eps, cudaStream_t st, bool prebaked = false);
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st);

// Fast Partial-MTP kernels (ncx_mtp_kernels.cuh)
struct MtpRingMeta {
    int32_t pos;      // logical position of row 0 being written / queried
    int32_t pos_lo;   // lowest valid logical position in ring
    int32_t n_tiles;  // active 32-row tiles in proxy head
    int32_t pad;
};
struct MtpActBlk32 {
    int32_t qw[8];    // 32 symmetric int8 quantized activations
    float d;          // amax / 127
    float s;          // d * sum(q)
};
struct MtpProxyResult {
    int32_t tok;      // exact argmax token id in [0..VOCAB-1]
    float prob;       // calibrated top-1 softmax probability
    float logit;      // exact logit of best token
    int32_t row;      // proxy row index
};
struct MtpLmHeadView {
    int code = 0;                // C_S8_K, C_S4_K, C_S3_K, C_MXFP4, or 0 (BF16)
    const int8_t* q = nullptr;   // S8_K
    const float* sc = nullptr;   // S8_K
    const uint8_t* raw = nullptr; // S4_K / S3_K / MXFP4
    const uint8_t* hi = nullptr;  // S3_K / MXFP4
    const uint16_t* sd = nullptr; // S4_K / S3_K
    const uint32_t* su = nullptr; // S4_K / S3_K
    const __nv_bfloat16* bf = nullptr; // BF16
};
void launch_mtp_router_topk(const float* router_logits, const float* router_biases, const uint8_t* res_mask,
                            int32_t* topk_ids, float* topk_wts, int T, int E, int K, float routed_scale,
                            int router_mode, cudaStream_t st);
void launch_mtp_kv_ring_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                               int8_t* kc_i8, int8_t* vc_i8, float* ks_f32, float* vs_f32,
                               const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp, cudaStream_t st);
void launch_mtp_mqa_ring(const __nv_bfloat16* q,
                         const int8_t* kc_i8, const int8_t* vc_i8,
                         const float* ks_f32, const float* vs_f32,
                         const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
                         int N, int W_mtp, int n_splits,
                         float* split_o, float* split_ml, __nv_bfloat16* out, cudaStream_t st);
void launch_mtp_res3_rmsnorm(const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
                             const __nv_bfloat16* w, __nv_bfloat16* out, int N, int H, float eps, cudaStream_t st);
void launch_split_q8_cols(const int8_t* q_in, const float* sc_in,
                          int8_t* q_left, float* sc_left,
                          int8_t* q_right, float* sc_right,
                          int N, int H, cudaStream_t st);
void launch_mtp_proxy_pack_rows(const MtpLmHeadView& lm,
                                const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                int32_t* d_dvocab, uint4* proxy_codes, __half2* proxy_scales, cudaStream_t st);
void launch_mtp_proxy_head(const __nv_bfloat16* x, bool fwht,
                           const MtpLmHeadView& lm,
                           const int32_t* d_dvocab, const uint4* proxy_codes, const __half2* proxy_scales,
                           int n_tiles, float* d_x_rot, MtpActBlk32* d_act_blk,
                           float* d_tile_m, float* d_tile_z, float* d_cand_val, int32_t* d_cand_row,
                           MtpProxyResult* d_out, cudaStream_t st);

struct LogitCand { int32_t id; float val; };
void launch_filter_logits(const float* logits, int vocab, const float* d_max_val, float offset, int32_t* d_cnt,
                          LogitCand* d_out, int max_out, cudaStream_t st,
                          int top_k = 0, uint32_t* d_hist = nullptr, float* d_cut = nullptr);
void launch_filter_logits_batch(const float* logits, int n_rows, int vocab, float offset,
                                float* d_max_vals, int32_t* d_cnts, LogitCand* d_out, int max_out_per_row,
                                cudaStream_t st, int top_k = 0, uint32_t* d_hists = nullptr, float* d_cuts = nullptr);

// GSQ-RCO GGUF IQ* / Q4_K / Q8_0 / R4 kernels
void set_gguf_iq_experts(bool on);
void set_iq_host_codes(int c1, int c2);
void set_iq_dedup(bool on);
void prealloc_verify_scratch();
#if defined(STRATA_USE_HIP)
void set_gguf_iq_layer_codes(int c1, int c2, const uint8_t* const* colw2_ptrs = nullptr);
void hip_iq_init_act_buf();
void hip_iq_dump_w2_zstat();
int hip_r4_code_for_iq(int code);
int launch_repack_iq_to_r4_hip(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st);
size_t hip_colw2_expert_bytes(int code);
bool launch_repack_iq_to_colw2_hip(int code, const uint8_t* src, uint8_t* dst, cudaStream_t st);
bool launch_colw2_hip(int code, const ExpDesc* tab, const uint8_t* const* colw2_ptrs,
                      const int* d_ids, const int* d_pairs, int np, const float* hbuf, float* y, cudaStream_t st);
#else
bool launch_repack_iq_to_r4(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st);
#endif
void launch_decode_iq_h(int code, const uint8_t* src, int rows, int cols, __half* out, cudaStream_t st);
void launch_decode_iq_to_q8_64(int code, const uint8_t* src, int rows, int cols, int8_t* wq, float* wsc, cudaStream_t st);
void hip_act_buf_ptrs(int8_t** xq, float** xsc);
void launch_gemv_iq_bf16(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, bool act, float cs, __nv_bfloat16* y, cudaStream_t st, bool x_prequant = false);
void launch_gemv_iq_f32(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float* y, cudaStream_t st, bool act = false, float cs = 0.f);
void launch_gdp_in_iq6(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                       const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                       const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st, bool x_prequant = false);
void launch_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                        const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                        const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                        __nv_bfloat16* dst, int T, cudaStream_t st);
// Hot-selected-page VRAM cache/ring for --kv-resident (zero host sync, bit-exact)
struct KvHotCacheMeta;
void launch_kv_hot_init_prefix(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int n_prefix, cudaStream_t st);
void launch_kv_hot_forget(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int p0, int n, cudaStream_t st);
void launch_kv_hot_fetch(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                         const void* d_kc_host, const void* d_vc_host,
                         void* d_res_kc, void* d_res_vc, size_t kv_rb,
                         int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                         int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                         int res_cells, int sink_slots, cudaStream_t st);
// E12 cold-KV SSD spill helpers: plan misses on GPU, then scatter selectively fetched staged rows into VRAM hot cache
void launch_kv_hot_plan_only(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                             int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                             int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                             int res_cells, int sink_slots, cudaStream_t st);
void launch_kv_hot_scatter_staged(const void* d_stg_k, const void* d_stg_v,
                                  void* d_res_kc, void* d_res_vc,
                                  const int32_t* d_miss_slot, int n_rows, size_t kv_rb, cudaStream_t st);
// build39: GDP prefill recurrence v2 (precomputed k/q normalization + 16-lane scan) and check helper
void launch_gdp_rec2(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                     const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out,
                     float* scr, int T, int n_heads, int dv, float decay_lb, bool prebaked, cudaStream_t st);
void launch_gdp_rec2_prep(const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                          const float* A_log, const float* dt_bias, float* scr,
                          int T, int n_heads, float decay_lb, bool prebaked, cudaStream_t st);
void launch_gdp_rec2_scan(const __nv_bfloat16* v, const float* scr, float* ssm_state, __nv_bfloat16* out,
                          int T, int n_heads, int dv, cudaStream_t st);
}  // namespace ncx
