// src/ling32/sycl/ling32_sy_todo.cpp - GENERATED stubs (tools: phaseA-tests/ling32/sycl/tools/gen_todo.py): one aborting definition per gpu:: launcher of ling32_kernels.hpp / ling32_spec.hpp
// that has no SYCL implementation yet.  To implement a launcher: write it in your own file sycl/ling32_sy_k_<area>.cpp and DELETE its line here (a duplicate definition fails the link).
#include "ling32_kernels.hpp"
#include "ling32_spec.hpp"

namespace {
[[noreturn]] void l32_todo(const char* what) {
    std::fprintf(stderr, "ling32 (SYCL): %s is not implemented yet\n", what);
    std::abort();
}
}  // namespace

namespace strata::ling32::gpu {
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) { l32_todo("quant_q8"); }
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) { l32_todo("fwht128"); }
void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s) { l32_todo("repack_s8"); }
void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) { l32_todo("gemv_s8p"); }
void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s) { l32_todo("gemv_s8p1"); }
void gemm_sk_tc(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) { l32_todo("gemm_sk_tc"); }
void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) { l32_todo("gemv_sk"); }
void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) { l32_todo("gemv_f32"); }
void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) { l32_todo("rmsnorm"); }
void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) { l32_todo("embed_s8k"); }
void kda_prep(const float* proj, int ps, const float* qconv, const float* kconv, const float* vconv, float* conv_hist, float* qn, float* kn, float* vc, int N, int H, int hd, cudaStream_t s, float* hist_ext, int ext_len) { l32_todo("kda_prep"); }
void kda_step_fused(float* S, const float* proj, int proj_stride, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias, const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, cudaStream_t s, float* snap, float* hist_ext, int ext_len, const float* b_proj, const float* hvec, int Dm) { l32_todo("kda_step_fused"); }
void kda_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int f_stride, const float* g_raw, int g_stride, const float* beta_raw, const float* A_log, const float* dt_bias, const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, bool chunked, cudaStream_t s, float* snap, float* scratch, size_t scratch_floats) { l32_todo("kda_step"); }
size_t kda_chunk_scratch_floats(int N, int H, int hd) { l32_todo("kda_chunk_scratch_floats"); return 0; }
void mla_prep(float* q, const float* ckv, int ckv_stride, const float* kva_ln, void* cache, const int* d_pos0, int N, int H, int nope, int rope, int kv_lora, double theta, float eps, LatentFmt fmt, int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) { l32_todo("mla_prep"); }
void embed_override(float* x, const float* emb, const uint8_t* flag, int N, int D, cudaStream_t s) { l32_todo("embed_override"); }
void mla_qabs(const float* q, const uint16_t* wk_b, float* qabs, int N, int H, int nope, int rope, int kv_lora, cudaStream_t s) { l32_todo("mla_qabs"); }
void mla_attn(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, bool cache_f32, cudaStream_t s) { l32_todo("mla_attn"); }
size_t mla_attn_fast_workspace(int n_max, int H, int nope, int rope, int kv_lora, int max_ctx, LatentFmt fmt, int mode) { l32_todo("mla_attn_fast_workspace"); return 0; }
void mla_attn_fast(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, LatentFmt fmt, int max_ctx, int mode, void* ws, size_t ws_bytes, cudaStream_t s, const void* cache_old, int recent) { l32_todo("mla_attn_fast"); }
void mla_prep_old(const float* ckv, int ckv_stride, const float* kva_ln, void* cache_old, const int* d_pos0, int N, int nope, int rope, int kv_lora, double theta, float eps, int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) { l32_todo("mla_prep_old"); }
void mla_out(const float* ctx, const uint16_t* wv_b, const float* gate_logit, float* out, int N, int H, int vhead, int kv_lora, cudaStream_t s) { l32_todo("mla_out"); }
bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora) { l32_todo("mla_exp_ok"); return false; }
size_t mla_exp_workspace_bytes(int nmax, int H, int slab) { l32_todo("mla_exp_workspace_bytes"); return 0; }
void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) { l32_todo("mla_exp_convert_weights"); }
void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws, size_t ws_bytes, int slab, cudaStream_t s) { l32_todo("mla_exp_prefill"); }
bool router_fused_ok(int D, int E, int n_group, int top_n, int topk_group) { l32_todo("router_fused_ok"); return false; }
void router_fused(const float* x, const float* gamma, float eps, float* cur, const float* gate_w, const float* sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx, float* out_w, int N, cudaStream_t s) { l32_todo("router_fused"); }
void alflb_route(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, bool weights, int* out_idx, float* out_w, int N, cudaStream_t s) { l32_todo("alflb_route"); }
void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s) { l32_todo("gemv2_swiglu_s8"); }
void swiglu(const float* g, int g_stride, const float* u, int u_stride, float lim, bool post_silu, float* out, int out_stride, int N, int I, cudaStream_t s) { l32_todo("swiglu"); }
void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s, const uint8_t* const* slab_ptrs) { l32_todo("moe_gu"); }
void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8, cudaStream_t s, const uint8_t* const* slab_ptrs) { l32_todo("moe_act"); }
void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s, const uint8_t* const* slab_ptrs) { l32_todo("moe_dn"); }
bool moe_tc_alloc(MoeTcWork& w, int max_pairs, int n_exp) { l32_todo("moe_tc_alloc"); return false; }
void moe_tc_free(MoeTcWork& w) { l32_todo("moe_tc_free"); }
bool moe_experts_fused_ok(int top_k, int D, int I) { l32_todo("moe_experts_fused_ok"); return false; }
void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr, const uint8_t* const* slab_ptrs, cudaStream_t s) { l32_todo("moe_experts_fused"); }
void set_moe_max_code(int code) { l32_todo("set_moe_max_code"); }
void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s) { l32_todo("moe_tc_route"); }
void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s) { l32_todo("moe_tc_gu"); }
void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s) { l32_todo("moe_tc_dn"); }
void moe_combine_norm(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh, const float* gamma, float eps, float* hout) { l32_todo("moe_combine_norm"); }
void moe_combine(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh) { l32_todo("moe_combine"); }
void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) { l32_todo("argmax_rows"); }
void topk_rows(const float* x, int rows, int V, long stride, int K, float* ov, int* oi, cudaStream_t s) { l32_todo("topk_rows"); }
void spec_accept(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int N, int* ids, const int* q_tok, const float* q_p, const int* q_n, cudaStream_t s) { l32_todo("spec_accept"); }
void spec_first(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int* ids, cudaStream_t s) { l32_todo("spec_first"); }
void kda_rollback(float* S_pool, const float* snap, float* hist_pool, const float* hist_ext, int n_kda, size_t S_sz, int C, int N, int slots, int ext_len, const SpecDevState* st, cudaStream_t s) { l32_todo("kda_rollback"); }
void pos_advance(int* d_pos, const SpecDevState* st, cudaStream_t s) { l32_todo("pos_advance"); }
void count_unique(const int* ridx, int P, int n_exp, int* out, cudaStream_t s) { l32_todo("count_unique"); }
void spec_unit_probs(const float* vals, int n, float temp, float top_p, float* pn, int* cut, cudaStream_t s) { l32_todo("spec_unit_probs"); }
void mtp_cat(const float* E, const float* X, const float* wfin, const float* wen, const float* whn, float eps, float* cat, int N, int D, cudaStream_t s) { l32_todo("mtp_cat"); }
void mtp_nxt(const SpecDevState* st, const int* ids, int N, int* nxt, cudaStream_t s) { l32_todo("mtp_nxt"); }
void mtp_pos(const int* d_pos, int off, int* dst, cudaStream_t s) { l32_todo("mtp_pos"); }
void mtp_gather(const float* src, const SpecDevState* st, int row_fixed, int D, float* dst, cudaStream_t s) { l32_todo("mtp_gather"); }
void mtp_pick(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) { l32_todo("mtp_pick"); }
void mtp_setk(SpecDevState* st, int K, cudaStream_t s) { l32_todo("mtp_setk"); }
void mtp_pick_rr(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, const uint8_t* head, int D, const float* hout, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) { l32_todo("mtp_pick_rr"); }

}  // namespace strata::ling32::gpu
