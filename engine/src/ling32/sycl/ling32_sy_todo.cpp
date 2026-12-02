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
void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s) { l32_todo("repack_s8"); }
void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) { l32_todo("gemv_s8p"); }
void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s) { l32_todo("gemv_s8p1"); }
size_t mla_attn_fast_workspace(int n_max, int H, int nope, int rope, int kv_lora, int max_ctx, LatentFmt fmt, int mode) { l32_todo("mla_attn_fast_workspace"); return 0; }
void mla_attn_fast(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, LatentFmt fmt, int max_ctx, int mode, void* ws, size_t ws_bytes, cudaStream_t s, const void* cache_old, int recent) { l32_todo("mla_attn_fast"); }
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

}  // namespace strata::ling32::gpu
