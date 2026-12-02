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

}  // namespace strata::ling32::gpu
