#pragma once
#ifdef STRATA_Q4_LITE
#include <cstddef>
#endif
#include <cstdint>
#include <cstdlib>
#include "strata/core/geometry.hpp"
namespace strata::kernels {
inline bool b60_mtp_q8_cache_requested(){
 const char* b=std::getenv("STRATA_PRIVATE_MTP_Q8_SOA");
 if(b&&b[0]=='0')return false;
 if(strata::core::kCompiledGeometry.n_embd!=2560)return true;
 const char* a=std::getenv("STRATA_PRIVATE_B60_NEXT_POOL");
 return a&&a[0]=='1'&&b&&b[0]=='1';
}
void b60_make_mtp_q8_cache(const void*,int rows,int cols,unsigned token_mask,int device,void* stream);
#ifdef STRATA_Q4_LITE
const void* b60_cached_mtp_q8_weight(const void*,int rows,int cols,int tokens,int device,size_t* scale_offset = nullptr);
bool b60_has_mtp_q8_cache(const void*, size_t* scale_offset = nullptr);
#else
const void* b60_cached_mtp_q8_weight(const void*,int rows,int cols,int tokens,int device);
bool b60_has_mtp_q8_cache(const void*);
#endif
void b60_release_mtp_q8_cache(const void*,int device,void* stream);
void b60_register_dense_q8_candidate(const void* raw,int rows,int cols,int device);
#ifdef STRATA_Q4_LITE
// Qwen4 may place the 16 FP16 scales after all code tiles instead of at
// the start of each one. Consumers use the recorded byte offset, not
// session state, because the backing storage is repacked in place.
void b60_build_dense_q8_caches(bool planar = false);
#else
void b60_build_dense_q8_caches();
#endif
void b60_release_dense_q8_caches();
#if defined(STRATA_Q4S_BMG_AOT) || defined(STRATA_HAS_QWEN4_GDN_C16)
// Expand a complete cached Q4S trunk projection directly into the GEMM scratch.
bool q4s_prompt_q8(const void* weight, int rows, int cols, uint16_t* out, void* stream);
#endif
#ifdef STRATA_Q4_LITE
struct Qwen4HcInputs {
    const float *residual, *norm, *inject;
};
#endif
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
// The cached 4096 x 2048 Q8 projection immediately precedes the HC read.
void qwen4_project_to_hc(const uint8_t* panel, const void* x, float* out, int tokens,
                          Qwen4HcInputs inputs, void* stream);
#endif
// Private to the SYCL verifier and shared_expert_multi. Preserve the two
// existing STRATA_LFUSE bits and the non-cached gate/up fallback.
inline constexpr int kQ4sCachedSharedPair = 1 << 2;
#ifdef STRATA_Q4_LITE
struct Qwen4IndexPair;
// The query uses a planar cache. K and V use the standard SoA layout.
// An optional BF16 indexer pair is submitted in the same grid or declined with it.
bool qwen4_q8_qkv(const void* wq, const void* wk, const void* wv, const void* x,
                  float* query, float* key, float* value, int tokens, void* stream,
                  const Qwen4IndexPair* index = nullptr);
#endif
// Both Q8_0 matrices must already use the device's 16-row SoA cache.
// A false result leaves both outputs untouched.
bool q4s_q8_pair(const void* w0, const void* w1, const void* x, float* y0, float* y1,
                 int cols, int rows0, int rows1, int tokens, void* stream);
#endif
}
