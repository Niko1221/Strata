#pragma once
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
const void* b60_cached_mtp_q8_weight(const void*,int rows,int cols,int tokens,int device);
bool b60_has_mtp_q8_cache(const void*);
void b60_release_mtp_q8_cache(const void*,int device,void* stream);
void b60_register_dense_q8_candidate(const void* raw,int rows,int cols,int device);
void b60_build_dense_q8_caches();
void b60_release_dense_q8_caches();
#if defined(STRATA_Q4S_BMG_AOT) || defined(STRATA_HAS_QWEN4_GDN_C16)
// Expand a complete cached Q4S trunk projection directly into the GEMM scratch.
bool q4s_prompt_q8(const void* weight, int rows, int cols, uint16_t* out, void* stream);
#endif
#ifdef STRATA_Q4S_BMG_AOT
// Private to the SYCL verifier and shared_expert_multi. Preserve the two
// existing STRATA_LFUSE bits and the non-cached gate/up fallback.
inline constexpr int kQ4sCachedSharedPair = 1 << 2;
// Both Q8_0 matrices must already use the device's 16-row SoA cache.
// A false result leaves both outputs untouched.
bool q4s_q8_pair(const void* w0, const void* w1, const void* x, float* y0, float* y1,
                 int cols, int rows0, int rows1, int tokens, void* stream);
#endif
}
