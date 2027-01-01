// engine/metal/src/engine/stubs_0237.cpp - Metal no-op stubs for CUDA-only
// packed K-quant dense helpers and x86 AVX2 iq256x helpers.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/qsa_select.hpp"

namespace strata::kernels {

std::size_t native_q6_k_packed_bytes(int, int) { return 0; }
void native_q6_k_pack_host(const void*, void*, int, int) {}
void native_q6_k_packed_register(const void*, const void*, int, int) {}
void native_q6_k_packed_unregister(const void*) {}

bool native_q45_k_packed_enabled() { return false; }
std::size_t native_q45_k_packed_bytes(int, int, int) { return 0; }
void native_q45_k_pack_host(int, const void*, void*, int, int) {}
void native_q45_k_packed_register(int, const void*, const void*, int, int) {}
void native_q45_k_packed_unregister(const void*) {}


bool qsa_two_pass_on() { return false; }
bool qsa_two_pass_f16_on() { return false; }
int qsa_two_pass_f16_mode() { return 0; }
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return 1024; }
uint64_t qsa_two_pass_scratch_bytes(int64_t, int64_t) { return 0; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t, const operations::SelectorOp&) {
    return false;
}
bool qsa_block_topk_two_pass(const float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, const QsaShapes&,
                             int32_t*, void*, uint64_t, void*) {
    return false;
}
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }

namespace cpu {

__attribute__((weak)) bool iq256x_supported(int) noexcept { return false; }
__attribute__((weak)) void iq256x_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
__attribute__((weak)) void iq256x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

}  // namespace cpu
}  // namespace strata::kernels
