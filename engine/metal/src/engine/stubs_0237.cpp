// engine/metal/src/engine/stubs_0237.cpp - Metal no-op stubs for CUDA-only
// packed K-quant dense helpers and x86 AVX2 iq256x helpers.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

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

namespace cpu {

bool iq256x_supported(int) noexcept { return false; }
void iq256x_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq256x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}

}  // namespace cpu
}  // namespace strata::kernels
