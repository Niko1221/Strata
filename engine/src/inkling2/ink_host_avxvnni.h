// engine/src/inkling2/ink_host_avxvnni.h - Runtime-dispatched 256-bit AVX-VNNI host S_K dot kernels for InkHybridEngine
// Compiled in a separate TU (ink_host_avxvnni.cpp) with -mavx2 -mfma -mf16c -mavxvnni (/arch:AVX2 on MSVC)
// and ONLY called after strata::quant::caps().avx_vnni is verified at runtime.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cstdint>

namespace strata::ink::host_avxvnni {

// Returns true if this binary includes the AVX-VNNI host TU AND the running CPU supports AVX-VNNI.
bool available() noexcept;

float dot_sk_sub64(const uint8_t* pl, int fmt, int g, const int8_t* qs, float x_d, float x_s,
                   float eff, const int8_t (*s15_lut)[5]) noexcept;

bool dot_sk_row_multi(const uint8_t* row, int fmt, int sb_bytes, int n_sb,
                      const uint8_t* const* xq, int T, float* out) noexcept;

bool dot_sk_pair_multi(const uint8_t* row, int fmt, int sb_bytes,
                       const uint8_t* const* xq, int T, float* out0, float* out1) noexcept;

}  // namespace strata::ink::host_avxvnni
