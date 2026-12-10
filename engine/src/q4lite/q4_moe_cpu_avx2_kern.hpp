// src/q4lite/q4_moe_cpu_avx2_kern.hpp - the AVX2 + FMA + F16C kernels of the SpecMoEOff++ CPU expert pool (q4_moe_cpu.cpp) on MSVC-style
// compilers, as plain functions (q4_moe_cpu_avx2.cpp, compiled with /arch:AVX2).
//
// GCC and Clang build the same kernels inside q4_moe_cpu.cpp under a target attribute; cl.exe has none, so on Windows they live in
// their own file, which holds nothing but these kernels (#795).  q4_moe_cpu.cpp calls them only after spec_avx2_supported().
#pragma once

#include <cstdint>

#include "q4_moe_cpu_rdna23_kern.hpp"   // Rdna23Tables

namespace strata::q4lite::cpu {

// x[K] (K % 256 == 0) into the per-superblock transposed layout x_T[j][l] = x[8 l + j]; dst 32-byte aligned
void spec_avx2_tu_transpose_vec(const float* src, int K, float* dst);
// act[I] = FWHT-128(act) in place (I % 128 == 0), then its transposed layout into act_t (32-byte aligned)
void spec_avx2_tu_fwht128_transpose(float* act, int I, float* act_t);
// out_base[t * out_stride + (r - out_row_base)] = row r of the code-`code` matrix at wbase . x_t_ptrs[t], rows [r0, r1), nt <= 16 tokens.
// `sbb` = the code's superblock bytes (sb_bytes), `half` = its offset (sk_half), `e8p` = the E8P codebook (code 7), never null.
void spec_avx2_tu_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs, int nt,
                           const Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride, int out_row_base);

}  // namespace strata::q4lite::cpu
