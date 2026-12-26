// src/kernels/cpu/q4s_cpu_kern.hpp - the Q4S (.strata S_K) row kernels of the CPU pool's wider x86 tiers, as plain functions.
//
// q4s_cpu.cpp (baseline ISA: the CPU check, the tables, the NEON and scalar tiers, the batching) calls them only after its CPU
// check.  q4s_avx2.cpp is compiled for AVX2 + FMA + F16C (/arch:AVX2 on MSVC-style compilers); the AVX-512 tier is q4lite's own
// q4_moe_cpu_rdna23_avx512.cpp (q4_moe_cpu_rdna23_kern.hpp).  #795: those files hold no STL, no shared inline function and no
// static initialiser.  Contraction is off on all of them, so every tier is q4_moe_cpu.cpp's scalar expert bit for bit.
#pragma once

#include <cstdint>

#include "q4_moe_cpu_rdna23_kern.hpp"   // Rdna23Tables, r23_avx512_transpose_vec, r23_avx512_dot_rows

namespace strata::kernels::cpu::q4s {

/// x[K] (K % 256 == 0) into the per-superblock transposed layout x_T[j][l] = x[8 l + j]; dst 32-byte aligned
void avx2_transpose_vec(const float* src, int K, float* dst);
/// out_base[t * out_stride + (r - out_row_base)] = row r of the code-`code` matrix at wbase . x_t_ptrs[t], rows [r0, r1), nt <= 16
/// tokens.  `sbb` = the code's superblock bytes, `half` = its offset (sk_half), `e8p` = the E8P codebook (code 7).
void avx2_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs,
                   int nt, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride,
                   int out_row_base, bool short_rows = false);

}  // namespace strata::kernels::cpu::q4s
