// src/q4lite/q4_moe_cpu_rdna23_kern.hpp - the AVX-512 kernels of the STRATA_RDNA23 CPU expert pool (q4_moe_cpu_rdna23_avx512.cpp), as plain functions.
//
// That file is the only one compiled with AVX-512 flags, and it holds nothing but these kernels (#795): no STL, no inline function of a shared header,
// no static initialiser.  The pool, its threads, the CPU check (rdna23_avx512_supported) and the self-test are q4_moe_cpu_rdna23.cpp's, compiled for
// the baseline ISA, and call these only after the CPU check.
#pragma once

#include <cstdint>

namespace strata::q4lite::cpu {

struct Rdna23Tables {   // built by q4_moe_cpu_rdna23.cpp (baseline ISA)
    float div255[256];    // u / 255.0f, bit for bit
    uint64_t e8p_u64[256];   // the built-in E8P codebook rows, 8 bytes each
    uint64_t s15_u64[256];   // the five trits of a code-1 byte (243 values), one per byte
};

// x[K] (K % 256 == 0) into the per-superblock transposed layout x_T[j][l] = x[8 l + j] the row kernel reads; dst 64-byte aligned
void r23_avx512_transpose_vec(const float* src, int K, float* dst);
// out_base[t * out_stride + (r - out_row_base)] = row r of the code-`code` matrix at wbase (nsb superblocks a row) . x_t_ptrs[t], rows [r0, r1), nt tokens
void r23_avx512_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                         const uint8_t* e8p, float* out_base, int out_stride, int out_row_base);
// act[I] = FWHT-128(act) in place (I % 128 == 0), then its transposed layout into act_t (64-byte aligned)
void r23_avx512_fwht128_transpose(float* act, int I, float* act_t);

}  // namespace strata::q4lite::cpu
