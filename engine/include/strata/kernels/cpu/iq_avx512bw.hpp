// include/strata/kernels/cpu/iq_avx512bw.hpp - AVX-512 F/DQ/BW/VL multi-token dot products for the i-quant expert formats
// (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M) against Q8_K activations (ggml's block_q8_K), for the CPUs that have AVX-512
// without VNNI (Skylake-X / Skylake-SP / Skylake-W: the AVX-512BW tier, cpu_avx512bw_ok).
//
// Every row is bit for bit what the AVX-2 paths give: `ggml_order` sums as the one-token dot does (the quant layer's AVX2 kernel,
// ggml-cpu's vec_dot), without it as the AVX-2 multi-token rows do (iq256_gu_rows).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// The caller checks cpu_avx512bw_ok() (AVX-512 F/DQ/BW/VL, no VNNI, STRATA_AVX512BW_TIER=1).
void iq512bw_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                     int nt, float* const* ff, int r0, int r1, bool ggml_order);
/// out[t][r] = w_r . a[t], rows [r0, r1): the one-token dot's bits at every number of tokens.
void iq512bw_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
