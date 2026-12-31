// SPDX-License-Identifier: MIT
// sy_xe2_flash_mla.dp.hpp - Intel Xe2 (bmg-g31 / bmg-g21) GRF128 0-Spill Unabsorbed Multi-Query XMX Flash-MLA Prefill
//
// Eliminates absorbed MLA prefill overhead (mla_prep_q + 576/512 BM=1 attention + mla_vup = 412 GFLOPs/SWA layer)
// by projecting c_kv[T_kv, 512] -> K_nope[T_kv, NH*192] & V[T_kv, NH*256] via 64M x 128N PANEL_N=8 FP16 XMX GEMM
// and executing BM=16 x BN=64 D_k=256 D_v=256 multi-query FP16 XMX FlashAttention with fused RoPE & sigmoid gate!
//   * 2.13x fewer attention FLOPs (D_k=256, D_v=256 vs absorbed 576, 512) + 16x KV reuse across queries!
//   * ZERO extra VRAM allocation: reuses runner's existing qa_h, F1, F2, wk_tmp, wv_tmp, o_h!
//   * Strict 0 B Xe2 register spills @ GRF128 across every kernel; 100% cleanroom Strata implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"
#include "sy_mla.h"

namespace hy4s {
namespace flash_mla {

struct FlashMlaStats {
    uint64_t unabs_calls = 0;
    uint64_t unabs_swa_calls = 0;
    uint64_t unabs_causal_calls = 0;
    uint64_t kv_gemm_calls = 0;
};

FlashMlaStats get_flash_mla_stats();
void reset_flash_mla_stats();

// Fast ESIMD GRF128 BF16 -> FP16 dequantization of W_kb ([NH][512][192] -> [NH][192][512])
// and W_vb ([NH][256][512] -> [NH][256][512]).
bool dequant_bf16_kb_xe2(sycl::queue& q, const uint16_t* w_kb_bf16, half* wk_fp16, int NH);
bool dequant_bf16_vb_xe2(sycl::queue& q, const uint16_t* w_vb_bf16, half* wv_fp16, int NH);

// QFN-class 64M x 128N PANEL_N=8 L2-swizzled GRF128 0-spill FP16 XMX GEMM with FP16 output:
//   Y_f16[M, N] = X_f16[M, K] @ W_f16[N, K]^T   (K multiple of 16, 64-byte aligned pointers)
bool gemm_fp16_to_fp16_xe2(sycl::queue& q, const half* W_f16, const half* X_f16, half* Y_f16,
                           int M, int N, int K);

// End-to-end Unabsorbed Multi-Query XMX Flash-MLA Prefill (T >= 64, MLA_WINDOW or MLA_CAUSAL):
//   * Reads q_b (F2: float [M, NH, 256]), cache (KV_Q8_0 or KV_FP16), wk_fp16 ([NH*192, 512]), wv_fp16 ([NH*256, 512]),
//     sinks (float [NH]), gate (F3: float [M, NH, 256]).
//   * Writes gated output directly to o_h (half [M, NH, 256]).
//   * Uses caller's existing scratch buffers qa_h, f1_scratch, f2_scratch (zero allocations!):
//       - qa_h:       >= M * NH * 256 * 2 B  (holds RoPEd Q_u)
//       - f1_scratch: >= align64(T_kv * NH * 192 * 2) + align64(T_kv * 512 * 2) + align64(T_kv * 64 * 2)
//       - f2_scratch: >= T_kv * NH * 256 * 2 B (may alias q_b! Q_u is packed into qa_h BEFORE f2_scratch is overwritten!)
bool run_unabsorbed_prefill_xe2(sycl::queue& q,
                                const float* q_b,
                                const void* cache, int kv_fmt,
                                const half* wk_fp16, const half* wv_fp16,
                                const float* sinks, const float* gate,
                                half* o_h,
                                half* qa_scratch, size_t qa_bytes,
                                void* f1_scratch, size_t f1_bytes,
                                void* f2_scratch, size_t f2_bytes,
                                const MlaAttnArgs& a, float theta);

}  // namespace flash_mla
}  // namespace hy4s
