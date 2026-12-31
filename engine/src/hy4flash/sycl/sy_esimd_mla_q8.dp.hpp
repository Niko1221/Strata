// SPDX-License-Identifier: MIT
// sy_esimd_mla_q8.dp.hpp - Intel Xe2 (bmg-g31 / bmg-g21) GRF128 0-Spill ESIMD XMX DPAS Kernels for:
//   1. Tiled ESIMD Q8_0 MLA Attention (`mla_attend_q8_esimd_v2` + `mla_write_kv_q8_esimd_v2`):
//      - Drop-in compatible with `sy_xe2_mla.hpp` KV_Q8_0 layout (672 B/slot: 16x34 B Q8_0 latent + 64 FP16 RoPE).
//      - 16 MLA query heads share ONE KV latent load (16x less KV DRAM bandwidth vs scalar `mla_attend_quant`!).
//      - 16-bit hi/lo int8 XMX DPAS for Q.K latent scores + FP16 XMX DPAS for RoPE & P.V accumulation.
//      - Supports MLA_CAUSAL, MLA_WINDOW (ring), MLA_LIST (sparse keys), sinks, split-K, and StepParams/Tree-8!
//   2. XMX DPAS Sparse Indexer (`indexer_score_xmx_v2`):
//      - Replaces scalar FP32 `score_dev_impl` for decode/verify T=1..8 AND prefill (GRF128, 0 B spills!).
//      - Uses 8x16x16 FP16 XMX DPAS across 16 heads x 16 pooled keys simultaneously; supports StepParams & Tree-8!
//   3. Fast Vectorized BF16 XMX `lm_head` & Router GEMM/GEMV (`bf16_gemm_xmx_v2`):
//      - Prefill / batch (M >= 8): GRF128 0-spill 64M x 128N PANEL_N=8 L2-swizzled BF16 XMX DPAS (`load_2d` VNNI-2).
//      - Decode / verify (M = 1..8): GRF128 0-spill native BF16 `dpas<8, R>` reading 708 MiB `output.weight` ONCE!
//   * Strict 0 B Xe2 register spill invariant across EVERY kernel; 100% WDDM command_graph safe; 100% cleanroom.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"
#include "sy_mla.h"

namespace hy4s {
namespace mla_v2 {

// Exact KV_Q8_0 slot layout matching sy_xe2_mla.hpp: 16 * 34 B (512 latent) + 64 * 2 B (RoPE) = 672 B.
constexpr size_t kMlaQ8SlotBytes = 16 * 34 + 64 * 2;
constexpr size_t kMlaQ8RopeOffset = 16 * 34;

// Split-K workspace sizing for `mla_attend_q8_esimd_v2`.
size_t mla_q8_workspace_bytes(int M, int NH, int splits);
int mla_q8_choose_splits(const MlaAttnArgs& a);

// Fast ESIMD GRF128 Q8_0 KV latent writer (RMSNorm + Q8_0 quantize + RoPE FP16, supports StepParams/Tree-8).
bool mla_write_kv_q8_esimd_v2(sycl::queue& q,
                              const float* kv_a, const float* norm_w,
                              uint8_t* cache, int M, int p0_host,
                              const StepParams* d_step, bool use_dfly_a,
                              int ring, float theta, float eps, TreePos tp_host = {});

// Tiled ESIMD XMX DPAS Q8_0 MLA attention (16 heads share 1 KV load, split-K, GRF128, 0 B spills!).
//   qa:    half [M][NH][576] (512 absorbed latent + 64 RoPE)
//   cache: uint8_t [slots][672] (KV_Q8_0 format)
//   sinks: float [NH] or nullptr
//   ctx:   half [M][NH][512] output
//   ws:    device scratch of size >= mla_q8_workspace_bytes(M, NH, splits) when splits > 1
bool mla_attend_q8_esimd_v2(sycl::queue& q,
                            const half* qa, const uint8_t* cache, const float* sinks,
                            half* ctx, const MlaAttnArgs& a,
                            const StepParams* d_step, bool use_dfly_a,
                            void* ws, size_t ws_bytes, int forced_splits = 0);

// XMX DPAS Sparse Indexer scorer (replaces scalar `score_dev_impl` for T=1..8 & prefill; GRF128, 0 B spills!).
//   iq:         half [T][16][128]
//   hw:         float [T][16]
//   pooled:     half [G][128]
//   tmp_pooled: half [T*2][128] (optional, for Tree-8 speculative verify when g >= p0/4)
//   sc:         float [T][ldS]
bool indexer_score_xmx_v2(sycl::queue& q,
                          const half* iq, const float* hw,
                          const half* pooled, const half* tmp_pooled,
                          float* sc, int p0_host, int G_host,
                          TreePos tp_host, const StepParams* d_step,
                          int ldS, float hscale, int T);

// Fast Vectorized BF16 XMX `lm_head` & Router GEMM/GEMV (GRF128, 0 B spills!):
//   w_bf16: uint16_t [N][K] (raw BF16 row-major weights, e.g. [120832, 3072] or [512, 3072])
//   x_bf16 / x_f16 / x_f32: input activations [M][K] (pass exactly one non-null pointer!)
//   y:      float [M][N] output (row-major)
//   scratch_bf16: optional device buffer of >= M*K*2 B when x_f16 or x_f32 is passed (if null, converts on-the-fly)
bool bf16_gemm_xmx_v2(sycl::queue& q,
                      const uint16_t* w_bf16,
                      const uint16_t* x_bf16, const half* x_f16, const float* x_f32,
                      float* y, int M, int N, int K,
                      uint16_t* scratch_bf16 = nullptr, size_t scratch_bytes = 0);

// Runtime telemetry counters for zero-env verification.
struct MlaV2DispatchStats {
    uint64_t mla_q8_esimd_launches = 0;
    uint64_t mla_q8_pf_fast_launches = 0;
    uint64_t mla_q8_splitk_merges = 0;
    uint64_t indexer_xmx_launches = 0;
    uint64_t bf16_xmx_gemv_launches = 0;
    uint64_t bf16_xmx_gemm_launches = 0;
};

MlaV2DispatchStats get_mla_v2_stats();
void reset_mla_v2_stats();

}  // namespace mla_v2
}  // namespace hy4s
