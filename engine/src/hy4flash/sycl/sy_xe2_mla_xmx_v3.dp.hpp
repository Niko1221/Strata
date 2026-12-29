// SPDX-License-Identifier: MIT
// sy_xe2_mla_xmx_v3.dp.hpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) GRF128 0-Spill
// Batched Per-Head ESIMD XMX DPAS MLA Absorb (`mla_prep_q_xmx_v3`) & V-Up + Gate (`mla_vup_xmx_v3`).
//
// Replaces the 94 scalar REQD_SG32 per-head matmuls/round (`sy_xe2_mla.hpp:268-386`) across all 42 trunk
// layers (30 SWA-64h + 12 DSA-32h) AND 5 DFly2.1 layers (32h):
//   * Loads `attn_k_b[h]` ([512, 192]) and `attn_v_b[h]` ([256, 512]) ONCE across all T = 1..8 verify
//     tokens (and in 8-token XMX tiles during prefill T >= 9) with L1=streaming, L2=cached hints.
//   * Executes native Xe2 XMX `dpas<8, R>` (BF16, FP16, and exact int8->fp16 DPAS for Q8_0, IQ4_NL,
//     plus all K-/IQ-quants on `attn_v_b`), with zero activation quantization error!
//   * Fuses RoPE (`q_pe`, supporting StepParams / Tree-8 / command_graph replay) into `mla_prep_q_xmx_v3`
//     and fuses sigmoid gating (`sigmoid(gate) * y`) into `mla_vup_xmx_v3`.
//   * Strict 0 B Xe2 register spill invariant @ GRF128; 0-ULP M=1 == M=2..8 bit-exactness; 100% cleanroom.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"
#include "sy_mla.h"

namespace hy4s {
namespace mla_v3 {

// Runtime dispatch telemetry for zero-env verification (Strata Rule 2.2).
struct MlaXmxV3Stats {
    uint64_t prep_q_xmx_launches = 0;
    uint64_t vup_xmx_launches = 0;
    uint64_t prep_q_tokens = 0;
    uint64_t vup_tokens = 0;
    uint64_t prep_q_iq4_nl_launches = 0;
    uint64_t vup_iq4_nl_launches = 0;
};

// Query format support for Xe2 GRF128 XMX DPAS MLA prep_q / vup kernels.
bool mla_prep_q_xmx_supported(int fmt);
bool mla_vup_xmx_supported(int fmt);

// Batched per-head Xe2 XMX DPAS MLA Q-absorb + fused RoPE (`T = 1..8` & prefill `T >= 9`).
//   W_kb:    raw GGUF `[NH][512][192]` (Q8_0, IQ4_NL, BF16, F16, F32)
//   q_b:     float `[M][NH][256]` (`[0..191]` q_nope, `[192..255]` q_pe)
//   qa:      half  `[M][NH][576]` (`[0..511]` q_lat,  `[512..575]` roped q_pe)
//   d_step:  optional device StepParams for command_graph replay (reads p0 or a and optional TreePos)
// Returns true if dispatched on Xe2 ESIMD XMX; false if caller should fall back to portable SG32.
bool mla_prep_q_xmx_v3(sycl::queue& q, int fmt, const void* W_kb, const float* q_b, half* qa,
                       int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                       float theta, TreePos tp_host = {});

// Batched per-head Xe2 XMX DPAS MLA V-up + fused sigmoid gate (`T = 1..8` & prefill `T >= 9`).
//   W_vb:    raw GGUF `[NH][256][512]` (ALL 17 GGUF formats: BF16, F16, F32, Q8_0, IQ4_NL, IQ4_XS,
//            Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q1_0)
//   ctx:     half  `[M][NH][512]`
//   gate:    float `[M][NH][256]` or nullptr
//   o:       half  `[M][NH][256]`
// Returns true if dispatched on Xe2 ESIMD XMX; false if caller should fall back to portable SG32.
bool mla_vup_xmx_v3(sycl::queue& q, int fmt, const void* W_vb, const half* ctx, const float* gate,
                    half* o, int M, int NH);

MlaXmxV3Stats get_mla_xmx_v3_stats();
void reset_mla_xmx_v3_stats();

}  // namespace mla_v3
}  // namespace hy4s
