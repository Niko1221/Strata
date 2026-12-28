// SPDX-License-Identifier: MIT
// sy_esimd_moe_decode_v3.dp.hpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) GRF128 0-Spill
// Dedicated MT=1 K-Split Raw-GGUF Decode/Verify ESIMD MoE Engine (`dpas<8, 1|2|4|8>`).
//
// Eliminates the 90%-96.9% padded 32-row DPAS waste, SLM activation staging barriers, and 7-launch/layer
// overhead of prefill-reused `moe_decode_raw_v2` (`sy_esimd_moe_v2.dp.cpp:1564-1750`):
//   * Adaptive MT=1 XMX DPAS (`dpas<8, 1|2|4|8>`) per active expert job based on `jb.ntok`:
//       - At M=1 (16 experts x 1 tok) and ~75% of M=6 DFly2.1 verify experts (`ntok == 1`), executes
//         `dpas<8, 1>` (1 XMX row instead of 32 padded rows -> 32x less wasted DPAS compute!).
//   * In-WG 2-way K-split (`KS=2`) over K=1536 (6 superblocks -> 3 superblocks/thread) with deterministic
//     SLM reduction (`half0 + half1`), doubling EU occupancy on decode with ZERO extra launches or atomics!
//   * L1=streaming, L2=cached on cold expert weights + L1=cached, L2=cached on compact Q8_1 token activations
//     (zero SLM activation double-buffering, zero barriers inside the K-loop!).
//   * Fused `prep_resident_jobs_and_quant_v3` + `moe_decode_raw_prequant_v3` cuts 7 launches/layer -> 4 total
//     (3 MoE compute launches: GuFused -> Down -> Deterministic Scatter), eliminating `DecPrep` & `DecPack`!
//   * Supports ALL 14 raw-GGUF formats (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K` bit-exact int8 folded, `IQ4_NL`,
//     `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `Q1_0`) + mixed `gate != up`.
//   * Strict 0 B Xe2 register spill invariant @ GRF128; 0-ULP M=1 == M=2..8 parity; command_graph safe!
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"
#include "sy_l0_copy_engine.hpp"

namespace hy4s {
namespace xe2_v3 {

// Compact L1-resident pre-quantized token & hidden-activation workspace for MT=1 K-split decode/verify.
// Must be pre-allocated via `ensure(...)` prior to `command_graph` capture (zero allocations inside capture!).
struct MoeDecodeV3Workspace {
    // Unique token Q8_1 input activations (<= 16 KiB for M=8, D=1536 -> 100% L1/L2 resident!)
    int8_t* xq_tok = nullptr;     // [cap_M][nkb_D][32]
    float* dx_tok = nullptr;      // [cap_M][nkb_D]
    float* sx_tok = nullptr;      // [cap_M][nkb_D]  (dx * sum(xq[0..31]) for Q4_K / Q5_K min term)
    float* sx0_tok = nullptr;     // [cap_M][nkb_D]  (dx * sum(xq[0..15]) for Q2_K min0 term)
    float* sx1_tok = nullptr;     // [cap_M][nkb_D]  (dx * sum(xq[16..31]) for Q2_K min1 term)

    // Hidden Q8_1 activations emitted directly by fused Gate+Up+Clamped-SwiGLU
    int8_t* hq_dec = nullptr;     // [cap_jobs * 8][nkb_F][32]
    float* dh_dec = nullptr;      // [cap_jobs * 8][nkb_F]
    float* sh_dec = nullptr;      // [cap_jobs * 8][nkb_F]
    float* sh0_dec = nullptr;     // [cap_jobs * 8][nkb_F]
    float* sh1_dec = nullptr;     // [cap_jobs * 8][nkb_F]

    // Per-job Down outputs (fits in B70's 24 MiB L2 cache!) + optional mixed gate!=up scratch
    float* dec_y = nullptr;       // [cap_jobs * 8][D]
    float* g_tmp = nullptr;       // [cap_jobs * 8][F] (allocated only when allow_mixed == true)
    float* u_tmp = nullptr;       // [cap_jobs * 8][F] (allocated only when allow_mixed == true)

    int cap_M = 0;
    int cap_jobs = 0;
    int cap_D = 0;
    int cap_F = 0;
    bool has_mixed = false;

    bool ensure(sycl::queue& q, int max_jobs, int max_M, int D, int F, bool allow_mixed = true);
    void release(sycl::queue& q);
};

// Zero-env runtime telemetry counters (Strata Rule 2.2).
struct MoeDecodeV3Stats {
    uint64_t prep_quant_fused_launches = 0;
    uint64_t decode_v3_calls = 0;
    uint64_t gu_fused_ks2_launches = 0;
    uint64_t gu_mixed_ks2_launches = 0;
    uint64_t dn_ks2_launches = 0;
    uint64_t scatter_launches = 0;
    uint64_t r1_calls = 0;
    uint64_t r4_calls = 0;
    uint64_t r8_calls = 0;
};

// Query whether `fmt` and reduction dimension `K` are supported by MT=1 K-split raw-GGUF decode v3.
bool moe_decode_v3_supported(int fmt, int K);

// Single-launch fused GPU resident worklist builder + unique-token Q8_1 quantizer (command_graph safe!).
// Replaces `gpu_prep_resident_jobs` + `KHy4V2QuantF32` + `KHy4V2DecPrep` + `KHy4V2DecPack` (4 launches -> 1 launch!):
//   * WG 0 builds deduplicated ascending-expert `d_jobs_out[0..d_njobs_out[0]-1]` from `d_idx` & `d_exp_tbl`
//     (exact bit-identical order to `l0v2::gpu_prep_resident_jobs`, supporting both VRAM and USM host-pinned triples!).
//   * WGs 1..M quantize `z_dev[0..M-1, 0..D-1]` into `ws.xq_tok / dx_tok / sx_tok / sx0_tok / sx1_tok`.
bool prep_resident_jobs_and_quant_v3(sycl::queue& q,
                                     const int32_t* d_idx,              // [M][topk]
                                     const float* d_w,                  // [M][topk]
                                     const l0v2::ExpertPtrTriple* d_exp_tbl,  // [E]
                                     l0v2::MoeJobV2* d_jobs_out,        // [M * topk]
                                     int32_t* d_njobs_out,              // [2]: [0]=unique GPU jobs, [1]=misses
                                     const float* z_dev,                // [M][D]
                                     MoeDecodeV3Workspace& ws,
                                     int M, int E, int topk, int D,
                                     uint32_t req_flag_mask = 1u);

// Standalone token Q8_1 quantizer (used when caller already constructed `d_jobs` externally).
bool quantize_decode_tokens_v3(sycl::queue& q, const float* z_dev, MoeDecodeV3Workspace& ws, int M, int D);

// 3-launch MT=1 K-split raw-GGUF decode/verify consuming pre-quantized `ws.xq_tok` (GuFused -> Down -> Scatter;
// command_graph safe, 0 allocs when `ws.ensure(...)` called ahead of time, 0 B spills @ GRF128!).
bool moe_decode_raw_prequant_v3(sycl::queue& q,
                                int gate_fmt, int up_fmt, int dn_fmt,
                                const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                                int max_jobs, int M,
                                float* zout_dev,
                                MoeDecodeV3Workspace& ws,
                                int D, int F, float swiglu_clamp = 10.0f);

// Drop-in replacement for `xe2_v2::moe_decode_raw_v2` (Quant + GuFused + Down + Scatter = 4 launches,
// eliminating `DecPrep`, `DecPack`, SLM activation double-buffering, and 32-row padded DPAS waste!).
bool moe_decode_raw_v3(sycl::queue& q,
                       int gate_fmt, int up_fmt, int dn_fmt,
                       const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                       int max_jobs, int M,
                       const float* z_dev, float* zout_dev,
                       MoeDecodeV3Workspace& ws,
                       int D, int F, float swiglu_clamp = 10.0f);

MoeDecodeV3Stats get_moe_decode_v3_stats();
void reset_moe_decode_v3_stats();

}  // namespace xe2_v3
}  // namespace hy4s
