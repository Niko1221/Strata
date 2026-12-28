// SPDX-License-Identifier: MIT
// sy_esimd_moe_v2.dp.hpp - Intel Arc Pro B70 / Battlemage (Xe2 bmg-g31 / bmg-g21) Raw-GGUF MT=4/8 ESIMD s8 XMX DPAS
// MoE Prefill Engine (ZERO host CPU weight repacking, ZERO +34.55% Q3_K packing bloat, 0 B Xe2 register spills!).
//
// Supported native raw GGUF quantization formats:
//   - GSQ-RCO primary formats: IQ2_XXS (216), IQ2_S (222), Q2_K (210), Q3_K (211, bit-exact int8 folding -(q*sc) in [-128,+124]!)
//   - Extended formats:        IQ3_XXS (218), Q4_K (212), Q6_K (214), Q8_0 (208)
//
// Architecture highlights:
//   * Reads raw GGUF weight bytes directly from VRAM or Copy-Engine streaming ring slots (eliminates pack_weights_host()!).
//   * Quantizes T unique input tokens ONCE into Q8_1 (16x less activation quantization & DRAM traffic than per-assignment gather).
//   * Work-group WGT=8 double-buffered SLM activation staging (MT=4 @ GRF128 for <=48 tok/expert, MT=8 @ GRF256 for >48 tok/expert).
//   * Codebook placement rule: IQ2_XXS (2 KiB) & IQ3_XXS (1 KiB) stage in SLM; IQ2_S (8 KiB) stays in L1 cache (zero bank conflicts).
//   * Runtime even-parity sign decoding for IQ2_XXS / IQ3_XXS (zero sign-table gathers).
//   * Fused Gate + Up + Clamped-SwiGLU (clamp_lim = 10.0f) -> Q8_1 hidden tiles in SLM/registers when gate_fmt == up_fmt,
//     with zero-fallback split-projection + fused clamped-SwiGLU->Q8_1 path when gate_fmt != up_fmt.
//   * 100% cleanroom Strata implementation; strict 0 B Xe2 register spill invariant.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "sy_common.h"
#include "sy_l0_copy_engine.hpp"

namespace hy4s {
namespace xe2_v2 {

// Descriptor for one active expert in a raw-GGUF grouped prefill wave.
// Layout matches hy4s::xe2::GroupedMoeItem, except gate/up/down point directly to RAW GGUF bytes (zero repacking!).
struct alignas(32) RawMoeItem {
    const uint8_t* gate;  // raw GGUF row-major [F, D]
    const uint8_t* up;    // raw GGUF row-major [F, D]
    const uint8_t* down;  // raw GGUF row-major [D, F]
    int32_t pbase;        // start offset in [0..P)
    int32_t ntok;         // number of routed tokens assigned to this expert
};
static_assert(sizeof(RawMoeItem) == 32, "xe2_v2::RawMoeItem must be 32 B");

// Reusable device workspace for raw-GGUF ESIMD MoE prefill v2.
// Eliminates persistent 402.6 MB FP32 gathered z_packed & 402.6 MB FP32 h_buf buffers!
struct MoeV2Workspace {
    int8_t* xq_tok = nullptr;     // [cap_tok][D] unique token Q8_1 int8 payload
    float* dx_tok = nullptr;      // [cap_tok][D/32] unique token Q8_1 scales
    int8_t* xq = nullptr;         // [cap_tiles][D/32][8][32] packed 8-row input A-tiles
    float* dx = nullptr;          // [cap_tiles][D/32][8] packed input scales
    int8_t* hq = nullptr;         // [cap_tiles][F/32][8][32] packed hidden Q8_1 A-tiles
    float* dh = nullptr;          // [cap_tiles][F/32][8] packed hidden scales
    int32_t* tile0 = nullptr;     // [cap_items + 1]
    int32_t* rb0 = nullptr;       // [cap_items + 1]
    int32_t* tile_exp = nullptr;  // [cap_tiles]
    int32_t* rb_exp = nullptr;    // [cap_rb]
    int32_t* nrb = nullptr;       // [2]: [0] = total row-blocks, [1] = total 8-row tiles
    float* g_tmp = nullptr;       // [cap_p_mixed][F] allocated ONLY when mixed gate_fmt != up_fmt is invoked
    float* u_tmp = nullptr;       // [cap_p_mixed][F] allocated ONLY when mixed gate_fmt != up_fmt is invoked
    RawMoeItem* dec_items = nullptr;  // [cap_dec_jobs] for zero-sync GPU raw-GGUF decode/verify
    float* dec_y = nullptr;           // [cap_dec_jobs * 8 * D] for zero-sync GPU raw-GGUF decode/verify

    size_t cap_tok_x = 0;
    size_t cap_tile_x = 0;
    size_t cap_tile_h = 0;
    size_t cap_items = 0;
    size_t cap_meta_t = 0;
    size_t cap_meta_rb = 0;
    size_t cap_p_mixed = 0;
    size_t cap_dec_jobs = 0;
    size_t cap_dec_y = 0;

    bool ensure(sycl::queue& q, int nitems, int T, int max_tiles, int max_rb, int D, int F,
                int P_mixed = 0);
    bool ensure_decode(sycl::queue& q, int max_jobs, int max_M, int D, int F, bool allow_mixed = true);
    void release(sycl::queue& q);
};

// Runtime dispatch telemetry (zero-env observability per Strata Rule 2).
struct MoeV2DispatchStats {
    uint64_t raw_gu_fused_launches = 0;
    uint64_t raw_gu_mixed_launches = 0;
    uint64_t raw_dn_launches = 0;
    uint64_t raw_dec_launches = 0;
    uint64_t mt4_launches = 0;
    uint64_t mt8_launches = 0;
    uint64_t q3k_folded_launches = 0;
    uint64_t iq2s_l1_launches = 0;
    uint64_t q1_0_raw_launches = 0;
    uint64_t tokens_quantized_once = 0;
};

// Query whether `fmt` is supported by the raw-GGUF ESIMD s8 XMX DPAS prefill v2 kernels.
bool raw_moe_v2_supported(int fmt, int K);

// Force tile height for benchmarking/testing: 0 = auto (MT=4 for mean<=48 or Q2_K/Q6_K, MT=8 otherwise), 4 = MT4, 8 = MT8.
void set_mt_override(int mt);
int get_mt_override();

// Choose optimal MT (4 or 8) given average tokens/expert and quantization formats.
int choose_mt(int avg_ntok, int gate_fmt, int up_fmt, int dn_fmt);

// Step 1: Quantize T unique input tokens ONCE (FP32 z_dev[T, D] -> Q8_1 xq_tok[T, D], dx_tok[T, D/32]).
bool quantize_tokens_f32_q81(sycl::queue& q, const float* z_dev, int8_t* xq_tok, float* dx_tok, int T, int D);

// Step 1b: Quantize T unique FP16 input tokens ONCE (FP16 z_dev_h[T, D] -> Q8_1 xq_tok, dx_tok).
bool quantize_tokens_f16_q81(sycl::queue& q, const half* z_dev_h, int8_t* xq_tok, float* dx_tok, int T, int D);

// Full raw-GGUF ESIMD XMX DPAS grouped MoE prefill (Gate + Up + Clamped-SwiGLU -> Q8_1 + Down -> y_packed[P, D]).
//   - If `d_ptok != nullptr`: gathers directly from T unique quantized tokens `z_dev[T, D]` using `d_ptok[P]` (ZERO 402 MB gather buffer!).
//   - If `d_ptok == nullptr`: treats `z_dev` as already-packed `[P, D]` (with `T = P`).
//   - Supports arbitrary combinations of `gate_fmt`, `up_fmt`, `dn_fmt` (both equal and mixed `gate_fmt != up_fmt`).
//   - All kernels run asynchronously on `q` with ZERO host synchronization and strict 0 B Xe2 register spills.
bool moe_prefill_raw_v2(sycl::queue& q,
                        int gate_fmt, int up_fmt, int dn_fmt,
                        const RawMoeItem* d_items, int nitems, int T, int P,
                        const float* z_dev, const int32_t* d_ptok,
                        float* y_packed,
                        MoeV2Workspace& ws,
                        int D, int F, float swiglu_clamp = 10.0f);

// Variant that consumes pre-quantized unique tokens (xq_tok[T, D], dx_tok[T, D/32]) directly — ideal for Layer-Major
// 32K-128K superchunk waves where unique tokens were already quantized once!
bool moe_prefill_raw_prequant_v2(sycl::queue& q,
                                 int gate_fmt, int up_fmt, int dn_fmt,
                                 const RawMoeItem* d_items, int nitems, int P,
                                 const int8_t* xq_tok, const float* dx_tok,
                                 const int32_t* d_ptok,
                                 float* y_packed,
                                 MoeV2Workspace& ws,
                                 int D, int F, float swiglu_clamp = 10.0f);

// Vectorized ESIMD weighted scatter-accumulate:
//   zout_dev[t, k] = (accumulate ? zout_dev[t, k] : 0) + sum_{j=0..tcnt[t]-1} y_packed[tidx[t*16+j], k] * tw[t*16+j]
bool scatter_moe_out_v2(sycl::queue& q,
                        const float* y_packed,
                        const int32_t* d_tcnt, const int32_t* d_tidx, const float* d_tw,
                        float* zout_dev, int T, int D, int topk, bool accumulate);

// Zero-sync GPU raw-GGUF decode/verify (M = 1..8 in ONE wave, 0-ULP M=1 == M=2..8, command_graph safe!).
// Consumes `d_jobs[0..d_njobs[0]-1]` built directly on device by `l0v2::gpu_prep_resident_jobs` (or uploaded from host).
// Caller MUST pre-allocate `ws.ensure_decode(...)` prior to `command_graph` capture so zero allocations occur inside capture!
bool moe_decode_raw_v2(sycl::queue& q,
                       int gate_fmt, int up_fmt, int dn_fmt,
                       const l0v2::MoeJobV2* d_jobs, const int32_t* d_njobs,
                       int max_jobs, int M,
                       const float* z_dev, float* zout_dev,
                       MoeV2Workspace& ws,
                       int D, int F, float swiglu_clamp = 10.0f);

MoeV2DispatchStats get_moe_v2_stats();
void reset_moe_v2_stats();

}  // namespace xe2_v2
}  // namespace hy4s
