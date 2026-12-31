// Cleanroom Turing (sm_75) INT8 TC (mma.sync.m8n8k16) & Volta (sm_70) FP16 HMMA (mma.sync.m8n8k4)
// grouped MoE prefill GEMM for the Hy4.1-Flash GGUF engine.
//
// Zero third-party kernel code. Designed from Strata's Rule-E activation format (own/act_format.hpp),
// the GGUF block formats, and NVIDIA PTX ISA specifications for sm_75 and sm_70 Tensor Cores.
//
// Supported quant formats (ALL 4 GSQ-RCO quants + extended):
//   - IQ2_XXS (16), IQ2_S (22), Q2_K (10), Q3_K (11)
//   - IQ3_XXS (18), IQ3_S (21), Q4_K (12), Q6_K (14), Q8_0 (8)
//
// Features:
//   - Exact bit-level int8 folding for Q2_K (sc*q in [0,45]) and Q3_K (-sc*q in [-128,+124]),
//     eliminating half-depth K=16 penalties on both Turing and Volta.
//   - Turing (sm_75): mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 + ldmatrix.sync.aligned.m8n8.x4
//     + 0x4B400000 float-magic I2F + SMEM codebooks + coalesced float4 epilogue.
//     Strictly gated via sm_75 Tensor-Core card allowlist (excludes non-TC GTX 16xx / T1000).
//   - Volta (sm_70): exact integer-in-FP16 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//     (512 FP16 FMA/clk/SM, exact 0-ULP integer dot products in FP32, zero bank-conflict SMEM stride).
//   - Supports BOTH per-expert pointer table (w_ptrs / b.blob[]) AND flat stride (w + z * expert_bytes).
//   - Supports BOTH pre-scattered activations (xq_row_map == nullptr) AND 1x token-quantized gather (xq_row_map).
//   - Optional compact GPU-side tile descriptor list (LegacyTileDesc) or standard 3D grid dispatch.
#pragma once

#include <cstddef>
#include <cstdint>

#include "prompt_gemm.hpp"

namespace strata::hy4_flash::pgemm {

/// Compact tile descriptor for zero-waste bucketed/compacted dispatch over active experts.
struct LegacyTileDesc {
    std::int32_t z;      ///< expert index in [0, n)
    std::int32_t tok0;   ///< starting row offset within expert z's range [0, bounds[z+1] - bounds[z])
};

/// Grouped GEMM product descriptor for legacy Tensor-Core prefill (Turing sm_75 / Volta sm_70).
/// Computes for each expert z in [0, n) and each routed row r in [bounds[z], bounds[z+1]):
///     dst[out_row * ld_dst + j] = W_z[j, :] . Xq[in_row, :]
/// where:
///   - W_z is at `w_ptrs[z] + w_ptr_byte_offset` if `w_ptrs != nullptr`, else `w + z * expert_bytes`.
///   - in_row is `xq_row_map[r]` if `xq_row_map != nullptr`, else `r`.
///   - out_row is `ids[r]` if `ids != nullptr`, else `r`.
struct LegacyProduct {
    const void* w = nullptr;                       ///< flat weight base (used when w_ptrs == nullptr)
    const void* const* w_ptrs = nullptr;           ///< optional device array [n] of per-expert weight pointers (b.blob[])
    std::size_t w_ptr_byte_offset = 0;             ///< optional byte offset added to each non-null w_ptrs[z]
    int type = 0;                                  ///< quant type id (kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, ...)
    std::int64_t w_rows = 0;                       ///< output rows N per expert (e.g. 1536)
    std::int64_t w_cols = 0;                       ///< inner dimension K (multiple of block elems: 256 for K/IQ, 32 for Q8_0)
    std::size_t expert_bytes = 0;                  ///< byte stride between experts when w_ptrs == nullptr
    int n = 1;                                     ///< number of experts / groups
    const void* xq = nullptr;                      ///< Rule-E quantized activations (ActBlock = 40 B / 32 vals), 4-byte aligned
    const std::int32_t* xq_row_map = nullptr;      ///< optional device gather map [total_rows] -> activation row index in xq
    const std::int32_t* bounds = nullptr;          ///< device [n + 1] cumulative row boundaries per expert
    const std::int32_t* ids = nullptr;             ///< optional device [total_rows] output row indices; nullptr = identity r
    const LegacyTileDesc* tiles = nullptr;         ///< optional compact device tile list [n_tiles] (overrides max_rows/n grid)
    std::int32_t n_tiles = 0;                      ///< number of entries in `tiles` when `tiles != nullptr`
    std::int64_t max_rows = 0;                     ///< largest expert row count (sizes grid.y when tiles == nullptr)
    std::int64_t opt_rows = 0;                     ///< typical rows per expert hint for tile BN selection (0 = max_rows)
    float* dst = nullptr;                          ///< F32 output buffer [*, ld_dst]
    std::int64_t ld_dst = 0;                       ///< output row stride in floats (>= w_rows)
};

/// Construct a LegacyProduct directly from an existing pgemm::Product (flat stride mode).
inline LegacyProduct legacy_product_from(const Product& p) {
    LegacyProduct lp;
    lp.w = p.w;
    lp.type = p.type;
    lp.w_rows = p.w_rows;
    lp.w_cols = p.w_cols;
    lp.expert_bytes = p.expert_bytes;
    lp.n = p.n;
    lp.xq = p.xq;
    lp.bounds = p.bounds;
    lp.ids = p.ids;
    lp.max_rows = p.max_rows;
    lp.opt_rows = p.opt_rows;
    lp.dst = p.dst;
    lp.ld_dst = p.ld_dst;
    return lp;
}

/// True iff `device` (default: current CUDA device) is a Turing sm_75 GPU with hardware Tensor Cores
/// (allowlists RTX 20xx, TITAN RTX, Quadro RTX, Tesla T4/T10; excludes GTX 16xx and T400/T600/T1000).
bool legacy_tc_device_is_turing_tc(int device = -1);

/// True iff `device` (default: current CUDA device) is a Volta sm_70 GPU (Tesla V100 / Titan V).
bool legacy_tc_device_is_volta(int device = -1);

/// True iff `type` is supported by the Turing/Volta Tensor-Core grouped GEMM kernels.
bool legacy_tc_type_supported(int type);

/// True iff `p` is valid and the current (or specified) device can execute it via Turing INT8 TC or Volta FP16 HMMA.
bool legacy_tc_can_run(const LegacyProduct& p, int device = -1);

/// Execute `p` on `stream` using Turing sm_75 INT8 TC or Volta sm_70 FP16 HMMA (selected by current device).
/// Returns true if launched cleanly, false if unsupported/invalid (caller can fall back cleanly).
bool legacy_tc_run(const LegacyProduct& p, void* stream);

/// Explicit architecture launch hooks (for unit tests and per-config benchmarking).
/// cfg_override: -1 = automatic tile pick; sm_75: 0=64x32, 1=64x64, 2=128x64, 3=64x16; sm_70: 0=64x32, 1=64x64.
bool legacy_tc_run_sm75(const LegacyProduct& p, int cfg_override, void* stream);
bool legacy_tc_run_sm70(const LegacyProduct& p, int cfg_override, void* stream);

/// Zero-env dispatch telemetry counters for QA sign-off.
struct LegacyTcStats {
    std::uint64_t sm75_launches = 0;
    std::uint64_t sm70_launches = 0;
    std::uint64_t sm75_ctas = 0;
    std::uint64_t sm70_ctas = 0;
};

LegacyTcStats legacy_tc_stats();
void legacy_tc_reset_stats();

}  // namespace strata::hy4_flash::pgemm
