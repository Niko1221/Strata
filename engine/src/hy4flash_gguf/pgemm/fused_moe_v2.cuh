// Clean-room fused MoE prefill v2 + Blackwell MXFP8 Tensor Core API for the Hy4.1-Flash GGUF engine.
//
// Drop-in standalone module (zero edits to existing engine files required until wiring):
//   - 1x token quantization + srow[] gather (eliminates 16x activation DRAM traffic)
//   - Fused Gate + Up + Clamped SwiGLU + in-register Q8_1 / MXFP8 quantization (zero FP32 intermediate DRAM writes)
//   - Multi-stage async cp.async pipeline (AST=3, SWT=2) + double-buffered decode + ldmatrix.m8n8.x4 + 0x4B400000 I2F
//   - Bit-exact 0-ULP Q3_K & Q2_K int8_t scale folding (full-depth m16n8k32 TC throughput!)
//   - GPU-side bucketed grouping (TR=128 + TR=64) with zero cudaStreamSynchronize host stalls
//   - Per-expert pointer tables (gate_ptrs/up_ptrs/down_ptrs or contiguous blob_ptrs[]) AND flat stride fallback
//   - Blackwell sm_120a mxf8f6f4 block-scaled E4M3+UE8M0 super-tile (WR=256xTR=128 / 256x64 / 128x128)
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::fused_moe_v2 {

/// Supported GGUF quantization format IDs (all 4 official GSQ-RCO quants + extended K/I/Q1_0 quants).
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeQ4_K    = 12;
constexpr int kTypeQ5_K    = 13;
constexpr int kTypeQ6_K    = 14;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS  = 17;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ3_S   = 21;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeIQ4_XS  = 23;
constexpr int kTypeQ1_0    = 41;

constexpr int kTileSmall     = 64;   ///< Bucketed small/tail tile rows (WW=4, WR=256)
constexpr int kTileBig       = 128;  ///< Bucketed big tile rows (WW=2, WR=128 or MXFP8 WR=256)
constexpr int kActBlockBytes = 80;   ///< 64 values + 16 B scales/sums (INT8) or UE8M0+pad (MXFP8)

enum class Backend : int {
    Auto       = 0,  ///< Mxfp8Sm120 on BW_BIG (sm_120, >= 160 SMs) when compiled & available, else Int8Tc
    Int8Tc     = 1,  ///< sm_80..sm_121 INT8 Tensor Core (AST=3, SWT=2, bit-exact Q3_K/Q2_K int8 fold)
    Mxfp8Sm120 = 2,  ///< Blackwell sm_120a/sm_121a mxf8f6f4 block-scaled E4M3+UE8M0 Tensor Core
};

/// Per-expert weight addressing supporting pointer tables (Rewrite #2 b.blob[] / TierPool) and flat stride fallback.
struct WeightSource {
    /// Mode 1: per-projection device pointer arrays [n_slot] (non-null takes priority).
    const void* const* gate_ptrs = nullptr;
    const void* const* up_ptrs   = nullptr;
    const void* const* down_ptrs = nullptr;

    /// Mode 2: single contiguous [gate | up | down] device blob pointer array [n_slot].
    const void* const* blob_ptrs = nullptr;
    std::size_t blob_up_off   = 0;
    std::size_t blob_down_off = 0;

    /// Mode 3: flat contiguous stride fallback (matches Hy4.1 ExpertGroup layout).
    const void* gate_base = nullptr;
    const void* up_base   = nullptr;
    const void* down_base = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
};

/// Device pointers carved out of scratch by fused_group_gpu().
struct GroupTables {
    std::int32_t* cnt      = nullptr;  ///< [n_slot] routed row count per expert/slot
    std::int32_t* off      = nullptr;  ///< [n_slot + 1] exclusive prefix sum of cnt
    std::int32_t* fill     = nullptr;  ///< [n_slot] atomic scatter cursor
    std::int32_t* ts128    = nullptr;  ///< [n_slot + 1] exclusive prefix sum of TR=128 tiles
    std::int32_t* ts64     = nullptr;  ///< [n_slot + 1] exclusive prefix sum of TR=64 tiles
    std::int32_t* tiles128 = nullptr;  ///< [max_tiles128 * 2] packed (expert, row0) int2 pairs
    std::int32_t* tiles64  = nullptr;  ///< [max_tiles64  * 2] packed (expert, row0) int2 pairs
    std::int32_t* slot     = nullptr;  ///< [n_ent] (token, pick) -> grouped row (-1 if unmapped)
    std::int32_t* src      = nullptr;  ///< [n_ent] grouped row -> token index (0..n_tok-1)
};

/// Full end-to-end launch descriptor for fused MoE prefill v2.
struct LaunchParams {
    const float* routed_in = nullptr;        ///< [n_tok, dim] FP32 activations (quantized once!)
    WeightSource weights{};                  ///< Per-expert pointers or flat stride
    int gate_type = 0;
    int up_type   = 0;
    int down_type = 0;
    int dim       = 1536;                    ///< expert_dim (multiple of 256)
    int hidden    = 1536;                    ///< expert_ff  (multiple of 256)
    int n_expert  = 512;                     ///< router expert count
    int n_slot    = 0;                       ///< 0 => n_expert; >0 with slot_of => partial-VRAM slot count
    const std::int32_t* slot_of = nullptr;   ///< optional device [n_expert] expert -> slot map (-1 if absent)
    int e0        = 0;                       ///< optional expert/slot sub-range start [e0, e1)
    int e1        = 0;                       ///< 0 => full [0, n_slot)
    int top_k     = 16;
    int n_tok     = 0;
    const std::int32_t* ids = nullptr;       ///< device [n_tok * top_k] router expert IDs
    const float* rw         = nullptr;       ///< device [n_tok * top_k] router weights
    float swiglu_clamp      = 0.0f;          ///< <= 0 disables clamp; > 0 applies silu(min(g,c))*clamp(u,-c,c)
    float* latent_out       = nullptr;       ///< device [n_tok, dim] FP32 output
    bool accumulate         = false;         ///< false: overwrite latent_out; true: accumulate into latent_out
    bool dm16               = true;          ///< true: coalesced FP16 down staging; false: FP32
    Backend backend         = Backend::Auto;
    void* scratch           = nullptr;
    std::size_t scratch_bytes = 0;
};

/// Zero-env feature telemetry & dispatch proof counters.
struct Stats {
    std::uint64_t group_launches        = 0;
    std::uint64_t int8_gu_launches      = 0;
    std::uint64_t int8_down_launches    = 0;
    std::uint64_t q3k_folded_launches   = 0;
    std::uint64_t q2k_folded_launches   = 0;
    std::uint64_t mxfp8_gu_launches     = 0;
    std::uint64_t mxfp8_down_launches   = 0;
    std::uint64_t combine_dm16_launches = 0;
    std::uint64_t combine_dm32_launches = 0;
};

/// Quant format & geometry helpers.
bool supported_type(int quant_type);
bool supported_gu_pair(int gate_type, int up_type);
bool supported_triplet(int gate_type, int up_type, int down_type);
std::size_t block_bytes(int quant_type);
std::size_t row_bytes(int quant_type, int cols);
std::size_t matrix_bytes(int quant_type, int rows, int cols);
std::size_t act_bytes(std::int64_t rows, int cols);

/// Scratch sizing helpers (all 16-byte aligned).
std::size_t group_scratch_bytes(std::int64_t n_ent, int n_slot);
std::size_t scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16 = true);
GroupTables group_tables_view(void* scratch, std::int64_t n_ent, int n_slot);

/// Runtime capability queries (strict per-arch separation).
bool int8_available(int dev = -1);
bool mxfp8_available(int dev = -1);
bool mxfp8_recommended(int dev = -1);  ///< Strictly BW_BIG: sm_120 with >= 160 SMs (PRO 6000 / RTX 5090)
bool mxfp8_supports_triplet(int gate_type, int up_type, int down_type);
const char* active_backend_name(Backend req = Backend::Auto, int dev = -1);
bool can_run(const LaunchParams& p, int dev = -1);

/// GPU-side grouping: builds counts, offsets, bucketed TR=128 & TR=64 tile lists, slot[] and src[] with 0 host syncs.
bool fused_group_gpu(const std::int32_t* ids, std::int64_t n_ent, int top_k, int n_expert,
                     const std::int32_t* slot_of, int n_slot, void* scratch, void* stream);

/// 1x token quantization (INT8 natural order with sums, or Blackwell MXFP8 E4M3 + UE8M0).
void quantize_tokens_q8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream);
void quantize_tokens_mxfp8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream);

/// Deterministic top-k weighted combine reading coalesced FP16 (dm16=true) or FP32 (dm16=false) down rows.
void combine_rows_v2(const void* dm, bool dm16, const std::int32_t* slot, const float* rw, int top_k, int dim,
                     int n_tok, float* latent, bool accumulate, void* stream);

/// Modular expert compute stages (caller supplies already-grouped tables and 1x quantized tokens).
bool run_int8_experts(const LaunchParams& p, const GroupTables& tb, const void* xa, void* ha, void* dm, void* stream);
bool run_mxfp8_experts(const LaunchParams& p, const GroupTables& tb, const void* xa, void* ha, void* dm, void* stream);

/// Single-call end-to-end fused MoE prefill (0 host syncs, auto-selects Blackwell MXFP8 vs INT8 TC).
bool run_fused_moe(const LaunchParams& p, void* stream);

/// Dispatch telemetry counters.
Stats stats();
void reset_stats();

namespace detail {
void record_mxfp8_gu();
void record_mxfp8_down();
}  // namespace detail

}  // namespace strata::hy4_flash::fused_moe_v2
