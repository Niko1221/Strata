// Cleanroom Pre-Blackwell Phase B (46-2): Zero-Sync GPU-Grouped Fused Gate+Up+SwiGLU MoE Pipeline
// + Batched BF16->FP16 Strided-Batched cuBLAS Helper (wk_b / wv_b) for Volta (sm_70) & Turing (sm_75).
//
// Strict per-architecture separation:
//   - Volta  (sm_70, Tesla V100 / Titan V): mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//     exact integer-in-FP16 HMMA using 96 KiB SMEM carveout (NO ldmatrix, NO cp.async, NO BF16 TC).
//   - Turing (sm_75, RTX 20xx / TITAN RTX / Quadro RTX / Tesla T4): mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
//     INT8 IMMA + ldmatrix.m8n8.x4 + 0x4B400000 zero-I2F (NO cp.async, NO BF16 TC; non-TC GTX 16xx excluded).
//
// Features:
//   - Zero host cudaStreamSynchronize between router and MoE: GPU-side compact LegacyTileDesc prefix-sum
//     into 3 row buckets (BN=64, BN=32, BN=16) + 1x Rule-E token quantization + indirect b.blob[] pointers.
//   - Single-pass fused Gate + Up + Clamped SwiGLU + in-register/SMEM Rule-E ActBlock quantization across
//     all 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K — uniform and all 12 mixed gate/up pairs) + Q4_K / Q8_0.
//   - Bit-exact 0-ULP Q3_K (-sc*q in [-128,+124]) and Q2_K (sc*q in [0,45]) int8 folding on both sm_70 & sm_75.
//   - Down-projection with fused top-k weighted scatter-add (default ON, zero intermediate dm DRAM round-trip!)
//     plus optional deterministic DM16/DM32 + combine path.
//   - Batched BF16->FP16 + cublasGemmStridedBatchedEx(CUDA_R_16F, CUBLAS_COMPUTE_32F) for 32-head wk_b / wv_b.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::fused_moe_legacy_v2 {

/// Supported GGUF quantization format IDs.
constexpr int kTypeQ8_0    = 8;
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeQ4_K    = 12;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_S   = 22;
constexpr int kTypeBF16    = 30;

/// Compact 8-byte GPU tile descriptor (binary-identical to pgemm::LegacyTileDesc).
struct LegacyTileDesc {
    std::int32_t z;      ///< expert/slot index in [0, n_slot)
    std::int32_t tok0;   ///< starting row offset within expert z's range [0, off[z+1] - off[z])
};

/// Per-expert weight addressing: pointer tables (b.blob[] / TierPool) or flat contiguous stride.
struct WeightSource {
    /// Mode 1: per-projection device pointer arrays [n_slot] (non-null takes priority).
    const void* const* gate_ptrs = nullptr;
    const void* const* up_ptrs   = nullptr;
    const void* const* down_ptrs = nullptr;

    /// Mode 2: single contiguous [gate | up | down] device blob pointer array [n_slot] (b.blob[]).
    const void* const* blob_ptrs = nullptr;
    std::size_t blob_gate_off = 0;
    std::size_t blob_up_off   = 0;
    std::size_t blob_down_off = 0;

    /// Mode 3: flat contiguous stride fallback.
    const void* gate_base = nullptr;
    const void* up_base   = nullptr;
    const void* down_base = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
};

/// GPU-side grouping and compact tile descriptor tables carved from scratch by group_legacy_gpu().
struct GroupTables {
    std::int32_t*   cnt     = nullptr;  ///< [n_slot] routed row count per slot
    std::int32_t*   off     = nullptr;  ///< [n_slot + 1] exclusive prefix sum of cnt
    std::int32_t*   fill    = nullptr;  ///< [n_slot] atomic scatter cursor
    std::int32_t*   ts64    = nullptr;  ///< [n_slot + 1] prefix sum of BN=64 tiles (>32 rows)
    std::int32_t*   ts32    = nullptr;  ///< [n_slot + 1] prefix sum of BN=32 tiles (17..32 rows)
    std::int32_t*   ts16    = nullptr;  ///< [n_slot + 1] prefix sum of BN=16 tiles (1..16 rows)
    LegacyTileDesc* tiles64 = nullptr;  ///< [max_tiles64] compact BN=64 tiles
    LegacyTileDesc* tiles32 = nullptr;  ///< [max_tiles32] compact BN=32 tiles
    LegacyTileDesc* tiles16 = nullptr;  ///< [max_tiles16] compact BN=16 tiles
    std::int32_t*   slot    = nullptr;  ///< [n_ent] (token * top_k + pick) -> grouped row (-1 if absent)
    std::int32_t*   src     = nullptr;  ///< [n_ent] grouped row -> token index (1x xq_row_map!)
    float*          row_rw  = nullptr;  ///< [n_ent] grouped row -> router weight (for fused scatter-add)
};

/// End-to-end launch descriptor for zero-sync legacy TC fused MoE prefill/verify/decode.
struct LaunchParams {
    const float* routed_in = nullptr;        ///< [n_tok, dim] FP32 activations (quantized 1x unless routed_in_q8 set)
    const void*  routed_in_q8 = nullptr;     ///< optional pre-quantized 1x Rule-E ActBlock buffer [n_tok, dim/32]
    WeightSource weights{};                  ///< Per-expert pointers (b.blob[]) or flat stride
    int gate_type = 0;
    int up_type   = 0;
    int down_type = 0;
    int dim       = 1536;                    ///< expert_dim (multiple of 256 for K/IQ, 64 for Q8_0)
    int hidden    = 1536;                    ///< expert_ff  (multiple of 64)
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
    bool accumulate         = false;         ///< false: zero/overwrite latent_out; true: accumulate into latent_out
    bool fused_scatter_add  = true;          ///< true: fused top-k weighted scatter-add in down-proj (0 dm buffer!)
    bool dm16               = false;         ///< when fused_scatter_add==false: true=FP16 dm, false=FP32 dm
    void* scratch           = nullptr;
    std::size_t scratch_bytes = 0;
};

/// Zero-env feature telemetry & dispatch proof counters.
struct Stats {
    std::uint64_t group_launches       = 0;
    std::uint64_t sm70_gu_launches     = 0;
    std::uint64_t sm70_down_launches   = 0;
    std::uint64_t sm75_gu_launches     = 0;
    std::uint64_t sm75_down_launches   = 0;
    std::uint64_t fused_scatter_down   = 0;
    std::uint64_t combine_launches     = 0;
    std::uint64_t q3k_folded_launches  = 0;
    std::uint64_t q2k_folded_launches  = 0;
    std::uint64_t bf16_batched_gemms   = 0;
};

/// Architecture detection (strict per-arch separation; excludes non-TC GTX 16xx / T1000).
bool device_is_volta(int dev = -1);
bool device_is_turing_tc(int dev = -1);
bool available(int dev = -1);
const char* active_arch_name(int dev = -1);

/// Quant format & geometry helpers.
bool supported_type(int quant_type);
bool supported_gu_pair(int gate_type, int up_type);
bool supported_triplet(int gate_type, int up_type, int down_type);
std::size_t block_bytes(int quant_type);
std::size_t block_elems(int quant_type);
std::size_t row_bytes(int quant_type, int cols);
std::size_t matrix_bytes(int quant_type, int rows, int cols);
std::size_t rule_e_act_bytes(std::int64_t rows, int cols);

/// Scratch sizing helpers (16-byte aligned).
std::size_t group_scratch_bytes(std::int64_t n_ent, int n_slot);
std::size_t scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok,
                          bool fused_scatter_add = true, bool dm16 = false);
GroupTables group_tables_view(void* scratch, std::int64_t n_ent, int n_slot);

/// Full capability & parameter check.
bool can_run(const LaunchParams& p, int dev = -1);

/// GPU-side zero-sync grouping: builds cnt, off, compact LegacyTileDesc lists (BN=64/32/16), slot, src, row_rw.
bool group_legacy_gpu(const std::int32_t* ids, const float* rw, std::int64_t n_ent, int top_k,
                      int n_expert, const std::int32_t* slot_of, int n_slot,
                      void* scratch, void* stream);

/// 1x Rule-E token activation quantization (40 B / 32 values, binary-exact with own::ActBlock).
void quantize_tokens_rule_e(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream);

/// Deterministic top-k weighted combine (used when fused_scatter_add == false).
void combine_rows_legacy(const void* dm, bool dm16, const std::int32_t* slot, const float* rw,
                         int top_k, int dim, int n_tok, float* latent, bool accumulate, void* stream);

/// Modular expert compute stages (auto-dispatches Volta sm_70 m8n8k4 vs Turing sm_75 m8n8k16).
bool run_experts_legacy(const LaunchParams& p, const GroupTables& tb,
                        const void* xa, void* ha, void* dm, void* stream);

/// Single-call end-to-end zero-sync fused MoE pipeline (0 cudaStreamSynchronize!).
bool run_fused_moe_legacy(const LaunchParams& p, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Batched BF16 -> FP16 + Strided-Batched cuBLAS Tensor-Core Helper for 32-Head wk_b & wv_b
// Replaces 128-256x scalar bf16_gemv_grouped re-reads on Volta (sm_70) and Turing (sm_75).

/// Clamped IEEE BF16 (uint16_t) -> FP16 (__half) conversion on GPU (clamps to [-65504, +65504]).
void bf16_to_f16_clamped(const void* src_bf16, void* dst_f16, std::int64_t count, void* stream);

/// Clamped FP32 -> FP16 (__half) conversion on GPU (clamps to [-65504, +65504]).
void f32_to_f16_clamped(const float* src_f32, void* dst_f16, std::int64_t count, void* stream);

/// Scratch bytes needed for grouped_bf16_legacy_fp16_run (pass w_is_f16=true if weights are already cached in FP16).
std::size_t grouped_bf16_legacy_scratch_bytes(int n_in, int n_out, int n_group, int n_tok, bool w_is_f16 = false);

/// Strided-batched FP16 Tensor-Core GEMM with FP32 accumulation for per-head MLA projections (wk_b / wv_b):
///   For each head g in [0, n_group): y[g, n_tok, n_out] = x[g, n_tok, n_in] * w[g, n_out, n_in]^T
/// `w` is BF16 [n_group, n_out, n_in] (or FP16 if `w_is_f16 == true`); `x` and `y` are FP32.
/// If `cublas_handle == nullptr`, uses a thread-local cached cuBLAS handle.
bool grouped_bf16_legacy_fp16_run(const void* w, bool w_is_f16, const float* x,
                                  int n_in, int n_out, int n_group, int n_tok,
                                  float* y, void* scratch, std::size_t scratch_bytes,
                                  void* cublas_handle, void* stream);

/// Release any thread-local cached cuBLAS handle owned by this module.
void release_legacy_cublas();

/// Dispatch telemetry counters.
Stats stats();
void reset_stats();

}  // namespace strata::hy4_flash::fused_moe_legacy_v2
