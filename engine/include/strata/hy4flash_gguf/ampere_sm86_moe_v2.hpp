// Clean-room Ampere sm_86 (RTX 3090 / 3080 / 3070 / 3060) High-Occupancy 64x128 2-Stage MoE
// + Exact Block-32 Q8_0 x Q8_1 INT8 Tensor-Core Dense Prefill GEMM for Hy4.1-Flash GGUF.
//
// Strictly preserves the Ampere sm_86 safety invariant:
//   - Per-row W8A8 re-quantization remains STRICTLY OFF on sm_86 (#10804: 128K deep-context recall).
//   - Instead, dense Q8_0 prefill executes exact block-32 Q8_0 x Q8_1 m16n8k32 INT8 Tensor Core GEMM
//     with native per-32-element FP16 weight scales and 0x4B400000 zero-I2F conversion (4x GeForce
//     sm_86 Tensor-Core rate vs half-rate FP16-accum-FP32 cuBLAS, 0 per-row scale drift).
//   - Fused MoE prefill uses a 64x128 2-stage cp.async configuration (256 threads, <= 39 KiB SMEM ->
//     2-3 CTAs/SM on sm_86's 100 KiB SMEM & 3-6 MiB L2) with kGrpM=8 CTA L2 swizzle across
//     IQ2_XXS, IQ2_S, Q2_K, Q3_K (including mixed gate_type != up_type and in-place blob_ptrs[]).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::ampere_sm86 {

/// GGUF quantization format IDs supported by this module.
constexpr int kTypeQ8_0    = 8;
constexpr int kTypeQ2_K    = 10;
constexpr int kTypeQ3_K    = 11;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_S   = 22;

/// Permanent #10804 safety invariant: per-row W8A8 re-quantization is NEVER allowed on sm_86.
constexpr bool kSm86AllowPerRowW8A8 = false;

/// Tile & swizzle parameters tuned specifically for Ampere sm_86 (3-6 MiB L2, 100 KiB SMEM).
constexpr int kMoeBusyTileRows   = 128;  ///< Busy-tile token rows per CTA (WR=64 x TR=128 2-stage + SWT, 2 CTAs/SM)
constexpr int kMoeBusyWeightRows = 64;   ///< Busy-tile output weight rows per CTA (256 threads = 8 warps)
constexpr int kMoeTileRows       = 64;   ///< Tail-tile token rows per CTA (WR=128 x TR=64 2-stage, 2-3 CTAs/SM)
constexpr int kMoeWeightRows     = 128;  ///< Tail-tile output weight rows per CTA (256 threads = 8 warps)
constexpr int kMoeGrpM           = 8;    ///< CTA L2 swizzle group size along token tiles
constexpr int kDenseTileM        = 128;  ///< Dense Q8_0 token tile rows (full cp.async 2-stage, 2 CTAs/SM)
constexpr int kDenseTileN        = 128;  ///< Dense Q8_0 output rows (46.0 KiB SMEM, 0 bank conflicts)
constexpr int kDenseTileK        = 64;   ///< Dense Q8_0 K step (2 x 32-elem Q8_0 blocks)
constexpr int kDenseGrpM         = 8;    ///< Dense CTA L2 swizzle group size along M
constexpr int kActBlockBytes     = 80;   ///< 64 int8 + float4{d0, d1, sum0, sum1}

/// Sub-tier classification separating Ampere high-VRAM (3090/A6000) vs tight-VRAM (3060/3070/3080).
enum class Sm86Tier : int {
    NotSm86 = 0,
    Tight   = 1,  ///< < 68 SMs or < 20 GiB VRAM (RTX 3060 / 3060 Ti / 3070 / 3080)
    High    = 2,  ///< >= 68 SMs and >= 20 GiB VRAM (RTX 3090 / 3090 Ti / A6000)
};

struct Sm86DeviceProfile {
    bool is_sm86 = false;
    bool int8_tc_available = false;
    bool allow_per_row_w8a8 = false;  ///< Always false on sm_86 (#10804)
    Sm86Tier tier = Sm86Tier::NotSm86;
    int cc = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    double vram_gib = 0.0;
};

/// Per-expert weight addressing supporting in-place TierPool blob_ptrs[] and flat stride fallback.
struct MoeWeightSource {
    const void* const* gate_ptrs = nullptr;
    const void* const* up_ptrs   = nullptr;
    const void* const* down_ptrs = nullptr;

    const void* const* blob_ptrs = nullptr;
    std::size_t blob_up_off   = 0;
    std::size_t blob_down_off = 0;

    const void* gate_base = nullptr;
    const void* up_base   = nullptr;
    const void* down_base = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride   = 0;
    std::size_t down_stride = 0;
};

/// Device tables carved out of scratch by group_gpu_64().
/// Dual-bucket scheduling: experts with > 64 rows emit TR=128 tiles (WR=64 x TR=128, 2 CTAs/SM),
/// and remainders <= 64 rows emit TR=64 tiles (WR=128 x TR=64, 2-3 CTAs/SM).
struct MoeGroupTables64 {
    std::int32_t* cnt      = nullptr;  ///< [n_slot] routed row count per slot
    std::int32_t* off      = nullptr;  ///< [n_slot + 1] exclusive prefix sum of cnt
    std::int32_t* fill     = nullptr;  ///< [n_slot] atomic scatter cursor
    std::int32_t* ts128    = nullptr;  ///< [n_slot + 1] exclusive prefix sum of TR=128 busy tiles
    std::int32_t* tiles128 = nullptr;  ///< [max_tiles128 * 2] packed int2(slot, row0)
    std::int32_t* ts64     = nullptr;  ///< [n_slot + 1] exclusive prefix sum of TR=64 tail tiles
    std::int32_t* tiles64  = nullptr;  ///< [max_tiles64 * 2] packed int2(slot, row0)
    std::int32_t* slot     = nullptr;  ///< [n_ent] (token, pick) -> grouped row (-1 if unmapped)
    std::int32_t* src      = nullptr;  ///< [n_ent] grouped row -> token index
};

/// Hardware occupancy snapshot (active CTAs/SM queried via cudaOccupancyMaxActiveBlocksPerMultiprocessor).
struct OccupancyInfo {
    int moe_busy_64x128_ctas_per_sm = 0;  ///< WR=64 x TR=128 2-stage + SWT (target >= 2 on sm_86)
    int moe_tail_128x64_ctas_per_sm = 0;  ///< WR=128 x TR=64 2-stage (target >= 2 on sm_86)
    int dense_q8_128x128_ctas_per_sm = 0; ///< 128x128x64 full cp.async Q8_0xQ8_1 (target >= 2 on sm_86)
};

/// End-to-end launch descriptor for sm_86 64x128 2-stage L2-swizzled fused MoE prefill.
struct MoeLaunchParams {
    const float* routed_in = nullptr;       ///< [n_tok, dim] FP32 activations (quantized 1x)
    MoeWeightSource weights{};              ///< Per-expert pointers, blob_ptrs[], or flat stride
    int gate_type = 0;
    int up_type   = 0;
    int down_type = 0;
    int dim       = 1536;                   ///< expert_dim (multiple of 256)
    int hidden    = 1536;                   ///< expert_ff (multiple of 256)
    int n_expert  = 512;
    int n_slot    = 0;                      ///< 0 => n_expert
    const std::int32_t* slot_of = nullptr;  ///< optional device [n_expert] expert -> slot (-1 if miss)
    int e0        = 0;
    int e1        = 0;                      ///< 0 => n_slot
    int top_k     = 16;
    int n_tok     = 0;
    const std::int32_t* ids = nullptr;      ///< device [n_tok * top_k]
    const float* rw         = nullptr;      ///< device [n_tok * top_k]
    float swiglu_clamp      = 0.0f;
    float* latent_out       = nullptr;      ///< device [n_tok, dim] FP32 (optional if down_parts_out used)
    void* down_parts_out    = nullptr;      ///< optional device [n_tok * top_k, dim] (FP16 if dm16 else FP32)
    bool accumulate         = false;
    bool dm16               = true;
    void* scratch           = nullptr;
    std::size_t scratch_bytes = 0;
};

/// Launch descriptor for exact block-32 Q8_0 x Q8_1 INT8 TC dense prefill GEMM.
/// Computes Y[M, N] = X[M, K] * W[N, K]^T where W is native GGUF Q8_0 (34 B per 32 weights).
struct DenseQ8Params {
    const void* w_q8_0    = nullptr;  ///< device [N, K/32 * 34 B] GGUF Q8_0 weights
    const float* x_f32    = nullptr;  ///< device [M, K] FP32 input activations (quantized per-32 on GPU)
    float* y_f32          = nullptr;  ///< device [M, N] FP32 output (row-major, ld = N)
    int M                 = 0;        ///< token count
    int N                 = 0;        ///< output features
    int K                 = 0;        ///< input features (multiple of 64)
    void* scratch         = nullptr;  ///< >= dense_q8_scratch_bytes(M, K)
    std::size_t scratch_bytes = 0;
};

/// Zero-env dispatch telemetry counters for Stage-2 verification.
struct Stats {
    std::uint64_t moe_group_launches    = 0;
    std::uint64_t moe_gu_launches       = 0;
    std::uint64_t moe_down_launches     = 0;
    std::uint64_t moe_q3k_folded_calls  = 0;
    std::uint64_t moe_q2k_folded_calls  = 0;
    std::uint64_t dense_q8_quant_calls  = 0;
    std::uint64_t dense_q8_gemm_calls   = 0;
    std::uint64_t sm86_w8a8_blocked     = 0;  ///< Incremented whenever #10804 guard confirms W8A8=OFF
};

/// Device & capability queries.
Sm86DeviceProfile query_device_profile(int dev = -1) noexcept;
OccupancyInfo query_kernel_occupancy(int quant_type = kTypeQ3_K) noexcept;
bool supported_moe_type(int quant_type) noexcept;
bool supported_moe_triplet(int gate_type, int up_type, int down_type) noexcept;
std::size_t moe_block_bytes(int quant_type) noexcept;
std::size_t moe_row_bytes(int quant_type, int cols) noexcept;
std::size_t moe_matrix_bytes(int quant_type, int rows, int cols) noexcept;
std::size_t moe_act_bytes(std::int64_t rows, int cols) noexcept;
std::size_t moe_group_scratch_bytes(std::int64_t n_ent, int n_slot) noexcept;
std::size_t moe_scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16 = true) noexcept;
MoeGroupTables64 moe_group_tables_view(void* scratch, std::int64_t n_ent, int n_slot) noexcept;

/// GPU-side grouping emitting uniform TR=64 tiles with 0 host syncs.
bool moe_group_gpu_64(const std::int32_t* ids, std::int64_t n_ent, int top_k, int n_expert,
                      const std::int32_t* slot_of, int n_slot, void* scratch, void* stream);

/// 1x token quantization into AB=80 natural layout.
void moe_quantize_tokens_q8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream);

/// Execute sm_86 64x128 2-stage L2-swizzled Gate+Up+SwiGLU+Q8 and Down kernels.
bool run_sm86_moe_experts(const MoeLaunchParams& p, const MoeGroupTables64& tb,
                          const void* xa, void* ha, void* dm, void* stream);

/// Single-call end-to-end sm_86 64x128 2-stage L2-swizzled fused MoE prefill.
bool can_run_moe(const MoeLaunchParams& p, int dev = -1) noexcept;
bool run_sm86_moe(const MoeLaunchParams& p, void* stream);

/// Exact block-32 Q8_0 x Q8_1 INT8 TC dense prefill GEMM (0x4B400000 zero-I2F, #10804-safe).
std::size_t dense_q8_scratch_bytes(int M, int K) noexcept;
bool can_run_dense_q8(const DenseQ8Params& p, int dev = -1) noexcept;
bool run_dense_q8_tc(const DenseQ8Params& p, void* stream);

/// Telemetry accessors.
Stats stats() noexcept;
void reset_stats() noexcept;

}  // namespace strata::hy4_flash::ampere_sm86
