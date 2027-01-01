// Clean-room 4-Bit Exact-Greedy Bit-Plane LM Head (`vhead_bitplane`) for Hy4.1-Flash GGUF.
//
// Targets >= 22 GiB Ampere / Ada / Blackwell GPUs (RTX 4090, RTX 3090, RTX PRO 6000, A6000, A100):
//   - Repacks output.weight (BF16=30, Q8_0=8, Q6_K=14, Q4_K=12) at load time into coalesced 4-bit
//     nibble hi_tiled (m16n8k32 INT8 TC layout) + per-32 fp16 scales + 8-group Cauchy-Schwarz
//     residual norm bounds rho_sb (plus quantized-weight norm wnorm_sb for BF16 inputs).
//   - Stage 1 streams ONLY the 4-bit hi_tiled plane (~3.5x less bandwidth than BF16, ~2x less than Q8_0)
//     across T = 1..16 tokens simultaneously using mma.sync.m16n8k32 + 0x4B400000 zero-I2F, computing
//     exact per-tile Cauchy-Schwarz upper bounds tile_hi[t][tile] and top-1 seed row d_seed_best[t].
//   - Seed pass (1 warp/token) evaluates exact dot product of d_seed_best[t] to tighten d_max_lo[t].
//   - Stage 2 evaluates exact dot products ONLY on tiles with tile_hi[t][tile] >= d_max_lo[t],
//     producing 100.000% bit-exact greedy argmax (lowest vocab id breaks ties) with 0 false negatives!
//   - Zero dependency on non-hy4flash_gguf engines; 100% CUDA Graph capturable.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Minimum GPU VRAM (22 GiB) for default-ON vhead_bitplane residency (zero VRAM tax on 8-16 GB cards).
constexpr double kVheadMinAutoVramGib = 22.0;

/// Supported Hy4.1-Flash output.weight quant types.
constexpr int kVheadTypeQ8_0 = 8;
constexpr int kVheadTypeQ4_K = 12;
constexpr int kVheadTypeQ6_K = 14;
constexpr int kVheadTypeBF16 = 30;

constexpr int kVheadMaxTokens  = 16;
constexpr int kVheadRhoGroups  = 8;

/// Zero-env feature telemetry counters for Stage-2 verification.
struct VheadBitplaneStats {
    std::uint64_t calls = 0;
    std::uint64_t tokens_scored = 0;
    std::uint64_t total_tiles_screened = 0;
    std::uint64_t stage2_surviving_tiles = 0;
};

struct VheadBitplaneHandle;

/// Returns true on CUDA devices with cc >= 80 (Ampere / Ada / Hopper / Blackwell).
bool vhead_bitplane_hw_supported(int dev = -1) noexcept;

/// Returns true when default-ON auto policy qualifies: cc >= 80 && total_vram >= 22 GiB
/// (RTX 3090 24G, RTX 4090 24G, RTX PRO 6000, A6000, A100; false on 12-16 GB cards).
bool vhead_bitplane_auto_eligible(int dev = -1) noexcept;

/// Create a bit-plane LM head handle from device-resident output.weight `[n_out, n_in]`.
///   - `weight_type`: kVheadTypeBF16 (30), kVheadTypeQ8_0 (8), kVheadTypeQ6_K (14), or kVheadTypeQ4_K (12).
///   - `n_in`: hidden dim (multiple of 256, e.g. 3072).
///   - `n_out`: vocabulary size (e.g. 120832 / 152064 / 248320).
///   - `max_tokens`: 1..kVheadMaxTokens (default 16).
///   - `allow_low_vram`: false enforces >= 22 GiB default policy; true allows explicit benchmark/override.
VheadBitplaneHandle* vhead_bitplane_create(int weight_type, const void* d_weights,
                                           int n_in, int n_out,
                                           int max_tokens = kVheadMaxTokens,
                                           bool allow_low_vram = false);

void vhead_bitplane_destroy(VheadBitplaneHandle* h);

/// Total VRAM bytes held by the bit-plane index + per-call scratch buffers.
std::size_t vhead_bitplane_bytes(const VheadBitplaneHandle* h) noexcept;

/// Exact greedy argmax directly from FP32 normalized hidden states `x_f32` `[T, n_in]`.
/// Writes exact winning token IDs into device `out_tokens[T]` (100% lossless vs full BF16/Q8_0/Q6_K/Q4_K logits!).
/// Optional `out_scores[T]` receives the exact FP32 winning logit value per token.
/// Optional `out_surviving_tiles` (device uint64_t[1], atomicAdd) records exact Stage-2 tile count for profiling.
bool vhead_bitplane_argmax_f32(VheadBitplaneHandle* h, const float* x_f32, int T,
                               std::int32_t* out_tokens, void* stream,
                               float* out_scores = nullptr,
                               std::uint64_t* out_surviving_tiles = nullptr);

/// Telemetry accessors.
VheadBitplaneStats vhead_bitplane_stats() noexcept;
void vhead_bitplane_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
