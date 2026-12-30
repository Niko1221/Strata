// Cleanroom deduplicated speculative verify MoE kernels (W=1..8) for Hy4.1-Flash CUDA.
//
// Key properties:
//   1. Zero-sync, CUDA-Graph-capturable GPU-side SMEM grouping (`verify_group_slots_gpu` / `k_group_verify_hy4`):
//      sorts/groups up to 256 (token, rank) entries by VRAM slot / expert ID in ~3-4 us, skipping negative entries.
//   2. ZERO `window_repeat_k`: `verify_dedup_gu_swiglu` indexes `n_tok` Rule-E quantized activation rows directly via
//      `item_toks[item * 8 + c]` (16x less activation quantization & DRAM traffic!).
//   3. Single weight read for colliding experts across `W=2..8` verify tokens: fused Gate + Up + (clamped) SwiGLU +
//      Rule-E quantization (`verify_dedup_gu_swiglu`) + deduplicated Down projection (`verify_dedup_down`).
//   4. Split-16 shared-memory IQ codebooks (`iq_smem_codebooks.cuh`) + 16-lane/superblock (`sb += 2`) full-warp
//      utilization for K=1536 (`nb=6`) across ALL 4 official GSQ-RCO quants (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`)
//      plus `IQ3_XXS`, `IQ3_S`, `IQ2_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`.
//   5. Works uniformly on BOTH 100%-resident expert planes AND partial-VRAM phased slot tables (`index[e] < 0` skip,
//      empty-phase cycle-1 early exit on all SM architectures `sm_61..sm_121`).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

/// Maximum (token, rank) entries supported in a single verify grouping call (e.g. W=16 x top_k=16 = 256).
constexpr int kVerifyDedupMaxEntries = 256;
/// Maximum colliding tokens grouped into a single deduplicated weight-read work item.
constexpr int kVerifyDedupMaxGroupW = 8;

/// Device-resident plan produced by `verify_group_slots_gpu` and consumed by `verify_dedup_gu_swiglu` and
/// `verify_dedup_down`. All pointers point inside a single caller-owned device workspace (zero runtime allocations,
/// 100% CUDA Graph capture safe).
struct VerifyDedupPlan {
    int32_t* item_slot = nullptr;     // [max_items] VRAM slot / expert index for work item g
    int32_t* item_cnt = nullptr;      // [max_items] active entries in item g (1..8)
    int32_t* item_entries = nullptr;  // [max_items * 8] original entry index e in [0, n_entries)
    int32_t* item_toks = nullptr;     // [max_items * 8] activation token index (e / top_k)
    int32_t* n_items = nullptr;       // [1] total deduplicated work items on device (0 => empty phase)
    int max_items = 0;                // capacity (typically n_entries <= kVerifyDedupMaxEntries)
};

/// Required device workspace bytes for a `VerifyDedupPlan` holding up to `max_entries` entries.
constexpr std::size_t verify_dedup_plan_bytes(int max_entries = kVerifyDedupMaxEntries) {
    const std::size_t m = static_cast<std::size_t>(max_entries > 0 ? max_entries : 1);
    const std::size_t aligned = ((m * (2u + 2u * static_cast<std::size_t>(kVerifyDedupMaxGroupW)) + 1u) * sizeof(int32_t) + 15u) &
                                ~std::size_t(15u);
    return aligned;
}

/// Partition a pre-allocated 16-byte-aligned device buffer (`>= verify_dedup_plan_bytes(max_entries)`) into `VerifyDedupPlan`.
inline VerifyDedupPlan make_verify_dedup_plan(void* dev_workspace, int max_entries = kVerifyDedupMaxEntries) {
    VerifyDedupPlan p{};
    if (dev_workspace == nullptr || max_entries <= 0) return p;
    auto* base = static_cast<int32_t*>(dev_workspace);
    const std::size_t m = static_cast<std::size_t>(max_entries);
    p.item_slot = base;
    p.item_cnt = p.item_slot + m;
    p.item_entries = p.item_cnt + m;
    p.item_toks = p.item_entries + m * static_cast<std::size_t>(kVerifyDedupMaxGroupW);
    p.n_items = p.item_toks + m * static_cast<std::size_t>(kVerifyDedupMaxGroupW);
    p.max_items = max_entries;
    return p;
}

/// Returns true if `verify_dedup_v2` has native kernels for GGUF quant `type`.
/// Supported: IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18), IQ3_S (21), Q2_K (10), Q3_K (11),
/// Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8).
bool verify_dedup_supported(int type) noexcept;

/// GPU-side SMEM grouping kernel (`k_group_verify_hy4`): groups `n_entries` (`<= kVerifyDedupMaxEntries`, `<= plan.max_items`)
/// entries by `slot_ids[e]` into deterministic deduplicated work items of up to 8 colliding tokens each.
/// Entries with `slot_ids[e] < 0` are ignored (supporting partial-VRAM phased slot tables).
/// Zero host syncs, zero allocations, 100% CUDA Graph capturable.
bool verify_group_slots_gpu(const int32_t* slot_ids, int n_entries, int top_k,
                            const VerifyDedupPlan& plan, void* stream);

/// Deduplicated fused Gate + Up + (clamped) SwiGLU + Rule-E quantization.
/// Reads each unique expert in `plan` ONCE across up to `W=8` colliding tokens, indexing `x_q8` (`n_tok` rows, stride
/// `act_row_size(n_in)`) directly with ZERO `window_repeat_k`. Writes Rule-E decode images straight into `h_q8` at each
/// entry's original slot `entry * act_row_size(n_out)`. Requires `n_out % 32 == 0` and `gate_type == up_type`.
bool verify_dedup_gu_swiglu(int type,
                            const void* w_gate, std::size_t gate_stride,
                            const void* w_up, std::size_t up_stride,
                            const void* x_q8,
                            void* h_q8,
                            int n_in, int n_out, float clamp,
                            const VerifyDedupPlan& plan, int max_items_launch,
                            void* stream);

/// Deduplicated Down projection: reads each unique expert in `plan` ONCE across up to `W=8` colliding entries,
/// gathering Rule-E activations from `h_q8` at `entry * act_row_size(n_in)` and scattering FP32 results to
/// `parts_out + entry * n_out`.
bool verify_dedup_down(int type,
                       const void* w_down, std::size_t down_stride,
                       const void* h_q8,
                       float* parts_out,
                       int n_in, int n_out,
                       const VerifyDedupPlan& plan, int max_items_launch,
                       void* stream);

/// Full one-call deduplicated verify MoE pipeline:
///   (1) `verify_group_slots_gpu` -> (2) `verify_dedup_gu_swiglu` -> (3) `verify_dedup_down`.
/// `x_q8` holds ONLY `n_tok` quantized rows (`act_size(dim, n_tok)` bytes — zero `window_repeat_k`!).
/// `h_q8_scratch` holds `n_entries` quantized rows (`act_size(ff, n_entries)` bytes).
/// `parts_out` receives `[n_entries][dim]` FP32 outputs in original `(token, rank)` order (untouched for `slot_ids[e] < 0`).
bool verify_dedup_moe_run(int gate_type, int up_type, int down_type,
                          const void* w_gate, std::size_t gate_stride,
                          const void* w_up, std::size_t up_stride,
                          const void* w_down, std::size_t down_stride,
                          const void* x_q8,
                          const int32_t* slot_ids, int n_tok, int top_k,
                          int dim, int ff, float clamp,
                          void* h_q8_scratch, float* parts_out,
                          const VerifyDedupPlan& plan, void* stream);

/// Standalone split-16 SMEM IQ/K-quant single-matrix GEMV (`ncols` in 1..8) using the exact same `sb += 2` +
/// `iq_smem_codebooks.cuh` path. Useful for A/B benchmarking split-16 SMEM codebook staging vs global `__ldg` at `W=1..8`
/// and as a clean drop-in upgrade for `own/decode_mv.cu`.
bool mmvq_smem_v2(int type, const void* weights, const void* x_q8, float* y,
                  int n_in, int n_out, int ncols, void* stream);

/// Zero-env dispatch telemetry counters for Stage-2 verification.
struct VerifyDedupStats {
    std::uint64_t group_calls = 0;
    std::uint64_t gu_fused_calls = 0;
    std::uint64_t down_calls = 0;
    std::uint64_t smem_iq_calls = 0;
};
VerifyDedupStats verify_dedup_stats() noexcept;
void verify_dedup_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
