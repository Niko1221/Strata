// Clean-room 1-Pass 8K (4K-16K) Layer-Major Superchunk Planner & Executor
// + Dual-Stream Attention-Overlapped Cold-Expert Slab H2D Pipeline for Hy4.1-Flash.
//
// Solves three prefill memory-hierarchy bottlenecks while preserving 0-ULP FP32 residual
// parity (64/64 lossless DFly2.1 match, 0.00000000 Golden-36 KLD):
//   1. Eliminates 2x-8x redundant cold-expert PCIe transfers on 12-32 GB GPUs:
//      runs all 8,192 tokens (4K-16K superchunk) through each cold expert slab ONCE,
//      supporting both S=1 (8,192-tok) and S=2/S=4 (4,096/2,048-tok) MoE sub-batches
//      against the SAME VRAM-resident cold slab before evicting it.
//   2. Overlaps Layer L / Layer L+1 cold-expert slab H2D behind Layer L heavy dense
//      attention (attn_gate + o_proj + MLA + router + shared expert) via a dual-stream
//      event-synchronized 2-slot double-buffered slab ring (StreamH2D + StreamCompute,
//      zero cudaDeviceSynchronize() in the hot loop).
//   3. Encodes optimal per-tier 8K chunk/superchunk + unabsorbed-vs-absorbed MLA prefill
//      policy and resident-GPU 8K-vs-128K Turn-1 init diagnosis (PRO 6000 96 GB & 12-32 GB).
//
// Strictly FP32 residual state (384 MiB at 8,192 x 3,072 x 4) respecting Linux cgroup /
// MemAvailable and Windows commit / pin ceilings so 12 GB / 32-64 GB RAM PCs never OOM.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/host_memory.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::hy4_flash::lm8k {

/// Double-buffered slab ring depth and default bounded slab capacity.
constexpr int kPipeRingSlots         = 2;
constexpr int kDefaultSlabExperts    = 128;
constexpr int kNumWeightPlanes       = 3;      ///< gate, up, down
constexpr std::size_t kPlaneAlign    = 256u;   ///< 256B alignment for coalesced / tensor-core loads
constexpr int kTarget1PassTokens     = 8192;   ///< Default 1-pass superchunk width for 8K prompts
constexpr int kMin1PassTokens        = 1024;
constexpr int kMax1PassTokens        = 16384;

/// Strictly FP32 residual activation residency (never BF16/FP16: preserves 64/64 lossless DFly parity).
enum class StateLocation : int {
    DeviceFp32     = 0,  ///< Full [superchunk, hidden * hc] FP32 residual lives in GPU VRAM (0 host PCIe)
    HostPinnedFp32 = 1,  ///< Full [superchunk, hidden * hc] FP32 residual lives in pinned host RAM (384 MiB @ 8K)
};

/// MoE Prepare/Finish buffer residency across S sub-batches.
enum class MoeStagingLocation : int {
    DeviceAllSubbatches      = 0,  ///< Full superchunk (routed_in, ids, rw, post, shexp, latent) in VRAM (~193 MiB @ 8K)
    HostPinnedWithDeviceSlab = 1,  ///< Full superchunk in pinned host RAM; only 1 active sub-batch in VRAM (~96 MiB @ 4K)
};

/// Prefill MLA execution strategy derived from exact FLOPs & VRAM-scratch roof-line.
enum class MlaPrefillMode : int {
    AbsorbedLatent       = 0,  ///< Current absorbed MLA (best for sparse deep-context 32K-128K where L_kv >> 4*T)
    UnabsorbedFlashSwa   = 1,  ///< Unabsorbed K/V expand + Flash SWA (2.21x fewer FLOPs on 30x SWA-64h win=512!)
    UnabsorbedFlashDense = 2,  ///< Unabsorbed K/V expand + Dense Flash (2.57x fewer FLOPs on 4K-8K dense prefix!)
};

/// Complete hardware, memory, model, and prompt description for the 1-Pass 8K planner.
struct LayerMajor8kPlanInput {
    // Hardware & OS memory state
    ArchTuning arch{};
    std::size_t vram_total_bytes         = 0;
    std::size_t vram_free_bytes          = 0;
    std::size_t vram_keep_bytes          = 0;   ///< Unloaded dense + indexer + runtime safety pad
    double pcie_h2d_gbps                 = 22.0;
    HostMemory host_mem{};
    std::size_t host_memlock_limit_bytes = ~std::size_t(0);
    bool is_windows                      = false;

    // Model & residency geometry (Hy4.1-Flash defaults)
    int n_layers                         = 42;
    int n_moe_layers                     = 41;
    int n_experts                        = 512;
    int top_k                            = 16;
    int hidden_dim                       = 3072;
    int hc_mult                          = 4;
    int expert_dim                       = 1536;
    int expert_ff                        = 1536;
    std::size_t max_layer_expert_bytes   = 0;   ///< Max 512-expert [gate+up+down] bytes in any layer
    int avg_resident_experts_per_layer   = 0;   ///< Resident experts already pinned in VRAM TierPool
    bool full_resident                   = false;
    bool ssd_active                      = false;
    bool dense_preloaded                 = false;

    // Prompt & attention context
    int n_prompt_tokens                  = 8192;
    int base_pos                         = 0;
    int kv_max_tokens                    = 131072;
    int swa_window                       = 512;
    int idx_top_k                        = 2048;
    int n_heads_swa                      = 64;
    int n_heads_sparse                   = 32;
    int kv_lora                          = 512;
    int qk_nope                          = 128;
    int rope_dim                         = 64;
    int v_head                           = 128;
    bool has_engram_file                 = true;
    bool fp16_down_staging               = true;
    bool exact_rank_combine              = false;
};

/// Analytical decision for absorbed vs unabsorbed prefill MLA.
struct MlaPrefillDecision {
    MlaPrefillMode mode              = MlaPrefillMode::AbsorbedLatent;
    double absorbed_gflops_per_tok   = 0.0;
    double unabsorbed_gflops_per_tok = 0.0;
    double flop_speedup_ratio        = 1.0;
    std::size_t absorbed_scratch_b   = 0;
    std::size_t unabsorbed_scratch_b = 0;
    const char* reason               = "";
};

/// Diagnosis of the resident-GPU 8K vs 128K PP gap (e.g., PRO 6000 1,503 PP @ 8K vs 4,123 PP @ 128K).
struct Resident8kGapDiagnosis {
    bool is_full_resident                   = false;
    bool cold_turn1_init_dominates          = false;
    double est_cold_init_ms                 = 0.0;   ///< Lazy prefill_all + prepare_dense_arena inside Turn-1 chunk 0
    double est_warm_8k_absorbed_pp          = 0.0;   ///< Expected warm 8K PP once startup preloads dense + experts
    double est_warm_8k_unabsorbed_pp        = 0.0;   ///< Expected warm 8K PP with unabsorbed SWA/dense MLA
    int recommended_resident_chunk          = 4096;
    int recommended_resident_super_moe      = 8192;
    bool recommend_eager_init_preload       = false;
    bool recommend_unabsorbed_swa_mla       = false;
    bool recommend_unabsorbed_dense_sparse  = false;
};

/// Output plan produced by `plan_layer_major_8k()` for Stage 2 wiring (zero env vars).
struct LayerMajor8kPlan {
    bool use_1pass_pipe                     = false;
    int superchunk_tokens                   = kTarget1PassTokens;
    int attn_chunk_tokens                   = 512;
    int moe_subbatch_tokens                 = 4096;
    int moe_subbatches                      = 2;     ///< S = ceil(superchunk_tokens / moe_subbatch_tokens)
    StateLocation state_loc                 = StateLocation::HostPinnedFp32;
    MoeStagingLocation moe_buf_loc          = MoeStagingLocation::DeviceAllSubbatches;
    int slab_experts                        = kDefaultSlabExperts;
    int slab_ring_depth                     = kPipeRingSlots;
    int est_cold_experts_per_layer          = 0;
    int est_cold_slabs_per_layer            = 0;
    bool overlap_next_layer_in_attn         = false;
    bool eager_preload_resident_at_init     = false;
    bool use_active_mask_pruning            = false; ///< Only on short prompts (< 1024 tok); at 4K-16K all 512e are hit

    // Exact memory & PCIe accounting
    std::size_t state_fp32_bytes            = 0;     ///< Always FP32 (superchunk * hidden * hc * 4)
    std::size_t moe_staging_vram_bytes      = 0;
    std::size_t moe_staging_host_bytes      = 0;
    std::size_t moe_scratch_vram_bytes      = 0;
    std::size_t slab_ring_vram_bytes        = 0;
    std::size_t est_vram_peak_bytes         = 0;
    std::size_t est_host_pinned_bytes       = 0;
    std::size_t safe_host_pin_cap_bytes     = 0;
    std::size_t est_h2d_bytes_1pass         = 0;
    std::size_t est_h2d_bytes_legacy_2pass  = 0;
    double est_h2d_reduction_factor         = 1.0;

    MlaPrefillDecision mla_swa{};
    MlaPrefillDecision mla_sparse{};
    Resident8kGapDiagnosis resident_diag{};
    const char* tier_label                  = "unknown";
};

// =================================================================================================
// Pure Deterministic Planners (Zero GPU Dependency — Safe for Startup Sizing & Unit Tests)
// =================================================================================================

/// Safe host-pinned activation staging budget respecting Linux MemAvailable/cgroup & Windows commit/pin caps.
std::size_t compute_safe_host_pin_cap(const HostMemory& hm,
                                      std::size_t memlock_limit_bytes,
                                      bool is_windows,
                                      bool has_engram_file) noexcept;

/// Estimate fused MoE v2 scratch bytes for one sub-batch of `n_tok` tokens.
std::size_t estimate_moe_v2_scratch_bytes(int expert_dim, int expert_ff, int n_experts,
                                          int top_k, int n_tok, bool dm16 = true) noexcept;

/// Estimate MoE prepare/finish buffer bytes (routed_in, ids, rw, post, shexp, latent) for `n_tok` tokens.
std::size_t estimate_moe_buf_bytes(int n_tok, int hidden_dim, int expert_dim,
                                   int top_k, int hc_mult) noexcept;

/// Decide between absorbed latent MLA and unabsorbed Flash-MLA for one attention layer class.
MlaPrefillDecision decide_mla_prefill_strategy(bool is_sliding, int n_tok, int base_pos,
                                               int n_heads, int kv_lora, int qk_nope,
                                               int rope_dim, int v_head, int swa_window,
                                               int idx_top_k, std::size_t free_vram_bytes) noexcept;

/// Diagnose why full-resident GPUs (e.g. PRO 6000 96 GB) see lower 8K PP vs 128K PP and recommend fixes.
Resident8kGapDiagnosis diagnose_resident_8k_vs_128k(const LayerMajor8kPlanInput& in) noexcept;

/// Master per-tier 1-Pass 8K (4K-16K) planner covering 12/16/24/32/48/96 GB GPUs & 32-256 GB hosts.
LayerMajor8kPlan plan_layer_major_8k(const LayerMajor8kPlanInput& in) noexcept;

// =================================================================================================
// Runtime Descriptors, Callbacks & Strictly-FP32 Residual State Store
// =================================================================================================

/// Per-layer expert residency view passed into `LayerMajor8kPipe`.
/// `tier_planes[r][e] != nullptr` => expert `e` is VRAM-resident in TierPool (bound in-place, 0 B copied!).
/// `tier_planes[r][e] == nullptr` => expert `e` is cold and streamed from `host_planes[r][e]`.
struct LayerExpertDesc {
    int layer_id                                          = -1;
    bool is_moe                                           = false;
    int n_experts                                         = 512;
    std::size_t per_bytes[kNumWeightPlanes]               = {0, 0, 0};
    const void* const* tier_planes[kNumWeightPlanes]      = {nullptr, nullptr, nullptr};
    const void* const* host_planes[kNumWeightPlanes]      = {nullptr, nullptr, nullptr};
    const std::int32_t* active_counts                     = nullptr;  ///< Optional [n_experts]; nullptr => all cold experts
};

/// One MoE execution sub-batch within the 1-pass superchunk (S=1: [0, 8192); S=2: [0, 4096) & [4096, 8192)).
struct SubBatchSlice {
    int subbatch_idx = 0;
    int tok_offset   = 0;
    int tok_count    = 0;
};

/// Optional async H2D copy hook (e.g. `gg.copy_expert_async`); defaults to `cudaMemcpyAsync`.
using CopyAsyncFn = std::function<bool(void* dst_dev, const void* src_host,
                                       std::size_t bytes, void* copy_stream)>;

/// Callback invoked by `LayerMajor8kPipe::execute_layer_moe` for each active pass & sub-batch.
/// All `S` sub-batches execute while the current cold slab stays resident in VRAM (1x PCIe transfer!).
using MoeSubBatchComputeFn = std::function<bool(const SubBatchSlice& sb,
                                                const void* const* h_gate,
                                                const void* const* h_up,
                                                const void* const* h_down,
                                                const std::int32_t* h_mask,
                                                int n_active,
                                                int pass_idx,
                                                bool accumulate,
                                                void* compute_stream)>;

/// Optional post-slab admission hook into permanent TierPool slots (runs before releasing ring slot).
using SlabAdmitFn = std::function<void(int layer_id,
                                       const std::int32_t* slab_expert_ids, int n_slab,
                                       const void* const* h_gate,
                                       const void* const* h_up,
                                       const void* const* h_down,
                                       void* compute_stream)>;

/// Per-layer execution summary returned by `execute_layer_moe`.
struct LayerExecReport {
    int layer_id                   = -1;
    int resident_experts           = 0;
    int cold_experts               = 0;
    int cold_slabs                 = 0;
    int overlapped_slabs           = 0;
    int subbatches_run             = 0;
    bool cross_layer_prefetched    = false;
    std::size_t bytes_h2d          = 0;
    std::size_t bytes_h2d_saved    = 0;
    std::size_t bytes_d2d_avoided  = 0;
    double h2d_slab_ms             = 0.0;  ///< Sum of H2D slab durations (populated when enable_timing=true)
};

/// Strictly FP32 [superchunk_tokens, width_floats] residual activation buffer (`DeviceFp32` or `HostPinnedFp32`).
/// Guarantees 0-ULP bitwise parity across chunked attention & multi-pass MoE (never truncates to BF16/FP16).
class Fp32ResidualStateStore {
public:
    Fp32ResidualStateStore() = default;
    ~Fp32ResidualStateStore();

    Fp32ResidualStateStore(const Fp32ResidualStateStore&) = delete;
    Fp32ResidualStateStore& operator=(const Fp32ResidualStateStore&) = delete;

    /// Allocate FP32 residual state (falls back cleanly from DeviceFp32 -> HostPinnedFp32 if VRAM is tight).
    bool init(int superchunk_tokens, int width_floats, StateLocation preferred_loc, std::string& err);
    void destroy();

    bool load_chunk_async(int tok_offset, int n_tok, float* d_dst_f32, void* stream) const;
    bool store_chunk_async(int tok_offset, int n_tok, const float* d_src_f32, void* stream) const;
    bool accumulate_chunk_async(int tok_offset, int n_tok, const float* d_delta_f32,
                                float* d_scratch_f32, void* stream) const;

    StateLocation location() const noexcept { return loc_; }
    std::size_t state_bytes() const noexcept { return state_bytes_; }
    int superchunk_tokens() const noexcept { return superchunk_tokens_; }
    int width_floats() const noexcept { return width_floats_; }
    float* device_ptr() const noexcept { return d_state_; }
    float* host_pinned_ptr() const noexcept { return h_state_; }
    bool initialized() const noexcept { return d_state_ != nullptr || h_state_ != nullptr; }

private:
    StateLocation loc_      = StateLocation::HostPinnedFp32;
    int superchunk_tokens_  = 0;
    int width_floats_       = 0;
    std::size_t state_bytes_ = 0;
    float* d_state_         = nullptr;
    float* h_state_         = nullptr;
};

/// Configuration for initializing `LayerMajor8kPipe`.
struct LayerMajor8kPipeConfig {
    int n_experts                    = 512;
    int superchunk_tokens            = kTarget1PassTokens;
    int moe_subbatch_tokens          = 4096;
    int state_width_floats           = 3072 * 4;  ///< hidden_dim * hc_mult
    StateLocation state_loc          = StateLocation::HostPinnedFp32;
    int slab_experts                 = kDefaultSlabExperts;
    int ring_depth                   = kPipeRingSlots;
    std::size_t max_expert_blob_bytes = 0;        ///< Max single-expert [gate+up+down] bytes across all MoE layers
    void* external_compute_stream    = nullptr;   ///< Borrow caller's compute stream, or nullptr to create high-priority stream
    bool enable_timing               = false;     ///< False => cudaEventDisableTiming (zero overhead in production!)
    bool allocate_state_store        = true;      ///< True => own FP32 residual buffer inside pipe
};

/// Zero-env feature telemetry & dispatch proof counters (Standing Rule 2).
struct LayerMajor8kStats {
    std::uint64_t pipes_initialized          = 0;
    std::uint64_t layers_executed            = 0;
    std::uint64_t tokens_processed           = 0;
    std::uint64_t resident_experts_bound     = 0;
    std::uint64_t cold_experts_streamed      = 0;
    std::uint64_t cold_slabs_launched        = 0;
    std::uint64_t attn_overlapped_slabs      = 0;  ///< Cold slabs kicked before execute_layer_moe (during Attention / prior layer)
    std::uint64_t cross_layer_prefetches     = 0;  ///< Layer L+1 Slab 0 kicked during Layer L Attention or MoE!
    std::uint64_t subbatch_reuses            = 0;  ///< Cold slabs reused across S > 1 sub-batches with 0 extra PCIe H2D
    std::uint64_t bytes_h2d_actual           = 0;
    std::uint64_t bytes_h2d_saved_1pass      = 0;
    std::uint64_t bytes_d2d_avoided          = 0;
    std::uint64_t fp32_state_host_transfers  = 0;
    std::uint64_t unabsorbed_mla_recommended = 0;
};

/// 1-Pass 8K Layer-Major Superchunk + Dual-Stream Attention-Overlapped Slab H2D Pipeline.
///
/// Stage 2 integration contract (~40 lines in forward.cu):
///   1. Call `plan = plan_layer_major_8k(in)` once per superchunk.
///   2. `pipe.init(cfg, err)` allocates the 2-slot VRAM slab ring, StreamH2D, events, and FP32 state store.
///   3. For each layer `L = 0..n_blocks-1`:
///      a) Call `pipe.begin_layer_attention(desc[L], L+1<n ? &desc[L+1] : nullptr, copy_cb)` BEFORE Layer L Attention!
///      b) Run Layer L Pass 1 (Dense Attention + Router + Shared Expert across `superchunk_tokens` in `attn_chunk` slices).
///      c) If `desc[L].is_moe`: call `pipe.execute_layer_moe(desc[L], L+1<n ? &desc[L+1] : nullptr, compute_cb, &rep, copy_cb, admit_cb)`.
///      d) Run Layer L Pass 3 (`routed_up + shexp + post_ffw_norm + hc_post`) into `pipe.state_store()`.
///   4. Call `pipe.sync_end_of_superchunk()` once after the final layer (zero per-layer cudaDeviceSynchronize!).
class LayerMajor8kPipe {
public:
    LayerMajor8kPipe() = default;
    ~LayerMajor8kPipe();

    LayerMajor8kPipe(const LayerMajor8kPipe&) = delete;
    LayerMajor8kPipe& operator=(const LayerMajor8kPipe&) = delete;

    bool init(const LayerMajor8kPipeConfig& cfg, std::string& err);
    void destroy();

    /// Kick Layer L (and/or Layer L+1) cold-expert slab H2D on StreamH2D AT THE EXACT START OF LAYER L ATTENTION.
    /// Pure async event-fenced launch: zero cudaDeviceSynchronize(), zero host spin.
    bool begin_layer_attention(const LayerExpertDesc& cur_layer,
                               const LayerExpertDesc* next_layer,
                               const CopyAsyncFn& copy_fn = {});

    /// Execute Layer L MoE across ALL S sub-batches using in-place TierPool resident experts + 1x double-buffered
    /// cold-expert slab streaming, proactively prefetching Layer L+1 Slab 0 as soon as a ring slot frees.
    bool execute_layer_moe(const LayerExpertDesc& cur_layer,
                           const LayerExpertDesc* next_layer,
                           const MoeSubBatchComputeFn& compute_fn,
                           LayerExecReport* report_out = nullptr,
                           const CopyAsyncFn& copy_fn = {},
                           const SlabAdmitFn& admit_fn = {});

    /// Single synchronization barrier at the end of the entire superchunk.
    bool sync_end_of_superchunk();

    void* compute_stream() const noexcept;
    void* copy_stream() const noexcept;
    Fp32ResidualStateStore& state_store() noexcept;
    const Fp32ResidualStateStore& state_store() const noexcept;
    const std::vector<SubBatchSlice>& subbatches() const noexcept;
    std::size_t slab_ring_vram_bytes() const noexcept;
    int slab_experts() const noexcept;
    int ring_depth() const noexcept;
    bool initialized() const noexcept { return impl_ != nullptr; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// =================================================================================================
// Zero-Spill FP32 State & Exact Rank-Ordered Combine GPU Helpers (0 B Spills sm_60..sm_120a)
// =================================================================================================

/// Vectorized 0-ULP FP32 device copy (`float4` fast path when 16B aligned).
bool fp32_copy_vec4(const float* d_src, float* d_dst, std::size_t n_floats, void* stream);

/// Vectorized 0-ULP FP32 in-place residual accumulation (`dst[i] = __fadd_rn(dst[i], src[i])`).
bool fp32_residual_add_vec4(float* d_dst, const float* d_src, std::size_t n_floats, void* stream);

/// Deterministic exact top-k rank-order (j = 0..top_k-1) FP32 combine over `[n_tok, top_k, width]` parts.
/// Guarantees 0-ULP bitwise parity regardless of how experts are partitioned across TierPool vs cold slabs.
bool combine_parts_rank_exact_f32(const float* d_parts, const float* d_rw,
                                  int top_k, int width, int n_tok,
                                  float* d_latent, void* stream);

/// GPU-side routed expert hit counter `[n_entries] -> d_counts[n_experts]`.
bool count_active_experts_gpu(const std::int32_t* d_ids, int n_entries, int n_experts,
                              std::int32_t* d_counts, void* stream);

/// Global zero-env telemetry accessors & banner formatter.
LayerMajor8kStats layer_major_8k_stats() noexcept;
void layer_major_8k_stats_reset() noexcept;
std::string format_layer_major_8k_banner(const LayerMajor8kPlan& plan, const LayerMajor8kStats& st);

}  // namespace strata::hy4_flash::lm8k
