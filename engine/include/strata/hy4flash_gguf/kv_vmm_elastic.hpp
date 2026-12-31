// Cleanroom C7: Elastic VMM (cuMemCreate) 16K -> 131K KV Cache + TierPool Physical Chunk Loaning
// + Standalone 8 GB Budget Planner + Golden-36-Gated FP8 E4M3 MLA KV Helper for Hy4.1-Flash CUDA.
//
// Key properties:
//   1. Virtual-address-stable cuMemAddressReserve + cuMemCreate + cuMemMap (2 MiB granularity)
//      growing smoothly across 16K -> 32K -> 64K -> 131K with ZERO base-pointer invalidation
//      (100% CUDA Graph capture & replay safe without recapture!).
//   2. Physical handle loaning: unmapped physical 2 MiB chunks beyond active context can be loaned
//      directly to TierPool hot MoE experts at short/medium context (<= 16K-32K) and reclaimed
//      seamlessly when context grows, reclaiming +1.1 GiB+ VRAM on <= 16 GB Blackwell GPUs.
//   3. Automatic graceful cudaMalloc fallback when CUDA VMM is unavailable (e.g. non-VMM WDDM
//      drivers), queried via cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED).
//   4. Standalone 8 GB (RTX 5060 Ti 8 GB) startup VRAM budget planner proving boot headroom with
//      Elastic 16K KV + IQ4_NL DFly + host-pinned token_embd.
//   5. Golden-36-gated FP8 E4M3 MLA KV append & warp-cooperative attention (`mla_fp8_kv_v2`) with
//      explicit KLD / cosine quality gate evaluator before recommending default-ON vs opt-in.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::hy4_flash::vmm_kv {

/// Standard Hy4.1-Flash elastic KV staircase checkpoints.
constexpr int kElasticStep16K  = 16384;
constexpr int kElasticStep32K  = 32768;
constexpr int kElasticStep64K  = 65536;
constexpr int kElasticStep131K = 131200;

/// KV row format IDs aligned with `strata::hy4_flash::KvFormat`.
constexpr int kFmtF32   = 0;
constexpr int kFmtF16   = 1;
constexpr int kFmtQ8    = 2;
constexpr int kFmtQ5    = 3;
constexpr int kFmtQ4    = 4;
constexpr int kFmtNvfp4 = 5;
constexpr int kFmtFp8   = 6;

/// Device VMM capability probe result.
struct VmmCaps {
    bool driver_api_ok = false;
    bool vmm_supported = false;
    int device_id = 0;
    std::size_t min_granularity = 0;
    std::size_t rec_granularity = 0;
};

/// Configuration for `ElasticVmmKvArena`.
struct ElasticVmmConfig {
    int n_sparse_blocks = 12;          ///< Hy4.1-Flash has 12 sparse full-history MLA blocks (30 are 512-tok SWA rings)
    int kv_lora = 512;                 ///< Compressed latent width
    int n_rot = 64;                    ///< Rotary key width
    int max_tokens = kElasticStep131K; ///< Reserved virtual address capacity (base pointers fixed for this full extent!)
    int initial_tokens = kElasticStep16K; ///< Physically mapped tokens at startup
    int format = kFmtF16;              ///< kFmtF16, kFmtQ8, kFmtFp8, or kFmtF32
    bool include_indexer_pool = true;  ///< Also reserve/grow Lightning Indexer pooled keys (kpool=4, key_dim=128)
    int idx_kpool = 4;
    int idx_key_dim = 128;
    bool force_fallback = false;       ///< Testing/diagnostic knob: force cudaMalloc fallback path
};

/// Opaque physical chunk handle loaned to TierPool when KV is below max_tokens.
struct LoanedVmmChunk {
    std::uint64_t handle = 0;          ///< CUmemGenericAllocationHandle stored as uint64_t (zero cuda.h header dep!)
    std::size_t bytes = 0;
    bool mapped_in_peer = false;
    void* peer_va = nullptr;
};

/// Standalone startup VRAM budget analysis (e.g., RTX 5060 Ti 8 GB, RTX 5070 12 GB, RTX 5080 16 GB).
struct ElasticBudgetPlan {
    std::size_t vram_total_bytes = 0;
    std::size_t dense_arena_bytes = 0;
    std::size_t dfly_bytes = 0;
    std::size_t swa_rings_bytes = 0;
    std::size_t upfront_131k_kv_bytes = 0;
    std::size_t elastic_initial_kv_bytes = 0;
    std::size_t reclaimed_kv_bytes = 0;
    std::size_t scratch_and_reserve_bytes = 0;
    std::size_t startup_fixed_bytes = 0;
    std::size_t hot_expert_pool_bytes = 0;
    int hot_iq2_xxs_experts = 0;
    int hot_q3_k_s_experts = 0;
    bool fits_standalone = false;
    bool recommend_host_embd = false;
    bool recommend_q8_lm_head = false;
};

/// Arguments for Golden-36-gated `mla_fp8_kv_v2` attention over VMM-backed FP8 E4M3 MLA rows.
struct MlaFp8KvV2Args {
    const float* q_absorbed = nullptr;   ///< [n_head, n_tok, 512] FP32
    const float* q_pe = nullptr;         ///< [n_tok, n_head, 64] FP32
    const void* fp8_codes = nullptr;     ///< [cap, 576] uint8 E4M3FN (512 latent + 64 rope)
    const float* fp8_scales = nullptr;   ///< [cap] float power-of-2 row scales (2^-14 floor)
    const float* sinks = nullptr;        ///< optional [n_head] per-head attention sinks
    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;
    int n_tok = 1;
    int n_kv = 0;
    const std::int32_t* d_n_kv = nullptr;
    const std::int32_t* q_pos = nullptr;
    const std::int32_t* sel_slots = nullptr; ///< optional [n_tok, n_sel] sparse indices (<0 skipped)
    int n_sel = 0;
    float kq_scale = 1.0f;
    float* latent_out = nullptr;         ///< [n_head, n_tok, 512] FP32 output
};

/// Golden-36 quality gate result comparing FP8 E4M3 MLA KV against FP32/FP16 reference.
struct Fp8KvQualityReport {
    double min_cosine = 1.0;
    double mean_cosine = 1.0;
    double max_abs_err = 0.0;
    double rms_rel_err = 0.0;
    double mean_kld_nats = 0.0;
    double max_kld_nats = 0.0;
    bool passes_default_on_gate = false; ///< Requires max_kld < 0.005 nats AND min_cosine >= 0.999
};

/// Zero-env feature telemetry & dispatch proof counters for C7.
struct ElasticVmmStats {
    std::uint64_t arenas_vmm_active = 0;
    std::uint64_t arenas_fallback = 0;
    std::uint64_t vmm_grows = 0;
    std::uint64_t vmm_shrinks = 0;
    std::uint64_t vmm_chunks_created = 0;
    std::uint64_t vmm_chunks_loaned = 0;
    std::uint64_t vmm_chunks_reclaimed = 0;
    std::uint64_t fp8_append_calls = 0;
    std::uint64_t fp8_attend_calls = 0;
    std::uint64_t reclaimed_vram_bytes = 0;
};

/// Probe CUDA VMM capability on `device` (-1 = current device).
VmmCaps probe_vmm_caps(int device = -1);

/// Row byte helpers matching `kv_cache.hpp`.
std::size_t lat_row_bytes(int kv_lora, int format, int n_rot = 64) noexcept;
std::size_t pe_row_bytes(int n_rot, int format) noexcept;

/// Compute exact next staircase tier in `{16384, 32768, 65536, 131200}` covering `needed_tokens`.
int staircase_target_tokens(int needed_tokens, int max_tokens) noexcept;

/// Compute standalone GPU startup VRAM budget with Elastic 16K VMM + reclaimed fixed buffers.
ElasticBudgetPlan plan_elastic_kv_budget(std::size_t vram_total_bytes, int format = kFmtF16,
                                         int max_tokens = kElasticStep131K,
                                         int initial_tokens = kElasticStep16K,
                                         bool dfly_iq4_nl = true,
                                         bool include_indexer_pool = true) noexcept;

/// Virtual-address-stable Elastic VMM KV + Indexer Arena with TierPool physical chunk loaning.
/// Base device pointers (`kv_cmpr(b)`, `k_pe(b)`, `idx_pooled(b)`) NEVER change across
/// `ensure_mapped(16K -> 32K -> 64K -> 131K)` or `shrink()`, guaranteeing 100% CUDA Graph safety!
class ElasticVmmKvArena {
public:
    ElasticVmmKvArena() = default;
    ~ElasticVmmKvArena();

    ElasticVmmKvArena(const ElasticVmmKvArena&) = delete;
    ElasticVmmKvArena& operator=(const ElasticVmmKvArena&) = delete;

    /// Reserve full `cfg.max_tokens` virtual addresses and physically map `cfg.initial_tokens`.
    /// Falls back transparently to `cudaMalloc` if VMM is unavailable or `cfg.force_fallback == true`.
    bool init(const ElasticVmmConfig& cfg, std::string& err, int device = -1);

    /// Release all physical handles and virtual address reservations.
    void release();

    /// Grow physical backing up to at least `needed_tokens` (using staircase tiers when `use_staircase == true`).
    /// Reclaims loaned TierPool chunks first if needed; zero base-pointer invalidation!
    bool ensure_mapped(int needed_tokens, std::string& err, bool use_staircase = true);

    /// Unmap physical backing beyond `keep_tokens` (returns freed physical chunks to the loanable pool
    /// when `retain_for_loan == true`, or releases them back to CUDA immediately).
    bool shrink(int keep_tokens, bool retain_for_loan = false);

    /// Loan up to `max_bytes` of unmapped physical VMM chunks (granularity-aligned) for TierPool hot experts.
    /// Allocates physical handles on demand (up to remaining unmapped KV reservation) and returns them to caller.
    std::size_t loan_physical_chunks(std::size_t max_bytes, std::vector<LoanedVmmChunk>& out_chunks, std::string& err);

    /// Return previously loaned chunks back into the arena's instant-reclaim free pool (zero cuMemCreate on grow!).
    void return_loaned_chunks(std::vector<LoanedVmmChunk>& chunks);

    /// Optional helper: map a loaned chunk into a caller's TierPool VA range and unmap cleanly on reclaim.
    bool map_chunk_into_va(LoanedVmmChunk& chunk, void* dst_va, std::string& err) const;
    bool unmap_chunk_from_va(LoanedVmmChunk& chunk) const;

    bool initialized() const noexcept { return impl_ != nullptr; }
    bool is_vmm_active() const noexcept;
    int mapped_tokens() const noexcept;
    int max_tokens() const noexcept;
    int n_sparse_blocks() const noexcept;
    int format() const noexcept;
    std::size_t granularity() const noexcept;
    std::size_t reserved_virtual_bytes() const noexcept;
    std::size_t mapped_physical_bytes() const noexcept;
    std::size_t reclaimed_vs_upfront_bytes() const noexcept;

    /// Stable device base pointers (guaranteed invariant across every grow/shrink!).
    void* kv_cmpr(int sparse_block) const noexcept;
    void* k_pe(int sparse_block) const noexcept;
    float* idx_pooled(int sparse_block) const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Append `n_tok` rows (`kv_cmpr_in[n_tok, kv_lora]`, `k_pe_in[n_tok, n_rot]`) into VMM-backed FP8 E4M3 KV buffers.
/// Supports static `h_at` OR device-side `d_at` (100% CUDA Graph capturable!).
bool fp8_kv_append_v2(void* fp8_codes_dst, float* fp8_scales_dst,
                      const float* kv_cmpr_in, const float* k_pe_in,
                      int kv_lora, int n_rot, int n_tok,
                      const std::int32_t* d_at, int h_at, void* stream);

/// Warp-cooperative FP8 E4M3 MLA attention over VMM-backed `[576]` E4M3FN + float scale rows.
/// Uses hardware `cvt.rn.f16x2.e4m3x2` on `sm_89+` and 512 B SMEM LUT on `sm_80..86` (`0 B` spills).
bool mla_fp8_kv_attend_v2(const MlaFp8KvV2Args& args, void* stream);

/// Host quality gate evaluator comparing FP8 MLA KV outputs/logits against exact FP32/FP16 reference.
Fp8KvQualityReport evaluate_fp8_kv_quality_gate(const float* ref_out, const float* fp8_out,
                                                int n_rows, int dim,
                                                const float* ref_logits = nullptr,
                                                const float* fp8_logits = nullptr,
                                                int n_logit_rows = 0, int vocab = 0) noexcept;

/// Telemetry accessors.
ElasticVmmStats stats() noexcept;
void reset_stats() noexcept;

}  // namespace strata::hy4_flash::vmm_kv
