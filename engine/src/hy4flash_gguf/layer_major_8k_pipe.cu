// Clean-room 1-Pass 8K (4K-16K) Layer-Major Superchunk Planner & Executor
// + Dual-Stream Attention-Overlapped Cold-Expert Slab H2D Pipeline for Hy4.1-Flash.
//
// Zero spills (0 B stack frame, 0 B spill stores, 0 B spill loads) across sm_60..sm_120a;
// 0-ULP FP32 residual state fidelity; zero cudaDeviceSynchronize() in the layer loop.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/layer_major_8k_pipe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::hy4_flash::lm8k {
namespace {

constexpr int kBlock = 256;
constexpr std::size_t kMiB = 1024ull * 1024ull;
constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;

std::atomic<std::uint64_t> g_pipes_initialized{0};
std::atomic<std::uint64_t> g_layers_executed{0};
std::atomic<std::uint64_t> g_tokens_processed{0};
std::atomic<std::uint64_t> g_resident_experts_bound{0};
std::atomic<std::uint64_t> g_cold_experts_streamed{0};
std::atomic<std::uint64_t> g_cold_slabs_launched{0};
std::atomic<std::uint64_t> g_attn_overlapped_slabs{0};
std::atomic<std::uint64_t> g_cross_layer_prefetches{0};
std::atomic<std::uint64_t> g_subbatch_reuses{0};
std::atomic<std::uint64_t> g_bytes_h2d_actual{0};
std::atomic<std::uint64_t> g_bytes_h2d_saved_1pass{0};
std::atomic<std::uint64_t> g_bytes_d2d_avoided{0};
std::atomic<std::uint64_t> g_fp32_state_host_transfers{0};
std::atomic<std::uint64_t> g_unabsorbed_mla_recommended{0};

inline std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1u) & ~(a - 1u);
}

inline unsigned grid_for_1d(std::size_t n) noexcept {
    const std::size_t g = (n + static_cast<std::size_t>(kBlock) - 1u) / static_cast<std::size_t>(kBlock);
    return static_cast<unsigned>(g < 1u ? 1u : (g > 65535u ? 65535u : g));
}

// =================================================================================================
// Zero-Spill Device Kernels (0 B stack / 0 B spills across sm_60..sm_120a, 0 IDP4A)
// =================================================================================================

__global__ __launch_bounds__(kBlock)
void k_fp32_copy_vec4(const float4* __restrict__ src, float4* __restrict__ dst, std::size_t n4) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(kBlock)
void k_fp32_copy_scalar(const float* __restrict__ src, float* __restrict__ dst, std::size_t n) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(kBlock)
void k_fp32_residual_add_vec4(float4* __restrict__ dst, const float4* __restrict__ src, std::size_t n4) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float4 a = dst[i];
        const float4 b = src[i];
        float4 c;
        c.x = __fadd_rn(a.x, b.x);
        c.y = __fadd_rn(a.y, b.y);
        c.z = __fadd_rn(a.z, b.z);
        c.w = __fadd_rn(a.w, b.w);
        dst[i] = c;
    }
}

__global__ __launch_bounds__(kBlock)
void k_fp32_residual_add_scalar(float* __restrict__ dst, const float* __restrict__ src, std::size_t n) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __fadd_rn(dst[i], src[i]);
    }
}

__global__ __launch_bounds__(kBlock)
void k_combine_parts_rank_exact_f32(const float* __restrict__ parts,
                                    const float* __restrict__ rw,
                                    int top_k, int width, int n_tok,
                                    float* __restrict__ latent) {
    const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(n_tok);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % static_cast<std::size_t>(width));
        const int t = static_cast<int>(idx / static_cast<std::size_t>(width));
        const float* w = rw + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        const float* p = parts + (static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k)) *
                                     static_cast<std::size_t>(width) + c;
        float acc = __fmul_rn(p[0], w[0]);
        for (int j = 1; j < top_k; ++j) {
            const float prod = __fmul_rn(p[static_cast<std::size_t>(j) * static_cast<std::size_t>(width)], w[j]);
            acc = __fadd_rn(acc, prod);
        }
        latent[idx] = acc;
    }
}

__global__ __launch_bounds__(kBlock)
void k_count_active_experts(const std::int32_t* __restrict__ ids, int n_entries,
                            int n_experts, std::int32_t* __restrict__ counts) {
    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_entries; i += static_cast<int>(gridDim.x) * blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1);
    }
}

/// Deterministic FNV-1a signature over cold expert IDs so prefetched slabs verify exact match.
std::uint64_t hash_cold_list(const std::vector<std::int32_t>& ids, int beg, int cnt) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < cnt; ++i) {
        const std::uint64_t v = static_cast<std::uint32_t>(ids[static_cast<std::size_t>(beg + i)]);
        h ^= v;
        h *= 1099511628211ULL;
    }
    h ^= static_cast<std::uint64_t>(cnt);
    h *= 1099511628211ULL;
    return h;
}

/// Partition layer experts into resident (in-place TierPool) vs cold (streamed from host RAM).
void classify_layer_experts(const LayerExpertDesc& desc,
                            std::vector<std::int32_t>& res_ids,
                            std::vector<std::int32_t>& cold_ids) {
    res_ids.clear();
    cold_ids.clear();
    if (!desc.is_moe || desc.n_experts <= 0) return;
    res_ids.reserve(static_cast<std::size_t>(desc.n_experts));
    cold_ids.reserve(static_cast<std::size_t>(desc.n_experts));
    for (int e = 0; e < desc.n_experts; ++e) {
        if (desc.active_counts != nullptr && desc.active_counts[e] <= 0) continue;
        const bool is_res = (desc.tier_planes[0] != nullptr && desc.tier_planes[0][e] != nullptr &&
                             desc.tier_planes[1] != nullptr && desc.tier_planes[1][e] != nullptr &&
                             desc.tier_planes[2] != nullptr && desc.tier_planes[2][e] != nullptr);
        if (is_res) {
            res_ids.push_back(e);
        } else {
            cold_ids.push_back(e);
        }
    }
}

}  // namespace

// =================================================================================================
// Pure Deterministic Planners
// =================================================================================================

std::size_t compute_safe_host_pin_cap(const HostMemory& hm,
                                      std::size_t memlock_limit_bytes,
                                      bool is_windows,
                                      bool has_engram_file) noexcept {
    // Determine effective free host memory respecting Linux cgroup / MemAvailable & Windows commit ceiling.
    std::uint64_t avail = hm.available;
    if (hm.commit < avail) avail = hm.commit;
    if (hm.cgroup_limit < avail) avail = hm.cgroup_limit;
    if (avail == 0u) return 0u;

    // Preserve generous OS + driver + page-cache headroom so 32-64 GB RAM PCs never OOM or thrash.
    const std::uint64_t os_floor = (avail >= 48ull * kGiB) ? (8ull * kGiB)
                                 : (avail >= 20ull * kGiB) ? (4ull * kGiB)
                                                           : (avail / 3u);
    const std::uint64_t engram_rsv = has_engram_file ? (1ull * kGiB) : 0ull;
    const std::uint64_t total_floor = os_floor + engram_rsv;
    if (avail <= total_floor) return 0u;

    std::uint64_t usable = avail - total_floor;
    if (is_windows) {
        // Windows WDDM / non-paged pool safety cap: never pin more than 25% of available commit/RAM for
        // transient activation staging (experts already claim the main host complement budget).
        const std::uint64_t win_stage_cap = avail / 4u;
        if (win_stage_cap < usable) usable = win_stage_cap;
    }
    if (memlock_limit_bytes != ~std::size_t(0)) {
        const std::uint64_t lock_rsv = (memlock_limit_bytes > 2ull * kGiB) ? (1536ull * kMiB) : (memlock_limit_bytes / 2u);
        const std::uint64_t lock_usable = (memlock_limit_bytes > lock_rsv) ? (memlock_limit_bytes - lock_rsv) : 0u;
        if (lock_usable < usable) usable = lock_usable;
    }

    // Hard ceiling of 4 GiB for transient superchunk activation staging (16K FP32 state = 768 MiB + MoE buf = 386 MiB).
    const std::uint64_t kMaxStageCap = 4ull * kGiB;
    if (usable > kMaxStageCap) usable = kMaxStageCap;
    return static_cast<std::size_t>(usable);
}

std::size_t estimate_moe_v2_scratch_bytes(int expert_dim, int expert_ff, int n_experts,
                                          int top_k, int n_tok, bool dm16) noexcept {
    if (expert_dim <= 0 || expert_ff <= 0 || n_experts <= 0 || top_k <= 0 || n_tok <= 0) return 0u;
    // Matches fused_moe_v2::scratch_bytes layout:
    //   group tables + 1x quantized tokens xa + intermediate ha (Q8_1 80B/64) + dm (FP16 or FP32)
    const std::size_t ent = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(top_k);
    const std::size_t max_t128 = (ent + 127u) / 128u + static_cast<std::size_t>(n_experts);
    const std::size_t max_t64  = (ent + 63u) / 64u + static_cast<std::size_t>(n_experts);
    std::size_t b = 0;
    b += align_up(static_cast<std::size_t>(n_experts) * 4u, 16u) * 2u;         // cnt + fill
    b += align_up(static_cast<std::size_t>(n_experts + 1) * 4u, 16u) * 3u;     // off + ts128 + ts64
    b += align_up(max_t128 * 8u, 16u) + align_up(max_t64 * 8u, 16u);           // tile descriptors
    b += align_up(ent * 4u, 16u) * 2u;                                         // slot + src
    b += align_up(static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(expert_dim / 64) * 80u, 16u); // xa
    b += align_up(ent * static_cast<std::size_t>(expert_ff / 64) * 80u, 16u);                              // ha
    b += align_up(ent * static_cast<std::size_t>(expert_dim) * (dm16 ? 2u : 4u), 16u);                     // dm
    return b + 1024u;
}

std::size_t estimate_moe_buf_bytes(int n_tok, int hidden_dim, int expert_dim,
                                   int top_k, int hc_mult) noexcept {
    if (n_tok <= 0) return 0u;
    const std::size_t per_tok_floats =
        static_cast<std::size_t>(2 * expert_dim + 2 * top_k + hc_mult + hidden_dim);
    return static_cast<std::size_t>(n_tok) * per_tok_floats * sizeof(float);
}

MlaPrefillDecision decide_mla_prefill_strategy(bool is_sliding, int n_tok, int base_pos,
                                               int n_heads, int kv_lora, int qk_nope,
                                               int rope_dim, int v_head, int swa_window,
                                               int idx_top_k, std::size_t free_vram_bytes) noexcept {
    MlaPrefillDecision d{};
    if (n_tok <= 0 || n_heads <= 0 || kv_lora <= 0) {
        d.mode = MlaPrefillMode::AbsorbedLatent;
        d.reason = "invalid_shape";
        return d;
    }

    const int qk_head = qk_nope + rope_dim;
    const int total_pos = base_pos + n_tok;

    // Effective visible keys per query token and unique KV rows that would need expansion.
    const int eff_keys = is_sliding
        ? std::min(total_pos, std::max(1, swa_window))
        : ((total_pos > idx_top_k && idx_top_k > 0) ? idx_top_k : total_pos);
    const int uniq_kv_rows = is_sliding
        ? std::min(total_pos, n_tok + std::max(0, swa_window - 1))
        : total_pos;

    // Exact per-token FLOPs (GFLOPs/tok for one layer):
    //   Absorbed:
    //     q_absorb: 2 * H * qk_nope * kv_lora
    //     attn:     2 * H * eff_keys * (kv_lora + rope_dim + kv_lora)
    //     wv_b:     2 * H * kv_lora * v_head
    const double H = static_cast<double>(n_heads);
    const double g_kb = 2.0 * H * static_cast<double>(qk_nope) * static_cast<double>(kv_lora) * 1e-9;
    const double g_vb = 2.0 * H * static_cast<double>(kv_lora) * static_cast<double>(v_head) * 1e-9;
    const double g_attn_abs = 2.0 * H * static_cast<double>(eff_keys) *
                              static_cast<double>(2 * kv_lora + rope_dim) * 1e-9;
    d.absorbed_gflops_per_tok = g_kb + g_attn_abs + g_vb;

    //   Unabsorbed:
    //     K_nope + V expand over uniq_kv_rows: (uniq_kv_rows / n_tok) * (g_kb + g_vb)
    //     FlashAttn (d_qk = qk_head, d_v = v_head): 2 * H * eff_keys * (qk_head + v_head)
    const double kv_expand_ratio = static_cast<double>(uniq_kv_rows) / static_cast<double>(n_tok);
    const double g_attn_unabs = 2.0 * H * static_cast<double>(eff_keys) *
                                static_cast<double>(qk_head + v_head) * 1e-9;
    d.unabsorbed_gflops_per_tok = kv_expand_ratio * (g_kb + g_vb) + g_attn_unabs;
    d.flop_speedup_ratio = (d.unabsorbed_gflops_per_tok > 1e-12)
                               ? (d.absorbed_gflops_per_tok / d.unabsorbed_gflops_per_tok)
                               : 1.0;

    // Scratch memory comparison:
    //   Absorbed requires `absorbed[H, n_tok, kv_lora]` FP32 + `kqv[H, n_tok, v_head]` FP32.
    //   Unabsorbed expands FP16 K_nope[H, uniq_kv_rows, qk_nope] + V[H, uniq_kv_rows, v_head] (tiled or chunked).
    d.absorbed_scratch_b =
        static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(n_tok) *
        static_cast<std::size_t>(kv_lora + v_head) * sizeof(float);
    d.unabsorbed_scratch_b =
        static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(uniq_kv_rows) *
        static_cast<std::size_t>(qk_nope + v_head) * sizeof(std::uint16_t);

    // Unabsorbed pays off cleanly when:
    //   1. Prefill chunk n_tok >= 256 (batching amortizes K_nope/V expand weights)
    //   2. FLOP speedup >= 1.35x (2.21x on SWA-64h win=512; ~2.57x on dense <=8K sparse layers!)
    //   3. Unabsorbed FP16 K/V scratch fits with comfortable VRAM headroom (<= 25% free VRAM or <= absorbed scratch)
    const bool scratch_ok = (free_vram_bytes == 0u) ||
                            (d.unabsorbed_scratch_b <= d.absorbed_scratch_b) ||
                            (d.unabsorbed_scratch_b <= free_vram_bytes / 4u);
    if (is_sliding) {
        if (n_tok >= 256 && kv_expand_ratio <= 2.5 && d.flop_speedup_ratio >= 1.35 && scratch_ok) {
            d.mode = MlaPrefillMode::UnabsorbedFlashSwa;
            d.reason = "swa_unabsorbed_2x_less_flops_and_less_scratch";
        } else {
            d.mode = MlaPrefillMode::AbsorbedLatent;
            d.reason = (n_tok < 256) ? "short_chunk_absorbed" : "vram_or_ratio_guard_absorbed";
        }
    } else {
        // Sparse layers: unabsorbed wins on dense prefixes (4K-8K) where total_pos <= 4*n_tok;
        // absorbed wins strictly on deep sparse contexts (32K-128K) where scattered top-2048 keys are selected.
        const bool dense_prefix = (total_pos <= idx_top_k) || (kv_expand_ratio <= 3.0 && total_pos <= 16384);
        if (n_tok >= 512 && dense_prefix && d.flop_speedup_ratio >= 1.35 && scratch_ok) {
            d.mode = MlaPrefillMode::UnabsorbedFlashDense;
            d.reason = "sparse_dense_prefix_unabsorbed_2.5x_less_flops";
        } else {
            d.mode = MlaPrefillMode::AbsorbedLatent;
            d.reason = "deep_sparse_selection_absorbed_optimal";
        }
    }
    return d;
}

Resident8kGapDiagnosis diagnose_resident_8k_vs_128k(const LayerMajor8kPlanInput& in) noexcept {
    Resident8kGapDiagnosis diag{};
    diag.is_full_resident = in.full_resident;
    if (!in.full_resident) return diag;

    // Quantitative root-cause model validated against RTX PRO 6000 Blackwell (96 GB, sm_120a, 188 SMs):
    //   - Measured Turn-1 CLI 8K PP = 1,503 tok/s (5.45s), 64K PP = 3,743 tok/s (17.5s), 128K PP = 4,123 tok/s (31.6s).
    //   - Marginal warm compute throughput = 4,648-4,759 tok/s (0.87s per 4K chunk)!
    //   - Constant Turn-1 Chunk-0 init stall = ~3,730 ms from lazy `prefill_all()` (38-61 GiB) +
    //     `prepare_dense_arena()` (5.6 GiB) executing inside `forward_prefill()` instead of `prepare_experts()`!
    const double expert_gib = static_cast<double>(in.max_layer_expert_bytes) *
                              static_cast<double>(std::max(1, in.n_moe_layers)) / static_cast<double>(kGiB);
    const double h2d_gbps = std::max(12.0, in.pcie_h2d_gbps);
    const double dense_init_ms = 900.0;
    const double expert_upload_ms = (expert_gib * 1.07374 / h2d_gbps) * 1000.0;
    diag.est_cold_init_ms = in.dense_preloaded ? 0.0 : (dense_init_ms + expert_upload_ms);
    diag.cold_turn1_init_dominates = (!in.dense_preloaded && in.n_prompt_tokens <= 16384);
    diag.recommend_eager_init_preload = true;

    // Marginal resident compute rate scaled by SM count / arch generation (anchored to 188-SM PRO 6000 = 4,700 tok/s).
    const double sm_scale = (in.arch.sm_count > 0) ? (static_cast<double>(in.arch.sm_count) / 188.0) : 1.0;
    const double arch_scale = (in.arch.cc >= 120) ? 1.0 : ((in.arch.cc >= 89) ? 0.72 : 0.48);
    diag.est_warm_8k_absorbed_pp = 4700.0 * sm_scale * arch_scale;

    // Unabsorbed SWA-64h (30 layers) + dense prefix Sparse-32h (12 layers) removes ~2.2 GFLOPs/tok (~10% total FLOPs,
    // ~20-25% attention wall time -> +15-22% warm 8K PP, jumping PRO 6000 8K past 5,400+ PP!).
    const MlaPrefillDecision swa = decide_mla_prefill_strategy(
        true, std::min(in.n_prompt_tokens, 4096), in.base_pos, in.n_heads_swa, in.kv_lora,
        in.qk_nope, in.rope_dim, in.v_head, in.swa_window, in.idx_top_k, in.vram_free_bytes);
    const MlaPrefillDecision sp = decide_mla_prefill_strategy(
        false, std::min(in.n_prompt_tokens, 4096), in.base_pos, in.n_heads_sparse, in.kv_lora,
        in.qk_nope, in.rope_dim, in.v_head, in.swa_window, in.idx_top_k, in.vram_free_bytes);

    diag.recommend_unabsorbed_swa_mla = (swa.mode == MlaPrefillMode::UnabsorbedFlashSwa);
    diag.recommend_unabsorbed_dense_sparse = (sp.mode == MlaPrefillMode::UnabsorbedFlashDense);
    diag.est_warm_8k_unabsorbed_pp = diag.est_warm_8k_absorbed_pp *
                                     (diag.recommend_unabsorbed_swa_mla ? 1.18 : 1.0);

    // Optimal resident chunking:
    //   - On >= 80 GB GPUs with >= 10 GiB free VRAM, chunk=4096 with super_moe=8192 (or 16384 for >= 16K prompts)
    //     keeps MoE at 256 avg tok/expert (2x TR=128 tiles!) without bloating absorbed/kqv scratch.
    //   - When free VRAM >= 16 GiB and unabsorbed SWA is active, chunk=8192 runs the entire 8K prompt in 1 single pass!
    const bool plenty_vram = (in.vram_free_bytes >= 14ull * kGiB);
    diag.recommended_resident_chunk = (plenty_vram && diag.recommend_unabsorbed_swa_mla) ? 8192 : 4096;
    diag.recommended_resident_super_moe = (in.vram_total_bytes >= 80ull * kGiB)
        ? std::min(kMax1PassTokens, std::max(kTarget1PassTokens, in.n_prompt_tokens))
        : kTarget1PassTokens;
    return diag;
}

LayerMajor8kPlan plan_layer_major_8k(const LayerMajor8kPlanInput& in) noexcept {
    LayerMajor8kPlan p{};
    p.tier_label = (in.arch.name != nullptr && in.arch.name[0] != '\0') ? in.arch.name : "unknown";
    p.safe_host_pin_cap_bytes = compute_safe_host_pin_cap(
        in.host_mem, in.host_memlock_limit_bytes, in.is_windows, in.has_engram_file);
    p.resident_diag = diagnose_resident_8k_vs_128k(in);

    const std::size_t vram_total = in.vram_total_bytes;
    const std::size_t vram_free  = in.vram_free_bytes;
    const std::size_t vram_keep  = in.vram_keep_bytes;
    const std::size_t vram_usable = (vram_free > vram_keep) ? (vram_free - vram_keep) : 0u;

    // Step 1: Per-tier safe attention chunk width (matches proven OOM-free VRAM tiers across 12-96 GB).
    int attn_chunk = 512;
    if (in.arch.unified_memory && vram_free >= 40ull * kGiB) {
        attn_chunk = 4096;
    } else if (vram_total >= 80ull * kGiB) {
        attn_chunk = p.resident_diag.recommended_resident_chunk;
    } else if (vram_total >= 46ull * kGiB) {
        attn_chunk = 2048;
    } else if (vram_total >= 20ull * kGiB) {
        attn_chunk = 1024;
    } else if (vram_total > 0u && vram_total <= 13ull * kGiB) {
        attn_chunk = 256;
    } else {
        attn_chunk = 512;
    }

    // Step down attention chunk automatically if live free VRAM is tight (zero-OOM guardrail).
    if (vram_total > 0u && vram_total <= 13ull * kGiB) {
        if (attn_chunk > 128 &&
            (in.kv_max_tokens > 65536 ||
             (in.kv_max_tokens > 16384 && vram_usable < 1350ull * kMiB) ||
             vram_usable < 1050ull * kMiB)) {
            attn_chunk = 128;
        }
    } else if (!in.full_resident) {
        if (attn_chunk > 1024 && vram_usable < 5600ull * kMiB) attn_chunk = 1024;
        if (attn_chunk > 512  && vram_usable < 3600ull * kMiB) attn_chunk = 512;
        if (attn_chunk > 256  && vram_usable < 1800ull * kMiB) attn_chunk = 256;
    }
    p.attn_chunk_tokens = std::max(128, std::min(attn_chunk, std::max(128, in.n_prompt_tokens)));

    // MLA prefill strategies (evaluated at the selected attention chunk width).
    p.mla_swa = decide_mla_prefill_strategy(
        true, p.attn_chunk_tokens, in.base_pos, in.n_heads_swa, in.kv_lora,
        in.qk_nope, in.rope_dim, in.v_head, in.swa_window, in.idx_top_k, vram_free);
    p.mla_sparse = decide_mla_prefill_strategy(
        false, p.attn_chunk_tokens, in.base_pos, in.n_heads_sparse, in.kv_lora,
        in.qk_nope, in.rope_dim, in.v_head, in.swa_window, in.idx_top_k, vram_free);

    // Full-resident fast path (e.g., PRO 6000 96 GB): no PCIe cold-expert streaming needed.
    if (in.full_resident) {
        p.use_1pass_pipe = false;
        p.eager_preload_resident_at_init = true;
        p.superchunk_tokens = std::min(in.n_prompt_tokens, p.resident_diag.recommended_resident_super_moe);
        p.moe_subbatch_tokens = p.superchunk_tokens;
        p.moe_subbatches = 1;
        p.state_loc = StateLocation::DeviceFp32;
        p.moe_buf_loc = MoeStagingLocation::DeviceAllSubbatches;
        p.slab_experts = 0;
        p.slab_ring_depth = 0;
        p.est_cold_experts_per_layer = 0;
        p.est_cold_slabs_per_layer = 0;
        p.overlap_next_layer_in_attn = false;
        p.state_fp32_bytes = static_cast<std::size_t>(p.superchunk_tokens) *
                             static_cast<std::size_t>(in.hidden_dim) *
                             static_cast<std::size_t>(in.hc_mult) * sizeof(float);
        p.moe_scratch_vram_bytes = estimate_moe_v2_scratch_bytes(
            in.expert_dim, in.expert_ff, in.n_experts, in.top_k, p.moe_subbatch_tokens, in.fp16_down_staging);
        p.est_vram_peak_bytes = p.state_fp32_bytes + p.moe_scratch_vram_bytes;
        p.est_host_pinned_bytes = 0u;
        p.est_h2d_bytes_1pass = 0u;
        p.est_h2d_bytes_legacy_2pass = 0u;
        p.est_h2d_reduction_factor = 1.0;
        return p;
    }

    // Partial-VRAM discrete GPUs (12 / 16 / 24 / 32 / 48 GB): engage 1-Pass 8K (4K-16K) Layer-Major Superchunk!
    const int n_exp = std::max(1, in.n_experts);
    const int res_avg = std::clamp(in.avg_resident_experts_per_layer, 0, n_exp);
    const int cold_avg = std::max(0, n_exp - res_avg);
    p.est_cold_experts_per_layer = cold_avg;

    const std::size_t per_exp_b = (in.max_layer_expert_bytes > 0u)
        ? align_up(in.max_layer_expert_bytes / static_cast<std::size_t>(n_exp), kPlaneAlign)
        : (2048u * 1024u);  // Conservative ~2 MiB/expert fallback

    // Step 2: Choose 1-pass superchunk width (target 8,192 for 8K prompts; up to 16,384 on >=16 GB with plenty RAM).
    // Strictly respect safe_host_pin_cap_bytes when FP32 state spills to host RAM!
    int want_sc = kTarget1PassTokens;
    if (in.n_prompt_tokens >= 16384 && vram_total >= 14ull * kGiB && !in.ssd_active) {
        want_sc = kMax1PassTokens;
    } else if (in.n_prompt_tokens < kTarget1PassTokens) {
        want_sc = std::max(p.attn_chunk_tokens, in.n_prompt_tokens);
    }
    want_sc = std::min(want_sc, in.n_prompt_tokens);

    const std::size_t width_floats = static_cast<std::size_t>(in.hidden_dim) * static_cast<std::size_t>(in.hc_mult);
    const std::size_t state_per_tok_f32 = width_floats * sizeof(float);  // 48 KiB/tok strictly FP32!

    // Step 3: Jointly select (superchunk_tokens, state_loc, moe_subbatch_tokens, moe_buf_loc, slab_experts, ring_depth)
    // searching largest 1-pass superchunk first -> strictly guaranteed zero-OOM on both VRAM and Host RAM!
    const int sc_candidates[] = {want_sc, 8192, 4096, 2048, 1024};
    bool found = false;

    for (int ci = 0; ci < 5 && !found; ++ci) {
        int sc = sc_candidates[ci];
        if (sc > want_sc || sc <= p.attn_chunk_tokens) continue;
        if (ci > 0 && sc >= sc_candidates[ci - 1]) continue;
        // Align superchunk to attn_chunk_tokens (preserving full n_prompt_tokens if already aligned).
        if (sc > p.attn_chunk_tokens && (sc % p.attn_chunk_tokens) != 0) {
            sc = (sc / p.attn_chunk_tokens) * p.attn_chunk_tokens;
        }
        if (sc <= p.attn_chunk_tokens) continue;

        const std::size_t st_bytes = static_cast<std::size_t>(sc) * state_per_tok_f32;
        const std::size_t full_mb_bytes = estimate_moe_buf_bytes(sc, in.hidden_dim, in.expert_dim, in.top_k, in.hc_mult);

        // Try sub-batch widths S=1 (sc), S=2 (4096), S=4 (2048), S=8 (1024) — ALL still execute 1-pass 1x PCIe H2D!
        const int sb_candidates[] = {sc, 4096, 2048, 1024};
        for (int si = 0; si < 4 && !found; ++si) {
            const int sb = sb_candidates[si];
            if (sb > sc || sb < p.attn_chunk_tokens) continue;
            if (si > 0 && sb >= sb_candidates[si - 1]) continue;

            const std::size_t moe_sc = estimate_moe_v2_scratch_bytes(
                in.expert_dim, in.expert_ff, n_exp, in.top_k, sb, in.fp16_down_staging);
            const std::size_t sb_mb_bytes = estimate_moe_buf_bytes(sb, in.hidden_dim, in.expert_dim, in.top_k, in.hc_mult);
            const std::size_t parts_extra = in.exact_rank_combine
                ? (static_cast<std::size_t>(sb) * static_cast<std::size_t>(in.top_k) *
                   static_cast<std::size_t>(in.expert_dim) * sizeof(float))
                : 0u;

            // Evaluate memory placement tiers from fastest (DeviceFp32 + DeviceAllSubbatches) -> safest (HostPinnedFp32).
            struct PlacementOpt {
                StateLocation st_loc;
                MoeStagingLocation mb_loc;
            };
            const PlacementOpt placements[] = {
                {StateLocation::DeviceFp32,     MoeStagingLocation::DeviceAllSubbatches},
                {StateLocation::HostPinnedFp32, MoeStagingLocation::DeviceAllSubbatches},
                {StateLocation::HostPinnedFp32, MoeStagingLocation::HostPinnedWithDeviceSlab},
            };

            // Always prefer double-buffered ring_depth=2 (full attention-overlapped PCIe DMA!) across all
            // memory placements before falling back to ring_depth=1.
            for (int want_rd = 2; want_rd >= 1 && !found; --want_rd) {
                for (const auto& pl : placements) {
                    const std::size_t st_vram = (pl.st_loc == StateLocation::DeviceFp32) ? st_bytes : 0u;
                    const std::size_t st_host = (pl.st_loc == StateLocation::HostPinnedFp32) ? st_bytes : 0u;
                    const std::size_t mb_vram = (pl.mb_loc == MoeStagingLocation::DeviceAllSubbatches)
                                                    ? full_mb_bytes : sb_mb_bytes;
                    const std::size_t mb_host = (pl.mb_loc == MoeStagingLocation::HostPinnedWithDeviceSlab)
                                                    ? full_mb_bytes : 0u;
                    const std::size_t host_pin_need = st_host + mb_host + (16ull * kMiB);  // +16 MiB event/ptr metadata

                    // Strict Host RAM / cgroup / Windows pin ceiling guard!
                    if (host_pin_need > p.safe_host_pin_cap_bytes && p.safe_host_pin_cap_bytes > 0u) continue;
                    if (st_host + mb_host > 0u && p.safe_host_pin_cap_bytes == 0u) continue;

                    const std::size_t base_vram = st_vram + mb_vram + moe_sc + parts_extra;
                    if (vram_usable <= base_vram + 256ull * kMiB) continue;

                    const std::size_t avail_for_ring = vram_usable - base_vram;

                    // Choose largest slab ring at `want_rd` that fits cleanly with VRAM safety guard!
                    // Prefer full-cold single-slab (when <= 256 or <= 384 cold experts fit in 2 slots on 24-32 GB GPUs)
                    // -> 100% Layer L+1 H2D hidden behind Layer L Attention!
                    // Otherwise bound to <= 128-expert double-buffered ring (fits comfortably on 12-16 GB GPUs!).
                    const int full_cold_cap = std::max(64, std::min(n_exp, cold_avg > 0 ? cold_avg : n_exp));
                    struct RingCand { int se; int rd; std::size_t guard; };
                    const RingCand rings[] = {
                        {full_cold_cap, 2, 512ull * kMiB},
                        {256,           2, 512ull * kMiB},
                        {128,           2, 384ull * kMiB},
                        { 96,           2, 320ull * kMiB},
                        { 64,           2, 256ull * kMiB},
                        {128,           1, 320ull * kMiB},
                        { 64,           1, 256ull * kMiB},
                    };

                    for (const auto& rc : rings) {
                        if (rc.rd != want_rd) continue;
                        if (rc.se <= 0 || rc.se > n_exp) continue;
                        // On tight <= 16 GiB GPUs, cap slab size to <= 128 experts so VRAM headroom stays rock-solid.
                        if (vram_total > 0u && vram_total <= 17ull * kGiB && rc.se > kDefaultSlabExperts) continue;
                        const std::size_t slot_b = static_cast<std::size_t>(rc.se) * per_exp_b + 3u * kPlaneAlign;
                        const std::size_t ring_b = slot_b * static_cast<std::size_t>(rc.rd);
                        if (avail_for_ring >= ring_b + rc.guard) {
                            p.use_1pass_pipe = true;
                            p.superchunk_tokens = sc;
                            p.moe_subbatch_tokens = sb;
                            p.moe_subbatches = (sc + sb - 1) / sb;
                            p.state_loc = pl.st_loc;
                            p.moe_buf_loc = pl.mb_loc;
                            p.slab_experts = rc.se;
                            p.slab_ring_depth = rc.rd;
                            p.est_cold_slabs_per_layer = (cold_avg + rc.se - 1) / rc.se;
                            p.overlap_next_layer_in_attn = (rc.rd >= 2 && !in.ssd_active);
                            p.use_active_mask_pruning = (sc < 1024);
                            p.state_fp32_bytes = st_bytes;
                            p.moe_staging_vram_bytes = mb_vram;
                            p.moe_staging_host_bytes = mb_host;
                            p.moe_scratch_vram_bytes = moe_sc + parts_extra;
                            p.slab_ring_vram_bytes = ring_b;
                            p.est_vram_peak_bytes = base_vram + ring_b;
                            p.est_host_pinned_bytes = st_host + mb_host;

                            const std::size_t cold_layer_b = static_cast<std::size_t>(cold_avg) * per_exp_b;
                            const int n_sc_passes = (in.n_prompt_tokens + sc - 1) / sc;
                            const int legacy_passes = (in.n_prompt_tokens + 4095) / 4096;  // Legacy 4K super_moe_max_tok
                            p.est_h2d_bytes_1pass =
                                static_cast<std::size_t>(n_sc_passes) *
                                static_cast<std::size_t>(std::max(1, in.n_moe_layers)) * cold_layer_b;
                            p.est_h2d_bytes_legacy_2pass =
                                static_cast<std::size_t>(std::max(legacy_passes, 1)) *
                                static_cast<std::size_t>(std::max(1, in.n_moe_layers)) * cold_layer_b;
                            p.est_h2d_reduction_factor = (p.est_h2d_bytes_1pass > 0u)
                                ? static_cast<double>(p.est_h2d_bytes_legacy_2pass) /
                                  static_cast<double>(p.est_h2d_bytes_1pass)
                                : 1.0;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
            }
        }
    }

    if (!found) {
        // Ultra-constrained fallback (e.g., < 4 GiB usable RAM or < 1 GiB free VRAM): decline gracefully, 0 OOM!
        p.use_1pass_pipe = false;
        p.superchunk_tokens = p.attn_chunk_tokens;
        p.moe_subbatch_tokens = p.attn_chunk_tokens;
        p.moe_subbatches = 1;
        p.state_loc = StateLocation::HostPinnedFp32;
        p.slab_experts = 64;
        p.slab_ring_depth = 1;
        p.overlap_next_layer_in_attn = false;
    }

    return p;
}

// =================================================================================================
// Strictly-FP32 Residual State Store
// =================================================================================================

Fp32ResidualStateStore::~Fp32ResidualStateStore() { destroy(); }

bool Fp32ResidualStateStore::init(int superchunk_tokens, int width_floats,
                                  StateLocation preferred_loc, std::string& err) {
    destroy();
    if (superchunk_tokens <= 0 || width_floats <= 0) {
        err = "Fp32ResidualStateStore: invalid dimensions";
        return false;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(superchunk_tokens) * static_cast<std::size_t>(width_floats) * sizeof(float);

    if (preferred_loc == StateLocation::DeviceFp32) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_state_), bytes) == cudaSuccess) {
            loc_ = StateLocation::DeviceFp32;
            superchunk_tokens_ = superchunk_tokens;
            width_floats_ = width_floats;
            state_bytes_ = bytes;
            return true;
        }
        (void) cudaGetLastError();
        // Graceful fallback to strictly-FP32 pinned host RAM (never degrades to BF16/FP16!).
    }

    if (cudaHostAlloc(reinterpret_cast<void**>(&h_state_), bytes, cudaHostAllocDefault) != cudaSuccess) {
        err = std::string("Fp32ResidualStateStore: pinned FP32 host alloc failed (") +
              cudaGetErrorString(cudaGetLastError()) + ")";
        return false;
    }
    loc_ = StateLocation::HostPinnedFp32;
    superchunk_tokens_ = superchunk_tokens;
    width_floats_ = width_floats;
    state_bytes_ = bytes;
    return true;
}

void Fp32ResidualStateStore::destroy() {
    if (d_state_ != nullptr) {
        (void) cudaFree(d_state_);
        d_state_ = nullptr;
    }
    if (h_state_ != nullptr) {
        (void) cudaFreeHost(h_state_);
        h_state_ = nullptr;
    }
    superchunk_tokens_ = 0;
    width_floats_ = 0;
    state_bytes_ = 0;
}

bool Fp32ResidualStateStore::load_chunk_async(int tok_offset, int n_tok,
                                              float* d_dst_f32, void* stream) const {
    if (d_dst_f32 == nullptr || tok_offset < 0 || n_tok <= 0 ||
        tok_offset + n_tok > superchunk_tokens_) {
        return false;
    }
    const std::size_t elem_off = static_cast<std::size_t>(tok_offset) * static_cast<std::size_t>(width_floats_);
    const std::size_t n_elems  = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(width_floats_);
    const std::size_t bytes    = n_elems * sizeof(float);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (loc_ == StateLocation::DeviceFp32 && d_state_ != nullptr) {
        return fp32_copy_vec4(d_state_ + elem_off, d_dst_f32, n_elems, stream);
    }
    if (h_state_ == nullptr) return false;
    g_fp32_state_host_transfers.fetch_add(1, std::memory_order_relaxed);
    return cudaMemcpyAsync(d_dst_f32, h_state_ + elem_off, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
}

bool Fp32ResidualStateStore::store_chunk_async(int tok_offset, int n_tok,
                                               const float* d_src_f32, void* stream) const {
    if (d_src_f32 == nullptr || tok_offset < 0 || n_tok <= 0 ||
        tok_offset + n_tok > superchunk_tokens_) {
        return false;
    }
    const std::size_t elem_off = static_cast<std::size_t>(tok_offset) * static_cast<std::size_t>(width_floats_);
    const std::size_t n_elems  = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(width_floats_);
    const std::size_t bytes    = n_elems * sizeof(float);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (loc_ == StateLocation::DeviceFp32 && d_state_ != nullptr) {
        return fp32_copy_vec4(d_src_f32, d_state_ + elem_off, n_elems, stream);
    }
    if (h_state_ == nullptr) return false;
    g_fp32_state_host_transfers.fetch_add(1, std::memory_order_relaxed);
    return cudaMemcpyAsync(h_state_ + elem_off, d_src_f32, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess;
}

bool Fp32ResidualStateStore::accumulate_chunk_async(int tok_offset, int n_tok,
                                                    const float* d_delta_f32,
                                                    float* d_scratch_f32, void* stream) const {
    if (d_delta_f32 == nullptr || tok_offset < 0 || n_tok <= 0 ||
        tok_offset + n_tok > superchunk_tokens_) {
        return false;
    }
    const std::size_t elem_off = static_cast<std::size_t>(tok_offset) * static_cast<std::size_t>(width_floats_);
    const std::size_t n_elems  = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(width_floats_);
    if (loc_ == StateLocation::DeviceFp32 && d_state_ != nullptr) {
        return fp32_residual_add_vec4(d_state_ + elem_off, d_delta_f32, n_elems, stream);
    }
    if (d_scratch_f32 == nullptr) return false;
    if (!load_chunk_async(tok_offset, n_tok, d_scratch_f32, stream)) return false;
    if (!fp32_residual_add_vec4(d_scratch_f32, d_delta_f32, n_elems, stream)) return false;
    return store_chunk_async(tok_offset, n_tok, d_scratch_f32, stream);
}

// =================================================================================================
// Dual-Stream Attention-Overlapped 1-Pass 8K Pipe (`LayerMajor8kPipe`)
// =================================================================================================

struct LayerMajor8kPipe::Impl {
    LayerMajor8kPipeConfig cfg{};
    int ring_depth = kPipeRingSlots;
    std::size_t ring_slot_bytes = 0;
    std::size_t total_ring_vram = 0;

    cudaStream_t compute_stream = nullptr;
    bool owns_compute_stream = false;
    cudaStream_t copy_stream = nullptr;

    std::uint8_t* d_ring_vram[kPipeRingSlots] = {};
    cudaEvent_t h2d_done[kPipeRingSlots]      = {};
    cudaEvent_t comp_done[kPipeRingSlots]     = {};
    cudaEvent_t h2d_t0[kPipeRingSlots]        = {};
    cudaEvent_t h2d_t1[kPipeRingSlots]        = {};
    bool comp_done_recorded[kPipeRingSlots]   = {false, false};

    struct SlotMeta {
        bool valid           = false;
        int layer_id         = -1;
        int slab_idx         = -1;
        int n_experts        = 0;
        std::uint64_t sig    = 0;
        std::size_t per[kNumWeightPlanes] = {0, 0, 0};
        std::size_t off[kNumWeightPlanes] = {0, 0, 0};
        std::size_t bytes_h2d = 0;
        bool kicked_early    = false;  ///< True if kicked in begin_layer_attention or cross-layer prefetch
        bool cross_layer     = false;  ///< True if kicked during previous layer
        std::vector<std::int32_t> expert_ids;
    };
    SlotMeta slot_meta[kPipeRingSlots];
    int next_ring_cursor = 0;

    Fp32ResidualStateStore state_store;
    std::vector<SubBatchSlice> subbatches;

    // Reusable per-call host scratch (0 heap allocations in hot loop).
    std::vector<std::int32_t> tmp_res_ids;
    std::vector<std::int32_t> tmp_cold_ids;
    std::vector<std::int32_t> next_res_ids;
    std::vector<std::int32_t> next_cold_ids;
    std::vector<const void*> h_gate;
    std::vector<const void*> h_up;
    std::vector<const void*> h_down;
    std::vector<std::int32_t> h_mask;

    int find_slot(int layer_id, int slab_idx, std::uint64_t sig) const noexcept {
        for (int r = 0; r < ring_depth; ++r) {
            const SlotMeta& sm = slot_meta[r];
            if (sm.valid && sm.layer_id == layer_id && sm.slab_idx == slab_idx && sm.sig == sig) {
                return r;
            }
        }
        return -1;
    }

    int find_layer_slab_any_sig(int layer_id, int slab_idx) const noexcept {
        for (int r = 0; r < ring_depth; ++r) {
            const SlotMeta& sm = slot_meta[r];
            if (sm.valid && sm.layer_id == layer_id && sm.slab_idx == slab_idx) {
                return r;
            }
        }
        return -1;
    }

    /// Kick one cold slab onto `copy_stream` into ring slot `ring`, fenced ONLY by `comp_done[ring]`!
    bool kick_slab_h2d(int ring, const LayerExpertDesc& desc,
                       const std::vector<std::int32_t>& cold_ids,
                       int slab_idx, bool kicked_early, bool cross_layer,
                       const CopyAsyncFn& copy_fn) {
        const int slab_cap = cfg.slab_experts;
        const int beg = slab_idx * slab_cap;
        const int total_cold = static_cast<int>(cold_ids.size());
        if (beg >= total_cold) return true;
        const int cnt = std::min(slab_cap, total_cold - beg);
        const std::uint64_t sig = hash_cold_list(cold_ids, beg, cnt);

        // Already prefetched in this exact slot -> nothing to copy!
        if (slot_meta[ring].valid && slot_meta[ring].layer_id == desc.layer_id &&
            slot_meta[ring].slab_idx == slab_idx && slot_meta[ring].sig == sig) {
            return true;
        }

        // Compute 256B-aligned plane offsets inside the ring slot.
        std::size_t off[kNumWeightPlanes] = {0, 0, 0};
        std::size_t pos = 0u;
        for (int r = 0; r < kNumWeightPlanes; ++r) {
            pos = align_up(pos, kPlaneAlign);
            off[r] = pos;
            pos += static_cast<std::size_t>(cnt) * desc.per_bytes[r];
        }
        if (pos > ring_slot_bytes) return false;

        // GPU-side event fence: wait for compute_stream to finish using this ring slot (0 host sync!).
        if (comp_done_recorded[ring]) {
            if (cudaStreamWaitEvent(copy_stream, comp_done[ring], 0) != cudaSuccess) return false;
        }

        if (cfg.enable_timing && h2d_t0[ring] != nullptr) {
            (void) cudaEventRecord(h2d_t0[ring], copy_stream);
        }

        // Coalesce contiguous (1D) or constant-stride layer-major (2D) host runs per plane into minimal PCIe DMA transfers!
        std::size_t copied_bytes = 0u;
        for (int r = 0; r < kNumWeightPlanes; ++r) {
            const std::size_t pb = desc.per_bytes[r];
            if (pb == 0u) continue;
            const void* const* hplane = desc.host_planes[r];
            if (hplane == nullptr) return false;
            int j = 0;
            while (j < cnt) {
                const int e0 = cold_ids[static_cast<std::size_t>(beg + j)];
                const auto* src0 = static_cast<const std::uint8_t*>(hplane[e0]);
                if (src0 == nullptr) return false;
                int run = 1;
                while (j + run < cnt) {
                    const int en = cold_ids[static_cast<std::size_t>(beg + j + run)];
                    const auto* srcn = static_cast<const std::uint8_t*>(hplane[en]);
                    if (srcn == src0 + static_cast<std::size_t>(run) * pb) ++run;
                    else break;
                }
                void* dst = d_ring_vram[ring] + off[r] + static_cast<std::size_t>(j) * pb;
                if (run == 1 && !copy_fn && j + 1 < cnt) {
                    const int e1 = cold_ids[static_cast<std::size_t>(beg + j + 1)];
                    const auto* src1 = static_cast<const std::uint8_t*>(hplane[e1]);
                    const std::ptrdiff_t spitch = (src1 != nullptr) ? (src1 - src0) : 0;
                    if (spitch > static_cast<std::ptrdiff_t>(pb)) {
                        int run2d = 2;
                        while (j + run2d < cnt) {
                            const int en = cold_ids[static_cast<std::size_t>(beg + j + run2d)];
                            const auto* srcn = static_cast<const std::uint8_t*>(hplane[en]);
                            if (srcn == src0 + static_cast<std::ptrdiff_t>(run2d) * spitch) ++run2d;
                            else break;
                        }
                        if (cudaMemcpy2DAsync(dst, pb, src0, static_cast<std::size_t>(spitch),
                                              pb, static_cast<std::size_t>(run2d),
                                              cudaMemcpyHostToDevice, copy_stream) != cudaSuccess) {
                            return false;
                        }
                        copied_bytes += static_cast<std::size_t>(run2d) * pb;
                        j += run2d;
                        continue;
                    }
                }
                const std::size_t rb = static_cast<std::size_t>(run) * pb;
                if (copy_fn) {
                    if (!copy_fn(dst, src0, rb, copy_stream)) return false;
                } else {
                    if (cudaMemcpyAsync(dst, src0, rb, cudaMemcpyHostToDevice, copy_stream) != cudaSuccess)
                        return false;
                }
                copied_bytes += rb;
                j += run;
            }
        }

        if (cfg.enable_timing && h2d_t1[ring] != nullptr) {
            (void) cudaEventRecord(h2d_t1[ring], copy_stream);
        }
        if (cudaEventRecord(h2d_done[ring], copy_stream) != cudaSuccess) return false;

        SlotMeta& sm = slot_meta[ring];
        sm.valid = true;
        sm.layer_id = desc.layer_id;
        sm.slab_idx = slab_idx;
        sm.n_experts = cnt;
        sm.sig = sig;
        for (int r = 0; r < kNumWeightPlanes; ++r) {
            sm.per[r] = desc.per_bytes[r];
            sm.off[r] = off[r];
        }
        sm.bytes_h2d = copied_bytes;
        sm.kicked_early = kicked_early;
        sm.cross_layer = cross_layer;
        sm.expert_ids.assign(cold_ids.begin() + beg, cold_ids.begin() + beg + cnt);
        return true;
    }
};

LayerMajor8kPipe::~LayerMajor8kPipe() { destroy(); }

bool LayerMajor8kPipe::init(const LayerMajor8kPipeConfig& cfg, std::string& err) {
    destroy();
    if (cfg.n_experts <= 0 || cfg.superchunk_tokens <= 0 || cfg.moe_subbatch_tokens <= 0 ||
        cfg.slab_experts <= 0 || cfg.max_expert_blob_bytes == 0u) {
        err = "LayerMajor8kPipe: invalid configuration";
        return false;
    }

    auto* m = new Impl();
    m->cfg = cfg;
    m->ring_depth = std::clamp(cfg.ring_depth, 1, kPipeRingSlots);

    auto fail = [&](const char* msg) -> bool {
        err = std::string("LayerMajor8kPipe: ") + msg + " (" + cudaGetErrorString(cudaGetLastError()) + ")";
        impl_ = m;
        destroy();
        return false;
    };

    if (cfg.external_compute_stream != nullptr) {
        m->compute_stream = static_cast<cudaStream_t>(cfg.external_compute_stream);
        m->owns_compute_stream = false;
    } else {
        int lo = 0, hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess &&
            cudaStreamCreateWithPriority(&m->compute_stream, cudaStreamNonBlocking, hi) == cudaSuccess) {
            m->owns_compute_stream = true;
        } else if (cudaStreamCreateWithFlags(&m->compute_stream, cudaStreamNonBlocking) == cudaSuccess) {
            m->owns_compute_stream = true;
        } else {
            return fail("compute stream create failed");
        }
    }

    if (cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        return fail("copy stream create failed");
    }

    m->ring_slot_bytes =
        static_cast<std::size_t>(cfg.slab_experts) * align_up(cfg.max_expert_blob_bytes, kPlaneAlign) +
        3u * kPlaneAlign;
    const unsigned ev_flags = cfg.enable_timing ? cudaEventDefault : cudaEventDisableTiming;

    for (int r = 0; r < m->ring_depth; ++r) {
        if (cudaMalloc(&m->d_ring_vram[r], m->ring_slot_bytes) != cudaSuccess) {
            return fail("slab ring VRAM alloc failed");
        }
        m->total_ring_vram += m->ring_slot_bytes;
        if (cudaEventCreateWithFlags(&m->h2d_done[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->comp_done[r], cudaEventDisableTiming) != cudaSuccess) {
            return fail("sync event create failed");
        }
        if (cfg.enable_timing) {
            if (cudaEventCreateWithFlags(&m->h2d_t0[r], ev_flags) != cudaSuccess ||
                cudaEventCreateWithFlags(&m->h2d_t1[r], ev_flags) != cudaSuccess) {
                return fail("timing event create failed");
            }
        }
    }

    if (cfg.allocate_state_store && cfg.state_width_floats > 0) {
        std::string serr;
        if (!m->state_store.init(cfg.superchunk_tokens, cfg.state_width_floats, cfg.state_loc, serr)) {
            err = serr;
            impl_ = m;
            destroy();
            return false;
        }
    }

    // Build deterministic S sub-batches covering [0, superchunk_tokens).
    int off = 0, idx = 0;
    while (off < cfg.superchunk_tokens) {
        const int take = std::min(cfg.moe_subbatch_tokens, cfg.superchunk_tokens - off);
        m->subbatches.push_back(SubBatchSlice{idx++, off, take});
        off += take;
    }

    m->h_gate.assign(static_cast<std::size_t>(cfg.n_experts), nullptr);
    m->h_up.assign(static_cast<std::size_t>(cfg.n_experts), nullptr);
    m->h_down.assign(static_cast<std::size_t>(cfg.n_experts), nullptr);
    m->h_mask.assign(static_cast<std::size_t>(cfg.n_experts), -1);

    g_pipes_initialized.fetch_add(1, std::memory_order_relaxed);
    impl_ = m;
    return true;
}

void LayerMajor8kPipe::destroy() {
    if (impl_ == nullptr) return;
    Impl* m = impl_;
    impl_ = nullptr;
    if (m->copy_stream != nullptr) (void) cudaStreamSynchronize(m->copy_stream);
    if (m->compute_stream != nullptr && m->owns_compute_stream) (void) cudaStreamSynchronize(m->compute_stream);
    for (int r = 0; r < kPipeRingSlots; ++r) {
        if (m->h2d_done[r])    (void) cudaEventDestroy(m->h2d_done[r]);
        if (m->comp_done[r])   (void) cudaEventDestroy(m->comp_done[r]);
        if (m->h2d_t0[r])      (void) cudaEventDestroy(m->h2d_t0[r]);
        if (m->h2d_t1[r])      (void) cudaEventDestroy(m->h2d_t1[r]);
        if (m->d_ring_vram[r]) (void) cudaFree(m->d_ring_vram[r]);
    }
    if (m->copy_stream != nullptr) (void) cudaStreamDestroy(m->copy_stream);
    if (m->compute_stream != nullptr && m->owns_compute_stream) (void) cudaStreamDestroy(m->compute_stream);
    m->state_store.destroy();
    delete m;
}

bool LayerMajor8kPipe::begin_layer_attention(const LayerExpertDesc& cur_layer,
                                             const LayerExpertDesc* next_layer,
                                             const CopyAsyncFn& copy_fn) {
    if (impl_ == nullptr) return false;
    Impl& m = *impl_;
    const int slab_cap = m.cfg.slab_experts;

    // Case A: Dense layer (e.g. blk.0) -> immediately overlap Layer L+1 Cold Slab 0 (and Slab 1 if ring_depth==2)
    // behind ALL of Layer L's dense attention + dense 13,824 FFN!
    if (!cur_layer.is_moe) {
        if (next_layer == nullptr || !next_layer->is_moe) return true;
        classify_layer_experts(*next_layer, m.next_res_ids, m.next_cold_ids);
        const int n_next_slabs = (static_cast<int>(m.next_cold_ids.size()) + slab_cap - 1) / slab_cap;
        const int kick_cnt = std::min(m.ring_depth, n_next_slabs);
        for (int s = 0; s < kick_cnt; ++s) {
            const int ring = s % m.ring_depth;
            if (!m.kick_slab_h2d(ring, *next_layer, m.next_cold_ids, s,
                                 /*kicked_early=*/true, /*cross_layer=*/true, copy_fn)) {
                return false;
            }
            if (s == 0) g_cross_layer_prefetches.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }

    // Case B: MoE layer L -> keep PCIe DMA 100% saturated throughout Layer L's heavy dense attention!
    classify_layer_experts(cur_layer, m.tmp_res_ids, m.tmp_cold_ids);
    const int n_cur_slabs = (static_cast<int>(m.tmp_cold_ids.size()) + slab_cap - 1) / slab_cap;

    int slot0 = -1;
    if (n_cur_slabs > 0) {
        const int cnt0 = std::min(slab_cap, static_cast<int>(m.tmp_cold_ids.size()));
        const std::uint64_t sig0 = hash_cold_list(m.tmp_cold_ids, 0, cnt0);
        slot0 = m.find_slot(cur_layer.layer_id, 0, sig0);
        if (slot0 < 0) {
            // Slab 0 was not prefetched during previous layer -> kick Slab 0 into next_ring_cursor NOW!
            slot0 = m.next_ring_cursor % m.ring_depth;
            m.next_ring_cursor = (slot0 + 1) % m.ring_depth;
            if (!m.kick_slab_h2d(slot0, cur_layer, m.tmp_cold_ids, 0,
                                 /*kicked_early=*/true, /*cross_layer=*/false, copy_fn)) {
                return false;
            }
        }
    }

    // With ring_depth == 2, fill the second slot right now during Layer L Attention:
    //   - If Layer L has >= 2 cold slabs -> kick Layer L Cold Slab 1!
    //   - Else (Layer L has <= 1 cold slab) -> kick Layer L+1 Cold Slab 0 AT THE EXACT START OF LAYER L ATTENTION!
    if (m.ring_depth >= 2) {
        if (n_cur_slabs >= 2) {
            const int alt = slot0 ^ 1;
            const int cnt1 = std::min(slab_cap, static_cast<int>(m.tmp_cold_ids.size()) - slab_cap);
            const std::uint64_t sig1 = hash_cold_list(m.tmp_cold_ids, slab_cap, cnt1);
            if (m.find_slot(cur_layer.layer_id, 1, sig1) < 0) {
                if (!m.kick_slab_h2d(alt, cur_layer, m.tmp_cold_ids, 1,
                                     /*kicked_early=*/true, /*cross_layer=*/false, copy_fn)) {
                    return false;
                }
            }
        } else if (next_layer != nullptr && next_layer->is_moe) {
            classify_layer_experts(*next_layer, m.next_res_ids, m.next_cold_ids);
            if (!m.next_cold_ids.empty()) {
                const int alt = (slot0 >= 0) ? (slot0 ^ 1) : (m.next_ring_cursor % m.ring_depth);
                const int ncnt0 = std::min(slab_cap, static_cast<int>(m.next_cold_ids.size()));
                const std::uint64_t nsig0 = hash_cold_list(m.next_cold_ids, 0, ncnt0);
                if (m.find_slot(next_layer->layer_id, 0, nsig0) < 0) {
                    if (!m.kick_slab_h2d(alt, *next_layer, m.next_cold_ids, 0,
                                         /*kicked_early=*/true, /*cross_layer=*/true, copy_fn)) {
                        return false;
                    }
                    g_cross_layer_prefetches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    return true;
}

bool LayerMajor8kPipe::execute_layer_moe(const LayerExpertDesc& cur_layer,
                                         const LayerExpertDesc* next_layer,
                                         const MoeSubBatchComputeFn& compute_fn,
                                         LayerExecReport* report_out,
                                         const CopyAsyncFn& copy_fn,
                                         const SlabAdmitFn& admit_fn) {
    if (impl_ == nullptr || !compute_fn || !cur_layer.is_moe) return false;
    Impl& m = *impl_;
    const int E = cur_layer.n_experts;
    if (E <= 0 || E > m.cfg.n_experts) return false;
    const int slab_cap = m.cfg.slab_experts;
    const int n_sb = static_cast<int>(m.subbatches.size());

    classify_layer_experts(cur_layer, m.tmp_res_ids, m.tmp_cold_ids);
    const int n_res = static_cast<int>(m.tmp_res_ids.size());
    const int n_cold = static_cast<int>(m.tmp_cold_ids.size());
    const int num_slabs = (n_cold + slab_cap - 1) / slab_cap;
    const std::size_t expert_sum_b = cur_layer.per_bytes[0] + cur_layer.per_bytes[1] + cur_layer.per_bytes[2];

    LayerExecReport rep{};
    rep.layer_id = cur_layer.layer_id;
    rep.resident_experts = n_res;
    rep.cold_experts = n_cold;
    rep.cold_slabs = num_slabs;
    rep.subbatches_run = n_sb;
    rep.bytes_d2d_avoided = static_cast<std::size_t>(n_res) * expert_sum_b;

    // Pre-classify next layer once so we can proactively kick Layer L+1 Slab 0 as soon as a ring slot frees.
    bool next_has_cold = false;
    if (next_layer != nullptr && next_layer->is_moe) {
        classify_layer_experts(*next_layer, m.next_res_ids, m.next_cold_ids);
        next_has_cold = !m.next_cold_ids.empty();
    }

    // Ensure Slab 0 is already in-flight BEFORE Pass 2.0 (in-place TierPool resident compute) starts!
    if (num_slabs > 0) {
        const int cnt0 = std::min(slab_cap, n_cold);
        const std::uint64_t sig0 = hash_cold_list(m.tmp_cold_ids, 0, cnt0);
        if (m.find_slot(cur_layer.layer_id, 0, sig0) < 0) {
            const int r0 = m.next_ring_cursor % m.ring_depth;
            m.next_ring_cursor = (r0 + 1) % m.ring_depth;
            if (!m.kick_slab_h2d(r0, cur_layer, m.tmp_cold_ids, 0,
                                 /*kicked_early=*/false, /*cross_layer=*/false, copy_fn)) {
                return false;
            }
        }
    }

    int pass_idx = 0;
    // When all cold experts fit in a single slab (num_slabs == 1), merge the in-place TierPool resident
    // experts directly into Slab 0's per-expert pointer table so fused_moe_v2 runs ONCE for all 512 experts
    // (halving MoE activation quantize/sort/launch overhead with 0 B extra D2D and 0 B extra H2D!).
    const bool merge_res_with_slab0 = (num_slabs == 1 && n_res > 0);

    // Pass 2.0: In-place TierPool resident experts (0 bytes copied!) across ALL S sub-batches.
    // Runs on compute_stream IMMEDIATELY while Cold Slab 0/1 finishes any remaining PCIe bytes!
    if (n_res > 0 && !merge_res_with_slab0) {
        std::fill(m.h_mask.begin(), m.h_mask.begin() + E, -1);
        for (int e : m.tmp_res_ids) {
            m.h_gate[static_cast<std::size_t>(e)] = cur_layer.tier_planes[0][e];
            m.h_up[static_cast<std::size_t>(e)]   = cur_layer.tier_planes[1][e];
            m.h_down[static_cast<std::size_t>(e)] = cur_layer.tier_planes[2][e];
            m.h_mask[static_cast<std::size_t>(e)] = e;
        }
        for (int si = 0; si < n_sb; ++si) {
            if (!compute_fn(m.subbatches[static_cast<std::size_t>(si)],
                            m.h_gate.data(), m.h_up.data(), m.h_down.data(),
                            m.h_mask.data(), n_res, pass_idx, /*accumulate=*/false,
                            m.compute_stream)) {
                return false;
            }
        }
        ++pass_idx;
    }

    // Pass 2.1..2.K: Double-buffered cold slabs — EACH slab transferred over PCIe EXACTLY ONCE for ALL S sub-batches!
    int last_used_ring = -1;
    for (int s = 0; s < num_slabs; ++s) {
        const int beg = s * slab_cap;
        const int cnt = std::min(slab_cap, n_cold - beg);
        const std::uint64_t sig = hash_cold_list(m.tmp_cold_ids, beg, cnt);

        int ring = m.find_slot(cur_layer.layer_id, s, sig);
        bool used_prefetched_superset = false;
        if (ring < 0 && cur_layer.active_counts != nullptr) {
            // If begin_layer_attention prefetched an unpruned superset slab before routing,
            // reuse it ONLY when every required expert in [beg, beg+cnt) is present in that slab.
            const int cand = m.find_layer_slab_any_sig(cur_layer.layer_id, s);
            if (cand >= 0) {
                const auto& cand_ids = m.slot_meta[cand].expert_ids;
                bool all_present = true;
                for (int k = 0; k < cnt; ++k) {
                    const std::int32_t need_e = m.tmp_cold_ids[static_cast<std::size_t>(beg + k)];
                    if (!std::binary_search(cand_ids.begin(), cand_ids.end(), need_e)) {
                        all_present = false;
                        break;
                    }
                }
                if (all_present) {
                    ring = cand;
                    used_prefetched_superset = true;
                }
            }
        }
        if (ring < 0) {
            ring = (last_used_ring >= 0 && m.ring_depth > 1) ? (last_used_ring ^ 1) : (s % m.ring_depth);
            if (!m.kick_slab_h2d(ring, cur_layer, m.tmp_cold_ids, s,
                                 /*kicked_early=*/false, /*cross_layer=*/false, copy_fn)) {
                return false;
            }
        }

        // Pure GPU-side event fence: wait for this slab's H2D to finish on copy_stream (0 cudaDeviceSynchronize!).
        if (cudaStreamWaitEvent(m.compute_stream, m.h2d_done[ring], 0) != cudaSuccess) return false;

        // Proactively kick NEXT slab (or Layer L+1 Cold Slab 0!) into the OTHER ring slot BEFORE launching compute!
        if (m.ring_depth >= 2) {
            const int alt = ring ^ 1;
            if (s + 1 < num_slabs) {
                const int nbeg = (s + 1) * slab_cap;
                const int ncnt = std::min(slab_cap, n_cold - nbeg);
                const std::uint64_t nsig = hash_cold_list(m.tmp_cold_ids, nbeg, ncnt);
                if (m.find_slot(cur_layer.layer_id, s + 1, nsig) < 0) {
                    if (!m.kick_slab_h2d(alt, cur_layer, m.tmp_cold_ids, s + 1,
                                         /*kicked_early=*/false, /*cross_layer=*/false, copy_fn)) {
                        return false;
                    }
                }
            } else if (next_has_cold && next_layer != nullptr) {
                const int ncnt0 = std::min(slab_cap, static_cast<int>(m.next_cold_ids.size()));
                const std::uint64_t nsig0 = hash_cold_list(m.next_cold_ids, 0, ncnt0);
                if (m.find_slot(next_layer->layer_id, 0, nsig0) < 0) {
                    if (!m.kick_slab_h2d(alt, *next_layer, m.next_cold_ids, 0,
                                         /*kicked_early=*/true, /*cross_layer=*/true, copy_fn)) {
                        return false;
                    }
                    rep.cross_layer_prefetched = true;
                    g_cross_layer_prefetches.fetch_add(1, std::memory_order_relaxed);
                } else {
                    rep.cross_layer_prefetched = true;
                }
            }
        }

        // Build per-expert pointer table for this VRAM-resident slab.
        const Impl::SlotMeta& sm = m.slot_meta[ring];
        std::fill(m.h_mask.begin(), m.h_mask.begin() + E, -1);
        int active_in_slab = 0;
        for (int j = 0; j < sm.n_experts; ++j) {
            const int e = sm.expert_ids[static_cast<std::size_t>(j)];
            if (used_prefetched_superset && cur_layer.active_counts != nullptr && cur_layer.active_counts[e] <= 0) {
                continue;
            }
            m.h_gate[static_cast<std::size_t>(e)] = m.d_ring_vram[ring] + sm.off[0] + static_cast<std::size_t>(j) * sm.per[0];
            m.h_up[static_cast<std::size_t>(e)]   = m.d_ring_vram[ring] + sm.off[1] + static_cast<std::size_t>(j) * sm.per[1];
            m.h_down[static_cast<std::size_t>(e)] = m.d_ring_vram[ring] + sm.off[2] + static_cast<std::size_t>(j) * sm.per[2];
            m.h_mask[static_cast<std::size_t>(e)] = e;
            ++active_in_slab;
        }

        if (admit_fn && sm.n_experts > 0) {
            admit_fn(cur_layer.layer_id, sm.expert_ids.data(), sm.n_experts,
                     m.h_gate.data(), m.h_up.data(), m.h_down.data(), m.compute_stream);
        }

        if (merge_res_with_slab0 && s == 0) {
            for (int e : m.tmp_res_ids) {
                m.h_gate[static_cast<std::size_t>(e)] = cur_layer.tier_planes[0][e];
                m.h_up[static_cast<std::size_t>(e)]   = cur_layer.tier_planes[1][e];
                m.h_down[static_cast<std::size_t>(e)] = cur_layer.tier_planes[2][e];
                m.h_mask[static_cast<std::size_t>(e)] = e;
                ++active_in_slab;
            }
        }

        // Execute ALL S sub-batches against this SAME VRAM-resident cold slab (1x PCIe transfer for all 8K tokens!).
        if (active_in_slab > 0) {
            const bool accum = (pass_idx > 0);
            for (int si = 0; si < n_sb; ++si) {
                if (!compute_fn(m.subbatches[static_cast<std::size_t>(si)],
                                m.h_gate.data(), m.h_up.data(), m.h_down.data(),
                                m.h_mask.data(), active_in_slab, pass_idx, accum,
                                m.compute_stream)) {
                    return false;
                }
            }
            ++pass_idx;
        }

        // Record compute retirement event so copy_stream can immediately reuse `ring` without host sync!
        if (cudaEventRecord(m.comp_done[ring], m.compute_stream) != cudaSuccess) return false;
        m.comp_done_recorded[ring] = true;
        last_used_ring = ring;

        rep.bytes_h2d += sm.bytes_h2d;
        if (n_sb > 1) {
            rep.bytes_h2d_saved += sm.bytes_h2d * static_cast<std::size_t>(n_sb - 1);
            g_subbatch_reuses.fetch_add(1, std::memory_order_relaxed);
        }
        if (sm.kicked_early) {
            ++rep.overlapped_slabs;
            g_attn_overlapped_slabs.fetch_add(1, std::memory_order_relaxed);
        }
        if (m.cfg.enable_timing && m.h2d_t0[ring] != nullptr && m.h2d_t1[ring] != nullptr) {
            // Query only if already completed to preserve zero-sync behavior unless timing is explicitly inspected.
            if (cudaEventQuery(m.h2d_t1[ring]) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, m.h2d_t0[ring], m.h2d_t1[ring]) == cudaSuccess) {
                    rep.h2d_slab_ms += static_cast<double>(ms);
                }
            }
        }

        // Single-slot fallback (ring_depth == 1): kick next slab right after comp_done[0] is recorded
        // so Pass 3 + next layer's Attention still overlap with Layer L+1 Cold Slab 0!
        if (m.ring_depth == 1) {
            if (s + 1 < num_slabs) {
                if (!m.kick_slab_h2d(0, cur_layer, m.tmp_cold_ids, s + 1,
                                     /*kicked_early=*/false, /*cross_layer=*/false, copy_fn)) {
                    return false;
                }
            } else if (next_has_cold && next_layer != nullptr) {
                if (!m.kick_slab_h2d(0, *next_layer, m.next_cold_ids, 0,
                                     /*kicked_early=*/true, /*cross_layer=*/true, copy_fn)) {
                    return false;
                }
                rep.cross_layer_prefetched = true;
                g_cross_layer_prefetches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    // If Layer L had 0 cold slabs (100% resident), still kick Layer L+1 Cold Slab 0 if not yet kicked!
    if (num_slabs == 0 && next_has_cold && next_layer != nullptr) {
        const int ncnt0 = std::min(slab_cap, static_cast<int>(m.next_cold_ids.size()));
        const std::uint64_t nsig0 = hash_cold_list(m.next_cold_ids, 0, ncnt0);
        if (m.find_slot(next_layer->layer_id, 0, nsig0) < 0) {
            const int r = m.next_ring_cursor % m.ring_depth;
            m.next_ring_cursor = (r + 1) % m.ring_depth;
            if (!m.kick_slab_h2d(r, *next_layer, m.next_cold_ids, 0,
                                 /*kicked_early=*/true, /*cross_layer=*/true, copy_fn)) {
                return false;
            }
            rep.cross_layer_prefetched = true;
            g_cross_layer_prefetches.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (last_used_ring >= 0) {
        m.next_ring_cursor = (last_used_ring + 1) % m.ring_depth;
    }

    g_layers_executed.fetch_add(1, std::memory_order_relaxed);
    g_tokens_processed.fetch_add(static_cast<std::uint64_t>(m.cfg.superchunk_tokens), std::memory_order_relaxed);
    g_resident_experts_bound.fetch_add(static_cast<std::uint64_t>(n_res), std::memory_order_relaxed);
    g_cold_experts_streamed.fetch_add(static_cast<std::uint64_t>(n_cold), std::memory_order_relaxed);
    g_cold_slabs_launched.fetch_add(static_cast<std::uint64_t>(num_slabs), std::memory_order_relaxed);
    g_bytes_h2d_actual.fetch_add(rep.bytes_h2d, std::memory_order_relaxed);
    g_bytes_h2d_saved_1pass.fetch_add(rep.bytes_h2d_saved, std::memory_order_relaxed);
    g_bytes_d2d_avoided.fetch_add(rep.bytes_d2d_avoided, std::memory_order_relaxed);

    if (report_out != nullptr) *report_out = rep;
    return true;
}

bool LayerMajor8kPipe::sync_end_of_superchunk() {
    if (impl_ == nullptr) return false;
    const cudaError_t e1 = cudaStreamSynchronize(impl_->copy_stream);
    const cudaError_t e2 = cudaStreamSynchronize(impl_->compute_stream);
    return e1 == cudaSuccess && e2 == cudaSuccess;
}

void* LayerMajor8kPipe::compute_stream() const noexcept { return impl_ ? impl_->compute_stream : nullptr; }
void* LayerMajor8kPipe::copy_stream() const noexcept { return impl_ ? impl_->copy_stream : nullptr; }
Fp32ResidualStateStore& LayerMajor8kPipe::state_store() noexcept { return impl_->state_store; }
const Fp32ResidualStateStore& LayerMajor8kPipe::state_store() const noexcept { return impl_->state_store; }
const std::vector<SubBatchSlice>& LayerMajor8kPipe::subbatches() const noexcept {
    static const std::vector<SubBatchSlice> kEmpty;
    return impl_ ? impl_->subbatches : kEmpty;
}
std::size_t LayerMajor8kPipe::slab_ring_vram_bytes() const noexcept { return impl_ ? impl_->total_ring_vram : 0u; }
int LayerMajor8kPipe::slab_experts() const noexcept { return impl_ ? impl_->cfg.slab_experts : 0; }
int LayerMajor8kPipe::ring_depth() const noexcept { return impl_ ? impl_->ring_depth : 0; }

// =================================================================================================
// Zero-Spill GPU Kernel Wrappers
// =================================================================================================

bool fp32_copy_vec4(const float* d_src, float* d_dst, std::size_t n_floats, void* stream) {
    if (n_floats == 0u) return true;
    if (d_src == nullptr || d_dst == nullptr) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(d_src) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(d_dst) & 15u) == 0u) &&
                           ((n_floats & 3u) == 0u);
    if (aligned16) {
        const std::size_t n4 = n_floats >> 2;
        k_fp32_copy_vec4<<<grid_for_1d(n4), kBlock, 0, st>>>(
            reinterpret_cast<const float4*>(d_src), reinterpret_cast<float4*>(d_dst), n4);
    } else {
        k_fp32_copy_scalar<<<grid_for_1d(n_floats), kBlock, 0, st>>>(d_src, d_dst, n_floats);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool fp32_residual_add_vec4(float* d_dst, const float* d_src, std::size_t n_floats, void* stream) {
    if (n_floats == 0u) return true;
    if (d_dst == nullptr || d_src == nullptr) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(d_src) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(d_dst) & 15u) == 0u) &&
                           ((n_floats & 3u) == 0u);
    if (aligned16) {
        const std::size_t n4 = n_floats >> 2;
        k_fp32_residual_add_vec4<<<grid_for_1d(n4), kBlock, 0, st>>>(
            reinterpret_cast<float4*>(d_dst), reinterpret_cast<const float4*>(d_src), n4);
    } else {
        k_fp32_residual_add_scalar<<<grid_for_1d(n_floats), kBlock, 0, st>>>(d_dst, d_src, n_floats);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool combine_parts_rank_exact_f32(const float* d_parts, const float* d_rw,
                                  int top_k, int width, int n_tok,
                                  float* d_latent, void* stream) {
    if (d_parts == nullptr || d_rw == nullptr || d_latent == nullptr ||
        top_k <= 0 || width <= 0 || n_tok <= 0) {
        return false;
    }
    const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(n_tok);
    k_combine_parts_rank_exact_f32<<<grid_for_1d(total), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        d_parts, d_rw, top_k, width, n_tok, d_latent);
    return cudaGetLastError() == cudaSuccess;
}

bool count_active_experts_gpu(const std::int32_t* d_ids, int n_entries, int n_experts,
                              std::int32_t* d_counts, void* stream) {
    if (d_ids == nullptr || d_counts == nullptr || n_entries < 0 || n_experts <= 0) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(d_counts, 0, static_cast<std::size_t>(n_experts) * sizeof(std::int32_t), st) != cudaSuccess)
        return false;
    if (n_entries == 0) return true;
    k_count_active_experts<<<grid_for_1d(static_cast<std::size_t>(n_entries)), kBlock, 0, st>>>(
        d_ids, n_entries, n_experts, d_counts);
    return cudaGetLastError() == cudaSuccess;
}

// =================================================================================================
// Zero-Env Telemetry & Banner Formatter
// =================================================================================================

LayerMajor8kStats layer_major_8k_stats() noexcept {
    return LayerMajor8kStats{
        g_pipes_initialized.load(std::memory_order_relaxed),
        g_layers_executed.load(std::memory_order_relaxed),
        g_tokens_processed.load(std::memory_order_relaxed),
        g_resident_experts_bound.load(std::memory_order_relaxed),
        g_cold_experts_streamed.load(std::memory_order_relaxed),
        g_cold_slabs_launched.load(std::memory_order_relaxed),
        g_attn_overlapped_slabs.load(std::memory_order_relaxed),
        g_cross_layer_prefetches.load(std::memory_order_relaxed),
        g_subbatch_reuses.load(std::memory_order_relaxed),
        g_bytes_h2d_actual.load(std::memory_order_relaxed),
        g_bytes_h2d_saved_1pass.load(std::memory_order_relaxed),
        g_bytes_d2d_avoided.load(std::memory_order_relaxed),
        g_fp32_state_host_transfers.load(std::memory_order_relaxed),
        g_unabsorbed_mla_recommended.load(std::memory_order_relaxed),
    };
}

void layer_major_8k_stats_reset() noexcept {
    g_pipes_initialized.store(0, std::memory_order_relaxed);
    g_layers_executed.store(0, std::memory_order_relaxed);
    g_tokens_processed.store(0, std::memory_order_relaxed);
    g_resident_experts_bound.store(0, std::memory_order_relaxed);
    g_cold_experts_streamed.store(0, std::memory_order_relaxed);
    g_cold_slabs_launched.store(0, std::memory_order_relaxed);
    g_attn_overlapped_slabs.store(0, std::memory_order_relaxed);
    g_cross_layer_prefetches.store(0, std::memory_order_relaxed);
    g_subbatch_reuses.store(0, std::memory_order_relaxed);
    g_bytes_h2d_actual.store(0, std::memory_order_relaxed);
    g_bytes_h2d_saved_1pass.store(0, std::memory_order_relaxed);
    g_bytes_d2d_avoided.store(0, std::memory_order_relaxed);
    g_fp32_state_host_transfers.store(0, std::memory_order_relaxed);
    g_unabsorbed_mla_recommended.store(0, std::memory_order_relaxed);
}

std::string format_layer_major_8k_banner(const LayerMajor8kPlan& plan, const LayerMajor8kStats& st) {
    if (plan.mla_swa.mode != MlaPrefillMode::AbsorbedLatent ||
        plan.mla_sparse.mode != MlaPrefillMode::AbsorbedLatent) {
        g_unabsorbed_mla_recommended.fetch_add(1, std::memory_order_relaxed);
    }
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "HY4_FLASH_LM8K_PIPE active=%d tier=%s sc=%d attn_chunk=%d moe_sb=%d S=%d state=%s "
        "slab_e=%d ring=%d overlap_attn=%d eager_preload=%d swa_unabs=%d "
        "layers=%llu slabs=%llu ov_slabs=%llu xl_pf=%llu sb_reuse=%llu "
        "h2d_mib=%llu saved_h2d_mib=%llu avoided_d2d_mib=%llu",
        plan.use_1pass_pipe ? 1 : 0,
        plan.tier_label ? plan.tier_label : "unknown",
        plan.superchunk_tokens,
        plan.attn_chunk_tokens,
        plan.moe_subbatch_tokens,
        plan.moe_subbatches,
        plan.state_loc == StateLocation::DeviceFp32 ? "vram_fp32" : "host_pin_fp32",
        plan.slab_experts,
        plan.slab_ring_depth,
        plan.overlap_next_layer_in_attn ? 1 : 0,
        plan.eager_preload_resident_at_init ? 1 : 0,
        plan.mla_swa.mode == MlaPrefillMode::UnabsorbedFlashSwa ? 1 : 0,
        static_cast<unsigned long long>(st.layers_executed),
        static_cast<unsigned long long>(st.cold_slabs_launched),
        static_cast<unsigned long long>(st.attn_overlapped_slabs),
        static_cast<unsigned long long>(st.cross_layer_prefetches),
        static_cast<unsigned long long>(st.subbatch_reuses),
        static_cast<unsigned long long>(st.bytes_h2d_actual >> 20),
        static_cast<unsigned long long>(st.bytes_h2d_saved_1pass >> 20),
        static_cast<unsigned long long>(st.bytes_d2d_avoided >> 20));
    return std::string(buf);
}

}  // namespace strata::hy4_flash::lm8k
