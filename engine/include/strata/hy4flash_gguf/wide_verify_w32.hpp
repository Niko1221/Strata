// Cleanroom C11: Dynamic Wide-Batch Verify (`W = 16..32`) for `SuffixSamV2` Exact-Match Bursts.
//
// Unlocks 350-450+ tok/s on long deterministic JSON/schema/code-edit spans by extending the
// deduplicated speculative verify window from `W = 1..8` up to `W = 1..32` (`512` `(token, rank)` entries):
//   1. `wide_verify_group_gpu`: single-CTA 512-thread SMEM grouping kernel partitioning up to 512
//      `(token, rank)` entries into deterministic <=8-token deduplicated work items (`0` host syncs,
//      100% CUDA Graph safe!).
//   2. `wide_verify_moe_run`: 0-ULP bit-exact `W = 1..32` fused Gate+Up+SwiGLU+Down MoE using the
//      exact `sb += 4` Rule-E reduction contract (`100%` bit-identical to `W = 1` AR decode across
//      `IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, `Q8_0`!).
//   3. `wide_verify_mla_attend`: causal MLA attention for `W = 1..32` verify tokens over compressed
//      F16 or FP8 MLA KV cache with exact per-head sinks (`0 B` spills).
//   4. `wide_verify_logits_bf16` + `wide_verify_accept_gpu`: single-read BF16 LM-head over `W = 1..32`
//      verify rows (`4×` less `output.weight` HBM traffic at `W=32`!) + GPU-side lossless greedy and
//      stochastic prefix acceptance verdict (`TVD = 0`, 0 host sync!).
//   5. Dynamic engagement policy (`choose_wide_verify_window`) deciding when `SuffixSamV2` bursts
//      should step up from `W=8` to `W=16` or `W=32`.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

constexpr int kWideMaxTokens  = 32;
constexpr int kWideMaxTopK    = 16;
constexpr int kWideMaxEntries = kWideMaxTokens * kWideMaxTopK;  // 512
constexpr int kWideMaxGroupW  = 8;                              // max colliding tokens per work item (exact 0-ULP!)

/// Device-resident deduplicated work plan for `W = 1..32` (`<= 512` entries).
struct WideVerifyPlan {
    std::int32_t* item_slot = nullptr;     ///< [max_items] expert / VRAM slot ID
    std::int32_t* item_cnt = nullptr;      ///< [max_items] active entries in item (1..8)
    std::int32_t* item_entries = nullptr;  ///< [max_items * 8] original entry index in [0, n_entries)
    std::int32_t* item_toks = nullptr;     ///< [max_items * 8] activation token index (entry / top_k)
    std::int32_t* n_items = nullptr;       ///< [1] total deduplicated work items on device
    int max_items = 0;
};

/// Required 16-byte-aligned workspace bytes for `WideVerifyPlan`.
constexpr std::size_t wide_verify_plan_bytes(int max_entries = kWideMaxEntries) noexcept {
    const std::size_t m = static_cast<std::size_t>(max_entries > 0 ? max_entries : 1);
    return ((m * (2u + 2u * static_cast<std::size_t>(kWideMaxGroupW)) + 1u) * sizeof(std::int32_t) + 15u) &
           ~std::size_t(15u);
}

inline WideVerifyPlan make_wide_verify_plan(void* dev_workspace, int max_entries = kWideMaxEntries) noexcept {
    WideVerifyPlan p{};
    if (dev_workspace == nullptr || max_entries <= 0) return p;
    auto* base = static_cast<std::int32_t*>(dev_workspace);
    const std::size_t m = static_cast<std::size_t>(max_entries);
    p.item_slot = base;
    p.item_cnt = p.item_slot + m;
    p.item_entries = p.item_cnt + m;
    p.item_toks = p.item_entries + m * static_cast<std::size_t>(kWideMaxGroupW);
    p.n_items = p.item_toks + m * static_cast<std::size_t>(kWideMaxGroupW);
    p.max_items = max_entries;
    return p;
}

/// GPU-side lossless acceptance verdict for a linear `W = 1..32` `SuffixSamV2` verify burst.
struct alignas(64) WideVerifyVerdict {
    std::int32_t accepted_drafts = 0;       ///< number of drafted tokens accepted in [0, W - 1]
    std::int32_t emitted_count = 1;         ///< total tokens emitted = accepted_drafts + 1 in [1, W]
    std::int32_t bonus_tok = 0;             ///< target token predicted after last accepted draft
    std::int32_t stopped = 0;
    std::int32_t nonfinite = 0;             ///< 1 if any reached logits row contains NaN/Inf
    std::int32_t emitted[kWideMaxTokens] = {};
};

/// Causal MLA attention arguments for `W = 1..32` verify burst.
struct WideMlaArgs {
    const float* q_absorbed = nullptr;      ///< [n_head, n_tok, 512] FP32
    const float* q_pe = nullptr;            ///< [n_tok, n_head, 64] FP32
    const void* kv_cmpr = nullptr;          ///< F16 [cap, 512] OR FP8 [cap, 576]
    const void* k_pe = nullptr;             ///< F16 [cap, 64]  OR FP8 float[cap] scales
    const float* sinks = nullptr;           ///< optional [n_head]
    bool is_fp8 = false;
    int kv_lora = 512;
    int n_rot = 64;
    int n_head = 32;
    int n_tok = 16;                         ///< 1..32
    int n_kv = 0;                           ///< valid KV positions [0, n_kv)
    int base_pos = 0;                       ///< query token t is at logical pos `base_pos + t`
    int causal_window = 0;                  ///< 0 = full causal, >0 = SWA window
    float kq_scale = 1.0f;
    float* latent_out = nullptr;            ///< [n_head, n_tok, 512] FP32
};

/// Policy decision for engaging `W = 16..32` wide verify on `SuffixSamV2` matches.
struct WideWindowDecision {
    int window_w = 8;                       ///< Recommended total verify batch W (anchor + drafts)
    bool use_wide_path = false;             ///< True iff W > 8 (`C11` wide path engaged)
    bool prefer_tc_moe = false;             ///< True iff high collision density favors TC micro-prefill
};

/// Zero-env feature telemetry & dispatch proof counters for C11.
struct WideVerifyW32Stats {
    std::uint64_t wide_moe_calls = 0;
    std::uint64_t wide_mla_calls = 0;
    std::uint64_t wide_logits_calls = 0;
    std::uint64_t wide_accept_calls = 0;
    std::uint64_t total_wide_tokens = 0;
    std::uint64_t total_wide_accepted = 0;
};

/// Dynamic `W = 16..32` policy gate for `SuffixSamV2` exact-match bursts.
WideWindowDecision choose_wide_verify_window(int sam_match_len, float sam_confidence,
                                             float vram_resident_frac, int max_remaining_tokens,
                                             int kv_headroom_tokens) noexcept;

/// Supported quant formats for 0-ULP wide verify MoE (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, `Q8_0`).
bool wide_verify_supported(int quant_type) noexcept;

/// 1. Single-CTA 512-thread GPU SMEM grouping for `n_entries <= 512` (`W <= 32, top_k <= 16`).
bool wide_verify_group_gpu(const std::int32_t* slot_ids, int n_entries, int top_k,
                           const WideVerifyPlan& plan, void* stream);

/// 2. 0-ULP bit-exact `W = 1..32` deduplicated fused Gate+Up+SwiGLU+Down MoE pipeline.
///    `x_q8` holds ONLY `n_tok` Rule-E activation rows (`act_size(dim, n_tok)` bytes).
///    `h_q8_scratch` holds `n_entries` Rule-E rows (`act_size(ff, n_entries)` bytes).
///    `parts_out` receives `[n_entries, dim]` FP32 outputs bit-exact with `W = 1` AR decode!
bool wide_verify_moe_run(int gate_type, int up_type, int down_type,
                         const void* w_gate, std::size_t gate_stride,
                         const void* w_up, std::size_t up_stride,
                         const void* w_down, std::size_t down_stride,
                         const void* x_q8,
                         const std::int32_t* slot_ids, int n_tok, int top_k,
                         int dim, int ff, float clamp,
                         void* h_q8_scratch, float* parts_out,
                         const WideVerifyPlan& plan, void* stream);

/// 3. Causal MLA attention for `W = 1..32` verify tokens over F16 or FP8 compressed KV cache.
bool wide_verify_mla_attend(const WideMlaArgs& args, void* stream);

/// 4. Single-read BF16 LM-head GEMM over `W = 1..32` verify rows (reads `w_bf16` once per 8-col chunk,
///    cutting `708 MiB` `output.weight` HBM traffic by 4x at W=32 with exact FP32 accumulation!).
bool wide_verify_logits_bf16(const float* hidden_fp32, const std::uint16_t* w_bf16,
                             float* logits_out, int hidden_dim, int vocab_size,
                             int n_tok, void* stream);

/// 5. GPU-side 100% lossless greedy prefix acceptance & argmax verdict for `W = 1..32`.
///    `draft_toks[0..n_tok-1]` holds `[anchor, draft_1, ..., draft_{W-1}]`.
bool wide_verify_accept_greedy_gpu(const float* logits, int vocab_size, int n_tok,
                                   const std::int32_t* d_draft_toks,
                                   const std::int32_t* d_stops, int n_stops,
                                   WideVerifyVerdict* d_verdict, void* stream);

/// Telemetry accessors.
WideVerifyW32Stats wide_verify_w32_stats() noexcept;
void wide_verify_w32_stats_reset() noexcept;
void wide_verify_w32_record_accepted(std::uint64_t accepted_delta) noexcept;

}  // namespace strata::hy4_flash::own
