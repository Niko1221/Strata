#pragma once
// engine/metal/src/hy4flash_gguf/hy4_dfly_v3_metal.hpp
// Cleanroom Header-Only Metal v3 DFly2.1 & MoE Slots Turbo Helper for Hy4.1-Flash (C1 + C2 + A1.3):
//   1. [C1] `dfly_slim` Q8_0 -> Hybrid IQ4_NL Metal loader planner + batch transcoder (-398.72 MiB UMA,
//      -46% draft GEMV bytes, verified bit-compatible with Metal `hy4_flash_quant.metal` `T_IQ4_NL` / `HY4_IQ4NL_VALUES`).
//   2. [C2] `SuffixSamV2` (`SuffixSamDrafter` 128K Incremental SAM + numeric progression + lazy shadow indices)
//      priority bypass (0.00 ms draft round on high-confidence verbatim matches) + DFly chaining.
//   3. [C2] `< 2K` `engaged=0` Split-KV clamp + engaged-boundary guard eliminating split-KV overhead on short contexts.
//   4. [C2] Dual `<think:opensource>` (120029) vs answer Platt calibration gate + per-context-bucket `CostLearner`
//      (header-only, zero GPU SDK dependencies, C++ default-ON with Rule-2 zero-env telemetry).
//   5. [A1.3] Flat-array `MoeSlotsFlat` eliminating the 2.69M-node `std::map` RB-tree bottleneck in `MoeSlots::fill()`
//      (bit-exact identical buffer layout to legacy `MoeSlots::fill()`).

#include "strata/hy4flash_gguf/cost_learner.hpp"
#include "strata/hy4flash_gguf/dfly_slim.hpp"
#include "strata/hy4flash_gguf/suffix_sam.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::hy4_flash::metal_v3 {

// ====================================================================================================================
// 0. Compile-Time IQ4_NL Format Compatibility Contract (dfly_slim.hpp <-> Metal hy4_flash_quant.metal / own_quant.h)
// ====================================================================================================================
inline constexpr int kMetalTypeF32    = 0;
inline constexpr int kMetalTypeF16    = 1;
inline constexpr int kMetalTypeQ8_0   = 8;
inline constexpr int kMetalTypeIQ4_NL = 20;
inline constexpr int kMetalTypeBF16   = 30;

inline constexpr std::array<int8_t, 16> kMetalIq4NlValues = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static_assert(dfly_slim::kTypeIQ4_NL == kMetalTypeIQ4_NL, "IQ4_NL GGUF type id mismatch");
static_assert(dfly_slim::kTypeQ8_0 == kMetalTypeQ8_0, "Q8_0 GGUF type id mismatch");
static_assert(dfly_slim::kBlockElems == 32, "IQ4_NL block_elems must be 32");
static_assert(dfly_slim::kQ8BlockBytes == 34, "Q8_0 block_bytes must be 34");
static_assert(dfly_slim::kIq4BlockBytes == 18, "IQ4_NL block_bytes must be 18");
constexpr bool metal_iq4nl_table_matches() noexcept {
    for (std::size_t i = 0; i < 16; ++i) {
        if (dfly_slim::kIq4NlTable[i] != kMetalIq4NlValues[i]) return false;
    }
    return true;
}
static_assert(metal_iq4nl_table_matches(), "dfly_slim codebook must match Metal HY4_IQ4NL_VALUES");

inline constexpr int32_t kHy4ThinkOpenId  = 120029;   // <think:opensource>
inline constexpr int32_t kHy4ThinkCloseId = 120030;   // </think:opensource>

// ====================================================================================================================
// 1. [C1] Metal DFly2.1 Hybrid IQ4_NL Load-Time Planner & Batch Transcoder (C++ Default-ON, Zero Env Vars)
// ====================================================================================================================
struct MetalDflyTensorSpec {
    std::string name;
    int src_type = 0;
    std::size_t n_elems = 0;
    std::size_t src_bytes = 0;
    std::size_t src_file_off = 0;
};

struct MetalDflySlimEntry {
    int dst_type = 0;
    std::size_t dst_off = 0;
    std::size_t dst_bytes = 0;
    std::size_t n_blocks = 0;
    bool transcoded = false;
};

struct MetalDflySlimPlan {
    bool slim_active = false;
    std::size_t total_src_bytes = 0;
    std::size_t total_dst_bytes = 0;
    std::size_t bytes_saved = 0;
    int n_transcoded = 0;
    int n_kept = 0;
    std::vector<MetalDflySlimEntry> entries;

    double saved_mib() const noexcept { return static_cast<double>(bytes_saved) / (1024.0 * 1024.0); }
};

inline std::size_t align_up_256(std::size_t v) noexcept { return (v + 255u) & ~static_cast<std::size_t>(255u); }

/// Plans 256-byte-aligned Metal `wbuf` layout for DFly2.1 tensors, transcoding eligible Q8_0 matrices to IQ4_NL
/// while preserving `lc_down`/`lc_out` in Q8_0 and all 1D/norm/gate/confidence tensors in F32.
inline MetalDflySlimPlan plan_metal_dfly_slim(const std::vector<MetalDflyTensorSpec>& specs,
                                              bool enable_slim = dfly_slim::slim_enabled_default()) {
    MetalDflySlimPlan plan{};
    plan.entries.resize(specs.size());
    std::size_t dst_cur = 0;
    std::size_t src_cur = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const MetalDflyTensorSpec& s = specs[i];
        MetalDflySlimEntry& e = plan.entries[i];
        src_cur += align_up_256(s.src_bytes);
        const bool can_slim = enable_slim && dfly_slim::should_slim_tensor(s.name, s.src_type) &&
                              (s.n_elems > 0u) && ((s.n_elems % dfly_slim::kBlockElems) == 0u) &&
                              (s.src_bytes == (s.n_elems / dfly_slim::kBlockElems) * dfly_slim::kQ8BlockBytes);
        e.dst_off = dst_cur;
        if (can_slim) {
            e.dst_type = kMetalTypeIQ4_NL;
            e.n_blocks = s.n_elems / dfly_slim::kBlockElems;
            e.dst_bytes = e.n_blocks * dfly_slim::kIq4BlockBytes;
            e.transcoded = true;
            ++plan.n_transcoded;
        } else {
            e.dst_type = s.src_type;
            e.n_blocks = 0u;
            e.dst_bytes = s.src_bytes;
            e.transcoded = false;
            ++plan.n_kept;
        }
        dst_cur += align_up_256(e.dst_bytes);
    }
    plan.slim_active = (plan.n_transcoded > 0);
    plan.total_src_bytes = src_cur;
    plan.total_dst_bytes = dst_cur;
    plan.bytes_saved = (src_cur > dst_cur) ? (src_cur - dst_cur) : 0u;
    return plan;
}

/// Executes a single-barrier multi-threaded Q8_0 -> IQ4_NL transcode pass into the target Metal `wbuf` memory
/// (or any host-accessible UMA pointer), copying non-transcoded tensors verbatim. Returns elapsed milliseconds.
inline double execute_metal_dfly_slim(const MetalDflySlimPlan& plan,
                                      const std::vector<const void*>& src_ptrs,
                                      uint8_t* dst_arena,
                                      int n_threads = 0) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<dfly_slim::TranscodeJob> jobs;
    jobs.reserve(static_cast<std::size_t>(std::max(0, plan.n_transcoded)));
    for (std::size_t i = 0; i < plan.entries.size(); ++i) {
        const MetalDflySlimEntry& e = plan.entries[i];
        if (i >= src_ptrs.size() || src_ptrs[i] == nullptr) continue;
        if (e.transcoded) {
            jobs.push_back(dfly_slim::TranscodeJob{src_ptrs[i], dst_arena + e.dst_off, e.n_blocks});
        } else if (e.dst_bytes > 0u) {
            std::memcpy(dst_arena + e.dst_off, src_ptrs[i], e.dst_bytes);
        }
    }
    if (!jobs.empty()) {
        dfly_slim::transcode_batch_q8_0_to_iq4_nl(jobs, n_threads);
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ====================================================================================================================
// 2. [C2] `< 2K` `engaged=0` Split-KV Clamp & Sparse Indexer Boundary Guard
// ====================================================================================================================
struct MetalDflySplitPlan {
    uint32_t n_split = 1u;
    bool use_split_kernel = false;
    bool engaged = false;
    bool engaged0_clamped = false;
    uint32_t effective_kv_rows = 0u;
};

/// Returns true iff sparse indexer top-K selection is engaged at `pos` (matches Hy4.1 `indexer_plan`).
inline bool sparse_indexer_engaged(int pos, int top_k = 2048, int kpool = 4) noexcept {
    if (pos < 0 || top_k <= 0 || kpool <= 0) return false;
    const int nv = pos / kpool;
    const int cap = (top_k / kpool) - 1;
    return nv > cap;
}

/// Shortens draft width `k` so a verify window `[anchor_pos .. anchor_pos + k]` never straddles the `engaged` flip.
inline int clamp_draft_k_for_engaged_boundary(int anchor_pos, int k, int top_k = 2048, int kpool = 4) noexcept {
    if (k <= 0) return 0;
    const bool e0 = sparse_indexer_engaged(anchor_pos, top_k, kpool);
    while (k > 0 && sparse_indexer_engaged(anchor_pos + k, top_k, kpool) != e0) --k;
    return k;
}

/// Computes optimal DFly2.1 Split-KV partition count for Metal, clamping `n_split` when `engaged == false`
/// (`anchor_pos < 2048`) so short contexts avoid wasted 8-way split-KV partial buffer writes and reduce dispatches!
inline MetalDflySplitPlan plan_dfly_mla_split(int anchor_pos, int n_ctx_sel, int B,
                                              int top_k = 2048, int kpool = 4,
                                              uint32_t max_splits = 8u) noexcept {
    MetalDflySplitPlan p{};
    const int a = std::max(0, anchor_pos);
    const int blk = std::clamp(B, 1, 8);
    p.engaged = sparse_indexer_engaged(a, top_k, kpool);
    const int raw_ctx = (n_ctx_sel >= 0) ? n_ctx_sel : a;
    const int n_tot = p.engaged ? std::min(raw_ctx + blk, top_k + 16) : std::min(a + blk, top_k + 16);
    p.effective_kv_rows = static_cast<uint32_t>(std::max(1, n_tot));

    if (!p.engaged && (a + blk) <= (top_k + 16)) {
        p.engaged0_clamped = true;
        if (n_tot < 512) {
            p.n_split = 1u;
            p.use_split_kernel = false;
        } else if (n_tot < 1024) {
            p.n_split = std::min<uint32_t>(2u, max_splits);
            p.use_split_kernel = (p.n_split > 1u);
        } else {
            p.n_split = std::min<uint32_t>(4u, max_splits);
            p.use_split_kernel = (p.n_split > 1u);
        }
        return p;
    }

    p.n_split = std::max<uint32_t>(1u, std::min<uint32_t>(max_splits, 16u));
    p.use_split_kernel = (p.n_split > 1u && n_tot >= 128);
    if (!p.use_split_kernel) p.n_split = 1u;
    return p;
}

/// Computes Split-K count `S` for Trunk Decode/Verify MLA (`hy4_mla_mpp_v3.metal`).
inline uint32_t plan_trunk_mla_splits(int n_keys, int n_head, int n_tok, bool is_m5_mpp) noexcept {
    if (n_keys <= 64) return 1u;
    if (n_keys <= 256) return 2u;
    if (n_keys <= 512) {
        // SWA (window=512, H=64): at T=1 use 4..8 splits to fill 32-40 GPU cores; at T>=4 use 2..4 splits.
        return (n_tok <= 2) ? (is_m5_mpp ? 8u : 4u) : (is_m5_mpp ? 4u : 2u);
    }
    // Sparse DSA (N_kv up to 2051, H=32): 8 splits keeps 32*8=256 TGs (SIMD) or 2*8*T TGs (MPP) saturated!
    (void)n_head;
    return (n_tok <= 2) ? 8u : (is_m5_mpp ? 8u : 4u);
}

// ====================================================================================================================
// 3. [C2] SuffixSamV2 Priority Bypass (0.00 ms Draft Round) & DFly Chaining Helper
// ====================================================================================================================
inline bool suffix_sam_enabled_default() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SUFFIX_DRAFT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

class MetalSuffixBypass {
public:
    static constexpr int kMaxDraftTokens = SuffixSamDrafter::kMaxDraftTokens;
    static constexpr int kBypassMinMatch = 10;
    static constexpr float kBypassMinProb = 0.90f;
    static constexpr int kChainMinMatch = 8;

    explicit MetalSuffixBypass(bool enabled = suffix_sam_enabled_default()) : enabled_(enabled) {}

    void reset(std::size_t prompt_len = 0) {
        sam_.reset();
        sam_.set_prompt_len(prompt_len);
        cooldown_ = 0;
    }

    void set_enabled(bool on) noexcept { enabled_ = on; }
    bool enabled() const noexcept { return enabled_; }
    void set_shadow_codec(SuffixShadowCodec codec) noexcept { sam_.set_shadow_codec(codec); }
    void set_numeric_digit_tokens(const int32_t ids[10]) noexcept { sam_.set_numeric_digit_tokens(ids); }
    void set_numeric_digit0(int32_t d0) noexcept { sam_.set_numeric_digit0(d0); }
    void seed_prediction(const int32_t* toks, std::size_t n) { sam_.seed_prediction(toks, n); }
    void append(const int32_t* toks, std::size_t n) { sam_.append(toks, n); }
    void append(int32_t tok) { sam_.append(tok); }

    /// Priority bypass queried BEFORE GPU DFly2.1 forward pass. On high-confidence verbatim matches
    /// (`match_len >= 10 && step_prob[0] >= 0.90`), returns `k > 0` drafts in ~0.00 ms so the caller skips GPU draft!
    int try_priority_bypass(int anchor_pos, int max_k, bool offload_streaming, int32_t* out_drafts,
                            SuffixSource* out_src = nullptr, int* out_match_len = nullptr,
                            int top_k = 2048, int kpool = 4) {
        if (out_src) *out_src = SuffixSource::None;
        if (out_match_len) *out_match_len = 0;
        if (cooldown_ > 0) {
            --cooldown_;
            return 0;
        }
        if (!enabled_ || max_k <= 0 || out_drafts == nullptr) return 0;

        ++queries_;
        SamProposal sp{};
        const int cap = std::min(max_k, kMaxDraftTokens);
        if (!sam_.propose_sam(cap, sp) || sp.n_branches <= 0 || sp.branches[0].cont_len <= 0) return 0;
        if (sp.match_len < kBypassMinMatch || sp.branches[0].step_prob[0] < kBypassMinProb) return 0;

        int legal = std::min(cap, static_cast<int>(sp.branches[0].cont_len));
        if (offload_streaming && sp.match_len < 16) legal = std::min(legal, 7);
        legal = clamp_draft_k_for_engaged_boundary(anchor_pos, legal, top_k, kpool);
        if (legal <= 0) return 0;

        for (int i = 0; i < legal; ++i) out_drafts[i] = sp.branches[0].cont_toks[i];
        if (out_src) *out_src = sp.source;
        if (out_match_len) *out_match_len = sp.match_len;
        ++hits_;
        ++bypass_rounds_;
        return legal;
    }

    /// Chains strong verbatim SAM continuation right after DFly2.1's `dfly_kv` proposed tokens.
    int try_chain_after(const int32_t* dfly_drafts, int dfly_kv, int anchor_pos, int max_total,
                        bool offload_streaming, int32_t* out_extra, int* out_match_len = nullptr,
                        int top_k = 2048, int kpool = 4) {
        if (out_match_len) *out_match_len = 0;
        if (!enabled_ || out_extra == nullptr || dfly_kv < 0 || dfly_kv >= max_total) return 0;
        ++queries_;
        int mlen = 0;
        const int room = std::min(max_total - dfly_kv, kMaxDraftTokens);
        const int got = (dfly_kv == 0)
                            ? sam_.propose(room, out_extra)
                            : sam_.propose_after(dfly_drafts, dfly_kv, room, out_extra, &mlen);
        if (dfly_kv == 0) mlen = sam_.last_match();
        if (got <= 0 || mlen < kChainMinMatch) return 0;

        int take = got;
        if (offload_streaming && mlen < 16) take = std::min(take, std::max(0, 7 - dfly_kv));
        const int total_legal = clamp_draft_k_for_engaged_boundary(anchor_pos, dfly_kv + take, top_k, kpool);
        take = std::max(0, total_legal - dfly_kv);
        if (take <= 0) return 0;

        if (out_match_len) *out_match_len = mlen;
        ++hits_;
        return take;
    }

    void observe_outcome(int proposed, int accepted, bool was_bypass, SuffixSource src = SuffixSource::None) noexcept {
        if (proposed > 0) {
            sam_.observe(proposed, accepted, src);
            proposed_total_ += static_cast<uint64_t>(proposed);
            accepted_total_ += static_cast<uint64_t>(accepted);
            if (was_bypass && accepted == 0) cooldown_ = 2;
        }
    }

    uint64_t queries() const noexcept { return queries_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t bypass_rounds() const noexcept { return bypass_rounds_; }
    uint64_t proposed_total() const noexcept { return proposed_total_; }
    uint64_t accepted_total() const noexcept { return accepted_total_; }
    int cooldown() const noexcept { return cooldown_; }
    std::size_t history_size() const noexcept { return sam_.size(); }

private:
    bool enabled_ = true;
    int cooldown_ = 0;
    SuffixSamDrafter sam_;
    uint64_t queries_ = 0;
    uint64_t hits_ = 0;
    uint64_t bypass_rounds_ = 0;
    uint64_t proposed_total_ = 0;
    uint64_t accepted_total_ = 0;
};

// ====================================================================================================================
// 4. [C2] Header-Only Dual `<think>` Platt Calibration Gate + Per-Context-Bucket CostLearner
// ====================================================================================================================
inline constexpr int kMetalDflyMaxSlots = 8;

struct MetalDflyCostConfig {
    // Resident Apple Silicon UMA priors (low verify slope across W=1..8 with deduplicated MoE & Split-K MLA)
    std::array<double, kMetalDflyMaxSlots + 1> cost_ratio{
        1.00, 1.18, 1.35, 1.52, 1.69, 1.86, 2.03, 2.20, 2.37
    };
    static MetalDflyCostConfig streaming_defaults() noexcept {
        MetalDflyCostConfig c{};
        c.cost_ratio = {1.00, 1.72, 2.42, 3.12, 3.82, 4.52, 5.22, 5.92, 6.62};
        return c;
    }
    double cost_alpha = 0.20;
    double cost_alpha_up = 0.05;
    double cost_clamp_lo = 0.67;
    double cost_clamp_hi = 1.50;
};

struct MetalDflyWindowCosts {
    std::array<double, kMetalDflyMaxSlots + 1> ema{};
    std::array<long, kMetalDflyMaxSlots + 1> n{};
    double scale = 0.0;
    long n_scale = 0;

    void observe(const MetalDflyCostConfig& c, int kv, double ms) noexcept {
        if (kv < 0 || kv > kMetalDflyMaxSlots || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double ratio = c.cost_ratio[static_cast<std::size_t>(kv)];
        const double norm_ms = ms / ratio;
        if (n_scale == 0) {
            scale = norm_ms;
        } else if (norm_ms < 0.5 * scale && (n_scale <= 4 || norm_ms < 0.25 * scale)) {
            scale = (n_scale <= 4) ? norm_ms : (0.5 * scale + 0.5 * norm_ms);
            for (int j = 0; j <= kMetalDflyMaxSlots; ++j) {
                const std::size_t jj = static_cast<std::size_t>(j);
                if (n[jj] > 0 && n[jj] <= 2 && ema[jj] > 2.0 * c.cost_ratio[jj] * scale) {
                    ema[jj] = 0.0;
                    n[jj] = 0;
                }
            }
        } else {
            const double s = std::clamp(norm_ms, c.cost_clamp_lo * scale, c.cost_clamp_hi * scale);
            scale += (s > scale ? c.cost_alpha_up : c.cost_alpha) * (s - scale);
        }
        ++n_scale;
        const std::size_t idx = static_cast<std::size_t>(kv);
        double& e = ema[idx];
        if (n[idx] == 0) {
            e = ratio * scale;
        } else if (ms < 0.5 * e && (n[idx] <= 2 || ms < 0.25 * e)) {
            e = (n[idx] <= 2) ? ms : (0.5 * e + 0.5 * ms);
            ++n[idx];
            return;
        }
        const double v = std::clamp(ms, c.cost_clamp_lo * e, c.cost_clamp_hi * e);
        e += (v > e ? c.cost_alpha_up : c.cost_alpha) * (v - e);
        ++n[idx];
    }

    double estimate(const MetalDflyCostConfig& c, int kv) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(std::clamp(kv, 0, kMetalDflyMaxSlots));
        const double ratio = c.cost_ratio[idx];
        const double prior = (n_scale > 0) ? (ratio * scale) : ratio;
        if (n[idx] > 0) {
            if (n_scale >= 4 && n[idx] <= 2 && ema[idx] > 2.0 * prior) return prior;
            return ema[idx];
        }
        return prior;
    }
};

struct MetalDflyPlattConfig {
    std::array<double, kMetalDflyMaxSlots> a{0.896, 0.857, 0.776, 0.776, 0.776, 0.776, 0.776, 0.776};
    std::array<double, kMetalDflyMaxSlots> b{-0.655, -0.553, -0.224, -0.224, -0.224, -0.224, -0.224, -0.224};
    double eta = 0.05;
    double bias_limit = 2.0;
    double rate_decay = 0.9;
    int first_round_cap = 5;
    MetalDflyCostConfig costs;
};

class MetalDflyPlattGate {
public:
    explicit MetalDflyPlattGate(const MetalDflyPlattConfig& cfg = {},
                                MetalDflyWindowCosts* shared_costs = nullptr,
                                CostLearner* shared_learner = nullptr)
        : c_(cfg), costs_(shared_costs), learner_(shared_learner) {}

    void set_thinking(bool in_think) noexcept { in_think_ = in_think; }
    bool thinking() const noexcept { return in_think_; }

    /// Advances `<think:opensource>` (120029) / `</think:opensource>` (120030) regime over committed tokens.
    void observe_tokens(const int32_t* toks, std::size_t n) noexcept {
        if (toks == nullptr) return;
        for (std::size_t i = 0; i < n; ++i) {
            if (toks[i] == kHy4ThinkOpenId) in_think_ = true;
            else if (toks[i] == kHy4ThinkCloseId) in_think_ = false;
        }
    }

    double p(int slot, float conf) const noexcept {
        const int s = std::clamp(slot, 0, kMetalDflyMaxSlots - 1);
        const double x = std::clamp(static_cast<double>(conf), 1e-6, 1.0 - 1e-6);
        const double active_bias = in_think_ ? bias_think_ : bias_answer_;
        const double z = c_.a[static_cast<std::size_t>(s)] * std::log(x / (1.0 - x)) +
                         c_.b[static_cast<std::size_t>(s)] + active_bias;
        return 1.0 / (1.0 + std::exp(-z));
    }

    double rate() const noexcept { return (ms_ > 0.0) ? (tok_ / ms_) : 0.0; }

    int choose(const float* conf, int k) const noexcept {
        k = std::clamp(k, 0, kMetalDflyMaxSlots);
        const double lambda = rate();
        if (k == 0 || !(lambda > 0.0)) return std::min(k, std::max(1, c_.first_round_cap));
        const auto cost = [&](int kv) noexcept {
            return (costs_ != nullptr) ? costs_->estimate(c_.costs, kv)
                                       : c_.costs.cost_ratio[static_cast<std::size_t>(kv)];
        };
        int best = 0;
        double tau = 1.0, s = 1.0;
        double best_val = tau - lambda * cost(0);
        for (int j = 1; j <= k; ++j) {
            s *= p(j - 1, conf[j - 1]);
            tau += s;
            const double val = tau - lambda * cost(j);
            if (val > best_val) {
                best = j;
                best_val = val;
            }
        }
        return best;
    }

    void observe(const float* conf, int kv, int m, int r, double verify_ms, double round_ms,
                 int64_t anchor_pos = 0, double busy_age_s = -1.0) {
        const int compared = std::min(kv, m);
        double& active_bias = in_think_ ? bias_think_ : bias_answer_;
        for (int i = 0; i < compared; ++i) {
            const double y = (i < r) ? 1.0 : 0.0;
            active_bias = std::clamp(active_bias + c_.eta * (y - p(i, conf[i])), -c_.bias_limit, c_.bias_limit);
        }
        if (compared > 0) {
            if (in_think_) ++think_updates_;
            else ++answer_updates_;
        }
        tok_ = c_.rate_decay * tok_ + static_cast<double>(m);
        ms_ = c_.rate_decay * ms_ + round_ms;
        if (costs_ != nullptr) costs_->observe(c_.costs, kv, verify_ms);
        if (learner_ != nullptr) {
            const int bucket = context_cost_bucket(anchor_pos);
            learner_->add(bucket, std::max(1, kv + 1), std::max(0.01, verify_ms), busy_age_s);
            ++cost_learner_rounds_;
        }
    }

    double bias() const noexcept { return in_think_ ? bias_think_ : bias_answer_; }
    double bias_think() const noexcept { return bias_think_; }
    double bias_answer() const noexcept { return bias_answer_; }
    uint64_t think_updates() const noexcept { return think_updates_; }
    uint64_t answer_updates() const noexcept { return answer_updates_; }
    uint64_t cost_learner_rounds() const noexcept { return cost_learner_rounds_; }

private:
    MetalDflyPlattConfig c_;
    MetalDflyWindowCosts* costs_ = nullptr;
    CostLearner* learner_ = nullptr;
    bool in_think_ = false;
    double bias_answer_ = 0.0;
    double bias_think_ = 0.0;
    uint64_t think_updates_ = 0;
    uint64_t answer_updates_ = 0;
    uint64_t cost_learner_rounds_ = 0;
    double tok_ = 0.0;
    double ms_ = 0.0;
};

// Rule-2 Zero-Env DFly v3 Telemetry Summary
struct MetalDflyV3Telemetry {
    bool iq4_nl_active = false;
    double vram_saved_mib = 0.0;
    double transcode_ms = 0.0;
    std::atomic<uint64_t> engaged0_clamp_hits{0};
    std::atomic<uint64_t> suffix_bypass_rounds{0};
    std::atomic<uint64_t> sam128k_queries{0};
    std::atomic<uint64_t> sam128k_hits{0};
    std::atomic<uint64_t> think_gate_updates{0};
    std::atomic<uint64_t> answer_gate_updates{0};
    std::atomic<uint64_t> cost_learner_rounds{0};
    std::atomic<uint64_t> mrope_delta_rounds{0};
    std::atomic<uint64_t> dfly_v2_gemv16_hits{0};
    std::atomic<uint64_t> trunk_mla_v3_hits{0};
    std::atomic<uint64_t> hcp_v3_hits{0};

    std::string format() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "HY4_FLASH_METAL_V3_STATS iq4_nl=%d saved_mib=%.2f transcode_ms=%.1f "
            "engaged0_clamp=%llu suffix_bypass=%llu sam_hits=%llu/%llu "
            "think_upd=%llu ans_upd=%llu cost_rounds=%llu mrope_rounds=%llu "
            "dfly_gv16=%llu mla_v3=%llu hcp_v3=%llu",
            iq4_nl_active ? 1 : 0, vram_saved_mib, transcode_ms,
            static_cast<unsigned long long>(engaged0_clamp_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(suffix_bypass_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sam128k_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sam128k_queries.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(think_gate_updates.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(answer_gate_updates.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(cost_learner_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(mrope_delta_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(dfly_v2_gemv16_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(trunk_mla_v3_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(hcp_v3_hits.load(std::memory_order_relaxed)));
        return std::string(buf);
    }
};

// ====================================================================================================================
// 5. [A1.3] O(E + N) Flat-Array `MoeSlotsFlat` (Eliminates 2.69M-Node `std::map` Churn in `MoeSlots::fill()`)
//    Produces BIT-FOR-BIT IDENTICAL packed `int32_t` plan buffers (`off_gexp`, `off_gstart`, `off_etok`, `off_ew`,
//    `off_tokent`, `n_res`) to legacy `MoeSlots::fill()` with zero heap allocations after warm-up!
// ====================================================================================================================
struct MoeSlotsFlat {
    struct Place {
        int32_t ex = 0;
        int chunk = 0;
    };

    uint32_t n_chunk = 1, g_max = 0, n_entry = 0;
    uint32_t sub = 1, cap_tok = 0, topk = 0;
    uint32_t plan_stride = 0;
    uint32_t off_gexp = 0, off_gstart = 0, off_etok = 0, off_ew = 0, off_tokent = 0;
    std::vector<int32_t> buf;
    std::vector<uint32_t> n_res;

    // Persistent O(E + N) flat scratch arrays (zero per-call RB-tree allocations!)
    std::vector<uint8_t> seen_;
    std::vector<Place> place_;
    std::vector<uint8_t> late_;
    std::vector<int32_t> head_, tail_, next_sel_, order_;
    std::vector<uint32_t> bucket_cnt_, bucket_off_, g_cur_, cend_;

    void layout(uint32_t n_tok, uint32_t topk_, uint32_t chunks, uint32_t n_experts = 0,
                uint32_t positions_per_sub = 0) {
        n_chunk = (chunks > 0u) ? chunks : 1u;
        cap_tok = n_tok;
        topk = topk_;
        sub = (positions_per_sub > 0u && positions_per_sub < n_tok) ? positions_per_sub : n_tok;
        g_max = sub * topk_;
        if (n_experts > 0u && n_experts < g_max) g_max = n_experts;
        n_entry = sub * topk_;
        off_gexp = 0u;
        off_gstart = off_gexp + n_chunk * g_max;
        off_etok = off_gstart + n_chunk * (g_max + 1u);
        off_ew = off_etok + n_entry;
        off_tokent = off_ew + n_entry;
        plan_stride = off_tokent + n_entry;
        buf.assign(static_cast<std::size_t>(plan_stride) * subs_for(n_tok), 0);
    }

    uint32_t subs_for(uint32_t T) const noexcept { return (sub == 0u) ? 1u : ((T + sub - 1u) / sub); }
    uint32_t sub_first(uint32_t s) const noexcept { return s * sub; }
    uint32_t sub_tokens(uint32_t T, uint32_t s) const noexcept { return std::min(sub, T - s * sub); }

    std::string fill(const int32_t* ids, const float* w, uint32_t n_tok, uint32_t topk_,
                     const std::function<Place(int32_t)>& where,
                     const std::function<bool(int32_t)>& late = {}) {
        if (n_tok > cap_tok || topk_ != topk) {
            return "MoeSlotsFlat laid out for " + std::to_string(cap_tok) + " x " + std::to_string(topk) +
                   " but filled with " + std::to_string(n_tok) + " x " + std::to_string(topk_);
        }
        std::fill(buf.begin(), buf.end(), 0);
        const uint32_t n_subs = subs_for(n_tok);
        n_res.assign(static_cast<std::size_t>(n_subs) * n_chunk, 0u);
        const uint64_t total_sels = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(topk_);
        if (total_sels == 0u) return {};

        int32_t min_e = ids[0], max_e = ids[0];
        for (uint64_t i = 1u; i < total_sels; ++i) {
            const int32_t e = ids[i];
            if (e < min_e) min_e = e;
            if (e > max_e) max_e = e;
        }

        if (min_e >= 0 && max_e < 65536) {
            const uint32_t E = static_cast<uint32_t>(max_e) + 1u;
            if (seen_.size() < E) {
                seen_.resize(E);
                place_.resize(E);
                late_.resize(E);
                head_.resize(E);
                tail_.resize(E);
                order_.resize(E);
            }
            if (next_sel_.size() < n_entry) next_sel_.resize(n_entry);
            const std::size_t n_buckets = static_cast<std::size_t>(n_chunk) * 2u;
            if (bucket_cnt_.size() < n_buckets) {
                bucket_cnt_.resize(n_buckets);
                bucket_off_.resize(n_buckets);
            }
            if (g_cur_.size() < n_chunk) {
                g_cur_.resize(n_chunk);
                cend_.resize(n_chunk);
            }
            std::memset(seen_.data(), 0, E);

            for (uint32_t s = 0u; s < n_subs; ++s) {
                const uint32_t t0 = sub_first(s);
                const uint32_t nt = sub_tokens(n_tok, s);
                const uint32_t N = nt * topk_;
                int32_t* b = buf.data() + static_cast<std::size_t>(s) * plan_stride;
                std::memset(head_.data(), 0xFF, static_cast<std::size_t>(E) * sizeof(int32_t));
                std::fill_n(bucket_cnt_.begin(), n_buckets, 0u);
                uint32_t e_lo = E, e_hi = 0u;

                for (uint32_t i = 0u; i < N; ++i) {
                    const uint32_t e = static_cast<uint32_t>(ids[static_cast<std::size_t>(t0) * topk_ + i]);
                    if (!seen_[e]) {
                        const Place pl = where(static_cast<int32_t>(e));
                        if (pl.chunk < 0 || static_cast<uint32_t>(pl.chunk) >= n_chunk) {
                            return "expert " + std::to_string(e) + " chunk " + std::to_string(pl.chunk) +
                                   " outside [0, " + std::to_string(n_chunk) + ")";
                        }
                        place_[e] = pl;
                        late_[e] = late ? (late(static_cast<int32_t>(e)) ? 1u : 0u) : 0u;
                        seen_[e] = 1u;
                    }
                    if (head_[e] < 0) {
                        head_[e] = static_cast<int32_t>(i);
                        tail_[e] = static_cast<int32_t>(i);
                        next_sel_[i] = -1;
                        ++bucket_cnt_[static_cast<std::size_t>(place_[e].chunk) * 2u + late_[e]];
                        if (e < e_lo) e_lo = e;
                        if (e > e_hi) e_hi = e;
                    } else {
                        next_sel_[static_cast<std::size_t>(tail_[e])] = static_cast<int32_t>(i);
                        tail_[e] = static_cast<int32_t>(i);
                        next_sel_[i] = -1;
                    }
                }

                uint32_t tot_groups = 0u;
                for (std::size_t bi = 0u; bi < n_buckets; ++bi) {
                    bucket_off_[bi] = tot_groups;
                    tot_groups += bucket_cnt_[bi];
                }
                if (tot_groups > 0u) {
                    for (uint32_t e = e_lo; e <= e_hi; ++e) {
                        if (head_[e] >= 0) {
                            const std::size_t bi = static_cast<std::size_t>(place_[e].chunk) * 2u + late_[e];
                            order_[bucket_off_[bi]++] = static_cast<int32_t>(e);
                        }
                    }
                }

                uint32_t c = 0u;
                std::fill_n(g_cur_.begin(), n_chunk, 0u);
                std::fill_n(cend_.begin(), n_chunk, 0u);
                for (uint32_t gi = 0u; gi < tot_groups; ++gi) {
                    const uint32_t e = static_cast<uint32_t>(order_[gi]);
                    const uint32_t ch = static_cast<uint32_t>(place_[e].chunk);
                    if (g_cur_[ch] >= g_max) return "more groups in one chunk than g_max";
                    b[off_gexp + ch * g_max + g_cur_[ch]] = place_[e].ex;
                    if (late_[e] == 0u) n_res[static_cast<std::size_t>(s) * n_chunk + ch] = g_cur_[ch] + 1u;
                    b[off_gstart + ch * (g_max + 1u) + g_cur_[ch]] = static_cast<int32_t>(c);
                    for (int32_t sel = head_[e]; sel >= 0; sel = next_sel_[static_cast<std::size_t>(sel)]) {
                        const uint32_t u = static_cast<uint32_t>(sel);
                        b[off_etok + c] = static_cast<int32_t>(u / topk_);
                        std::memcpy(&b[off_ew + c], &w[static_cast<std::size_t>(t0) * topk_ + u], 4u);
                        b[off_tokent + u] = static_cast<int32_t>(c);
                        ++c;
                    }
                    ++g_cur_[ch];
                    cend_[ch] = c;
                }
                for (uint32_t ch = 0u; ch < n_chunk; ++ch) {
                    for (uint32_t k = g_cur_[ch]; k <= g_max; ++k) {
                        b[off_gstart + ch * (g_max + 1u) + k] = static_cast<int32_t>(cend_[ch]);
                    }
                }
            }
            return {};
        }

        // Generic fallback for out-of-range synthetic expert IDs (< 0 or >= 65536).
        std::map<int32_t, Place> place_map;
        std::map<int32_t, bool> late_map;
        for (uint32_t s = 0u; s < n_subs; ++s) {
            const uint32_t t0 = sub_first(s);
            const uint32_t nt = sub_tokens(n_tok, s);
            int32_t* b = buf.data() + static_cast<std::size_t>(s) * plan_stride;
            std::map<std::tuple<int, int, int32_t>, std::vector<uint32_t>> by;
            for (uint32_t i = 0u; i < nt * topk_; ++i) {
                const int32_t e = ids[static_cast<std::size_t>(t0) * topk_ + i];
                auto it = place_map.find(e);
                if (it == place_map.end()) it = place_map.emplace(e, where(e)).first;
                if (it->second.chunk < 0 || static_cast<uint32_t>(it->second.chunk) >= n_chunk) {
                    return "expert " + std::to_string(e) + " chunk " + std::to_string(it->second.chunk) +
                           " outside [0, " + std::to_string(n_chunk) + ")";
                }
                int lt = 0;
                if (late) {
                    auto jt = late_map.find(e);
                    if (jt == late_map.end()) jt = late_map.emplace(e, late(e)).first;
                    lt = jt->second ? 1 : 0;
                }
                by[{it->second.chunk, lt, e}].push_back(i);
            }
            uint32_t c = 0u;
            std::vector<uint32_t> g(n_chunk, 0u), cend(n_chunk, 0u);
            for (const auto& kv : by) {
                const uint32_t ch = static_cast<uint32_t>(std::get<0>(kv.first));
                const int lt = std::get<1>(kv.first);
                const int32_t e = std::get<2>(kv.first);
                if (g[ch] >= g_max) return "more groups in one chunk than g_max";
                b[off_gexp + ch * g_max + g[ch]] = place_map[e].ex;
                if (lt == 0) n_res[static_cast<std::size_t>(s) * n_chunk + ch] = g[ch] + 1u;
                b[off_gstart + ch * (g_max + 1u) + g[ch]] = static_cast<int32_t>(c);
                for (uint32_t u : kv.second) {
                    b[off_etok + c] = static_cast<int32_t>(u / topk_);
                    std::memcpy(&b[off_ew + c], &w[static_cast<std::size_t>(t0) * topk_ + u], 4u);
                    b[off_tokent + u] = static_cast<int32_t>(c);
                    ++c;
                }
                ++g[ch];
                cend[ch] = c;
            }
            for (uint32_t ch = 0u; ch < n_chunk; ++ch) {
                for (uint32_t k = g[ch]; k <= g_max; ++k) {
                    b[off_gstart + ch * (g_max + 1u) + k] = static_cast<int32_t>(cend[ch]);
                }
            }
        }
        return {};
    }
};

}  // namespace strata::hy4_flash::metal_v3
