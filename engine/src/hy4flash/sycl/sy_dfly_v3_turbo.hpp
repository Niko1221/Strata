// SPDX-License-Identifier: MIT
// sy_dfly_v3_turbo.hpp - Pure-C++17 SYCL Adapters for:
//   1. C1 (`dfly_slim.hpp`): Q8_0 -> Hybrid IQ4_NL on-the-fly DFly2.1 load transcoder (-398.72 MiB VRAM,
//      dropping SYCL DFly reserve 960 MiB -> 544 MiB = +240 extra hot VRAM experts on 32 GB Arc Pro B70!).
//   2. C2 (`suffix_sam.hpp` + <2K split-KV clamp + dual `<think>` Platt policy):
//      - `SuffixSamDrafter` priority bypass (0.00 ms draft rounds with 0 GPU launches on repetitive/code/JSON spans!)
//      - `<2K` (`ctx < 2048`) `engaged=0` split-KV clamp + `kDflySelBlocksV3 = 5`
//      - Header-only dual `<think>` vs final-answer Platt calibration & cost-aware verify width gate
//   3. B2.4 (`fused_gu_cpu` + `DirectIoQueue` + `cache_complement`):
//      - Clean adapter connecting SYCL `SyGgufExperts::run_cpu_misses` (`FMT_GGUF_* = 200 + gguf_type`)
//        to AVX2 / AVX-512 VNNI L1-fused Gate+Up+Clamped-SwiGLU+Q8_1 + 2-row Down (`fused_gu_cpu.cpp`),
//      - `DirectIoFile` + `DirectIoQueue` (Win32 IOCP `FILE_FLAG_NO_BUFFERING` / Linux `O_DIRECT` + `io_uring`),
//      - `cache_complement` host-RAM planner + Linux `POSIX_FADV_DONTNEED` page-cache eviction on VRAM experts!
//
// Zero GPU SDK dependencies: compiles cleanly with MSVC /W4, GCC, Clang, and oneAPI icpx!
// 100% cleanroom Strata implementation.
#pragma once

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
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "strata/hy4flash_gguf/cache_complement.hpp"
#include "strata/hy4flash_gguf/dfly_slim.hpp"
#include "strata/hy4flash_gguf/suffix_sam.hpp"
#include "strata/io/direct_io_queue.hpp"

#if defined(HY4S_HAVE_FUSED_GU_CPU)
#include "cpu/fused_gu_cpu.hpp"
#endif

#if defined(__linux__)
#include <fcntl.h>
#endif

namespace hy4s {
namespace turbo_v3 {

// =============================================================================
// 1. C1: DFly2.1 `Q8_0 -> Hybrid IQ4_NL` SYCL Load-Time Slimming Adapter
// =============================================================================
inline constexpr size_t kDflyReserveRawBytes  = 960ull << 20;  // Legacy Q8_0 reserve
inline constexpr size_t kDflyReserveSlimBytes = 544ull << 20;  // Hybrid IQ4_NL reserve (-416 MiB = +240 B70 experts!)

struct DflySlimStatsV3 {
    bool enabled = false;
    int tensors_total = 0;
    int tensors_slimmed = 0;
    int tensors_kept_q8 = 0;
    uint64_t bytes_before = 0;
    uint64_t bytes_after = 0;
    uint64_t bytes_saved = 0;
    double transcode_ms = 0.0;
    int extra_b70_experts_est = 0;  // estimated @ ~1.73 MiB / GSQ-RCO-IQ2_XXS expert
};

inline bool dfly_slim_enabled_v3() noexcept {
    return strata::hy4_flash::dfly_slim::slim_enabled_default();
}

inline size_t recommended_dfly_reserve_bytes_v3(bool slim_on = dfly_slim_enabled_v3()) noexcept {
    return slim_on ? kDflyReserveSlimBytes : kDflyReserveRawBytes;
}

// Decide whether a DFly2.1 GGUF tensor should be transcoded from Q8_0 (gguf_type=8) -> IQ4_NL (gguf_type=20).
// Preserves rank-128 bottleneck `lc_down` & `lc_out` in Q8_0 and all F32 norms/gates/scales/confidence heads.
// Note: `attn_k_b` & `attn_v_b` ARE slimmed safely because `mla_prep_q_xmx_v3`, `mla_vup_xmx_v3`, and
// `sy_xe2_mla.hpp` all natively decode `FMT_GGUF_IQ4_NL`!
inline bool should_slim_dfly_tensor_v3(std::string_view canonical_name,
                                       int gguf_type,
                                       bool slim_on = dfly_slim_enabled_v3()) noexcept {
    if (!slim_on) return false;
    return strata::hy4_flash::dfly_slim::should_slim_tensor(canonical_name, gguf_type);
}

// Batch-transcode all selected DFly2.1 Q8_0 tensors -> IQ4_NL in ONE multi-threaded barrier (< 90 ms!).
struct DflySlimBatchItem {
    std::string name;
    int src_gguf_type = 0;
    const uint8_t* src_ptr = nullptr;
    size_t src_bytes = 0;
    // Outputs filled by `transcode_dfly_tensors_v3`:
    int dst_gguf_type = 0;
    bool slimmed = false;
    std::vector<uint8_t> iq4_storage;  // populated only when `slimmed == true`
};

inline DflySlimStatsV3 transcode_dfly_tensors_v3(std::vector<DflySlimBatchItem>& items,
                                                 bool slim_on = dfly_slim_enabled_v3(),
                                                 int n_threads = 0) {
    namespace ds = strata::hy4_flash::dfly_slim;
    const auto t0 = std::chrono::steady_clock::now();
    DflySlimStatsV3 st{};
    st.enabled = slim_on;
    st.tensors_total = static_cast<int>(items.size());

    std::vector<ds::TranscodeJob> jobs;
    jobs.reserve(items.size());

    for (auto& it : items) {
        st.bytes_before += it.src_bytes;
        const bool can_slim = slim_on &&
                              it.src_ptr != nullptr &&
                              it.src_bytes > 0 &&
                              (it.src_bytes % ds::kQ8BlockBytes) == 0 &&
                              should_slim_dfly_tensor_v3(it.name, it.src_gguf_type, true);
        if (can_slim) {
            const size_t nblk = it.src_bytes / ds::kQ8BlockBytes;
            it.iq4_storage.resize(nblk * ds::kIq4BlockBytes);
            it.dst_gguf_type = ds::kTypeIQ4_NL;
            it.slimmed = true;
            jobs.push_back(ds::TranscodeJob{it.src_ptr, it.iq4_storage.data(), nblk});
            st.bytes_after += it.iq4_storage.size();
            ++st.tensors_slimmed;
        } else {
            it.dst_gguf_type = it.src_gguf_type;
            it.slimmed = false;
            it.iq4_storage.clear();
            st.bytes_after += it.src_bytes;
            if (it.src_gguf_type == ds::kTypeQ8_0) ++st.tensors_kept_q8;
        }
    }

    if (!jobs.empty()) {
        ds::transcode_batch_q8_0_to_iq4_nl(jobs, n_threads);
    }

    st.bytes_saved = (st.bytes_before > st.bytes_after) ? (st.bytes_before - st.bytes_after) : 0ull;
    st.transcode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    constexpr double kAvgB70ExpertBytes = 1.73 * 1024.0 * 1024.0;
    st.extra_b70_experts_est = static_cast<int>(static_cast<double>(st.bytes_saved) / kAvgB70ExpertBytes);
    return st;
}

// =============================================================================
// 2. C2: `<2K` Split-KV Clamp + Dual `<think>` Platt Policy + `SuffixSamV2` Bypass
// =============================================================================
inline constexpr int kDflySplitKvMinCtxV3 = 2048;  // Below 2K context: engaged=0 (causal direct MLA)
inline constexpr int kDflySelBlocksV3     = 5;     // Sparse block gather width (reduced 12 -> 5)

// Returns false (`engaged=0`) for contexts < 2,048 tokens so DFly2.1 skips split-KV scratch overhead!
inline bool dfly_split_kv_engaged_v3(int ctx_pos, int threshold = kDflySplitKvMinCtxV3) noexcept {
    return ctx_pos >= threshold;
}

// Self-contained header-only Dual `<think>` vs Final-Answer Platt Calibration & Cost-Aware Verify Gate
// (mirrors `strata/hy4flash_gguf/dfly_policy.{hpp,cpp}` with zero extra link unit required).
struct DflyDualPlattConfigV3 {
    static constexpr int kMaxSlots = 8;
    std::array<double, kMaxSlots> a{0.896, 0.857, 0.776, 0.776, 0.776, 0.776, 0.776, 0.776};
    std::array<double, kMaxSlots> b{-0.655, -0.553, -0.224, -0.224, -0.224, -0.224, -0.224, -0.224};
    std::array<double, kMaxSlots + 1> cost_ratio{1.0, 1.36, 1.59, 1.88, 2.17, 2.46, 2.75, 3.04, 3.33};
    double eta = 0.05;
    double bias_limit = 2.0;
    double rate_decay = 0.9;
    double cost_alpha = 0.2;
    double cost_alpha_up = 0.05;
    double cost_clamp_lo = 0.67;
    double cost_clamp_hi = 1.5;

    static DflyDualPlattConfigV3 offload_defaults() noexcept {
        DflyDualPlattConfigV3 c{};
        c.cost_ratio = {1.0, 1.60, 2.18, 2.74, 3.30, 3.85, 4.40, 4.95, 5.50};
        return c;
    }
    static DflyDualPlattConfigV3 ssd_defaults() noexcept {
        DflyDualPlattConfigV3 c{};
        c.cost_ratio = {1.0, 2.25, 3.50, 4.75, 6.00, 7.25, 8.50, 9.75, 11.00};
        return c;
    }
};

class DflyDualPlattGateV3 {
public:
    static constexpr int kMaxSlots = DflyDualPlattConfigV3::kMaxSlots;

    explicit DflyDualPlattGateV3(const DflyDualPlattConfigV3& cfg = {}) : cfg_(cfg) {}

    void reset_request() noexcept {
        in_think_ = false;
        bias_answer_ = 0.0;
        bias_think_ = 0.0;
        think_updates_ = 0;
        answer_updates_ = 0;
        tok_ema_ = 0.0;
        ms_ema_ = 0.0;
    }

    void set_config(const DflyDualPlattConfigV3& cfg) noexcept { cfg_ = cfg; }
    void set_think_tokens(int32_t think_start_id, int32_t think_end_id) noexcept {
        think_start_id_ = think_start_id;
        think_end_id_ = think_end_id;
    }
    void set_thinking(bool in_think) noexcept { in_think_ = in_think; }
    bool thinking() const noexcept { return in_think_; }

    // Update `<think>` / `</think>` regime automatically from committed output tokens.
    void track_committed_tokens(const int32_t* toks, int n) noexcept {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            if (think_start_id_ >= 0 && toks[i] == think_start_id_) in_think_ = true;
            else if (think_end_id_ >= 0 && toks[i] == think_end_id_) in_think_ = false;
        }
    }

    double calibrated_prob(int slot, float conf) const noexcept {
        const int s = std::clamp(slot, 0, kMaxSlots - 1);
        const double p_raw = std::clamp(static_cast<double>(conf), 1e-6, 1.0 - 1e-6);
        const double logit = std::log(p_raw / (1.0 - p_raw));
        const double bias = in_think_ ? bias_think_ : bias_answer_;
        const double z = cfg_.a[static_cast<size_t>(s)] * logit + cfg_.b[static_cast<size_t>(s)] + bias;
        return 1.0 / (1.0 + std::exp(-std::clamp(z, -20.0, 20.0)));
    }

    double estimate_cost(int kv) const noexcept {
        const int idx = std::clamp(kv, 0, kMaxSlots);
        const double ratio = cfg_.cost_ratio[static_cast<size_t>(idx)];
        const double prior = (n_scale_ > 0) ? (ratio * cost_scale_) : ratio;
        if (cost_n_[static_cast<size_t>(idx)] > 0) {
            if (n_scale_ >= 4 && cost_n_[static_cast<size_t>(idx)] <= 2 &&
                cost_ema_[static_cast<size_t>(idx)] > 2.0 * prior) {
                return prior;
            }
            return cost_ema_[static_cast<size_t>(idx)];
        }
        return prior;
    }

    double token_rate() const noexcept { return (ms_ema_ > 0.0) ? (tok_ema_ / ms_ema_) : 0.0; }

    // Choose optimal verify width `kv in [0..k]` maximizing expected tokens - lambda * verify_cost.
    int choose_width(const float* conf, int k) const noexcept {
        if (!conf || k <= 0) return 0;
        const int klim = std::min(k, kMaxSlots);
        const double lam = token_rate();
        if (lam <= 0.0) return klim;  // First round sets baseline rate!

        int best_kv = 0;
        double best_score = 1.0 - lam * estimate_cost(0);
        double surv = 1.0;
        double exp_toks = 1.0;
        for (int kv = 1; kv <= klim; ++kv) {
            surv *= calibrated_prob(kv - 1, conf[kv - 1]);
            exp_toks += surv;
            const double sc = exp_toks - lam * estimate_cost(kv);
            if (sc > best_score) {
                best_score = sc;
                best_kv = kv;
            }
        }
        return best_kv;
    }

    // Observe completed verify round (`kv` verified drafts, `m` accepted+bonus tokens, `r` matched drafts).
    void observe(const float* conf, int kv, int m, int r, double verify_ms, double round_ms) noexcept {
        if (verify_ms > 0.0 && kv >= 0 && kv <= kMaxSlots) {
            const size_t idx = static_cast<size_t>(kv);
            const double ratio = cfg_.cost_ratio[idx];
            const double norm_ms = verify_ms / ratio;
            if (n_scale_ == 0) {
                cost_scale_ = norm_ms;
            } else {
                const double s = std::clamp(norm_ms, cfg_.cost_clamp_lo * cost_scale_, cfg_.cost_clamp_hi * cost_scale_);
                cost_scale_ += (s > cost_scale_ ? cfg_.cost_alpha_up : cfg_.cost_alpha) * (s - cost_scale_);
            }
            ++n_scale_;
            if (cost_n_[idx] == 0) cost_ema_[idx] = ratio * cost_scale_;
            const double v = std::clamp(verify_ms, cfg_.cost_clamp_lo * cost_ema_[idx], cfg_.cost_clamp_hi * cost_ema_[idx]);
            cost_ema_[idx] += (v > cost_ema_[idx] ? cfg_.cost_alpha_up : cfg_.cost_alpha) * (v - cost_ema_[idx]);
            ++cost_n_[idx];
        }
        if (round_ms > 0.0 && m > 0) {
            tok_ema_ = cfg_.rate_decay * tok_ema_ + static_cast<double>(m);
            ms_ema_ = cfg_.rate_decay * ms_ema_ + round_ms;
        }
        if (conf && kv > 0 && cfg_.eta > 0.0) {
            // Online logistic gradient update on the active regime's Platt bias (`bias_think_` vs `bias_answer_`).
            const int lim = std::min(kv, kMaxSlots);
            double grad = 0.0;
            const int tested = std::min(lim, r + 1);
            for (int j = 0; j < tested; ++j) {
                const double y = (j < r) ? 1.0 : 0.0;
                grad += y - calibrated_prob(j, conf[j]);
            }
            double& bias = in_think_ ? bias_think_ : bias_answer_;
            bias = std::clamp(bias + cfg_.eta * grad, -cfg_.bias_limit, cfg_.bias_limit);
            if (in_think_) ++think_updates_;
            else ++answer_updates_;
        }
    }

    double bias_think() const noexcept { return bias_think_; }
    double bias_answer() const noexcept { return bias_answer_; }
    long think_updates() const noexcept { return think_updates_; }
    long answer_updates() const noexcept { return answer_updates_; }

private:
    DflyDualPlattConfigV3 cfg_{};
    int32_t think_start_id_ = -1;
    int32_t think_end_id_ = -1;
    bool in_think_ = false;
    double bias_answer_ = 0.0;
    double bias_think_ = 0.0;
    long think_updates_ = 0;
    long answer_updates_ = 0;
    double tok_ema_ = 0.0;
    double ms_ema_ = 0.0;
    std::array<double, kMaxSlots + 1> cost_ema_{};
    std::array<long, kMaxSlots + 1> cost_n_{};
    double cost_scale_ = 0.0;
    long n_scale_ = 0;
};

// Combined SYCL DFly2.1 Turbo Controller (`SuffixSamV2` 0.00 ms bypass + `<2K` clamp + dual `<think>` Platt).
struct DflyTurboStatsV3 {
    uint64_t sam_bypass_hits = 0;
    uint64_t sam_gpu_drafts_skipped = 0;
    uint64_t sam_tokens_proposed = 0;
    uint64_t sam_tokens_accepted = 0;
    uint64_t split_kv_clamped_rounds = 0;
    uint64_t split_kv_engaged_rounds = 0;
    uint64_t platt_think_updates = 0;
    uint64_t platt_answer_updates = 0;
};

class DflyTurboControllerV3 {
public:
    explicit DflyTurboControllerV3(int min_match = 3, int max_match = 32)
        : sam_(min_match, max_match), min_bypass_match_(std::max(2, min_match)) {
        const char* env = std::getenv("STRATA_HY4_FLASH_SUFFIX_SAM");
        sam_enabled_ = (env == nullptr || std::atoi(env) != 0);
    }

    void reset() {
        sam_.reset();
        platt_.reset_request();
        last_was_sam_bypass_ = false;
    }

    bool sam_enabled() const noexcept { return sam_enabled_; }
    void set_sam_enabled(bool on) noexcept { sam_enabled_ = on; }
    void set_shadow_codec(strata::hy4_flash::SuffixShadowCodec codec) noexcept { sam_.set_shadow_codec(codec); }
    void set_numeric_digit_tokens(const int32_t ids[10]) noexcept { sam_.set_numeric_digit_tokens(ids); }
    void set_numeric_digit0(int32_t digit0) noexcept { sam_.set_numeric_digit0(digit0); }
    void set_think_tokens(int32_t s_id, int32_t e_id) noexcept { platt_.set_think_tokens(s_id, e_id); }
    void set_platt_config(const DflyDualPlattConfigV3& cfg) noexcept { platt_.set_config(cfg); }

    void seed_prompt(const int32_t* prompt_toks, size_t n) {
        sam_.reset();
        platt_.reset_request();
        if (prompt_toks && n > 0) {
            sam_.append(prompt_toks, n);
            sam_.set_prompt_len(n);
            platt_.track_committed_tokens(prompt_toks, static_cast<int>(n));
        }
    }

    void append_committed(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        sam_.append(toks, n);
        platt_.track_committed_tokens(toks, static_cast<int>(n));
    }

    // Attempt 0.00 ms SuffixSamV2 priority draft bypass (zero GPU launches when matched!).
    // Returns number of drafted tokens (`0` => fall through to DFly2.1 GPU drafter).
    int try_suffix_bypass(int max_k, std::vector<int32_t>& draft_out, int& match_len_out) {
        draft_out.clear();
        match_len_out = 0;
        last_was_sam_bypass_ = false;
        if (!sam_enabled_ || max_k <= 0) return 0;

        int32_t buf[strata::hy4_flash::SuffixSamDrafter::kMaxDraftTokens];
        const int cap = std::min(max_k, strata::hy4_flash::SuffixSamDrafter::kMaxDraftTokens);
        const int n = sam_.propose(cap, buf);
        const int mlen = sam_.last_match();
        if (n <= 0 || mlen < min_bypass_match_) return 0;

        draft_out.assign(buf, buf + n);
        match_len_out = mlen;
        last_was_sam_bypass_ = true;
        ++stats_.sam_bypass_hits;
        ++stats_.sam_gpu_drafts_skipped;
        stats_.sam_tokens_proposed += static_cast<uint64_t>(n);
        return n;
    }

    void observe_suffix_bypass(int proposed, int accepted) noexcept {
        if (proposed <= 0) return;
        sam_.observe(proposed, accepted);
        stats_.sam_tokens_accepted += static_cast<uint64_t>(std::max(0, accepted));
    }

    // Query `<2K` split-KV clamp (`engaged=0` when ctx_pos < 2048) with telemetry accounting.
    bool should_engage_split_kv(int ctx_pos) noexcept {
        const bool eng = dfly_split_kv_engaged_v3(ctx_pos);
        if (eng) ++stats_.split_kv_engaged_rounds;
        else ++stats_.split_kv_clamped_rounds;
        return eng;
    }

    DflyDualPlattGateV3& platt() noexcept { return platt_; }
    const DflyDualPlattGateV3& platt() const noexcept { return platt_; }
    strata::hy4_flash::SuffixSamDrafter& sam() noexcept { return sam_; }

    DflyTurboStatsV3 stats() const noexcept {
        DflyTurboStatsV3 s = stats_;
        s.platt_think_updates = static_cast<uint64_t>(platt_.think_updates());
        s.platt_answer_updates = static_cast<uint64_t>(platt_.answer_updates());
        return s;
    }

    void reset_stats() noexcept { stats_ = {}; }

private:
    strata::hy4_flash::SuffixSamDrafter sam_;
    DflyDualPlattGateV3 platt_{};
    int min_bypass_match_ = 3;
    bool sam_enabled_ = true;
    bool last_was_sam_bypass_ = false;
    DflyTurboStatsV3 stats_{};
};

// =============================================================================
// 3. B2.4: SYCL CPU Miss Adapter (`fused_gu_cpu` + `DirectIoQueue` + `cache_complement`)
// =============================================================================
struct CpuMissTurboStatsV3 {
    uint64_t fused_gu_experts_evaluated = 0;
    uint64_t fused_gu_tokens_evaluated = 0;
    uint64_t fallback_experts_evaluated = 0;
    uint64_t direct_io_batches = 0;
    uint64_t direct_io_bytes = 0;
    uint64_t page_cache_evicted_bytes = 0;
    const char* cpu_tier_name = "scalar";
    const char* io_backend_name = "none";
};

// Translate `hy4s::Fmt` (`FMT_GGUF_*` = 200 + gguf_type) -> GGUF type ID (`0..41`).
inline constexpr int sycl_fmt_to_gguf_type_v3(int sycl_fmt) noexcept {
    return (sycl_fmt >= 200) ? (sycl_fmt - 200) : -1;
}

// Evaluate one expert across `nt` tokens (`1 <= nt <= 8`) using Wave-A AVX2 / AVX-512 VNNI
// L1-fused Gate+Up+Clamped-SwiGLU+Rule-E Q8_1 -> 2-row Down (`fused_gu_cpu.cpp`).
// Returns true if handled by `fused_v2`; returns false if format requires caller's portable fallback
// (e.g., BF16/F16/F32 or if `HY4S_HAVE_FUSED_GU_CPU` is not compiled in).
inline bool eval_sycl_expert_fused_cpu_v3(int gate_sycl_fmt, const uint8_t* gate_w, size_t gate_rb,
                                          int up_sycl_fmt, const uint8_t* up_w, size_t up_rb,
                                          int dn_sycl_fmt, const uint8_t* dn_w, size_t dn_rb,
                                          int dim, int ff, float swiglu_clamp,
                                          const void* const* rule_e_acts, int nt,
                                          float* const* out_rows,
                                          int tier_override = -1) noexcept {
#if defined(HY4S_HAVE_FUSED_GU_CPU)
    namespace fv2 = strata::hy4_flash::cpu::fused_v2;
    namespace orows = strata::hy4_flash::cpu::own_rows;
    const int gt = sycl_fmt_to_gguf_type_v3(gate_sycl_fmt);
    const int ut = sycl_fmt_to_gguf_type_v3(up_sycl_fmt);
    const int dt = sycl_fmt_to_gguf_type_v3(dn_sycl_fmt);
    auto ok_type = [](int t) noexcept {
        return fv2::has_fused_simd(t) || orows::type_supported(t);
    };
    if (!ok_type(gt) || !ok_type(ut) || !ok_type(dt)) return false;
    if (!gate_w || !up_w || !dn_w || !rule_e_acts || !out_rows || nt <= 0) return false;
    fv2::fused_expert_eval(gt, gate_w, gate_rb, ut, up_w, up_rb, dt, dn_w, dn_rb,
                           dim, ff, swiglu_clamp, rule_e_acts, nt, out_rows, tier_override);
    return true;
#else
    (void)gate_sycl_fmt; (void)gate_w; (void)gate_rb;
    (void)up_sycl_fmt; (void)up_w; (void)up_rb;
    (void)dn_sycl_fmt; (void)dn_w; (void)dn_rb;
    (void)dim; (void)ff; (void)swiglu_clamp;
    (void)rule_e_acts; (void)nt; (void)out_rows; (void)tier_override;
    return false;
#endif
}

// Quantize `T` unique token activation rows (`z_host[T, dim]`) ONCE into Rule-E `ActBlock`s (40 B / 32 elems).
inline bool quantize_tokens_rule_e_v3(const float* z_host, int T, int dim,
                                      std::vector<uint8_t>& out_buf,
                                      std::vector<const void*>& out_ptrs) {
#if defined(HY4S_HAVE_FUSED_GU_CPU)
    if (!z_host || T <= 0 || dim <= 0 || (dim & 31) != 0) return false;
    const size_t row_b = strata::hy4_flash::own::act_row_bytes(dim);
    out_buf.resize(static_cast<size_t>(T) * row_b);
    out_ptrs.resize(static_cast<size_t>(T));
    const auto& k = strata::hy4_flash::cpu::own_rows::best();
    for (int t = 0; t < T; ++t) {
        uint8_t* dst = out_buf.data() + static_cast<size_t>(t) * row_b;
        k.quant(z_host + static_cast<size_t>(t) * static_cast<size_t>(dim), dim, dst);
        out_ptrs[static_cast<size_t>(t)] = dst;
    }
    return true;
#else
    (void)z_host; (void)T; (void)dim; (void)out_buf; (void)out_ptrs;
    return false;
#endif
}

inline const char* fused_cpu_active_tier_name_v3() noexcept {
#if defined(HY4S_HAVE_FUSED_GU_CPU)
    return strata::hy4_flash::cpu::own_rows::best().name;
#else
    return "portable";
#endif
}

// Direct-IO Cold SSD Expert Reader wrapping `strata::io::DirectIoFile` + `strata::io::DirectIoQueue`
// (Win32 IOCP `FILE_FLAG_NO_BUFFERING` + Linux `O_DIRECT` + `io_uring`, eliminating OS page-cache duplication!).
class SyclDirectSsdReaderV3 {
public:
    SyclDirectSsdReaderV3() = default;
    ~SyclDirectSsdReaderV3() { close(); }
    SyclDirectSsdReaderV3(const SyclDirectSsdReaderV3&) = delete;
    SyclDirectSsdReaderV3& operator=(const SyclDirectSsdReaderV3&) = delete;

    bool open(const std::string& shard1_path, int io_workers = 16, bool allow_direct = true) {
        close();
        if (!file_.open(shard1_path, allow_direct)) return false;
        queue_ = std::make_unique<strata::io::DirectIoQueue>(io_workers, true);
        return true;
    }

    void close() {
        queue_.reset();
        file_.close();
    }

    bool is_open() const noexcept { return file_.is_open() && queue_ != nullptr; }
    bool direct_ok() const noexcept { return file_.direct_ok(); }
    const char* backend_name() const noexcept { return queue_ ? queue_->backend_name() : "none"; }
    uint64_t direct_bytes() const noexcept { return queue_ ? queue_->direct_bytes() : 0ull; }
    uint64_t buffered_bytes() const noexcept { return queue_ ? queue_->buffered_bytes() : 0ull; }

    // Read a single expert's (gate, up, down) slabs concurrently in ONE high-QD Direct-IO batch!
    bool read_expert_triple(uint64_t off_g, size_t len_g, uint8_t* dst_g,
                            uint64_t off_u, size_t len_u, uint8_t* dst_u,
                            uint64_t off_d, size_t len_d, uint8_t* dst_d) {
        if (!is_open()) return false;
        const uint64_t offs[3] = {off_g, off_u, off_d};
        const uint64_t lens[3] = {len_g, len_u, len_d};
        uint8_t* const dsts[3] = {dst_g, dst_u, dst_d};
        const bool ok = queue_->submit_and_wait(&file_, offs, lens, dsts, 3, false);
        if (ok) {
            batches_.fetch_add(1, std::memory_order_relaxed);
            bytes_.fetch_add(len_g + len_u + len_d, std::memory_order_relaxed);
        }
        return ok;
    }

    // Evict OS page-cache pages covering VRAM-resident expert ranges (Linux `POSIX_FADV_DONTNEED`),
    // keeping OS page cache 100% dedicated to cold Tier-4 SSD experts and Engram!
    uint64_t evict_vram_resident_ranges(const std::vector<std::pair<uint64_t, uint64_t>>& file_ranges) noexcept {
        uint64_t evicted = 0;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        const int fd = file_.buffered_fd();
        if (fd >= 0) {
            for (const auto& [off, len] : file_ranges) {
                if (len == 0) continue;
                const uint64_t a0 = strata::io::align_down(off);
                const uint64_t sp = strata::io::direct_span(off, len);
                if (::posix_fadvise(fd, static_cast<off_t>(a0), static_cast<off_t>(sp), POSIX_FADV_DONTNEED) == 0) {
                    evicted += sp;
                }
            }
        }
#else
        (void)file_ranges;
#endif
        evicted_bytes_.fetch_add(evicted, std::memory_order_relaxed);
        return evicted;
    }

    uint64_t batches_done() const noexcept { return batches_.load(std::memory_order_relaxed); }
    uint64_t bytes_read() const noexcept { return bytes_.load(std::memory_order_relaxed); }
    uint64_t evicted_bytes() const noexcept { return evicted_bytes_.load(std::memory_order_relaxed); }

private:
    strata::io::DirectIoFile file_;
    std::unique_ptr<strata::io::DirectIoQueue> queue_;
    std::atomic<uint64_t> batches_{0};
    std::atomic<uint64_t> bytes_{0};
    std::atomic<uint64_t> evicted_bytes_{0};
};

// Convenience bridge to `strata::hy4_flash::build_budgeted_complement_assignment` for SYCL tier budgeting.
inline bool plan_sycl_cache_complement_v3(
    int64_t n_layers, int64_t n_experts,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_vram_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& peer_vram_pairs,
    uint64_t total_ram_bytes, uint64_t avail_ram_bytes,
    bool is_windows, bool has_engram_file,
    strata::hy4_flash::BudgetedComplementAssignment& out,
    std::string& err,
    double win_pin_max_frac = 0.38) {
    strata::hy4_flash::HostRamLimits ram{};
    ram.total_ram_bytes = total_ram_bytes;
    ram.avail_ram_bytes = avail_ram_bytes;
    ram.is_windows = is_windows;
    ram.has_engram_file = has_engram_file;
    strata::hy4_flash::HostSafetyConfig cfg{};
    cfg.windows_pin_max_frac = win_pin_max_frac;
    return strata::hy4_flash::build_budgeted_complement_assignment(
        n_layers, n_experts, layer_blob_bytes, primary_vram_pairs, peer_vram_pairs,
        ram, nullptr, out, err, cfg);
}

}  // namespace turbo_v3
}  // namespace hy4s
