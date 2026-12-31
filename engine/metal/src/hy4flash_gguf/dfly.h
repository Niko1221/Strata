// engine/metal/src/hy4flash_gguf/dfly.h - Official Hy4.1 DFly2.1 external drafter on Apple Silicon Metal.
//
// Supports schema v2 GGUF (`Hy4.1-flash-DFly2.1-Q8_0.gguf` / BF16, 96 tensors):
//   - block_size = 8 (kMaxK = 7 draft tokens per round), mask_token_id = 120009
//   - target KV & top-2048 sparse selection shared from trunk layers [25, 29, 33, 37, 41]
//   - mtp_fusion = "fuse012" (eh_proj [6144,3072], enorm, hnorm, gate, gate1, gate2)
//   - rank-128 logit_correction across 7 slots (hidden_norm, embed_norm, gate/up/down/out_proj, slot_scale[7])
//   - confidence_head_with_lc ([3200] + bias[1])
//   - 100% lossless greedy + SpecInfer verification with SWA ring rollback and adaptive backoff.
#pragma once

#include "forward.h"
#include "metal_sampler.h"
#include "model.h"
#include "mtl_rt.h"
#include "strata/hy4flash_gguf/sampler.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::hy4_flash {

struct DflyStats {
    uint64_t rounds = 0;
    uint64_t offered = 0;
    uint64_t accepted = 0;
    uint64_t skipped_rounds = 0;      // rounds paused by adaptive backoff
    uint64_t topn_hits = 0;           // radix top-N candidate gather dispatches
    uint64_t cand_hits = 0;           // rank-128 candidate scorer dispatches
    uint64_t mla_batched_hits = 0;    // v2 split-KV / slot-batched half8x8 DFly2.1 MLA dispatches
    uint64_t v2_gemv16_hits = 0;      // A1.2 v2 gemv16 / gemv16_pair / qmm dispatches inside DFly2.1
    uint64_t nosort_samples = 0;      // X1 O(V) no-sort sampled verify/pick hits
    uint64_t engaged0_clamp_hits = 0; // C2 <2K engaged=0 split-KV clamp hits
    uint64_t suffix_bypass_rounds = 0;// C2 SuffixSamV2 0.00 ms bypass rounds
    uint64_t sam_queries = 0;         // C2 SuffixSamV2 total queries
    uint64_t sam_hits = 0;            // C2 SuffixSamV2 total hits
    uint64_t think_gate_updates = 0;  // C2 dual <think> Platt updates
    uint64_t answer_gate_updates = 0; // C2 answer Platt updates
    uint64_t cost_learner_rounds = 0; // C2 CostLearner observed rounds
    uint64_t mrope_delta_rounds = 0;  // C3 post-image mrope_delta applied rounds
    bool iq4_nl_active = false;       // C1 dfly_slim Q8_0 -> Hybrid IQ4_NL active
    double slim_saved_mib = 0.0;      // C1 MiB saved by IQ4_NL transcoding
    double slim_transcode_ms = 0.0;   // C1 load-time transcode latency
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    std::vector<uint64_t> accept_hist;
};

/// Adaptive speculative-drafting controller (default ON with exponential backoff when drafting loses).
class SpecController {
public:
    explicit SpecController(int max_k = 5) : max_k_(max_k < 0 ? 0 : (max_k > 7 ? 7 : max_k)) { reset(); }

    void reset() {
        cooldown_ = 0;
        streak_zero_ = 0;
        backoff_len_ = 2;
        ema_acc_ = 1.5;
        ema_ratio_ = 0.15;   // draft_ms / verify_ms
        ema_plain_ms_ = 0.0;
        ema_spec_tps_ = 0.0;
        cur_k_ = max_k_;
        rounds_ = 0;
    }

    int next_k() {
        if (max_k_ <= 0) return 0;
        if (cooldown_ > 0) {
            --cooldown_;
            return 0;
        }
        return cur_k_;
    }

    void observe_plain(double plain_ms) {
        if (!(plain_ms > 0.05)) return;
        ema_plain_ms_ = (ema_plain_ms_ > 0.0) ? (0.75 * ema_plain_ms_ + 0.25 * plain_ms) : plain_ms;
    }

    void observe(int offered, int accepted, double draft_ms, double verify_ms) {
        if (offered <= 0) return;
        ++rounds_;
        ema_acc_ = 0.75 * ema_acc_ + 0.25 * (double) accepted;
        if (verify_ms > 0.05) {
            const double r = draft_ms / verify_ms;
            ema_ratio_ = 0.8 * ema_ratio_ + 0.2 * std::min(r, 2.0);
        }
        const double total_ms = draft_ms + verify_ms;
        if (total_ms > 0.05) {
            const double round_tps = (1.0 + (double) accepted) / total_ms;
            ema_spec_tps_ = (ema_spec_tps_ > 0.0) ? (0.75 * ema_spec_tps_ + 0.25 * round_tps) : round_tps;
        }
        if (accepted == 0) {
            ++streak_zero_;
            if (streak_zero_ >= 3) {
                cooldown_ = backoff_len_;
                backoff_len_ = std::min(backoff_len_ * 2, 32);
                streak_zero_ = 0;
            }
        } else {
            streak_zero_ = 0;
            backoff_len_ = 2;
        }
        // X9: Compare measured speculative tokens/ms directly against measured plain 1-token decode when available;
        // if drafting genuinely loses (< 0.98x plain speed), allow adaptive pause (cooldown -> 0 drafts)!
        if (ema_plain_ms_ > 0.0 && ema_spec_tps_ > 0.0 && rounds_ >= 4) {
            const double plain_tps = 1.0 / ema_plain_ms_;
            if (ema_spec_tps_ < 0.98 * plain_tps) {
                if (cur_k_ > 1) {
                    --cur_k_;
                } else {
                    cooldown_ = std::max(cooldown_, backoff_len_);
                    backoff_len_ = std::min(backoff_len_ * 2, 32);
                }
                return;
            }
        }
        // If net throughput gain (1 + ema_acc) / (1 + ema_ratio) dips below 1.03 on a tight card, shrink K or pause.
        const double gain = (1.0 + ema_acc_) / (1.0 + ema_ratio_);
        if (gain < 1.03) {
            if (cur_k_ > 1) {
                --cur_k_;
            } else if (rounds_ >= 6 && ema_acc_ < 0.35) {
                cooldown_ = std::max(cooldown_, backoff_len_);
                backoff_len_ = std::min(backoff_len_ * 2, 32);
            }
        } else if (gain > 1.35 && cur_k_ < max_k_ && accepted >= cur_k_ - 1) {
            ++cur_k_;
        }
    }

    int max_k() const { return max_k_; }
    double ema_plain_ms() const { return ema_plain_ms_; }

private:
    int max_k_ = 5;
    int cur_k_ = 5;
    int cooldown_ = 0;
    int streak_zero_ = 0;
    int backoff_len_ = 2;
    int rounds_ = 0;
    double ema_acc_ = 1.5;
    double ema_ratio_ = 0.15;
    double ema_plain_ms_ = 0.0;
    double ema_spec_tps_ = 0.0;
};

class Dfly21 {
public:
    static constexpr int kMaxK = 7;

    Dfly21() = default;
    ~Dfly21();
    Dfly21(const Dfly21&) = delete;
    Dfly21& operator=(const Dfly21&) = delete;

    /// Opens a DFly2.1 GGUF (Q8_0 or BF16), validates geometry against trunk `m`, loads weights into a shared
    /// Metal buffer, and enables target KV/selection capture on `fw`.
    std::string open(Model& m, Forward& fw, mtl::Context& cx, const std::string& gguf_path);
    bool ready() const { return im_ != nullptr; }
    int max_drafts() const;
    int mask_token_id() const;
    int rv_candidates() const;
    size_t weight_bytes() const;
    std::string describe() const;

    /// Proposes `k` (`1 <= k <= max_drafts()`) draft tokens for positions `[anchor_pos + 1 .. anchor_pos + k]`
    /// conditioned on `anchor_tok` at `anchor_pos`, `anchor_hidden` (`[n_embd]` from trunk position `anchor_pos - 1`),
    /// and trunk sparse selection slot `sel_slot`.  Writes `drafts[0..k)` and `conf[0..k)`.
    std::string propose(const Forward& fw, int32_t anchor_tok, int anchor_pos, const float* anchor_hidden,
                        int sel_slot, int k, int32_t* drafts, float* conf);

    DflyStats& stats() { return st_; }
    const DflyStats& stats() const { return st_; }
    void reset_stats() {
        const bool iq4 = st_.iq4_nl_active;
        const double saved = st_.slim_saved_mib;
        const double tms = st_.slim_transcode_ms;
        st_ = DflyStats{};
        st_.iq4_nl_active = iq4;
        st_.slim_saved_mib = saved;
        st_.slim_transcode_ms = tms;
    }
    std::string format_v3_stats() const;

    struct Impl;

private:
    Impl* im_ = nullptr;
    DflyStats st_;
};

/// Metadata and schema summary parsed from a DFly2.1 GGUF (both AngelSlim v2 and compact GSQ-RCO v2 naming).
struct DflyHeaderInfo {
    int schema_version = 0;
    bool compact_v2 = false;
    int n_layers = 5;
    int block_size = 8;
    int max_drafts = 7;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int rope_dim = 0;
    int kv_w = 0;
    int qk = 0;
    int v_head = 0;
    int vocab = 0;
    int mask_id = 0;
    int lc_inter = 0;
    int lc_rank = 0;
    int lc_slots = 0;
    bool causal = true;
    bool has_lc = true;
    bool conf_with_lc = true;
    bool sample_from_anchor = true;
    float eps = 1e-5f;
    float rope_base = 1e7f;
    int target_layers[5] = {25, 29, 33, 37, 41};
    int matrix_type = 0;   // GGUF type of blk.0.attn_q_a.weight (Q8_0=8 or BF16=30)
};

/// Inspects and validates a DFly2.1 GGUF header (96 tensors, compact or standard v2 naming, shape-inferred metadata,
/// ARR[I32]/ARR[U32] target_kv_layers) without requiring a Metal device or loading weight payloads.
std::string inspect_dfly21_header(const std::string& gguf_path, DflyHeaderInfo& out, int trunk_hidden = 0,
                                  int trunk_kv_lora = 0, int trunk_rope_dim = 0, int trunk_qk = 0, int trunk_v = 0,
                                  int trunk_vocab = 0, float trunk_rope_base = 1e7f);

/// Searches beside `model_path` (same directory and parent directory) for a companion Hy4.1 DFly2.1 GGUF file.
std::string auto_discover_dfly21(const std::string& model_path);

/// Runs speculative decoding using DFly2.1 with 100% lossless greedy or SpecInfer verification, SWA ring rollback,
/// and adaptive backoff.  `seq` holds the prompt tokens on entry; `fw.last_token()` / `fw.last_logits()` /
/// `fw.last_hidden()` hold the trunk's state at the end of the prompt.
std::string dfly_speculative_decode(Forward& fw, Dfly21& dfly, std::vector<int32_t>& seq, int max_new, int k,
                                    int context, const MetalSamplerConfig& scfg, const std::function<bool(int32_t)>& is_stop,
                                    const std::function<void(int32_t)>& emit, const char*& finish_out,
                                    const std::function<bool()>& cancelled = {});

inline std::string dfly_speculative_decode(Forward& fw, Dfly21& dfly, std::vector<int32_t>& seq, int max_new, int k,
                                           int context, const SamplerConfig& scfg, const std::function<bool(int32_t)>& is_stop,
                                           const std::function<void(int32_t)>& emit, const char*& finish_out,
                                           const std::function<bool()>& cancelled = {}) {
    return dfly_speculative_decode(fw, dfly, seq, max_new, k, context, MetalSamplerConfig::from_base(scfg),
                                   is_stop, emit, finish_out, cancelled);
}

}  // namespace strata::hy4_flash
