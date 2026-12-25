// engine/src/inkling2/ink_spec_tree.h - Opt-in Lossless Hybrid Linear+Tree Speculative Decoding & Standard Telemetry
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Pure C++20 header (zero CUDA dependencies) shared by InkCudaBackend, ink_serve.h, ink_main.cpp, and CPU unit tests:
//   - InkSpecTreeConfig: opt-in --draft-tree <0|1|2..24> (default 0 = OFF) & --spec-stats / STRATA_SPEC_STATS=1
//   - InkSuffixMatcher:  two-zone rolling-hash 3..8-gram prompt/history suffix-echo matcher + failed-pair ring
//   - InkVerifyCostModel: hardware-adaptive online verify cost model & censored survival calibration
//   - build_root_suffix_plan / build_hybrid_tree_df2 / build_hybrid_tree_dspark:
//       confidence-shaped adaptive spine + sparse high-entropy runner-up forks + conditioned neural continuations +
//       spine-tail suffix extension + post-fork suffix-echo chain grafting + prefix-closed expected-gain knapsack
//   - Lossless tree verification: bit-identical greedy, direct-draw top-K sampled (100% parity with ink_sample_top),
//       and multi-child Leviathan residual rejection sampling
//   - InkSpecTelemetry: full Standard Speculative Telemetry Contract with single-line [SPEC_STATS] JSON output
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ink2 {

inline constexpr int kInkHybridMaxTree = 32;
inline constexpr int kInkHybridMaxDraftNodes = 24;
inline constexpr int kInkHybridDefaultBudget = 16;
inline constexpr int kInkDf2DraftSteps = 7;
inline constexpr int kInkDf2TopK = 4;
inline constexpr int kInkDf2MaxForks = 4;

// ---- Configuration (opt-in, default OFF) ----
struct InkSpecTreeConfig {
    int  draft_tree = 0;      // 0 = OFF (default); 1 = auto (budget 16); 2..24 = explicit max_nodes
    bool adapt      = true;   // false forces branching when candidates exist (parity/stress testing)
    bool determ     = false;  // true freezes timing curves to deterministic priors
    bool spec_stats = false;  // --spec-stats / STRATA_SPEC_STATS=1 / INK_SPEC_STATS=1 (default OFF)

    bool enabled() const noexcept { return draft_tree > 0; }
    int  max_nodes() const noexcept {
        if (draft_tree <= 0) return 0;
        if (draft_tree == 1) return kInkHybridDefaultBudget;
        return std::max(2, std::min(kInkHybridMaxDraftNodes, draft_tree));
    }

    static bool env_truthy(const char* name) noexcept {
        const char* e = std::getenv(name);
        if (!e || !*e) return false;
        return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
    }

    static bool env_falsy_explicit(const char* name) noexcept {
        const char* e = std::getenv(name);
        if (!e || !*e) return false;
        return e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N';
    }

    static InkSpecTreeConfig resolve(int cli_draft_tree, bool cli_spec_stats) noexcept {
        InkSpecTreeConfig c{};
        int dt = cli_draft_tree;
        if (dt < 0) {
            const char* e = std::getenv("STRATA_INK_DRAFT_TREE");
            if (!e || !*e) e = std::getenv("INK_DRAFT_TREE");
            if (e && *e) dt = std::atoi(e);
            else dt = 0;
        }
        c.draft_tree = (dt > 0) ? std::min(kInkHybridMaxDraftNodes, dt) : 0;
        if (env_falsy_explicit("STRATA_INK_DRAFT_TREE_ADAPT")) c.adapt = false;
        if (env_truthy("STRATA_INK_DRAFT_TREE_DETERM")) c.determ = true;
        c.spec_stats = cli_spec_stats || env_truthy("STRATA_SPEC_STATS") || env_truthy("INK_SPEC_STATS");
        return c;
    }
};

// ---- Node Provenance & Hybrid Tree Plan ----
enum class InkDraftSource : uint8_t {
    ROOT              = 0,
    DFLASH2_SPINE     = 1,
    DFLASH2_FORK      = 2,
    DFLASH2_FORK_CONT = 3,
    DSPARK_SPINE      = 4,
    DSPARK_FORK       = 5,
    SUFFIX_SPINE      = 6,
    POST_FORK_SUFFIX  = 7,
};

// Host-side mirror of GPU df2::Df2TreeCand (POD layout shared across CUDA & CPU tests)
struct InkDf2TreeCand {
    int32_t ids[kInkDf2DraftSteps] = {};
    float   conf[kInkDf2DraftSteps] = {};
    int32_t top_ids[kInkDf2DraftSteps][kInkDf2TopK] = {};
    float   top_probs[kInkDf2DraftSteps][kInkDf2TopK] = {};
    int32_t n_forks = 0;
    int32_t fork_step[kInkDf2MaxForks] = {-1, -1, -1, -1};
    int32_t fork_alt_id[kInkDf2MaxForks] = {-1, -1, -1, -1};
    float   fork_alt_prob[kInkDf2MaxForks] = {};
    int32_t fork_next1_id[kInkDf2MaxForks] = {-1, -1, -1, -1};
    float   fork_next1_prob[kInkDf2MaxForks] = {};
    int32_t fork_next2_id[kInkDf2MaxForks] = {-1, -1, -1, -1};
    float   fork_next2_prob[kInkDf2MaxForks] = {};
};

// Lightweight read-only view of DSpark's connected beam pool
struct InkDsparkPoolView {
    const int32_t* tok    = nullptr;
    const int8_t*  parent = nullptr;
    const uint8_t* depth  = nullptr;
    const float*   logp   = nullptr;
    int            cnt    = 0;
};

struct InkHybridPlan {
    int            M = 0;
    int32_t        tok[kInkHybridMaxTree] = {};
    int8_t         parent[kInkHybridMaxTree] = {};
    uint8_t        depth[kInkHybridMaxTree] = {};
    InkDraftSource source[kInkHybridMaxTree] = {};
    uint8_t        is_primary_spine[kInkHybridMaxTree] = {};
    float          node_prob[kInkHybridMaxTree] = {};   // local conditional prob given parent
    float          reach_prob[kInkHybridMaxTree] = {};  // cumulative reach prob from root
    bool           used_root_suffix = false;
    bool           used_dflash2 = false;
    bool           used_dspark = false;

    void init_root(int32_t anchor_tok) noexcept {
        M = 1;
        tok[0] = anchor_tok;
        parent[0] = -1;
        depth[0] = 0;
        source[0] = InkDraftSource::ROOT;
        is_primary_spine[0] = 1;
        node_prob[0] = 1.0f;
        reach_prob[0] = 1.0f;
        used_root_suffix = false;
        used_dflash2 = false;
        used_dspark = false;
    }

    int find_child(int par, int32_t token_id) const noexcept {
        for (int i = par + 1; i < M; ++i) {
            if ((int)parent[i] == par && tok[i] == token_id) return i;
        }
        return -1;
    }

    int add_node(int par, int32_t token_id, InkDraftSource src, bool primary, float p_step, float p_reach) noexcept {
        if (M >= kInkHybridMaxTree || par < 0 || par >= M) return -1;
        const int existing = find_child(par, token_id);
        if (existing >= 0) return existing;
        const int idx = M++;
        tok[idx] = token_id;
        parent[idx] = (int8_t)par;
        depth[idx] = (uint8_t)(depth[par] + 1);
        source[idx] = src;
        is_primary_spine[idx] = primary ? 1 : 0;
        node_prob[idx] = p_step;
        reach_prob[idx] = p_reach;
        return idx;
    }

    bool is_linear() const noexcept {
        if (M <= 1) return true;
        for (int i = 1; i < M; ++i) {
            if ((int)parent[i] != i - 1) return false;
        }
        return true;
    }

    int max_depth() const noexcept {
        int md = 0;
        for (int i = 0; i < M; ++i) md = std::max(md, (int)depth[i]);
        return md;
    }

    int max_branching_width() const noexcept {
        int cnt[kInkHybridMaxTree] = {};
        int mx = 0;
        for (int i = 1; i < M; ++i) {
            const int p = (int)parent[i];
            if (p >= 0 && p < M) {
                ++cnt[p];
                if (cnt[p] > mx) mx = cnt[p];
            }
        }
        return mx;
    }

    double mean_branching_factor() const noexcept {
        int cnt[kInkHybridMaxTree] = {};
        for (int i = 1; i < M; ++i) {
            const int p = (int)parent[i];
            if (p >= 0 && p < M) ++cnt[p];
        }
        int internal = 0;
        int children = 0;
        for (int i = 0; i < M; ++i) {
            if (cnt[i] > 0) {
                ++internal;
                children += cnt[i];
            }
        }
        return internal > 0 ? (double)children / (double)internal : 0.0;
    }

    double expected_emitted() const noexcept {
        double e = 1.0;
        for (int i = 1; i < M; ++i) e += (double)reach_prob[i];
        return e;
    }

    bool validate(int max_allowed_depth = 23) const noexcept {
        if (M < 1 || M > kInkHybridMaxTree) return false;
        if (parent[0] != -1 || depth[0] != 0) return false;
        for (int i = 1; i < M; ++i) {
            const int p = (int)parent[i];
            if (p < 0 || p >= i) return false;
            if ((int)depth[i] != (int)depth[p] + 1) return false;
            if ((int)depth[i] > max_allowed_depth) return false;
            for (int j = p + 1; j < i; ++j) {
                if ((int)parent[j] == p && tok[j] == tok[i]) return false;  // duplicate sibling
            }
        }
        return true;
    }
};

// ---- Two-Zone Rolling-Hash 3..8-Gram Suffix-Echo Matcher ----
class InkSuffixMatcher {
public:
    static constexpr uint32_t kHashBuckets = 16384;  // power of 2
    static constexpr int      kBucketSlots = 8;      // 8 most recent positions per bucket (512 KiB total)
    static constexpr int      kMaxLookback = 32768;

    InkSuffixMatcher() = default;

    void reset() {
        hist_.clear();
        gen_start_pos_ = 0;
        expected_next_pos_ = -1;
        in_decode_ = false;
        failed_wr_ = 0;
        failed_cnt_ = 0;
        indexed_up_to_ = 0;
        if (!buckets_.empty()) {
            std::fill(buckets_.begin(), buckets_.end(), -1);
            std::fill(bucket_wr_.begin(), bucket_wr_.end(), 0);
        }
    }

    bool tables_allocated() const noexcept { return !buckets_.empty(); }

    void begin_request(int anchor_pos) {
        if (!in_decode_ || expected_next_pos_ < 0 || anchor_pos < expected_next_pos_ || anchor_pos > expected_next_pos_ + 2) {
            gen_start_pos_ = std::max(0, anchor_pos);
            failed_wr_ = 0;
            failed_cnt_ = 0;
            if ((size_t)anchor_pos < hist_.size()) {
                hist_.resize((size_t)std::max(0, anchor_pos));
                indexed_up_to_ = std::min<int>(indexed_up_to_, (int)hist_.size());
            }
            in_decode_ = true;
        }
    }

    void sync_tokens(int p0, const int32_t* toks, int n) {
        if (p0 < 0 || n <= 0 || !toks) return;
        const bool mid_decode_step = (p0 > 0 && in_decode_ && n == 1 && p0 == expected_next_pos_);
        if (p0 == 0) {
            reset();
        }
        ensure_tables();
        const size_t need = (size_t)(p0 + n);
        if (hist_.size() < need) hist_.resize(need, -1);
        for (int i = 0; i < n; ++i) {
            hist_[(size_t)(p0 + i)] = toks[i];
        }
        const int idx_start = std::max(2, std::min(indexed_up_to_, p0));
        const int idx_end = p0 + n;
        for (int p = idx_start; p < idx_end; ++p) {
            index_pos(p);
        }
        indexed_up_to_ = std::max(indexed_up_to_, idx_end);
        expected_next_pos_ = p0 + n;
        in_decode_ = mid_decode_step;
    }

    void set_anchor_token(int anchor_pos, int32_t anchor_tok) {
        if (anchor_pos < 0) return;
        ensure_tables();
        const size_t need = (size_t)(anchor_pos + 1);
        if (hist_.size() < need) hist_.resize(need, -1);
        hist_[(size_t)anchor_pos] = anchor_tok;
        if (anchor_pos >= 2) index_pos(anchor_pos);
        indexed_up_to_ = std::max(indexed_up_to_, anchor_pos + 1);
    }

    void record_anchor_and_emitted(int anchor_pos, int32_t anchor_tok, const int32_t* emitted, int n_emit) {
        if (anchor_pos < 0) return;
        ensure_tables();
        const size_t need = (size_t)(anchor_pos + std::max(1, n_emit));
        if (hist_.size() < need) hist_.resize(need, -1);
        hist_[(size_t)anchor_pos] = anchor_tok;
        if (anchor_pos >= 2) index_pos(anchor_pos);
        for (int i = 0; i + 1 < n_emit; ++i) {
            const int p = anchor_pos + 1 + i;
            hist_[(size_t)p] = emitted[i];
            if (p >= 2) index_pos(p);
        }
        indexed_up_to_ = std::max(indexed_up_to_, anchor_pos + std::max(1, n_emit));
        expected_next_pos_ = anchor_pos + std::max(1, n_emit);
    }

    void truncate(int keep_len) {
        if (keep_len < 0) keep_len = 0;
        if ((size_t)keep_len < hist_.size()) {
            hist_.resize((size_t)keep_len);
            indexed_up_to_ = std::min(indexed_up_to_, keep_len);
        }
        expected_next_pos_ = keep_len;
    }

    const std::vector<int32_t>& history() const noexcept { return hist_; }
    int gen_start_pos() const noexcept { return gen_start_pos_; }
    void set_gen_start_pos(int pos) noexcept { gen_start_pos_ = std::max(0, pos); }

    void mark_failed(int32_t a, int32_t b) noexcept {
        const uint64_t k = pack_pair(a, b);
        for (int i = 0; i < failed_cnt_; ++i) {
            if (failed_[i] == k) return;
        }
        failed_[failed_wr_] = k;
        failed_wr_ = (failed_wr_ + 1) & 63;
        if (failed_cnt_ < 64) ++failed_cnt_;
    }

    bool is_failed(int32_t a, int32_t b) const noexcept {
        const uint64_t k = pack_pair(a, b);
        for (int i = 0; i < failed_cnt_; ++i) {
            if (failed_[i] == k) return true;
        }
        return false;
    }

    // Two-zone suffix lookup:
    //   key[0..klen-1] is the ending n-gram context (up to 8 tokens).
    //   Searches Zone 1 (generated span [gen_start_pos..anchor_pos-1]) first, then Zone 2 (prompt span).
    //   Returns continuation length (0..max_cont), setting *out_match_n and *out_from_gen.
    int find_continuation(
        const int32_t* key,
        int klen,
        int anchor_pos,
        int min_n_gen,
        int min_n_prompt,
        int max_cont,
        int32_t* out_cont,
        int* out_match_n = nullptr,
        bool* out_from_gen = nullptr) const noexcept {
        if (!key || !out_cont || max_cont <= 0 || klen < 3 || anchor_pos < 4 || (int)hist_.size() < anchor_pos) {
            return 0;
        }
        const int32_t t0 = key[klen - 3];
        const int32_t t1 = key[klen - 2];
        const int32_t t2 = key[klen - 1];
        if (t0 < 0 || t1 < 0 || t2 < 0) return 0;

        const uint32_t b = hash3(t0, t1, t2);
        const int hi_lim = std::min(anchor_pos - 1, (int)hist_.size() - 1);
        const int lo_far = std::max(2, anchor_pos - kMaxLookback);

        int best_pos = -1;
        int best_n = 0;
        bool best_gen = false;

        auto consider_pos = [&](int p) noexcept {
            if (p < lo_far || p >= hi_lim) return;  // need p + 1 < anchor_pos
            if (hist_[(size_t)p] != t2 || hist_[(size_t)(p - 1)] != t1 || hist_[(size_t)(p - 2)] != t0) return;
            const int32_t c0 = hist_[(size_t)(p + 1)];
            if (c0 < 0 || is_failed(t2, c0)) return;
            int n = 3;
            const int max_n = std::min(8, klen);
            while (n < max_n && p - n >= 0 && hist_[(size_t)(p - n)] == key[klen - 1 - n]) ++n;
            const bool is_gen = (p >= gen_start_pos_);
            const int req_n = is_gen ? min_n_gen : min_n_prompt;
            if (n < req_n) return;
            // Prefer generated zone over prompt zone when match length is >= req_n; inside same zone prefer longer match then recency
            const int score_new = (is_gen ? 100 : 0) + n;
            const int score_old = (best_pos >= 0) ? ((best_gen ? 100 : 0) + best_n) : -1;
            if (score_new > score_old || (score_new == score_old && p > best_pos)) {
                best_pos = p;
                best_n = n;
                best_gen = is_gen;
            }
        };

        // 1. O(1) hash bucket lookup
        if (!buckets_.empty()) {
            const int* slot_arr = buckets_.data() + (size_t)b * kBucketSlots;
            for (int s = 0; s < kBucketSlots; ++s) {
                const int p = slot_arr[s];
                if (p >= 2) consider_pos(p);
            }
        }

        // 2. Bounded recent-tail scan (256 tokens) so saturated common 3-grams never miss immediate self-repetition
        const int recent_lo = std::max(2, hi_lim - 256);
        for (int p = hi_lim - 1; p >= recent_lo; --p) {
            if (hist_[(size_t)p] == t2) consider_pos(p);
        }

        if (best_pos < 0) return 0;

        int cnt = 0;
        for (int k = 1; k <= max_cont && (best_pos + k) < anchor_pos && (best_pos + k) < (int)hist_.size(); ++k) {
            const int32_t ct = hist_[(size_t)(best_pos + k)];
            if (ct < 0) break;
            out_cont[cnt++] = ct;
        }
        if (cnt <= 0) return 0;
        if (out_match_n) *out_match_n = best_n;
        if (out_from_gen) *out_from_gen = best_gen;
        return cnt;
    }

private:
    static uint64_t pack_pair(int32_t a, int32_t b) noexcept {
        return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    }

    static uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL;
        x ^= (uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL;
        x ^= (uint64_t)(uint32_t)c * 0x94D049BB133111EBULL;
        x ^= (x >> 30);
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= (x >> 27);
        return (uint32_t)(x & (kHashBuckets - 1));
    }

    void ensure_tables() {
        if (buckets_.empty()) {
            buckets_.assign((size_t)kHashBuckets * kBucketSlots, -1);
            bucket_wr_.assign(kHashBuckets, 0);
        }
    }

    void index_pos(int p) noexcept {
        if (p < 2 || p >= (int)hist_.size() || buckets_.empty()) return;
        const int32_t t0 = hist_[(size_t)(p - 2)];
        const int32_t t1 = hist_[(size_t)(p - 1)];
        const int32_t t2 = hist_[(size_t)p];
        if (t0 < 0 || t1 < 0 || t2 < 0) return;
        const uint32_t b = hash3(t0, t1, t2);
        const int wr = bucket_wr_[b];
        buckets_[(size_t)b * kBucketSlots + wr] = p;
        bucket_wr_[b] = (uint8_t)((wr + 1) & (kBucketSlots - 1));
    }

    std::vector<int32_t> hist_;
    std::vector<int>     buckets_;
    std::vector<uint8_t> bucket_wr_;
    int                  gen_start_pos_ = 0;
    int                  expected_next_pos_ = -1;
    bool                 in_decode_ = false;
    int                  indexed_up_to_ = 0;
    uint64_t             failed_[64] = {};
    int                  failed_wr_ = 0;
    int                  failed_cnt_ = 0;
};

// ---- Hardware-Adaptive Online Verify Cost & Calibration Model ----
// Models the empirical verify latency curve across sparse-MoE looped-transformer depths:
//   verify_ms(M) = base_ms + row_slope_ms * (M - 1) + ctx_term(M, pos) + sampled_head(M)
// Fits (base_ms, row_slope_ms) online via regularized least squares across observed M buckets,
// automatically adapting to any GPU (sm_70..sm_120) with strictly monotonic marginal cost.
struct InkVerifyCostModel {
    bool   determ = false;
    double draft_ms = 3.0;            // EWMA neural draft latency (ms)
    double trunk_base_ms = 12.5;      // M=1 verify intercept (ms)
    double moe_scale_ms = 2.85;       // marginal verify cost per extra node (ms/node)
    double plain_base_ms = 12.5;      // EWMA M=1 verify latency (ms)
    double verify_slope_ms = 2.85;    // marginal verify cost per extra node (ms/node)
    double sampled_head_ms = 0.80;    // extra head_logits + topk cost in sampled mode
    double ctx_kv_ms_per_1k = 0.35;   // KV read cost per 1K context tokens
    double obs_verify_ms[kInkHybridMaxTree + 1] = {};
    uint32_t obs_verify_cnt[kInkHybridMaxTree + 1] = {};

    // Per-request survival calibration & suffix survival EWMAs
    double obs_acc_ema = 0.72;
    double obs_pred_ema = 0.72;
    double cal_gamma = 1.00;
    double ema_neural_rate = 0.16;
    double pld_gen_p = 0.92;
    double pld_prompt_p = 0.88;
    int    pld_consec_hits = 0;

    void reset_request() noexcept {
        obs_acc_ema = 0.72;
        obs_pred_ema = 0.72;
        cal_gamma = 1.00;
        ema_neural_rate = 0.16;
        pld_gen_p = 0.92;
        pld_prompt_p = 0.88;
        pld_consec_hits = 0;
    }

    double ctx_term_ms(int m, int anchor_pos) const noexcept {
        const double k1k = (double)std::max(0, anchor_pos) * (1.0 / 1024.0);
        const double row_fac = 1.0 + 0.25 * (double)std::max(0, m - 1);
        return ctx_kv_ms_per_1k * k1k * row_fac;
    }

    double plain_ms(int anchor_pos, bool sampled) const noexcept {
        return plain_base_ms + (sampled ? sampled_head_ms : 0.0) + ctx_term_ms(1, anchor_pos);
    }

    double verify_ms(int m, int anchor_pos, bool sampled) const noexcept {
        if (m <= 1) return plain_ms(anchor_pos, sampled);
        // Smooth, strictly monotonic linear cost curve fitted online by refit_moe_curve()
        const double base = plain_base_ms + verify_slope_ms * (double)(m - 1);
        return base + (sampled ? sampled_head_ms * (1.0 + 0.05 * (double)(m - 1)) : 0.0) + ctx_term_ms(m, anchor_pos);
    }

    void refit_moe_curve() noexcept {
        // Weighted ridge regression of y = plain_base_ms + verify_slope_ms * (m - 1) over observed buckets
        // with gentle prior anchor so 1-2 buckets never diverge.
        constexpr double prior_w = 1.00;
        constexpr double x_p1 = 0.0, y_p1 = 12.5;
        constexpr double x_p8 = 7.0, y_p8 = 12.5 + 2.85 * 7.0;
        double sw = 2.0 * prior_w;
        double sx = prior_w * (x_p1 + x_p8);
        double sy = prior_w * (y_p1 + y_p8);
        double sxx = prior_w * (x_p1 * x_p1 + x_p8 * x_p8);
        double sxy = prior_w * (x_p1 * y_p1 + x_p8 * y_p8);
        int n_obs_buckets = 0;
        for (int m = 1; m <= kInkHybridMaxTree; ++m) {
            if (obs_verify_cnt[m] == 0 || obs_verify_ms[m] <= 0.5) continue;
            const double w = std::min(8.0, (double)obs_verify_cnt[m]);
            const double x = (double)(m - 1);
            const double y = obs_verify_ms[m];
            sw += w;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
            ++n_obs_buckets;
        }
        if (n_obs_buckets == 0) return;
        const double det = sw * sxx - sx * sx;
        if (det > 1e-6) {
            const double a = (sxx * sy - sx * sxy) / det;
            const double b = (sw * sxy - sx * sy) / det;
            if (std::isfinite(a) && std::isfinite(b)) {
                plain_base_ms = std::max(1.5, std::min(120.0, a));
                verify_slope_ms = std::max(0.15, std::min(12.0, b));
                trunk_base_ms = plain_base_ms;
                moe_scale_ms = verify_slope_ms;
            }
        }
    }

    void observe_timing(int m, int anchor_pos, bool sampled, double measured_draft_ms, double measured_verify_ms) noexcept {
        if (determ) return;
        if (measured_draft_ms > 0.05 && measured_draft_ms < 250.0) {
            draft_ms = 0.85 * draft_ms + 0.15 * measured_draft_ms;
        }
        if (measured_verify_ms > 0.2 && measured_verify_ms < 2000.0 && m >= 1 && m <= kInkHybridMaxTree) {
            const double adj = std::max(0.5, measured_verify_ms - ctx_term_ms(m, anchor_pos)
                                        - (sampled ? sampled_head_ms * (1.0 + 0.05 * (double)(m - 1)) : 0.0));
            if (obs_verify_cnt[m] == 0) obs_verify_ms[m] = adj;
            else obs_verify_ms[m] = 0.80 * obs_verify_ms[m] + 0.20 * adj;
            ++obs_verify_cnt[m];
            refit_moe_curve();
        }
    }

    void observe_suffix_outcome(InkSuffixMatcher& matcher, int32_t anchor_tok, int32_t first_cont,
                                bool from_gen, int n_draft, int n_emit) noexcept {
        const int n_acc = std::max(0, n_emit - 1);
        double& tp = from_gen ? pld_gen_p : pld_prompt_p;
        if (n_acc == 0 && first_cont >= 0) {
            matcher.mark_failed(anchor_tok, first_cont);
            tp = std::max(0.28, 0.82 * tp + 0.18 * 0.08);
            pld_consec_hits = 0;
        } else {
            if (n_acc >= 6) ++pld_consec_hits;
            else pld_consec_hits = 0;
            const double trials = (double)n_acc + ((n_acc < n_draft) ? 1.0 : 0.0);
            if (trials > 0.0) {
                const double ph = (double)n_acc / trials;
                tp = std::max(0.28, std::min(0.965, 0.80 * tp + 0.20 * ph));
            }
        }
    }

    void observe_neural_outcome(const InkHybridPlan& plan, int n_emit, const int32_t* path,
                                int anchor_pos, bool sampled) noexcept {
        // Censored survival calibration on primary spine neural tokens
        int spine_tested = 0;
        for (int k = 1; k < plan.M; ++k) {
            if (!plan.is_primary_spine[k]) continue;
            if (plan.source[k] != InkDraftSource::DFLASH2_SPINE && plan.source[k] != InkDraftSource::DSPARK_SPINE) continue;
            const int d = (int)plan.depth[k];
            if (d > n_emit) break;
            const bool accepted = (d < n_emit && path[d] == k);
            const double rp = std::max(0.03, std::min(0.992, (double)plan.node_prob[k]));
            obs_acc_ema  = 0.93 * obs_acc_ema  + 0.07 * (accepted ? 1.0 : 0.0);
            obs_pred_ema = 0.93 * obs_pred_ema + 0.07 * rp;
            ++spine_tested;
            if (!accepted) break;
        }
        if (spine_tested > 0) {
            const double ac = std::max(0.18, std::min(0.95, obs_acc_ema));
            const double pc = std::max(0.18, std::min(0.94, obs_pred_ema));
            cal_gamma = std::max(0.85, std::min(1.06, std::log(ac) / std::log(pc)));
        }
        const double step_ms = (plan.used_root_suffix ? 0.0 : draft_ms) + verify_ms(plan.M, anchor_pos, sampled);
        const double rate = (double)n_emit / std::max(0.5, step_ms);
        ema_neural_rate = 0.82 * ema_neural_rate + 0.18 * rate;
        // Confirm sustained verbatim-copy regime only after full-block neural accepts (n_emit - 1 >= 7)
        if (n_emit - 1 >= 7) ++pld_consec_hits;
        else if (n_emit - 1 <= 4) pld_consec_hits = 0;
    }
};

// ---- Graph-friendly bucket snapping ----
inline bool is_graph_bucket(int m) noexcept {
    return (m <= 8) || (m == 10) || (m == 12) || (m == 16) || (m == 20) || (m == 24);
}

// ---- Choice A: Zero-Draft Root Suffix-Echo Linear Spine (high-copy edit acceleration) ----
inline bool build_root_suffix_plan(
    const InkSuffixMatcher& matcher,
    const InkVerifyCostModel& cost,
    int32_t anchor_tok,
    int anchor_pos,
    int max_nodes,
    int max_depth,
    bool sampled,
    InkHybridPlan& out_plan,
    int32_t& out_first_cont,
    bool& out_from_gen) noexcept {
    out_first_cont = -1;
    out_from_gen = false;
    // Skip neural drafting ONLY once consecutive full-block accepts confirm a sustained verbatim-copy block
    // (prevents blind suffix misses at code/agentic/edit divergence sites where DFlash-2 sees the edit in hidden taps!).
    if (cost.pld_consec_hits < 2) return false;
    const auto& hist = matcher.history();
    if (anchor_pos < 8 || (int)hist.size() <= anchor_pos || max_nodes < 4 || max_depth < 3) return false;

    const int klen = std::min(8, anchor_pos + 1);
    int32_t rkey[8];
    for (int j = 0; j < klen; ++j) {
        const int32_t tv = hist[(size_t)(anchor_pos - klen + 1 + j)];
        if (tv < 0) return false;
        rkey[j] = tv;
    }
    // Cap root suffix-echo at M <= 8 initially (zero-spill k_ink_flash_gqa_splitk + zero draft ms),
    // expanding to M <= 10/12 only on sustained verbatim streaks where linear marginal verify cost still wins.
    const int prog_cap = (cost.pld_consec_hits >= 5) ? 11 : ((cost.pld_consec_hits >= 3) ? 9 : 7);
    const int cap_k = std::min(max_depth, std::min(max_nodes - 1, prog_cap));
    if (cap_k < 3) return false;

    int32_t cont[24] = {};
    int match_n = 0;
    bool from_gen = false;
    const int nc = matcher.find_continuation(rkey, klen, anchor_pos, 6, 7, cap_k, cont, &match_n, &from_gen);
    if (nc < 6) return false;

    const double base_p = from_gen ? cost.pld_gen_p : cost.pld_prompt_p;
    double p_step = (match_n >= 7 && base_p >= 0.65) ? std::max(base_p * 1.06, 0.965) : (base_p * 1.03);
    p_step = std::max(0.30, std::min(0.980, p_step));

    double best_rate = -1.0;
    int best_m = 4;
    double cum = 1.0;
    double e_tok = 1.0;
    for (int k = 1; k <= nc; ++k) {
        cum *= p_step;
        e_tok += cum;
        const int m = 1 + k;
        if (m < 4) continue;
        if (!is_graph_bucket(m)) continue;
        const double r = e_tok / std::max(0.5, cost.verify_ms(m, anchor_pos, sampled));  // zero draft ms!
        if (r > best_rate) { best_rate = r; best_m = m; }
    }
    if (best_rate < 0.0) return false;
    const double ref_rate = std::max(1.0 / std::max(0.5, cost.plain_ms(anchor_pos, sampled)), cost.ema_neural_rate);
    if (best_rate < ref_rate * 0.98) return false;

    out_plan.init_root(anchor_tok);
    out_plan.used_root_suffix = true;
    double c_reach = 1.0;
    for (int k = 0; k < best_m - 1; ++k) {
        c_reach *= p_step;
        out_plan.add_node(k, cont[k], InkDraftSource::SUFFIX_SPINE, true, (float)p_step, (float)c_reach);
    }
    out_first_cont = cont[0];
    out_from_gen = from_gen;
    return true;
}

// Helper: build the last up-to-8 token context key ending at tree node `node_id`
inline int build_node_context_key(
    const InkSuffixMatcher& matcher,
    int anchor_pos,
    const InkHybridPlan& plan,
    int node_id,
    int32_t out_key[8]) noexcept {
    int32_t path_toks[kInkHybridMaxTree];
    int plen = 0;
    int cur = node_id;
    while (cur >= 0 && plen < kInkHybridMaxTree) {
        path_toks[plen++] = plan.tok[cur];
        cur = (int)plan.parent[cur];
    }
    // Reverse path_toks[0..plen-1] -> root..node_id
    int klen = 0;
    const int need_hist = std::max(0, 8 - plen);
    const auto& hist = matcher.history();
    if (need_hist > 0 && anchor_pos > 0 && (int)hist.size() >= anchor_pos) {
        const int h_start = std::max(0, anchor_pos - need_hist);
        for (int i = h_start; i < anchor_pos && klen < 8; ++i) {
            if (hist[(size_t)i] < 0) return 0;
            out_key[klen++] = hist[(size_t)i];
        }
    }
    const int take_start = std::min(plen, 8 - klen);
    for (int i = take_start - 1; i >= 0 && klen < 8; --i) {
        out_key[klen++] = path_toks[i];
    }
    return klen;
}

// Helper: prefix-closed expected-gain knapsack candidate pool
struct InkCandNode {
    int            parent = -1;       // index in candidate array
    int32_t        tok = 0;
    uint8_t        depth = 0;
    InkDraftSource source = InkDraftSource::ROOT;
    bool           primary = false;
    float          node_prob = 1.0f;
    float          reach_prob = 1.0f;
};

// Select optimal prefix-closed connected subtree from `cands` maximizing E[emit(M)] / (draft_ms + verify_ms(M, pos, sampled))
inline void finalize_knapsack_plan(
    const std::vector<InkCandNode>& cands,
    const InkVerifyCostModel& cost,
    int anchor_pos,
    int max_nodes,
    int max_depth,
    bool sampled,
    bool allow_plain_m1,
    bool force_branch,
    bool is_dflash2,
    InkHybridPlan& out_plan) noexcept {
    const int N = (int)cands.size();
    if (N <= 0) return;

    const int cap = std::max(1, std::min(max_nodes, std::min(kInkHybridMaxDraftNodes, N)));
    std::vector<uint8_t> picked(N, 0);
    std::vector<int> order;
    order.reserve(cap);
    picked[0] = 1;
    order.push_back(0);

    // Greedy prefix-closed frontier expansion: always pick the unpicked node whose parent is already picked
    // with the highest reach_prob (ties broken by primary spine, then smaller depth).
    while ((int)order.size() < cap) {
        int best_i = -1;
        float best_r = -1.0f;
        for (int i = 1; i < N; ++i) {
            if (picked[i]) continue;
            const int p = cands[i].parent;
            if (p < 0 || !picked[p]) continue;
            if ((int)cands[i].depth > max_depth) continue;
            // When forcing branching (adapt=0), boost the first non-primary fork slightly so parity/stress tests always exercise branching
            float r = cands[i].reach_prob;
            if (force_branch && !cands[i].primary && (int)order.size() <= 4) r = std::max(r, 0.99f);
            if (best_i < 0 || r > best_r + 1e-7f ||
                (std::fabs(r - best_r) <= 1e-7f &&
                 (cands[i].primary > cands[best_i].primary ||
                  (cands[i].primary == cands[best_i].primary && cands[i].depth < cands[best_i].depth)))) {
                best_i = i;
                best_r = r;
            }
        }
        if (best_i < 0 || (!force_branch && best_r < 0.015f)) break;
        picked[best_i] = 1;
        order.push_back(best_i);
    }

    // Choose optimal prefix size M* along `order` over graph-friendly buckets
    const int K = (int)order.size();
    double e_pref[kInkHybridMaxTree + 1] = {};
    e_pref[1] = 1.0;
    for (int m = 2; m <= K; ++m) {
        e_pref[m] = e_pref[m - 1] + (double)cands[order[m - 1]].reach_prob;
    }

    int best_m = std::min(K, 2);
    double best_rate = -1.0;
    const int start_m = allow_plain_m1 ? 1 : std::min(K, 2);
    for (int m = start_m; m <= K; ++m) {
        if (m > 1 && !is_graph_bucket(m)) continue;
        // For M == 1 after neural draft already ran, remaining time is just plain_ms(anchor_pos)
        const double step_ms = (m == 1)
            ? cost.plain_ms(anchor_pos, sampled)
            : (cost.draft_ms + cost.verify_ms(m, anchor_pos, sampled));
        const double rate = e_pref[m] / std::max(0.5, step_ms);
        if (rate > best_rate) {
            best_rate = rate;
            best_m = m;
        }
    }
    if (force_branch && best_m < std::min(K, 4)) best_m = std::min(K, 4);

    // Emit topological InkHybridPlan
    out_plan.init_root(cands[0].tok);
    out_plan.used_dflash2 = is_dflash2;
    out_plan.used_dspark = !is_dflash2;
    std::vector<int> remap(N, -1);
    remap[0] = 0;
    for (int k = 1; k < best_m; ++k) {
        const int ci = order[k];
        const int par_new = remap[cands[ci].parent];
        if (par_new < 0) continue;
        const int nid = out_plan.add_node(par_new, cands[ci].tok, cands[ci].source, cands[ci].primary,
                                          cands[ci].node_prob, cands[ci].reach_prob);
        remap[ci] = nid;
    }
}

// Helper: attach post-fork suffix-echo continuation chains off a candidate node inside `cands`
inline void attach_suffix_extension_to_cand(
    const InkSuffixMatcher& matcher,
    const InkVerifyCostModel& cost,
    int anchor_pos,
    std::vector<InkCandNode>& cands,
    int node_cand_idx,
    int max_depth,
    int max_ext,
    InkDraftSource src,
    bool is_primary) {
    if (max_ext <= 0 || node_cand_idx < 0 || node_cand_idx >= (int)cands.size()) return;
    if ((int)cands[node_cand_idx].depth >= max_depth) return;

    // Reconstruct path from root to node_cand_idx
    int32_t path_toks[kInkHybridMaxTree];
    int plen = 0;
    int cur = node_cand_idx;
    while (cur >= 0 && plen < kInkHybridMaxTree) {
        path_toks[plen++] = cands[cur].tok;
        cur = cands[cur].parent;
    }
    int32_t key[8];
    int klen = 0;
    const int need_hist = std::max(0, 8 - plen);
    const auto& hist = matcher.history();
    if (need_hist > 0 && anchor_pos > 0 && (int)hist.size() >= anchor_pos) {
        const int h_start = std::max(0, anchor_pos - need_hist);
        for (int i = h_start; i < anchor_pos && klen < 8; ++i) {
            if (hist[(size_t)i] < 0) return;
            key[klen++] = hist[(size_t)i];
        }
    }
    const int take_start = std::min(plen, 8 - klen);
    for (int i = take_start - 1; i >= 0 && klen < 8; --i) key[klen++] = path_toks[i];
    if (klen < 3) return;

    int32_t cont[16] = {};
    int match_n = 0;
    bool from_gen = false;
    const int room = std::min(max_ext, std::min(16, max_depth - (int)cands[node_cand_idx].depth));
    if (room <= 0) return;
    const int nc = matcher.find_continuation(key, klen, anchor_pos, 3, 4, room, cont, &match_n, &from_gen);
    if (nc <= 0) return;

    const double base_p = from_gen ? cost.pld_gen_p : cost.pld_prompt_p;
    const double step_p = std::max(0.32, std::min(0.95, base_p * (match_n >= 5 ? 1.03 : 0.96)));
    int par = node_cand_idx;
    double r = (double)cands[node_cand_idx].reach_prob;
    for (int k = 0; k < nc && (int)cands.size() < 96; ++k) {
        // Avoid duplicating an existing child of `par`
        int dup = -1;
        for (int j = par + 1; j < (int)cands.size(); ++j) {
            if (cands[j].parent == par && cands[j].tok == cont[k]) { dup = j; break; }
        }
        if (dup >= 0) {
            par = dup;
            r = std::max(r * step_p, (double)cands[dup].reach_prob);
            continue;
        }
        r *= step_p;
        if (r < 0.02) break;
        InkCandNode cn{};
        cn.parent = par;
        cn.tok = cont[k];
        cn.depth = (uint8_t)(cands[par].depth + 1);
        cn.source = src;
        cn.primary = is_primary;
        cn.node_prob = (float)step_p;
        cn.reach_prob = (float)r;
        par = (int)cands.size();
        cands.push_back(cn);
    }
}

// ---- Choice C1: DFlash-2 Hybrid Spine + Sparse Forks + Conditioned Fork Continuations + Post-Fork Suffix Grafting ----
inline void build_hybrid_tree_df2(
    const InkDf2TreeCand& df2,
    const InkSuffixMatcher& matcher,
    const InkVerifyCostModel& cost,
    const InkSpecTreeConfig& cfg,
    int32_t anchor_tok,
    int anchor_pos,
    int max_nodes,
    int max_depth,
    bool sampled,
    double conf_pow,
    InkHybridPlan& out_plan) {
    const double eff_pow = std::max(0.65, std::min(1.45, conf_pow * cost.cal_gamma));
    auto cal_p = [&](float raw_p) -> float {
        const double rp = std::max(0.0, std::min(1.0, (double)raw_p));
        if (rp <= 0.0) return 0.0f;
        return (float)std::max(0.0, std::min(0.995, std::pow(rp, eff_pow)));
    };

    std::vector<InkCandNode> cands;
    cands.reserve(64);
    cands.push_back(InkCandNode{-1, anchor_tok, 0, InkDraftSource::ROOT, true, 1.0f, 1.0f});

    // 1. Primary DFlash-2 spine (depths 1..7)
    int spine_idx[kInkDf2DraftSteps + 1] = {};
    spine_idx[0] = 0;
    double cum = 1.0;
    float spine_p[kInkDf2DraftSteps] = {};
    for (int d = 0; d < kInkDf2DraftSteps && d < max_depth; ++d) {
        const float p = cal_p(df2.conf[d]);
        spine_p[d] = p;
        cum *= (double)p;
        InkCandNode cn{};
        cn.parent = spine_idx[d];
        cn.tok = df2.ids[d];
        cn.depth = (uint8_t)(d + 1);
        cn.source = InkDraftSource::DFLASH2_SPINE;
        cn.primary = true;
        cn.node_prob = p;
        cn.reach_prob = (float)cum;
        spine_idx[d + 1] = (int)cands.size();
        cands.push_back(cn);
    }

    // 2. High-confidence spine-tail suffix-echo extension (only when DFlash-2 confirms all 7 spine tokens!)
    if (max_depth > kInkDf2DraftSteps && spine_idx[kInkDf2DraftSteps] > 0 &&
        cands[spine_idx[kInkDf2DraftSteps]].reach_prob >= 0.55f) {
        attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, spine_idx[kInkDf2DraftSteps],
                                        max_depth, std::min(5, max_depth - kInkDf2DraftSteps), InkDraftSource::SUFFIX_SPINE, true);
    }

    // Check locked-spine linear protection: if primary spine top-1 prob is near 1.0 everywhere early, skip forks
    const bool locked_spine = cfg.adapt && (spine_p[0] >= 0.94f && spine_p[1] >= 0.92f && spine_p[2] >= 0.90f);

    // 3. Sparse high-entropy runner-up forks from DFlash-2 top-4 + conditioned neural continuations + post-fork suffix grafting!
    if (!locked_spine) {
        const float min_fork_p = cfg.adapt ? (sampled ? 0.05f : 0.07f) : 0.001f;
        const float max_p1_for_fork = cfg.adapt ? (sampled ? 0.94f : 0.90f) : 1.0f;

        // 3a. Conditioned neural forks (up to 4 forks with 2-step bilinear continuations!)
        const int nf = std::max(0, std::min(kInkDf2MaxForks, df2.n_forks));
        for (int f = 0; f < nf; ++f) {
            const int fd = df2.fork_step[f];
            const int32_t alt = df2.fork_alt_id[f];
            if (fd < 0 || fd >= kInkDf2DraftSteps || fd >= max_depth || alt < 0) continue;
            const int par = spine_idx[fd];
            if (alt == df2.ids[fd]) continue;
            if (spine_p[fd] > max_p1_for_fork) continue;
            const float p_alt = std::min(std::max(0.0f, 0.995f - spine_p[fd]), cal_p(df2.fork_alt_prob[f]));
            if (p_alt < min_fork_p) continue;
            const float r_alt = cands[par].reach_prob * p_alt;
            if (cfg.adapt && r_alt < 0.04f) continue;

            // Deduplicate sibling under `par`
            int alt_idx = -1;
            for (int j = par + 1; j < (int)cands.size(); ++j) {
                if (cands[j].parent == par && cands[j].tok == alt) { alt_idx = j; break; }
            }
            if (alt_idx < 0) {
                alt_idx = (int)cands.size();
                cands.push_back(InkCandNode{par, alt, (uint8_t)(fd + 1), InkDraftSource::DFLASH2_FORK, false, p_alt, r_alt});
            }
            // Attach post-fork suffix-echo chain off this runner-up fork node!
            attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, alt_idx,
                                            max_depth, 6, InkDraftSource::POST_FORK_SUFFIX, false);

            // Attach conditioned neural continuation step 1 (and step 2)
            if (df2.fork_next1_id[f] >= 0 && fd + 2 <= max_depth) {
                const float p1 = cal_p(df2.fork_next1_prob[f]);
                const float r1 = r_alt * p1;
                if (!cfg.adapt || r1 >= 0.03f) {
                    int c1_idx = -1;
                    for (int j = alt_idx + 1; j < (int)cands.size(); ++j) {
                        if (cands[j].parent == alt_idx && cands[j].tok == df2.fork_next1_id[f]) { c1_idx = j; break; }
                    }
                    if (c1_idx < 0) {
                        c1_idx = (int)cands.size();
                        cands.push_back(InkCandNode{alt_idx, df2.fork_next1_id[f], (uint8_t)(fd + 2),
                                                    InkDraftSource::DFLASH2_FORK_CONT, false, p1, r1});
                    }
                    // Also probe post-fork suffix graft after conditioned continuation 1
                    attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, c1_idx,
                                                    max_depth, 5, InkDraftSource::POST_FORK_SUFFIX, false);

                    if (df2.fork_next2_id[f] >= 0 && fd + 3 <= max_depth) {
                        const float p2 = cal_p(df2.fork_next2_prob[f]);
                        const float r2 = r1 * p2;
                        if (!cfg.adapt || r2 >= 0.03f) {
                            int c2_idx = -1;
                            for (int j = c1_idx + 1; j < (int)cands.size(); ++j) {
                                if (cands[j].parent == c1_idx && cands[j].tok == df2.fork_next2_id[f]) { c2_idx = j; break; }
                            }
                            if (c2_idx < 0) {
                                cands.push_back(InkCandNode{c1_idx, df2.fork_next2_id[f], (uint8_t)(fd + 3),
                                                            InkDraftSource::DFLASH2_FORK_CONT, false, p2, r2});
                            }
                        }
                    }
                }
            }
        }

        // 3b. Additional runner-ups from top-4 across depths 0..4 (for broad entropy / sampled mode)
        for (int d = 0; d < std::min(5, max_depth); ++d) {
            if (spine_p[d] > max_p1_for_fork) continue;
            const int par = spine_idx[d];
            for (int r = 1; r < kInkDf2TopK; ++r) {
                const int32_t alt = df2.top_ids[d][r];
                if (alt < 0 || alt == df2.ids[d]) continue;
                const float p_alt = std::min(std::max(0.0f, 0.995f - spine_p[d]), cal_p(df2.top_probs[d][r]));
                if (p_alt < min_fork_p) continue;
                const float reach = cands[par].reach_prob * p_alt;
                if (cfg.adapt && reach < 0.045f) continue;
                bool dup = false;
                for (int j = par + 1; j < (int)cands.size(); ++j) {
                    if (cands[j].parent == par && cands[j].tok == alt) { dup = true; break; }
                }
                if (dup) continue;
                const int alt_idx = (int)cands.size();
                cands.push_back(InkCandNode{par, alt, (uint8_t)(d + 1), InkDraftSource::DFLASH2_FORK, false, p_alt, reach});
                attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, alt_idx,
                                                max_depth, 5, InkDraftSource::POST_FORK_SUFFIX, false);
            }
        }
    }

    const bool allow_m1 = (anchor_pos >= 32768) && (spine_p[0] < 0.10f);
    finalize_knapsack_plan(cands, cost, anchor_pos, max_nodes, max_depth, sampled, allow_m1, !cfg.adapt, true, out_plan);
}

// ---- Choice C2: DSpark Beam-Pool Hybrid Spine + Sparse Forks + Post-Fork Suffix Grafting ----
inline void build_hybrid_tree_dspark(
    const InkDsparkPoolView& pool,
    const InkSuffixMatcher& matcher,
    const InkVerifyCostModel& cost,
    const InkSpecTreeConfig& cfg,
    int32_t anchor_tok,
    int anchor_pos,
    int max_nodes,
    int max_depth,
    bool sampled,
    InkHybridPlan& out_plan) {
    if (pool.cnt <= 0 || !pool.tok || !pool.parent || !pool.depth || !pool.logp) {
        out_plan.init_root(anchor_tok);
        out_plan.used_dspark = true;
        return;
    }

    const int cnt = std::min(64, pool.cnt);
    // Identify primary spine: walk from root 0 choosing the highest-logp child at each step
    std::vector<uint8_t> on_spine(cnt, 0);
    on_spine[0] = 1;
    int spine_tail = 0;
    {
        int cur = 0;
        while (true) {
            int best_c = -1;
            float best_lp = -1e30f;
            for (int i = cur + 1; i < cnt; ++i) {
                if ((int)pool.parent[i] == cur && pool.logp[i] > best_lp) {
                    best_lp = pool.logp[i];
                    best_c = i;
                }
            }
            if (best_c < 0) break;
            on_spine[best_c] = 1;
            cur = best_c;
            spine_tail = cur;
        }
    }

    const double gamma = std::max(0.85, std::min(1.45, cost.cal_gamma));
    std::vector<InkCandNode> cands;
    cands.reserve(80);
    std::vector<int> pool_to_cand(cnt, -1);
    cands.push_back(InkCandNode{-1, anchor_tok, 0, InkDraftSource::ROOT, true, 1.0f, 1.0f});
    pool_to_cand[0] = 0;

    for (int i = 1; i < cnt; ++i) {
        const int p = (int)pool.parent[i];
        if (p < 0 || p >= i || pool_to_cand[p] < 0) continue;
        if ((int)pool.depth[i] > max_depth) continue;
        const float lp_par = (p == 0) ? 0.0f : pool.logp[p];
        const float step_lp = std::min(0.0f, pool.logp[i] - lp_par);
        const float step_p = (step_lp > -20.0f) ? (float)std::exp((double)step_lp * gamma) : 0.0f;
        const int cpar = pool_to_cand[p];
        const float reach = cands[cpar].reach_prob * step_p;
        if (cfg.adapt && !on_spine[i] && reach < 0.03f) continue;

        // Deduplicate sibling
        bool dup = false;
        for (int j = cpar + 1; j < (int)cands.size(); ++j) {
            if (cands[j].parent == cpar && cands[j].tok == pool.tok[i]) { dup = true; break; }
        }
        if (dup) continue;

        const int ci = (int)cands.size();
        cands.push_back(InkCandNode{
            cpar, pool.tok[i], pool.depth[i],
            on_spine[i] ? InkDraftSource::DSPARK_SPINE : InkDraftSource::DSPARK_FORK,
            on_spine[i] != 0, step_p, reach
        });
        pool_to_cand[i] = ci;
    }

    // 1. Spine-tail suffix-echo extension past DSpark's depth 7!
    if (spine_tail > 0 && pool_to_cand[spine_tail] >= 0) {
        const int st_ci = pool_to_cand[spine_tail];
        if (cands[st_ci].reach_prob >= 0.25f && (int)cands[st_ci].depth < max_depth) {
            attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, st_ci,
                                            max_depth, max_depth - (int)cands[st_ci].depth,
                                            InkDraftSource::SUFFIX_SPINE, true);
        }
    }

    // 2. Post-fork suffix-echo chain grafting off forked DSpark branch nodes!
    const int n_neural = (int)cands.size();
    for (int i = 1; i < n_neural; ++i) {
        if (!cands[i].primary && cands[i].reach_prob >= 0.06f && (int)cands[i].depth <= 4) {
            attach_suffix_extension_to_cand(matcher, cost, anchor_pos, cands, i,
                                            max_depth, 6, InkDraftSource::POST_FORK_SUFFIX, false);
        }
    }

    // Check locked-spine linear protection
    float d1_p = 0.0f;
    for (int i = 1; i < n_neural; ++i) {
        if (cands[i].primary && cands[i].depth == 1) { d1_p = cands[i].node_prob; break; }
    }
    const bool allow_m1 = (anchor_pos >= 32768) && (d1_p < 0.10f);
    finalize_knapsack_plan(cands, cost, anchor_pos, max_nodes, max_depth, sampled, allow_m1, !cfg.adapt, false, out_plan);
}

// ---- Lossless Greedy & Sampled Tree Verification ----

struct InkTreeSampleParams {
    float    temperature = 0.0f;
    int      top_k       = 64;
    float    top_p       = 1.0f;
    float    min_p       = 0.0f;
    uint64_t rng_seed    = 0;
    uint64_t rng_offset  = 0;
};

// Stateless deterministic SplitMix64 uniform [0, 1) draw for (seed, stream_index)
inline double splitmix64_u01(uint64_t seed, uint64_t idx) noexcept {
    uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);  // exact 53-bit [0, 1)
}

// Exact post-filter target probabilities over sorted top-K (logit, id) matching ink_serve.h::ink_sample_top bit-for-bit!
inline int compute_filtered_probs(
    const float* tv,
    int K,
    float temperature,
    float top_p,
    float min_p,
    double* out_p,
    double& out_z) noexcept {
    out_z = 0.0;
    if (K <= 0 || !tv || !out_p) return 0;
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double mx = static_cast<double>(tv[0]);
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        out_p[i] = std::exp((static_cast<double>(tv[i]) - mx) * inv_t);
        sum += out_p[i];
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        out_p[0] = 1.0;
        out_z = 1.0;
        return 1;
    }
    const double inv_sum = 1.0 / sum;
    for (int i = 0; i < K; ++i) out_p[i] *= inv_sum;

    int keep = K;
    if (min_p > 0.0f) {
        const double thr = static_cast<double>(min_p) * out_p[0];
        keep = 1;
        while (keep < K && out_p[keep] >= thr) ++keep;
    }
    if (top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += out_p[k2++];
            if (c >= static_cast<double>(top_p)) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += out_p[i];
    out_z = z;
    return keep;
}

// Exact greedy tree verification (100% bit-identical to plain T=1 greedy!)
inline int verify_tree_greedy(
    const InkHybridPlan& plan,
    const int32_t* target_argmax,
    int max_emit,
    int32_t* out_path,
    int32_t* out_emitted) noexcept {
    const int emit_cap = std::min(max_emit, kInkHybridMaxTree);
    int n_emit = 0;
    int cur = 0;
    while (n_emit < emit_cap) {
        out_path[n_emit] = cur;
        const int32_t tok_next = target_argmax[cur];
        out_emitted[n_emit++] = tok_next;
        const int nxt = plan.find_child(cur, tok_next);
        if (nxt >= 0) cur = nxt;
        else break;
    }
    return n_emit;
}

// Exact lossless sampled tree verification via direct target draw y_u ~ p_u over exact top-K candidates:
//   - Pr(y_u = x | path(0..u)) = p_u(x) identically for all x (100% lossless!)
//   - Pr(accept child at u) = sum_{c in children(u)} p_u(c) (exact theoretical upper bound!)
//   - Uses 1 deterministic draw per visited depth (rng_seed, rng_offset + depth), guaranteeing
//     100% bit-identical parity with plain T=1 sampled decode under the same (rng_seed, rng_offset)!
inline int verify_tree_sampled_direct(
    const InkHybridPlan& plan,
    const float* cand_vals,     // [M, cand_stride] sorted desc
    const int32_t* cand_ids,    // [M, cand_stride]
    int cand_stride,
    int vocab_size,
    const InkTreeSampleParams& sp,
    int max_emit,
    int32_t* out_path,
    int32_t* out_emitted) noexcept {
    const int emit_cap = std::min(max_emit, kInkHybridMaxTree);
    const int K = std::min(128, std::min(std::max(1, sp.top_k), std::min(vocab_size, cand_stride)));
    double probs[128];
    int n_emit = 0;
    int cur = 0;
    while (n_emit < emit_cap) {
        out_path[n_emit] = cur;
        const float* tv = cand_vals + (size_t)cur * cand_stride;
        const int32_t* ti = cand_ids + (size_t)cur * cand_stride;
        int32_t drawn = ti[0];
        if (sp.temperature > 0.0f && K > 1) {
            double z = 0.0;
            const int keep = compute_filtered_probs(tv, K, sp.temperature, sp.top_p, sp.min_p, probs, z);
            if (keep > 1 && z > 0.0) {
                const double r = splitmix64_u01(sp.rng_seed, sp.rng_offset + (uint64_t)n_emit) * z;
                double c = 0.0;
                drawn = ti[keep - 1];
                for (int i = 0; i < keep; ++i) {
                    c += probs[i];
                    if (r <= c) { drawn = ti[i]; break; }
                }
            }
        }
        out_emitted[n_emit++] = drawn;
        const int nxt = plan.find_child(cur, drawn);
        if (nxt >= 0) cur = nxt;
        else break;
    }
    return n_emit;
}

// Standalone exact multi-child Leviathan residual rejection sampling (for unit tests & statistical verification):
// Given exact target distribution p_u[0..V-1] at each tree node u and distinct sibling tokens {c_0..c_{C-1}},
// sequentially tests each child c_i against residual target mass p_res(c_i) = p_u(c_i) / (1 - sum_{j<i} p_u(c_j)),
// accepting with exact probability sum_i p_u(c_i) and otherwise drawing from residual p_u(x) over x not in children(u).
inline int verify_tree_leviathan_cpu(
    const InkHybridPlan& plan,
    const double* node_probs,   // [M, V] normalized probability distributions
    int V,
    std::mt19937_64& rng,
    int max_emit,
    int32_t* out_path,
    int32_t* out_emitted) noexcept {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int emit_cap = std::min(max_emit, kInkHybridMaxTree);
    int n_emit = 0;
    int cur = 0;
    while (n_emit < emit_cap) {
        out_path[n_emit] = cur;
        const double* p = node_probs + (size_t)cur * V;

        int children[kInkHybridMaxTree];
        int nc = 0;
        for (int j = cur + 1; j < plan.M; ++j) {
            if ((int)plan.parent[j] == cur) children[nc++] = j;
        }

        double rem_mass = 1.0;
        int accepted_child = -1;
        for (int ci = 0; ci < nc; ++ci) {
            const int cn = children[ci];
            const int32_t ct = plan.tok[cn];
            const double pc = (ct >= 0 && ct < V) ? p[ct] : 0.0;
            const double ratio = (rem_mass > 1e-15) ? std::min(1.0, pc / rem_mass) : 0.0;
            if (u01(rng) < ratio) {
                accepted_child = cn;
                break;
            }
            rem_mass = std::max(0.0, rem_mass - pc);
        }

        if (accepted_child >= 0) {
            out_emitted[n_emit++] = plan.tok[accepted_child];
            cur = accepted_child;
        } else {
            // Draw bonus token from exact residual over x not in children(cur)
            double z_rem = 0.0;
            for (int v = 0; v < V; ++v) {
                bool is_ch = false;
                for (int ci = 0; ci < nc; ++ci) {
                    if (plan.tok[children[ci]] == v) { is_ch = true; break; }
                }
                if (!is_ch) z_rem += p[v];
            }
            int32_t bonus = 0;
            if (z_rem > 1e-15) {
                const double r = u01(rng) * z_rem;
                double acc = 0.0;
                for (int v = 0; v < V; ++v) {
                    bool is_ch = false;
                    for (int ci = 0; ci < nc; ++ci) {
                        if (plan.tok[children[ci]] == v) { is_ch = true; break; }
                    }
                    if (is_ch) continue;
                    bonus = v;
                    acc += p[v];
                    if (r <= acc) break;
                }
            } else {
                for (int v = 0; v < V; ++v) if (p[v] > p[bonus]) bonus = v;
            }
            out_emitted[n_emit++] = bonus;
            break;
        }
    }
    return n_emit;
}

// ---- Standard Speculative Telemetry Contract ----
struct InkSpecTelemetry {
    uint64_t verify_rounds = 0;
    uint64_t plain_rounds = 0;
    uint64_t draft_tokens_proposed = 0;
    uint64_t draft_tokens_accepted = 0;
    uint64_t total_emitted = 0;

    uint64_t linear_rounds = 0;
    uint64_t tree_rounds = 0;
    uint64_t cond_loop_rounds = 0;
    uint64_t linear_accepted_sum = 0;
    uint64_t tree_accepted_sum = 0;

    uint64_t tree_nodes_sum = 0;
    uint64_t tree_depth_sum = 0;
    double   branching_factor_sum = 0.0;
    int      max_branching_width = 0;

    uint64_t primary_spine_accepted = 0;
    uint64_t fork_branch_accepted = 0;
    uint64_t fork_rescue_rounds = 0;
    uint64_t fork_rescue_bonus_tokens = 0;

    uint64_t accepted_dflash2 = 0;
    uint64_t accepted_dspark = 0;
    uint64_t accepted_neural_fork_cont = 0;
    uint64_t accepted_neural_drafter = 0;
    uint64_t accepted_suffix_spine = 0;
    uint64_t accepted_post_fork_suffix_graft = 0;

    uint64_t streak_exact[kInkHybridMaxTree + 1] = {};
    uint64_t reject_depth_hist[kInkHybridMaxTree] = {};

    double   top1_prob_acc_sum = 0.0;
    uint64_t top1_prob_acc_cnt = 0;
    double   top1_prob_rej_sum = 0.0;
    uint64_t top1_prob_rej_cnt = 0;

    double   propose_ms_sum = 0.0;
    double   verify_ms_sum = 0.0;
    double   commit_ms_sum = 0.0;

    void reset() noexcept { *this = InkSpecTelemetry{}; }

    void observe_plain_round(double verify_ms) noexcept {
        ++plain_rounds;
        ++total_emitted;
        verify_ms_sum += verify_ms;
    }

    void observe_round(
        const InkHybridPlan& plan,
        int n_emit,
        const int32_t* path,
        double propose_ms,
        double verify_ms,
        double commit_ms) noexcept {
        if (plan.M <= 1) {
            observe_plain_round(verify_ms);
            propose_ms_sum += propose_ms;
            commit_ms_sum += commit_ms;
            return;
        }
        const int n_acc = std::max(0, n_emit - 1);
        const int n_prop = std::max(0, plan.M - 1);
        ++verify_rounds;
        draft_tokens_proposed += (uint64_t)n_prop;
        draft_tokens_accepted += (uint64_t)n_acc;
        total_emitted += (uint64_t)std::max(1, n_emit);

        const bool lin = plan.is_linear();
        if (lin) {
            ++linear_rounds;
            linear_accepted_sum += (uint64_t)n_acc;
        } else {
            ++tree_rounds;
            tree_accepted_sum += (uint64_t)n_acc;
        }

        tree_nodes_sum += (uint64_t)plan.M;
        tree_depth_sum += (uint64_t)plan.max_depth();
        branching_factor_sum += plan.mean_branching_factor();
        max_branching_width = std::max(max_branching_width, plan.max_branching_width());

        const int s_clamped = std::min(kInkHybridMaxTree, n_acc);
        ++streak_exact[s_clamped];

        // Track spine vs fork, fork rescues, and per-source attribution
        bool rescued = false;
        int rescue_first_k = -1;
        for (int k = 1; k < n_emit; ++k) {
            const int u = path[k];
            if (u <= 0 || u >= plan.M) continue;
            if (plan.is_primary_spine[u]) {
                ++primary_spine_accepted;
            } else {
                ++fork_branch_accepted;
                if (!rescued) {
                    rescued = true;
                    rescue_first_k = k;
                }
            }
            switch (plan.source[u]) {
                case InkDraftSource::DFLASH2_SPINE:
                case InkDraftSource::DFLASH2_FORK:
                    ++accepted_dflash2;
                    ++accepted_neural_drafter;
                    break;
                case InkDraftSource::DFLASH2_FORK_CONT:
                    ++accepted_dflash2;
                    ++accepted_neural_fork_cont;
                    ++accepted_neural_drafter;
                    break;
                case InkDraftSource::DSPARK_SPINE:
                case InkDraftSource::DSPARK_FORK:
                    ++accepted_dspark;
                    ++accepted_neural_drafter;
                    break;
                case InkDraftSource::SUFFIX_SPINE:
                    ++accepted_suffix_spine;
                    break;
                case InkDraftSource::POST_FORK_SUFFIX:
                    ++accepted_post_fork_suffix_graft;
                    break;
                default:
                    break;
            }
        }
        if (rescued && rescue_first_k >= 1) {
            ++fork_rescue_rounds;
            fork_rescue_bonus_tokens += (uint64_t)(n_emit - rescue_first_k);
        }

        // Rejection depth histogram & top-1 confidence calibration along visited path
        for (int k = 0; k < n_emit; ++k) {
            const int u = path[k];
            if (u < 0 || u >= plan.M) break;
            // Find best child of u (prefer primary spine child, else highest node_prob child)
            int best_ch = -1;
            for (int j = u + 1; j < plan.M; ++j) {
                if ((int)plan.parent[j] != u) continue;
                if (best_ch < 0 ||
                    (plan.is_primary_spine[j] && !plan.is_primary_spine[best_ch]) ||
                    (plan.is_primary_spine[j] == plan.is_primary_spine[best_ch] && plan.node_prob[j] > plan.node_prob[best_ch])) {
                    best_ch = j;
                }
            }
            if (best_ch >= 0) {
                const bool took_top1 = (k + 1 < n_emit && path[k + 1] == best_ch);
                if (took_top1) {
                    top1_prob_acc_sum += (double)plan.node_prob[best_ch];
                    ++top1_prob_acc_cnt;
                } else {
                    top1_prob_rej_sum += (double)plan.node_prob[best_ch];
                    ++top1_prob_rej_cnt;
                }
            }
            if (k == n_emit - 1 && best_ch >= 0) {
                // Stopped at u while u still had unaccepted draft child(ren) -> rejection at depth(u)
                const int d = std::min(kInkHybridMaxTree - 1, (int)plan.depth[u]);
                ++reject_depth_hist[d];
            }
        }

        propose_ms_sum += propose_ms;
        verify_ms_sum += verify_ms;
        commit_ms_sum += commit_ms;
    }

    int streak_percentile(double q) const noexcept {
        if (verify_rounds == 0) return 0;
        const uint64_t target = std::max<uint64_t>(1, (uint64_t)std::ceil(q * (double)verify_rounds));
        uint64_t acc = 0;
        for (int s = 0; s <= kInkHybridMaxTree; ++s) {
            acc += streak_exact[s];
            if (acc >= target) return s;
        }
        return kInkHybridMaxTree;
    }

    int max_accept_streak() const noexcept {
        for (int s = kInkHybridMaxTree; s >= 0; --s) {
            if (streak_exact[s] > 0) return s;
        }
        return 0;
    }

    std::string format_json(double tok_per_s = 0.0, double ttft_ms = 0.0) const {
        const double vr = verify_rounds > 0 ? (double)verify_rounds : 1.0;
        const double mean_acc = verify_rounds > 0 ? (double)draft_tokens_accepted / vr : 0.0;
        const double mean_emit = (verify_rounds + plain_rounds) > 0
            ? (double)total_emitted / (double)(verify_rounds + plain_rounds) : 0.0;
        const double acc_rate = draft_tokens_proposed > 0
            ? (double)draft_tokens_accepted / (double)draft_tokens_proposed : 0.0;
        const double mean_acc_lin = linear_rounds > 0 ? (double)linear_accepted_sum / (double)linear_rounds : 0.0;
        const double mean_acc_tree = tree_rounds > 0 ? (double)tree_accepted_sum / (double)tree_rounds : 0.0;
        const double mean_nodes = verify_rounds > 0 ? (double)tree_nodes_sum / vr : 0.0;
        const double mean_depth = verify_rounds > 0 ? (double)tree_depth_sum / vr : 0.0;
        const double mean_bf = verify_rounds > 0 ? branching_factor_sum / vr : 0.0;
        const double p_acc = top1_prob_acc_cnt > 0 ? top1_prob_acc_sum / (double)top1_prob_acc_cnt : 0.0;
        const double p_rej = top1_prob_rej_cnt > 0 ? top1_prob_rej_sum / (double)top1_prob_rej_cnt : 0.0;
        const double avg_prop = verify_rounds > 0 ? propose_ms_sum / vr : 0.0;
        const double avg_ver  = (verify_rounds + plain_rounds) > 0 ? verify_ms_sum / (double)(verify_rounds + plain_rounds) : 0.0;
        const double avg_com  = verify_rounds > 0 ? commit_ms_sum / vr : 0.0;

        // 9-bucket accept streak histogram: 0, 1, 2, 3, 4-5, 6-8, 9-12, 13-15, 16+
        const uint64_t b0 = streak_exact[0];
        const uint64_t b1 = streak_exact[1];
        const uint64_t b2 = streak_exact[2];
        const uint64_t b3 = streak_exact[3];
        const uint64_t b45 = streak_exact[4] + streak_exact[5];
        const uint64_t b68 = streak_exact[6] + streak_exact[7] + streak_exact[8];
        const uint64_t b912 = streak_exact[9] + streak_exact[10] + streak_exact[11] + streak_exact[12];
        const uint64_t b1315 = streak_exact[13] + streak_exact[14] + streak_exact[15];
        uint64_t b16p = 0;
        for (int s = 16; s <= kInkHybridMaxTree; ++s) b16p += streak_exact[s];

        std::string rej_arr = "[";
        int last_nz = 0;
        for (int d = 0; d < 24; ++d) if (reject_depth_hist[d] > 0) last_nz = d;
        const int n_rej_emit = std::max(8, last_nz + 1);
        for (int d = 0; d < n_rej_emit; ++d) {
            if (d > 0) rej_arr += ",";
            rej_arr += std::to_string(reject_depth_hist[d]);
        }
        rej_arr += "]";

        char buf[2048];
        std::snprintf(
            buf, sizeof(buf),
            "{\"verify_rounds\":%llu,\"plain_rounds\":%llu,\"draft_tokens_proposed\":%llu,"
            "\"draft_tokens_accepted\":%llu,\"mean_accepted_per_round\":%.4f,\"mean_emitted_per_round\":%.4f,"
            "\"acceptance_rate\":%.4f,\"mean_accept_streak\":%.4f,\"p50_accept_streak\":%d,"
            "\"p90_accept_streak\":%d,\"max_accept_streak\":%d,"
            "\"accept_streak_hist\":{\"0\":%llu,\"1\":%llu,\"2\":%llu,\"3\":%llu,\"4-5\":%llu,"
            "\"6-8\":%llu,\"9-12\":%llu,\"13-15\":%llu,\"16+\":%llu},"
            "\"linear_rounds\":%llu,\"tree_rounds\":%llu,\"cond_loop_rounds\":%llu,"
            "\"mean_accepted_linear_round\":%.4f,\"mean_accepted_tree_round\":%.4f,"
            "\"mean_tree_nodes\":%.4f,\"mean_tree_depth\":%.4f,\"mean_branching_factor\":%.4f,"
            "\"max_branching_width\":%d,"
            "\"primary_spine_accepted\":%llu,\"fork_branch_accepted\":%llu,"
            "\"fork_rescue_rounds\":%llu,\"fork_rescue_bonus_tokens\":%llu,"
            "\"accepted_dflash2\":%llu,\"accepted_dspark\":%llu,\"accepted_neural_fork_cont\":%llu,"
            "\"accepted_neural_drafter\":%llu,\"accepted_suffix_spine\":%llu,"
            "\"accepted_post_fork_suffix_graft\":%llu,"
            "\"reject_depth_hist\":%s,"
            "\"mean_top1_prob_accepted\":%.4f,\"mean_top1_prob_rejected\":%.4f,"
            "\"avg_propose_ms\":%.4f,\"avg_verify_ms\":%.4f,\"avg_commit_ms\":%.4f,"
            "\"tok_per_s\":%.2f,\"ttft_ms\":%.2f}",
            (unsigned long long)verify_rounds, (unsigned long long)plain_rounds,
            (unsigned long long)draft_tokens_proposed, (unsigned long long)draft_tokens_accepted,
            mean_acc, mean_emit, acc_rate, mean_acc,
            streak_percentile(0.50), streak_percentile(0.90), max_accept_streak(),
            (unsigned long long)b0, (unsigned long long)b1, (unsigned long long)b2, (unsigned long long)b3,
            (unsigned long long)b45, (unsigned long long)b68, (unsigned long long)b912,
            (unsigned long long)b1315, (unsigned long long)b16p,
            (unsigned long long)linear_rounds, (unsigned long long)tree_rounds, (unsigned long long)cond_loop_rounds,
            mean_acc_lin, mean_acc_tree, mean_nodes, mean_depth, mean_bf, max_branching_width,
            (unsigned long long)primary_spine_accepted, (unsigned long long)fork_branch_accepted,
            (unsigned long long)fork_rescue_rounds, (unsigned long long)fork_rescue_bonus_tokens,
            (unsigned long long)accepted_dflash2, (unsigned long long)accepted_dspark,
            (unsigned long long)accepted_neural_fork_cont, (unsigned long long)accepted_neural_drafter,
            (unsigned long long)accepted_suffix_spine, (unsigned long long)accepted_post_fork_suffix_graft,
            rej_arr.c_str(), p_acc, p_rej, avg_prop, avg_ver, avg_com, tok_per_s, ttft_ms);
        return std::string(buf);
    }

    void emit_stderr(double tok_per_s = 0.0, double ttft_ms = 0.0) const {
        const std::string js = format_json(tok_per_s, ttft_ms);
        std::fprintf(stderr, "[SPEC_STATS] %s\n", js.c_str());
    }
};

}  // namespace ink2
