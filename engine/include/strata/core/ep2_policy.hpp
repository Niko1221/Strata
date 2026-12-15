#pragma once

#include "strata/core/tp_partition.hpp"
#include "strata/core/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// A tensor window can fail after just one rank has advanced. Propagate
// the original error instead of replaying it against partially updated state.
inline bool verify_window_can_shrink(bool tensor, int rows, int min_rows) {
    return !tensor && rows > min_rows;
}

inline int df2_batch_retry_cap(bool tensor_slots, int rows, int active, int cap) {
    return verify_window_can_shrink(tensor_slots, rows, active) && rows <= cap ? rows - 1 : 0;
}

// Each rank owns a disjoint slice of the mapped flags. A narrower replay
// overwrites only its live rows, so the stride remains the graph capacity.
inline uint32_t ep2_nonfinite_mask(const volatile uint32_t* flags, int rows, int capacity, int blocks) {
    uint32_t mask = 0;
    for (int rank = 0; rank < 2; ++rank)
        for (int t = 0; t < rows; ++t)
            for (int b = 0; b < blocks; ++b)
                if (flags[(rank * capacity + t) * blocks + b]) {
                    mask |= 1u << t;
                    break;
                }
    return mask;
}

inline bool ep2_env_on(const char* v) {
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

// Set once during argument parsing, before any rank or prefill workers start.
inline bool ep2_cli_requested = false;

inline bool ep2_requested() {
    return ep2_cli_requested || ep2_env_on(std::getenv("STRATA_EP2"));
}

/// Whether EP2 may split the output head across the two cards over P2P.  The head is loaded before the EP2 allreduce
/// probe can run, so it runs its own copy of that probe (same kernel, same mailbox) and the split needs all of: the
/// host mailbox was not forced (STRATA_EP2_HOST_MBOX), the probe was not forced to fail (STRATA_EP2_PROBE_FAIL), the
/// probe ran, and it was bit-exact.  Anything else leaves the head whole on the primary card.
inline bool ep2_head_may_split_p2p(bool host_mbox_env, bool probe_fail_env, bool probe_ran, bool probe_ok) {
    return !host_mbox_env && !probe_fail_env && probe_ran && probe_ok;
}

inline bool ep2_keep_native_requested() {
    return ep2_env_on(std::getenv("STRATA_EP2_KEEP_NATIVE"));
}

inline bool ep2_should_drop_native_dense(bool ep2_active, int check_mode, bool keep_native_env) {
    return ep2_active && check_mode == 0 && !keep_native_env;
}

inline bool ep2_should_skip_verifier(bool ep2_active, int check_mode, bool dropped_native) {
    return ep2_active && (dropped_native || check_mode == 0);
}

inline bool ep2_should_split_ss0_kv(bool ep2_active, int check_mode, bool multi_gpu) {
    return ep2_active && check_mode == 0 && !multi_gpu;
}

inline uint64_t ep2_clamp_size_mask(uint64_t mask, int max_t) {
    if (max_t <= 0) return 0u;
    if (max_t >= 63) return mask;
    return mask & ((uint64_t{2} << max_t) - 1u);
}

inline int ep2_check_mode_of(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    const int n = std::atoi(v);
    return n > 0 ? n : 0;
}

inline int ep2_check_mode() {
    return ep2_check_mode_of(std::getenv("STRATA_EP2_CHECK"));
}

inline int ep2_profile_every_of(const char* prof, const char* every) {
    if (prof == nullptr || prof[0] == '\0') return 0;
    const int p = std::atoi(prof);
    if (p <= 0) return 0;
    if (every != nullptr && every[0] != '\0') {
        const int e = std::atoi(every);
        if (e > 0) return e;
    }
    return p > 1 ? p : 16;
}

inline int ep2_profile_every() {
    return ep2_profile_every_of(std::getenv("STRATA_EP2_PROFILE"), std::getenv("STRATA_EP2_PROFILE_EVERY"));
}

inline bool ep2_should_profile_window(int64_t window_idx, int every) {
    if (every <= 0 || window_idx < 0) return false;
    if (every == 1) return true;
    return window_idx == 1 || (window_idx > 1 && ((window_idx - 1) % every) == 0);
}

inline int ep2_stamps_every_of(const char* stamps, const char* every) {
    if (stamps == nullptr || stamps[0] == '\0') return 0;
    const int s = std::atoi(stamps);
    if (s <= 0) return 0;
    if (every != nullptr && every[0] != '\0') {
        const int e = std::atoi(every);
        if (e > 0) return e;
    }
    return s > 1 ? s : 8;
}

inline int ep2_stamps_every() {
    return ep2_stamps_every_of(std::getenv("STRATA_EP2_STAMPS"), std::getenv("STRATA_EP2_STAMPS_EVERY"));
}

inline bool ep2_should_stamp_window(int64_t window_idx, int every) {
    return ep2_should_profile_window(window_idx, every);
}

constexpr int kEp2StampHeader = 6;
constexpr int kEp2StampWinIn = 0;
constexpr int kEp2StampPleWaitIn = 1;
constexpr int kEp2StampPleWaitOut = 2;
constexpr int kEp2StampHeadSyncIn = 3;
constexpr int kEp2StampHeadWaitNs = 4;
constexpr int kEp2StampHeadEndOut = 5;

constexpr int kEp2StampPerLayer = 9;
constexpr int kEp2StampMixArIn = 0;
constexpr int kEp2StampMixArWaitNs = 1;
constexpr int kEp2StampMixArOut = 2;
constexpr int kEp2StampRouteIn = 3;
constexpr int kEp2StampRouteOut = 4;
constexpr int kEp2StampCombIn = 5;
constexpr int kEp2StampMissWaitNs = 6;
constexpr int kEp2StampFfnArWaitNs = 7;
constexpr int kEp2StampCombOut = 8;

inline int64_t ep2_stamp_total_slots(int64_t n_layers) {
    return (int64_t) kEp2StampHeader + std::max<int64_t>(0, n_layers) * (int64_t) kEp2StampPerLayer;
}

inline int64_t ep2_stamp_layer_off(int64_t l) {
    return (int64_t) kEp2StampHeader + l * (int64_t) kEp2StampPerLayer;
}

struct Ep2StampAccum {
    int64_t windows = 0;
    int64_t tokens_t = 0;
    double hc_ple_gdn_ms[2] = {};
    double ple_wait_ms[2] = {};
    double hc_qsa_ms[2] = {};
    double mixer_ar_ms[2] = {};
    double mixer_ar_wait_ms[2] = {};
    double hc_ffn_router_ms[2] = {};
    double route_plan_ms[2] = {};
    double shexp_moe_gpu_ms[2] = {};
    double ffn_comb_ar_ms[2] = {};
    double miss_wait_ms[2] = {};
    double ffn_ar_wait_ms[2] = {};
    double head_hc_logits_ms[2] = {};
    double head_sync_ms[2] = {};
    double head_wait_ms[2] = {};
    double total_gpu_ms[2] = {};
    int64_t commit_n = 0;
    double commit_ms = 0.0;
    double emit_ms = 0.0;
    int64_t draft_n = 0;
    double draft_ms = 0.0;
};

inline double ep2_stamp_delta_ms(unsigned long long a, unsigned long long b) {
    return b >= a ? (double) (b - a) * 1e-6 : 0.0;
}

inline void ep2_accumulate_rank_stamps(Ep2StampAccum& acc, int rk, int64_t n_layers,
                                       const uint8_t* is_qsa, bool ple_enabled,
                                       const unsigned long long* s) {
    if (rk < 0 || rk > 1 || n_layers <= 0 || is_qsa == nullptr || s == nullptr) return;
    const unsigned long long win_in = s[kEp2StampWinIn];
    if (ple_enabled) {
        acc.ple_wait_ms[rk] += ep2_stamp_delta_ms(s[kEp2StampPleWaitIn], s[kEp2StampPleWaitOut]);
    }
    unsigned long long prev = win_in;
    for (int64_t l = 0; l < n_layers; ++l) {
        const unsigned long long* ls = s + ep2_stamp_layer_off(l);
        const unsigned long long mix_in = ls[kEp2StampMixArIn];
        const unsigned long long mix_out = ls[kEp2StampMixArOut];
        const unsigned long long route_in = ls[kEp2StampRouteIn];
        const unsigned long long route_out = ls[kEp2StampRouteOut];
        const unsigned long long comb_in = ls[kEp2StampCombIn];
        const unsigned long long comb_out = ls[kEp2StampCombOut];
        if (!is_qsa[l]) acc.hc_ple_gdn_ms[rk] += ep2_stamp_delta_ms(prev, mix_in);
        else acc.hc_qsa_ms[rk] += ep2_stamp_delta_ms(prev, mix_in);
        acc.mixer_ar_ms[rk] += ep2_stamp_delta_ms(mix_in, mix_out);
        acc.mixer_ar_wait_ms[rk] += (double) ls[kEp2StampMixArWaitNs] * 1e-6;
        acc.hc_ffn_router_ms[rk] += ep2_stamp_delta_ms(mix_out, route_in);
        acc.route_plan_ms[rk] += ep2_stamp_delta_ms(route_in, route_out);
        acc.shexp_moe_gpu_ms[rk] += ep2_stamp_delta_ms(route_out, comb_in);
        acc.ffn_comb_ar_ms[rk] += ep2_stamp_delta_ms(comb_in, comb_out);
        acc.miss_wait_ms[rk] += (double) ls[kEp2StampMissWaitNs] * 1e-6;
        acc.ffn_ar_wait_ms[rk] += (double) ls[kEp2StampFfnArWaitNs] * 1e-6;
        prev = comb_out;
    }
    const unsigned long long head_sync_in = s[kEp2StampHeadSyncIn];
    const unsigned long long head_end_out = s[kEp2StampHeadEndOut];
    acc.head_hc_logits_ms[rk] += ep2_stamp_delta_ms(prev, head_sync_in);
    acc.head_sync_ms[rk] += ep2_stamp_delta_ms(head_sync_in, head_end_out);
    acc.head_wait_ms[rk] += (double) s[kEp2StampHeadWaitNs] * 1e-6;
    acc.total_gpu_ms[rk] += ep2_stamp_delta_ms(win_in, head_end_out);
}

inline bool ep2_commit_async_of(const char* sync_env) {
    return sync_env == nullptr || sync_env[0] == '\0' || std::atoi(sync_env) == 0;
}

inline bool ep2_commit_async_enabled() {
    return ep2_commit_async_of(std::getenv("STRATA_COMMIT_SYNC"));
}

inline bool ep2_hc_split_of(const char* v) {
    return ep2_env_on(v);
}

inline bool ep2_hc_split_enabled() {
    return ep2_hc_split_of(std::getenv("STRATA_EP2_HC_SPLIT"));
}

inline bool ep2_hc_fast_of(const char* v) {
    return ep2_env_on(v);
}

inline bool ep2_hc_fast_enabled() {
    return ep2_hc_fast_of(std::getenv("STRATA_EP2_HC_FAST"));
}

inline bool ep2_mtp_split_reduce_of(const char* v) {
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

inline bool ep2_mtp_split_reduce_enabled() {
    return ep2_mtp_split_reduce_of(std::getenv("STRATA_EP2_MTP_SPLIT_REDUCE"));
}

inline uint32_t ep2_mbox_tag(uint32_t win_gen, uint32_t step) {
    return win_gen * 1024u + step + 1u;
}

inline uint32_t ep2_head_tag(uint32_t win_gen) {
    return win_gen * 1024u + 900u;
}

// `deterministic` is --deterministic / STRATA_DETERMINISTIC=1: the adaptive residency swaps land when the copies finish, so which experts run on
// a card and which on the CPU (the two round differently) follows timing.  Repeatable answers need them off; STRATA_EP2_ADAPT=1 still wins.
inline bool ep2_adapt_enabled_of(const char* env, int check_mode, bool deterministic = false, bool full = false) {
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return check_mode == 0 && !deterministic && !full;
}

inline bool ep2_deterministic_of(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

inline bool ep2_adapt_enabled(int check_mode, bool full) {
    return ep2_adapt_enabled_of(std::getenv("STRATA_EP2_ADAPT"), check_mode,
                                ep2_deterministic_of(std::getenv("STRATA_DETERMINISTIC")), full);
}

inline int ep2_adapt_every_of(const char* env, int64_t window_idx) {
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        return v > 0 ? v : 4;
    }
    return window_idx < 24 ? 2 : 4;
}

inline int ep2_adapt_every(int64_t window_idx) {
    return ep2_adapt_every_of(std::getenv("STRATA_EP2_ADAPT_EVERY"), window_idx);
}

inline int ep2_adapt_max_swaps_of(const char* env) {
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        return std::max(1, std::min(32, v));
    }
    return 5;
}

inline int ep2_adapt_max_swaps() {
    return ep2_adapt_max_swaps_of(std::getenv("STRATA_EP2_ADAPT_SWAPS"));
}

inline float ep2_adapt_decay_of(const char* env) {
    if (env != nullptr && env[0] != '\0') {
        const float v = (float) std::atof(env);
        if (v > 0.0f) return std::max(0.10f, std::min(0.99f, v));
    }
    return 0.80f;
}

inline float ep2_adapt_decay() {
    return ep2_adapt_decay_of(std::getenv("STRATA_EP2_ADAPT_DECAY"));
}

inline float ep2_adapt_min_gain_of(const char* env) {
    if (env != nullptr && env[0] != '\0') {
        const float v = (float) std::atof(env);
        if (v > 0.0f) return v;
    }
    return 1.5f;
}

inline float ep2_adapt_min_gain() {
    return ep2_adapt_min_gain_of(std::getenv("STRATA_EP2_ADAPT_MIN_GAIN"));
}

struct Ep2AdaptWindowParams {
    int every = 4;
    int max_swaps = 5;
    float min_usage = 2.0f;
    float min_gain = 1.5f;
};

// Per-request adaptive schedule: bursts aggressively on the first 2 windows of each request (every window,
// lower threshold, up to 8 swaps) and warms through windows 2..7 before settling to 2/4-window cadence.
inline Ep2AdaptWindowParams ep2_adapt_window_params(int64_t req_win,
                                                    const char* every_env,
                                                    const char* swaps_env,
                                                    const char* min_gain_env) {
    Ep2AdaptWindowParams p{};
    if (req_win < 2) {
        p.every = 1;
        p.max_swaps = 8;
        p.min_usage = 1.0f;
        p.min_gain = 0.75f;
    } else if (req_win < 8) {
        p.every = 1;
        p.max_swaps = 6;
        p.min_usage = 1.5f;
        p.min_gain = 1.0f;
    } else if (req_win < 24) {
        p.every = 2;
        p.max_swaps = 5;
        p.min_usage = 2.0f;
        p.min_gain = 1.5f;
    } else {
        p.every = 4;
        p.max_swaps = 5;
        p.min_usage = 2.0f;
        p.min_gain = 1.5f;
    }
    if (every_env != nullptr && every_env[0] != '\0') p.every = ep2_adapt_every_of(every_env, req_win);
    if (swaps_env != nullptr && swaps_env[0] != '\0') p.max_swaps = ep2_adapt_max_swaps_of(swaps_env);
    if (min_gain_env != nullptr && min_gain_env[0] != '\0') {
        p.min_gain = ep2_adapt_min_gain_of(min_gain_env);
        p.min_usage = std::max(1.0f, p.min_gain);
    }
    return p;
}

inline bool ep2_parse_card_cost(const char* env, double& cost0, double& cost1) {
    if (env == nullptr || env[0] == '\0') return false;
    char* end0 = nullptr;
    const double c0 = std::strtod(env, &end0);
    if (end0 == env || !(c0 > 0.0) || !std::isfinite(c0)) return false;
    while (*end0 == ' ' || *end0 == '\t') ++end0;
    if (*end0 != ',' && *end0 != ':') return false;
    ++end0;
    char* end1 = nullptr;
    const double c1 = std::strtod(end0, &end1);
    if (end1 == end0 || !(c1 > 0.0) || !std::isfinite(c1)) return false;
    while (*end1 == ' ' || *end1 == '\t') ++end1;
    if (*end1 != '\0') return false;
    const double lo = std::min(c0, c1);
    cost0 = std::min(9.0, c0 / lo);
    cost1 = std::min(9.0, c1 / lo);
    return true;
}

inline void ep2_card_costs_from_ms(double ms0, double ms1, double& cost0, double& cost1) {
    if (!(ms0 > 0.0) || !(ms1 > 0.0) || !std::isfinite(ms0) || !std::isfinite(ms1)) {
        cost0 = 1.0;
        cost1 = 1.0;
        return;
    }
    const double lo = std::min(ms0, ms1);
    cost0 = std::min(9.0, ms0 / lo);
    cost1 = std::min(9.0, ms1 / lo);
}

inline double ep2_target_share0_from_costs(double cost0, double cost1) {
    if (!(cost0 > 0.0) || !(cost1 > 0.0) || !std::isfinite(cost0) || !std::isfinite(cost1)) return 0.50;
    return std::max(0.10, std::min(0.90, cost1 / (cost0 + cost1)));
}

inline std::vector<int32_t> ep2_select_probe_slots(int64_t n_slots, int want) {
    std::vector<int32_t> out;
    if (n_slots <= 0 || want <= 0) return out;
    const int n = (int) std::min<int64_t>(n_slots, (int64_t) want);
    out.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        const int64_t base = ((int64_t) i * n_slots) / (int64_t) n;
        const int64_t next = ((int64_t) (i + 1) * n_slots) / (int64_t) n;
        const int64_t span = std::max<int64_t>(1, next - base);
        const uint64_t h = ((uint64_t) (i + 1) * 6364136223846793005ull + 1442695040888963407ull) >> 32;
        out.push_back((int32_t) (base + (int64_t) (h % (uint64_t) span)));
    }
    uint64_t st = 0x9e3779b97f4a7c15ull ^ (uint64_t) n_slots;
    for (int i = n - 1; i > 0; --i) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const int j = (int) ((st >> 33) % (uint64_t) (i + 1));
        std::swap(out[(size_t) i], out[(size_t) j]);
    }
    return out;
}

struct Ep2AdaptSwap {
    float gain = 0.0f;
    int32_t layer = 0;
    int32_t in_expert = -1;
    int32_t out_expert = -1;
    int32_t rank = 0;
    int32_t slot = -1;
    int32_t peer_slot = -1;  // >= 0: cross-card hot<->cold swap between (1-rank, peer_slot) and (rank, slot)
};

inline std::vector<Ep2AdaptSwap> ep2_plan_adaptive_swaps(
    int64_t n_layers, int64_t n_expert,
    const std::vector<float>& usage,
    const std::vector<int32_t>& res0,
    const std::vector<int32_t>& res1,
    const std::vector<int32_t>& profile_rank,
    const std::vector<uint8_t>& active_mask,
    const std::vector<float>& layer_load0,
    const std::vector<float>& layer_load1,
    double cost0, double cost1, float min_usage, float min_gain, int max_swaps) {
    std::vector<Ep2AdaptSwap> miss_swaps, rebal_swaps;
    if (n_layers <= 0 || n_expert <= 0 || max_swaps <= 0) return {};
    const size_t total = (size_t) (n_layers * n_expert);
    if (usage.size() < total || res0.size() < total || res1.size() < total) return {};
    double nc0 = 1.0, nc1 = 1.0;
    ep2_card_costs_from_ms(cost0, cost1, nc0, nc1);
    const bool has_pr = profile_rank.size() >= total;
    const bool has_act = active_mask.size() >= total;

    struct Item {
        float u;
        int32_t pr;
        int32_t e;
        int32_t slot;
    };
    auto hot_first = [](const Item& a, const Item& b) {
        return a.u != b.u ? a.u > b.u : a.pr < b.pr;
    };
    auto cold_first = [](const Item& a, const Item& b) {
        return a.u != b.u ? a.u < b.u : a.pr > b.pr;
    };
    std::vector<Item> cand, v0, v1, h0, h1;
    std::vector<uint8_t> touched((size_t) n_expert, 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        v0.clear();
        v1.clear();
        h0.clear();
        h1.clear();
        std::fill(touched.begin(), touched.end(), (uint8_t) 0);
        const size_t base = (size_t) (l * n_expert);
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const size_t idx = base + (size_t) e;
            const int32_t r0 = res0[idx];
            const int32_t r1 = res1[idx];
            const int32_t pr = has_pr ? profile_rank[idx] : e;
            const bool active = has_act && active_mask[idx] != 0;
            if (r0 < 0 && r1 < 0) {
                if (usage[idx] >= min_usage) cand.push_back({usage[idx], pr, e, -1});
            } else if (r0 >= 0) {
                if (!active) v0.push_back({usage[idx], pr, e, r0});
                if (usage[idx] >= min_usage) h0.push_back({usage[idx], pr, e, r0});
            } else if (r1 >= 0) {
                if (!active) v1.push_back({usage[idx], pr, e, r1});
                if (usage[idx] >= min_usage) h1.push_back({usage[idx], pr, e, r1});
            }
        }
        std::sort(cand.begin(), cand.end(), hot_first);
        std::sort(v0.begin(), v0.end(), cold_first);
        std::sort(v1.begin(), v1.end(), cold_first);

        double ld0 = (size_t) l < layer_load0.size() ? (double) layer_load0[(size_t) l] : 0.0;
        double ld1 = (size_t) l < layer_load1.size() ? (double) layer_load1[(size_t) l] : 0.0;
        size_t i0 = 0, i1 = 0;
        if (!cand.empty() && (!v0.empty() || !v1.empty())) {
            for (const Item& c : cand) {
                while (i0 < v0.size() && touched[(size_t) v0[i0].e]) ++i0;
                while (i1 < v1.size() && touched[(size_t) v1[i1].e]) ++i1;
                const bool ok0 = (i0 < v0.size()) && (c.u >= v0[i0].u + min_gain);
                const bool ok1 = (i1 < v1.size()) && (c.u >= v1[i1].u + min_gain);
                if (!ok0 && !ok1) break;
                int pick = 0;
                if (ok0 && ok1) {
                    const float du = v0[i0].u - v1[i1].u;
                    if (du < -0.5f) {
                        pick = 0;
                    } else if (du > 0.5f) {
                        pick = 1;
                    } else {
                        const double d0 = std::max(0.0, (double) (c.u - v0[i0].u));
                        const double d1 = std::max(0.0, (double) (c.u - v1[i1].u));
                        const double t_if0 = std::max((ld0 + d0) * nc0, ld1 * nc1);
                        const double t_if1 = std::max(ld0 * nc0, (ld1 + d1) * nc1);
                        if (t_if0 < t_if1 - 1e-6) pick = 0;
                        else if (t_if1 < t_if0 - 1e-6) pick = 1;
                        else pick = (nc0 <= nc1) ? 0 : 1;
                    }
                } else {
                    pick = ok0 ? 0 : 1;
                }
                const Item& vic = (pick == 0) ? v0[i0++] : v1[i1++];
                miss_swaps.push_back({c.u - vic.u, (int32_t) l, c.e, vic.e, pick, vic.slot, -1});
                touched[(size_t) c.e] = 1;
                touched[(size_t) vic.e] = 1;
                const double du_net = std::max(0.0, (double) (c.u - vic.u));
                if (pick == 0) ld0 += du_net;
                else ld1 += du_net;
            }
        }

        // Cross-card hot<->cold rebalancing: when one card's expected layer time exceeds the other by >10%,
        // swap a hot resident expert off the overloaded card with a cold inactive expert on the faster/underloaded card.
        const double t0 = ld0 * nc0;
        const double t1 = ld1 * nc1;
        if (std::max(t0, t1) > std::min(t0, t1) * 1.10 + 1e-6) {
            const int src_rk = (t1 > t0) ? 1 : 0;
            const int dst_rk = 1 - src_rk;
            std::vector<Item>& src_hot = (src_rk == 0) ? h0 : h1;
            const std::vector<Item>& dst_cold = (dst_rk == 0) ? v0 : v1;
            if (!src_hot.empty() && !dst_cold.empty()) {
                std::sort(src_hot.begin(), src_hot.end(), hot_first);
                size_t ci = 0;
                for (const Item& h : src_hot) {
                    if (touched[(size_t) h.e]) continue;
                    while (ci < dst_cold.size() && touched[(size_t) dst_cold[ci].e]) ++ci;
                    if (ci >= dst_cold.size()) break;
                    const Item& v = dst_cold[ci];
                    if (h.u < v.u + min_gain) break;
                    const double du = (double) (h.u - v.u);
                    const double ld_src = (src_rk == 0) ? ld0 : ld1;
                    const double ld_dst = (dst_rk == 0) ? ld0 : ld1;
                    const double c_src = (src_rk == 0) ? nc0 : nc1;
                    const double c_dst = (dst_rk == 0) ? nc0 : nc1;
                    const double t_before = std::max(ld_src * c_src, ld_dst * c_dst);
                    const double t_after = std::max(std::max(0.0, ld_src - du) * c_src, (ld_dst + du) * c_dst);
                    const double delta_t = t_before - t_after;
                    if (delta_t < 0.5 * (double) min_gain) continue;
                    rebal_swaps.push_back({(float) delta_t, (int32_t) l, h.e, v.e, dst_rk, v.slot, h.slot});
                    touched[(size_t) h.e] = 1;
                    touched[(size_t) v.e] = 1;
                    ++ci;
                    if (src_rk == 0) {
                        ld0 = std::max(0.0, ld0 - du);
                        ld1 += du;
                    } else {
                        ld1 = std::max(0.0, ld1 - du);
                        ld0 += du;
                    }
                    if (std::max(ld0 * nc0, ld1 * nc1) <= std::min(ld0 * nc0, ld1 * nc1) * 1.10 + 1e-6) break;
                }
            }
        }
    }
    auto by_gain = [](const Ep2AdaptSwap& a, const Ep2AdaptSwap& b) { return a.gain > b.gain; };
    std::stable_sort(miss_swaps.begin(), miss_swaps.end(), by_gain);
    std::stable_sort(rebal_swaps.begin(), rebal_swaps.end(), by_gain);
    std::vector<Ep2AdaptSwap> swaps;
    swaps.reserve(std::min<size_t>((size_t) max_swaps, miss_swaps.size() + rebal_swaps.size()));
    for (const auto& s : miss_swaps) {
        if ((int) swaps.size() >= max_swaps) break;
        swaps.push_back(s);
    }
    for (const auto& s : rebal_swaps) {
        if ((int) swaps.size() >= max_swaps) break;
        swaps.push_back(s);
    }
    return swaps;
}

inline std::string ep2_format_demangled_kernel_name(const std::string& demangled, const char* fallback = "kernel") {
    std::string s = demangled;
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (!s.empty() && s.back() == ')') {
        int depth = 0;
        size_t open = std::string::npos;
        for (size_t i = s.size(); i-- > 0;) {
            if (s[i] == ')') ++depth;
            else if (s[i] == '(') {
                if (--depth == 0) {
                    open = i;
                    break;
                }
            }
        }
        if (open != std::string::npos) {
            s.resize(open);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
        }
    }
    int angle = 0, paren = 0;
    size_t last_ns = std::string::npos;
    size_t last_sp = std::string::npos;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '<') ++angle;
        else if (c == '>' && angle > 0) --angle;
        else if (c == '(') ++paren;
        else if (c == ')' && paren > 0) --paren;
        else if (angle == 0 && paren == 0) {
            if (c == ':' && i + 1 < s.size() && s[i + 1] == ':') {
                last_ns = i;
                ++i;
            } else if (c == ' ') {
                last_sp = i;
            }
        }
    }
    if (last_ns != std::string::npos && last_ns + 2 < s.size()) {
        s = s.substr(last_ns + 2);
    } else if (last_sp != std::string::npos && last_sp + 1 < s.size()) {
        s = s.substr(last_sp + 1);
    }
    if (s.empty()) {
        s = (fallback != nullptr && fallback[0] != '\0') ? std::string(fallback) : std::string("kernel");
    }
    if (s.size() > 60) s.resize(60);
    return s;
}

struct Ep2QsaSyncCounts {
    int64_t used_pages = 0;
    int64_t used_blocks = 0;
    size_t idx_block_pos_bytes = sizeof(int32_t);
};

// QsaState::idx_block_pos is a single int32_t (layer.cpp: qsa_state_init), not per-block.
inline Ep2QsaSyncCounts ep2_qsa_sync_counts(int64_t n_ctx, int64_t page_size, int64_t idx_block,
                                            int64_t cap_pages, int64_t cap_blocks) {
    Ep2QsaSyncCounts c{};
    const int64_t ctx = std::max<int64_t>(n_ctx, 1);
    const int64_t ps = std::max<int64_t>(page_size, 1);
    const int64_t ib = std::max<int64_t>(idx_block, 1);
    c.used_pages = std::min<int64_t>(std::max<int64_t>(cap_pages, 0), (ctx + ps - 1) / ps + 1);
    c.used_blocks = std::min<int64_t>(std::max<int64_t>(cap_blocks, 0), std::max<int64_t>(n_ctx, 0) / ib + 2);
    c.idx_block_pos_bytes = sizeof(int32_t);
    return c;
}

inline int64_t ep2_kv_sync_chunk_pages(int64_t head_stride_bytes, size_t max_chunk_bytes = 4ull << 20) {
    if (head_stride_bytes <= 0) return 0;
    const int64_t pages = (int64_t) (max_chunk_bytes / (size_t) head_stride_bytes);
    return pages > 0 ? pages : 1;
}

inline int64_t ep2_kv_dual_chunk_pages(int64_t head_stride_bytes, size_t max_chunk_bytes = 8ull << 20) {
    if (head_stride_bytes <= 0) return 0;
    const uint64_t dual = (uint64_t) head_stride_bytes * 2ull;
    const int64_t pages = (int64_t) (max_chunk_bytes / dual);
    return pages > 0 ? pages : 1;
}

inline const char* ep2_kv_format_name(bool kv_hybrid, bool kv_q4, bool kv_int8, bool kv_fp8) {
    if (kv_hybrid) return "k8v4";
    if (kv_q4) return "q4_0";
    if (kv_int8) return kv_fp8 ? "fp8" : "int8";
    return "fp16";
}

// GDN recurrent state has layout [S, h_v, S]: element (row, head, col) = (row * h_v + head) * S + col.
inline size_t ep2_gdn_state_row_stride_bytes(int64_t h_v, int64_t s) {
    return (size_t) h_v * (size_t) s * sizeof(float);
}

inline size_t ep2_gdn_state_head_offset_floats(int64_t head_begin, int64_t s) {
    return (size_t) head_begin * (size_t) s;
}

inline size_t ep2_gdn_state_slice_width_bytes(int64_t head_count, int64_t s) {
    return (size_t) head_count * (size_t) s * sizeof(float);
}

inline void ep2_fill_commit_buf(int64_t pos0, int n_keep, int max_t, int32_t* out) {
    out[0] = n_keep;
    out[1] = n_keep > 0 ? (n_keep - 1) : 0;
    for (int t = 0; t < max_t; ++t) out[2 + t] = t < n_keep ? (int32_t) (pos0 + t) : -1;
}

// Four bits identify a slot. Absolute positions change at replay and are never
// part of a graph key. Require contiguous rows within every sequence.
inline constexpr int kEp2MaxT = 16;
// All 64 bits can be occupied by nonzero slot nibbles.
struct Ep2LayoutKey {
    uint64_t slots = 0;
    bool identity = false;
    explicit operator bool() const { return slots != 0; }
    bool operator==(Ep2LayoutKey rhs) const { return slots == rhs.slots && identity == rhs.identity; }
    bool operator!=(Ep2LayoutKey rhs) const { return !(*this == rhs); }
};
inline Ep2LayoutKey ep2_slot_layout(const int* rows, const int64_t* pos, int T, int slots, int64_t cells,
                                int64_t selection_cap = 0) {
    if (T < 1 || T > kEp2MaxT || slots < 1 || slots > 8) return {};
    uint64_t key = 0;
    unsigned seen = 0;
    for (int t = 0; t < T; ++t) {
        const int b = rows[t];
        if (b < 0 || b >= slots || pos[t] < 0 || pos[t] >= cells) return {};
        if (t && rows[t - 1] == b) {
            if (pos[t] != pos[t - 1] + 1) return {};
        } else if (seen & (1u << b)) return {};
        seen |= 1u << b;
        key = (key << 4) | (b + 1);
    }
    return {key, *std::max_element(pos, pos + T) < selection_cap};
}

struct Ep2PolicyInput {
    bool enabled = false;
    int device_count = 0;
    ModelGeometry g{};
    bool multi_gpu = false;
    bool has_peer_device = false;
    int pipeline_windows = 0;
    int batch = 1;
    bool native_pack = false;
    bool has_native_head = false;
    bool loop_on = false;
    bool kv_streamed = false;
    bool kv_elastic = false;
    bool has_mtp = false;
    bool has_dflash2 = false;
    bool draft_tap_block = false;
    bool has_spec_prob = false;
    int primary_device = 0;
    int mtp_device = -1;
};

struct Ep2PolicyDecision {
    bool ok = false;
    std::string reason;
};

inline Ep2PolicyDecision ep2_check(const Ep2PolicyInput& in) {
    if (!in.enabled) return {false, "STRATA_EP2 not requested"};
    if (in.device_count < 2) return {false, "STRATA_EP2=1 requires at least 2 CUDA GPUs"};
    if (in.multi_gpu) return {false, "STRATA_EP2=1 cannot be combined with --layer-split"};
    if (in.has_peer_device) return {false, "STRATA_EP2=1 cannot be combined with --peer-device"};
    if (in.pipeline_windows > 0) return {false, "STRATA_EP2=1 cannot be combined with --pipeline-windows"};
    if (in.batch > 8)
        return {false, "STRATA_EP2=1 supports up to eight slots"};
    if (!in.native_pack) return {false, "STRATA_EP2=1 requires a native (IQ/GGUF) pack"};
    if (!in.has_native_head) return {false, "STRATA_EP2=1 requires the native output head"};
    if (in.loop_on) return {false, "STRATA_EP2=1 does not support looped adapters"};
    if (in.kv_elastic) return {false, "STRATA_EP2=1 cannot be combined with --kv-grow (elastic VMM KV is single-GPU)"};
    if (in.has_dflash2 && in.has_mtp)
        return {false, "STRATA_EP2=1 with DFlash2 requires --draft-fallback none"};
    if (in.has_dflash2 && !in.draft_tap_block)
        return {false, "STRATA_EP2=1 with Qwen4 DFlash2 requires --draft-tap block-input"};
    if (in.has_mtp && in.has_spec_prob)
        return {false, "STRATA_EP2=1 with --mtp does not support STRATA_SPEC_PROB=1 yet"};
    if (in.has_mtp && in.mtp_device >= 0 && in.mtp_device != in.primary_device &&
        in.mtp_device != (in.primary_device == 0 ? 1 : 0))
        return {false, "STRATA_EP2=1 requires the MTP drafter on one of the two ranks"};

    const ModelGeometry& g = in.g;
    const bool shape_ok =
        g.n_embd == 2048 && g.n_layers == 40 && g.qsa_interval == 4 &&
        g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 &&
        g.ssm_state_size == 128 && g.ssm_k_heads == 16 && g.ssm_v_heads == 32 &&
        g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 &&
        g.hc == 4 && g.hc_lr == 256 &&
        g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512;
    if (!shape_ok) return {false, "STRATA_EP2=1 currently supports q4_lite (Qwen4-35B-A3B) geometry only"};
    return {true, {}};
}

// The EP2 backend still routes whole experts and specializes GDN for a 2:1 ratio.
inline ModelGeometry ep2_half_geometry(const ModelGeometry& g) {
    auto local = tp_partition(g, 2).local;
    local.n_ff = g.n_ff;
    return local;
}

using Ep2HeadRange = TpHeadRange;
struct Ep2GdnSlices {
    Ep2HeadRange q{}, k{}, v[2]{};
    int n_v_ranges = 0;
};

inline Ep2GdnSlices ep2_gdn_slices(int rank, bool grouped, int64_t keys = 16, int64_t values = 32) {
    const auto plan = tp_gdn_ranges(keys, values, 2, rank, grouped);
    return {plan.k, plan.k, {plan.value(0), plan.value(1)}, plan.count};
}

inline void ep2_partition_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                  int64_t n_layers, int64_t n_expert,
                                  int64_t cap0, int64_t cap1,
                                  std::vector<std::pair<int32_t, int32_t>>& out0,
                                  std::vector<std::pair<int32_t, int32_t>>& out1) {
    out0.clear();
    out1.clear();
    if (n_layers <= 0 || n_expert <= 0 || (cap0 <= 0 && cap1 <= 0)) return;
    std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
    std::vector<int> layer_parity((size_t) n_layers, 0);

    auto emit = [&](int32_t l, int32_t e) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) return;
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (seen[idx]) return;
        seen[idx] = 1;
        const bool can0 = (int64_t) out0.size() < cap0;
        const bool can1 = (int64_t) out1.size() < cap1;
        if (!can0 && !can1) return;
        int target = 0;
        if (can0 && can1) {
            target = layer_parity[(size_t) l] & 1;
            layer_parity[(size_t) l] ^= 1;
        } else {
            target = can0 ? 0 : 1;
        }
        if (target == 0) out0.emplace_back(l, e);
        else out1.emplace_back(l, e);
    };

    for (const auto& pr : ranked) {
        if ((int64_t) out0.size() >= cap0 && (int64_t) out1.size() >= cap1) break;
        emit(pr.first, pr.second);
    }
    for (int32_t e = 0; e < n_expert && ((int64_t) out0.size() < cap0 || (int64_t) out1.size() < cap1); ++e) {
        for (int32_t l = 0; l < n_layers && ((int64_t) out0.size() < cap0 || (int64_t) out1.size() < cap1); ++l) {
            emit(l, e);
        }
    }
}

inline double ep2_expert_rank_weight(int layer_rank) {
    const int r = layer_rank > 0 ? layer_rank : 0;
    return 1.0 / std::sqrt((double) r + 6.0);
}

// Gate and up are row shards. Each down row has two independent K-blocks.
inline void ep2_slice_expert(uint8_t* dst, const uint8_t* src, size_t up, size_t down_row,
                             int64_t rows, int rank) {
    const size_t half = up / 2, block = down_row / 2;
    std::memcpy(dst, src + rank * half, half);
    std::memcpy(dst + half, src + up + rank * half, half);
    for (int64_t i = 0; i < rows; ++i)
        std::memcpy(dst + up + i * block, src + 2 * up + i * down_row + rank * block, block);
}

inline bool ep2_width_fits(uint64_t bytes, uint64_t budget0, uint64_t budget1) {
    return bytes && bytes <= budget0 && bytes <= budget1;
}

struct Ep2ExpertUnionPlan {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t cnt0 = 0;
    int64_t cnt1 = 0;
    uint64_t used0_bytes = 0;
    uint64_t used1_bytes = 0;
    std::vector<int64_t> n0;
    std::vector<int64_t> n1;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> layer_union;  // per layer: (expert, global_ord) hottest-first
};

struct Ep2PlacementSummary {
    double cost0 = 1.0;
    double cost1 = 1.0;
    double target_share0 = 0.50;
    double expected_share0 = 0.50;
    double expected_time_ratio = 1.0;  // (expected_share1 * cost1) / (expected_share0 * cost0)
};

// Pass 1: exact byte-budgeted maximal union and per-layer slot counts (independent of card speed).
inline Ep2ExpertUnionPlan ep2_plan_expert_union(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                int64_t n_layers, int64_t n_expert,
                                                const std::vector<uint64_t>& layer_slot_bytes,
                                                uint64_t budget0_bytes, uint64_t budget1_bytes,
                                                int64_t cap0_slots, int64_t cap1_slots) {
    Ep2ExpertUnionPlan plan{};
    plan.n_layers = n_layers;
    plan.n_expert = n_expert;
    if (n_layers <= 0 || n_expert <= 0 || (int64_t) layer_slot_bytes.size() < n_layers) return plan;
    if ((budget0_bytes == 0 || cap0_slots == 0) && (budget1_bytes == 0 || cap1_slots == 0)) return plan;

    uint64_t min_slot_b = UINT64_MAX;
    double sum_sb = 0.0;
    int valid_layers = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (layer_slot_bytes[(size_t) l] > 0) {
            if (layer_slot_bytes[(size_t) l] < min_slot_b) min_slot_b = layer_slot_bytes[(size_t) l];
            sum_sb += (double) layer_slot_bytes[(size_t) l];
            ++valid_layers;
        }
    }
    if (min_slot_b == UINT64_MAX || valid_layers == 0) return plan;
    const double avg_sb = sum_sb / (double) valid_layers;
    const double eff_b0 = (cap0_slots >= 0)
                              ? std::min((double) budget0_bytes, (double) cap0_slots * avg_sb)
                              : (double) budget0_bytes;
    const double eff_b1 = (cap1_slots >= 0)
                              ? std::min((double) budget1_bytes, (double) cap1_slots * avg_sb)
                              : (double) budget1_bytes;

    std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
    plan.n0.assign((size_t) n_layers, 0);
    plan.n1.assign((size_t) n_layers, 0);
    plan.layer_union.resize((size_t) n_layers);
    int32_t global_ord = 0;

    auto any_room = [&]() -> bool {
        const bool r0 = (cap0_slots < 0 || plan.cnt0 < cap0_slots) && (plan.used0_bytes + min_slot_b <= budget0_bytes);
        const bool r1 = (cap1_slots < 0 || plan.cnt1 < cap1_slots) && (plan.used1_bytes + min_slot_b <= budget1_bytes);
        return r0 || r1;
    };

    auto admit_union = [&](int32_t l, int32_t e) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) return;
        const uint64_t sb = layer_slot_bytes[(size_t) l];
        if (sb == 0) return;
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (seen[idx]) return;
        const bool can0 = (cap0_slots < 0 || plan.cnt0 < cap0_slots) && (plan.used0_bytes + sb <= budget0_bytes);
        const bool can1 = (cap1_slots < 0 || plan.cnt1 < cap1_slots) && (plan.used1_bytes + sb <= budget1_bytes);
        if (!can0 && !can1) return;
        seen[idx] = 1;
        plan.layer_union[(size_t) l].emplace_back(e, global_ord++);
        int target = 0;
        if (can0 && can1) {
            const double lhs = (double) plan.n0[(size_t) l] * eff_b1;
            const double rhs = (double) plan.n1[(size_t) l] * eff_b0;
            target = (lhs <= rhs) ? 0 : 1;
        } else {
            target = can0 ? 0 : 1;
        }
        if (target == 0) {
            ++plan.n0[(size_t) l];
            ++plan.cnt0;
            plan.used0_bytes += sb;
        } else {
            ++plan.n1[(size_t) l];
            ++plan.cnt1;
            plan.used1_bytes += sb;
        }
    };

    for (const auto& pr : ranked) {
        if (!any_room()) break;
        admit_union(pr.first, pr.second);
    }
    for (int32_t e = 0; e < n_expert && any_room(); ++e) {
        for (int32_t l = 0; l < n_layers && any_room(); ++l) {
            admit_union(l, e);
        }
    }
    return plan;
}

// Pass 2: speed-aware assignment of each layer's admitted union onto exact per-card capacities (n0[l], n1[l])
// so expected routed-expert time equalizes (hits0 * cost0 == hits1 * cost1). Output pairs are layer-grouped so
// slot k matches open_sized(layer-grouped sb) 1-to-1 regardless of card speed.
inline Ep2PlacementSummary ep2_assign_expert_union(const Ep2ExpertUnionPlan& plan,
                                                   double cost0, double cost1,
                                                   std::vector<std::pair<int32_t, int32_t>>& out0,
                                                   std::vector<std::pair<int32_t, int32_t>>& out1) {
    out0.clear();
    out1.clear();
    Ep2PlacementSummary sum{};
    ep2_card_costs_from_ms(cost0, cost1, sum.cost0, sum.cost1);
    const double share0 = ep2_target_share0_from_costs(sum.cost0, sum.cost1);
    const double share1 = 1.0 - share0;
    sum.target_share0 = share0;
    if (plan.n_layers <= 0 || plan.layer_union.size() < (size_t) plan.n_layers) return sum;

    out0.reserve((size_t) plan.cnt0);
    out1.reserve((size_t) plan.cnt1);
    double total_w0 = 0.0, total_w1 = 0.0;
    std::vector<double> pref;
    for (int64_t l = 0; l < plan.n_layers; ++l) {
        const auto& u = plan.layer_union[(size_t) l];
        if (u.empty()) continue;
        const int64_t n = (int64_t) u.size();
        int64_t rem0 = plan.n0[(size_t) l];
        int64_t rem1 = plan.n1[(size_t) l];
        pref.assign((size_t) n + 1, 0.0);
        for (int64_t i = 0; i < n; ++i) pref[(size_t) i + 1] = pref[(size_t) i] + ep2_expert_rank_weight((int) i);
        const double want0 = share0 * pref[(size_t) n];
        double load0 = 0.0, load1 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double wi = pref[(size_t) i + 1] - pref[(size_t) i];
            int target = 0;
            if (rem0 <= 0) {
                target = 1;
            } else if (rem1 <= 0) {
                target = 0;
            } else {
                const double max0_skip = pref[(size_t) (i + 1 + rem0)] - pref[(size_t) (i + 1)];
                const double min0_take = pref[(size_t) n] - pref[(size_t) (n - (rem0 - 1))];
                const bool must0 = (load0 + max0_skip < want0);
                const bool must1 = (load0 + wi + min0_take > want0);
                if (must0 && !must1) {
                    target = 0;
                } else if (must1 && !must0) {
                    target = 1;
                } else if (must0 && must1) {
                    const double err0 = (load0 + wi + min0_take) - want0;
                    const double err1 = want0 - (load0 + max0_skip);
                    target = (err0 <= err1) ? 0 : 1;
                } else {
                    target = (load0 / share0 <= load1 / share1) ? 0 : 1;
                }
            }
            if (target == 0) {
                out0.emplace_back((int32_t) l, u[(size_t) i].first);
                --rem0;
                load0 += wi;
            } else {
                out1.emplace_back((int32_t) l, u[(size_t) i].first);
                --rem1;
                load1 += wi;
            }
        }
        total_w0 += load0;
        total_w1 += load1;
    }
    const double total_w = total_w0 + total_w1;
    if (total_w > 0.0) {
        sum.expected_share0 = total_w0 / total_w;
        const double t0 = sum.expected_share0 * sum.cost0;
        const double t1 = (1.0 - sum.expected_share0) * sum.cost1;
        sum.expected_time_ratio = (t0 > 0.0) ? (t1 / t0) : 1.0;
    }
    return sum;
}

inline void ep2_partition_experts_bytes(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                        int64_t n_layers, int64_t n_expert,
                                        const std::vector<uint64_t>& layer_slot_bytes,
                                        uint64_t budget0_bytes, uint64_t budget1_bytes,
                                        int64_t cap0_slots, int64_t cap1_slots,
                                        std::vector<std::pair<int32_t, int32_t>>& out0,
                                        std::vector<std::pair<int32_t, int32_t>>& out1,
                                        uint64_t& used0_bytes, uint64_t& used1_bytes,
                                        double cost0 = 1.0, double cost1 = 1.0,
                                        Ep2PlacementSummary* summary = nullptr) {
    const Ep2ExpertUnionPlan plan = ep2_plan_expert_union(ranked, n_layers, n_expert, layer_slot_bytes,
                                                          budget0_bytes, budget1_bytes, cap0_slots, cap1_slots);
    used0_bytes = plan.used0_bytes;
    used1_bytes = plan.used1_bytes;
    const Ep2PlacementSummary sum = ep2_assign_expert_union(plan, cost0, cost1, out0, out1);
    if (summary != nullptr) *summary = sum;
}

enum class Ep2WeightKind {
    F32,
    Bf16,
    NativeQuant,
    HcProj,
    HcInject,
    PleKey,
    PleF16,
};

struct Ep2WeightSpec {
    std::string name;
    Ep2WeightKind kind = Ep2WeightKind::F32;
};

inline std::vector<Ep2WeightSpec> ep2_required_weights(const ModelGeometry& g, bool ple_enabled) {
    std::vector<Ep2WeightSpec> out;
    out.reserve((size_t) g.n_layers * 24 + 16);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn_", "hc_ffn_"}) {
            out.push_back({p + hc + "norm.weight", Ep2WeightKind::F32});
            out.push_back({p + hc + "down.weight", Ep2WeightKind::HcProj});
            out.push_back({p + hc + "up.weight", Ep2WeightKind::HcProj});
            out.push_back({p + hc + "inject.weight", Ep2WeightKind::HcInject});
        }
        out.push_back({p + "ffn_gate_inp.weight", Ep2WeightKind::Bf16});
        out.push_back({p + "ffn_gate_inp_shexp.weight", Ep2WeightKind::Bf16});
        out.push_back({p + "ffn_gate_shexp.weight", Ep2WeightKind::NativeQuant});
        out.push_back({p + "ffn_up_shexp.weight", Ep2WeightKind::NativeQuant});
        out.push_back({p + "ffn_down_shexp.weight", Ep2WeightKind::NativeQuant});
        if (!is_qsa_layer(g, l)) {
            out.push_back({p + "attn_qkv.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "attn_gate.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "ssm_out.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "ssm_alpha.weight", Ep2WeightKind::Bf16});
            out.push_back({p + "ssm_beta.weight", Ep2WeightKind::Bf16});
            out.push_back({p + "ssm_conv1d.weight", Ep2WeightKind::F32});
            out.push_back({p + "ssm_norm.weight", Ep2WeightKind::F32});
            out.push_back({p + "ssm_dt.bias", Ep2WeightKind::F32});
            out.push_back({p + "ssm_a", Ep2WeightKind::F32});
        } else {
            out.push_back({p + "attn_q.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "attn_k.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "attn_v.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "attn_output.weight", Ep2WeightKind::NativeQuant});
            out.push_back({p + "attn_q_norm.weight", Ep2WeightKind::F32});
            out.push_back({p + "attn_k_norm.weight", Ep2WeightKind::F32});
            out.push_back({p + "indexer.k_proj.weight", Ep2WeightKind::Bf16});
            out.push_back({p + "indexer.k_norm.weight", Ep2WeightKind::F32});
            out.push_back({p + "indexer.q_proj.weight", Ep2WeightKind::Bf16});
            out.push_back({p + "indexer.q_norm.weight", Ep2WeightKind::F32});
        }
    }
    if (ple_enabled) {
        out.push_back({"blk.1.ple_key.weight", Ep2WeightKind::PleKey});
        out.push_back({"blk.1.ple_value.weight", Ep2WeightKind::Bf16});
        out.push_back({"blk.1.ple_norm_key.weight", Ep2WeightKind::F32});
        out.push_back({"blk.1.ple_norm_query.weight", Ep2WeightKind::F32});
        out.push_back({"blk.1.ple_norm_conv.weight", Ep2WeightKind::F32});
        out.push_back({"blk.1.ple_conv1d.weight", Ep2WeightKind::PleF16});
    }
    out.push_back({"output_hc_norm.weight", Ep2WeightKind::F32});
    out.push_back({"output_hc_down.weight", Ep2WeightKind::HcProj});
    out.push_back({"output_hc_up.weight", Ep2WeightKind::HcProj});
    return out;
}

inline std::string ep2_format_missing_weights(const std::vector<std::string>& problems) {
    if (problems.empty()) return {};
    std::string msg = "ep2: weight self-check failed (" + std::to_string(problems.size()) + " issue";
    if (problems.size() != 1) msg += "s";
    msg += "):";
    for (const auto& item : problems) {
        msg += "\n  - ";
        msg += item;
    }
    return msg;
}

inline void ep2_add_split_pieces(Ep2WeightSplit& sp, int rank,
                                 const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    int src_off = 0;
    for (const auto& rg : ranges) {
        if (sp.n_pieces < 8) {
            sp.pieces[sp.n_pieces++] = Ep2WeightSplit::Piece{
                rank, src_off, (int) rg.first, (int) rg.second
            };
        }
        src_off += (int) rg.second;
    }
}

// Verifies that split pieces partition [0, full_dim) with zero overlap, zero gaps, and valid rank offsets.
inline bool ep2_validate_split_pieces(const Ep2WeightSplit& sp, int64_t full_dim, int64_t rank_dim) {
    if (sp.n_pieces <= 0 || sp.n_pieces > 8 || full_dim <= 0 || rank_dim <= 0) return false;
    std::vector<uint8_t> covered((size_t) full_dim, 0);
    int64_t rank_sum[2] = {0, 0};
    for (int i = 0; i < sp.n_pieces; ++i) {
        const auto& pc = sp.pieces[i];
        if (pc.rank < 0 || pc.rank > 1 || pc.count <= 0) return false;
        if (pc.src_off < 0 || (int64_t) pc.src_off + pc.count > rank_dim) return false;
        if (pc.dst_off < 0 || (int64_t) pc.dst_off + pc.count > full_dim) return false;
        rank_sum[pc.rank] += pc.count;
        for (int64_t j = 0; j < pc.count; ++j) {
            uint8_t& c = covered[(size_t) (pc.dst_off + j)];
            if (c) return false;
            c = 1;
        }
    }
    if (rank_sum[0] != rank_dim || rank_sum[1] != rank_dim) return false;
    for (uint8_t c : covered) {
        if (!c) return false;
    }
    return true;
}

// Required FP16 elements inside Gemm::scratch_ to reconstruct a split weight (full FP16 + col temps + rank-1 quant stage).
inline int64_t ep2_split_scratch_elems_needed(int split_axis, int64_t N, int64_t K, int64_t rank_cols,
                                              uint64_t rank1_quant_bytes) {
    constexpr int64_t kAlignElems = 128;  // 256 bytes in FP16 elements
    auto align_e = [](int64_t e) { return (e + kAlignElems - 1) & ~(kAlignElems - 1); };
    int64_t elems = align_e(N * K);
    if (split_axis == 1) {
        elems += align_e(N * rank_cols);
        elems += align_e(N * rank_cols);
    }
    const int64_t stage_elems = (int64_t) ((rank1_quant_bytes + 1) / 2);
    elems += align_e(stage_elems);
    return elems;
}

}  // namespace strata::core
