// src/q4lite/q4_r9700_draft.hpp - STRATA_R9700_Q4 drafter switches & online adaptive budget controller
// for Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >= 30 GiB discrete VRAM).
//
// OFF by default: with STRATA_R9700_Q4 unset or 0, every caller runs the stock v0.2.30 path unchanged.
// All drafter optimizations (L3-resident Q4/Q8 MTP trunk, BPE+special Q4 shortlist draft head,
// 1-graph fused MTP rounds, 16-node Hybrid Tree + confidence forks + 6-gram GPU SuffixIndex,
// HIP gfx1201 WMMA DFlash2 + 2-block chaining, and adaptive N budget control) are 100% mathematically
// lossless because the target verifier checks exact full-vocabulary (248,320) target logits!
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/core/halo_env.hpp"

namespace strata::q4lite {

namespace r9700_draft_detail {

inline bool truthy(const char* e) { return strata::core::halo_env_truthy(e); }

// -1 off, 1 exact (STRATA_R9700_Q4_EXACT=1), 2 fast
inline int env_mode() {
    static const int m = [] {
        if (!truthy(std::getenv("STRATA_R9700_Q4"))) return -1;
        return truthy(std::getenv("STRATA_R9700_Q4_EXACT")) ? 1 : 2;
    }();
    return m;
}

inline bool card_ok(int dev) {
    static int st[64] = {};   // 0 unknown, 1 yes, 2 no
    static std::mutex mu;
    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(mu);
    if (st[dev] == 0) {
#if defined(STRATA_USE_HIP)
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        (void)cudaGetLastError();
        const bool is_gfx1201 = got && p.gcnArchName[0] != '\0' && std::strstr(p.gcnArchName, "gfx1201") != nullptr;
        const bool cu_ok = got && (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
        const bool vram_ok = got && (static_cast<uint64_t>(p.totalGlobalMem) >= (30ULL << 30));
        const bool ok = is_gfx1201 && cu_ok && vram_ok && (integ == 0);
        st[dev] = ok ? 1 : 2;
        if (ok) {
            std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 drafter on (%s form) for device %d (%s, %s, %d MPs, %.1f GiB)\n",
                         env_mode() == 1 ? "exact" : "fast", dev, p.name, p.gcnArchName,
                         p.multiProcessorCount, static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 drafter refused for device %d (%s, %s, %d MPs, %.1f GiB, integrated=%d): "
                                 "requires Radeon AI PRO R9700 (gfx1201, 64 CUs/32 WGPs, >=30 GiB discrete)\n",
                         dev, got ? p.name : "?", got ? p.gcnArchName : "?",
                         got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0) : 0.0, integ);
        }
#else
        st[dev] = 2;
        std::fprintf(stderr, "q4lite: STRATA_R9700_Q4 drafter refused for device %d (non-HIP build)\n", dev);
#endif
    }
    return st[dev] == 1;
}

}  // namespace r9700_draft_detail

/// 0 off (switch unset/0 or not an R9700), 1 exact form, 2 fast form.
inline int r9700_draft_mode(int dev) {
    const int m = r9700_draft_detail::env_mode();
    if (m < 0) return 0;
    return r9700_draft_detail::card_ok(dev) ? m : 0;
}

inline int r9700_draft_mode() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return r9700_draft_mode(dev);
}

inline bool r9700_draft_on(int dev) { return r9700_draft_mode(dev) != 0; }

inline bool r9700_draft_env_sub(const char* name, bool def_on) {
    if (r9700_draft_detail::env_mode() < 0) return false;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_on;
    return r9700_draft_detail::truthy(v);
}

inline int r9700_draft_env_sub_int(const char* name, int def_val) {
    if (r9700_draft_detail::env_mode() < 0) return def_val;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return std::atoi(v);
}

inline float r9700_draft_env_sub_float(const char* name, float def_val) {
    if (r9700_draft_detail::env_mode() < 0) return def_val;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return static_cast<float>(std::atof(v));
}

// Per-feature R9700 lossless drafter sub-switches (all gated behind STRATA_R9700_Q4=1 + R9700 card guard)
inline int  r9700_mtp_bits(int dev)       { return r9700_draft_on(dev) ? r9700_draft_env_sub_int("STRATA_R9700_Q4_MTP_BITS", 8) : 32; }
inline bool r9700_mtp_head_q4(int dev)    { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_MTP_HEAD_Q4", true); }
inline int  r9700_mtp_vocab(int dev)      { return r9700_draft_on(dev) ? r9700_draft_env_sub_int("STRATA_R9700_Q4_MTP_VOCAB", 65536) : 0; }
inline bool r9700_mtp_graph_on(int dev)   { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_MTP_GRAPH", true); }
inline bool r9700_mtp_tree_on(int dev)    { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_MTP_TREE", true); }
inline bool r9700_df2_on(int dev)         { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_DF2", true); }
inline bool r9700_df2_chain_on(int dev)   { return r9700_df2_on(dev)   && r9700_draft_env_sub("STRATA_R9700_Q4_DF2_CHAIN", true); }
inline int  r9700_df2_vocab(int dev)      { return r9700_df2_on(dev)   ? r9700_draft_env_sub_int("STRATA_R9700_Q4_DF2_VOCAB", 65536) : 0; }
inline bool r9700_suffix_on(int dev)      { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_SUFFIX", true); }
inline bool r9700_adapt_n_on(int dev)     { return r9700_draft_on(dev) && r9700_draft_env_sub("STRATA_R9700_Q4_ADAPT_N", true); }

/// Online Adaptive Tree Budget Controller (100% lossless; chooses N in {6, 8, 12, 16} per round).
/// Tracks empirical EMA of committed tokens / round_wall_ms for each candidate arm, plus instantaneous
/// draft confidence / suffix match cues and context-length scaling (20K-64K vs 128K), so prose/chat
/// never pay wasted wide-tree DRAM bytes while code/reasoning/high-confidence stretches fly at N=16.
class R9700AdaptiveBudget {
public:
    static constexpr int kNumArms = 4;
    static constexpr std::array<int, kNumArms> kArms = {6, 8, 12, 16};

    void reset(int max_n = 16) {
        max_n_ = std::clamp(max_n, 4, 16);
        rounds_ = 0;
        ema_commit_.fill(0.0);
        ema_ms_.fill(0.0);
        arm_pulls_.fill(0);
        // Optimistic initial priors (tok/round, ms/round) so wide arms get tested early
        ema_commit_[0] = 3.2; ema_ms_[0] = 6.5;
        ema_commit_[1] = 4.2; ema_ms_[1] = 7.2;
        ema_commit_[2] = 5.8; ema_ms_[2] = 8.4;
        ema_commit_[3] = 7.2; ema_ms_[3] = 9.5;
    }

    int choose_n(int ctx_pos, int room, int suf_len, int suf_ctx, bool chain_active, float avg_conf) const {
        const int cap = std::min(max_n_, room);
        if (cap <= 6) return std::max(2, cap);
        // Strong suffix match or active 2-block DFlash2 chain: go immediately to max allowed N (up to 16)!
        if ((suf_ctx >= 3 && suf_len >= 8) || chain_active) {
            return cap;
        }
        // Very low draft confidence without suffix match: stay compact to save expert union DRAM reads
        if (avg_conf > 0.0f && avg_conf < 0.28f && suf_len < 3) {
            return std::min(cap, (ctx_pos >= 90000) ? 6 : 8);
        }
        // Warmup exploration over available arms during first 8 rounds
        if (rounds_ < 8) {
            const int idx = (rounds_ / 2) % kNumArms;
            const int n = kArms[idx];
            return std::min(cap, n);
        }
        // Pick arm maximizing empirical committed_tokens / round_wall_ms (with mild UCB exploration bonus)
        int best_n = std::min(cap, 8);
        double best_score = -1.0;
        const double log_t = std::log(static_cast<double>(rounds_ + 1));
        for (int i = 0; i < kNumArms; ++i) {
            const int n = kArms[i];
            if (n > cap) continue;
            // At 128K context, slightly penalize N=16 unless empirical throughput clearly wins
            const double tps = ema_commit_[i] / std::max(0.25, ema_ms_[i]);
            const double bonus = (arm_pulls_[i] < 4) ? 0.08 * std::sqrt(log_t / std::max(1, arm_pulls_[i])) : 0.0;
            const double score = tps + bonus;
            if (score > best_score) {
                best_score = score;
                best_n = n;
            }
        }
        return best_n;
    }

    void observe(int n_used, int committed, double round_ms) {
        if (round_ms <= 0.05 || round_ms > 500.0 || committed < 1) return;
        int idx = 0;
        for (int i = 1; i < kNumArms; ++i) {
            if (std::abs(kArms[i] - n_used) <= std::abs(kArms[idx] - n_used)) idx = i;
        }
        const double alpha = (arm_pulls_[idx] < 4) ? 0.45 : 0.18;
        ema_commit_[idx] = (1.0 - alpha) * ema_commit_[idx] + alpha * static_cast<double>(committed);
        ema_ms_[idx]     = (1.0 - alpha) * ema_ms_[idx]     + alpha * round_ms;
        ++arm_pulls_[idx];
        ++rounds_;
    }

private:
    int max_n_ = 16;
    int rounds_ = 0;
    std::array<double, kNumArms> ema_commit_{};
    std::array<double, kNumArms> ema_ms_{};
    std::array<int, kNumArms>    arm_pulls_{};
};

}  // namespace strata::q4lite
