// include/strata/core/r9700_q4_draft.hpp - STRATA_R9700_Q4 drafter switches for main `strata` GGUF engine
// on Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >= 30 GiB discrete VRAM).
//
// OFF by default: when STRATA_R9700_Q4 is unset or 0, every caller runs the stock v0.2.30 path unchanged.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include "strata/spec/ubtree.hpp"
#include <cstdlib>
#include <cstring>

#include "strata/core/halo_env.hpp"

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#endif

namespace strata::core {

inline bool r9700_q4_draft_env(const char* name) { return halo_env_truthy(std::getenv(name)); }

inline bool r9700_q4_draft_requested() {
    static const bool r = r9700_q4_draft_env("STRATA_R9700_Q4");
    return r;
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
inline bool r9700_q4_draft_card(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool is_gfx1201 = p.gcnArchName[0] != '\0' && std::strstr(p.gcnArchName, "gfx1201") != nullptr;
    const bool cu_ok = (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
    const bool vram_ok = static_cast<uint64_t>(p.totalGlobalMem) >= (30ULL << 30);
    return is_gfx1201 && cu_ok && vram_ok && (p.integrated == 0);
}
#endif

/// True iff STRATA_R9700_Q4=1 AND every visible HIP device is a Radeon AI PRO R9700 (gfx1201, >=30 GiB, 64 CUs/32 WGPs, discrete).
inline bool r9700_q4_draft_active() {
    static const bool on = [] {
        if (!r9700_q4_draft_requested()) return false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: no HIP device\n");
            return false;
        }
        for (int d = 0; d < n && d < 64; ++d) {
            if (!r9700_q4_draft_card(d)) {
                cudaDeviceProp p{};
                const bool got = cudaGetDeviceProperties(&p, d) == cudaSuccess;
                if (!got) (void)cudaGetLastError();
                std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: device %d (%s, %d MPs, %.1f GiB, %s) "
                                     "is not a Radeon AI PRO R9700 (gfx1201, 64 CUs/32 WGPs, >=30 GiB discrete)\n",
                             d, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                             got ? static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0) : 0.0,
                             got && p.integrated ? "integrated" : "discrete");
                return false;
            }
        }
        return true;
#else
        std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: not a HIP build\n");
        return false;
#endif
    }();
    return on;
}

inline bool r9700_q4_draft_exact() {
    static const bool e = r9700_q4_draft_active() && r9700_q4_draft_env("STRATA_R9700_Q4_EXACT");
    return e;
}

inline bool r9700_q4_draft_part(const char* name, bool def_on = true) {
    if (!r9700_q4_draft_active()) return false;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_on;
    return halo_env_truthy(v);
}


/// Online empirical Dinkelbach (renewal-reward) linear/chained window optimizer (100% lossless).
/// Maintains per-width EMA round latency ms[1..16] (adapting automatically to stock OR fast
/// verifier, 4K OR 128K context) and chooses T* = argmax_{T in [1..cap]} E[C(T)] / ms[T],
/// where E[C(T)] = 1 + sum_{k=0..T-2} prod_{j=0..k} p[j].
struct R9700LinearDinkelbach {
    static constexpr int kMaxN = 16;
    double ms[kMaxN + 1] = {};
    int    obs[kMaxN + 1] = {};

    R9700LinearDinkelbach() { reset(); }

    static constexpr double kPrior[kMaxN + 1] = {
        // Calibrated to R9700 Phase-2 merged verifier (T1=12.5..T16=20.4ms) + ~0.85ms gfx1201 WMMA DFlash2.
        13.4, 13.4, 13.4, 13.6, 13.8, 14.3, 14.8, 15.6, 16.4,
        16.8, 17.2, 17.6, 18.0, 18.8, 19.6, 20.4, 21.2
    };

    void reset() {
        for (int t = 0; t <= kMaxN; ++t) { ms[t] = kPrior[t]; obs[t] = 0; }
    }

    void observe(int T, double round_ms) {
        if (T < 1 || T > kMaxN || round_ms <= 0.1 || round_ms > 500.0) return;
        // Reject transient capture/OS spikes so a single outlier never poisons ms[T]
        if (obs[T] >= 1 && round_ms > 1.55 * ms[T]) return;
        if (obs[T] == 0 && T >= 2 && round_ms > ms[T - 1] + 12.0) return;
        const double alpha = (obs[T] < 4) ? 0.35 : 0.12;
        ms[T] = (obs[T] == 0) ? round_ms : ((1.0 - alpha) * ms[T] + alpha * round_ms);
        ++obs[T];
        // Anchor unobserved widths smoothly to kPrior shifted by observed EMA offset (avoids penalizing T=6..16)
        double off_sum = 0.0;
        int off_n = 0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[u] > 0) { off_sum += (ms[u] - kPrior[u]); ++off_n; }
        }
        const double shift = (off_n > 0) ? (off_sum / (double) off_n) : 0.0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[u] == 0) {
                ms[u] = std::max(1.0, kPrior[u] + shift);
            }
            if (u >= 2 && ms[u] < ms[u - 1] + 0.10) {
                ms[u] = ms[u - 1] + 0.10;
            }
        }
    }

    double est_ms(int T) const {
        if (T < 1) return ms[1];
        if (T > kMaxN) return ms[kMaxN] + 0.75 * (double) (T - kMaxN);
        return ms[T];
    }

    /// Optimal linear window width T* in [1..cap] maximizing expected tok/ms.
    int choose_T(const float* dprob, int cap) const {
        const int lim = std::min(cap, kMaxN);
        if (lim <= 1 || dprob == nullptr) return 1;
        double best_rate = 1.0 / std::max(est_ms(1), 0.5);
        int best_T = 1;
        double surv = 1.0;
        double ec = 1.0;
        for (int t = 2; t <= lim; ++t) {
            const double p = std::clamp((double) dprob[t - 2], 0.0, 1.0);
            surv *= p;
            ec += surv;
            const double rate = ec / std::max(est_ms(t), 0.5);
            if (rate > best_rate) {
                best_rate = rate;
                best_T = t;
            }
            if (surv < 0.02) break;
        }
        return best_T;
    }

    /// True iff cumulative survival across Block 1 (7 drafts) justifies launching Block 2 (draft_block_only).
    bool should_chain(const float* pp7, float min_surv = 0.10f) const {
        if (pp7 == nullptr) return false;
        double surv = 1.0;
        for (int i = 0; i < 7; ++i) surv *= std::clamp((double) pp7[i], 0.0, 1.0);
        return surv >= (double) min_surv;
    }

    /// Globally Bayes-optimal prefix size T* in [2..cap] for a reach-sorted TreePlan16 maximizing E[C(T)] / ms[T].
    int choose_tree16_T(const strata::spec::TreePlan16& plan, int cap) const {
        const int lim = std::min({cap, plan.T, kMaxN});
        if (lim <= 1) return std::max(1, lim);
        double best_rate = 1.0 / std::max(est_ms(1), 0.5);
        int best_T = 1;
        double ec = 1.0;
        for (int t = 2; t <= lim; ++t) {
            const double r = std::clamp((double) plan.reach[t - 1], 0.0, 1.0);
            if (r <= 1e-5) break;
            ec += r;
            const double rate = ec / std::max(est_ms(t), 0.5);
            if (rate >= best_rate) {
                best_rate = rate;
                best_T = t;
            }
        }
        return best_T;
    }
};

/// Merge Block-1 TreePlan16 (depths 0..7) and Block-2 TreePlan16 (rooted at Block-1 depth-7 leaf `leaf_u`)
/// into ONE Bayes-optimal 16-node Hybrid 2-Block TreePlan16 in strictly non-increasing reach order.
inline void r9700_merge_two_block_tree16(const strata::spec::TreePlan16& b1,
                                         const strata::spec::TreePlan16& b2,
                                         int leaf_u,
                                         strata::spec::TreePlan16& out) {
    if (leaf_u <= 0 || leaf_u >= b1.T || b1.reach[leaf_u] <= 0.0f || b2.T < 2) {
        out = b1;
        return;
    }
    struct Cand {
        int32_t tok;
        int src_par;   // index into combined pool (0..n_pool-1)
        int depth;
        float reach;
    };
    Cand pool[32];
    int n_pool = 0;
    for (int u = 0; u < b1.T && n_pool < 16; ++u) {
        pool[n_pool++] = {b1.tok[u], b1.parent[u], b1.depth[u], b1.reach[u]};
    }
    const int b2_base = n_pool;
    const float r_leaf = b1.reach[leaf_u];
    const int d_leaf = b1.depth[leaf_u];
    for (int v = 1; v < b2.T && n_pool < 32; ++v) {
        if (b2.reach[v] <= 1e-5f) continue;
        const int p_src = (b2.parent[v] == 0) ? leaf_u : (b2_base + b2.parent[v] - 1);
        if (p_src < 0 || p_src >= n_pool) continue;
        pool[n_pool++] = {b2.tok[v], p_src, d_leaf + b2.depth[v], r_leaf * b2.reach[v]};
    }
    // Best-first selection of top 16 reachable nodes (root first, always expanding highest-reach frontier)
    int map_out[32];
    for (int i = 0; i < 32; ++i) map_out[i] = -1;
    out = {};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < strata::spec::TreePlan16::kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        // Deduplicate identical sibling token under same parent
        bool dup = false;
        for (int u = 1; u < cnt; ++u) {
            if (out.parent[u] == pout && out.tok[u] == pool[best].tok) { dup = true; break; }
        }
        if (dup) { map_out[best] = -2; continue; }
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
}

/// Graft a v2 SuffixDrafter match `sbuf[0..k-1]` directly into a TreePlan16 using a best-first
/// reach-sorted top-16 merger so both DFlash2 and context-suffix continuations (up to 14 tokens)
/// are verified in the same pass in strictly non-increasing reach order (zero extra draft latency!).
inline void r9700_graft_suffix_tree16(strata::spec::TreePlan16& plan,
                                      const int32_t* sbuf, int k, int match_len,
                                      bool dominant = false) {
    if (sbuf == nullptr || k < 2 || plan.T < 1) return;
    const int max_graft = std::min(k, dominant ? 15 : ((match_len >= 6) ? 14 : ((match_len >= 4) ? 8 : 4)));
    struct Cand {
        int32_t tok;
        int src_par;
        float reach;
    };
    Cand pool[32];
    int n_pool = 0;
    for (int u = 0; u < plan.T && n_pool < 16; ++u) {
        pool[n_pool++] = {plan.tok[u], plan.parent[u], plan.reach[u]};
    }
    // Walk any already-present prefix of sbuf along the existing tree, boosting reach on agreed nodes
    int cur = 0;
    int si = 0;
    const float agree_floor = dominant ? 0.96f : ((match_len >= 6) ? 0.88f : ((match_len >= 4) ? 0.68f : 0.48f));
    const float step_decay  = dominant ? 0.94f : ((match_len >= 6) ? 0.91f : ((match_len >= 4) ? 0.82f : 0.68f));
    float cur_boost = agree_floor;
    while (si < max_graft) {
        int found = -1;
        for (int u = cur + 1; u < n_pool; ++u) {
            if (pool[u].src_par == cur && pool[u].tok == sbuf[si]) { found = u; break; }
        }
        if (found < 0) break;
        pool[found].reach = std::max(pool[found].reach, cur_boost);
        cur = found;
        cur_boost *= step_decay;
        ++si;
    }
    // Append remaining suffix tokens into candidate pool under `cur`
    float r_s = dominant
        ? std::max(0.15f, cur_boost)
        : (pool[cur].reach * ((si == 0) ? ((match_len >= 6) ? 0.62f : ((match_len >= 4) ? 0.42f : 0.28f)) : step_decay));
    while (si < max_graft && n_pool < 32 && r_s >= 0.08f) {
        const int idx = n_pool++;
        pool[idx] = {sbuf[si], cur, r_s};
        cur = idx;
        r_s *= step_decay;
        ++si;
    }
    // Best-first selection of top 16 reachable nodes (root first, strictly non-increasing reach order!)
    int map_out[32];
    for (int i = 0; i < 32; ++i) map_out[i] = -1;
    strata::spec::TreePlan16 out{};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < strata::spec::TreePlan16::kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0 || map_out[i] == -2) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        bool dup = false;
        for (int u = 1; u < cnt; ++u) {
            if (out.parent[u] == pout && out.tok[u] == pool[best].tok) { dup = true; break; }
        }
        if (dup) { map_out[best] = -2; continue; }
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
    plan = out;
}

}  // namespace strata::core
