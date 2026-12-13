// include/strata/core/r9700_q4_draft.hpp - STRATA_R9700_Q4 drafter switches for main `strata` GGUF engine
// on Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >= 30 GiB discrete VRAM).
//
// OFF by default: when STRATA_R9700_Q4 is unset or 0, every caller runs the stock v0.2.30 path unchanged.
#pragma once

#include <cstdint>
#include <cstdio>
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

    void reset() {
        ms[0] = 14.0;
        ms[1] = 14.5;
        ms[2] = 15.0;
        for (int t = 3; t <= kMaxN; ++t) ms[t] = 15.0 + 1.95 * (double) (t - 2);
        for (int t = 0; t <= kMaxN; ++t) obs[t] = 0;
    }

    void observe(int T, double round_ms) {
        if (T < 1 || T > kMaxN || round_ms <= 0.1 || round_ms > 500.0) return;
        // Reject transient capture/OS spikes so a single outlier never poisons ms[T]
        if (obs[T] >= 1 && round_ms > 1.55 * ms[T]) return;
        if (obs[T] == 0 && T >= 2 && round_ms > ms[T - 1] + 8.0) return;
        const double alpha = (obs[T] < 4) ? 0.35 : 0.12;
        ms[T] = (obs[T] == 0) ? round_ms : ((1.0 - alpha) * ms[T] + alpha * round_ms);
        ++obs[T];
        // Enforce isotonic monotonicity across neighbors (ms[t] >= ms[t-1] + 0.15)
        for (int u = 2; u <= kMaxN; ++u) {
            if (obs[u] == 0) {
                const double slope = (u >= 3 && obs[u - 1] > 0 && obs[u - 2] > 0)
                    ? std::clamp(ms[u - 1] - ms[u - 2], 0.25, 3.0) : 1.85;
                ms[u] = ms[u - 1] + slope;
            } else if (ms[u] < ms[u - 1] + 0.15) {
                ms[u] = ms[u - 1] + 0.15;
            }
        }
    }

    double est_ms(int T) const {
        if (T < 1) return ms[1];
        if (T > kMaxN) return ms[kMaxN] + 1.85 * (double) (T - kMaxN);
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
    bool should_chain(const float* pp7, float min_surv = 0.28f) const {
        if (pp7 == nullptr) return false;
        double surv = 1.0;
        for (int i = 0; i < 7; ++i) surv *= std::clamp((double) pp7[i], 0.0, 1.0);
        return surv >= (double) min_surv;
    }
};

}  // namespace strata::core
