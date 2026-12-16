// include/strata/kernels/echoroute.hpp - STRATA_ECHOROUTE (opt-in, changes the output): core-protected causal
// working-set and residency-aware routing for MoE verify windows.
//
// Addresses the quality collapse of unguarded flat residency biasing (#4402, STRATA_ROUTE_PRIOR) while keeping 100% of
// routed top-K experts (zero expert dropping, unlike STRATA_ROUTE_TAIL_SKIP).  Ranks [0, k_core) are always chosen from
// unbiased router logits; tail ranks [k_core, K) apply a sigma-scaled causal working-set echo + optional VRAM-residency
// bonus for selection only, while final weights remain the router's exact unbiased softmax probabilities renormalised
// over the K selected experts.  Per-layer echo state is bounded to at most w_cap active entries and rolls back exactly
// on speculative draft rejection via commit().
//
// Reference: EchoRoute (Core-Protected Causal Working-Set and Residency-Aware MoE Routing), Liangrui Li (2026).
#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {

struct EchoRouteConfig {
    bool  enabled   = false;
    float gamma     = 0.0f;    ///< causal working-set echo scale (multiplied by row logit std sigma)
    float g_res     = 0.0f;    ///< tail-only VRAM-residency bonus scale (multiplied by row logit std sigma)
    float alpha     = 0.70f;   ///< per-token exponential decay in (0, 1)
    int   k_core    = 2;       ///< number of top ranks [0, k_core) protected as strictly unbiased
    int   w_cap     = 24;      ///< maximum active non-zero entries in causal echo memory per layer (0 = unbounded)
    bool  res_gate  = false;   ///< if true, only VRAM-resident experts (res[e] >= 0) enter the echo memory
    bool  max_decay = true;    ///< if true, state[e] = max(alpha * state[e], 1.0); else additive EMA

    static EchoRouteConfig preset_res() {
        EchoRouteConfig c;
        c.enabled   = true;
        c.gamma     = 0.25f;
        c.g_res     = 0.70f;
        c.alpha     = 0.72f;
        c.k_core    = 2;
        c.w_cap     = 24;
        c.res_gate  = true;
        c.max_decay = true;
        return c;
    }

    static EchoRouteConfig preset_balanced() {
        EchoRouteConfig c;
        c.enabled   = true;
        c.gamma     = 0.35f;
        c.g_res     = 0.0f;
        c.alpha     = 0.70f;
        c.k_core    = 2;
        c.w_cap     = 24;
        c.res_gate  = false;
        c.max_decay = true;
        return c;
    }

    static EchoRouteConfig preset_fast() {
        EchoRouteConfig c;
        c.enabled   = true;
        c.gamma     = 0.60f;
        c.g_res     = 0.0f;
        c.alpha     = 0.75f;
        c.k_core    = 2;
        c.w_cap     = 24;
        c.res_gate  = false;
        c.max_decay = true;
        return c;
    }
};

/// Parses STRATA_ECHOROUTE text:
///   nullptr / "" / "0" / "off" -> disabled (default)
///   "res" | "v2_res"           -> core-protected residency + causal echo (partial-VRAM offload)
///   "balanced" | "v2_bal"      -> core-protected causal echo only (all-resident / general)
///   "fast"                     -> stronger causal echo (all-resident / general)
///   "GAMMA[:G_RES[:KCORE[:ALPHA[:WCAP]]]]" -> custom parameters (strictly validated; invalid text returns false).
inline bool echoroute_parse(const char* s, EchoRouteConfig& out) {
    out = EchoRouteConfig{};
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return true;
    if (std::strcmp(s, "res") == 0 || std::strcmp(s, "v2_res") == 0) {
        out = EchoRouteConfig::preset_res();
        return true;
    }
    if (std::strcmp(s, "balanced") == 0 || std::strcmp(s, "v2_bal") == 0) {
        out = EchoRouteConfig::preset_balanced();
        return true;
    }
    if (std::strcmp(s, "fast") == 0) {
        out = EchoRouteConfig::preset_fast();
        return true;
    }
    // Custom spec: GAMMA[:G_RES[:KCORE[:ALPHA[:WCAP]]]]
    EchoRouteConfig c = EchoRouteConfig::preset_balanced();
    const char* p = s;
    auto next_float = [&](float& dst) -> bool {
        char* end = nullptr;
        const float v = std::strtof(p, &end);
        if (end == p || !std::isfinite(v)) return false;
        if (*end != '\0' && *end != ':') return false;
        dst = v;
        p = (*end == ':') ? (end + 1) : end;
        return true;
    };
    auto next_int = [&](int& dst) -> bool {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) return false;
        if (*end != '\0' && *end != ':') return false;
        dst = (int) v;
        p = (*end == ':') ? (end + 1) : end;
        return true;
    };
    if (!next_float(c.gamma)) return false;
    if (*p != '\0') {
        if (!next_float(c.g_res)) return false;
        c.res_gate = c.g_res > 0.0f;
    }
    if (*p != '\0' && !next_int(c.k_core)) return false;
    if (*p != '\0' && !next_float(c.alpha)) return false;
    if (*p != '\0' && !next_int(c.w_cap)) return false;
    if (*p != '\0') return false;
    if (c.gamma < 0.0f || c.gamma > 8.0f || c.g_res < 0.0f || c.g_res > 8.0f) return false;
    if (c.gamma == 0.0f && c.g_res == 0.0f) return false;
    if (c.k_core < 0 || c.k_core > 16) return false;
    if (!(c.alpha > 0.0f && c.alpha < 1.0f)) return false;
    if (c.w_cap < 0 || c.w_cap > 512) return false;
    c.enabled = true;
    out = c;
    return true;
}

inline EchoRouteConfig echoroute_from_env() {
    EchoRouteConfig c;
    const char* env = std::getenv("STRATA_ECHOROUTE");
    if (!echoroute_parse(env, c)) return EchoRouteConfig{};
    return c;
}

/// Exact serial CPU reference for one layer over a causal window of `n_tok` tokens (supports any ne > 0, 0 < k <= 16).
/// Matches GPU echoroute_window() semantics:
///   - Degenerate rows (+Inf, < k finite usable logits, or non-finite/non-positive picked mass) leave ids/weights whole
///     and preserve state unchanged into hist[t].
///   - Ranks [0, min(k_core, k)) use strictly unbiased router logits; ranks [k_core, k) use biased scores.
///   - Weights are unbiased softmax probabilities renormalised over the k picked experts.
///   - Causal state updates with decay alpha, optional res_gate, max_decay, subnormal flush (< 1e-6f -> 0), and w_cap.
inline void echoroute_cpu_window(const float* logits, const int32_t* res_layer, float* state, float* hist,
                                 int32_t* ids, float* weights, int n_tok, int ne, int k,
                                 const EchoRouteConfig& cfg) {
    if (!cfg.enabled || n_tok <= 0 || ne <= 0 || k <= 0 || k > 16 || k > ne) return;
    const int k_core = cfg.k_core < 0 ? 0 : (cfg.k_core > k ? k : cfg.k_core);
    std::vector<float> p((size_t) ne, 0.0f);
    std::vector<float> s((size_t) ne, -FLT_MAX);
    std::vector<uint8_t> usable((size_t) ne, 0);
    std::vector<uint8_t> used((size_t) ne, 0);

    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * (size_t) ne;
        int32_t* id_row = ids + (size_t) t * (size_t) k;
        float* w_row = weights + (size_t) t * (size_t) k;
        float* hist_row = hist != nullptr ? (hist + (size_t) t * (size_t) ne) : nullptr;

        bool has_pos_inf = false;
        int n_fin = 0;
        float mx = -FLT_MAX;
        float sum_lg = 0.0f;
        for (int e = 0; e < ne; ++e) {
            const float v = lg[e];
            if (std::isinf(v) && v > 0.0f) has_pos_inf = true;
            const bool ok = std::isfinite(v) && v > -FLT_MAX;
            usable[(size_t) e] = ok ? 1u : 0u;
            used[(size_t) e] = 0u;
            if (ok) {
                if (v > mx) mx = v;
                sum_lg += v;
                ++n_fin;
            }
        }
        if (has_pos_inf || n_fin < k || !std::isfinite(mx)) {
            if (hist_row != nullptr) std::memcpy(hist_row, state, (size_t) ne * sizeof(float));
            continue;
        }

        const float mean = sum_lg / (float) n_fin;
        float var_sum = 0.0f;
        for (int e = 0; e < ne; ++e) {
            if (usable[(size_t) e]) {
                const float d = lg[e] - mean;
                var_sum += d * d;
                p[(size_t) e] = std::exp(lg[e] - mx);
            } else {
                p[(size_t) e] = 0.0f;
            }
        }
        float sigma = std::sqrt(var_sum > 0.0f ? (var_sum / (float) n_fin) : 0.0f);
        if (sigma < 0.05f) sigma = 0.05f;
        if (sigma > 10.0f) sigma = 10.0f;

        for (int e = 0; e < ne; ++e) {
            if (usable[(size_t) e]) {
                const float rb = (res_layer != nullptr && res_layer[e] >= 0) ? cfg.g_res : 0.0f;
                const float eb = cfg.gamma * state[e];
                s[(size_t) e] = lg[e] + sigma * (eb + rb);
            } else {
                s[(size_t) e] = -FLT_MAX;
            }
        }

        int32_t sel_id[16];
        float sel_p[16];
        int sel_n = 0;
        float sel_sum = 0.0f;

        // Phase A: core ranks [0, k_core) strictly unbiased.
        for (int r = 0; r < k_core; ++r) {
            int be = -1;
            float best = -FLT_MAX;
            for (int e = 0; e < ne; ++e) {
                if (usable[(size_t) e] && !used[(size_t) e] && lg[e] > best) {
                    best = lg[e];
                    be = e;
                }
            }
            if (be < 0) break;
            used[(size_t) be] = 1u;
            sel_id[sel_n] = be;
            sel_p[sel_n] = p[(size_t) be];
            sel_sum += sel_p[sel_n];
            ++sel_n;
        }

        // Phase B: tail ranks [k_core, k) with causal echo + residency bias.
        for (int r = k_core; r < k && sel_n == r; ++r) {
            int be = -1;
            float best = -FLT_MAX;
            for (int e = 0; e < ne; ++e) {
                if (usable[(size_t) e] && !used[(size_t) e] && s[(size_t) e] > best) {
                    best = s[(size_t) e];
                    be = e;
                }
            }
            if (be < 0) break;
            used[(size_t) be] = 1u;
            sel_id[sel_n] = be;
            sel_p[sel_n] = p[(size_t) be];
            sel_sum += sel_p[sel_n];
            ++sel_n;
        }

        if (sel_n != k || !std::isfinite(sel_sum) || !(sel_sum > 0.0f)) {
            if (hist_row != nullptr) std::memcpy(hist_row, state, (size_t) ne * sizeof(float));
            continue;
        }

        for (int r = 0; r < k; ++r) {
            id_row[r] = sel_id[r];
            w_row[r] = sel_p[r] / sel_sum;
        }

        // Strictly causal state update with bounded support |supp(state)| <= w_cap.
        int active = 0;
        for (int e = 0; e < ne; ++e) {
            float v = state[e] * cfg.alpha;
            if (v < 1e-6f) v = 0.0f;
            state[e] = v;
        }
        for (int r = 0; r < k; ++r) {
            const int e = sel_id[r];
            if (!cfg.res_gate || res_layer == nullptr || res_layer[e] >= 0) {
                state[e] = cfg.max_decay ? (state[e] > 1.0f ? state[e] : 1.0f) : (state[e] + 1.0f);
            }
        }
        for (int e = 0; e < ne; ++e)
            if (state[e] > 0.0f) ++active;
        if (cfg.w_cap > 0 && cfg.w_cap < ne) {
            while (active > cfg.w_cap) {
                int min_e = -1;
                float min_v = FLT_MAX;
                for (int e = 0; e < ne; ++e) {
                    const float v = state[e];
                    if (v > 0.0f && (v < min_v || (v == min_v && e > min_e))) {
                        min_v = v;
                        min_e = e;
                    }
                }
                if (min_e < 0) break;
                state[min_e] = 0.0f;
                --active;
            }
        }
        if (hist_row != nullptr) std::memcpy(hist_row, state, (size_t) ne * sizeof(float));
    }
}

/// CPU reference rollback: restores per-layer state to the exact post-token state after `n_keep` accepted rows.
inline void echoroute_cpu_commit(float* state, const float* hist, int n_layers, int ne, int max_t, int n_keep) {
    if (n_layers <= 0 || ne <= 0 || max_t <= 0 || n_keep <= 0) return;
    const int idx = n_keep - 1 < max_t ? (n_keep - 1) : (max_t - 1);
    for (int l = 0; l < n_layers; ++l) {
        std::memcpy(state + (size_t) l * (size_t) ne,
                    hist + ((size_t) l * (size_t) max_t + (size_t) idx) * (size_t) ne,
                    (size_t) ne * sizeof(float));
    }
}

/// GPU kernels (implemented in src/kernels/cuda/echoroute.cu for CUDA and HIP; stubbed on Metal).
void echoroute_window(const float* logits, const int32_t* res_layer, float* state, float* hist,
                      int32_t* ids, float* weights, int n_tok, int ne, int k,
                      const EchoRouteConfig& cfg, void* stream);

void echoroute_reset(float* state, int n_layers, int ne, void* stream);

void echoroute_commit_layers(float* state, const float* hist, int n_layers, int ne, int max_t,
                             const int32_t* commit_dev, void* stream);

}  // namespace strata::kernels
