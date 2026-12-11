// include/strata/kernels/coprune.hpp - STRATA_COPRUNE (opt-in, default off, changes routing):
// core-anchored window-coherent MoE expert pruning for multi-token speculative verification windows (T > 1).
//
// Retains every token's top k_min core experts unconditionally, retains any expert selected in any window token's
// core across the whole window at zero extra weight bandwidth ("core-anchored free reuse"), and retains remaining
// non-core experts iff their aggregate normalized routing mass across the window satisfies U(e) >= w_min.
// Pruned entries are marked id = -1, w = 0.0f and each pruned token's surviving weights are renormalized back to
// their pre-pruning L1 sum (unpruned tokens remain bit-identical).
//
// Reference: LuckySpec (CoPrune), Liangrui Li (2026), https://doi.org/10.5281/zenodo.25074813
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels {

struct CoPruneConfig {
    bool  enabled = false;
    int   k_min   = 4;       ///< core experts unconditionally kept per token (ranks 0..k_min-1)
    float w_min   = 0.16f;   ///< minimum aggregate normalized window mass U(e) to retain a non-core expert
    int   protect = 2;       ///< first and last `protect` layers are left unpruned

    static CoPruneConfig preset_safe()     { return {true, 4, 0.16f, 2}; }
    static CoPruneConfig preset_balanced() { return {true, 3, 0.19f, 1}; }
    static CoPruneConfig preset_turbo()    { return {true, 2, 0.22f, 1}; }
};

struct CoPruneStats {
    int64_t entries       = 0;
    int64_t dropped       = 0;
    int64_t raw_distinct  = 0;
    int64_t kept_distinct = 0;
};

/// Parses STRATA_COPRUNE text:
///   nullptr / "" / "0" / "off" -> disabled (default)
///   "1" / "safe"               -> 4:0.16:2
///   "balanced" / "bal"         -> 3:0.19:1
///   "turbo"                    -> 2:0.22:1
///   "K:W[:P]"                  -> custom (K in 1..15, W in (0, 1], P in 0..16; strictly validated)
inline bool coprune_parse(const char* s, CoPruneConfig& out) {
    out = CoPruneConfig{};
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return true;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "safe") == 0) { out = CoPruneConfig::preset_safe(); return true; }
    if (std::strcmp(s, "balanced") == 0 || std::strcmp(s, "bal") == 0) { out = CoPruneConfig::preset_balanced(); return true; }
    if (std::strcmp(s, "turbo") == 0) { out = CoPruneConfig::preset_turbo(); return true; }

    char* e1 = nullptr;
    const long km = std::strtol(s, &e1, 10);
    if (e1 == s || *e1 != ':' || km < 1 || km > 15) return false;
    char* e2 = nullptr;
    const float wm = std::strtof(e1 + 1, &e2);
    if (e2 == e1 + 1 || !std::isfinite(wm) || !(wm > 0.0f && wm <= 1.0f)) return false;
    long prot = 2;
    if (*e2 == ':') {
        char* e3 = nullptr;
        prot = std::strtol(e2 + 1, &e3, 10);
        if (e3 == e2 + 1 || *e3 != '\0' || prot < 0 || prot > 16) return false;
    } else if (*e2 != '\0') {
        return false;
    }
    out = {true, (int) km, wm, (int) prot};
    return true;
}

inline CoPruneConfig coprune_from_env() {
    CoPruneConfig c;
    if (!coprune_parse(std::getenv("STRATA_COPRUNE"), c)) return CoPruneConfig{};
    return c;
}

/// Exact CPU reference for one layer over a speculative verify window of `n_tok` tokens (`k` experts per token).
/// Matches GPU `coprune_window()` bit-for-bit on FP32 inputs.
inline void coprune_cpu_window(int32_t* ids, float* weights, int n_tok, int k,
                               const CoPruneConfig& cfg, CoPruneStats* stats = nullptr) {
    if (!cfg.enabled || n_tok <= 1 || k <= 1 || k > 16 || cfg.k_min <= 0 || cfg.k_min >= k) return;
    const int n = n_tok * k;

    std::vector<float> orig_sum((size_t) n_tok, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) {
            const int i = t * k + r;
            if (ids[i] >= 0 && std::isfinite(weights[i]) && weights[i] > 0.0f) s += weights[i];
        }
        orig_sum[(size_t) t] = s;
    }

    auto is_core = [&](int32_t e) -> bool {
        if (e < 0) return false;
        for (int t = 0; t < n_tok; ++t) {
            for (int r = 0; r < cfg.k_min; ++r) {
                if (ids[t * k + r] == e) return true;
            }
        }
        return false;
    };

    std::vector<uint8_t> drop((size_t) n, 0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = cfg.k_min; r < k; ++r) {
            const int i = t * k + r;
            const int32_t e = ids[i];
            if (e < 0) continue;
            if (is_core(e)) continue;   // core-anchored free reuse
            float u = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (ids[j] == e) {
                    const float st = orig_sum[(size_t) (j / k)];
                    const float wj = weights[j];
                    if (st > 0.0f && std::isfinite(wj) && wj > 0.0f) u += wj / st;
                }
            }
            if (u < cfg.w_min) drop[(size_t) i] = 1;
        }
    }

    if (stats != nullptr) {
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0) continue;
            ++stats->entries;
            if (drop[(size_t) i]) ++stats->dropped;
            bool first_raw = true;
            for (int j = 0; j < i; ++j) {
                if (ids[j] == ids[i]) { first_raw = false; break; }
            }
            if (first_raw) ++stats->raw_distinct;
            if (!drop[(size_t) i]) {
                bool first_kept = true;
                for (int j = 0; j < i; ++j) {
                    if (!drop[(size_t) j] && ids[j] == ids[i]) { first_kept = false; break; }
                }
                if (first_kept) ++stats->kept_distinct;
            }
        }
    }

    for (int t = 0; t < n_tok; ++t) {
        bool any_drop = false;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const int i = t * k + r;
            if (drop[(size_t) i]) {
                any_drop = true;
                ids[i] = -1;
                weights[i] = 0.0f;
            } else if (ids[i] >= 0 && std::isfinite(weights[i]) && weights[i] > 0.0f) {
                kept_sum += weights[i];
            }
        }
        if (any_drop && kept_sum > 0.0f && orig_sum[(size_t) t] > 0.0f) {
            const float scale = orig_sum[(size_t) t] / kept_sum;
            for (int r = 0; r < k; ++r) {
                const int i = t * k + r;
                if (ids[i] >= 0) weights[i] *= scale;
            }
        }
    }
}

void coprune_window(int32_t* ids, float* weights, int n_tok, int k, const CoPruneConfig& cfg, void* stream);

void native_moe_combine_multi_skip_zero(const float* parts, const float* weights, const float* shared, float* output,
                                        int64_t n_embd, int64_t k, int n_tok, void* stream);

}  // namespace strata::kernels
