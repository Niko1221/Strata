// engine/src/inkling2/ink_sinkloop.h - Opt-in SinkLoop-inspired shallow-prefill Pass-2 reuse for Inkling-2-Mini.
//
// MIT License - Copyright (c) 2026 Strata contributors
//
// Experimental lossy prefill mode inspired by SinkLoop (Zhang et al., arXiv:2612.26528), adapted for Inkling-2-Mini's
// 3-pass looped core (Prelude 0..5, Core 6..17 x3 = visits 6..41, Coda 18..23 = visits 42..47).
//
// OFF by default: unset, "", "0", "off", "false", or "no" keeps scheduling, allocations, and kernels 100%
// unchanged (bit-exact to upstream main).
//
// When opted in via STRATA_INK_SINKLOOP=1 (or "align" / "copy" / key=value spec) on a supported single-slot
// text prefill >= min_prompt tokens (with no DSpark/DFlash-2 taps and no active snapshot/rollback):
//   1. Chunk 0 (positions [0 .. cal_len - 1], pinning sinks [0 .. sink_tokens - 1]) runs at full 48-visit depth
//      and fits per-head Pass-1 -> Pass-2 alignment parameters on [sink_tokens .. cal_len - 1] via Welford's
//      online moments (separate K and V relative drift vs drift_thr copy-compatibility boundary).
//   2. Background chunks in [cal_len .. prompt_len - suffix_tokens - 1] skip Pass 2 (visits 30..41), materializing
//      Pass-2 KV from Pass-1 KV (raw byte copy for copy-compatible heads on FP16 or all-identity K/V on shared-scale
//      FP8, or mode=copy; affine K + unit-RMS tangent-shift V for drifting heads) and copying Pass-1 ShortConv lags.
//   3. Trailing suffix tokens [prompt_len - suffix_tokens .. prompt_len - 1] and all decode tokens run full
//      48-visit depth conditioned on the approximate background KV, ShortConv, and Coda (visits 42..47) state.
//
// Known scope limits (documented honestly; see arXiv:2612.26528 for full paper):
//   - Pass-2 KV is materialized (no KV VRAM reduction; prefill latency acceleration only).
//   - Omits SinkLoop's lazy top-10% question-attended deepening.
//   - On skipped background chunks, Coda (visits 42..47, including Global visit 47) runs on Pass-1 hidden states
//     and AttnRes blocks, and Pass-2 ShortConv lags are copied from Pass 1.
//   - Approximate prefix/checkpoint state is tagged from backend-reported skipped tokens so exact/ineligible
//     requests never inherit it.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::ink {

constexpr int kSinkLoopHeadDim = 128;
constexpr uint32_t kSinkLoopFlagKIdentity  = 1u << 0;
constexpr uint32_t kSinkLoopFlagVIdentity  = 1u << 1;
constexpr uint32_t kSinkLoopFlagCalibrated = 1u << 2;

struct SinkLoopCfg {
    bool on = false;
    bool copy_only = false;    // mode=copy: raw Pass-1 -> Pass-2 KV copy ablation (skips affine shift)
    int min_prompt = 1024;     // minimum prompt length in tokens to activate
    int cal_tokens = 512;      // max Chunk-0 calibration tokens (must stay <= SWA window / 2)
    int suffix_tokens = 128;   // trailing full-depth suffix tokens before generation
    int sink_tokens = 4;       // initial positions [0..sink_tokens-1] excluded from moment fitting
    float drift_thr = 0.25f;   // per-head relative drift boundary below which raw copy is used
    bool stats = false;        // log calibration drift & skip counts to stderr
};

// Shared device/host POD parameter block for one (core_layer, kv_head) pair (1,040 bytes).
struct SinkLoopHeadParams {
    float alpha;
    float drift_k;
    float drift_v;
    uint32_t flags;            // kSinkLoopFlag*
    float b[kSinkLoopHeadDim]; // K shift: k2 = alpha * k1 + b (then L2-clip)
    float d[kSinkLoopHeadDim]; // V unit-RMS tangent shift: v2 = rmsnorm(v1 + d)
};

static_assert(sizeof(SinkLoopHeadParams) == (4 + 2 * kSinkLoopHeadDim) * sizeof(float),
              "SinkLoopHeadParams must remain tightly packed POD");

inline bool ink_sinkloop_parse(const std::string& spec, SinkLoopCfg& out, std::string& err) {
    SinkLoopCfg c;
    if (spec.empty() || spec == "0" || spec == "off" || spec == "false" || spec == "no") {
        out = c;
        return true;
    }
    if (spec == "1" || spec == "on" || spec == "true" || spec == "align") {
        c.on = true;
        c.copy_only = false;
        out = c;
        return true;
    }
    if (spec == "copy") {
        c.on = true;
        c.copy_only = true;
        out = c;
        return true;
    }
    c.on = true;
    bool disabled = false;
    int parsed_fields = 0;
    size_t i = 0;
    while (i <= spec.size()) {
        size_t j = spec.find(',', i);
        const bool last = (j == std::string::npos);
        if (last) j = spec.size();
        const std::string kv = spec.substr(i, j - i);
        if (kv.empty()) {
            err = "empty sinkloop field";
            return false;
        }
        ++parsed_fields;
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq);
        const std::string v = (eq == std::string::npos) ? "" : kv.substr(eq + 1);
        auto parse_int = [&](int& dst) -> bool {
            if (eq == std::string::npos || v.empty()) return false;
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(v.c_str(), &end, 10);
            if (errno == ERANGE || end == v.c_str() || *end != '\0' ||
                parsed < INT_MIN || parsed > INT_MAX) return false;
            dst = static_cast<int>(parsed);
            return true;
        };
        auto parse_float = [&](float& dst) -> bool {
            if (eq == std::string::npos || v.empty()) return false;
            errno = 0;
            char* end = nullptr;
            const float parsed = std::strtof(v.c_str(), &end);
            if (errno == ERANGE || end == v.c_str() || *end != '\0' || !std::isfinite(parsed)) return false;
            dst = parsed;
            return true;
        };
        if (k == "mode") {
            if (v == "align") { c.copy_only = false; disabled = false; }
            else if (v == "copy") { c.copy_only = true; disabled = false; }
            else if (v == "off" || v == "0" || v == "false") { disabled = true; }
            else { err = "unknown mode: " + v; return false; }
        } else if (k == "min_prompt") {
            if (!parse_int(c.min_prompt)) { err = "bad min_prompt: " + v; return false; }
        } else if (k == "cal") {
            if (!parse_int(c.cal_tokens)) { err = "bad cal: " + v; return false; }
        } else if (k == "suffix") {
            if (!parse_int(c.suffix_tokens)) { err = "bad suffix: " + v; return false; }
        } else if (k == "sinks") {
            if (!parse_int(c.sink_tokens)) { err = "bad sinks: " + v; return false; }
        } else if (k == "drift") {
            if (!parse_float(c.drift_thr)) { err = "bad drift: " + v; return false; }
        } else if (k == "stats") {
            int sv = 0;
            if (eq == std::string::npos) { c.stats = true; }
            else if (parse_int(sv)) { c.stats = (sv != 0); }
            else { err = "bad stats: " + v; return false; }
        } else if (k == "1" || k == "on" || k == "true" || k == "align") {
            if (eq != std::string::npos) { err = "unexpected value for " + k; return false; }
            c.copy_only = false;
            disabled = false;
        } else if (k == "copy") {
            if (eq != std::string::npos) { err = "unexpected value for " + k; return false; }
            c.copy_only = true;
            disabled = false;
        } else if (k == "0" || k == "off" || k == "false") {
            if (eq != std::string::npos) { err = "unexpected value for " + k; return false; }
            disabled = true;
        } else {
            err = "unknown sinkloop key: " + k;
            return false;
        }
        if (last) break;
        i = j + 1;
    }
    if (parsed_fields == 0) { err = "empty sinkloop spec"; return false; }
    if (c.min_prompt < 256 || c.min_prompt > 1048576) { err = "min_prompt must be 256..1048576"; return false; }
    if (c.cal_tokens < 64 || c.cal_tokens > 512) { err = "cal must be 64..512"; return false; }
    if (c.suffix_tokens < 64 || c.suffix_tokens > 65536) { err = "suffix must be 64..65536"; return false; }
    if (c.sink_tokens < 0 || c.sink_tokens > 32 || c.cal_tokens - c.sink_tokens < 16) {
        err = "sinks must be 0..32 with cal - sinks >= 16";
        return false;
    }
    if (!std::isfinite(c.drift_thr) || c.drift_thr < 0.0f || c.drift_thr > 10.0f) {
        err = "drift must be in [0.0, 10.0]";
        return false;
    }
    if (disabled) {
        out = SinkLoopCfg{};
        return true;
    }
    out = c;
    return true;
}

inline const SinkLoopCfg& ink_sinkloop_cfg() {
    static const SinkLoopCfg cfg = []() {
        SinkLoopCfg c;
        if (const char* e = std::getenv("STRATA_INK_SINKLOOP"); e && e[0]) {
            std::string err;
            SinkLoopCfg parsed;
            if (ink_sinkloop_parse(e, parsed, err)) {
                c = parsed;
                if (c.on) {
                    std::fprintf(stderr,
                                 "[InkSinkLoop] STRATA_INK_SINKLOOP is ON (experimental lossy shallow prefill; answers may differ): "
                                 "mode=%s min_prompt=%d cal=%d suffix=%d sinks=%d drift=%.2f stats=%d\n",
                                 c.copy_only ? "copy" : "align", c.min_prompt, c.cal_tokens, c.suffix_tokens,
                                 c.sink_tokens, c.drift_thr, c.stats ? 1 : 0);
                }
            } else {
                std::fprintf(stderr, "[InkSinkLoop] STRATA_INK_SINKLOOP ignored (%s): keeping exact default\n", err.c_str());
            }
        }
        return c;
    }();
    return cfg;
}

struct SinkLoopChunkPlan {
    int take = 0;
    int mode = 0; // 0 = full 48-visit depth, 1 = calibrate Chunk 0, 2 = skip Pass 2 background
};

// Effective calibration cap bounded by the backend's unsplit prefill chunk cap.
inline int ink_sinkloop_cal_cap(int eff_chunk, const SinkLoopCfg& cfg) noexcept {
    int cal_cap = cfg.cal_tokens;
    if (eff_chunk > 0 && eff_chunk < cal_cap) cal_cap = eff_chunk;
    return cal_cap;
}

// Shared prompt eligibility predicate used by both checkpoint/prefix reuse provenance and chunk planning.
// Guarantees a prompt is eligible for approximate reuse if and only if it would qualify for fresh
// SinkLoop approximation (>= min_prompt, valid calibration window, and >= 64 skippable background tokens).
inline bool ink_sinkloop_prompt_eligible(
    int prompt_len, int eff_chunk, const SinkLoopCfg& cfg) noexcept {
    constexpr int kMinChunk = 64;
    if (!cfg.on || prompt_len < cfg.min_prompt || prompt_len <= cfg.suffix_tokens) return false;
    const int bg_end = prompt_len - cfg.suffix_tokens;
    const int cal_cap = ink_sinkloop_cal_cap(eff_chunk, cfg);
    if (cal_cap < kMinChunk || (cal_cap - cfg.sink_tokens) < 16) return false;
    return (bg_end - cal_cap) >= kMinChunk;
}

// Pure scheduling helper shared by c64_prefill_first and standard prefill loops in ink_serve.h.
// Guarantees:
//   - Returns {take_in, 0} untouched whenever cfg.on is false or the prompt cannot yield >= 64 skipped tokens.
//   - Caps Chunk 0 to min(take_in, cal_tokens, eff_chunk) so calibration never silently splits across sub-chunks.
//   - Requires calibrated == true before emitting mode=2 on background chunks (prevents uncalibrated false skips).
//   - Clamps background chunks to bg_end = prompt_len - suffix_tokens so large chunk_sz still skips Pass 2.
inline SinkLoopChunkPlan ink_sinkloop_plan_chunk(
    int prefill_pos, int prompt_len, int take_in, int eff_chunk, bool calibrated, const SinkLoopCfg& cfg) noexcept {
    SinkLoopChunkPlan plan{take_in, 0};
    if (!ink_sinkloop_prompt_eligible(prompt_len, eff_chunk, cfg) || take_in < 64) return plan;
    constexpr int kMinChunk = 64;
    const int bg_end = prompt_len - cfg.suffix_tokens;
    const int cal_cap = ink_sinkloop_cal_cap(eff_chunk, cfg);

    if (prefill_pos == 0) {
        const int t0 = (take_in < cal_cap) ? take_in : cal_cap;
        if (t0 >= kMinChunk && (t0 - cfg.sink_tokens) >= 16 && (bg_end - t0) >= kMinChunk) {
            plan.take = t0;
            plan.mode = 1;
        }
        return plan;
    }

    if (calibrated && prefill_pos >= kMinChunk && prefill_pos < bg_end) {
        const int rem_bg = bg_end - prefill_pos;
        if (rem_bg >= kMinChunk) {
            const int t_bg = (take_in < rem_bg) ? take_in : rem_bg;
            if (t_bg >= kMinChunk) {
                plan.take = t_bg;
                plan.mode = 2;
            }
        }
    }
    return plan;
}

// Exact fresh-path eligibility check accounting for serve-loop chunking and checkpoint/pin boundaries.
// Returns true iff a fresh prefill of prompt_len with step cap chunk_sz, optional checkpoint split ckpt_cut,
// and optional shared-prefix split pin_cut would schedule at least one mode=2 Pass-2 skip chunk.
inline bool ink_sinkloop_prompt_eligible_fresh(
    int prompt_len, int chunk_sz, int eff_chunk, int ckpt_cut, int pin_cut, const SinkLoopCfg& cfg) noexcept {
    if (!ink_sinkloop_prompt_eligible(prompt_len, eff_chunk, cfg)) return false;
    const int step_cap = (chunk_sz > 0) ? chunk_sz : prompt_len;
    const int bg_end = prompt_len - cfg.suffix_tokens;
    int pos = 0;
    bool calibrated = false;
    while (pos < bg_end) {
        int take = prompt_len - pos;
        if (take > step_cap) take = step_cap;
        if (ckpt_cut > pos && pos + take > ckpt_cut) take = ckpt_cut - pos;
        if (pin_cut > pos && pos + take > pin_cut) take = pin_cut - pos;
        const auto sp = ink_sinkloop_plan_chunk(pos, prompt_len, take, eff_chunk, calibrated, cfg);
        if (sp.mode == 1) calibrated = true;
        if (sp.mode == 2) return true;
        if (sp.take <= 0) break;
        pos += sp.take;
    }
    return false;
}

// Compute the race-free token range [p_eff, p_eff + M_eff) to write when projecting KV into a ring or global cache.
// For SWA rings with M > swa_ring, earlier tokens would be immediately overwritten by later tokens in the same batch;
// clamping to the surviving tail prevents concurrent writes to the same (pos % swa_ring) slot.
inline void ink_sinkloop_swa_range(
    int p0, int M, bool is_swa, int swa_ring, int& p_eff, int& M_eff) noexcept {
    if (is_swa && swa_ring > 0 && M > swa_ring) {
        p_eff = p0 + (M - swa_ring);
        M_eff = swa_ring;
    } else {
        p_eff = p0;
        M_eff = M;
    }
}

// CPU reference Welford calibration for one (layer, kv_head) over n_cal contiguous token vectors [n_cal, 128].
// Matches k_sinkloop_calibrate_hip formulas identically for independent unit verification.
inline void ink_sinkloop_calibrate_ref(
    const float* k1_rows, const float* v1_rows,
    const float* k2_rows, const float* v2_rows,
    int n_cal, float drift_thr, bool copy_only, SinkLoopHeadParams& out) noexcept {
    std::memset(&out, 0, sizeof(out));
    out.alpha = 1.0f;
    out.flags = kSinkLoopFlagKIdentity | kSinkLoopFlagVIdentity | kSinkLoopFlagCalibrated;
    if (copy_only || n_cal < 16) return;

    double mk1[kSinkLoopHeadDim] = {}, mk2[kSinkLoopHeadDim] = {};
    double mv1[kSinkLoopHeadDim] = {}, mv2[kSinkLoopHeadDim] = {};
    double m2k1[kSinkLoopHeadDim] = {}, m2k2[kSinkLoopHeadDim] = {}, covk[kSinkLoopHeadDim] = {};
    double diff_k = 0.0, norm_k1 = 0.0;
    double diff_v = 0.0, norm_v1 = 0.0;

    for (int i = 0; i < n_cal; ++i) {
        const double inv_n = 1.0 / static_cast<double>(i + 1);
        const float* r_k1 = k1_rows + static_cast<size_t>(i) * kSinkLoopHeadDim;
        const float* r_v1 = v1_rows + static_cast<size_t>(i) * kSinkLoopHeadDim;
        const float* r_k2 = k2_rows + static_cast<size_t>(i) * kSinkLoopHeadDim;
        const float* r_v2 = v2_rows + static_cast<size_t>(i) * kSinkLoopHeadDim;
        for (int d = 0; d < kSinkLoopHeadDim; ++d) {
            const double x1 = r_k1[d], x2 = r_k2[d];
            const double y1 = r_v1[d], y2 = r_v2[d];
            const double dx1 = x1 - mk1[d];
            const double dx2 = x2 - mk2[d];
            mk1[d] += dx1 * inv_n;
            mk2[d] += dx2 * inv_n;
            m2k1[d] += dx1 * (x1 - mk1[d]);
            m2k2[d] += dx2 * (x2 - mk2[d]);
            covk[d] += dx1 * (x2 - mk2[d]);

            mv1[d] += (y1 - mv1[d]) * inv_n;
            mv2[d] += (y2 - mv2[d]) * inv_n;

            const double dk = x2 - x1;
            const double dv = y2 - y1;
            diff_k += dk * dk;
            norm_k1 += x1 * x1;
            diff_v += dv * dv;
            norm_v1 += y1 * y1;
        }
    }

    double tot_m2k1 = 0.0, tot_m2k2 = 0.0, tot_covk = 0.0;
    for (int d = 0; d < kSinkLoopHeadDim; ++d) {
        tot_m2k1 += m2k1[d];
        tot_m2k2 += m2k2[d];
        tot_covk += covk[d];
    }

    const float drift_k = static_cast<float>(std::sqrt(diff_k / (norm_k1 + 1e-8)));
    const float drift_v = static_cast<float>(std::sqrt(diff_v / (norm_v1 + 1e-8)));
    out.drift_k = std::isfinite(drift_k) ? drift_k : 0.0f;
    out.drift_v = std::isfinite(drift_v) ? drift_v : 0.0f;
    const float shrink = static_cast<float>(n_cal) / static_cast<float>(n_cal + 16);

    uint32_t flags = kSinkLoopFlagCalibrated;
    if (std::isfinite(drift_k) && drift_k > drift_thr) {
        float alpha = 1.0f;
        if (tot_covk > 0.0 && tot_m2k1 > 1e-8) {
            const float ra = static_cast<float>(std::sqrt(tot_m2k2 / (tot_m2k1 + 1e-8)));
            if (std::isfinite(ra)) alpha = std::min(1.35f, std::max(0.75f, ra));
        }
        out.alpha = alpha;
        for (int d = 0; d < kSinkLoopHeadDim; ++d) {
            const float bd = shrink * static_cast<float>(mk2[d] - static_cast<double>(alpha) * mk1[d]);
            out.b[d] = std::isfinite(bd) ? bd : 0.0f;
        }
    } else {
        flags |= kSinkLoopFlagKIdentity;
    }

    // Stored V in Inkling-2-Mini is post-RMSNorm (unit RMS sphere): keep beta=1 and apply a
    // spherical tangent mean shift followed by RMSNorm so scaling does not cancel out.
    if (std::isfinite(drift_v) && drift_v > drift_thr) {
        for (int d = 0; d < kSinkLoopHeadDim; ++d) {
            const float dd = shrink * static_cast<float>(mv2[d] - mv1[d]);
            out.d[d] = std::isfinite(dd) ? dd : 0.0f;
        }
    } else {
        flags |= kSinkLoopFlagVIdentity;
    }
    out.flags = flags;
}

// CPU reference alignment for one token head [128] enforcing Inkling-2-Mini's K L2-clip & V RMSNorm invariants.
inline void ink_sinkloop_align_ref(
    const float* k1, const float* v1, const SinkLoopHeadParams& hp,
    float qk_clip, float rms_eps, float* k2_out, float* v2_out) noexcept {
    if (hp.flags & kSinkLoopFlagKIdentity) {
        std::memcpy(k2_out, k1, sizeof(float) * kSinkLoopHeadDim);
    } else {
        double ssk = 0.0;
        for (int d = 0; d < kSinkLoopHeadDim; ++d) {
            const float v = hp.alpha * k1[d] + hp.b[d];
            k2_out[d] = v;
            ssk += static_cast<double>(v) * static_cast<double>(v);
        }
        const float k_mul = std::min(1.0f, qk_clip / (static_cast<float>(std::sqrt(ssk)) + 1e-6f));
        for (int d = 0; d < kSinkLoopHeadDim; ++d) k2_out[d] *= k_mul;
    }

    if (hp.flags & kSinkLoopFlagVIdentity) {
        std::memcpy(v2_out, v1, sizeof(float) * kSinkLoopHeadDim);
    } else {
        double ssv = 0.0;
        for (int d = 0; d < kSinkLoopHeadDim; ++d) {
            const float v = v1[d] + hp.d[d];
            v2_out[d] = v;
            ssv += static_cast<double>(v) * static_cast<double>(v);
        }
        const float v_mul = 1.0f / std::sqrt(static_cast<float>(ssv) * (1.0f / static_cast<float>(kSinkLoopHeadDim)) + rms_eps);
        for (int d = 0; d < kSinkLoopHeadDim; ++d) v2_out[d] *= v_mul;
    }
}

}  // namespace strata::ink
