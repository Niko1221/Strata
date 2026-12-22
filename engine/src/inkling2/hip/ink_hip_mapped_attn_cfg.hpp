// engine/src/inkling2/hip/ink_hip_mapped_attn_cfg.hpp
// Pure-C++ configuration parser and scheduling helpers for opt-in HIP MappedAttention
// (Ye et al., arXiv:2612.30315, Sec. 3.3). Header-only, zero GPU headers so CPU tests run it directly.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::inkling2::hip::mapped_attn {

// Paper Sec. 3.3 / Table 1 constants (arXiv:2612.30315)
static constexpr int   kHeadDim          = 128;
static constexpr int   kBlockToks        = 4;
static constexpr int   kMaxBlksPerPage   = 4;     // 4 x 4 = 16 tokens per virtual page
static constexpr int   kWOpen            = 64;    // bounded active open virtual pages per segment
static constexpr int   kSegBlks          = 2048;  // 8,192 tokens per independent GPU admission segment
static constexpr int   kMaxPagesPerSeg   = 768;   // > 1.4x typical (~530 pages / 8K seg); force-merge cap prevents overflow
static constexpr int   kEvictCapBudget   = kMaxPagesPerSeg * kMaxBlksPerPage - kSegBlks; // 1,024 lost-block slack
static constexpr int   kMaxTopPages      = 256;   // up to 4,096 remote tokens
static constexpr int   kAdmitGranToks    = 64;    // initial remote boundary granularity (multiple of 4)
static constexpr int   kReAdmitStrideTok = 512;   // hysteresis before re-admitting trailing segment during generation
static constexpr float kGamma            = 0.15f; // continuity bonus
static constexpr float kAlpha            = 0.50f; // span penalty weight
static constexpr float kTau              = 0.318f;// open-set merge threshold
static constexpr float kTauLow           = 0.173f;// full-set merge threshold
static constexpr float kN0               = 4.0f;  // causal running-mean prior count
static constexpr float kInvLnTheta       = 0.06204206884f; // 1 / ln(1e7)

struct Config {
    bool enabled          = false;
    bool contiguous_pages = false;  // ablation mode: contiguous 16-tok pages instead of semantic clustering
    int  n_sink           = 64;     // always-attended prefix sink tokens (multiple of 4)
    int  n_local          = 1024;   // always-attended local suffix tokens (>= rel_extent=1024)
    int  top_pages        = 64;     // selected remote virtual pages (64 * 16 = 1,024 remote tokens)
    int  min_ctx          = 4096;   // activate sparse global decode when cur_pos >= min_ctx
};

inline bool parse_config(const char* raw, Config& out, std::string* warn_out = nullptr) {
    out = Config{};
    if (warn_out) warn_out->clear();
    if (!raw || !*raw) return false;

    std::string s(raw);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty()) return false;

    std::string low = s;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (low == "0" || low == "off" || low == "false" || low == "no") return false;

    Config cfg{};
    cfg.enabled = true;
    if (low != "1" && low != "on" && low != "true" && low != "yes") {
        // Parse comma-separated k=v tokens: top=N, local=N, sink=N, min=N, mode=semantic|contiguous
        size_t pos = 0;
        int n_tokens = 0;
        while (pos <= low.size()) {
            size_t comma = low.find(',', pos);
            std::string tok = (comma == std::string::npos) ? low.substr(pos) : low.substr(pos, comma - pos);
            while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
            while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
            if (tok.empty()) {
                if (warn_out) *warn_out = "empty token in STRATA_INK_MAPPED_ATTN";
                return false;
            }
            ++n_tokens;
            size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                if (tok == "contiguous" || tok == "contig") {
                    cfg.contiguous_pages = true;
                } else if (tok == "semantic" || tok == "mapped") {
                    cfg.contiguous_pages = false;
                } else {
                    if (warn_out) *warn_out = "unknown STRATA_INK_MAPPED_ATTN token: " + tok;
                    return false;
                }
            } else {
                std::string k = tok.substr(0, eq);
                std::string v = tok.substr(eq + 1);
                while (!k.empty() && std::isspace(static_cast<unsigned char>(k.back()))) k.pop_back();
                while (!v.empty() && std::isspace(static_cast<unsigned char>(v.front()))) v.erase(v.begin());
                if (k.empty() || v.empty()) {
                    if (warn_out) *warn_out = "malformed key=value in STRATA_INK_MAPPED_ATTN: " + tok;
                    return false;
                }
                if (k == "mode") {
                    if (v == "contiguous" || v == "contig") cfg.contiguous_pages = true;
                    else if (v == "semantic" || v == "mapped") cfg.contiguous_pages = false;
                    else {
                        if (warn_out) *warn_out = "unknown STRATA_INK_MAPPED_ATTN mode: " + v;
                        return false;
                    }
                } else {
                    if (!std::isdigit(static_cast<unsigned char>(v.front()))) {
                        if (warn_out) *warn_out = "invalid numeric value in STRATA_INK_MAPPED_ATTN: " + tok;
                        return false;
                    }
                    errno = 0;
                    char* endp = nullptr;
                    long long val = std::strtoll(v.c_str(), &endp, 10);
                    if (errno == ERANGE || !endp || *endp != '\0' || val < 0 || val > 1048576) {
                        if (warn_out) *warn_out = "invalid numeric value in STRATA_INK_MAPPED_ATTN: " + tok;
                        return false;
                    }
                    if (k == "top" || k == "top_pages" || k == "pages") cfg.top_pages = static_cast<int>(val);
                    else if (k == "local" || k == "n_local") cfg.n_local = static_cast<int>(val);
                    else if (k == "sink" || k == "n_sink") cfg.n_sink = static_cast<int>(val);
                    else if (k == "min" || k == "min_ctx") cfg.min_ctx = static_cast<int>(val);
                    else {
                        if (warn_out) *warn_out = "unknown STRATA_INK_MAPPED_ATTN key: " + k;
                        return false;
                    }
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (n_tokens == 0) return false;
    }

    // Clamp / validate invariants (rel_extent = 1024 requires n_local >= 1024 so remote tokens always have rel_bias == 0)
    if (cfg.n_sink < 0 || cfg.n_sink > 256 || (cfg.n_sink & 3) != 0) {
        if (warn_out) *warn_out = "STRATA_INK_MAPPED_ATTN sink must be a multiple of 4 in [0, 256]";
        return false;
    }
    if (cfg.n_local < 1024 || cfg.n_local > 4096 || (cfg.n_local & 3) != 0) {
        if (warn_out) *warn_out = "STRATA_INK_MAPPED_ATTN local must be a multiple of 4 in [1024, 4096]";
        return false;
    }
    if (cfg.top_pages < 16 || cfg.top_pages > kMaxTopPages) {
        if (warn_out) *warn_out = "STRATA_INK_MAPPED_ATTN top must be in [16, 256]";
        return false;
    }
    const int min_safe = cfg.n_sink + cfg.n_local + cfg.top_pages * (kBlockToks * kMaxBlksPerPage);
    if (cfg.min_ctx < min_safe) cfg.min_ctx = min_safe;
    out = cfg;
    return true;
}

// Compute the next admitted remote boundary token for a slot at decode position `qp`.
// Uses tight 64-tok granularity on initial admission (minimal local window), then 512-tok hysteresis
// during token-by-token generation to avoid re-admitting the trailing segment on short replies.
inline int compute_target_rem_tok(int prev_rem_tok, int qp, const Config& cfg) noexcept {
    if (qp < cfg.min_ctx) return 0;
    const int raw = qp + 1 - cfg.n_local;
    if (raw <= cfg.n_sink) return 0;
    const int aligned = (raw / kAdmitGranToks) * kAdmitGranToks;
    if (aligned <= cfg.n_sink) return 0;
    if (prev_rem_tok > cfg.n_sink && prev_rem_tok <= aligned) {
        if ((qp + 1 - prev_rem_tok) < (cfg.n_local + kReAdmitStrideTok)) {
            return prev_rem_tok;
        }
    }
    return aligned;
}

// Compute segment capacity with multi-slot-aware rounding so P>=4 does not over-allocate VRAM.
inline int compute_seg_cap(int need_segs, int max_slots) noexcept {
    if (need_segs <= 0) return 0;
    const int step = (max_slots <= 1) ? 4 : ((max_slots <= 4) ? 2 : 1);
    return ((need_segs + step - 1) / step) * step;
}

inline int compute_ksplits(int B) noexcept {
    if (B <= 1) return 8;
    if (B <= 4) return 4;
    return 2;
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

inline bool pigeonhole_evict_blocked(int n_open, int lost_cap) noexcept {
    return (n_open >= kWOpen) && (lost_cap + (kMaxBlksPerPage - 1) > kEvictCapBudget);
}

}  // namespace strata::inkling2::hip::mapped_attn
