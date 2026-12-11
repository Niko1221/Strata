// include/strata/core/drift_guard.hpp - STRATA_DRIFT_GUARD (opt-in, default off, greedy speculative verifier):
// five-gate bounded-deficit speculative verifier with bidirectional Red-Zone & tool-call shielding.
//
// Pure host C++17 (zero new GPU kernels; lazy D2H logit readback only on eligible non-Red-Zone mismatches).
// Exact matches, Red-Zone blocks, and Gate-4 consecutive-cap blocks execute 0 GPU probes.
//
// Reference: LuckySpec (DriftGuard), Liangrui Li (2026), https://doi.org/10.5281/zenodo.25074813
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

struct DriftGuardConfig {
    bool  enabled    = false;
    float d_max      = 3.0f;    ///< hard upper bound on leaky-integrator KL deficit L_t
    float gamma      = 0.82f;   ///< per-token exponential decay in (0, 1)
    float alpha      = 0.35f;   ///< relative probability floor: p_d >= alpha * p_y
    float min_p      = 0.10f;   ///< absolute probability floor: p_d >= min_p
    float sharp      = 0.95f;   ///< target sharpness guard: reject if p_y >= sharp
    int   max_rank   = 3;       ///< maximum allowed support rank(d) (1-based)
    int   max_consec = 2;       ///< maximum consecutive relaxed tokens before forcing an exact anchor

    static DriftGuardConfig preset_d30() {
        return {true, 3.0f, 0.82f, 0.35f, 0.10f, 0.95f, 3, 2};
    }
    static DriftGuardConfig preset_d55() {
        return {true, 5.5f, 0.85f, 0.22f, 0.06f, 0.98f, 4, 3};
    }

    /// Parses STRATA_DRIFT_GUARD: nullptr/""/"0"/"off" -> disabled; "1"/"default"/"d30" -> d30;
    /// "d55" -> d55; or numeric D_max in (0, 16].
    static bool parse_spec(const char* s, DriftGuardConfig& out) {
        out = DriftGuardConfig{};
        if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0) return true;
        if (std::strcmp(s, "1") == 0 || std::strcmp(s, "default") == 0 || std::strcmp(s, "d30") == 0) {
            out = preset_d30();
            return true;
        }
        if (std::strcmp(s, "d55") == 0) {
            out = preset_d55();
            return true;
        }
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || *end != '\0' || !std::isfinite(v) || !(v > 0.0f && v <= 16.0f)) return false;
        out = preset_d30();
        out.d_max = v;
        return true;
    }

    static DriftGuardConfig from_env() {
        DriftGuardConfig c;
        if (!parse_spec(std::getenv("STRATA_DRIFT_GUARD"), c)) return DriftGuardConfig{};
        return c;
    }
};

namespace detail {

inline bool dg_is_ascii_op(unsigned char b) {
    switch (b) {
        case '+': case '-': case '*': case '/': case '=': case '<': case '>': case '!':
        case '%': case '^': case '&': case '|': case '~': case '(': case ')': case '[':
        case ']': case '{': case '}': case ':': case '\\': case '\'': case '"': case '`':
        case '#': case '$': case '@':
            return true;
        default:
            return false;
    }
}

inline bool dg_is_red_keyword(std::string_view low) {
    static constexpr std::string_view kKeywords[] = {
        "not", "no", "never", "none", "false", "true", "null", "nil", "nan", "inf",
        "neither", "nor", "without", "except", "unless", "if", "elif", "else", "for",
        "while", "return", "def", "class", "break", "continue", "pass", "yield", "raise",
        "assert",
    };
    for (std::string_view kw : kKeywords)
        if (low == kw) return true;
    return false;
}

inline bool dg_contains_red_cjk(std::string_view s) {
    static constexpr std::string_view kCjk[] = {
        "\xef\xbc\x90", "\xef\xbc\x91", "\xef\xbc\x92", "\xef\xbc\x93", "\xef\xbc\x94",
        "\xef\xbc\x95", "\xef\xbc\x96", "\xef\xbc\x97", "\xef\xbc\x98", "\xef\xbc\x99",
        "\xe4\xb8\x8d", "\xe6\xb2\xa1", "\xe9\x9d\x9e", "\xe6\x97\xa0", "\xe5\x90\xa6",
        "\xe6\x9c\xaa", "\xe5\x88\xab", "\xe5\x8b\xbf",
        "\xe9\x9b\xb6", "\xe4\xb8\x80", "\xe4\xba\x8c", "\xe4\xb8\x89", "\xe5\x9b\x9b",
        "\xe4\xba\x94", "\xe5\x85\xad", "\xe4\xb8\x83", "\xe5\x85\xab", "\xe4\xb9\x9d",
        "\xe5\x8d\x81", "\xe7\x99\xbe", "\xe5\x8d\x83", "\xe4\xb8\x87", "\xe4\xba\xbf",
    };
    for (std::string_view ch : kCjk)
        if (s.find(ch) != std::string_view::npos) return true;
    return false;
}

/// Decodes GPT-2 byte-level BPE printable Unicode back to raw UTF-8 bytes (standard GGUF `gpt2` tokenizer storage).
inline std::string decode_gpt2_bpe_token(std::string_view tok) {
    static const int16_t* u2b = []() -> const int16_t* {
        static int16_t lut[512];
        for (int i = 0; i < 512; ++i) lut[i] = -1;
        bool direct[256] = {};
        for (int b = 0x21; b <= 0x7E; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) lut[b] = (int16_t) b;
            else lut[256 + n++] = (int16_t) b;
        }
        return lut;
    }();

    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const unsigned char c0 = (unsigned char) tok[i];
        uint32_t cp = c0;
        size_t step = 1;
        if (c0 < 0x80u) {
            cp = c0;
            step = 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((unsigned char)tok[i + 1] & 0x3Fu);
            step = 2;
        } else {
            out.push_back((char) c0);
            ++i;
            continue;
        }
        if (cp < 512u && u2b[cp] >= 0) {
            out.push_back((char)(unsigned char) u2b[cp]);
        } else {
            out.append(tok.data() + i, step);
        }
        i += step;
    }
    return out;
}

inline bool gguf_skip_value(std::ifstream& f, uint32_t type) {
    auto skip_bytes = [&](uint64_t n) -> bool {
        f.seekg((std::streamoff) n, std::ios::cur);
        return (bool) f;
    };
    switch (type) {
        case 0: case 1: case 7: return skip_bytes(1);
        case 2: case 3:         return skip_bytes(2);
        case 4: case 5: case 6: return skip_bytes(4);
        case 10: case 11: case 12: return skip_bytes(8);
        case 8: {
            uint64_t len = 0;
            if (!f.read((char*) &len, 8) || len > (1ull << 26)) return false;
            return skip_bytes(len);
        }
        case 9: {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!f.read((char*) &elem, 4) || !f.read((char*) &cnt, 8) || cnt > (1ull << 24)) return false;
            if (elem <= 7 || (elem >= 10 && elem <= 12)) {
                const uint64_t esz = (elem == 0 || elem == 1 || elem == 7) ? 1
                                   : (elem == 2 || elem == 3) ? 2
                                   : (elem == 4 || elem == 5 || elem == 6) ? 4 : 8;
                return skip_bytes(cnt * esz);
            }
            for (uint64_t i = 0; i < cnt; ++i)
                if (!gguf_skip_value(f, elem)) return false;
            return true;
        }
        default: return false;
    }
}

/// Streams full `tokenizer.ggml.tokens` (decoded from GPT-2 BPE when `tokenizer.ggml.model == "gpt2"`) and
/// optional `tokenizer.ggml.token_type` directly from a GGUF header without loading tensors.
inline bool load_gguf_vocab_tokens(const std::string& path, std::vector<std::string>& out_bytes,
                                   std::vector<int32_t>& out_types) {
    out_bytes.clear();
    out_types.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
    if (!f.read((char*) &ver, 4) || ver < 2 || ver > 3) return false;
    if (!f.read((char*) &n_tensors, 8) || !f.read((char*) &n_kv, 8) || n_kv > 1000000ull) return false;

    bool is_gpt2 = true;   // Qwen / Llama-3 GGUFs use gpt2 byte-level BPE
    std::vector<std::string> raw_tokens;
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint64_t klen = 0;
        if (!f.read((char*) &klen, 8) || klen > 65536ull) return false;
        std::string key((size_t) klen, '\0');
        if (!f.read(key.data(), (std::streamsize) klen)) return false;
        uint32_t vtype = 0;
        if (!f.read((char*) &vtype, 4)) return false;

        if (key == "tokenizer.ggml.model" && vtype == 8) {
            uint64_t slen = 0;
            if (!f.read((char*) &slen, 8) || slen > 256ull) return false;
            std::string model((size_t) slen, '\0');
            if (!f.read(model.data(), (std::streamsize) slen)) return false;
            is_gpt2 = (model == "gpt2");
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!f.read((char*) &elem, 4) || !f.read((char*) &cnt, 8) || elem != 8 || cnt > (1ull << 22)) return false;
            raw_tokens.resize((size_t) cnt);
            for (uint64_t t = 0; t < cnt; ++t) {
                uint64_t slen = 0;
                if (!f.read((char*) &slen, 8) || slen > 65536ull) return false;
                raw_tokens[(size_t) t].resize((size_t) slen);
                if (slen > 0 && !f.read(raw_tokens[(size_t) t].data(), (std::streamsize) slen)) return false;
            }
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!f.read((char*) &elem, 4) || !f.read((char*) &cnt, 8) || elem != 5 || cnt > (1ull << 22)) return false;
            out_types.resize((size_t) cnt);
            if (cnt > 0 && !f.read((char*) out_types.data(), (std::streamsize)(cnt * 4))) return false;
        } else {
            if (!gguf_skip_value(f, vtype)) return false;
        }
        if (!raw_tokens.empty() && !out_types.empty()) break;
    }
    if (raw_tokens.empty()) return false;
    out_bytes.resize(raw_tokens.size());
    for (size_t i = 0; i < raw_tokens.size(); ++i) {
        const bool is_special = (i < out_types.size() && (out_types[i] == 3 || out_types[i] == 4));
        out_bytes[i] = (is_gpt2 && !is_special) ? decode_gpt2_bpe_token(raw_tokens[i]) : raw_tokens[i];
    }
    return true;
}

}  // namespace detail

inline bool is_red_zone_token(std::string_view token_bytes) {
    if (token_bytes.empty()) return true;
    size_t lead_sp = 0;
    while (lead_sp < token_bytes.size() && token_bytes[lead_sp] == ' ') ++lead_sp;
    if (lead_sp >= 2) return true;

    for (unsigned char b : token_bytes) {
        if (b < 0x20u || b == 0x7Fu) return true;
        if (b >= '0' && b <= '9') return true;
        if (detail::dg_is_ascii_op(b)) return true;
    }

    std::string_view core = (!token_bytes.empty() && token_bytes.front() == ' ') ? token_bytes.substr(1) : token_bytes;
    if (!core.empty() && core.size() <= 12) {
        bool all_alpha = true;
        char low_buf[16];
        for (size_t i = 0; i < core.size(); ++i) {
            const unsigned char c = (unsigned char) core[i];
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
                all_alpha = false;
                break;
            }
            low_buf[i] = (char) std::tolower(c);
        }
        if (all_alpha && detail::dg_is_red_keyword(std::string_view(low_buf, core.size()))) return true;
    }

    return detail::dg_contains_red_cjk(token_bytes);
}

class DriftGuardVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& token_types,
               const std::vector<int64_t>& eos_ids,
               std::string_view tool_open = "<tool_call>", std::string_view tool_close = "</tool_call>") {
        const size_t n = token_bytes.size();
        red_.assign(n, 0);
        red_count_ = 0;
        tool_open_id_ = -1;
        tool_close_id_ = -1;
        for (size_t i = 0; i < n; ++i) {
            const std::string& b = token_bytes[i];
            if (!tool_open.empty() && tool_open_id_ < 0 && b == tool_open) tool_open_id_ = (int32_t) i;
            if (!tool_close.empty() && tool_close_id_ < 0 && b == tool_close) tool_close_id_ = (int32_t) i;
            const bool is_special = (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
            if (is_special || is_red_zone_token(b)) {
                red_[i] = 1;
                ++red_count_;
            }
        }
        for (int64_t e : eos_ids) {
            if (e >= 0 && (size_t) e < n && red_[(size_t) e] == 0) {
                red_[(size_t) e] = 1;
                ++red_count_;
            }
        }
        if (tool_open_id_ >= 0 && red_[(size_t) tool_open_id_] == 0) { red_[(size_t) tool_open_id_] = 1; ++red_count_; }
        if (tool_close_id_ >= 0 && red_[(size_t) tool_close_id_] == 0) { red_[(size_t) tool_close_id_] = 1; ++red_count_; }
    }

    bool load_from_gguf(const std::string& path, const std::vector<int64_t>& eos_ids) {
        std::vector<std::string> bytes;
        std::vector<int32_t> types;
        if (!detail::load_gguf_vocab_tokens(path, bytes, types)) return false;
        build(bytes, types, eos_ids);
        return !red_.empty();
    }

    bool empty() const { return red_.empty(); }
    size_t size() const { return red_.size(); }
    size_t red_count() const { return red_count_; }
    bool is_red(int32_t id) const {
        if (id < 0 || (size_t) id >= red_.size()) return true;
        return red_[(size_t) id] != 0;
    }
    int32_t tool_open_id() const { return tool_open_id_; }
    int32_t tool_close_id() const { return tool_close_id_; }

private:
    std::vector<uint8_t> red_;
    size_t red_count_ = 0;
    int32_t tool_open_id_ = -1;
    int32_t tool_close_id_ = -1;
};

struct DriftRowProbe {
    int32_t top0_id = -1;
    float   p_y     = 0.0f;
    float   p_d     = 0.0f;
    float   deficit = 0.0f;
    int     rank_d  = 0;
};

/// Computes exact softmax probabilities, rank(d), and KL deficit log(p_y) - log(p_d) from a raw logit row.
inline bool drift_probe_from_logits(const float* logits, int64_t n_vocab, int32_t y, int32_t d, DriftRowProbe& out) {
    if (logits == nullptr || n_vocab <= 0 || y < 0 || y >= n_vocab || d < 0 || d >= n_vocab) return false;
    float mx = -INFINITY;
    int32_t argm = 0;
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > mx) { mx = lv; argm = (int32_t) v; }
    }
    if (!std::isfinite(mx)) return false;
    const float ly = logits[y];
    const float ld = logits[d];
    if (!std::isfinite(ly) || !std::isfinite(ld)) return false;

    double se = 0.0;
    int rank = 1;
    for (int64_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        se += std::exp((double) lv - (double) mx);
        if (lv > ld || (lv == ld && v < (int64_t) d)) ++rank;
    }
    const double lse = (double) mx + std::log(se);
    const double lp_y = (double) ly - lse;
    const double lp_d = (double) ld - lse;
    out.top0_id = argm;
    out.p_y = (float) std::exp(lp_y);
    out.p_d = (float) std::exp(lp_d);
    out.deficit = (float) std::max(0.0, lp_y - lp_d);
    out.rank_d = rank;
    return true;
}

/// Per-request stateful five-gate bounded-deficit verifier.
struct DriftGuard {
    DriftGuardConfig cfg{};
    bool     on               = false;
    bool     in_tool_call     = false;
    float    ledger           = 0.0f;
    float    max_ledger       = 0.0f;
    int      consec           = 0;
    uint64_t strict_accepted  = 0;
    uint64_t relaxed_accepted = 0;
    uint64_t probes           = 0;
    uint64_t blk_redzone      = 0;
    uint64_t blk_sharp        = 0;
    uint64_t blk_prob         = 0;
    uint64_t blk_consec       = 0;
    uint64_t blk_ledger       = 0;

    void begin(const DriftGuardConfig& c, const DriftGuardVocab* vocab, bool eligible) {
        cfg = c;
        on = c.enabled && eligible && vocab != nullptr && !vocab->empty();
        in_tool_call = false;
        ledger = 0.0f;
        max_ledger = 0.0f;
        consec = 0;
        strict_accepted = relaxed_accepted = probes = 0;
        blk_redzone = blk_sharp = blk_prob = blk_consec = blk_ledger = 0;
    }

    bool active() const { return on; }

    void note_token(const DriftGuardVocab& vocab, int32_t tok) {
        if (tok == vocab.tool_open_id() && vocab.tool_open_id() >= 0) in_tool_call = true;
        else if (tok == vocab.tool_close_id() && vocab.tool_close_id() >= 0) in_tool_call = false;
    }

    /// Evaluates speculative drafts `window[1..T-1]` against target argmax `outv[0..T-2]`.
    /// Mutates `outv[i] = window[i + 1]` for every accepted relaxed position so emitted tokens and
    /// drafter KV caches stay synchronized. `probe_fn(row, y, d, DriftRowProbe&)` is called lazily
    /// ONLY on eligible non-Red-Zone mismatches. Returns number of accepted drafts `a` in `[0, T - 1]`.
    template <class ProbeFn>
    int accept_window(const DriftGuardVocab* vocab, const int32_t* window, int32_t* outv, int T, ProbeFn&& probe_fn) {
        if (!on || vocab == nullptr || T <= 1) {
            int a = 0;
            while (a < T - 1 && window[a + 1] == outv[a]) ++a;
            return a;
        }
        int a = 0;
        for (int i = 0; i < T - 1; ++i) {
            const int32_t d = window[i + 1];
            const int32_t y = outv[i];
            if (d == y) {
                ++strict_accepted;
                ledger *= cfg.gamma;
                consec = 0;
                note_token(*vocab, d);
                ++a;
                continue;
            }
            // Gate 1 (zero-probe): bidirectional Red-Zone & tool-call shield
            if (in_tool_call || vocab->is_red(d) || vocab->is_red(y)) {
                ++blk_redzone;
                break;
            }
            // Gate 4 (zero-probe): hard anchor consecutive spacing
            if (consec >= cfg.max_consec) {
                ++blk_consec;
                break;
            }
            // Lazy GPU logit probe
            DriftRowProbe pr{};
            ++probes;
            if (!probe_fn(i, y, d, pr) || pr.top0_id != y) {
                ++blk_prob;
                break;
            }
            // Gate 2: target sharpness guard
            if (pr.p_y >= cfg.sharp) {
                ++blk_sharp;
                break;
            }
            // Gate 3: support rank + relative/absolute floor
            if (pr.rank_d > cfg.max_rank || pr.p_d < cfg.alpha * pr.p_y || pr.p_d < cfg.min_p) {
                ++blk_prob;
                break;
            }
            // Gate 5: O(1) leaky-integrator KL deficit ledger brake
            const float new_l = cfg.gamma * ledger + pr.deficit;
            if (new_l > cfg.d_max) {
                ++blk_ledger;
                break;
            }
            // Accept relaxed draft token and sync outv[i] -> d
            outv[i] = d;
            ledger = new_l;
            if (ledger > max_ledger) max_ledger = ledger;
            ++consec;
            ++relaxed_accepted;
            note_token(*vocab, d);
            ++a;
        }
        // Final exact target bonus token outv[a] always decays the ledger & resets consec
        ledger *= cfg.gamma;
        consec = 0;
        note_token(*vocab, outv[a]);
        return a;
    }

    std::string summary() const {
        if (!on || (relaxed_accepted == 0 && probes == 0 && blk_redzone == 0)) return {};
        char b[240];
        std::snprintf(b, sizeof b,
                      "drift-guard D_max=%g: relaxed=%llu strict=%llu probes=%llu max_L=%.3f "
                      "(blk red=%llu sharp=%llu prob=%llu consec=%llu ledger=%llu)",
                      (double) cfg.d_max, (unsigned long long) relaxed_accepted, (unsigned long long) strict_accepted,
                      (unsigned long long) probes, (double) max_ledger, (unsigned long long) blk_redzone,
                      (unsigned long long) blk_sharp, (unsigned long long) blk_prob, (unsigned long long) blk_consec,
                      (unsigned long long) blk_ledger);
        return b;
    }
};

}  // namespace strata::core
