#pragma once
// Cleanroom upgraded Suffix-SAM drafter for Hy4.1-Flash (0 B VRAM, 100% lossless):
//   1. O(1)-amortized 128K Incremental Suffix Automaton (`IncrementalSam`, up to 135,168 tokens)
//      with recency-weighted multi-branch proposals and Dirichlet-smoothed survival probabilities;
//   2. Polynomial numeric progression extrapolation (`numeric_progression_draft`, degree 0..3,
//      multi-column tables, zero-padded IDs, contiguous or arbitrary 10-digit token ID tables);
//   3. Lazy reverse-chunked 128K line-number-stripped shadow code index + JSON-escaped &
//      unified-diff shadow suffix automata with yield-based SilenceTracker.
//
// Header-only, zero GPU dependencies, zero mutable global state.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

namespace suffix_detail {

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

inline constexpr int32_t kSamSentinel = std::numeric_limits<int32_t>::max();
inline constexpr std::size_t kShadowChunkTokens = 32768;
inline constexpr std::size_t kShadowMaxChunks = 4;      // 4 x 32K = 128K prompt tokens
inline constexpr std::size_t kShadowChunkOverlap = 64;

struct PolyColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;
    long long tab[4] = {0, 0, 0, 0};
    long long advance() noexcept {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

inline bool fit_poly_column(const std::vector<long long>& v, PolyColFit& f) noexcept {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    const int n = std::min(t, 8);
    for (int i = 0; i < n; ++i) lvl[0][i] = v[static_cast<std::size_t>(t - n + i)];
    len[0] = n;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = (deg == 0) ? 3 : (deg + 2);
        if (n < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && (lvl[deg][i] == lvl[deg][0]);
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}

// Parse a monotonic line-number prefix: optional <= 8 spaces, 1..7 decimal digits (no multi-digit
// leading zero), then '\t' (1), UTF-8 '→' \xE2\x86\x92 (2), '|' (3), or ':' (4, not followed by digit).
inline bool parse_line_num_prefix(const char* s, std::size_t len, int64_t& num_out, int& delim_out,
                                  std::size_t& body_off_out, bool& space_after_out) noexcept {
    std::size_t i = 0;
    while (i < len && i < 8 && s[i] == ' ') ++i;
    const std::size_t d0 = i;
    while (i < len && i - d0 < 7 && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == d0) return false;
    if (i - d0 > 1 && s[d0] == '0') return false;   // reject 01:23 timestamps / zero-padded literals
    int64_t val = 0;
    for (std::size_t k = d0; k < i; ++k) val = val * 10 + (s[k] - '0');
    if (val < 1 || i >= len) return false;
    space_after_out = false;
    const uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 == '\t') {
        num_out = val; delim_out = 1; body_off_out = i + 1;
        return true;
    }
    if (c0 == 0xE2u && i + 2 < len && static_cast<uint8_t>(s[i + 1]) == 0x86u &&
        static_cast<uint8_t>(s[i + 2]) == 0x92u) {
        num_out = val; delim_out = 2; body_off_out = i + 3;
        return true;
    }
    if (c0 == '|') {
        num_out = val; delim_out = 3; body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    if (c0 == ':') {
        if (i + 1 < len && s[i + 1] >= '0' && s[i + 1] <= '9') return false;   // reject 12:34 timestamps
        num_out = val; delim_out = 4; body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    return false;
}

inline bool line_has_code_payload(const char* s, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c >= '0' && c <= '9') continue;
        return true;
    }
    return false;
}

inline int gpt2_cp_to_byte(uint32_t cp) noexcept {
    if ((cp >= 0xA1u && cp <= 0xACu) || (cp >= 0xAEu && cp <= 0xFFu)) return static_cast<int>(cp);
    if (cp >= 256u && cp <= 288u) return static_cast<int>(cp - 256u);
    if (cp >= 289u && cp <= 322u) return static_cast<int>(0x7Fu + (cp - 289u));
    if (cp == 323u) return 0xAD;
    return -1;
}

inline std::string prefix_lines(const std::string& raw, char prefix) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) out.push_back(prefix);
    }
    return out;
}

}  // namespace suffix_detail

/// Tokenizer-agnostic callback interface for lazy shadow code/JSON/diff indexing.
struct SuffixShadowCodec {
    void* ctx = nullptr;
    bool (*piece)(void* ctx, int32_t id, const char** data, std::size_t* len) = nullptr;
    bool (*decode)(void* ctx, const int32_t* ids, std::size_t n, std::string& out) = nullptr;
    bool (*encode)(void* ctx, const char* data, std::size_t len, std::vector<int32_t>& out) = nullptr;
};

/// Escape raw UTF-8 text as a JSON string body (without enclosing quotes).
inline std::string suffix_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    out.append("\\u00");
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

/// Strip contiguous monotonic line-number prefixes (>= 5 consecutive lines with n_{i+1} == n_i + 1
/// and identical delimiter '\t', '→', '|', or ':'), rejecting timestamps and pure-numeric port maps.
inline bool suffix_strip_line_numbers(const std::string& raw, std::string& out) {
    out.clear();
    if (raw.empty()) return false;
    struct LineInfo {
        std::size_t s = 0, e = 0, body_off = 0;
        int64_t num = 0;
        int delim = 0;
        bool valid = false;
        bool space_after = false;
        bool has_payload = false;
    };
    std::vector<LineInfo> lines;
    lines.reserve(64);
    for (std::size_t i = 0; i < raw.size();) {
        std::size_t j = i;
        while (j < raw.size() && raw[j] != '\n') ++j;
        const std::size_t e_no_nl = (j > i && raw[j - 1] == '\r') ? (j - 1) : j;
        const std::size_t next = (j < raw.size()) ? (j + 1) : j;
        LineInfo li{};
        li.s = i;
        li.e = next;
        if (suffix_detail::parse_line_num_prefix(raw.data() + i, e_no_nl - i, li.num, li.delim,
                                                 li.body_off, li.space_after)) {
            li.valid = true;
            const std::size_t c_off = li.body_off + (li.space_after ? 1u : 0u);
            if (i + c_off < e_no_nl) {
                li.has_payload = suffix_detail::line_has_code_payload(raw.data() + i + c_off,
                                                                      e_no_nl - (i + c_off));
            }
        }
        lines.push_back(li);
        i = next;
    }
    bool any = false;
    for (std::size_t i = 0; i < lines.size();) {
        if (!lines[i].valid) { ++i; continue; }
        std::size_t j = i + 1;
        while (j < lines.size() && lines[j].valid &&
               lines[j].delim == lines[j - 1].delim && lines[j].num == lines[j - 1].num + 1) {
            ++j;
        }
        if (j - i >= 5) {
            int payload_n = 0;
            bool all_space_after = (lines[i].delim == 3 || lines[i].delim == 4);
            for (std::size_t k = i; k < j; ++k) {
                if (lines[k].has_payload) ++payload_n;
                const std::size_t end_no_nl =
                    (lines[k].e > lines[k].s && raw[lines[k].e - 1] == '\n')
                        ? ((lines[k].e - 1 > lines[k].s && raw[lines[k].e - 2] == '\r')
                               ? (lines[k].e - 2) : (lines[k].e - 1))
                        : lines[k].e;
                if (lines[k].s + lines[k].body_off < end_no_nl && !lines[k].space_after) {
                    all_space_after = false;
                }
            }
            if (payload_n >= 2) {
                if (any) out.push_back('\n');
                for (std::size_t k = i; k < j; ++k) {
                    const std::size_t strip_n = lines[k].body_off +
                        (all_space_after && lines[k].space_after ? 1u : 0u);
                    const std::size_t from = std::min(lines[k].s + strip_n, lines[k].e);
                    out.append(raw.data() + from, lines[k].e - from);
                }
                any = true;
            }
        }
        i = j;
    }
    return any && !out.empty();
}

/// Polynomial numeric progression drafter (degree 0..3, up to 8 columns/row, zero-padded IDs).
/// `digit_ids[0..9]` maps decimal digit '0'..'9' to its tokenizer ID (all >= 0).
inline int numeric_progression_draft_table(const std::vector<int32_t>& h, const int32_t digit_ids[10],
                                           int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (digit_ids == nullptr || out == nullptr || n < 8 || max_k <= 0) return 0;
    for (int d = 0; d < 10; ++d) if (digit_ids[d] < 0) return 0;

    auto digit_of = [&](int32_t tok) noexcept -> int {
        for (int d = 0; d < 10; ++d) if (digit_ids[d] == tok) return d;
        return -1;
    };
    struct Seg { int s, e; bool num; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = digit_of(h[static_cast<std::size_t>(i)]) >= 0;
        int j = i + 1;
        while (j < n && (digit_of(h[static_cast<std::size_t>(j)]) >= 0) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (n > W && segs.size() > 1) segs.erase(segs.begin());
    std::vector<int> ns;
    for (std::size_t k = 0; k < segs.size(); ++k) {
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    }
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? (m - 1) : m;
    std::vector<long long> val(static_cast<std::size_t>(kn), -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[static_cast<std::size_t>(ns[static_cast<std::size_t>(i)])];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + digit_of(h[static_cast<std::size_t>(j)]);
        val[static_cast<std::size_t>(i)] = x;
    }
    auto sep_len = [&](int i) noexcept -> int {
        const Seg& g = segs[static_cast<std::size_t>(ns[static_cast<std::size_t>(i)] + 1)];
        return g.e - g.s;
    };
    auto sep_tok = [&](int i, int j) noexcept -> int32_t {
        const Seg& g = segs[static_cast<std::size_t>(ns[static_cast<std::size_t>(i)] + 1)];
        return h[static_cast<std::size_t>(g.s + j)];
    };
    auto sep_eq = [&](int a, int b) noexcept -> bool {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j) {
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        }
        return true;
    };

    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) noexcept -> int {
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        suffix_detail::PolyColFit fits[8];
        bool fitted[8] = {};
        int pad_width[8] = {};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            int col_w = -1;
            bool same_w = true;
            bool has_lz = false;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i) {
                if (i % p != c) continue;
                if (val[static_cast<std::size_t>(i)] < 0) { v.clear(); break; }
                if (last < 0) last = i;
                const Seg& g = segs[static_cast<std::size_t>(ns[static_cast<std::size_t>(i)])];
                const int w = g.e - g.s;
                if (col_w < 0) col_w = w;
                else if (w != col_w) same_w = false;
                if (w > 1 && digit_of(h[static_cast<std::size_t>(g.s)]) == 0) has_lz = true;
                v.push_back(val[static_cast<std::size_t>(i)]);
            }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && suffix_detail::fit_poly_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
                if (same_w && has_lz && col_w >= 2) pad_width[c] = col_w;
            }
        }
        auto fmt_num = [&](int c, long long x) -> std::string {
            std::string d = std::to_string(x);
            if (pad_width[c] > static_cast<int>(d.size())) {
                d.insert(d.begin(), static_cast<std::size_t>(pad_width[c] - static_cast<int>(d.size())), '0');
            }
            return d;
        };
        auto number_at = [&](int idx, long long& x) noexcept -> bool {
            const int c = idx % p;
            if (!fitted[c]) return false;
            auto& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = fmt_num(idx % p, x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) {
                pre = (d[static_cast<std::size_t>(j)] - '0') == digit_of(h[static_cast<std::size_t>(g.s + j)]);
            }
            if (!pre) continue;
            for (std::size_t j = static_cast<std::size_t>(lp); j < d.size(); ++j) {
                toks.push_back(digit_ids[d[j] - '0']);
            }
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) {
                pre = h[static_cast<std::size_t>(g.s + j)] == sep_tok(t, j);
            }
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = fmt_num(idx % p, x);
            for (char ch : d) toks.push_back(digit_ids[ch - '0']);
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[static_cast<std::size_t>(i)];
        return k;
    }
    return 0;
}

/// Convenience overload for contiguous digit token IDs `digit0 .. digit0 + 9`.
inline int numeric_progression_draft(const std::vector<int32_t>& h, int digit0, int max_k, int32_t* out) {
    if (digit0 < 0) return 0;
    int32_t ids[10];
    for (int d = 0; d < 10; ++d) ids[d] = digit0 + d;
    return numeric_progression_draft_table(h, ids, max_k, out);
}

/// Dirichlet-smoothed empirical SAM first-token continuation probability.
inline float sam_calibrate_first_prob(int match_len, uint32_t c_branch, uint32_t c_total,
                                      uint32_t hist_len, uint32_t last_pos, bool is_dominant) noexcept {
    if (match_len < 2 || c_total == 0) return 0.0f;
    float pi = 0.16f;
    if (match_len == 2) pi = 0.16f;
    else if (match_len == 3) pi = 0.24f;
    else if (match_len == 4) pi = 0.44f;
    else if (match_len == 5) pi = 0.68f;
    else if (match_len == 6) pi = 0.82f;
    else if (match_len == 7) pi = 0.90f;
    else if (match_len == 8) pi = 0.95f;
    else pi = std::min(0.985f, 0.95f + 0.008f * static_cast<float>(match_len - 8));

    const float alpha0 = std::max(0.20f, 1.40f / static_cast<float>(std::max(1, match_len - 1)));
    const float prior_share = is_dominant ? 0.65f : 0.15f;
    const float q_dir = (static_cast<float>(c_branch) + alpha0 * prior_share) /
                        (static_cast<float>(c_total) + alpha0);
    const float mult_boost = (c_branch >= 2 && c_branch == c_total)
                                 ? ((match_len <= 4) ? 1.20f : 1.08f) : 1.0f;
    const uint32_t dist = (hist_len > last_pos + 1u) ? (hist_len - 1u - last_pos) : 0u;
    const float rec_exp = std::exp(-static_cast<float>(dist) / 2048.0f);
    const float w_rec = (match_len >= 8) ? (0.96f + 0.05f * rec_exp)
                      : (match_len >= 6) ? (0.86f + 0.18f * rec_exp)
                                         : (0.80f + 0.26f * rec_exp);
    return std::clamp(pi * q_dir * mult_boost * w_rec, 0.04f, 0.988f);
}

/// Dirichlet-smoothed empirical SAM per-step continuation survival probability.
inline float sam_calibrate_step_prob(int eff_match_len, uint32_t c_step, uint32_t c_step_total) noexcept {
    float base = 0.56f;
    if (eff_match_len <= 3) base = 0.56f;
    else if (eff_match_len == 4) base = 0.67f;
    else if (eff_match_len == 5) base = 0.77f;
    else if (eff_match_len == 6) base = 0.84f;
    else if (eff_match_len == 7) base = 0.89f;
    else if (eff_match_len <= 9) base = 0.935f;
    else if (eff_match_len <= 11) base = 0.95f;
    else if (eff_match_len <= 15) base = 0.97f;
    else base = 0.984f;
    if (c_step_total == 0 || c_step >= c_step_total) return base;
    const float alpha = std::max(0.20f, 1.0f / static_cast<float>(std::max(1, eff_match_len - 2)));
    const float q = (static_cast<float>(c_step) + 0.5f * alpha) / (static_cast<float>(c_step_total) + alpha);
    return std::clamp(base * q, 0.10f, 0.984f);
}

struct SamBranch {
    static constexpr int kMaxCont = 32;
    int32_t next_tok = -1;
    uint32_t source_pos = 0;
    uint32_t count = 0;
    uint32_t last_pos = 0;
    int32_t cont_len = 0;
    int32_t cont_toks[kMaxCont] = {};
    float step_prob[kMaxCont] = {};
};

enum class SuffixSource : int32_t {
    None = 0,
    SamRaw = 1,
    Numeric = 2,
    JsonShadow = 3,
    DiffShadow = 4,
    LineCodeShadow = 5,
};

struct SamProposal {
    static constexpr int kMaxBranches = 3;
    int32_t match_len = 0;
    uint32_t occ_count = 0;
    uint32_t most_recent_end_pos = 0;
    uint32_t hist_len = 0;
    SuffixSource source = SuffixSource::None;
    int32_t n_branches = 0;
    SamBranch branches[kMaxBranches];
};

/// Compact linear-time static Suffix Automaton for transformed shadow slices (line-stripped / JSON / diff).
class ShadowSam {
public:
    struct Match {
        int len = 0;
        std::size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const noexcept { return tokens_.empty() || states_.empty(); }

    void build(std::vector<int32_t> tokens, bool prefer_long_cont = true) {
        clear();
        if (tokens.size() < 2) return;
        tokens_ = std::move(tokens);
        const std::size_t N = tokens_.size();

        std::vector<uint8_t> cont_rem;
        if (prefer_long_cont) {
            cont_rem.assign(N, 0u);
            for (std::size_t i = N - 1; i-- > 0;) {
                cont_rem[i] = (tokens_[i + 1] == suffix_detail::kSamSentinel)
                    ? 0u : static_cast<uint8_t>(std::min<unsigned>(64u, static_cast<unsigned>(cont_rem[i + 1]) + 1u));
            }
        }

        states_.reserve(N * 2 + 1);
        states_.push_back(State{});
        std::size_t ecap = 16;
        while (ecap < N * 6 + 16) ecap <<= 1;
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (std::size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            const int32_t cur = static_cast<int32_t>(states_.size());
            State st{};
            st.len = states_[static_cast<std::size_t>(last)].len + 1;
            if (p + 1 < N && tokens_[p + 1] != suffix_detail::kSamSentinel) {
                st.last_valid_pos = static_cast<uint32_t>(p);
                st.cont_rem = prefer_long_cont ? cont_rem[p] : 1u;
                st.has_valid = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[static_cast<std::size_t>(v)].link;
            }
            if (v < 0) {
                states_[static_cast<std::size_t>(cur)].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[static_cast<std::size_t>(v)].len + 1 == states_[static_cast<std::size_t>(q)].len) {
                    states_[static_cast<std::size_t>(cur)].link = q;
                } else {
                    const int32_t clone = static_cast<int32_t>(states_.size());
                    State cst{};
                    cst.len = states_[static_cast<std::size_t>(v)].len + 1;
                    cst.link = states_[static_cast<std::size_t>(q)].link;
                    states_.push_back(cst);
                    for (int32_t e = states_[static_cast<std::size_t>(q)].head_edge; e >= 0;
                         e = edges_[static_cast<std::size_t>(e)].next_from_state) {
                        set_edge(clone, edges_[static_cast<std::size_t>(e)].tok,
                                 edges_[static_cast<std::size_t>(e)].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[static_cast<std::size_t>(v)].link;
                    }
                    states_[static_cast<std::size_t>(q)].link = clone;
                    states_[static_cast<std::size_t>(cur)].link = clone;
                }
            }
            last = cur;
        }

        std::vector<int32_t> cnt(N + 1, 0);
        for (const State& s : states_) ++cnt[static_cast<std::size_t>(s.len)];
        for (std::size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(states_.size());
        for (int32_t i = static_cast<int32_t>(states_.size()) - 1; i >= 0; --i) {
            order[static_cast<std::size_t>(--cnt[static_cast<std::size_t>(states_[static_cast<std::size_t>(i)].len)])] = i;
        }
        for (int32_t idx = static_cast<int32_t>(order.size()) - 1; idx >= 0; --idx) {
            const int32_t u = order[static_cast<std::size_t>(idx)];
            const State& su = states_[static_cast<std::size_t>(u)];
            if (su.has_valid && su.link >= 0) {
                State& sp = states_[static_cast<std::size_t>(su.link)];
                const bool take = !sp.has_valid ||
                    (prefer_long_cont
                         ? (su.cont_rem > sp.cont_rem ||
                            (su.cont_rem == sp.cont_rem && su.last_valid_pos > sp.last_valid_pos))
                         : (su.last_valid_pos > sp.last_valid_pos));
                if (take) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.cont_rem = su.cont_rem;
                    sp.has_valid = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t>& hist, const int32_t* extra, int n_extra,
                int min_match, int max_match) const noexcept {
        if (empty() || max_match <= 0) return {};
        const std::size_t total = hist.size() + static_cast<std::size_t>(std::max(0, n_extra));
        if (total == 0) return {};
        const std::size_t L = std::min<std::size_t>(total, static_cast<std::size_t>(max_match));
        int32_t v = 0;
        int cur_len = 0;
        for (std::size_t i = total - L; i < total; ++i) {
            const int32_t tok = (i < hist.size()) ? hist[i] : extra[i - hist.size()];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[static_cast<std::size_t>(v)].link;
                cur_len = (v >= 0) ? states_[static_cast<std::size_t>(v)].len : 0;
                nx = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) { v = 0; cur_len = 0; }
            else { v = nx; ++cur_len; }
        }
        while (v > 0 && !states_[static_cast<std::size_t>(v)].has_valid) {
            v = states_[static_cast<std::size_t>(v)].link;
            cur_len = (v >= 0) ? states_[static_cast<std::size_t>(v)].len : 0;
        }
        if (v > 0 && states_[static_cast<std::size_t>(v)].has_valid && cur_len >= min_match) {
            const std::size_t cont = static_cast<std::size_t>(states_[static_cast<std::size_t>(v)].last_valid_pos) + 1u;
            if (cont < tokens_.size() && tokens_[cont] != suffix_detail::kSamSentinel) {
                return {cur_len, cont};
            }
        }
        return {};
    }

    int emit(std::size_t cont_pos, int max_k, int32_t* out) const noexcept {
        int k = 0;
        const std::size_t N = tokens_.size();
        for (std::size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == suffix_detail::kSamSentinel) break;
            out[k++] = tokens_[p];
        }
        return k;
    }

private:
    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t head_edge = -1;
        uint32_t last_valid_pos = 0;
        bool has_valid = false;
        uint8_t cont_rem = 0;
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 32) | static_cast<uint32_t>(tok);
    }

    int32_t find_edge(int32_t st, int32_t tok) const noexcept {
        std::size_t idx = static_cast<std::size_t>(suffix_detail::mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1u) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) noexcept {
        std::size_t idx = static_cast<std::size_t>(suffix_detail::mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1u) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[static_cast<std::size_t>(st)].head_edge;
        states_[static_cast<std::size_t>(st)].head_edge = static_cast<int32_t>(idx);
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::size_t edge_mask_ = 0;
};

/// Compact O(1)-amortized 128K Incremental Suffix Automaton (<= 270,336 states, ~14-20 MiB).
class IncrementalSam {
public:
    static constexpr std::size_t kMaxTokens = 135168;
    static constexpr uint32_t kNoPos = std::numeric_limits<uint32_t>::max();
    static constexpr int kMaxOnlinePropHops = 64;
    static constexpr int kMaxBranchScan = 64;

    IncrementalSam() {
        init_table(1u << 14);
        reset();
    }

    void reset() {
        states_.clear();
        states_.push_back(State{});
        pos_to_state_.clear();
        if (!edges_.empty()) {
            if (used_slots_.size() <= edges_.size() / 4) {
                for (uint32_t idx : used_slots_) edges_[idx] = Edge{};
            } else {
                std::fill(edges_.begin(), edges_.end(), Edge{});
            }
        }
        used_slots_.clear();
        edge_count_ = 0;
        last_ = 0;
        stats_dirty_ = false;
    }

    std::size_t state_count() const noexcept { return states_.size(); }
    std::size_t token_count() const noexcept { return pos_to_state_.size(); }
    std::size_t memory_bytes() const noexcept {
        return states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               pos_to_state_.capacity() * sizeof(int32_t);
    }

    void append_batch(const int32_t* tokens, std::size_t n, std::size_t base_pos) {
        if (tokens == nullptr || n == 0 || base_pos >= kMaxTokens) return;
        const std::size_t take = std::min(n, kMaxTokens - base_pos);
        const std::size_t final_n = base_pos + take;
        if (states_.capacity() < final_n * 2 + 16) {
            states_.reserve(std::min<std::size_t>(kMaxTokens * 2 + 16, final_n * 2 + 64));
        }
        if (pos_to_state_.capacity() < final_n) pos_to_state_.reserve(final_n);

        if (take >= 64) {
            std::size_t want_edges = 1u << 14;
            while (want_edges < final_n * 2) want_edges <<= 1;
            if (want_edges > (1u << 20)) want_edges = (1u << 20);
            if (edges_.size() < want_edges) rehash(want_edges);
            stats_dirty_ = true;
            for (std::size_t i = 0; i < take; ++i) extend_one(tokens[i], static_cast<uint32_t>(base_pos + i), false);
            finalize_stats();
        } else {
            for (std::size_t i = 0; i < take; ++i) extend_one(tokens[i], static_cast<uint32_t>(base_pos + i), true);
        }
    }

    bool query(const std::vector<int32_t>& hist, const int32_t* extra, int n_extra,
               int min_match, int max_k, SamProposal& out) {
        out = {};
        if (stats_dirty_) finalize_stats();
        const std::size_t N = pos_to_state_.size();
        if (N < static_cast<std::size_t>(std::max(2, min_match)) + 1u || max_k <= 0) return false;

        int32_t v = 0;
        int match_len = 0;
        if (n_extra == 0 && N == hist.size()) {
            v = states_[static_cast<std::size_t>(last_)].link;
            match_len = (v > 0) ? states_[static_cast<std::size_t>(v)].len : 0;
        } else {
            v = last_;
            int cur_len = states_[static_cast<std::size_t>(last_)].len;
            auto step_tok = [&](int32_t tok) {
                int32_t nx = find_edge(v, tok);
                while (v >= 0 && nx < 0) {
                    v = states_[static_cast<std::size_t>(v)].link;
                    cur_len = (v >= 0) ? states_[static_cast<std::size_t>(v)].len : 0;
                    nx = (v >= 0) ? find_edge(v, tok) : -1;
                }
                if (v < 0) { v = 0; cur_len = 0; }
                else { v = nx; ++cur_len; }
            };
            for (std::size_t i = N; i < hist.size(); ++i) step_tok(hist[i]);
            for (int i = 0; i < n_extra; ++i) step_tok(extra[i]);
            if (v > 0 && states_[static_cast<std::size_t>(v)].edge0_next < 0) {
                v = states_[static_cast<std::size_t>(v)].link;
                cur_len = (v > 0) ? states_[static_cast<std::size_t>(v)].len : 0;
            }
            match_len = cur_len;
        }
        if (v <= 0 || match_len < min_match) return false;

        struct RawBr {
            int32_t tok = -1;
            int32_t target = -1;
            uint32_t count = 0;
            uint32_t eff_count = 0;
            uint32_t last_end = 0;
            uint32_t src_pos = 0;
        };
        RawBr top[SamProposal::kMaxBranches];
        int n_top = 0;
        uint32_t total_occ = 0;
        uint32_t total_eff = 0;
        uint32_t max_end_pos = 0;
        const uint32_t cur_hist_len = static_cast<uint32_t>(hist.size() + static_cast<std::size_t>(std::max(0, n_extra)));

        auto consider_edge = [&](int32_t tok, int32_t target) {
            if (tok == suffix_detail::kSamSentinel || target <= 0) return;
            const State& sw = states_[static_cast<std::size_t>(target)];
            if (sw.last_end == kNoPos || sw.last_end >= N) return;
            const uint32_t cnt = std::max<uint32_t>(1u, sw.occ_count);
            total_occ += cnt;
            const uint32_t end_before = (sw.last_end > 0) ? (sw.last_end - 1u) : 0u;
            if (end_before > max_end_pos) max_end_pos = end_before;

            const uint32_t dist = (cur_hist_len > sw.last_end) ? (cur_hist_len - sw.last_end) : 0u;
            uint32_t w_rec = (dist <= 4096u) ? 4u : ((dist <= 16384u) ? 2u : 1u);
            uint32_t eff = cnt * w_rec;
            if (match_len <= 6 && dist > 16384u && eff > 3u) eff = 3u;
            total_eff += eff;

            uint32_t src = sw.last_end;
            // If last_end is the very end of history with no continuation past it, fall back to prev_end.
            if (src + 1u >= N && sw.prev_end != kNoPos && sw.prev_end < N) src = sw.prev_end;

            RawBr cand{tok, target, cnt, eff, sw.last_end, src};
            int ins = n_top;
            while (ins > 0 && (cand.eff_count > top[ins - 1].eff_count ||
                               (cand.eff_count == top[ins - 1].eff_count && cand.last_end > top[ins - 1].last_end))) {
                if (ins < SamProposal::kMaxBranches) top[ins] = top[ins - 1];
                --ins;
            }
            if (ins < SamProposal::kMaxBranches) {
                top[ins] = cand;
                if (n_top < SamProposal::kMaxBranches) ++n_top;
            }
        };

        const State& sv = states_[static_cast<std::size_t>(v)];
        if (sv.edge0_next >= 0) consider_edge(sv.edge0_tok, sv.edge0_next);
        int scanned = 1;
        for (int32_t e = sv.head_edge; e >= 0 && scanned < kMaxBranchScan;
             e = edges_[static_cast<std::size_t>(e)].next_from_state, ++scanned) {
            consider_edge(edges_[static_cast<std::size_t>(e)].tok, edges_[static_cast<std::size_t>(e)].next);
        }
        if (n_top == 0) return false;

        out.match_len = match_len;
        out.occ_count = total_occ;
        out.most_recent_end_pos = max_end_pos;
        out.hist_len = cur_hist_len;
        out.source = SuffixSource::SamRaw;
        out.n_branches = n_top;

        const int emit_cap = std::min(max_k, SamBranch::kMaxCont);
        for (int b = 0; b < n_top; ++b) {
            SamBranch& dst = out.branches[b];
            dst.next_tok = top[b].tok;
            dst.source_pos = top[b].src_pos;
            dst.count = top[b].count;
            dst.last_pos = top[b].last_end;
            dst.cont_len = 0;
            const float p0 = sam_calibrate_first_prob(match_len, top[b].eff_count, total_eff,
                                                      cur_hist_len, top[b].last_end, b == 0);
            int32_t cur_st = top[b].target;
            for (int k = 0; k < emit_cap; ++k) {
                const std::size_t pos = static_cast<std::size_t>(top[b].src_pos) + static_cast<std::size_t>(k);
                if (pos >= N) break;
                const int32_t tok = hist[pos];
                if (tok == suffix_detail::kSamSentinel) break;
                dst.cont_toks[k] = tok;
                if (k == 0) {
                    dst.step_prob[0] = p0;
                } else {
                    uint32_t c_tot = 0, c_step = 0;
                    if (cur_st > 0) {
                        c_tot = state_outgoing_total(cur_st);
                        const int32_t nx = find_edge(cur_st, tok);
                        if (nx > 0) c_step = std::max<uint32_t>(1u, states_[static_cast<std::size_t>(nx)].occ_count);
                        cur_st = nx;
                    }
                    dst.step_prob[k] = sam_calibrate_step_prob(match_len + k, c_step, c_tot);
                }
                ++dst.cont_len;
            }
        }
        return out.branches[0].cont_len > 0;
    }

private:
    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t edge0_tok = -1;
        int32_t edge0_next = -1;
        int32_t head_edge = -1;
        uint32_t last_end = kNoPos;
        uint32_t prev_end = kNoPos;
        uint32_t occ_count = 0;
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 32) | static_cast<uint32_t>(tok);
    }

    static void merge_pos(State& dst, uint32_t pos) noexcept {
        if (pos == kNoPos) return;
        if (dst.last_end == kNoPos) {
            dst.last_end = pos;
        } else if (pos > dst.last_end) {
            dst.prev_end = dst.last_end;
            dst.last_end = pos;
        } else if (pos < dst.last_end && (dst.prev_end == kNoPos || pos > dst.prev_end)) {
            dst.prev_end = pos;
        }
    }

    void init_table(std::size_t cap) {
        std::size_t c = 16;
        while (c < cap) c <<= 1;
        edges_.assign(c, Edge{});
        edge_mask_ = c - 1;
        edge_count_ = 0;
        used_slots_.clear();
    }

    void rehash(std::size_t new_cap) {
        std::size_t c = 16;
        while (c < new_cap) c <<= 1;
        std::vector<Edge> ntab(c, Edge{});
        const std::size_t nmask = c - 1;
        used_slots_.clear();
        for (State& s : states_) s.head_edge = -1;
        for (const Edge& e : edges_) {
            if (e.state < 0) continue;
            std::size_t idx = static_cast<std::size_t>(suffix_detail::mix64(edge_key(e.state, e.tok))) & nmask;
            while (ntab[idx].state >= 0) idx = (idx + 1u) & nmask;
            ntab[idx].state = e.state;
            ntab[idx].tok = e.tok;
            ntab[idx].next = e.next;
            ntab[idx].next_from_state = states_[static_cast<std::size_t>(e.state)].head_edge;
            states_[static_cast<std::size_t>(e.state)].head_edge = static_cast<int32_t>(idx);
            used_slots_.push_back(static_cast<uint32_t>(idx));
        }
        edges_.swap(ntab);
        edge_mask_ = nmask;
    }

    int32_t find_edge(int32_t st, int32_t tok) const noexcept {
        const State& s = states_[static_cast<std::size_t>(st)];
        if (s.edge0_next < 0) return -1;
        if (s.edge0_tok == tok) return s.edge0_next;
        if (s.head_edge < 0) return -1;
        std::size_t idx = static_cast<std::size_t>(suffix_detail::mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1u) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        State& s = states_[static_cast<std::size_t>(st)];
        if (s.edge0_next < 0 || s.edge0_tok == tok) {
            s.edge0_tok = tok;
            s.edge0_next = target;
            return;
        }
        if ((edge_count_ + 1u) * 5u >= edges_.size() * 3u) rehash(edges_.size() * 2u);
        std::size_t idx = static_cast<std::size_t>(suffix_detail::mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1u) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[static_cast<std::size_t>(st)].head_edge;
        states_[static_cast<std::size_t>(st)].head_edge = static_cast<int32_t>(idx);
        used_slots_.push_back(static_cast<uint32_t>(idx));
        ++edge_count_;
    }

    void extend_one(int32_t tok, uint32_t pos, bool online_stats) {
        const int32_t cur = static_cast<int32_t>(states_.size());
        State st{};
        st.len = states_[static_cast<std::size_t>(last_)].len + 1;
        st.last_end = pos;
        st.prev_end = kNoPos;
        st.occ_count = 1;
        states_.push_back(st);
        pos_to_state_.push_back(cur);

        int32_t v = last_;
        while (v >= 0 && find_edge(v, tok) < 0) {
            set_edge(v, tok, cur);
            v = states_[static_cast<std::size_t>(v)].link;
        }
        if (v < 0) {
            states_[static_cast<std::size_t>(cur)].link = 0;
        } else {
            const int32_t q = find_edge(v, tok);
            if (states_[static_cast<std::size_t>(v)].len + 1 == states_[static_cast<std::size_t>(q)].len) {
                states_[static_cast<std::size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                State cst{};
                cst.len = states_[static_cast<std::size_t>(v)].len + 1;
                cst.link = states_[static_cast<std::size_t>(q)].link;
                if (online_stats) {
                    cst.last_end = states_[static_cast<std::size_t>(q)].last_end;
                    cst.prev_end = states_[static_cast<std::size_t>(q)].prev_end;
                    cst.occ_count = states_[static_cast<std::size_t>(q)].occ_count;
                }
                states_.push_back(cst);
                if (states_[static_cast<std::size_t>(q)].edge0_next >= 0) {
                    states_[static_cast<std::size_t>(clone)].edge0_tok = states_[static_cast<std::size_t>(q)].edge0_tok;
                    states_[static_cast<std::size_t>(clone)].edge0_next = states_[static_cast<std::size_t>(q)].edge0_next;
                }
                if (states_[static_cast<std::size_t>(q)].head_edge >= 0) {
                    clone_tmp_.clear();
                    for (int32_t e = states_[static_cast<std::size_t>(q)].head_edge; e >= 0;
                         e = edges_[static_cast<std::size_t>(e)].next_from_state) {
                        clone_tmp_.push_back({edges_[static_cast<std::size_t>(e)].tok,
                                              edges_[static_cast<std::size_t>(e)].next});
                    }
                    for (const auto& kv : clone_tmp_) set_edge(clone, kv.first, kv.second);
                }
                while (v >= 0 && find_edge(v, tok) == q) {
                    set_edge(v, tok, clone);
                    v = states_[static_cast<std::size_t>(v)].link;
                }
                states_[static_cast<std::size_t>(q)].link = clone;
                states_[static_cast<std::size_t>(cur)].link = clone;
            }
        }
        last_ = cur;
        if (online_stats && !stats_dirty_) {
            int hops = 0;
            for (int32_t u = states_[static_cast<std::size_t>(cur)].link;
                 u >= 0 && hops < kMaxOnlinePropHops; u = states_[static_cast<std::size_t>(u)].link, ++hops) {
                states_[static_cast<std::size_t>(u)].occ_count += 1;
                merge_pos(states_[static_cast<std::size_t>(u)], pos);
            }
        }
    }

    void finalize_stats() {
        const std::size_t S = states_.size();
        const std::size_t N = pos_to_state_.size();
        if (S <= 1 || N == 0) { stats_dirty_ = false; return; }
        for (std::size_t i = 0; i < S; ++i) {
            states_[i].occ_count = 0;
            states_[i].last_end = kNoPos;
            states_[i].prev_end = kNoPos;
        }
        for (std::size_t p = 0; p < N; ++p) {
            State& st = states_[static_cast<std::size_t>(pos_to_state_[p])];
            st.occ_count += 1;
            merge_pos(st, static_cast<uint32_t>(p));
        }
        cnt_.assign(N + 1, 0);
        for (const State& st : states_) ++cnt_[static_cast<std::size_t>(st.len)];
        for (std::size_t i = 1; i <= N; ++i) cnt_[i] += cnt_[i - 1];
        order_.resize(S);
        for (int32_t i = static_cast<int32_t>(S) - 1; i >= 0; --i) {
            order_[static_cast<std::size_t>(--cnt_[static_cast<std::size_t>(states_[static_cast<std::size_t>(i)].len)])] = i;
        }
        for (int32_t idx = static_cast<int32_t>(S) - 1; idx >= 1; --idx) {
            const int32_t u = order_[static_cast<std::size_t>(idx)];
            const State& su = states_[static_cast<std::size_t>(u)];
            if (su.link >= 0 && su.occ_count > 0) {
                State& sp = states_[static_cast<std::size_t>(su.link)];
                sp.occ_count += su.occ_count;
                if (su.last_end != kNoPos) merge_pos(sp, su.last_end);
                if (su.prev_end != kNoPos) merge_pos(sp, su.prev_end);
            }
        }
        stats_dirty_ = false;
    }

    uint32_t state_outgoing_total(int32_t st) const noexcept {
        const State& s = states_[static_cast<std::size_t>(st)];
        if (s.edge0_next < 0) return 0;
        uint32_t tot = std::max<uint32_t>(1u, states_[static_cast<std::size_t>(s.edge0_next)].occ_count);
        if (s.head_edge < 0) return tot;
        int scanned = 1;
        for (int32_t e = s.head_edge; e >= 0 && scanned < kMaxBranchScan;
             e = edges_[static_cast<std::size_t>(e)].next_from_state, ++scanned) {
            tot += std::max<uint32_t>(1u, states_[static_cast<std::size_t>(edges_[static_cast<std::size_t>(e)].next)].occ_count);
        }
        return tot;
    }

    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<uint32_t> used_slots_;
    std::vector<int32_t> pos_to_state_;
    std::vector<int32_t> cnt_;
    std::vector<int32_t> order_;
    std::vector<std::pair<int32_t, int32_t>> clone_tmp_;
    std::size_t edge_mask_ = 0;
    std::size_t edge_count_ = 0;
    int32_t last_ = 0;
    bool stats_dirty_ = false;
};

/// Yield-based silence tracker for shadow/speculative lookup sources.
struct SuffixSilenceTracker {
    static constexpr int kWindow = 8;
    static constexpr int kSilentRounds = 16;
    std::array<uint16_t, kWindow> prop_ring{};
    std::array<uint16_t, kWindow> acc_ring{};
    int count = 0;
    int pos = 0;
    int silent_for = 0;

    void reset() noexcept {
        prop_ring.fill(0);
        acc_ring.fill(0);
        count = 0;
        pos = 0;
        silent_for = 0;
    }

    bool is_silenced() const noexcept { return silent_for > 0; }

    bool check_and_tick() noexcept {
        if (silent_for > 0) { --silent_for; return true; }
        return false;
    }

    void observe(int proposed, int accepted) noexcept {
        if (proposed <= 0) return;
        const int acc = std::clamp(accepted, 0, proposed);
        if (acc >= 2) {
            silent_for = 0;
        }
        prop_ring[static_cast<std::size_t>(pos)] = static_cast<uint16_t>(std::min(proposed, 65535));
        acc_ring[static_cast<std::size_t>(pos)] = static_cast<uint16_t>(std::min(acc, 65535));
        pos = (pos + 1) % kWindow;
        if (count < kWindow) ++count;
        if (count == kWindow) {
            int sum_p = 0, sum_a = 0;
            for (int i = 0; i < kWindow; ++i) {
                sum_p += static_cast<int>(prop_ring[static_cast<std::size_t>(i)]);
                sum_a += static_cast<int>(acc_ring[static_cast<std::size_t>(i)]);
            }
            if (sum_p > 0 && sum_a * 4 < sum_p && sum_a < 2 * kWindow) {
                silent_for = kSilentRounds;
                prop_ring.fill(0);
                acc_ring.fill(0);
                count = 0;
                pos = 0;
            }
        }
    }
};

/// Full Suffix-SAM Drafter combining 128K Incremental SAM + Numeric Extrapolation +
/// Reverse-Chunked 128K Line-Number-Stripped / JSON / Diff Shadow Code Indices.
class SuffixSamDrafter {
public:
    static constexpr int kMaxDraftTokens = 32;

    explicit SuffixSamDrafter(int min_match = 3, int max_match = 32)
        : min_match_(std::max(2, min_match)), max_match_(std::max(min_match_, max_match)) {
        digit_ids_.fill(-1);
    }

    void reset() {
        hist_.clear();
        sam_.reset();
        prompt_len_ = 0;
        cue_scanned_ = 0;
        json_triggered_ = false;
        diff_triggered_ = false;
        json_struct_ = false;
        prev_bs_ = false;
        pending_bs_n_ = false;
        esc_quotes_ = 0;
        tail_len_ = 0;
        bytes_seen_ = 0;
        has_minus_ = false;
        has_plus_ = false;
        saw_hdr_minus_ = false;
        saw_hdr_plus_ = false;
        for (auto& ch : chunks_) ch.clear();
        raw_silence_.reset();
        line_silence_.reset();
        json_silence_.reset();
        diff_silence_.reset();
        last_match_ = 0;
        last_source_ = SuffixSource::None;
        total_proposed_ = 0;
        total_accepted_ = 0;
    }

    void set_shadow_codec(SuffixShadowCodec codec) noexcept { codec_ = codec; }
    void set_prompt_len(std::size_t n) noexcept { prompt_len_ = n; }

    void set_numeric_digit0(int32_t digit0) noexcept {
        if (digit0 < 0) {
            digit_ids_.fill(-1);
            has_digits_ = false;
            return;
        }
        for (int d = 0; d < 10; ++d) digit_ids_[static_cast<std::size_t>(d)] = digit0 + d;
        has_digits_ = true;
    }

    void set_numeric_digit_tokens(const int32_t ids[10]) noexcept {
        if (ids == nullptr) { digit_ids_.fill(-1); has_digits_ = false; return; }
        bool ok = true;
        for (int d = 0; d < 10; ++d) {
            digit_ids_[static_cast<std::size_t>(d)] = ids[d];
            if (ids[d] < 0) ok = false;
        }
        has_digits_ = ok;
    }

    void seed_prediction(const int32_t* tokens, std::size_t n) {
        if (tokens == nullptr || n == 0) return;
        append(tokens, n);
        const int32_t sentinel = suffix_detail::kSamSentinel;
        append(&sentinel, 1);
    }

    void append(const int32_t* tokens, std::size_t n) {
        if (tokens == nullptr || n == 0) return;
        const std::size_t base = hist_.size();
        hist_.insert(hist_.end(), tokens, tokens + n);
        sam_.append_batch(tokens, n, base);
    }

    void append(int32_t token) { append(&token, 1); }

    void observe(int proposed, int accepted, SuffixSource src_override = SuffixSource::None) noexcept {
        if (proposed <= 0) return;
        total_proposed_ += proposed;
        total_accepted_ += accepted;
        const SuffixSource src = (src_override != SuffixSource::None) ? src_override : last_source_;
        switch (src) {
            case SuffixSource::SamRaw:         raw_silence_.observe(proposed, accepted); break;
            case SuffixSource::LineCodeShadow: line_silence_.observe(proposed, accepted); break;
            case SuffixSource::JsonShadow:     json_silence_.observe(proposed, accepted); break;
            case SuffixSource::DiffShadow:     diff_silence_.observe(proposed, accepted); break;
            default: break;
        }
    }

    /// Multi-branch 128K Incremental SAM + numeric + lazy shadow query at end of history.
    bool propose_sam(int max_k, SamProposal& out) {
        return propose_sam_impl(nullptr, 0, max_k, out, true);
    }

    /// Chained multi-branch query for history followed by `extra[0..n_extra-1]` without mutating state.
    bool propose_after_sam(const int32_t* extra, int n_extra, int max_k, SamProposal& out) {
        return propose_sam_impl(extra, n_extra, max_k, out, false);
    }

    /// Flat top-branch proposal API (drop-in replacement for SuffixLookupDrafter::propose).
    int propose(int max_k, int32_t* out) {
        last_match_ = 0;
        last_source_ = SuffixSource::None;
        if (out == nullptr || max_k <= 0) return 0;
        SamProposal prop{};
        if (!propose_sam(max_k, prop) || prop.n_branches <= 0) return 0;
        const int n = std::min(max_k, static_cast<int>(prop.branches[0].cont_len));
        for (int i = 0; i < n; ++i) out[i] = prop.branches[0].cont_toks[i];
        last_match_ = prop.match_len;
        last_source_ = prop.source;
        return n;
    }

    /// Flat chained proposal API (drop-in replacement for SuffixLookupDrafter::propose_after).
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                      int* match_len_out = nullptr, SuffixSource* src_out = nullptr) {
        if (match_len_out) *match_len_out = 0;
        if (src_out) *src_out = SuffixSource::None;
        if (out == nullptr || max_k <= 0) return 0;
        SamProposal prop{};
        if (!propose_after_sam(extra, n_extra, max_k, prop) || prop.n_branches <= 0) return 0;
        const int n = std::min(max_k, static_cast<int>(prop.branches[0].cont_len));
        for (int i = 0; i < n; ++i) out[i] = prop.branches[0].cont_toks[i];
        if (match_len_out) *match_len_out = prop.match_len;
        if (src_out) *src_out = prop.source;
        return n;
    }

    int last_match() const noexcept { return last_match_; }
    SuffixSource last_source() const noexcept { return last_source_; }
    std::size_t size() const noexcept { return hist_.size(); }
    std::size_t sam_state_count() const noexcept { return sam_.state_count(); }
    std::size_t sam_memory_bytes() const noexcept { return sam_.memory_bytes(); }
    long total_proposed() const noexcept { return total_proposed_; }
    long total_accepted() const noexcept { return total_accepted_; }

private:
    struct ShadowChunk {
        bool decoded = false;
        bool line_checked = false;
        bool line_found = false;
        bool line_built = false;
        bool json_built = false;
        bool diff_built = false;
        std::string raw;
        std::string stripped;
        ShadowSam line_sam;
        ShadowSam json_sam;
        ShadowSam diff_sam;

        void clear() {
            decoded = line_checked = line_found = line_built = json_built = diff_built = false;
            raw.clear();
            stripped.clear();
            line_sam.clear();
            json_sam.clear();
            diff_sam.clear();
        }
    };

    std::size_t num_chunks(std::size_t n_avail) const noexcept {
        if (n_avail == 0) return 0;
        const std::size_t need = (n_avail + suffix_detail::kShadowChunkTokens - 1u) /
                                 suffix_detail::kShadowChunkTokens;
        return std::min<std::size_t>(suffix_detail::kShadowMaxChunks, std::max<std::size_t>(1u, need));
    }

    bool chunk_bounds(std::size_t n_avail, std::size_t c, std::size_t& lo, std::size_t& hi) const noexcept {
        if (n_avail == 0 || c >= suffix_detail::kShadowMaxChunks) return false;
        const std::size_t back = c * suffix_detail::kShadowChunkTokens;
        if (back >= n_avail) return false;
        const std::size_t base_hi = n_avail - back;
        hi = (c == 0) ? n_avail : std::min(n_avail, base_hi + suffix_detail::kShadowChunkOverlap);
        lo = (base_hi > suffix_detail::kShadowChunkTokens) ? (base_hi - suffix_detail::kShadowChunkTokens) : 0u;
        return hi > lo;
    }

    bool ensure_chunk_decoded(std::size_t c) {
        ShadowChunk& ch = chunks_[c];
        if (ch.decoded) return !ch.raw.empty();
        ch.decoded = true;
        if (codec_.decode == nullptr || prompt_len_ == 0) return false;
        const std::size_t n_avail = std::min(prompt_len_, hist_.size());
        std::size_t lo = 0, hi = 0;
        if (!chunk_bounds(n_avail, c, lo, hi)) return false;
        if (!codec_.decode(codec_.ctx, hist_.data() + lo, hi - lo, ch.raw)) {
            ch.raw.clear();
            return false;
        }
        if (!ch.raw.empty()) {
            (void) suffix_strip_line_numbers(ch.raw, ch.stripped);
            ch.line_checked = true;
            ch.line_found = !ch.stripped.empty();
        }
        return !ch.raw.empty();
    }

    bool ensure_chunk_line_checked(std::size_t c) {
        ShadowChunk& ch = chunks_[c];
        if (ch.line_checked) return ch.line_found;
        if (codec_.piece == nullptr) {
            return ensure_chunk_decoded(c) && ch.line_found;
        }
        ch.line_checked = true;
        if (prompt_len_ == 0) return false;
        const std::size_t n_avail = std::min(prompt_len_, hist_.size());
        std::size_t lo = 0, hi = 0;
        if (!chunk_bounds(n_avail, c, lo, hi)) return false;
        char line_buf[128]{};
        std::size_t line_len = 0;
        bool line_payload = false, has_prev = false, found = false;
        int64_t prev_num = 0;
        int prev_delim = 0, run_len = 0, run_payload = 0;
        auto flush_line = [&]() {
            if (found) return;
            int64_t num = 0;
            int delim = 0;
            std::size_t boff = 0;
            bool sp = false;
            if (suffix_detail::parse_line_num_prefix(line_buf, line_len, num, delim, boff, sp)) {
                const std::size_t coff = boff + (sp ? 1u : 0u);
                const bool pay = line_payload ||
                    (coff < line_len && suffix_detail::line_has_code_payload(line_buf + coff, line_len - coff));
                if (has_prev && delim == prev_delim && num == prev_num + 1) {
                    ++run_len;
                    if (pay) ++run_payload;
                } else {
                    run_len = 1;
                    run_payload = pay ? 1 : 0;
                }
                has_prev = true; prev_num = num; prev_delim = delim;
                if (run_len >= 5 && run_payload >= 2) found = true;
            } else {
                has_prev = false; run_len = 0; run_payload = 0;
            }
            line_len = 0;
            line_payload = false;
        };
        auto push_byte = [&](char b) {
            if (found) return;
            if (b == '\n') { flush_line(); return; }
            if (b == '\r') return;
            if (line_len < sizeof(line_buf)) line_buf[line_len++] = b;
            else if (!line_payload && b != ' ' && b != '\t' && !(b >= '0' && b <= '9')) line_payload = true;
        };
        for (std::size_t i = lo; i < hi && !found; ++i) {
            const char* data = nullptr;
            std::size_t len = 0;
            if (!codec_.piece(codec_.ctx, hist_[i], &data, &len) || data == nullptr) continue;
            for (std::size_t j = 0; j < len && !found; ++j) {
                const uint8_t b0 = static_cast<uint8_t>(data[j]);
                if ((b0 & 0xE0u) == 0xC0u && j + 1 < len) {
                    const uint8_t b1 = static_cast<uint8_t>(data[j + 1]);
                    if ((b1 & 0xC0u) == 0x80u) {
                        const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                        const int byte = suffix_detail::gpt2_cp_to_byte(cp);
                        if (byte >= 0) { push_byte(static_cast<char>(byte)); ++j; continue; }
                    }
                }
                push_byte(static_cast<char>(b0));
            }
        }
        flush_line();
        ch.line_found = found;
        return found;
    }

    void ensure_line_chunk_built(std::size_t c) {
        ShadowChunk& ch = chunks_[c];
        if (ch.line_built) return;
        ch.line_built = true;
        if (codec_.encode == nullptr || !ensure_chunk_line_checked(c)) return;
        if (!ensure_chunk_decoded(c) || ch.stripped.empty()) return;
        std::vector<int32_t> toks;
        if (codec_.encode(codec_.ctx, ch.stripped.data(), ch.stripped.size(), toks) && toks.size() >= 2) {
            ch.line_sam.build(std::move(toks), true);
        }
    }

    void ensure_json_chunk_built(std::size_t c) {
        ShadowChunk& ch = chunks_[c];
        if (ch.json_built) return;
        ch.json_built = true;
        if (codec_.encode == nullptr || !ensure_chunk_decoded(c)) return;
        std::vector<int32_t> combined;
        const std::string esc = suffix_json_escape(ch.raw);
        if (esc.size() != ch.raw.size()) {
            std::vector<int32_t> toks;
            if (codec_.encode(codec_.ctx, esc.data(), esc.size(), toks) && toks.size() >= 2) {
                combined = std::move(toks);
            }
        }
        if (!ch.stripped.empty()) {
            const std::string esc_s = suffix_json_escape(ch.stripped);
            std::vector<int32_t> stoks;
            if (codec_.encode(codec_.ctx, esc_s.data(), esc_s.size(), stoks) && stoks.size() >= 2) {
                if (!combined.empty()) combined.push_back(suffix_detail::kSamSentinel);
                combined.insert(combined.end(), stoks.begin(), stoks.end());
            }
        }
        if (combined.size() >= 2) ch.json_sam.build(std::move(combined), true);
    }

    void ensure_diff_chunk_built(std::size_t c) {
        ShadowChunk& ch = chunks_[c];
        if (ch.diff_built) return;
        ch.diff_built = true;
        if (codec_.encode == nullptr || !ensure_chunk_decoded(c)) return;
        std::vector<int32_t> combined, part;
        auto add_pref = [&](const std::string& src) {
            for (const char pref : {' ', '-', '+'}) {
                const std::string view = suffix_detail::prefix_lines(src, pref);
                if (view.empty()) continue;
                part.clear();
                if (codec_.encode(codec_.ctx, view.data(), view.size(), part) && !part.empty()) {
                    if (!combined.empty()) combined.push_back(suffix_detail::kSamSentinel);
                    combined.insert(combined.end(), part.begin(), part.end());
                }
            }
        };
        add_pref(ch.raw);
        if (!ch.stripped.empty()) add_pref(ch.stripped);
        if (combined.size() >= 2) ch.diff_sam.build(std::move(combined), true);
    }

    void scan_reply_cues() {
        if (prompt_len_ == 0 || (codec_.piece == nullptr && codec_.decode == nullptr)) return;
        if (cue_scanned_ < prompt_len_) cue_scanned_ = prompt_len_;
        auto push_byte = [&](char c) {
            ++bytes_seen_;
            if (tail_len_ == 4) {
                tail_[0] = tail_[1]; tail_[1] = tail_[2]; tail_[2] = tail_[3];
                tail_[3] = c;
            } else {
                tail_[tail_len_++] = c;
            }
            if (!json_triggered_) {
                if (!json_struct_) {
                    if (tail_len_ >= 2 && (tail_[tail_len_ - 2] == '{' || tail_[tail_len_ - 2] == '[') &&
                        tail_[tail_len_ - 1] == '"') json_struct_ = true;
                    if (tail_len_ >= 3 && tail_[tail_len_ - 3] == '"' && tail_[tail_len_ - 2] == ':' &&
                        tail_[tail_len_ - 1] == '"') json_struct_ = true;
                    if (tail_len_ == 4 && tail_[0] == '"' && tail_[1] == ':' &&
                        (tail_[2] == ' ' || tail_[2] == '\t') && tail_[3] == '"') json_struct_ = true;
                }
                if (pending_bs_n_) {
                    pending_bs_n_ = false;
                    if (!(c >= 'a' && c <= 'z')) json_triggered_ = true;
                }
                if (prev_bs_) {
                    prev_bs_ = false;
                    if (c == 'n') {
                        if (json_struct_) json_triggered_ = true;
                        else pending_bs_n_ = true;
                    } else if (c == '"') {
                        if (json_struct_ || ++esc_quotes_ >= 2) json_triggered_ = true;
                    }
                } else if (c == '\\') {
                    prev_bs_ = true;
                }
            }
            if (!diff_triggered_) {
                if (tail_len_ >= 3) {
                    const char a = tail_[tail_len_ - 3], b = tail_[tail_len_ - 2], d = tail_[tail_len_ - 1];
                    if (a == '\n' && b == '-' && d != '-') { last_minus_byte_ = bytes_seen_ - 1u; has_minus_ = true; }
                    if (a == '\n' && b == '+' && d != '+') { last_plus_byte_ = bytes_seen_ - 1u; has_plus_ = true; }
                }
                if (tail_len_ == 4) {
                    if (tail_[0] == '@' && tail_[1] == '@' && tail_[2] == ' ' && tail_[3] == '-') diff_triggered_ = true;
                    if (tail_[0] == '-' && tail_[1] == '-' && tail_[2] == '-' && tail_[3] == ' ') saw_hdr_minus_ = true;
                    if (tail_[0] == '+' && tail_[1] == '+' && tail_[2] == '+' && tail_[3] == ' ') saw_hdr_plus_ = true;
                }
                if (saw_hdr_minus_ && saw_hdr_plus_) diff_triggered_ = true;
                if (has_minus_ && has_plus_) {
                    const uint32_t dist = (last_minus_byte_ > last_plus_byte_)
                        ? (last_minus_byte_ - last_plus_byte_) : (last_plus_byte_ - last_minus_byte_);
                    if (dist <= 256u) diff_triggered_ = true;
                }
            }
        };
        for (; cue_scanned_ < hist_.size(); ++cue_scanned_) {
            if (json_triggered_ && diff_triggered_) { cue_scanned_ = hist_.size(); break; }
            const int32_t tok = hist_[cue_scanned_];
            const char* data = nullptr;
            std::size_t len = 0;
            std::string tmp;
            if (codec_.piece != nullptr && codec_.piece(codec_.ctx, tok, &data, &len) && data != nullptr) {
                for (std::size_t i = 0; i < len; ++i) push_byte(data[i]);
            } else if (codec_.decode != nullptr && codec_.decode(codec_.ctx, &tok, 1, tmp)) {
                for (char ch : tmp) push_byte(ch);
            }
        }
    }

    bool propose_sam_impl(const int32_t* extra, int n_extra, int max_k, SamProposal& out, bool tick_silence) {
        out = {};
        if (max_k <= 0) return false;
        const int cap = std::min(max_k, kMaxDraftTokens);

        // 1. Numeric progression extrapolation (takes priority when it produces >= 2 tokens on a pattern).
        if (has_digits_ && n_extra == 0) {
            int32_t nbuf[kMaxDraftTokens];
            const int nk = numeric_progression_draft_table(hist_, digit_ids_.data(), cap, nbuf);
            if (nk > 0) {
                out.match_len = max_match_;
                out.occ_count = 3;
                out.hist_len = static_cast<uint32_t>(hist_.size());
                out.source = SuffixSource::Numeric;
                out.n_branches = 1;
                SamBranch& br = out.branches[0];
                br.next_tok = nbuf[0];
                br.cont_len = nk;
                for (int i = 0; i < nk; ++i) {
                    br.cont_toks[i] = nbuf[i];
                    br.step_prob[i] = 0.94f;
                }
                return true;
            }
        }

        // 2. Raw 128K Incremental Suffix Automaton query.
        SamProposal raw_prop{};
        bool have_raw = false;
        if (!(tick_silence && raw_silence_.check_and_tick())) {
            have_raw = sam_.query(hist_, extra, n_extra, min_match_, cap, raw_prop);
        }

        // 3. Lazy reverse-chunked 128K shadow indices (line-stripped code, JSON-escaped, unified diff).
        SamProposal shadow_prop{};
        bool have_shadow = false;
        if (prompt_len_ > 0 && codec_.encode != nullptr && codec_.decode != nullptr) {
            if (tick_silence) scan_reply_cues();
            const std::size_t n_avail = std::min(prompt_len_, hist_.size());
            const std::size_t nc = num_chunks(n_avail);

            auto try_shadow = [&](SuffixSource src, SuffixSilenceTracker& sil, auto build_fn, auto get_sam) {
                if (tick_silence && sil.check_and_tick()) return;
                int best_len = have_shadow ? shadow_prop.match_len : 0;
                const ShadowSam* best_sam = nullptr;
                std::size_t best_pos = 0;
                for (std::size_t c = 0; c < nc; ++c) {
                    build_fn(c);
                    const ShadowSam& s = get_sam(chunks_[c]);
                    if (s.empty()) continue;
                    const auto m = s.match(hist_, extra, n_extra, min_match_, max_match_);
                    if (m.len > best_len) {
                        best_len = m.len;
                        best_sam = &s;
                        best_pos = m.cont_pos;
                        if (best_len >= max_match_) break;
                    }
                }
                if (best_sam != nullptr) {
                    SamProposal sp{};
                    const int nk = best_sam->emit(best_pos, cap, sp.branches[0].cont_toks);
                    if (nk > 0) {
                        sp.match_len = best_len;
                        sp.occ_count = 1;
                        sp.hist_len = static_cast<uint32_t>(hist_.size());
                        sp.source = src;
                        sp.n_branches = 1;
                        sp.branches[0].next_tok = sp.branches[0].cont_toks[0];
                        sp.branches[0].cont_len = nk;
                        for (int i = 0; i < nk; ++i) {
                            sp.branches[0].step_prob[i] = sam_calibrate_step_prob(best_len + i, 1u, 1u);
                        }
                        shadow_prop = sp;
                        have_shadow = true;
                    }
                }
            };

            try_shadow(SuffixSource::LineCodeShadow, line_silence_,
                       [&](std::size_t c) { ensure_line_chunk_built(c); },
                       [](const ShadowChunk& ch) -> const ShadowSam& { return ch.line_sam; });
            if (json_triggered_) {
                try_shadow(SuffixSource::JsonShadow, json_silence_,
                           [&](std::size_t c) { ensure_json_chunk_built(c); },
                           [](const ShadowChunk& ch) -> const ShadowSam& { return ch.json_sam; });
            }
            if (diff_triggered_) {
                try_shadow(SuffixSource::DiffShadow, diff_silence_,
                           [&](std::size_t c) { ensure_diff_chunk_built(c); },
                           [](const ShadowChunk& ch) -> const ShadowSam& { return ch.diff_sam; });
            }
        }

        if (have_raw && have_shadow) {
            out = (shadow_prop.match_len > raw_prop.match_len) ? shadow_prop : raw_prop;
            return true;
        }
        if (have_raw) { out = raw_prop; return true; }
        if (have_shadow) { out = shadow_prop; return true; }
        return false;
    }

    int min_match_ = 3;
    int max_match_ = 32;
    std::vector<int32_t> hist_;
    IncrementalSam sam_;
    SuffixShadowCodec codec_{};
    std::array<int32_t, 10> digit_ids_{};
    bool has_digits_ = false;
    std::size_t prompt_len_ = 0;
    std::size_t cue_scanned_ = 0;
    std::array<ShadowChunk, suffix_detail::kShadowMaxChunks> chunks_{};

    // Cue detector state (JSON escape & unified diff)
    bool json_triggered_ = false;
    bool diff_triggered_ = false;
    bool json_struct_ = false;
    bool prev_bs_ = false;
    bool pending_bs_n_ = false;
    int esc_quotes_ = 0;
    char tail_[4]{};
    int tail_len_ = 0;
    uint32_t bytes_seen_ = 0;
    uint32_t last_minus_byte_ = 0;
    uint32_t last_plus_byte_ = 0;
    bool has_minus_ = false;
    bool has_plus_ = false;
    bool saw_hdr_minus_ = false;
    bool saw_hdr_plus_ = false;

    SuffixSilenceTracker raw_silence_{};
    SuffixSilenceTracker line_silence_{};
    SuffixSilenceTracker json_silence_{};
    SuffixSilenceTracker diff_silence_{};

    int last_match_ = 0;
    SuffixSource last_source_ = SuffixSource::None;
    long total_proposed_ = 0;
    long total_accepted_ = 0;
};

}  // namespace strata::hy4_flash
