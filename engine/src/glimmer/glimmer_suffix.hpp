#pragma once
// engine/src/glimmer/glimmer_suffix.hpp
// Lossless SuffixDrafter (128K Incremental Suffix Automaton + lazy JSON/Diff/Line-number
// shadow views) and exact SplitMix64 Exponential-Race helper for Muse-Glimmer DFlash-2.
//
// Strictly opt-in via GLIMMER_SUFFIX=1 (and GLIMMER_SPEC_MODE=ze for T>0 exact lossless).
// Zero extra VRAM, zero extra GPU kernels, zero external dependencies, C++17/C++20 clean.
// Shadow views stay completely dormant (zero decode/encode calls) unless a ShadowCodec is
// bound AND a structural cue is detected in the reply.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(0, 1) in (2^-53, 1.0).
inline double exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) noexcept {
    uint64_t z = seed + abs_pos * 0x9e3779b97f4a7c15ULL +
                 static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const uint64_t mant = (z >> 11) | 1ULL;
    return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

// Exact Exponential-Race draw over filtered probability distribution (id, p).
// Preserves target marginal distribution exactly: Pr[argmax_i ln(U_i)/p_i == j] == p_j.
inline int32_t exp_race_draw(const std::vector<std::pair<int32_t, float>>& dist,
                             uint64_t seed, uint64_t abs_pos, float* out_p = nullptr) noexcept {
    if (dist.empty()) {
        if (out_p) *out_p = 0.0f;
        return 0;
    }
    int32_t best_id = dist[0].first;
    float best_p = dist[0].second;
    double best_sc = -1e300;
    for (const auto& [id, p] : dist) {
        if (p <= 0.0f) continue;
        const double u = exp_race_u(seed, abs_pos, static_cast<uint32_t>(id));
        const double sc = std::log(u) / static_cast<double>(p);
        if (sc > best_sc) {
            best_sc = sc;
            best_id = id;
            best_p = p;
        }
    }
    if (out_p) *out_p = best_p;
    return best_id;
}

// Optional tokenizer callbacks enabling lazy JSON-escaped, unified-diff, and
// line-number-stripped shadow views. All callbacks are nullable.
struct ShadowCodec {
    void* ctx = nullptr;
    bool (*piece)(void* ctx, int32_t id, const char** data, size_t* len) = nullptr;
    bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
    bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

namespace detail {

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

inline std::string json_escape_body(const std::string& raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    for (unsigned char c : raw) {
        switch (c) {
        case '"': out.append("\\\""); break;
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

inline std::string prefix_all_lines(const std::string& raw, char prefix) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 4);
    bool at_sol = true;
    for (char c : raw) {
        if (at_sol) {
            out.push_back(prefix);
            at_sol = false;
        }
        out.push_back(c);
        if (c == '\n') at_sol = true;
    }
    return out;
}

inline bool parse_line_num_prefix(const char* s, size_t len, int64_t& num_out, int& delim_out,
                                  size_t& body_off_out, bool& space_after_out) noexcept {
    size_t i = 0;
    while (i < len && i < 8 && s[i] == ' ') ++i;
    const size_t d0 = i;
    while (i < len && i - d0 < 7 && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == d0) return false;
    if (i - d0 > 1 && s[d0] == '0') return false;
    int64_t val = 0;
    for (size_t k = d0; k < i; ++k) val = val * 10 + (s[k] - '0');
    if (val < 1 || i >= len) return false;
    space_after_out = false;
    const uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 == '\t') {
        num_out = val;
        delim_out = 1;
        body_off_out = i + 1;
        return true;
    }
    if (c0 == 0xE2u && i + 2 < len &&
        static_cast<uint8_t>(s[i + 1]) == 0x86u &&
        static_cast<uint8_t>(s[i + 2]) == 0x92u) {
        num_out = val;
        delim_out = 2;
        body_off_out = i + 3;
        return true;
    }
    if (c0 == '|') {
        num_out = val;
        delim_out = 3;
        body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    if (c0 == ':') {
        if (i + 1 < len && s[i + 1] >= '0' && s[i + 1] <= '9') return false;
        num_out = val;
        delim_out = 4;
        body_off_out = i + 1;
        space_after_out = (body_off_out < len && s[body_off_out] == ' ');
        return true;
    }
    return false;
}

inline bool line_has_payload(const char* s, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c >= '0' && c <= '9') continue;
        return true;
    }
    return false;
}

inline bool strip_line_numbers(const std::string& raw, std::string& out) {
    out.clear();
    if (raw.empty()) return false;
    struct LineInfo {
        size_t s = 0;
        size_t e = 0;
        size_t body_off = 0;
        int64_t num = 0;
        int delim = 0;
        bool valid = false;
        bool space_after = false;
        bool has_payload = false;
    };
    std::vector<LineInfo> lines;
    lines.reserve(64);
    for (size_t i = 0; i < raw.size();) {
        size_t j = i;
        while (j < raw.size() && raw[j] != '\n') ++j;
        const size_t e_no_nl = (j > i && raw[j - 1] == '\r') ? (j - 1) : j;
        const size_t next = (j < raw.size()) ? (j + 1) : j;
        LineInfo li;
        li.s = i;
        li.e = next;
        if (parse_line_num_prefix(raw.data() + i, e_no_nl - i,
                                  li.num, li.delim, li.body_off, li.space_after)) {
            li.valid = true;
            const size_t c_off = li.body_off + (li.space_after ? 1u : 0u);
            if (i + c_off < e_no_nl) {
                li.has_payload = line_has_payload(raw.data() + i + c_off, e_no_nl - (i + c_off));
            }
        }
        lines.push_back(li);
        i = next;
    }
    bool any = false;
    for (size_t i = 0; i < lines.size();) {
        if (!lines[i].valid) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < lines.size() && lines[j].valid &&
               lines[j].delim == lines[j - 1].delim &&
               lines[j].num == lines[j - 1].num + 1) {
            ++j;
        }
        if (j - i >= 5) {
            int payload_n = 0;
            bool all_space_after = (lines[i].delim == 3 || lines[i].delim == 4);
            for (size_t k = i; k < j; ++k) {
                if (lines[k].has_payload) ++payload_n;
                const size_t line_end_no_nl = (lines[k].e > lines[k].s && raw[lines[k].e - 1] == '\n')
                    ? ((lines[k].e - 1 > lines[k].s && raw[lines[k].e - 2] == '\r')
                           ? lines[k].e - 2
                           : lines[k].e - 1)
                    : lines[k].e;
                if (lines[k].s + lines[k].body_off < line_end_no_nl && !lines[k].space_after) {
                    all_space_after = false;
                }
            }
            if (payload_n >= 2) {
                if (any) out.push_back('\n');
                for (size_t k = i; k < j; ++k) {
                    const size_t strip_n = lines[k].body_off +
                                           (all_space_after && lines[k].space_after ? 1u : 0u);
                    const size_t from = std::min(lines[k].s + strip_n, lines[k].e);
                    out.append(raw.data() + from, lines[k].e - from);
                }
                any = true;
            }
        }
        i = j;
    }
    return any && !out.empty();
}

struct LineNumPieceScanner {
    char line_buf[128]{};
    size_t line_len = 0;
    bool line_payload = false;
    bool has_prev = false;
    int64_t prev_num = 0;
    int prev_delim = 0;
    int run_len = 0;
    int run_payload = 0;
    bool found = false;

    void flush_line() noexcept {
        if (found) return;
        int64_t num = 0;
        int delim = 0;
        size_t boff = 0;
        bool sp = false;
        if (parse_line_num_prefix(line_buf, line_len, num, delim, boff, sp)) {
            const size_t coff = boff + (sp ? 1u : 0u);
            const bool payload = line_payload ||
                                 (coff < line_len && line_has_payload(line_buf + coff, line_len - coff));
            if (has_prev && delim == prev_delim && num == prev_num + 1) {
                ++run_len;
                if (payload) ++run_payload;
            } else {
                run_len = 1;
                run_payload = payload ? 1 : 0;
            }
            has_prev = true;
            prev_num = num;
            prev_delim = delim;
            if (run_len >= 5 && run_payload >= 2) found = true;
        } else {
            has_prev = false;
            run_len = 0;
            run_payload = 0;
        }
        line_len = 0;
        line_payload = false;
    }

    void push_byte(char c) noexcept {
        if (found) return;
        if (c == '\n') {
            flush_line();
            return;
        }
        if (c == '\r') return;
        if (line_len < sizeof(line_buf)) {
            line_buf[line_len++] = c;
        } else if (!line_payload) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc != ' ' && uc != '\t' && !(uc >= '0' && uc <= '9')) line_payload = true;
        }
    }

    void feed_piece(const char* data, size_t len) noexcept {
        if (found || !data || len == 0) return;
        for (size_t i = 0; i < len && !found; ++i) {
            const uint8_t b0 = static_cast<uint8_t>(data[i]);
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t'); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r'); ++i; continue; }
            }
            push_byte(static_cast<char>(b0));
        }
    }
};

struct JsonCueDetector {
    bool triggered = false;
    bool saw_struct = false;
    bool prev_bs = false;
    bool pending_bs_n = false;
    int esc_quotes = 0;
    char tail[4]{};
    int tail_len = 0;

    void reset() noexcept { *this = JsonCueDetector{}; }

    void push_byte(char c, bool struct_only) noexcept {
        if (triggered) return;
        if (tail_len == 4) {
            tail[0] = tail[1];
            tail[1] = tail[2];
            tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (!saw_struct) {
            if (tail_len >= 2 && (tail[tail_len - 2] == '{' || tail[tail_len - 2] == '[') &&
                tail[tail_len - 1] == '"') {
                saw_struct = true;
            }
            if (tail_len >= 3 && tail[tail_len - 3] == '"' &&
                tail[tail_len - 2] == ':' && tail[tail_len - 1] == '"') {
                saw_struct = true;
            }
            if (tail_len == 4 && tail[0] == '"' && tail[1] == ':' &&
                (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                saw_struct = true;
            }
        }
        if (struct_only) return;
        if (pending_bs_n) {
            pending_bs_n = false;
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_bs) {
            prev_bs = false;
            if (c == 'n') {
                if (saw_struct) { triggered = true; return; }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_struct || ++esc_quotes >= 2) { triggered = true; return; }
                return;
            }
        } else if (c == '\\') {
            prev_bs = true;
        }
    }

    void feed_piece(const char* data, size_t len, bool struct_only = false) noexcept {
        if (triggered || !data || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = static_cast<uint8_t>(data[i]);
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
                if (b1 == 0xA0u) { push_byte(' ', struct_only); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n', struct_only); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t', struct_only); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r', struct_only); ++i; continue; }
            }
            push_byte(static_cast<char>(b0), struct_only);
        }
    }
};

struct DiffCueDetector {
    static constexpr uint32_t kPairWindowBytes = 256;
    bool triggered = false;
    bool saw_hdr_minus = false;
    bool saw_hdr_plus = false;
    uint32_t bytes_seen = 0;
    uint32_t last_minus = 0;
    uint32_t last_plus = 0;
    bool has_minus = false;
    bool has_plus = false;
    char tail[4]{};
    int tail_len = 0;

    void reset() noexcept { *this = DiffCueDetector{}; }

    void push_byte(char c) noexcept {
        if (triggered) return;
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1];
            tail[1] = tail[2];
            tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 3) {
            const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
            if (a == '\n' && b == '-' && d != '-') { last_minus = bytes_seen - 1; has_minus = true; }
            if (a == '\n' && b == '+' && d != '+') { last_plus = bytes_seen - 1; has_plus = true; }
        }
        if (tail_len == 4) {
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') {
                triggered = true;
                return;
            }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') saw_hdr_minus = true;
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') saw_hdr_plus = true;
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus > last_plus) ? (last_minus - last_plus) : (last_plus - last_minus);
            if (dist <= kPairWindowBytes) triggered = true;
        }
    }

    void feed_piece(const char* data, size_t len) noexcept {
        if (triggered || !data || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = static_cast<uint8_t>(data[i]);
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
                if (b1 == 0x89u) { push_byte('\t'); ++i; continue; }
                if (b1 == 0x8Du) { push_byte('\r'); ++i; continue; }
            }
            push_byte(static_cast<char>(b0));
        }
    }
};

// Compact O(1)-amortized incremental suffix automaton.
// Stores 1 outgoing edge inline per state and spills multi-branch states into an
// open-addressed power-of-2 table. Tracks first_end, prev_end, and last_end per
// state so long-block queries (M=16, M=32, M=64) never lose earlier occurrences.
class CompactSam {
public:
    static constexpr uint32_t kNoPos = std::numeric_limits<uint32_t>::max();
    static constexpr int kMaxOnlineHops = 64;

    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t edge0_tok = -1;
        int32_t edge0_next = -1;
        int32_t head_edge = -1;
        uint32_t last_end = kNoPos;
        uint32_t prev_end = kNoPos;
        uint32_t first_end = kNoPos;
    };

    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    CompactSam() {
        init_table(1u << 12);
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

    bool empty() const noexcept { return pos_to_state_.empty(); }
    size_t state_count() const noexcept { return states_.size(); }
    size_t token_count() const noexcept { return pos_to_state_.size(); }

    size_t memory_bytes() const noexcept {
        return states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               pos_to_state_.capacity() * sizeof(int32_t) +
               first_ends_bytes();
    }

    void append_batch(const int32_t* tokens, size_t n, size_t max_tokens) {
        const size_t base = pos_to_state_.size();
        if (n == 0 || base >= max_tokens) return;
        const size_t take = std::min(n, max_tokens - base);
        const size_t final_n = base + take;
        if (states_.capacity() < final_n * 2 + 16) {
            states_.reserve(std::min<size_t>(max_tokens * 2 + 16, final_n * 2 + 64));
        }
        if (pos_to_state_.capacity() < final_n) {
            pos_to_state_.reserve(final_n);
        }
        if (take >= 64) {
            size_t want_edges = 1u << 12;
            while (want_edges < final_n * 2 && want_edges < (1u << 20)) want_edges <<= 1;
            if (edges_.size() < want_edges) rehash(want_edges);
            stats_dirty_ = true;
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], static_cast<uint32_t>(base + i), false);
            }
            finalize_stats();
        } else {
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], static_cast<uint32_t>(base + i), true);
            }
        }
    }

    void finalize_stats() {
        const size_t s_cnt = states_.size();
        const size_t n_tok = pos_to_state_.size();
        if (s_cnt <= 1 || n_tok == 0) {
            stats_dirty_ = false;
            return;
        }
        for (State& st : states_) {
            st.last_end = kNoPos;
            st.prev_end = kNoPos;
            st.first_end = kNoPos;
        }
        for (size_t p = 0; p < n_tok; ++p) {
            merge_pos(states_[static_cast<size_t>(pos_to_state_[p])], static_cast<uint32_t>(p));
        }
        cnt_.assign(n_tok + 1, 0);
        for (const State& st : states_) ++cnt_[static_cast<size_t>(st.len)];
        for (size_t i = 1; i <= n_tok; ++i) cnt_[i] += cnt_[i - 1];
        order_.resize(s_cnt);
        for (int32_t i = static_cast<int32_t>(s_cnt) - 1; i >= 0; --i) {
            order_[static_cast<size_t>(--cnt_[static_cast<size_t>(states_[static_cast<size_t>(i)].len)])] = i;
        }
        for (int32_t idx = static_cast<int32_t>(s_cnt) - 1; idx >= 1; --idx) {
            const State& su = states_[static_cast<size_t>(order_[static_cast<size_t>(idx)])];
            if (su.link >= 0) {
                State& sp = states_[static_cast<size_t>(su.link)];
                merge_pos(sp, su.last_end);
                merge_pos(sp, su.prev_end);
                merge_pos(sp, su.first_end);
            }
        }
        stats_dirty_ = false;
    }

    struct MatchResult {
        int end_pos = -1;
        int match_len = 0;
    };

    // Finds the longest proper suffix of the live history (ending at hist[n-1]) that occurs
    // strictly earlier with at least need_cont continuation tokens and non-overlapping tail.
    MatchResult match_self(size_t hist_len, int min_match, int need_cont) {
        if (stats_dirty_) finalize_stats();
        const size_t n = pos_to_state_.size();
        if (n != hist_len || n < static_cast<size_t>(min_match) + 1) return {};
        const int64_t live_end = static_cast<int64_t>(n) - 1;

        auto pick_end = [&](const State& st) -> int {
            const uint32_t cands[3] = {st.last_end, st.prev_end, st.first_end};
            for (uint32_t p : cands) {
                if (p == kNoPos) continue;
                const int64_t ep = static_cast<int64_t>(p);
                if (ep >= live_end) continue;
                if (live_end - ep < min_match) continue;
                if (ep + need_cont >= static_cast<int64_t>(n)) continue;
                return static_cast<int>(ep);
            }
            return -1;
        };

        int32_t v = states_[static_cast<size_t>(last_)].link;
        while (v > 0 && states_[static_cast<size_t>(v)].len >= min_match) {
            const State& sv = states_[static_cast<size_t>(v)];
            const int ep = pick_end(sv);
            if (ep >= 0) return {ep, sv.len};
            v = sv.link;
        }
        return {};
    }

    // Matches the tail of an external token sequence `hist` against this shadow automaton.
    // Returns the end position inside `shadow_toks` whose continuation does not cross `sentinel`.
    MatchResult match_external(const std::vector<int32_t>& hist,
                               const std::vector<int32_t>& shadow_toks,
                               int min_match, int need_cont, int32_t sentinel) {
        if (stats_dirty_) finalize_stats();
        const size_t sn = shadow_toks.size();
        if (sn < static_cast<size_t>(min_match) + static_cast<size_t>(need_cont) ||
            hist.size() < static_cast<size_t>(min_match)) {
            return {};
        }
        const size_t probe_len = std::min<size_t>(hist.size(), 256);
        const size_t start = hist.size() - probe_len;
        int32_t v = 0;
        int cur_len = 0;
        for (size_t i = start; i < hist.size(); ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[static_cast<size_t>(v)].link;
                cur_len = (v >= 0) ? states_[static_cast<size_t>(v)].len : 0;
                nx = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) {
                v = 0;
                cur_len = 0;
            } else {
                v = nx;
                ++cur_len;
            }
        }
        auto valid_cont = [&](uint32_t p) -> bool {
            if (p == kNoPos) return false;
            const size_t ep = static_cast<size_t>(p);
            if (ep + 1 + static_cast<size_t>(need_cont) > sn) return false;
            for (int i = 1; i <= need_cont; ++i) {
                if (shadow_toks[ep + static_cast<size_t>(i)] == sentinel) return false;
            }
            return true;
        };
        int eff_len = cur_len;
        while (v > 0 && eff_len >= min_match) {
            const State& sv = states_[static_cast<size_t>(v)];
            const uint32_t cands[3] = {sv.last_end, sv.prev_end, sv.first_end};
            for (uint32_t p : cands) {
                if (valid_cont(p)) return {static_cast<int>(p), eff_len};
            }
            v = sv.link;
            eff_len = (v > 0) ? states_[static_cast<size_t>(v)].len : 0;
        }
        return {};
    }

private:
    size_t first_ends_bytes() const noexcept {
        return cnt_.capacity() * sizeof(int32_t) + order_.capacity() * sizeof(int32_t);
    }

    static uint64_t edge_key(int32_t st, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 32) |
               static_cast<uint32_t>(tok);
    }

    static void merge_pos(State& dst, uint32_t pos) noexcept {
        if (pos == kNoPos) return;
        if (dst.first_end == kNoPos || pos < dst.first_end) dst.first_end = pos;
        if (dst.last_end == kNoPos) {
            dst.last_end = pos;
        } else if (pos > dst.last_end) {
            dst.prev_end = dst.last_end;
            dst.last_end = pos;
        } else if (pos < dst.last_end && (dst.prev_end == kNoPos || pos > dst.prev_end)) {
            dst.prev_end = pos;
        }
    }

    void init_table(size_t cap) {
        size_t c = 16;
        while (c < cap) c <<= 1;
        edges_.assign(c, Edge{});
        edge_mask_ = c - 1;
        edge_count_ = 0;
        used_slots_.clear();
    }

    void rehash(size_t new_cap) {
        size_t c = 16;
        while (c < new_cap) c <<= 1;
        std::vector<Edge> ntab(c, Edge{});
        const size_t nmask = c - 1;
        used_slots_.clear();
        for (State& s : states_) s.head_edge = -1;
        for (const Edge& e : edges_) {
            if (e.state < 0) continue;
            size_t idx = static_cast<size_t>(mix64(edge_key(e.state, e.tok))) & nmask;
            while (ntab[idx].state >= 0) idx = (idx + 1) & nmask;
            ntab[idx].state = e.state;
            ntab[idx].tok = e.tok;
            ntab[idx].next = e.next;
            ntab[idx].next_from_state = states_[static_cast<size_t>(e.state)].head_edge;
            states_[static_cast<size_t>(e.state)].head_edge = static_cast<int32_t>(idx);
            used_slots_.push_back(static_cast<uint32_t>(idx));
        }
        edges_.swap(ntab);
        edge_mask_ = nmask;
    }

    int32_t find_edge(int32_t st, int32_t tok) const noexcept {
        const State& s = states_[static_cast<size_t>(st)];
        if (s.edge0_next < 0) return -1;
        if (s.edge0_tok == tok) return s.edge0_next;
        if (s.head_edge < 0) return -1;
        size_t idx = static_cast<size_t>(mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        State& s = states_[static_cast<size_t>(st)];
        if (s.edge0_next < 0 || s.edge0_tok == tok) {
            s.edge0_tok = tok;
            s.edge0_next = target;
            return;
        }
        if ((edge_count_ + 1) * 5 >= edges_.size() * 3) {
            rehash(edges_.size() * 2);
        }
        size_t idx = static_cast<size_t>(mix64(edge_key(st, tok))) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[static_cast<size_t>(st)].head_edge;
        states_[static_cast<size_t>(st)].head_edge = static_cast<int32_t>(idx);
        used_slots_.push_back(static_cast<uint32_t>(idx));
        ++edge_count_;
    }

    void extend_one(int32_t tok, uint32_t pos, bool online_stats) {
        const int32_t cur = static_cast<int32_t>(states_.size());
        State st;
        st.len = states_[static_cast<size_t>(last_)].len + 1;
        st.last_end = pos;
        st.prev_end = kNoPos;
        st.first_end = pos;
        states_.push_back(st);
        pos_to_state_.push_back(cur);

        int32_t v = last_;
        while (v >= 0 && find_edge(v, tok) < 0) {
            set_edge(v, tok, cur);
            v = states_[static_cast<size_t>(v)].link;
        }
        if (v < 0) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t q = find_edge(v, tok);
            if (states_[static_cast<size_t>(v)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                State cst;
                cst.len = states_[static_cast<size_t>(v)].len + 1;
                cst.link = states_[static_cast<size_t>(q)].link;
                if (online_stats) {
                    cst.last_end = states_[static_cast<size_t>(q)].last_end;
                    cst.prev_end = states_[static_cast<size_t>(q)].prev_end;
                    cst.first_end = states_[static_cast<size_t>(q)].first_end;
                }
                states_.push_back(cst);
                if (states_[static_cast<size_t>(q)].edge0_next >= 0) {
                    states_[static_cast<size_t>(clone)].edge0_tok = states_[static_cast<size_t>(q)].edge0_tok;
                    states_[static_cast<size_t>(clone)].edge0_next = states_[static_cast<size_t>(q)].edge0_next;
                }
                if (states_[static_cast<size_t>(q)].head_edge >= 0) {
                    clone_tmp_.clear();
                    for (int32_t e = states_[static_cast<size_t>(q)].head_edge;
                         e >= 0;
                         e = edges_[static_cast<size_t>(e)].next_from_state) {
                        clone_tmp_.push_back({edges_[static_cast<size_t>(e)].tok,
                                              edges_[static_cast<size_t>(e)].next});
                    }
                    for (const auto& kv : clone_tmp_) {
                        set_edge(clone, kv.first, kv.second);
                    }
                }
                while (v >= 0 && find_edge(v, tok) == q) {
                    set_edge(v, tok, clone);
                    v = states_[static_cast<size_t>(v)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }
        last_ = cur;
        if (online_stats && !stats_dirty_) {
            int hops = 0;
            for (int32_t u = states_[static_cast<size_t>(cur)].link;
                 u >= 0 && hops < kMaxOnlineHops;
                 u = states_[static_cast<size_t>(u)].link, ++hops) {
                merge_pos(states_[static_cast<size_t>(u)], pos);
            }
        }
    }

    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<uint32_t> used_slots_;
    std::vector<int32_t> pos_to_state_;
    std::vector<int32_t> cnt_;
    std::vector<int32_t> order_;
    std::vector<std::pair<int32_t, int32_t>> clone_tmp_;
    size_t edge_mask_ = 0;
    size_t edge_count_ = 0;
    int32_t last_ = 0;
    bool stats_dirty_ = false;
};

struct ShadowView {
    bool built = false;
    std::vector<int32_t> tokens;
    CompactSam sam;

    void clear() {
        built = false;
        tokens.clear();
        sam.reset();
    }

    void build(std::vector<int32_t> toks, size_t max_tokens) {
        tokens = std::move(toks);
        sam.reset();
        if (tokens.size() >= 2) {
            sam.append_batch(tokens.data(), tokens.size(), max_tokens);
        }
        built = true;
    }

    size_t memory_bytes() const noexcept {
        return tokens.capacity() * sizeof(int32_t) + sam.memory_bytes();
    }
};

} // namespace detail

class SuffixDrafter {
public:
    static constexpr int kMinMatch = 4;
    static constexpr size_t kDefaultMaxTokens = 135168;
    static constexpr size_t kShadowMaxPromptTokens = 32768;
    static constexpr int32_t kShadowSentinel = std::numeric_limits<int32_t>::max();

    // Source codes returned by last_source().
    static constexpr int kSourceNone = 0;
    static constexpr int kSourceRawSam = 1;
    static constexpr int kSourceCursor = 2;
    static constexpr int kSourceJsonShadow = 3;
    static constexpr int kSourceDiffShadow = 4;
    static constexpr int kSourceLineShadow = 5;

    void set_max_tokens(size_t cap) noexcept { max_tokens_ = std::max<size_t>(cap, 16); }

    // Bind optional tokenizer callbacks for lazy JSON/Diff/Line-number shadow views.
    // Persists across reset().
    void set_shadow_codec(ShadowCodec codec) noexcept { codec_ = codec; }

    void reset(const std::vector<int32_t>& prompt, int32_t first_tok) {
        hist_.clear();
        raw_sam_.reset();
        raw_decoded_ = false;
        raw_prompt_text_.clear();
        stripped_prompt_text_.clear();
        line_checked_ = false;
        line_found_ = false;
        json_view_.clear();
        diff_view_.clear();
        line_view_.clear();
        json_cue_.reset();
        diff_cue_.reset();
        prompt_tail_checked_ = false;
        cue_scanned_ = 0;
        cursor_pos_ = -1;
        cursor_src_ = kSourceNone;
        cursor_locked_ = false;
        last_match_ = 0;
        last_source_ = kSourceNone;

        // Keep the most recent max_tokens_ tokens if prompt exceeds cap.
        const size_t total = prompt.size() + 1;
        const size_t keep_prompt = (total > max_tokens_) ? (max_tokens_ - 1) : prompt.size();
        const size_t skip = prompt.size() - keep_prompt;
        hist_.reserve(std::min(total + 2048, max_tokens_));
        hist_.insert(hist_.end(), prompt.begin() + static_cast<std::ptrdiff_t>(skip), prompt.end());
        prompt_len_ = keep_prompt;
        hist_.push_back(first_tok);
        raw_sam_.append_batch(hist_.data(), hist_.size(), max_tokens_);
        cue_scanned_ = prompt_len_;
    }

    // Caller invariant: pass n == accepted_n + 1 when from_suffix_hit is true (accepted_n drafts + 1 bonus token).
    void append_tokens(const int32_t* toks, int n, bool from_suffix_hit, int accepted_n) {
        if (from_suffix_hit && accepted_n >= kMinMatch && cursor_pos_ >= 0 && cursor_src_ != kSourceNone) {
            const int64_t next_pos = static_cast<int64_t>(cursor_pos_) + accepted_n + 1;
            const std::vector<int32_t>* src_buf = buffer_for_source(cursor_src_);
            if (src_buf && next_pos >= 0 && static_cast<size_t>(next_pos) < src_buf->size() &&
                (*src_buf)[static_cast<size_t>(next_pos)] != kShadowSentinel) {
                cursor_pos_ = static_cast<int>(next_pos);
                cursor_locked_ = true;
            } else {
                cursor_locked_ = false;
            }
        } else {
            cursor_locked_ = false;
        }
        if (n <= 0 || !toks) return;
        const size_t avail = (hist_.size() < max_tokens_) ? (max_tokens_ - hist_.size()) : 0;
        const size_t take = std::min(static_cast<size_t>(n), avail);
        if (take == 0) return;
        hist_.insert(hist_.end(), toks, toks + take);
        raw_sam_.append_batch(toks, take, max_tokens_);
    }

    // Propose block_size tokens: out[0] = anchor_tok, out[1..block_size-1] = suffix copy.
    // Supports arbitrary block_size (M=16, M=32, M=64, ...).
    // Returns true if an exact lossless suffix match is found.
    bool try_draft(int32_t anchor_tok, int block_size, std::vector<int32_t>& out) {
        last_match_ = 0;
        last_source_ = kSourceNone;
        if (block_size <= 0) {
            out.clear();
            return false;
        }
        const int need_cont = block_size - 1;
        const size_t n = hist_.size();
        if (n < static_cast<size_t>(kMinMatch) + 1 || hist_.back() != anchor_tok) {
            return false;
        }
        if (need_cont == 0) {
            out.resize(1);
            out[0] = anchor_tok;
            last_source_ = kSourceRawSam;
            return true;
        }

        // 1) Locked sequential cursor fast-path (works for raw SAM and active shadow views).
        if (cursor_locked_ && cursor_pos_ >= 0 && cursor_src_ != kSourceNone) {
            const std::vector<int32_t>* src_buf = buffer_for_source(cursor_src_);
            if (src_buf) {
                const size_t cp = static_cast<size_t>(cursor_pos_);
                const bool is_raw = (cursor_src_ == kSourceRawSam);
                const bool in_bounds = is_raw
                    ? (cp + static_cast<size_t>(need_cont) < n)
                    : (cp + static_cast<size_t>(need_cont) < src_buf->size());
                if (in_bounds && (*src_buf)[cp] == anchor_tok) {
                    bool ok_span = true;
                    if (!is_raw) {
                        for (int i = 1; i <= need_cont; ++i) {
                            if ((*src_buf)[cp + static_cast<size_t>(i)] == kShadowSentinel) {
                                ok_span = false;
                                break;
                            }
                        }
                    }
                    if (ok_span) {
                        emit_from(*src_buf, cp, anchor_tok, block_size, out);
                        last_match_ = kMinMatch;
                        last_source_ = kSourceCursor;
                        return true;
                    }
                }
            }
            cursor_locked_ = false;
        }

        // 2) Core 128K Incremental Suffix Automaton lookup over raw history.
        const auto raw_m = raw_sam_.match_self(n, kMinMatch, need_cont);
        int best_src = (raw_m.end_pos >= 0) ? kSourceRawSam : kSourceNone;
        int best_end = raw_m.end_pos;
        int best_len = raw_m.match_len;

        // 3) Lazy JSON / Unified-Diff / Line-number-stripped shadow view fallback.
        if (shadow_ready() && (best_src == kSourceNone || best_len < 12)) {
            scan_reply_cues();
            auto consider_shadow = [&](detail::ShadowView& view, int src) {
                if (!view.built || view.tokens.size() < static_cast<size_t>(kMinMatch) + static_cast<size_t>(need_cont)) {
                    return;
                }
                const auto sm = view.sam.match_external(hist_, view.tokens, kMinMatch, need_cont, kShadowSentinel);
                if (sm.end_pos >= 0 && sm.match_len > best_len) {
                    best_src = src;
                    best_end = sm.end_pos;
                    best_len = sm.match_len;
                }
            };

            if (json_cue_.triggered) {
                ensure_json_view();
                consider_shadow(json_view_, kSourceJsonShadow);
            }
            if (diff_cue_.triggered) {
                ensure_diff_view();
                consider_shadow(diff_view_, kSourceDiffShadow);
            }
            if (ensure_line_checked()) {
                ensure_line_view();
                consider_shadow(line_view_, kSourceLineShadow);
            }
        }

        if (best_src == kSourceNone || best_end < 0 || best_len < kMinMatch) {
            return false;
        }
        const std::vector<int32_t>* src_buf = buffer_for_source(best_src);
        if (!src_buf) return false;
        cursor_pos_ = best_end;
        cursor_src_ = best_src;
        emit_from(*src_buf, static_cast<size_t>(best_end), anchor_tok, block_size, out);
        last_match_ = best_len;
        last_source_ = best_src;
        return true;
    }

    int last_match() const noexcept { return last_match_; }
    int last_source() const noexcept { return last_source_; }
    size_t sam_state_count() const noexcept { return raw_sam_.state_count(); }
    size_t history_size() const noexcept { return hist_.size(); }

    size_t memory_bytes() const noexcept {
        return hist_.capacity() * sizeof(int32_t) +
               raw_sam_.memory_bytes() +
               raw_prompt_text_.capacity() +
               stripped_prompt_text_.capacity() +
               json_view_.memory_bytes() +
               diff_view_.memory_bytes() +
               line_view_.memory_bytes();
    }

private:
    static void emit_from(const std::vector<int32_t>& buf, size_t end_pos,
                          int32_t anchor_tok, int block_size, std::vector<int32_t>& out) {
        out.resize(static_cast<size_t>(block_size));
        out[0] = anchor_tok;
        for (int i = 1; i < block_size; ++i) {
            out[static_cast<size_t>(i)] = buf[end_pos + static_cast<size_t>(i)];
        }
    }

    bool shadow_ready() const noexcept {
        return codec_.decode != nullptr && codec_.encode != nullptr && prompt_len_ > 0 &&
               hist_.size() > prompt_len_;
    }

    const std::vector<int32_t>* buffer_for_source(int src) const noexcept {
        switch (src) {
        case kSourceRawSam: return &hist_;
        case kSourceJsonShadow: return &json_view_.tokens;
        case kSourceDiffShadow: return &diff_view_.tokens;
        case kSourceLineShadow: return &line_view_.tokens;
        default: return nullptr;
        }
    }

    void scan_token(int32_t tok, detail::JsonCueDetector& jc, detail::DiffCueDetector& dc) const {
        if (jc.triggered && dc.triggered) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec_.piece && codec_.piece(codec_.ctx, tok, &data, &len)) {
            if (!jc.triggered) jc.feed_piece(data, len, false);
            if (!dc.triggered) dc.feed_piece(data, len);
            return;
        }
        if (codec_.decode) {
            std::string tmp;
            if (codec_.decode(codec_.ctx, &tok, 1, tmp)) {
                if (!jc.triggered) jc.feed_piece(tmp.data(), tmp.size(), false);
                if (!dc.triggered) dc.feed_piece(tmp.data(), tmp.size());
            }
        }
    }

    void scan_reply_cues() {
        if (!prompt_tail_checked_) {
            prompt_tail_checked_ = true;
            const size_t pend = std::min(prompt_len_, hist_.size());
            const size_t pstart = (pend > 16) ? (pend - 16) : 0;
            for (size_t i = pstart; i < pend; ++i) {
                const char* data = nullptr;
                size_t len = 0;
                if (codec_.piece && codec_.piece(codec_.ctx, hist_[i], &data, &len)) {
                    json_cue_.feed_piece(data, len, true);
                } else if (codec_.decode) {
                    std::string tmp;
                    if (codec_.decode(codec_.ctx, &hist_[i], 1, tmp)) {
                        json_cue_.feed_piece(tmp.data(), tmp.size(), true);
                    }
                }
            }
        }
        if (cue_scanned_ < prompt_len_) cue_scanned_ = prompt_len_;
        while (cue_scanned_ < hist_.size()) {
            scan_token(hist_[cue_scanned_], json_cue_, diff_cue_);
            ++cue_scanned_;
        }
    }

    bool ensure_prompt_decoded() {
        if (raw_decoded_) return !raw_prompt_text_.empty();
        raw_decoded_ = true;
        if (!codec_.decode || prompt_len_ == 0) return false;
        const size_t n_avail = std::min(prompt_len_, hist_.size());
        const size_t lo = (n_avail > kShadowMaxPromptTokens) ? (n_avail - kShadowMaxPromptTokens) : 0;
        if (!codec_.decode(codec_.ctx, hist_.data() + lo, n_avail - lo, raw_prompt_text_)) {
            raw_prompt_text_.clear();
            return false;
        }
        if (!raw_prompt_text_.empty()) {
            (void)detail::strip_line_numbers(raw_prompt_text_, stripped_prompt_text_);
            line_checked_ = true;
            line_found_ = !stripped_prompt_text_.empty();
        }
        return !raw_prompt_text_.empty();
    }

    bool ensure_line_checked() {
        if (line_checked_) return line_found_;
        line_checked_ = true;
        if (!codec_.piece || prompt_len_ == 0) return false;
        const size_t n_avail = std::min(prompt_len_, hist_.size());
        const size_t lo = (n_avail > kShadowMaxPromptTokens) ? (n_avail - kShadowMaxPromptTokens) : 0;
        detail::LineNumPieceScanner sc;
        for (size_t i = lo; i < n_avail && !sc.found; ++i) {
            const char* data = nullptr;
            size_t len = 0;
            if (codec_.piece(codec_.ctx, hist_[i], &data, &len)) {
                sc.feed_piece(data, len);
            }
        }
        sc.flush_line();
        line_found_ = sc.found;
        return line_found_;
    }

    void ensure_json_view() {
        if (json_view_.built) return;
        if (!codec_.encode || !ensure_prompt_decoded()) {
            json_view_.built = true;
            return;
        }
        std::vector<int32_t> combined;
        auto append_escaped = [&](const std::string& src) {
            const std::string esc = detail::json_escape_body(src);
            if (esc.size() == src.size()) return;
            std::vector<int32_t> part;
            if (codec_.encode(codec_.ctx, esc.data(), esc.size(), part) && !part.empty()) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), part.begin(), part.end());
            }
        };
        append_escaped(raw_prompt_text_);
        if (!stripped_prompt_text_.empty()) append_escaped(stripped_prompt_text_);
        json_view_.build(std::move(combined), kShadowMaxPromptTokens * 2);
    }

    void ensure_diff_view() {
        if (diff_view_.built) return;
        if (!codec_.encode || !ensure_prompt_decoded()) {
            diff_view_.built = true;
            return;
        }
        std::vector<int32_t> combined;
        auto append_prefixed = [&](const std::string& src) {
            for (const char pref : {'+', ' ', '-'}) {
                const std::string view = detail::prefix_all_lines(src, pref);
                if (view.empty()) continue;
                std::vector<int32_t> part;
                if (codec_.encode(codec_.ctx, view.data(), view.size(), part) && !part.empty()) {
                    if (!combined.empty()) combined.push_back(kShadowSentinel);
                    combined.insert(combined.end(), part.begin(), part.end());
                }
            }
        };
        append_prefixed(raw_prompt_text_);
        if (!stripped_prompt_text_.empty()) append_prefixed(stripped_prompt_text_);
        diff_view_.build(std::move(combined), kShadowMaxPromptTokens * 4);
    }

    void ensure_line_view() {
        if (line_view_.built) return;
        if (!codec_.encode || !ensure_line_checked() || !ensure_prompt_decoded() ||
            stripped_prompt_text_.empty()) {
            line_view_.built = true;
            return;
        }
        std::vector<int32_t> toks;
        if (!codec_.encode(codec_.ctx, stripped_prompt_text_.data(), stripped_prompt_text_.size(), toks)) {
            toks.clear();
        }
        line_view_.build(std::move(toks), kShadowMaxPromptTokens);
    }

    size_t max_tokens_ = kDefaultMaxTokens;
    size_t prompt_len_ = 0;
    size_t cue_scanned_ = 0;
    bool prompt_tail_checked_ = false;
    bool raw_decoded_ = false;
    bool line_checked_ = false;
    bool line_found_ = false;

    ShadowCodec codec_{};
    detail::JsonCueDetector json_cue_{};
    detail::DiffCueDetector diff_cue_{};

    std::vector<int32_t> hist_;
    detail::CompactSam raw_sam_;
    std::string raw_prompt_text_;
    std::string stripped_prompt_text_;
    detail::ShadowView json_view_;
    detail::ShadowView diff_view_;
    detail::ShadowView line_view_;

    int cursor_pos_ = -1;
    int cursor_src_ = kSourceNone;
    bool cursor_locked_ = false;
    int last_match_ = 0;
    int last_source_ = kSourceNone;
};

} // namespace strata::glimmer
