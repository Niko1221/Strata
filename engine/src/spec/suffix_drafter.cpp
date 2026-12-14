// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Seg {
    int s, e;
    bool num;
};

// a column of numbers that is a polynomial (degree 0..3) of the row: the backward difference table at the last known sample, advanced one sample at a time
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;   // number index of the sample the table is at
    long long tab[4] = {0, 0, 0, 0};
    long long advance() {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

bool fit_column(const std::vector<long long>& v, ColFit& f) {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;   // samples needed so that the deg-th difference is confirmed twice
        if (t < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && lvl[deg][i] == lvl[deg][0];
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}
}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (d0 < 0 || n < 8 || max_k <= 0) return 0;
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());   // the first one may be cut by the window
    std::vector<int> ns;                             // segment index of every number
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;   // complete numbers: 0 .. kn-1
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[ns[i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i] = x;
    }
    // separator after number i (a full one for i <= m-2): the segment that follows it
    auto sep_len = [&](int i) { const Seg& g = segs[ns[i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[segs[ns[i] + 1].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {   // number index whose separator is the template of column c
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {false, false, false, false, false, false, false, false};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i)
                if (i % p == c) {
                    if (val[i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    v.push_back(val[i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
            }
        }
        auto number_at = [&](int idx, long long& x) {   // the predicted value of number idx (idx >= kn), advancing its column's table
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = std::to_string(x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[j] - '0') == h[g.s + j] - d0;
            if (!pre) continue;
            for (size_t j = lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();   // the partial separator after number m-1
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = std::to_string(x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[i];
        return k;
    }
    return 0;
}

namespace {

constexpr int32_t kShadowSentinel = std::numeric_limits<int32_t>::max();
constexpr size_t kShadowMaxPromptTokens = 32768;

std::string prefix_lines(const std::string& raw, char prefix) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) out.push_back(prefix);
    }
    return out;
}

// Compact linear-time Suffix Automaton over a shadow token sequence.
class ShadowSam {
public:
    struct Match {
        int len = 0;
        size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const { return tokens_.empty() || states_.empty(); }

    void build(std::vector<int32_t> tokens) {
        clear();
        if (tokens.size() < 2) return;
        tokens_ = std::move(tokens);
        const size_t N = tokens_.size();

        states_.reserve(N * 2 + 1);
        states_.push_back(State{});
        size_t ecap = 16;
        while (ecap < N * 6 + 16) ecap <<= 1;
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            const int32_t cur = (int32_t) states_.size();
            State st;
            st.len = states_[(size_t) last].len + 1;
            if (p + 1 < N && tokens_[p + 1] != kShadowSentinel) {
                st.last_valid_pos = (uint32_t) p;
                st.has_valid = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[(size_t) v].link;
            }
            if (v < 0) {
                states_[(size_t) cur].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                    states_[(size_t) cur].link = q;
                } else {
                    const int32_t clone = (int32_t) states_.size();
                    State cst;
                    cst.len = states_[(size_t) v].len + 1;
                    cst.link = states_[(size_t) q].link;
                    states_.push_back(cst);
                    // Copy outgoing edges of q to clone by scanning q's adjacency list.
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        set_edge(clone, edges_[(size_t) e].tok, edges_[(size_t) e].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[(size_t) v].link;
                    }
                    states_[(size_t) q].link = clone;
                    states_[(size_t) cur].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate rightmost valid continuation position up suffix links.
        std::vector<int32_t> cnt(N + 1, 0);
        for (const State& s : states_) ++cnt[(size_t) s.len];
        for (size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(states_.size());
        for (int32_t i = (int32_t) states_.size() - 1; i >= 0; --i) {
            order[(size_t) (--cnt[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) order.size() - 1; idx >= 0; --idx) {
            const int32_t u = order[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.has_valid && su.link >= 0) {
                State& sp = states_[(size_t) su.link];
                if (!sp.has_valid || su.last_valid_pos > sp.last_valid_pos) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.has_valid = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t>& hist, int min_match, int max_match) const {
        if (empty() || hist.empty() || max_match <= 0) return {};
        const size_t total = hist.size();
        const size_t L = std::min<size_t>(total, (size_t) max_match);
        int32_t v = 0;
        int cur_len = 0;
        for (size_t i = total - L; i < total; ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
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
        while (v > 0 && !states_[(size_t) v].has_valid) {
            v = states_[(size_t) v].link;
            cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
        }
        if (v > 0 && states_[(size_t) v].has_valid && cur_len >= min_match) {
            const size_t cont = (size_t) states_[(size_t) v].last_valid_pos + 1;
            if (cont < tokens_.size() && tokens_[cont] != kShadowSentinel) {
                return {cur_len, cont};
            }
        }
        return {};
    }

    int emit(size_t cont_pos, int max_k, int32_t* out) const {
        int k = 0;
        const size_t N = tokens_.size();
        for (size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == kShadowSentinel) break;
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
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    int32_t find_edge(int32_t st, int32_t tok) const {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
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
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    size_t edge_mask_ = 0;
};

struct SilenceTracker {
    static constexpr int kWindow = 8;
    static constexpr int kSilentRounds = 16;
    std::array<uint8_t, kWindow> ring{};
    int count = 0;
    int pos = 0;
    int silent_for = 0;

    void reset() { ring.fill(0); count = 0; pos = 0; silent_for = 0; }

    bool check_and_tick() {
        if (silent_for > 0) {
            --silent_for;
            return true;
        }
        return false;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        ring[(size_t) pos] = accepted > 0 ? 1u : 0u;
        pos = (pos + 1) % kWindow;
        if (count < kWindow) ++count;
        if (count == kWindow) {
            int hits = 0;
            for (uint8_t h : ring) hits += (int) h;
            if (hits == 0) {
                silent_for = kSilentRounds;
                ring.fill(0);
                count = 0;
                pos = 0;
            }
        }
    }
};

struct JsonCueState {
    bool triggered = false;
    bool saw_json_struct = false;
    bool prev_backslash = false;
    bool pending_bs_n = false;
    int esc_quote_count = 0;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_json_struct = false;
        prev_backslash = false;
        pending_bs_n = false;
        esc_quote_count = 0;
        tail_len = 0;
    }

    void push_byte(char c, bool struct_only) {
        if (triggered) return;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        // Detect JSON string-value framing: {" or [" or ":" or ": " (strictly immune to prose ": $..." or LaTeX).
        if (!saw_json_struct) {
            if (tail_len >= 2) {
                const char a = tail[tail_len - 2], b = tail[tail_len - 1];
                if ((a == '{' || a == '[') && b == '"') saw_json_struct = true;
            }
            if (tail_len >= 3) {
                const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
                if (a == '"' && b == ':' && d == '"') saw_json_struct = true;
            }
            if (tail_len == 4) {
                if (tail[0] == '"' && tail[1] == ':' && (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                    saw_json_struct = true;
                }
            }
        }
        if (struct_only) return;

        if (pending_bs_n) {
            pending_bs_n = false;
            // Without JSON framing, reject LaTeX macros (\nabla, \neq, \nu, \not, \norm, \newline, \neg, \ni, ...).
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_backslash) {
            // Reset unconditionally so double-backslash (e.g. LaTeX \\ line breaks or JSON \\n) never leaks.
            prev_backslash = false;
            if (c == 'n') {
                if (saw_json_struct) { triggered = true; return; }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_json_struct || ++esc_quote_count >= 2) { triggered = true; return; }
                return;
            }
        } else if (c == '\\') {
            prev_backslash = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n').
    void feed_piece(const char* data, size_t len, bool struct_only = false) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' ', struct_only); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n', struct_only); ++i; continue; }
            }
            push_byte((char) b0, struct_only);
        }
    }
};

struct DiffCueState {
    static constexpr uint32_t kPairWindowBytes = 256;
    bool triggered = false;
    bool saw_hdr_minus = false;
    bool saw_hdr_plus = false;
    uint32_t bytes_seen = 0;
    uint32_t last_minus_byte = 0;
    uint32_t last_plus_byte = 0;
    bool has_minus = false;
    bool has_plus = false;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_hdr_minus = false;
        saw_hdr_plus = false;
        bytes_seen = 0;
        last_minus_byte = 0;
        last_plus_byte = 0;
        has_minus = false;
        has_plus = false;
        tail_len = 0;
    }

    void push_byte(char c) {
        if (triggered) return;
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 2) {
            const char a = tail[tail_len - 2], b = tail[tail_len - 1];
            if (a == '\n' && b == '-') { last_minus_byte = bytes_seen; has_minus = true; }
            if (a == '\n' && b == '+') { last_plus_byte = bytes_seen; has_plus = true; }
        }
        if (tail_len == 4) {
            // Standard unified diff hunk header ("@@ -") or file headers ("--- " + "+++ ").
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') { triggered = true; return; }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') saw_hdr_minus = true;
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') saw_hdr_plus = true;
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus_byte > last_plus_byte)
                ? (last_minus_byte - last_plus_byte) : (last_plus_byte - last_minus_byte);
            if (dist <= kPairWindowBytes) triggered = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n').
    void feed_piece(const char* data, size_t len) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
            }
            push_byte((char) b0);
        }
    }
};

}  // namespace


std::string shadow_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static const char kHex[] = "0123456789abcdef";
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
                out.push_back((char) c);
            }
            break;
        }
    }
    return out;
}

struct SuffixDrafter::ShadowState {
    ShadowCodec codec{};
    size_t prompt_len = 0;
    size_t cue_scanned = 0;
    bool prompt_tail_checked = false;

    JsonCueState json_cue;
    DiffCueState diff_cue;
    bool json_built = false;
    bool diff_built = false;
    ShadowSam json_sam;
    ShadowSam diff_sam;
    SilenceTracker json_silence;
    SilenceTracker diff_silence;

    bool prompt_decoded = false;
    std::string prompt_raw;

    void reset_session() {
        prompt_len = 0;
        cue_scanned = 0;
        prompt_tail_checked = false;
        json_cue.reset();
        diff_cue.reset();
        json_built = false;
        diff_built = false;
        json_sam.clear();
        diff_sam.clear();
        json_silence.reset();
        diff_silence.reset();
        prompt_decoded = false;
        prompt_raw.clear();
    }

    bool ensure_prompt_decoded(const std::vector<int32_t>& hist) {
        if (prompt_decoded) return !prompt_raw.empty();
        prompt_decoded = true;
        if (codec.decode == nullptr || prompt_len == 0) return false;
        const size_t n_avail = std::min(prompt_len, hist.size());
        const size_t start = n_avail > kShadowMaxPromptTokens ? (n_avail - kShadowMaxPromptTokens) : 0;
        if (!codec.decode(codec.ctx, hist.data() + start, n_avail - start, prompt_raw)) {
            prompt_raw.clear();
            return false;
        }
        return !prompt_raw.empty();
    }

    void ensure_json_built(const std::vector<int32_t>& hist) {
        if (json_built) return;
        json_built = true;
        if (codec.encode == nullptr || !ensure_prompt_decoded(hist)) return;
        const std::string escaped = shadow_json_escape(prompt_raw);
        if (escaped.size() == prompt_raw.size()) return;   // nothing escaped -> raw suffix already matches
        std::vector<int32_t> toks;
        if (codec.encode(codec.ctx, escaped.data(), escaped.size(), toks) && toks.size() >= 2) {
            json_sam.build(std::move(toks));
        }
    }

    void ensure_diff_built(const std::vector<int32_t>& hist) {
        if (diff_built) return;
        diff_built = true;
        if (codec.encode == nullptr || !ensure_prompt_decoded(hist)) return;
        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        for (const char pref : {' ', '-', '+'}) {
            const std::string view = prefix_lines(prompt_raw, pref);
            if (view.empty()) continue;
            part.clear();
            if (codec.encode(codec.ctx, view.data(), view.size(), part) && !part.empty()) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), part.begin(), part.end());
            }
        }
        if (combined.size() >= 2) diff_sam.build(std::move(combined));
    }

    void scan_prompt_tail_token(int32_t tok) {
        if (json_cue.saw_json_struct) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            json_cue.feed_piece(data, len, true);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) json_cue.feed_piece(tmp.data(), tmp.size(), true);
        }
    }

    void scan_token(int32_t tok, JsonCueState& jc, DiffCueState& dc) const {
        if (jc.triggered && dc.triggered) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            if (!jc.triggered) jc.feed_piece(data, len, false);
            if (!dc.triggered) dc.feed_piece(data, len);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) {
                if (!jc.triggered) jc.feed_piece(tmp.data(), tmp.size(), false);
                if (!dc.triggered) dc.feed_piece(tmp.data(), tmp.size());
            }
        }
    }
};

float sam_calibrate_first_prob(int match_len, uint32_t c_branch, uint32_t c_total,
                               uint32_t hist_len, uint32_t last_pos, bool is_dominant) {
    if (match_len < 2 || c_total == 0) return 0.0f;
    float pi = 0.16f;
    if (match_len == 2) pi = 0.16f;
    else if (match_len == 3) pi = 0.24f;
    else if (match_len == 4) pi = 0.44f;
    else if (match_len == 5) pi = 0.68f;
    else if (match_len == 6) pi = 0.82f;
    else if (match_len == 7) pi = 0.90f;
    else if (match_len == 8) pi = 0.95f;
    else pi = std::min(0.985f, 0.95f + 0.008f * (float) (match_len - 8));

    const float alpha0 = std::max(0.20f, 1.40f / (float) std::max(1, match_len - 1));
    const float prior_share = is_dominant ? 0.65f : 0.15f;
    const float q_dir = ((float) c_branch + alpha0 * prior_share) / ((float) c_total + alpha0);

    float mult_boost = 1.0f;
    if (c_branch >= 2 && c_branch == c_total) {
        mult_boost = (match_len <= 4) ? 1.20f : 1.08f;
    }

    const uint32_t dist = (hist_len > last_pos + 1u) ? (hist_len - 1u - last_pos) : 0u;
    const float rec_exp = std::exp(-(float) dist / 2048.0f);
    const float w_rec = (match_len >= 8)
        ? (0.96f + 0.05f * rec_exp)
        : ((match_len >= 6) ? (0.86f + 0.18f * rec_exp) : (0.80f + 0.26f * rec_exp));

    return std::clamp(pi * q_dir * mult_boost * w_rec, 0.04f, 0.988f);
}

float sam_calibrate_step_prob(int match_len, uint32_t c_step, uint32_t c_step_total) {
    float base = 0.56f;
    if (match_len <= 3) base = 0.56f;
    else if (match_len == 4) base = 0.67f;
    else if (match_len == 5) base = 0.77f;
    else if (match_len == 6) base = 0.84f;
    else if (match_len == 7) base = 0.89f;
    else if (match_len <= 9) base = 0.935f;
    else if (match_len <= 11) base = 0.95f;
    else if (match_len <= 15) base = 0.97f;
    else base = 0.984f;

    if (c_step_total == 0 || c_step >= c_step_total) {
        return base;
    }
    const float alpha = std::max(0.20f, 1.0f / (float) std::max(1, match_len - 2));
    const float q = ((float) c_step + 0.5f * alpha) / ((float) c_step_total + alpha);
    return std::clamp(base * q, 0.10f, 0.984f);
}

// Compact O(1)-amortized 128K Incremental Suffix Automaton (<= 270,336 states, ~14-20 MiB total).
// Stores 1 outgoing edge inline per state (avoiding hash-table probes on ~85% of states) and spills
// multi-branch states into a flat open-addressed hash table with per-state adjacency links.
struct SuffixDrafter::SamEngine {
    static constexpr uint32_t kNoPos = std::numeric_limits<uint32_t>::max();
    static constexpr int kMaxOnlinePropHops = 64;
    static constexpr int kMaxBranchScan = 64;

    struct State {
        int32_t  link       = -1;
        int32_t  len        = 0;
        int32_t  edge0_tok  = -1;
        int32_t  edge0_next = -1;
        int32_t  head_edge  = -1;
        uint32_t last_end   = kNoPos;
        uint32_t prev_end   = kNoPos;
        uint32_t occ_count  = 0;
    };  // 32 bytes

    struct Edge {
        int32_t state           = -1;
        int32_t tok             = 0;
        int32_t next            = -1;
        int32_t next_from_state = -1;
    };  // 16 bytes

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

    SamEngine() {
        init_table(1u << 14);
        reset();
    }

    static inline uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    static inline void merge_pos(State& dst, uint32_t pos) {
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

    void init_table(size_t cap) {
        size_t c = 16;
        while (c < cap) c <<= 1;
        edges_.assign(c, Edge{});
        edge_mask_ = c - 1;
        edge_count_ = 0;
        used_slots_.clear();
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

    size_t memory_bytes() const {
        return states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               pos_to_state_.capacity() * sizeof(int32_t);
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
            size_t idx = (size_t) mix(edge_key(e.state, e.tok)) & nmask;
            while (ntab[idx].state >= 0) idx = (idx + 1) & nmask;
            ntab[idx].state = e.state;
            ntab[idx].tok = e.tok;
            ntab[idx].next = e.next;
            ntab[idx].next_from_state = states_[(size_t) e.state].head_edge;
            states_[(size_t) e.state].head_edge = (int32_t) idx;
            used_slots_.push_back((uint32_t) idx);
        }
        edges_.swap(ntab);
        edge_mask_ = nmask;
    }

    inline int32_t find_edge(int32_t st, int32_t tok) const {
        const State& s = states_[(size_t) st];
        if (s.edge0_next < 0) return -1;
        if (s.edge0_tok == tok) return s.edge0_next;
        if (s.head_edge < 0) return -1;
        size_t idx = (size_t) mix(edge_key(st, tok)) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    inline void set_edge(int32_t st, int32_t tok, int32_t target) {
        State& s = states_[(size_t) st];
        if (s.edge0_next < 0 || s.edge0_tok == tok) {
            s.edge0_tok = tok;
            s.edge0_next = target;
            return;
        }
        if ((edge_count_ + 1) * 5 >= edges_.size() * 3) {
            rehash(edges_.size() * 2);
        }
        size_t idx = (size_t) mix(edge_key(st, tok)) & edge_mask_;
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
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
        used_slots_.push_back((uint32_t) idx);
        ++edge_count_;
    }

    void extend_one(int32_t tok, uint32_t pos, bool online_stats) {
        const int32_t cur = (int32_t) states_.size();
        State st;
        st.len = states_[(size_t) last_].len + 1;
        st.last_end = pos;
        st.prev_end = kNoPos;
        st.occ_count = 1;
        states_.push_back(st);
        pos_to_state_.push_back(cur);

        int32_t v = last_;
        while (v >= 0 && find_edge(v, tok) < 0) {
            set_edge(v, tok, cur);
            v = states_[(size_t) v].link;
        }
        if (v < 0) {
            states_[(size_t) cur].link = 0;
        } else {
            const int32_t q = find_edge(v, tok);
            if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                states_[(size_t) cur].link = q;
            } else {
                const int32_t clone = (int32_t) states_.size();
                State cst;
                cst.len = states_[(size_t) v].len + 1;
                cst.link = states_[(size_t) q].link;
                if (online_stats) {
                    cst.last_end = states_[(size_t) q].last_end;
                    cst.prev_end = states_[(size_t) q].prev_end;
                    cst.occ_count = states_[(size_t) q].occ_count;
                }
                states_.push_back(cst);
                if (states_[(size_t) q].edge0_next >= 0) {
                    states_[(size_t) clone].edge0_tok = states_[(size_t) q].edge0_tok;
                    states_[(size_t) clone].edge0_next = states_[(size_t) q].edge0_next;
                }
                if (states_[(size_t) q].head_edge >= 0) {
                    clone_tmp_.clear();
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        clone_tmp_.push_back({edges_[(size_t) e].tok, edges_[(size_t) e].next});
                    }
                    for (const auto& kv : clone_tmp_) {
                        set_edge(clone, kv.first, kv.second);
                    }
                }
                while (v >= 0 && find_edge(v, tok) == q) {
                    set_edge(v, tok, clone);
                    v = states_[(size_t) v].link;
                }
                states_[(size_t) q].link = clone;
                states_[(size_t) cur].link = clone;
            }
        }
        last_ = cur;
        if (online_stats && !stats_dirty_) {
            int hops = 0;
            for (int32_t u = states_[(size_t) cur].link; u >= 0 && hops < kMaxOnlinePropHops; u = states_[(size_t) u].link, ++hops) {
                states_[(size_t) u].occ_count += 1;
                merge_pos(states_[(size_t) u], pos);
            }
        }
    }

    void append_batch(const int32_t* tokens, size_t n, size_t base_pos) {
        if (n == 0 || base_pos >= SuffixDrafter::kSamMaxTokens) return;
        const size_t take = std::min(n, SuffixDrafter::kSamMaxTokens - base_pos);
        const size_t final_n = base_pos + take;
        if (states_.capacity() < final_n * 2 + 16) {
            states_.reserve(std::min<size_t>(SuffixDrafter::kSamMaxTokens * 2 + 16, final_n * 2 + 64));
        }
        if (pos_to_state_.capacity() < final_n) {
            pos_to_state_.reserve(final_n);
        }
        const bool bulk = (take >= 64);
        if (bulk) {
            // Pre-size overflow edge hash table to avoid repeated rehashes during 128K prompt ingest.
            size_t want_edges = 1u << 14;
            while (want_edges < final_n * 2) want_edges <<= 1;
            if (want_edges > (1u << 20)) want_edges = (1u << 20);
            if (edges_.size() < want_edges) rehash(want_edges);
            stats_dirty_ = true;
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], (uint32_t) (base_pos + i), false);
            }
            finalize_stats();
        } else {
            for (size_t i = 0; i < take; ++i) {
                extend_one(tokens[i], (uint32_t) (base_pos + i), true);
            }
        }
    }

    void finalize_stats() {
        const size_t S = states_.size();
        const size_t N = pos_to_state_.size();
        if (S <= 1 || N == 0) {
            stats_dirty_ = false;
            return;
        }
        for (size_t i = 0; i < S; ++i) {
            states_[i].occ_count = 0;
            states_[i].last_end = kNoPos;
            states_[i].prev_end = kNoPos;
        }
        for (size_t p = 0; p < N; ++p) {
            State& st = states_[(size_t) pos_to_state_[p]];
            st.occ_count += 1;
            merge_pos(st, (uint32_t) p);
        }
        cnt_.assign(N + 1, 0);
        for (const State& st : states_) ++cnt_[(size_t) st.len];
        for (size_t i = 1; i <= N; ++i) cnt_[i] += cnt_[i - 1];
        order_.resize(S);
        for (int32_t i = (int32_t) S - 1; i >= 0; --i) {
            order_[(size_t) (--cnt_[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) S - 1; idx >= 1; --idx) {
            const int32_t u = order_[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.link >= 0 && su.occ_count > 0) {
                State& sp = states_[(size_t) su.link];
                sp.occ_count += su.occ_count;
                if (su.last_end != kNoPos) merge_pos(sp, su.last_end);
                if (su.prev_end != kNoPos) merge_pos(sp, su.prev_end);
            }
        }
        stats_dirty_ = false;
    }

    // Sum outgoing transition counts of state `st` (O(1) fast path when state has only 1 outgoing edge).
    uint32_t state_outgoing_total(int32_t st) const {
        const State& s = states_[(size_t) st];
        if (s.edge0_next < 0) return 0;
        uint32_t tot = std::max<uint32_t>(1u, states_[(size_t) s.edge0_next].occ_count);
        if (s.head_edge < 0) return tot;
        int scanned = 1;
        for (int32_t e = s.head_edge; e >= 0 && scanned < kMaxBranchScan; e = edges_[(size_t) e].next_from_state, ++scanned) {
            tot += std::max<uint32_t>(1u, states_[(size_t) edges_[(size_t) e].next].occ_count);
        }
        return tot;
    }

    bool query(const std::vector<int32_t>& hist, const int32_t* extra, int n_extra,
               int min_match, int max_k, SamProposal& out) {
        out = {};
        if (stats_dirty_) finalize_stats();
        const size_t N = pos_to_state_.size();
        if (N < (size_t) std::max(2, min_match) + 1 || max_k <= 0) return false;

        int32_t v = 0;
        int match_len = 0;
        if (n_extra == 0 && N == hist.size()) {
            // Exact O(1) root longest-suffix lookup: last_.link is provably the longest proper suffix
            // of hist[0..N-1] that occurs at least once strictly before N-1!
            v = states_[(size_t) last_].link;
            match_len = (v > 0) ? states_[(size_t) v].len : 0;
        } else {
            v = last_;
            int cur_len = states_[(size_t) last_].len;
            auto step_tok = [&](int32_t tok) {
                int32_t nx = find_edge(v, tok);
                while (v >= 0 && nx < 0) {
                    v = states_[(size_t) v].link;
                    cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                    nx = (v >= 0) ? find_edge(v, tok) : -1;
                }
                if (v < 0) {
                    v = 0;
                    cur_len = 0;
                } else {
                    v = nx;
                    ++cur_len;
                }
            };
            for (size_t i = N; i < hist.size(); ++i) step_tok(hist[i]);
            for (int i = 0; i < n_extra; ++i) step_tok(extra[i]);
            if (v > 0 && states_[(size_t) v].edge0_next < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v > 0) ? states_[(size_t) v].len : 0;
            }
            match_len = cur_len;
        }

        if (v <= 0 || match_len < min_match) return false;

        struct RawBr {
            int32_t  tok = -1;
            int32_t  target = -1;
            uint32_t count = 0;
            uint32_t eff_count = 0;  // recency-weighted Dirichlet count (4x <=4K, 2x <=16K, 1x >16K)
            uint32_t last_end = 0;   // position of tok in hist (end of suffix+tok)
            uint32_t src_pos = 0;    // emission start position in hist
        };
        RawBr top[SamProposal::kMaxBranches];
        int n_top = 0;
        uint32_t total_occ = 0;
        uint32_t total_eff = 0;
        uint32_t max_end_pos = 0;
        const uint32_t cur_hist_len = (uint32_t) (hist.size() + (size_t) n_extra);

        auto consider_edge = [&](int32_t tok, int32_t target) {
            if (target <= 0) return;
            const State& sw = states_[(size_t) target];
            if (sw.last_end == kNoPos || sw.last_end >= N) return;
            const uint32_t cnt = std::max<uint32_t>(1u, sw.occ_count);
            total_occ += cnt;
            const uint32_t end_before = (sw.last_end > 0) ? (sw.last_end - 1u) : 0u;
            if (end_before > max_end_pos) max_end_pos = end_before;

            // Recency-weighted Dirichlet count: weight <=4K by 4x, <=16K by 2x, >16K by 1x.
            // For shorter L <= 6 code/prose matches, cap stale (>16K) single-branch weight at 3 so
            // recent local <=4K continuations are never out-voted or diluted by stale 64K-128K repeats,
            // while keeping full 128K global reach for L >= 7 exact spans!
            const uint32_t dist = (cur_hist_len > sw.last_end) ? (cur_hist_len - sw.last_end) : 0u;
            const uint32_t rw = (dist <= 4096u) ? 4u : ((dist <= 16384u) ? 2u : 1u);
            const uint32_t base_cnt = (match_len <= 6 && dist > 16384u) ? std::min<uint32_t>(cnt, 3u) : cnt;
            const uint32_t eff_cnt = base_cnt * rw;
            total_eff += eff_cnt;

            uint32_t emit_pos = sw.last_end;
            if (emit_pos + 1u >= N && sw.prev_end != kNoPos && sw.prev_end + 1u < N) {
                emit_pos = sw.prev_end;
            }

            RawBr cand{tok, target, cnt, eff_cnt, sw.last_end, emit_pos};
            // Sort by (eff_count DESC, last_end DESC) so recent local & high-frequency continuations win top-3.
            auto better = [](const RawBr& a, const RawBr& b) {
                if (a.eff_count != b.eff_count) return a.eff_count > b.eff_count;
                return a.last_end > b.last_end;
            };
            if (n_top < SamProposal::kMaxBranches) {
                top[n_top++] = cand;
                for (int i = n_top - 1; i > 0 && better(top[i], top[i - 1]); --i) {
                    std::swap(top[i], top[i - 1]);
                }
            } else if (better(cand, top[SamProposal::kMaxBranches - 1])) {
                top[SamProposal::kMaxBranches - 1] = cand;
                for (int i = SamProposal::kMaxBranches - 1; i > 0 && better(top[i], top[i - 1]); --i) {
                    std::swap(top[i], top[i - 1]);
                }
            }
        };

        const State& sv = states_[(size_t) v];
        if (sv.edge0_next >= 0) consider_edge(sv.edge0_tok, sv.edge0_next);
        int scanned = 1;
        for (int32_t e = sv.head_edge; e >= 0 && scanned < kMaxBranchScan; e = edges_[(size_t) e].next_from_state, ++scanned) {
            consider_edge(edges_[(size_t) e].tok, edges_[(size_t) e].next);
        }
        if (n_top == 0 || total_occ == 0) return false;

        out.match_len = match_len;
        out.occ_count = total_occ;
        out.most_recent_end_pos = max_end_pos;
        out.hist_len = cur_hist_len;
        out.source = 1;
        out.n_branches = n_top;

        const int k_lim = std::min(max_k, SamBranch::kMaxCont);
        for (int b = 0; b < n_top; ++b) {
            SamBranch& dst = out.branches[b];
            const RawBr& rb = top[b];
            dst.next_tok = rb.tok;
            dst.source_pos = rb.src_pos;
            dst.count = rb.count;
            dst.last_pos = (rb.last_end > 0) ? (rb.last_end - 1u) : 0u;

            const uint32_t dir_b = (n_top == 1) ? rb.count : rb.eff_count;
            const uint32_t dir_t = (n_top == 1) ? total_occ : std::max(rb.eff_count, total_eff);
            const float p0 = sam_calibrate_first_prob(match_len, dir_b, dir_t,
                                                      out.hist_len, dst.last_pos, b == 0);
            int k = 0;
            int32_t cur_s = rb.target;

            for (; k < k_lim; ++k) {
                int32_t tok = -1;
                if (k == 0) {
                    tok = rb.tok;
                    dst.cont_toks[0] = tok;
                    dst.step_prob[0] = p0;
                    continue;
                }
                const size_t qpos = (size_t) rb.src_pos + (size_t) k;
                if (qpos < N) {
                    tok = hist[qpos];
                } else {
                    break;
                }

                uint32_t c_step = 1, c_tot = 1;
                if (cur_s > 0) {
                    const int32_t nx = find_edge(cur_s, tok);
                    if (nx > 0) {
                        const State& sc = states_[(size_t) cur_s];
                        if (sc.head_edge < 0) {
                            // Unique outgoing continuation in SAM -> deterministic 100% empirical branch ratio!
                            c_step = std::max<uint32_t>(1u, states_[(size_t) nx].occ_count);
                            c_tot = c_step;
                        } else {
                            c_step = std::max<uint32_t>(1u, states_[(size_t) nx].occ_count);
                            c_tot = std::max(c_step, state_outgoing_total(cur_s));
                        }
                        cur_s = nx;
                    } else {
                        cur_s = 0;
                    }
                }
                dst.cont_toks[k] = tok;
                dst.step_prob[k] = sam_calibrate_step_prob(match_len, c_step, c_tot);
            }
            dst.cont_len = k;
        }
        return true;
    }
};

namespace {
int g_sfx_v2_default = 1;   // set_v2_default (the engines, at start)
int g_sfx_sam_default = 0;  // set_sam_default (off by default; enabled under STRATA_R9700_Q4=1 on R9700)
}

void SuffixDrafter::set_v2_default(bool on) { g_sfx_v2_default = on ? 1 : 0; }

bool SuffixDrafter::v2_default() {
    if (const char* e = std::getenv("STRATA_SUFFIX_V2"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_v2_default != 0;
}

void SuffixDrafter::set_sam_default(bool on) { g_sfx_sam_default = on ? 1 : 0; }

bool SuffixDrafter::sam_default() {
    if (const char* e = std::getenv("STRATA_R9700_Q4_SAM"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_sam_default != 0;
}

void SuffixDrafter::set_sam_mode(bool on) {
    if (sam_mode_ == on) return;
    sam_mode_ = on;
    if (sam_mode_) {
        if (!sam_) sam_ = std::make_unique<SamEngine>();
        sam_->reset();
        if (!hist_.empty()) sam_->append_batch(hist_.data(), hist_.size(), 0);
    } else {
        if (table_.empty()) {
            size_t cap = 1;
            while (cap < capacity_tokens_ * 2) cap <<= 1;
            table_.assign(cap, Slot{});
            if (v2_) table6_.assign(cap, Slot{});
            mask_ = cap - 1;
            for (size_t end = 0; end < hist_.size(); ++end) {
                if (end >= 2) {
                    if (Slot* s = find_slot(table_, key3_at(end), true)) {
                        for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
                        s->pos[0] = (uint32_t) end;
                        if (s->n < ways_) ++s->n;
                    }
                }
                if (v2_ && end >= 5) {
                    if (Slot* s6 = find_slot(table6_, key6_at(end), true)) {
                        for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                        s6->pos[0] = (uint32_t) end;
                        if (s6->n < WAYS) ++s6->n;
                    }
                }
            }
        }
    }
}

size_t SuffixDrafter::sam_state_count() const {
    return sam_ ? sam_->states_.size() : 0;
}

size_t SuffixDrafter::sam_memory_bytes() const {
    return sam_ ? sam_->memory_bytes() : 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)), capacity_tokens_(capacity_tokens) {
    v2_ = v2_default();
    ways_ = v2_ ? WAYS : 4;
    sam_mode_ = sam_default();
    if (sam_mode_) {
        sam_ = std::make_unique<SamEngine>();
    } else {
        size_t cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
        table_.assign(cap, Slot{});
        if (v2_) table6_.assign(cap, Slot{});                 // the released index has no 6-gram table
        mask_ = cap - 1;
    }
    hist_.reserve(std::min<size_t>(capacity_tokens, kSamMaxTokens + 4096));
}

void SuffixDrafter::configure_from_env() {
    if (const char* c = std::getenv("STRATA_SUFFIX_CONS"); c != nullptr && c[0] != '\0') cons_single_ = std::max(0, std::atoi(c));
    if (const char* d = std::getenv("STRATA_SUFFIX_DIGIT0"); d != nullptr && d[0] != '\0') digit0_ = std::atoi(d);
}

SuffixDrafter::~SuffixDrafter() = default;
SuffixDrafter::SuffixDrafter(SuffixDrafter&&) noexcept = default;
SuffixDrafter& SuffixDrafter::operator=(SuffixDrafter&&) noexcept = default;

void SuffixDrafter::set_shadow_codec(ShadowCodec codec) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->codec = codec;
}

void SuffixDrafter::set_prompt_len(size_t prompt_len) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->prompt_len = prompt_len;
    if (shadow_->cue_scanned < prompt_len) shadow_->cue_scanned = prompt_len;
    shadow_->prompt_tail_checked = false;
}

void SuffixDrafter::observe(int proposed, int accepted) {
    if (!shadow_ || proposed <= 0) return;
    if (last_source_ == 3) shadow_->json_silence.observe(proposed, accepted);
    else if (last_source_ == 4) shadow_->diff_silence.observe(proposed, accepted);
}

void SuffixDrafter::reset() {
    hist_.clear();
    if (!table_.empty()) std::fill(table_.begin(), table_.end(), Slot{});
    if (!table6_.empty()) std::fill(table6_.begin(), table6_.end(), Slot{});
    if (sam_) sam_->reset();
    last_match_ = 0;
    last_source_ = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    has_cursor_ = false;
    if (shadow_) shadow_->reset_session();
}

uint64_t SuffixDrafter::key3_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::key6_at(size_t end) const {
    uint64_t h = 0x517cc1b727220a95ull;
    for (int i = 5; i >= 0; --i) {
        h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - (size_t) i] + 0x9E3779B97F4A7C15ull));
    }
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& tab, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = tab[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (n == 0 || tokens == nullptr) return;
    if (sam_mode_) {
        const size_t base = hist_.size();
        hist_.insert(hist_.end(), tokens, tokens + n);
        if (!sam_) sam_ = std::make_unique<SamEngine>();
        sam_->append_batch(tokens, n, base);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end >= 2) {
            if (Slot* s = find_slot(table_, key3_at(end), true)) {
                for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
                s->pos[0] = (uint32_t) end;
                if (s->n < ways_) ++s->n;
            }
        }
        if (v2_ && end >= 5) {
            if (Slot* s6 = find_slot(table6_, key6_at(end), true)) {
                for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
                s6->pos[0] = (uint32_t) end;
                if (s6->n < WAYS) ++s6->n;
            }
        }
    }
}

int SuffixDrafter::propose_plain(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;

    auto eval_cand = [&](size_t p) {
        if (p >= cur) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    };

    // 1) O(1) sequential cursor hint: if the previous match continued sequentially, evaluate it first!
    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    // 2) 6-gram index: immune to common 3-token code trigram collisions (indentation, braces, semicolons)!
    if (v2_ && cur >= 5 && best_len < max_match_) {
        if (const Slot* s6 = find_slot(table6_, key6_at(cur), false)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
    }

    // 3) 3-gram index fallback (for shorter 3..5-token matches)
    if (best_len < max_match_) {
        if (const Slot* s = find_slot(table_, key3_at(cur), false)) {
            for (int w = 0; w < s->n; ++w) eval_cand(s->pos[w]);
        }
    }

    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    last_hit_end_ = best_end;
    last_hit_cur_ = cur;
    has_cursor_ = true;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

// the continuation the latest earlier occurrences of the current suffix agree on, or a single long match
int SuffixDrafter::propose_consensus(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(table_, key3_at(cur), false);
    if (s == nullptr) return 0;
    size_t ends[WAYS];
    int lens[WAYS], m = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len >= min_match_) { ends[m] = p; lens[m] = len; ++m; }
    }
    if (m == 0) return 0;
    int k = 0;
    if (m >= 2) {
        for (; k < max_k; ++k) {
            const size_t a = ends[0] + 1 + k, b = ends[1] + 1 + k;
            if (a > cur || b > cur || hist_[a] != hist_[b]) break;
            bool ok = true;
            for (int j = 2; j < m && ok; ++j) { const size_t c2 = ends[j] + 1 + k; ok = c2 <= cur && hist_[c2] == hist_[a]; }
            if (!ok) break;
            out[k] = hist_[a];
        }
        if (k > 0) { last_match_ = std::min(lens[0], lens[1]); return k; }
    }
    int best = 0;
    for (int j = 1; j < m; ++j) if (lens[j] > lens[best]) best = j;
    if (lens[best] < cons_single_) return 0;
    for (size_t q = ends[best] + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    last_match_ = lens[best];
    return k;
}

int SuffixDrafter::propose_impl(size_t committed_len, int max_k, int32_t* out) {
    last_source_ = 0;
    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0) nn = numeric_progression_draft(hist_, digit0_, std::min(max_k, 16), nb);
    const int nl = cons_single_ > 0 ? propose_consensus(max_k, out) : propose_plain(max_k, out);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) last_source_ = 1;

    // Fast path: confident full-length raw hit or no shadow codec bound / still inside prompt.
    if (max_k <= 0 || (nl >= max_k && last_match_ >= 12)) return nl;
    if (!shadow_ || shadow_->codec.encode == nullptr || shadow_->prompt_len == 0 || hist_.size() <= shadow_->prompt_len) {
        return nl;
    }

    // Peek at most the last 16 prompt tokens once for JSON completion framing (e.g. prompt ending with '"content": "').
    if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
        shadow_->prompt_tail_checked = true;
        const size_t pend = std::min(shadow_->prompt_len, hist_.size());
        const size_t pstart = pend > 16 ? (pend - 16) : 0;
        for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i]);
    }
    // Incrementally advance committed cue scanners over [max(cue_scanned, prompt_len) .. committed_len).
    if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
    const size_t scan_lim = std::min(committed_len, hist_.size());
    while (shadow_->cue_scanned < scan_lim) {
        shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue);
        ++shadow_->cue_scanned;
    }

    // Speculative tail [committed_len .. hist_.size()) uses local copies so rejected drafts never mutate cue state.
    bool want_json = shadow_->json_cue.triggered;
    bool want_diff = shadow_->diff_cue.triggered;
    if (hist_.size() > committed_len && (!want_json || !want_diff)) {
        JsonCueState j_probe = shadow_->json_cue;
        DiffCueState d_probe = shadow_->diff_cue;
        for (size_t i = std::max(committed_len, shadow_->prompt_len); i < hist_.size(); ++i) {
            shadow_->scan_token(hist_[i], j_probe, d_probe);
            if (j_probe.triggered && d_probe.triggered) break;
        }
        want_json = j_probe.triggered;
        want_diff = d_probe.triggered;
    }
    if (!want_json && !want_diff) return nl;

    int best_src = 0;
    ShadowSam::Match best_m{};
    if (want_json && !shadow_->json_silence.check_and_tick()) {
        shadow_->ensure_json_built(hist_);
        const ShadowSam::Match m = shadow_->json_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 3; }
    }
    if (want_diff && !shadow_->diff_silence.check_and_tick()) {
        shadow_->ensure_diff_built(hist_);
        const ShadowSam::Match m = shadow_->diff_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 4; }
    }

    // Shadow beats raw ONLY when raw missed or shadow strictly exceeds raw_match (raw wins ties!).
    if (best_src != 0 && (nl == 0 || best_m.len > last_match_)) {
        const ShadowSam& sam = (best_src == 3) ? shadow_->json_sam : shadow_->diff_sam;
        const int sk = sam.emit(best_m.cont_pos, max_k, out);
        if (sk > 0) {
            last_match_ = best_m.len;
            last_source_ = best_src;
            return sk;
        }
    }
    return nl;
}

bool SuffixDrafter::propose_sam_impl(const int32_t* extra, int n_extra, int max_k, SamProposal& out) {
    out = {};
    last_match_ = 0;
    last_source_ = 0;
    if (max_k <= 0) return false;
    const int k_cap = std::min(max_k, SamBranch::kMaxCont);

    if (!sam_mode_ || !sam_) {
        // Fallback when sam_mode_ is off: wrap legacy single-chain propose/propose_after into a 1-branch SamProposal.
        int32_t tmp[SamBranch::kMaxCont];
        const int k = (n_extra > 0 && extra != nullptr)
            ? propose_after(extra, n_extra, k_cap, tmp)
            : propose(k_cap, tmp);
        if (k <= 0) return false;
        out.match_len = last_match_;
        out.occ_count = 1;
        out.most_recent_end_pos = (uint32_t) last_hit_end_;
        out.hist_len = (uint32_t) (hist_.size() + (size_t) std::max(0, n_extra));
        out.source = last_source_;
        out.n_branches = 1;
        SamBranch& b0 = out.branches[0];
        b0.next_tok = tmp[0];
        b0.source_pos = (uint32_t) (last_hit_end_ + 1);
        b0.count = 1;
        b0.last_pos = (uint32_t) last_hit_end_;
        b0.cont_len = k;
        b0.cont_toks[0] = tmp[0];
        b0.step_prob[0] = sam_calibrate_first_prob(out.match_len, 1, 1, out.hist_len, b0.last_pos, true);
        for (int i = 1; i < k; ++i) {
            b0.cont_toks[i] = tmp[i];
            b0.step_prob[i] = sam_calibrate_step_prob(out.match_len, 1, 1);
        }
        return true;
    }

    // 1) Query O(1)-amortized 128K Incremental Suffix Automaton (zero history mutation!).
    bool ok = sam_->query(hist_, extra, n_extra, min_match_, k_cap, out);
    if (ok && cons_single_ > 0) {
        // Honor optional consensus mode when configured via STRATA_SUFFIX_CONS.
        if (out.n_branches == 1 && out.match_len < cons_single_) {
            out = {};
            ok = false;
        } else if (out.n_branches >= 2) {
            out = {};
            ok = false;
        }
    }
    if (ok) {
        last_match_ = out.match_len;
        last_source_ = 1;
    }

    // 2) Optional numeric progression drafter (only when digit0_ >= 0 and n_extra == 0).
    if (digit0_ >= 0 && n_extra == 0) {
        int32_t nb[16];
        const int nn = numeric_progression_draft(hist_, digit0_, std::min(k_cap, 16), nb);
        const int cur_k = ok ? out.branches[0].cont_len : 0;
        if (nn > 0 && nn >= cur_k) {
            out = {};
            out.match_len = max_match_;
            out.occ_count = 1;
            out.most_recent_end_pos = hist_.empty() ? 0u : (uint32_t) (hist_.size() - 1);
            out.hist_len = (uint32_t) hist_.size();
            out.source = 2;
            out.n_branches = 1;
            SamBranch& b0 = out.branches[0];
            b0.next_tok = nb[0];
            b0.count = 1;
            b0.cont_len = nn;
            for (int i = 0; i < nn; ++i) {
                b0.cont_toks[i] = nb[i];
                b0.step_prob[i] = (i == 0) ? 0.90f : 0.92f;
            }
            last_match_ = max_match_;
            last_source_ = 2;
            return true;
        }
    }

    // 3) Lazy JSON/diff ShadowSam fallback (when codec bound & raw match < 12).
    const int cur_k = ok ? out.branches[0].cont_len : 0;
    if ((!ok || cur_k < k_cap || out.match_len < 12) &&
        shadow_ && shadow_->codec.encode != nullptr && shadow_->prompt_len > 0 &&
        hist_.size() + (size_t) std::max(0, n_extra) > shadow_->prompt_len) {
        const size_t n0 = hist_.size();
        if (n_extra > 0 && extra != nullptr) hist_.insert(hist_.end(), extra, extra + n_extra);

        if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
            shadow_->prompt_tail_checked = true;
            const size_t pend = std::min(shadow_->prompt_len, hist_.size());
            const size_t pstart = pend > 16 ? (pend - 16) : 0;
            for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i]);
        }
        if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
        const size_t scan_lim = std::min(n0, hist_.size());
        while (shadow_->cue_scanned < scan_lim) {
            shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue);
            ++shadow_->cue_scanned;
        }
        bool want_json = shadow_->json_cue.triggered;
        bool want_diff = shadow_->diff_cue.triggered;
        if (hist_.size() > n0 && (!want_json || !want_diff)) {
            JsonCueState j_probe = shadow_->json_cue;
            DiffCueState d_probe = shadow_->diff_cue;
            for (size_t i = std::max(n0, shadow_->prompt_len); i < hist_.size(); ++i) {
                shadow_->scan_token(hist_[i], j_probe, d_probe);
                if (j_probe.triggered && d_probe.triggered) break;
            }
            want_json = j_probe.triggered;
            want_diff = d_probe.triggered;
        }
        int best_src = 0;
        ShadowSam::Match best_m{};
        if (want_json && !shadow_->json_silence.check_and_tick()) {
            shadow_->ensure_json_built(hist_);
            const ShadowSam::Match m = shadow_->json_sam.match(hist_, min_match_, max_match_);
            if (m.len > best_m.len) { best_m = m; best_src = 3; }
        }
        if (want_diff && !shadow_->diff_silence.check_and_tick()) {
            shadow_->ensure_diff_built(hist_);
            const ShadowSam::Match m = shadow_->diff_sam.match(hist_, min_match_, max_match_);
            if (m.len > best_m.len) { best_m = m; best_src = 4; }
        }
        if (best_src != 0 && (!ok || best_m.len > out.match_len)) {
            const ShadowSam& sam = (best_src == 3) ? shadow_->json_sam : shadow_->diff_sam;
            int32_t sbuf_sh[SamBranch::kMaxCont];
            const int sk = sam.emit(best_m.cont_pos, k_cap, sbuf_sh);
            if (sk > 0) {
                out = {};
                out.match_len = best_m.len;
                out.occ_count = 1;
                out.hist_len = (uint32_t) hist_.size();
                out.source = best_src;
                out.n_branches = 1;
                SamBranch& b0 = out.branches[0];
                b0.next_tok = sbuf_sh[0];
                b0.source_pos = (uint32_t) best_m.cont_pos;
                b0.count = 1;
                b0.cont_len = sk;
                b0.cont_toks[0] = sbuf_sh[0];
                b0.step_prob[0] = sam_calibrate_first_prob(best_m.len, 1, 1, out.hist_len, 0, true);
                for (int i = 1; i < sk; ++i) {
                    b0.cont_toks[i] = sbuf_sh[i];
                    b0.step_prob[i] = sam_calibrate_step_prob(best_m.len, 1, 1);
                }
                last_match_ = best_m.len;
                last_source_ = best_src;
                ok = true;
            }
        }
        if (n_extra > 0 && extra != nullptr) hist_.resize(n0);
    }

    return ok && out.n_branches > 0;
}

bool SuffixDrafter::propose_sam(int max_k, SamProposal& out) {
    return propose_sam_impl(nullptr, 0, max_k, out);
}

bool SuffixDrafter::propose_after_sam(const int32_t* extra, int n_extra, int max_k, SamProposal& out) {
    if (n_extra <= 0 || extra == nullptr) return propose_sam(max_k, out);
    return propose_sam_impl(extra, n_extra, max_k, out);
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    if (sam_mode_) {
        SamProposal prop;
        if (!propose_sam(max_k, prop) || prop.n_branches <= 0) return 0;
        const int k = std::min(max_k, prop.branches[0].cont_len);
        for (int i = 0; i < k; ++i) out[i] = prop.branches[0].cont_toks[i];
        return k;
    }
    return propose_impl(hist_.size(), max_k, out);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    if (sam_mode_) {
        SamProposal prop;
        if (!propose_after_sam(extra, n_extra, max_k, prop) || prop.n_branches <= 0) return 0;
        const int k = std::min(max_k, prop.branches[0].cont_len);
        for (int i = 0; i < k; ++i) out[i] = prop.branches[0].cont_toks[i];
        return k;
    }
    const size_t n0 = hist_.size();
    const bool prev_has = has_cursor_;
    const size_t prev_end = last_hit_end_, prev_cur = last_hit_cur_;
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(n0, max_k, out);
    hist_.resize(n0);
    has_cursor_ = prev_has;
    last_hit_end_ = prev_end;
    last_hit_cur_ = prev_cur;
    return k;
}

}  // namespace strata::spec
