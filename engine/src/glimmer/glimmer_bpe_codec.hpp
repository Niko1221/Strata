#pragma once
// engine/src/glimmer/glimmer_bpe_codec.hpp
// Self-contained GGUF in-memory BPE codec (with inkling2 / qwen35 / qwen2 pre-tokenizers)
// for Glimmer SuffixDrafter ShadowCodec (JSON, diff, and line-number shadow views).
//
// MIT License

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {

namespace bpe_detail {

#include "glimmer_bpe_unicode.inc"

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

template <size_t N>
inline bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) noexcept {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

inline bool is_L(uint32_t c) noexcept {
    if (c < 0x80u) return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    return in_ranges(kBpeUniL, c);
}
inline bool is_M(uint32_t c) noexcept {
    if (c < 0x80u) return false;
    return in_ranges(kBpeUniM, c);
}
inline bool is_N(uint32_t c) noexcept {
    if (c < 0x80u) return c >= '0' && c <= '9';
    return in_ranges(kBpeUniN, c);
}
inline bool is_S(uint32_t c) noexcept {
    if (c < 0x80u) return c == ' ' || (c >= 0x09u && c <= 0x0du) || (c >= 0x1cu && c <= 0x1fu);
    return in_ranges(kBpeUniS, c);
}
inline bool is_S_ink(uint32_t c) noexcept {
    if (c < 0x80u) return c == ' ' || (c >= 0x09u && c <= 0x0du);
    return in_ranges(kBpeUniSInk, c);
}
inline bool is_LuLt(uint32_t c) noexcept {
    if (c < 0x80u) return c >= 'A' && c <= 'Z';
    return in_ranges(kBpeUniLuLt, c);
}
inline bool is_Ll(uint32_t c) noexcept {
    if (c < 0x80u) return c >= 'a' && c <= 'z';
    return in_ranges(kBpeUniLl, c);
}
inline bool is_LmLo(uint32_t c) noexcept {
    if (c < 0x80u) return false;
    return in_ranges(kBpeUniLmLo, c);
}
inline bool is_upper_ink(uint32_t c) noexcept { return is_LuLt(c) || is_LmLo(c) || is_M(c); }
inline bool is_lower_ink(uint32_t c) noexcept { return is_Ll(c) || is_LmLo(c) || is_M(c); }
inline bool is_crlf(uint32_t c) noexcept { return c == '\r' || c == '\n'; }

inline size_t match_contraction_ink(const std::vector<uint32_t>& c, size_t q) noexcept {
    const size_t n = c.size();
    if (q + 1 < n && c[q] == '\'') {
        const uint32_t a = c[q + 1];
        if (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' || a == 'M' || a == 'd' || a == 'D')
            return q + 2;
        if (q + 2 < n) {
            const uint32_t b = c[q + 2];
            if ((a == 'r' || a == 'R') && (b == 'e' || b == 'E')) return q + 3;
            if ((a == 'v' || a == 'V') && (b == 'e' || b == 'E')) return q + 3;
            if ((a == 'l' || a == 'L') && (b == 'l' || b == 'L')) return q + 3;
        }
    }
    return q;
}

inline size_t match_pre_inkling2_at(const std::vector<uint32_t>& c, size_t i) noexcept {
    const size_t n = c.size();
    const bool has_opt_prefix = (i + 1 < n && !is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]));

    for (int tp = has_opt_prefix ? 1 : 0; tp >= 0; --tp) {
        size_t p = i + static_cast<size_t>(tp);
        int64_t last_low = -1;
        while (p < n && is_upper_ink(c[p])) { if (is_lower_ink(c[p])) last_low = static_cast<int64_t>(p); ++p; }
        if (p < n && is_Ll(c[p])) {
            size_t q = p + 1;
            while (q < n && is_lower_ink(c[q])) ++q;
            return match_contraction_ink(c, q);
        }
        if (last_low >= 0) return match_contraction_ink(c, static_cast<size_t>(last_low) + 1);
    }
    for (int tp = has_opt_prefix ? 1 : 0; tp >= 0; --tp) {
        const size_t k0 = i + static_cast<size_t>(tp);
        if (k0 < n && is_upper_ink(c[k0])) {
            size_t p = k0 + 1;
            while (p < n && is_upper_ink(c[p])) ++p;
            size_t q = p;
            while (q < n && is_lower_ink(c[q])) ++q;
            return match_contraction_ink(c, q);
        }
    }
    if (is_N(c[i])) {
        size_t k = i + 1;
        while (k < n && k - i < 3 && is_N(c[k])) ++k;
        return k;
    }
    auto is_punct_sym = [](uint32_t cp) noexcept { return !is_S_ink(cp) && !is_L(cp) && !is_N(cp); };
    size_t k = (c[i] == ' ' && i + 1 < n && is_punct_sym(c[i + 1])) ? (i + 1) : i;
    if (k < n && is_punct_sym(c[k])) {
        while (k < n && is_punct_sym(c[k])) ++k;
        while (k < n && (c[k] == '\r' || c[k] == '\n' || c[k] == '/')) ++k;
        return k;
    }
    size_t w = i;
    while (w < n && is_S_ink(c[w])) ++w;
    if (w == i) return i + 1;
    for (size_t j = w; j > i; --j) if (is_crlf(c[j - 1])) return j;
    return (w == n || w - i < 2) ? w : (w - 1);
}

inline size_t match_pre_qwen_at(const std::vector<uint32_t>& c, size_t i, bool with_m) noexcept {
    const size_t n = c.size();
    auto is_lm = [&](uint32_t cp) noexcept { return is_L(cp) || (with_m && is_M(cp)); };
    auto is_other = [&](uint32_t cp) noexcept { return !is_S(cp) && !is_lm(cp) && !is_N(cp); };

    if (c[i] == '\'' && i + 1 < n) {
        const uint32_t a = c[i + 1];
        if (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' || a == 'M' || a == 'd' || a == 'D')
            return i + 2;
        if (i + 2 < n) {
            const uint32_t b = c[i + 2];
            if ((a == 'r' || a == 'R') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'v' || a == 'V') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'l' || a == 'L') && (b == 'l' || b == 'L')) return i + 3;
        }
    }
    {
        size_t k = i;
        if (!is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]) && i + 1 < n && is_lm(c[i + 1])) k = i + 1;
        if (k < n && is_lm(c[k])) {
            while (k < n && is_lm(c[k])) ++k;
            return k;
        }
    }
    if (is_N(c[i])) return i + 1;
    {
        size_t k = i;
        if (c[i] == ' ' && i + 1 < n && is_other(c[i + 1])) k = i + 1;
        if (k < n && is_other(c[k])) {
            while (k < n && is_other(c[k])) ++k;
            while (k < n && is_crlf(c[k])) ++k;
            return k;
        }
    }
    size_t w = i;
    while (w < n && is_S(c[w])) ++w;
    if (w == i) return i + 1;
    for (size_t k = w; k > i; --k)
        if (is_crlf(c[k - 1])) return k;
    return (w == n || w - i < 2) ? w : (w - 1);
}

inline void decode_utf8_lossless(const char* s, size_t n, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    cps.reserve(n);
    offs.reserve(n + 1);
    size_t i = 0;
    while (i < n) {
        offs.push_back(i);
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            cps.push_back(b0);
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t need = 0;
        uint32_t min_cp = 0;
        if ((b0 & 0xE0u) == 0xC0u) { cp = b0 & 0x1Fu; need = 2; min_cp = 0x80u; }
        else if ((b0 & 0xF0u) == 0xE0u) { cp = b0 & 0x0Fu; need = 3; min_cp = 0x800u; }
        else if ((b0 & 0xF8u) == 0xF0u) { cp = b0 & 0x07u; need = 4; min_cp = 0x10000u; }
        bool ok = need > 0 && i + need <= n;
        for (size_t k = 1; ok && k < need; ++k) {
            const uint8_t bk = static_cast<uint8_t>(s[i + k]);
            if ((bk & 0xC0u) != 0x80u) ok = false;
            cp = (cp << 6) | (bk & 0x3Fu);
        }
        if (ok && cp >= min_cp && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
            cps.push_back(cp);
            i += need;
        } else {
            cps.push_back(0x110000u + b0);
            ++i;
        }
    }
    offs.push_back(n);
}

inline void build_byte_level_tables(std::string (&byte_to_bpe)[256], int16_t (&uni_to_byte)[512]) {
    bool kept[256]{};
    uint32_t cp_of[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = static_cast<uint32_t>(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = static_cast<uint32_t>(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = static_cast<uint32_t>(b); }
    int extra = 0;
    for (int b = 0; b < 256; ++b) if (!kept[b]) cp_of[b] = static_cast<uint32_t>(256 + extra++);
    std::fill_n(uni_to_byte, 512, static_cast<int16_t>(-1));
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = cp_of[b];
        byte_to_bpe[b] = (cp < 0x80u) ? std::string(1, static_cast<char>(cp))
                                      : std::string{static_cast<char>(0xC0u | (cp >> 6)),
                                                    static_cast<char>(0x80u | (cp & 0x3Fu))};
        uni_to_byte[cp] = static_cast<int16_t>(b);
    }
}

inline bool decode_bpe_str_to_utf8(const std::string& bpe, const int16_t (&uni_to_byte)[512], std::string& out) {
    out.clear();
    out.reserve(bpe.size());
    size_t i = 0;
    const size_t n = bpe.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(bpe[i]);
        uint32_t cp = 0;
        size_t step = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(bpe[i + 1]) & 0x3Fu);
            step = 2;
        } else {
            return false;
        }
        if (cp >= 512u || uni_to_byte[cp] < 0) return false;
        out.push_back(static_cast<char>(uni_to_byte[cp]));
        i += step;
    }
    return true;
}

} // namespace bpe_detail

class GlimmerBpeCodec {
public:
    GlimmerBpeCodec() = default;

    bool load_from_memory(const std::vector<std::string>& tokens,
                          std::vector<std::string> merges,
                          std::string_view pre_type = "inkling2",
                          bool ignore_merges = true,
                          const std::vector<int32_t>* token_types = nullptr,
                          std::string* err = nullptr) {
        ready_ = false;
        merges_mem_.clear();
        merges_tab_.clear();
        merges_mask_ = 0;
        merges_once_ = std::make_unique<std::once_flag>();
        if (tokens.empty()) {
            if (err) *err = "GlimmerBpeCodec: empty token list";
            return false;
        }
        ignore_merges_ = ignore_merges;
        pre_mode_ = (pre_type == "qwen2") ? PreMode::Qwen2
                  : (pre_type == "inkling2" || pre_type == "gpt4o" || pre_type == "llama4") ? PreMode::Inkling2
                                                                                            : PreMode::Qwen35;
        int16_t uni_to_byte[512];
        bpe_detail::build_byte_level_tables(byte_to_bpe_, uni_to_byte);
        std::fill_n(byte_to_id_, 256, -1);
        id_to_bpe_.assign(tokens.size(), {});
        id_to_utf8_.assign(tokens.size(), {});
        bpe_to_id_.clear();
        bpe_to_id_.reserve(tokens.size() * 2);
        std::string decoded;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const std::string& tok = tokens[i];
            const bool is_norm = !token_types || i >= token_types->size() || (*token_types)[i] == 1;
            id_to_bpe_[i] = tok;
            if (is_norm && !tok.empty()) {
                bpe_to_id_[tok] = static_cast<int32_t>(i);
                id_to_utf8_[i] = bpe_detail::decode_bpe_str_to_utf8(tok, uni_to_byte, decoded) ? decoded : tok;
            } else {
                id_to_utf8_[i] = tok;
            }
        }
        for (int b = 0; b < 256; ++b) {
            if (auto it = bpe_to_id_.find(byte_to_bpe_[b]); it != bpe_to_id_.end()) byte_to_id_[b] = it->second;
        }
        merges_mem_ = std::move(merges);
        ready_ = true;
        return true;
    }

    bool ready() const noexcept { return ready_; }
    size_t vocab_size() const noexcept { return id_to_bpe_.size(); }

    bool piece(int32_t id, const char** data, size_t* len) const noexcept {
        if (!ready_ || id < 0 || static_cast<size_t>(id) >= id_to_bpe_.size()) return false;
        const std::string& s = id_to_bpe_[static_cast<size_t>(id)];
        if (s.empty()) return false;
        *data = s.data();
        *len = s.size();
        return true;
    }

    bool decode(const int32_t* ids, size_t n, std::string& out) const {
        if (!ready_) return false;
        out.clear();
        out.reserve(n * 4);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id >= 0 && static_cast<size_t>(id) < id_to_utf8_.size()) out.append(id_to_utf8_[static_cast<size_t>(id)]);
        }
        return true;
    }

    bool encode(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (!ready_) return false;
        out.clear();
        if (len == 0) return true;
        ensure_merges();

        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        bpe_detail::decode_utf8_lossless(data, len, cps, offs);
        out.reserve(len / 3 + 16);

        std::unordered_map<std::string_view, std::vector<int32_t>> local_cache;
        local_cache.reserve(4096);
        std::vector<int32_t> tmp;

        const size_t ncp = cps.size();
        size_t i = 0;
        while (i < ncp) {
            const size_t j = (pre_mode_ == PreMode::Inkling2)
                                 ? bpe_detail::match_pre_inkling2_at(cps, i)
                                 : bpe_detail::match_pre_qwen_at(cps, i, pre_mode_ == PreMode::Qwen35);
            const size_t b0 = offs[i];
            const size_t b1 = offs[j];
            const size_t plen = b1 - b0;
            const std::string_view sv(data + b0, plen);
            if (plen <= 128 && local_cache.size() < 32768) {
                auto it = local_cache.find(sv);
                if (it != local_cache.end()) {
                    out.insert(out.end(), it->second.begin(), it->second.end());
                } else {
                    tmp.clear();
                    bpe_encode_piece(data + b0, plen, tmp);
                    out.insert(out.end(), tmp.begin(), tmp.end());
                    local_cache.emplace(sv, tmp);
                }
            } else {
                bpe_encode_piece(data + b0, plen, out);
            }
            i = j;
        }
        return true;
    }

private:
    struct MergeEntry {
        static constexpr uint32_t kEmpty = 0xffffffffu;
        uint64_t key = 0;
        uint32_t rank = kEmpty;
        int32_t merged_id = -1;
    };

    enum class PreMode : uint8_t { Qwen2 = 0, Qwen35 = 1, Inkling2 = 2 };

    void ensure_merges() const {
        std::call_once(*merges_once_, [&] {
            if (merges_mem_.empty()) return;
            size_t cap = 16;
            while (cap < (merges_mem_.size() + 16) * 2) cap <<= 1;
            merges_tab_.assign(cap, MergeEntry{});
            merges_mask_ = cap - 1;
            std::string a, b, ab;
            uint32_t rank = 0;
            for (const std::string& line : merges_mem_) {
                const char* p = line.data();
                const char* trim_end = p + line.size();
                if (trim_end > p && trim_end[-1] == '\r') --trim_end;
                if (trim_end <= p || (trim_end - p >= 8 && std::memcmp(p, "#version", 8) == 0)) continue;
                const char* sp = static_cast<const char*>(std::memchr(p, ' ', static_cast<size_t>(trim_end - p)));
                if (sp == nullptr || sp <= p || sp + 1 >= trim_end) continue;
                a.assign(p, static_cast<size_t>(sp - p));
                b.assign(sp + 1, static_cast<size_t>(trim_end - (sp + 1)));
                auto ia = bpe_to_id_.find(a);
                auto ib = bpe_to_id_.find(b);
                if (ia != bpe_to_id_.end() && ib != bpe_to_id_.end()) {
                    ab.clear();
                    ab.reserve(a.size() + b.size());
                    ab.append(a);
                    ab.append(b);
                    auto iab = bpe_to_id_.find(ab);
                    if (iab != bpe_to_id_.end()) {
                        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                                             static_cast<uint32_t>(ib->second);
                        size_t idx = static_cast<size_t>(bpe_detail::mix64(key)) & merges_mask_;
                        while (merges_tab_[idx].rank != MergeEntry::kEmpty && merges_tab_[idx].key != key) {
                            idx = (idx + 1) & merges_mask_;
                        }
                        if (merges_tab_[idx].rank == MergeEntry::kEmpty) {
                            merges_tab_[idx] = {key, rank, iab->second};
                        }
                    }
                }
                ++rank;
            }
            std::vector<std::string>().swap(merges_mem_);
        });
    }

    const MergeEntry* find_merge(int32_t a, int32_t b) const noexcept {
        if (merges_tab_.empty()) return nullptr;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
        size_t idx = static_cast<size_t>(bpe_detail::mix64(key)) & merges_mask_;
        while (merges_tab_[idx].rank != MergeEntry::kEmpty) {
            if (merges_tab_[idx].key == key) return &merges_tab_[idx];
            idx = (idx + 1) & merges_mask_;
        }
        return nullptr;
    }

    void bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        if (ignore_merges_) {
            std::string mapped;
            mapped.reserve(len * 2);
            for (size_t i = 0; i < len; ++i) mapped.append(byte_to_bpe_[static_cast<uint8_t>(data[i])]);
            auto it = bpe_to_id_.find(mapped);
            if (it != bpe_to_id_.end()) {
                out.push_back(it->second);
                return;
            }
        }
        if (len == 1) {
            const int32_t id = byte_to_id_[static_cast<uint8_t>(data[0])];
            if (id >= 0) out.push_back(id);
            return;
        }
        std::vector<int32_t> sym(len), nxt(len), prv(len);
        for (size_t i = 0; i < len; ++i) {
            sym[i] = byte_to_id_[static_cast<uint8_t>(data[i])];
            nxt[i] = (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1;
            prv[i] = static_cast<int32_t>(i) - 1;
        }
        if (len <= 32) {
            while (true) {
                uint32_t best_rank = MergeEntry::kEmpty;
                int32_t best_i = -1, best_merged = -1;
                for (int32_t i = 0; i >= 0 && nxt[static_cast<size_t>(i)] >= 0; i = nxt[static_cast<size_t>(i)]) {
                    const int32_t j = nxt[static_cast<size_t>(i)];
                    if (const MergeEntry* m = find_merge(sym[static_cast<size_t>(i)], sym[static_cast<size_t>(j)])) {
                        if (m->rank < best_rank) {
                            best_rank = m->rank;
                            best_i = i;
                            best_merged = m->merged_id;
                        }
                    }
                }
                if (best_i < 0) break;
                const int32_t j = nxt[static_cast<size_t>(best_i)];
                const int32_t k = nxt[static_cast<size_t>(j)];
                sym[static_cast<size_t>(best_i)] = best_merged;
                sym[static_cast<size_t>(j)] = -1;
                nxt[static_cast<size_t>(best_i)] = k;
                if (k >= 0) prv[static_cast<size_t>(k)] = best_i;
            }
        } else {
            struct Cand {
                uint32_t rank;
                int32_t i, a, b, merged;
                bool operator>(const Cand& o) const noexcept {
                    return rank != o.rank ? rank > o.rank : i > o.i;
                }
            };
            std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
            for (size_t i = 0; i + 1 < len; ++i) {
                if (const MergeEntry* m = find_merge(sym[i], sym[i + 1])) {
                    pq.push({m->rank, static_cast<int32_t>(i), sym[i], sym[i + 1], m->merged_id});
                }
            }
            while (!pq.empty()) {
                const Cand top = pq.top();
                pq.pop();
                const int32_t i = top.i;
                const int32_t j = nxt[static_cast<size_t>(i)];
                if (sym[static_cast<size_t>(i)] != top.a || j < 0 || sym[static_cast<size_t>(j)] != top.b) continue;
                sym[static_cast<size_t>(i)] = top.merged;
                sym[static_cast<size_t>(j)] = -1;
                const int32_t k = nxt[static_cast<size_t>(j)];
                nxt[static_cast<size_t>(i)] = k;
                if (k >= 0) {
                    prv[static_cast<size_t>(k)] = i;
                    if (const MergeEntry* m = find_merge(sym[static_cast<size_t>(i)], sym[static_cast<size_t>(k)])) {
                        pq.push({m->rank, i, sym[static_cast<size_t>(i)], sym[static_cast<size_t>(k)], m->merged_id});
                    }
                }
                const int32_t p = prv[static_cast<size_t>(i)];
                if (p >= 0) {
                    if (const MergeEntry* m = find_merge(sym[static_cast<size_t>(p)], sym[static_cast<size_t>(i)])) {
                        pq.push({m->rank, p, sym[static_cast<size_t>(p)], sym[static_cast<size_t>(i)], m->merged_id});
                    }
                }
            }
        }
        for (int32_t i = 0; i >= 0; i = nxt[static_cast<size_t>(i)]) {
            if (sym[static_cast<size_t>(i)] >= 0) out.push_back(sym[static_cast<size_t>(i)]);
        }
    }

    bool ready_ = false;
    bool ignore_merges_ = true;
    PreMode pre_mode_ = PreMode::Inkling2;
    std::string byte_to_bpe_[256];
    int32_t byte_to_id_[256]{};
    std::vector<std::string> id_to_bpe_;
    std::vector<std::string> id_to_utf8_;
    std::unordered_map<std::string, int32_t> bpe_to_id_;

    mutable std::unique_ptr<std::once_flag> merges_once_ = std::make_unique<std::once_flag>();
    mutable std::vector<std::string> merges_mem_;
    mutable std::vector<MergeEntry> merges_tab_;
    mutable size_t merges_mask_ = 0;
};

} // namespace strata::glimmer
