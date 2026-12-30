// src/spec/pack_bpe_codec.cpp - see include/strata/spec/pack_bpe_codec.hpp.
#include "strata/spec/pack_bpe_codec.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <string_view>

namespace strata::spec {
namespace {

#include "pack_bpe_unicode.inc"

uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

inline bool is_L(uint32_t c) {
    if (c < 0x80u) return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    return in_ranges(kBpeUniL, c);
}
inline bool is_M(uint32_t c) {
    if (c < 0x80u) return false;
    return in_ranges(kBpeUniM, c);
}
inline bool is_N(uint32_t c) {
    if (c < 0x80u) return c >= '0' && c <= '9';
    return in_ranges(kBpeUniN, c);
}
inline bool is_S(uint32_t c) {
    if (c < 0x80u) return c == ' ' || (c >= 0x09u && c <= 0x0du) || (c >= 0x1cu && c <= 0x1fu);
    return in_ranges(kBpeUniS, c);
}
inline bool is_S_ink(uint32_t c) {
    if (c < 0x80u) return c == ' ' || (c >= 0x09u && c <= 0x0du);
    return in_ranges(kBpeUniSInk, c);
}
inline bool is_LuLt(uint32_t c) {
    if (c < 0x80u) return c >= 'A' && c <= 'Z';
    return in_ranges(kBpeUniLuLt, c);
}
inline bool is_Ll(uint32_t c) {
    if (c < 0x80u) return c >= 'a' && c <= 'z';
    return in_ranges(kBpeUniLl, c);
}
inline bool is_LmLo(uint32_t c) {
    if (c < 0x80u) return false;
    return in_ranges(kBpeUniLmLo, c);
}
inline bool is_upper_ink(uint32_t c) { return is_LuLt(c) || is_LmLo(c) || is_M(c); }
inline bool is_lower_ink(uint32_t c) { return is_Ll(c) || is_LmLo(c) || is_M(c); }
inline bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }

size_t match_contraction_ink(const std::vector<uint32_t>& c, size_t q) {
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

size_t match_pre_inkling2_at(const std::vector<uint32_t>& c, size_t i) {
    const size_t n = c.size();
    const bool has_opt_prefix = (i + 1 < n && !is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]));

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
    for (int tp = has_opt_prefix ? 1 : 0; tp >= 0; --tp) {
        size_t p = i + (size_t) tp;
        int64_t last_low = -1;
        while (p < n && is_upper_ink(c[p])) { if (is_lower_ink(c[p])) last_low = (int64_t) p; ++p; }
        if (p < n && is_Ll(c[p])) {
            size_t q = p + 1;
            while (q < n && is_lower_ink(c[q])) ++q;
            return match_contraction_ink(c, q);
        }
        if (last_low >= 0) return match_contraction_ink(c, (size_t) last_low + 1);
    }
    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
    for (int tp = has_opt_prefix ? 1 : 0; tp >= 0; --tp) {
        const size_t k0 = i + (size_t) tp;
        if (k0 < n && is_upper_ink(c[k0])) {
            size_t p = k0 + 1;
            while (p < n && is_upper_ink(c[p])) ++p;
            size_t q = p;
            while (q < n && is_lower_ink(c[q])) ++q;
            return match_contraction_ink(c, q);
        }
    }
    // Branch 3: \p{N}{1,3}
    if (is_N(c[i])) {
        size_t k = i + 1;
        while (k < n && k - i < 3 && is_N(c[k])) ++k;
        return k;
    }
    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    auto is_punct_sym = [](uint32_t cp) { return !is_S_ink(cp) && !is_L(cp) && !is_N(cp); };
    size_t k = (c[i] == ' ' && i + 1 < n && is_punct_sym(c[i + 1])) ? (i + 1) : i;
    if (k < n && is_punct_sym(c[k])) {
        while (k < n && is_punct_sym(c[k])) ++k;
        while (k < n && (c[k] == '\r' || c[k] == '\n' || c[k] == '/')) ++k;
        return k;
    }
    // Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
    size_t w = i;
    while (w < n && is_S_ink(c[w])) ++w;
    if (w == i) return i + 1;
    for (size_t j = w; j > i; --j) if (is_crlf(c[j - 1])) return j;
    return (w == n || w - i < 2) ? w : (w - 1);
}

void build_byte_level_tables(std::string (&byte_to_bpe)[256], int16_t (&uni_to_byte)[512]) {
    bool kept[256]{};
    uint32_t cp_of[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
    std::fill_n(uni_to_byte, 512, (int16_t) -1);
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = cp_of[b];
        byte_to_bpe[b] = (cp < 0x80u) ? std::string(1, (char) cp)
                                      : std::string{(char) (0xC0u | (cp >> 6)), (char) (0x80u | (cp & 0x3Fu))};
        uni_to_byte[cp] = (int16_t) b;
    }
}

void parse_token_type_json(const std::string& buf, std::vector<int32_t>& out) {
    out.clear();
    for (const char *p = buf.data(), *end = p + buf.size(); p < end;) {
        while (p < end && (*p < '0' || *p > '9') && *p != '-') ++p;
        if (p >= end) break;
        const bool neg = (*p == '-'); if (neg) ++p;
        if (p >= end || *p < '0' || *p > '9') continue;
        int32_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
        out.push_back(neg ? -v : v);
    }
}

void append_utf8(uint32_t cp, std::string& s) {
    if (cp < 0x80u) {
        s.push_back((char) cp);
    } else if (cp < 0x800u) {
        s.push_back((char) (0xC0u | (cp >> 6)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back((char) (0xE0u | (cp >> 12)));
        s.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back((char) (0xF0u | (cp >> 18)));
        s.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

bool read_file_all(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz < 0) return false;
    out.resize((size_t) sz);
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(out.data(), sz)) return false;
    return true;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool parse_hex4(const char* p, const char* end, uint32_t& out) {
    if (end - p < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const int h = hex_val(p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t) h;
    }
    out = v;
    return true;
}

bool parse_json_string(const char*& p, const char* end, std::string& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
        const char c = *p++;
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= end) return false;
        const char esc = *p++;
        switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(p, end, cp)) return false;
            p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                uint32_t lo = 0;
                if (parse_hex4(p + 2, end, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                    p += 6;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                }
            }
            append_utf8(cp, out);
            break;
        }
        default:
            return false;
        }
    }
    return false;
}

void skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
}

void decode_utf8_lossless(const char* s, size_t n, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    cps.reserve(n);
    offs.reserve(n + 1);
    size_t i = 0;
    while (i < n) {
        offs.push_back(i);
        const uint8_t b0 = (uint8_t) s[i];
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
            const uint8_t bk = (uint8_t) s[i + k];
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

size_t match_pre_at(const std::vector<uint32_t>& c, size_t i, bool with_m) {
    const size_t n = c.size();
    auto is_lm = [&](uint32_t cp) { return is_L(cp) || (with_m && is_M(cp)); };
    auto is_other = [&](uint32_t cp) { return !is_S(cp) && !is_lm(cp) && !is_N(cp); };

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
    if (w == n) return w;
    if (w - i >= 2) return w - 1;
    return w;
}

bool decode_bpe_str_to_utf8(const std::string& bpe, const int16_t (&uni_to_byte)[512], std::string& out) {
    out.clear();
    out.reserve(bpe.size());
    size_t i = 0;
    const size_t n = bpe.size();
    while (i < n) {
        const uint8_t b0 = (uint8_t) bpe[i];
        uint32_t cp = 0;
        size_t step = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((uint32_t) (b0 & 0x1Fu) << 6) | ((uint8_t) bpe[i + 1] & 0x3Fu);
            step = 2;
        } else {
            return false;
        }
        if (cp >= 512u || uni_to_byte[cp] < 0) return false;
        out.push_back((char) uni_to_byte[cp]);
        i += step;
    }
    return true;
}

}  // namespace

bool PackBpeCodec::load(const std::string& pack_or_tok_dir, std::string& err) {
    namespace fs = std::filesystem;
    ready_ = false;
    merges_mem_.clear();
    merges_tab_.clear();
    merges_mask_ = 0;
    merges_once_ = std::make_unique<std::once_flag>();

    fs::path dir(pack_or_tok_dir);
    if (fs::exists(dir / "tokenizer" / "vocab.json")) dir = dir / "tokenizer";
    const fs::path vocab_path = dir / "vocab.json";
    if (!fs::exists(vocab_path)) {
        err = "PackBpeCodec: vocab.json not found in " + dir.string();
        return false;
    }
    merges_path_ = (dir / "merges.txt").string();

    ignore_merges_ = true;
    pre_mode_ = PreMode::Qwen35;
    std::string meta;
    if (read_file_all((dir / "tokenizer.json").string(), meta)) {
        if (meta.find("\"ignore_merges\": false") != std::string::npos ||
            meta.find("\"ignore_merges\":false") != std::string::npos) {
            ignore_merges_ = false;
        }
        if (meta.find("\"pre\": \"qwen2\"") != std::string::npos ||
            meta.find("\"pre\":\"qwen2\"") != std::string::npos) {
            pre_mode_ = PreMode::Qwen2;
        } else if (meta.find("\"pre\": \"inkling2\"") != std::string::npos ||
                   meta.find("\"pre\":\"inkling2\"") != std::string::npos ||
                   meta.find("\"pre\": \"gpt4o\"") != std::string::npos ||
                   meta.find("\"pre\":\"gpt4o\"") != std::string::npos ||
                   meta.find("\"pre\": \"llama4\"") != std::string::npos ||
                   meta.find("\"pre\":\"llama4\"") != std::string::npos) {
            pre_mode_ = PreMode::Inkling2;
        }
    }

    std::vector<int32_t> token_types;
    std::string types_buf;
    if (read_file_all((dir / "token_type.json").string(), types_buf)) {
        parse_token_type_json(types_buf, token_types);
    }

    int16_t uni_to_byte[512];
    build_byte_level_tables(byte_to_bpe_, uni_to_byte);
    for (int b = 0; b < 256; ++b) byte_to_id_[b] = -1;

    std::string buf;
    if (!read_file_all(vocab_path.string(), buf)) {
        err = "PackBpeCodec: cannot read " + vocab_path.string();
        return false;
    }
    const char* p = buf.data();
    const char* end = p + buf.size();
    skip_ws(p, end);
    if (p >= end || *p != '{') {
        err = "PackBpeCodec: vocab.json is not a JSON object";
        return false;
    }
    ++p;

    struct TokPair { std::string tok; int32_t id; };
    std::vector<TokPair> pairs;
    pairs.reserve(250000);
    int32_t max_id = -1;
    std::string key;
    while (p < end) {
        skip_ws(p, end);
        if (p < end && *p == '}') { ++p; break; }
        if (!parse_json_string(p, end, key)) {
            err = "PackBpeCodec: invalid key in vocab.json";
            return false;
        }
        skip_ws(p, end);
        if (p >= end || *p != ':') {
            err = "PackBpeCodec: missing ':' in vocab.json";
            return false;
        }
        ++p;
        skip_ws(p, end);
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') {
            err = "PackBpeCodec: invalid id in vocab.json";
            return false;
        }
        int64_t id_val = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            id_val = id_val * 10 + (*p - '0');
            ++p;
        }
        if (neg) id_val = -id_val;
        if (id_val >= 0 && id_val < (1 << 24)) {
            const int32_t id = (int32_t) id_val;
            if (id > max_id) max_id = id;
            pairs.push_back({std::move(key), id});
            key.clear();
        }
        skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (max_id < 0) {
        err = "PackBpeCodec: empty vocab.json";
        return false;
    }

    std::vector<std::string> tokens((size_t) max_id + 1);
    for (auto& kv : pairs) tokens[(size_t) kv.id] = std::move(kv.tok);
    const std::string_view pre_sv = (pre_mode_ == PreMode::Qwen2) ? "qwen2"
                                  : (pre_mode_ == PreMode::Inkling2) ? "inkling2" : "qwen35";
    const std::string saved_merges = std::move(merges_path_);
    const bool ok = load_from_memory(tokens, {}, pre_sv, ignore_merges_,
                                     token_types.empty() ? nullptr : &token_types, &err);
    merges_path_ = std::move(saved_merges);
    return ok;
}

bool PackBpeCodec::load_from_memory(const std::vector<std::string>& tokens,
                                    std::vector<std::string> merges,
                                    std::string_view pre_type,
                                    bool ignore_merges,
                                    const std::vector<int32_t>* token_types,
                                    std::string* err) {
    ready_ = false; merges_path_.clear(); merges_mem_.clear(); merges_tab_.clear(); merges_mask_ = 0;
    merges_once_ = std::make_unique<std::once_flag>();
    if (tokens.empty()) { if (err) *err = "PackBpeCodec: empty token list"; return false; }
    ignore_merges_ = ignore_merges;
    pre_mode_ = (pre_type == "qwen2") ? PreMode::Qwen2
              : (pre_type == "inkling2" || pre_type == "gpt4o" || pre_type == "llama4") ? PreMode::Inkling2
                                                                                        : PreMode::Qwen35;
    int16_t uni_to_byte[512];
    build_byte_level_tables(byte_to_bpe_, uni_to_byte);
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
            bpe_to_id_[tok] = (int32_t) i;
            id_to_utf8_[i] = decode_bpe_str_to_utf8(tok, uni_to_byte, decoded) ? decoded : tok;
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

bool PackBpeCodec::preload_merges() const {
    if (!ready_) return false;
    ensure_merges();
    return merges_mask_ != 0;
}

void PackBpeCodec::ensure_merges() const {
    std::call_once(*merges_once_, [&] {
        std::string a, b, ab;
        uint32_t rank = 0;
        auto insert_line = [&](const char* p, const char* trim_end) {
            if (trim_end <= p || (trim_end - p >= 8 && std::memcmp(p, "#version", 8) == 0)) return;
            const char* sp = (const char*) std::memchr(p, ' ', (size_t) (trim_end - p));
            if (sp == nullptr || sp <= p || sp + 1 >= trim_end) return;
            a.assign(p, (size_t) (sp - p));
            b.assign(sp + 1, (size_t) (trim_end - (sp + 1)));
            auto ia = bpe_to_id_.find(a);
            auto ib = bpe_to_id_.find(b);
            if (ia != bpe_to_id_.end() && ib != bpe_to_id_.end()) {
                ab.clear();
                ab.reserve(a.size() + b.size());
                ab.append(a);
                ab.append(b);
                auto iab = bpe_to_id_.find(ab);
                if (iab != bpe_to_id_.end()) {
                    const uint64_t key = ((uint64_t) (uint32_t) ia->second << 32) | (uint32_t) ib->second;
                    size_t idx = (size_t) mix64(key) & merges_mask_;
                    while (merges_tab_[idx].rank != MergeEntry::kEmpty && merges_tab_[idx].key != key) {
                        idx = (idx + 1) & merges_mask_;
                    }
                    if (merges_tab_[idx].rank == MergeEntry::kEmpty) {
                        merges_tab_[idx] = {key, rank, iab->second};
                    }
                }
            }
            ++rank;
        };

        if (!merges_mem_.empty()) {
            size_t cap = 16;
            while (cap < (merges_mem_.size() + 16) * 2) cap <<= 1;
            merges_tab_.assign(cap, MergeEntry{});
            merges_mask_ = cap - 1;
            for (const std::string& line : merges_mem_) {
                const char* p = line.data();
                const char* trim_end = p + line.size();
                if (trim_end > p && trim_end[-1] == '\r') --trim_end;
                insert_line(p, trim_end);
            }
            std::vector<std::string>().swap(merges_mem_);
            return;
        }

        std::string buf;
        if (merges_path_.empty() || !read_file_all(merges_path_, buf)) return;

        size_t n_lines = 0;
        for (char c : buf) if (c == '\n') ++n_lines;
        size_t cap = 16;
        while (cap < (n_lines + 16) * 2) cap <<= 1;
        merges_tab_.assign(cap, MergeEntry{});
        merges_mask_ = cap - 1;

        const char* p = buf.data();
        const char* end = p + buf.size();
        while (p < end) {
            const char* nl = (const char*) std::memchr(p, '\n', (size_t) (end - p));
            const char* line_end = nl ? nl : end;
            const char* trim_end = line_end;
            if (trim_end > p && trim_end[-1] == '\r') --trim_end;
            insert_line(p, trim_end);
            p = nl ? (nl + 1) : end;
        }
    });
}

const PackBpeCodec::MergeEntry* PackBpeCodec::find_merge(int32_t a, int32_t b) const {
    if (merges_tab_.empty()) return nullptr;
    const uint64_t key = ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
    size_t idx = (size_t) mix64(key) & merges_mask_;
    while (merges_tab_[idx].rank != MergeEntry::kEmpty) {
        if (merges_tab_[idx].key == key) return &merges_tab_[idx];
        idx = (idx + 1) & merges_mask_;
    }
    return nullptr;
}

void PackBpeCodec::bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;
    if (ignore_merges_) {
        std::string mapped;
        mapped.reserve(len * 2);
        for (size_t i = 0; i < len; ++i) mapped.append(byte_to_bpe_[(uint8_t) data[i]]);
        auto it = bpe_to_id_.find(mapped);
        if (it != bpe_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    if (len == 1) {
        const int32_t id = byte_to_id_[(uint8_t) data[0]];
        if (id >= 0) out.push_back(id);
        return;
    }

    std::vector<int32_t> sym(len);
    std::vector<int32_t> nxt(len);
    std::vector<int32_t> prv(len);
    for (size_t i = 0; i < len; ++i) {
        sym[i] = byte_to_id_[(uint8_t) data[i]];
        nxt[i] = (i + 1 < len) ? (int32_t) (i + 1) : -1;
        prv[i] = (int32_t) i - 1;
    }

    if (len <= 32) {
        while (true) {
            uint32_t best_rank = MergeEntry::kEmpty;
            int32_t best_i = -1;
            int32_t best_merged = -1;
            for (int32_t i = 0; i >= 0 && nxt[(size_t) i] >= 0; i = nxt[(size_t) i]) {
                const int32_t j = nxt[(size_t) i];
                if (const MergeEntry* m = find_merge(sym[(size_t) i], sym[(size_t) j])) {
                    if (m->rank < best_rank) {
                        best_rank = m->rank;
                        best_i = i;
                        best_merged = m->merged_id;
                    }
                }
            }
            if (best_i < 0) break;
            const int32_t j = nxt[(size_t) best_i];
            const int32_t k = nxt[(size_t) j];
            sym[(size_t) best_i] = best_merged;
            sym[(size_t) j] = -1;
            nxt[(size_t) best_i] = k;
            if (k >= 0) prv[(size_t) k] = best_i;
        }
    } else {
        struct Cand {
            uint32_t rank;
            int32_t i;
            int32_t a;
            int32_t b;
            int32_t merged;
            bool operator>(const Cand& o) const {
                return rank != o.rank ? rank > o.rank : i > o.i;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        for (size_t i = 0; i + 1 < len; ++i) {
            if (const MergeEntry* m = find_merge(sym[i], sym[i + 1])) {
                pq.push({m->rank, (int32_t) i, sym[i], sym[i + 1], m->merged_id});
            }
        }
        while (!pq.empty()) {
            const Cand top = pq.top();
            pq.pop();
            const int32_t i = top.i;
            const int32_t j = nxt[(size_t) i];
            if (sym[(size_t) i] != top.a || j < 0 || sym[(size_t) j] != top.b) continue;
            sym[(size_t) i] = top.merged;
            sym[(size_t) j] = -1;
            const int32_t k = nxt[(size_t) j];
            nxt[(size_t) i] = k;
            if (k >= 0) {
                prv[(size_t) k] = i;
                if (const MergeEntry* m = find_merge(sym[(size_t) i], sym[(size_t) k])) {
                    pq.push({m->rank, i, sym[(size_t) i], sym[(size_t) k], m->merged_id});
                }
            }
            const int32_t p = prv[(size_t) i];
            if (p >= 0) {
                if (const MergeEntry* m = find_merge(sym[(size_t) p], sym[(size_t) i])) {
                    pq.push({m->rank, p, sym[(size_t) p], sym[(size_t) i], m->merged_id});
                }
            }
        }
    }

    for (int32_t i = 0; i >= 0; i = nxt[(size_t) i]) {
        if (sym[(size_t) i] >= 0) out.push_back(sym[(size_t) i]);
    }
}

bool PackBpeCodec::piece(int32_t id, const char** data, size_t* len) const {
    if (!ready_ || id < 0 || (size_t) id >= id_to_bpe_.size()) return false;
    const std::string& s = id_to_bpe_[(size_t) id];
    if (s.empty()) return false;
    *data = s.data();
    *len = s.size();
    return true;
}

bool PackBpeCodec::decode(const int32_t* ids, size_t n, std::string& out) const {
    if (!ready_) return false;
    out.clear();
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = ids[i];
        if (id >= 0 && (size_t) id < id_to_utf8_.size()) out.append(id_to_utf8_[(size_t) id]);
    }
    return true;
}

bool PackBpeCodec::encode(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (!ready_) return false;
    out.clear();
    if (len == 0) return true;
    ensure_merges();

    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    decode_utf8_lossless(data, len, cps, offs);
    out.reserve(len / 3 + 16);

    std::unordered_map<std::string_view, std::vector<int32_t>> local_cache;
    local_cache.reserve(4096);
    std::vector<int32_t> tmp;

    const size_t ncp = cps.size();
    size_t i = 0;
    while (i < ncp) {
        const size_t j = (pre_mode_ == PreMode::Inkling2)
                                   ? match_pre_inkling2_at(cps, i)
                                   : match_pre_at(cps, i, pre_mode_ == PreMode::Qwen35);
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

ShadowCodec PackBpeCodec::shadow_codec() const {
    ShadowCodec c;
    c.ctx = const_cast<PackBpeCodec*>(this);
    c.piece = [](void* ctx, int32_t id, const char** data, size_t* len) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->piece(id, data, len);
    };
    c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->decode(ids, n, out);
    };
    c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->encode(data, len, out);
    };
    return c;
}

}  // namespace strata::spec
