// =============================================================================
// engine/src/nemochonk/nemochonk_tekken.cpp
//
// Tier 2 Native Tekken BPE Tokenizer, Streaming UTF-8 Detokenizer, and
// OpenAI-Compatible Tekken Chat / Tool-Call Formatter & Parser.
// =============================================================================

#include "strata/nemochonk/nemochonk_tekken.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace strata::nemochonk {

namespace {

// -----------------------------------------------------------------------------
// Fast Hashing, Base64 Decoding & JSON Utilities
// -----------------------------------------------------------------------------
inline uint64_t fnv1a_bytes(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdull;
    h ^= (h >> 33);
    return h;
}

inline int b64_val(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
    if (c >= '0' && c <= '9') return 52 + (c - '0');
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool decode_base64(std::string_view in, std::string& out) {
    out.clear();
    out.reserve((in.size() * 3u) / 4u + 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        const int v = b64_val(c);
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

inline std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// -----------------------------------------------------------------------------
// Streaming JSON Scanner for `tekken.json` (Handles 262K+ Entries Quickly)
// -----------------------------------------------------------------------------
struct ParsedConfig {
    uint32_t    default_vocab_size         = 0u;
    uint32_t    num_vocab_tokens           = 0u;
    uint32_t    default_num_special_tokens = 0u;
    bool        has_num_special            = false;
    std::string pattern;
    std::string version;
};

struct ParsedVocabEntry {
    int64_t     rank        = -1;
    int64_t     explicit_id = -1;
    bool        has_bytes   = false;
    std::string raw_bytes;
};

struct ParsedSpecialEntry {
    int64_t     rank        = -1;
    int64_t     explicit_id = -1;
    std::string token_str;
};

class TekkenJsonScanner {
public:
    TekkenJsonScanner(const char* p, size_t n) noexcept : p_(p), e_(p + n) {}

    bool parse_root(
        ParsedConfig&                    cfg_out,
        std::vector<ParsedSpecialEntry>& specials_out,
        std::vector<ParsedVocabEntry>&   vocab_out,
        std::string&                     nested_json_str_out,
        bool&                            has_nested_json_str_out,
        std::string&                     err_out
    ) {
        has_nested_json_str_out = false;
        skip_ws();
        if (p_ >= e_ || *p_ != '{') {
            err_out = "Tekken JSON root is not an object";
            return false;
        }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '"') {
                err_out = "Expected object key in Tekken JSON";
                return false;
            }
            std::string key;
            if (!read_string(key, err_out)) return false;
            skip_ws();
            if (p_ >= e_ || *p_ != ':') {
                err_out = "Expected ':' after key '" + key + "'";
                return false;
            }
            ++p_;
            skip_ws();

            if (key == "config") {
                if (!parse_config_obj(cfg_out, err_out)) return false;
            } else if (key == "special_tokens") {
                if (!parse_special_array(specials_out, err_out)) return false;
            } else if (key == "vocab") {
                if (!parse_vocab_array(vocab_out, err_out)) return false;
            } else if (key == "default_vocab_size" || key == "vocab_size") {
                int64_t v = 0;
                if (!read_int(v, err_out)) return false;
                if (v > 0) cfg_out.default_vocab_size = static_cast<uint32_t>(v);
            } else if (key == "default_num_special_tokens" || key == "tekken_num_special_tokens" ||
                       key == "tekken_special_tokens") {
                int64_t v = 0;
                if (!read_int(v, err_out)) return false;
                if (v >= 0) {
                    cfg_out.default_num_special_tokens = static_cast<uint32_t>(v);
                    cfg_out.has_num_special = true;
                }
            } else if (key == "tekken_json" || key == "tokenizer_json" ||
                       key == "tekken" || key == "tokenizer") {
                if (p_ < e_ && *p_ == '"') {
                    std::string s;
                    if (!read_string(s, err_out)) return false;
                    if (!s.empty() && s.find("\"vocab\"") != std::string::npos) {
                        nested_json_str_out = std::move(s);
                        has_nested_json_str_out = true;
                    }
                } else if (p_ < e_ && *p_ == '{') {
                    const char* obj_start = p_;
                    if (!skip_value(err_out)) return false;
                    std::string_view obj_sv(obj_start, static_cast<size_t>(p_ - obj_start));
                    if (obj_sv.find("\"vocab\"") != std::string_view::npos) {
                        nested_json_str_out.assign(obj_sv);
                        has_nested_json_str_out = true;
                    }
                } else {
                    if (!skip_value(err_out)) return false;
                }
            } else {
                if (!skip_value(err_out)) return false;
            }

            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == '}') {
                ++p_;
                break;
            }
            err_out = "Expected ',' or '}' at Tekken JSON root";
            return false;
        }
        return true;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    bool read_string(std::string& out, std::string& err) {
        if (p_ >= e_ || *p_ != '"') {
            err = "Expected string";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) {
                    err = "Unterminated escape";
                    return false;
                }
                const char c = *p_++;
                switch (c) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (e_ - p_ < 4) {
                            err = "Short unicode escape";
                            return false;
                        }
                        auto hex4 = [&](const char* q, uint32_t& val) -> bool {
                            val = 0u;
                            for (int i = 0; i < 4; ++i) {
                                const unsigned char ch = static_cast<unsigned char>(q[i]);
                                val <<= 4;
                                if (ch >= '0' && ch <= '9') val |= (ch - '0');
                                else if (ch >= 'a' && ch <= 'f') val |= (10u + ch - 'a');
                                else if (ch >= 'A' && ch <= 'F') val |= (10u + ch - 'A');
                                else return false;
                            }
                            return true;
                        };
                        uint32_t cp = 0u;
                        if (!hex4(p_, cp)) {
                            err = "Bad unicode escape";
                            return false;
                        }
                        p_ += 4;
                        if (cp >= 0xD800u && cp < 0xDC00u && e_ - p_ >= 6 &&
                            p_[0] == '\\' && p_[1] == 'u') {
                            uint32_t lo = 0u;
                            if (hex4(p_ + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                                p_ += 6;
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default:
                        err = "Invalid JSON escape";
                        return false;
                }
            } else {
                const char* s = p_;
                while (p_ < e_ && *p_ != '"' && *p_ != '\\') {
                    ++p_;
                }
                out.append(s, static_cast<size_t>(p_ - s));
            }
        }
        if (p_ >= e_ || *p_ != '"') {
            err = "Unterminated JSON string";
            return false;
        }
        ++p_;
        return true;
    }

    bool read_int(int64_t& out, std::string& err) {
        skip_ws();
        if (p_ >= e_) {
            err = "Unexpected EOF reading integer";
            return false;
        }
        bool neg = false;
        if (*p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= e_ || *p_ < '0' || *p_ > '9') {
            err = "Expected integer";
            return false;
        }
        uint64_t val = 0ull;
        while (p_ < e_ && *p_ >= '0' && *p_ <= '9') {
            val = val * 10ull + static_cast<uint64_t>(*p_ - '0');
            ++p_;
        }
        // Skip optional fractional/exponent if float given
        if (p_ < e_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) {
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
        }
        out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
        return true;
    }

    bool skip_value(std::string& err) {
        skip_ws();
        if (p_ >= e_) {
            err = "Unexpected EOF";
            return false;
        }
        const char c = *p_;
        if (c == '"') {
            ++p_;
            while (p_ < e_) {
                if (*p_ == '\\') {
                    p_ += 2;
                    continue;
                }
                if (*p_ == '"') {
                    ++p_;
                    return true;
                }
                ++p_;
            }
            err = "Unterminated string";
            return false;
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            for (;;) {
                skip_ws();
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ >= e_ || *p_ != ':') { err = "Expected ':'"; return false; }
                ++p_;
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; return true; }
                err = "Expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            for (;;) {
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; return true; }
                err = "Expected ',' or ']'";
                return false;
            }
        }
        if (c == 't' && e_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && e_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && e_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (*p_ == '-') ++p_;
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            return true;
        }
        err = "Invalid JSON token";
        return false;
    }

    bool parse_config_obj(ParsedConfig& cfg, std::string& err) {
        if (p_ >= e_ || *p_ != '{') return skip_value(err);
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == '}') { ++p_; return true; }
        std::string key;
        for (;;) {
            skip_ws();
            if (!read_string(key, err)) return false;
            skip_ws();
            if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in config"; return false; }
            ++p_;
            skip_ws();
            if (key == "default_vocab_size") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v > 0) cfg.default_vocab_size = static_cast<uint32_t>(v);
            } else if (key == "num_vocab_tokens") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v > 0) cfg.num_vocab_tokens = static_cast<uint32_t>(v);
            } else if (key == "default_num_special_tokens" || key == "num_special_tokens") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v >= 0) {
                    cfg.default_num_special_tokens = static_cast<uint32_t>(v);
                    cfg.has_num_special = true;
                }
            } else if (key == "pattern") {
                if (p_ < e_ && *p_ == '"') {
                    if (!read_string(cfg.pattern, err)) return false;
                } else if (!skip_value(err)) {
                    return false;
                }
            } else if (key == "version") {
                if (p_ < e_ && *p_ == '"') {
                    if (!read_string(cfg.version, err)) return false;
                } else if (!skip_value(err)) {
                    return false;
                }
            } else {
                if (!skip_value(err)) return false;
            }
            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == '}') { ++p_; break; }
            err = "Expected ',' or '}' in config";
            return false;
        }
        return true;
    }

    bool parse_special_array(std::vector<ParsedSpecialEntry>& out, std::string& err) {
        if (p_ >= e_ || *p_ != '[') { err = "Expected '[' for special_tokens"; return false; }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return true; }
        std::string key;
        std::string tmp;
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '{') { err = "Expected object in special_tokens"; return false; }
            ++p_;
            skip_ws();
            ParsedSpecialEntry entry{};
            if (p_ < e_ && *p_ != '}') {
                for (;;) {
                    skip_ws();
                    if (!read_string(key, err)) return false;
                    skip_ws();
                    if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in special_tokens"; return false; }
                    ++p_;
                    skip_ws();
                    if (key == "rank") {
                        if (!read_int(entry.rank, err)) return false;
                    } else if (key == "id") {
                        if (!read_int(entry.explicit_id, err)) return false;
                    } else if (key == "token_str") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(entry.token_str, err)) return false;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else if (key == "token_bytes") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(tmp, err)) return false;
                            if (entry.token_str.empty()) {
                                (void)decode_base64(tmp, entry.token_str);
                            }
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else {
                        if (!skip_value(err)) return false;
                    }
                    skip_ws();
                    if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < e_ && *p_ == '}') { ++p_; break; }
                    err = "Expected ',' or '}' in special_tokens entry";
                    return false;
                }
            } else if (p_ < e_) {
                ++p_;
            }
            out.push_back(std::move(entry));
            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == ']') { ++p_; break; }
            err = "Expected ',' or ']' in special_tokens";
            return false;
        }
        return true;
    }

    bool parse_vocab_array(std::vector<ParsedVocabEntry>& out, std::string& err) {
        if (p_ >= e_ || *p_ != '[') { err = "Expected '[' for vocab"; return false; }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return true; }
        std::string key;
        std::string b64_tmp;
        std::string str_tmp;
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '{') { err = "Expected object in vocab"; return false; }
            ++p_;
            skip_ws();
            ParsedVocabEntry entry{};
            bool has_b64 = false;
            bool has_str = false;
            b64_tmp.clear();
            str_tmp.clear();

            if (p_ < e_ && *p_ != '}') {
                for (;;) {
                    skip_ws();
                    if (!read_string(key, err)) return false;
                    skip_ws();
                    if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in vocab entry"; return false; }
                    ++p_;
                    skip_ws();
                    if (key == "rank") {
                        if (!read_int(entry.rank, err)) return false;
                    } else if (key == "id") {
                        if (!read_int(entry.explicit_id, err)) return false;
                    } else if (key == "token_bytes") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(b64_tmp, err)) return false;
                            has_b64 = true;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else if (key == "token_str") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(str_tmp, err)) return false;
                            has_str = true;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else {
                        if (!skip_value(err)) return false;
                    }
                    skip_ws();
                    if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < e_ && *p_ == '}') { ++p_; break; }
                    err = "Expected ',' or '}' in vocab entry";
                    return false;
                }
            } else if (p_ < e_) {
                ++p_;
            }

            if (has_b64) {
                if (decode_base64(b64_tmp, entry.raw_bytes)) {
                    entry.has_bytes = true;
                }
            }
            if (!entry.has_bytes && has_str) {
                entry.raw_bytes = std::move(str_tmp);
                entry.has_bytes = true;
            }
            out.push_back(std::move(entry));

            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == ']') { ++p_; break; }
            err = "Expected ',' or ']' in vocab";
            return false;
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Unicode Pre-Tokenizer Classifier (Tekken Regex Equivalent)
// -----------------------------------------------------------------------------
enum class CpCat : uint8_t {
    Newline,
    Space,
    Number,
    LetterUpper,
    LetterLower,
    LetterOther,
    Other
};

struct DecodedCp {
    uint32_t cp   = 0u;
    uint32_t len  = 1u;
    CpCat    cat  = CpCat::Other;
};

inline bool is_unicode_ws(uint32_t cp) noexcept {
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == '\n' || cp == '\r') {
        return true;
    }
    if (cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return false;
}

inline CpCat classify_cp(uint32_t cp) noexcept {
    if (cp == '\r' || cp == '\n') return CpCat::Newline;
    if (is_unicode_ws(cp)) return CpCat::Space;
    if ((cp >= '0' && cp <= '9') ||
        (cp >= 0x0660u && cp <= 0x0669u) ||
        (cp >= 0x06F0u && cp <= 0x06F9u) ||
        (cp >= 0xFF10u && cp <= 0xFF19u)) {
        return CpCat::Number;
    }
    if (cp >= 'A' && cp <= 'Z') return CpCat::LetterUpper;
    if (cp >= 'a' && cp <= 'z') return CpCat::LetterLower;
    if (cp >= 0x00C0u && cp <= 0x00D6u) return CpCat::LetterUpper;
    if (cp >= 0x00D8u && cp <= 0x00DEu) return CpCat::LetterUpper;
    if (cp >= 0x00DFu && cp <= 0x00F6u) return CpCat::LetterLower;
    if (cp >= 0x00F8u && cp <= 0x00FFu) return CpCat::LetterLower;
    if (cp >= 0x0100u && cp <= 0x024Fu) {
        return ((cp & 1u) == 0u) ? CpCat::LetterUpper : CpCat::LetterLower;
    }
    if (cp >= 0x0400u && cp <= 0x042Fu) return CpCat::LetterUpper;
    if (cp >= 0x0430u && cp <= 0x045Fu) return CpCat::LetterLower;
    if ((cp >= 0x0370u && cp <= 0x1FFFu) ||
        (cp >= 0x2C00u && cp <= 0x2DFFu) ||
        (cp >= 0x3040u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) ||
        (cp >= 0xFF41u && cp <= 0xFF5Au) ||
        (cp >= 0xFF66u && cp <= 0xFFDCu) ||
        (cp >= 0x20000u && cp <= 0x2EBFFu)) {
        if (cp >= 0xFF21u && cp <= 0xFF3Au) return CpCat::LetterUpper;
        if (cp >= 0xFF41u && cp <= 0xFF5Au) return CpCat::LetterLower;
        return CpCat::LetterOther;
    }
    return CpCat::Other;
}

inline DecodedCp decode_utf8_at(std::string_view s, size_t pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        return DecodedCp{b0, 1u, classify_cp(b0)};
    }
    auto is_cont = [&](size_t idx) -> bool {
        return idx < s.size() && (static_cast<uint8_t>(s[idx]) & 0xC0u) == 0x80u;
    };
    if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && is_cont(pos + 1u)) {
        const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                            static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu);
        return DecodedCp{cp, 2u, classify_cp(cp)};
    }
    if ((b0 & 0xF0u) == 0xE0u && is_cont(pos + 1u) && is_cont(pos + 2u)) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if (!((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 > 0x9Fu))) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu);
            return DecodedCp{cp, 3u, classify_cp(cp)};
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && is_cont(pos + 1u) &&
        is_cont(pos + 2u) && is_cont(pos + 3u)) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if (!((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 > 0x8Fu))) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu) << 6) |
                                static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3u]) & 0x3Fu);
            return DecodedCp{cp, 4u, classify_cp(cp)};
        }
    }
    return DecodedCp{b0, 1u, CpCat::Other};
}

inline bool is_letter(CpCat c) noexcept {
    return c == CpCat::LetterUpper || c == CpCat::LetterLower || c == CpCat::LetterOther;
}
inline bool is_upper_or_other_letter(CpCat c) noexcept {
    return c == CpCat::LetterUpper || c == CpCat::LetterOther;
}
inline bool is_lower_or_other_letter(CpCat c) noexcept {
    return c == CpCat::LetterLower || c == CpCat::LetterOther;
}
inline bool is_ws_cat(CpCat c) noexcept {
    return c == CpCat::Space || c == CpCat::Newline;
}

// Advances one Tekken pre-tokenizer slice starting at `pos` inside `text`
size_t next_tekken_pretoken_end(
    std::string_view text,
    size_t           pos,
    uint32_t         digit_max_len
) noexcept {
    const size_t n = text.size();
    if (pos >= n) return n;

    const DecodedCp c0 = decode_utf8_at(text, pos);

    // Branches 1 & 2: [^\r\n\p{L}\p{N}]? (letter run)
    auto match_letter_branch = [&](size_t start) -> size_t {
        size_t p = start;
        // Branch 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        size_t p1 = start;
        bool seen_lower = false;
        while (p1 < n) {
            const DecodedCp dc = decode_utf8_at(text, p1);
            if (!is_letter(dc.cat)) break;
            if (is_lower_or_other_letter(dc.cat)) {
                seen_lower = true;
            } else if (seen_lower) {
                break; // Upper after lower ends Branch 1
            }
            p1 += dc.len;
        }
        if (seen_lower && p1 > start) return p1;

        // Branch 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        size_t p2 = start;
        bool seen_upper = false;
        bool in_lower2  = false;
        while (p2 < n) {
            const DecodedCp dc = decode_utf8_at(text, p2);
            if (!is_letter(dc.cat)) break;
            if (is_upper_or_other_letter(dc.cat) && !in_lower2) {
                seen_upper = true;
            } else if (is_lower_or_other_letter(dc.cat)) {
                if (!seen_upper) break;
                in_lower2 = true;
            } else {
                break;
            }
            p2 += dc.len;
        }
        if (seen_upper && p2 > start) return p2;
        return p;
    };

    if (is_letter(c0.cat)) {
        const size_t end = match_letter_branch(pos);
        if (end > pos) return end;
    } else if (c0.cat != CpCat::Newline && c0.cat != CpCat::Number) {
        const size_t after_prefix = pos + c0.len;
        if (after_prefix < n) {
            const DecodedCp c1 = decode_utf8_at(text, after_prefix);
            if (is_letter(c1.cat)) {
                const size_t end = match_letter_branch(after_prefix);
                if (end > after_prefix) return end;
            }
        }
    }

    // Branch 3: \p{N}{1,digit_max_len}
    if (c0.cat == CpCat::Number) {
        size_t p = pos;
        uint32_t cnt = 0u;
        while (p < n && cnt < digit_max_len) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (dc.cat != CpCat::Number) break;
            p += dc.len;
            ++cnt;
        }
        if (p > pos) return p;
    }

    // Branch 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        size_t p = pos;
        if (c0.cp == ' ') {
            p += c0.len;
        }
        if (p < n) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (!is_ws_cat(dc.cat) && !is_letter(dc.cat) && dc.cat != CpCat::Number) {
                while (p < n) {
                    const DecodedCp d2 = decode_utf8_at(text, p);
                    if (is_ws_cat(d2.cat) || is_letter(d2.cat) || d2.cat == CpCat::Number) break;
                    p += d2.len;
                }
                while (p < n && (text[p] == '\r' || text[p] == '\n' || text[p] == '/')) {
                    ++p;
                }
                return p;
            }
        }
    }

    // Branch 5: \s*[\r\n]+
    if (is_ws_cat(c0.cat)) {
        size_t p = pos;
        size_t last_nl_end = 0u;
        while (p < n) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (!is_ws_cat(dc.cat)) break;
            p += dc.len;
            if (dc.cat == CpCat::Newline) {
                last_nl_end = p;
            }
        }
        if (last_nl_end > pos) return last_nl_end;

        // Branch 6: \s+(?!\S)
        // Consume whitespace stopping one char before a following non-whitespace char
        if (p < n) {
            size_t ws_prev = pos;
            size_t q = pos;
            while (q < p) {
                const DecodedCp dc = decode_utf8_at(text, q);
                if (q + dc.len < p) {
                    ws_prev = q + dc.len;
                }
                q += dc.len;
            }
            if (ws_prev > pos) return ws_prev;
        }
        // Branch 7: \s+
        return p;
    }

    // Guaranteed forward progress
    return pos + c0.len;
}

} // namespace

// -----------------------------------------------------------------------------
// `TekkenTokenizer` Lifecycle & Loaders
// -----------------------------------------------------------------------------
void TekkenTokenizer::clear() noexcept {
    vocab_size_             = 0u;
    num_special_tokens_     = 0u;
    digit_max_len_          = 1u;
    has_full_byte_fallback_ = false;
    version_                = "n4-v6";
    pattern_.clear();
    special_ = TekkenSpecialIds{};
    byte_arena_.clear();
    byte_offsets_.clear();
    ranks_.clear();
    is_special_.clear();
    max_bpe_token_len_ = 0u;
    hash_slots_.clear();
    hash_mask_ = 0u;
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
    special_trie_.clear();
    std::fill(std::begin(special_start_byte_), std::end(special_start_byte_), false);
}

void TekkenTokenizer::init_empty_vocab(uint32_t vocab_size, uint32_t num_special) {
    clear();
    vocab_size_         = vocab_size;
    num_special_tokens_ = std::min(num_special, vocab_size);
    byte_offsets_.assign(static_cast<size_t>(vocab_size_) + 1u, 0u);
    ranks_.assign(vocab_size_, UINT32_MAX);
    is_special_.assign(vocab_size_, 0u);
}

bool TekkenTokenizer::load_from_file(const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open tokenizer file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err) *err = "Tokenizer file is empty: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (!ifs.read(buf.data(), sz)) {
        if (err) *err = "Failed to read tokenizer file: " + path;
        return false;
    }
    return load_from_json_bytes(
        reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), err
    );
}

bool TekkenTokenizer::load_from_json_bytes(const uint8_t* data, size_t len, std::string* err) {
    if (data == nullptr || len == 0u) {
        if (err) *err = "Empty tokenizer input buffer";
        return false;
    }
    if (len >= sizeof(kBinaryMagic) && std::memcmp(data, kBinaryMagic, sizeof(kBinaryMagic)) == 0) {
        return load_from_binary_bytes(data, len, err);
    }
    return load_from_json_str(
        std::string_view(reinterpret_cast<const char*>(data), len), err
    );
}

bool TekkenTokenizer::load_from_json_str(std::string_view json, std::string* err) {
    ParsedConfig                    cfg{};
    std::vector<ParsedSpecialEntry> specials;
    std::vector<ParsedVocabEntry>   vocab;
    std::string                     nested_json;
    bool                            has_nested = false;
    std::string                     local_err;

    TekkenJsonScanner scanner(json.data(), json.size());
    if (!scanner.parse_root(cfg, specials, vocab, nested_json, has_nested, local_err)) {
        if (err) *err = local_err;
        return false;
    }

    if (vocab.empty() && has_nested) {
        return load_from_json_str(nested_json, err);
    }
    if (vocab.empty()) {
        if (err) *err = "No 'vocab' entries found in Tekken JSON";
        return false;
    }

    // Determine num_special_tokens
    uint32_t max_spec_id_plus_1 = 0u;
    for (const auto& sp : specials) {
        const int64_t sid = (sp.explicit_id >= 0) ? sp.explicit_id : sp.rank;
        if (sid >= 0) {
            max_spec_id_plus_1 = std::max(max_spec_id_plus_1, static_cast<uint32_t>(sid + 1));
        }
    }

    uint32_t num_special = 0u;
    if (cfg.has_num_special) {
        num_special = cfg.default_num_special_tokens;
    } else if ((cfg.default_vocab_size >= 2000u || vocab.size() >= 2000u) &&
               max_spec_id_plus_1 <= 1000u) {
        num_special = 1000u;
    } else {
        num_special = max_spec_id_plus_1;
    }

    // Determine vocab_size (supports 131072, 262144, or custom sizes dynamically!)
    uint32_t max_seen_id_plus_1 = num_special;
    for (size_t i = 0u; i < vocab.size(); ++i) {
        const auto& ve = vocab[i];
        const int64_t tid = (ve.explicit_id >= 0)
            ? ve.explicit_id
            : (static_cast<int64_t>(num_special) + ((ve.rank >= 0) ? ve.rank : static_cast<int64_t>(i)));
        if (tid >= 0) {
            max_seen_id_plus_1 = std::max(max_seen_id_plus_1, static_cast<uint32_t>(tid + 1));
        }
    }

    uint32_t target_vocab = 0u;
    if (cfg.default_vocab_size > 0u) {
        target_vocab = cfg.default_vocab_size;
    } else if (cfg.num_vocab_tokens > 0u) {
        target_vocab = num_special + cfg.num_vocab_tokens;
    } else {
        target_vocab = max_seen_id_plus_1;
    }
    if (target_vocab < num_special) {
        if (err) *err = "Invalid Tekken vocab_size < num_special_tokens";
        return false;
    }

    init_empty_vocab(target_vocab, num_special);
    if (!cfg.version.empty()) version_ = cfg.version;
    pattern_ = cfg.pattern;
    digit_max_len_ = (pattern_.find("\\p{N}{1,3}") != std::string::npos) ? 3u : 1u;

    std::vector<std::string> pieces(vocab_size_);
    for (uint32_t s = 0u; s < num_special_tokens_; ++s) {
        is_special_[s] = 1u;
        ranks_[s]      = s;
        pieces[s]      = "<SPECIAL_" + std::to_string(s) + ">";
    }
    for (const auto& sp : specials) {
        const int64_t sid = (sp.explicit_id >= 0) ? sp.explicit_id : sp.rank;
        if (sid >= 0 && static_cast<uint32_t>(sid) < num_special_tokens_) {
            pieces[static_cast<size_t>(sid)] = sp.token_str;
            is_special_[static_cast<size_t>(sid)] = 1u;
            ranks_[static_cast<size_t>(sid)] = static_cast<uint32_t>(sid);
        }
    }

    for (size_t i = 0u; i < vocab.size(); ++i) {
        const auto& ve = vocab[i];
        if (!ve.has_bytes) continue;
        const int64_t rank_val = (ve.rank >= 0) ? ve.rank : static_cast<int64_t>(i);
        const int64_t tid = (ve.explicit_id >= 0)
            ? ve.explicit_id
            : (static_cast<int64_t>(num_special_tokens_) + rank_val);
        if (tid < static_cast<int64_t>(num_special_tokens_) ||
            static_cast<uint64_t>(tid) >= vocab_size_) {
            continue;
        }
        pieces[static_cast<size_t>(tid)] = ve.raw_bytes;
        ranks_[static_cast<size_t>(tid)]  = static_cast<uint32_t>(rank_val);
        is_special_[static_cast<size_t>(tid)] = 0u;
    }

    size_t total_bytes = 0u;
    for (const auto& p : pieces) total_bytes += p.size();
    byte_arena_.reserve(total_bytes);
    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        byte_offsets_[id] = static_cast<uint32_t>(byte_arena_.size());
        byte_arena_.append(pieces[id]);
    }
    byte_offsets_[vocab_size_] = static_cast<uint32_t>(byte_arena_.size());

    finalize_tables();
    if (!has_full_byte_fallback_) {
        if (err) *err = "Tekken vocabulary missing one or more 256 single-byte fallback tokens";
        return false;
    }
    return true;
}

std::vector<uint8_t> TekkenTokenizer::serialize_binary() const {
    std::vector<uint8_t> out;
    if (!ready()) return out;

    const uint32_t ver_len = static_cast<uint32_t>(version_.size());
    const uint32_t pat_len = static_cast<uint32_t>(pattern_.size());
    out.reserve(32u + ver_len + pat_len + vocab_size_ * 8u + byte_arena_.size());

    auto push_u8 = [&](uint8_t v) { out.push_back(v); };
    auto push_u32 = [&](uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        out.insert(out.end(), b, b + 4);
    };

    out.insert(out.end(), std::begin(kBinaryMagic), std::end(kBinaryMagic));
    push_u32(vocab_size_);
    push_u32(num_special_tokens_);
    push_u32(digit_max_len_);
    push_u32(ver_len);
    push_u32(pat_len);
    out.insert(out.end(), version_.begin(), version_.end());
    out.insert(out.end(), pattern_.begin(), pattern_.end());

    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        push_u8(is_special_[i]);
        push_u32(ranks_[i]);
        const std::string_view sv = token_bytes(static_cast<int32_t>(i));
        push_u32(static_cast<uint32_t>(sv.size()));
        out.insert(out.end(), sv.begin(), sv.end());
    }
    return out;
}

bool TekkenTokenizer::load_from_binary_bytes(const uint8_t* data, size_t len, std::string* err) {
    if (data == nullptr || len < 28u || std::memcmp(data, kBinaryMagic, sizeof(kBinaryMagic)) != 0) {
        if (err) *err = "Invalid STKN binary tokenizer magic";
        return false;
    }

    size_t pos = sizeof(kBinaryMagic);
    auto read_u8 = [&](uint8_t& v) -> bool {
        if (pos + 1u > len) return false;
        v = data[pos++];
        return true;
    };
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (pos + 4u > len) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1u]) << 8) |
            (static_cast<uint32_t>(data[pos + 2u]) << 16) |
            (static_cast<uint32_t>(data[pos + 3u]) << 24);
        pos += 4u;
        return true;
    };

    uint32_t v_sz = 0u, n_spec = 0u, d_max = 1u, ver_len = 0u, pat_len = 0u;
    if (!read_u32(v_sz) || !read_u32(n_spec) || !read_u32(d_max) ||
        !read_u32(ver_len) || !read_u32(pat_len)) {
        if (err) *err = "Truncated STKN header";
        return false;
    }
    if (v_sz == 0u || pos + ver_len + pat_len > len) {
        if (err) *err = "Corrupt STKN header lengths";
        return false;
    }

    init_empty_vocab(v_sz, n_spec);
    digit_max_len_ = (d_max >= 1u && d_max <= 3u) ? d_max : 1u;
    version_.assign(reinterpret_cast<const char*>(data + pos), ver_len);
    pos += ver_len;
    pattern_.assign(reinterpret_cast<const char*>(data + pos), pat_len);
    pos += pat_len;

    byte_arena_.reserve(len - pos);
    for (uint32_t i = 0u; i < v_sz; ++i) {
        uint8_t sp = 0u;
        uint32_t rk = 0u, blen = 0u;
        if (!read_u8(sp) || !read_u32(rk) || !read_u32(blen) || pos + blen > len) {
            if (err) *err = "Truncated STKN token entry";
            clear();
            return false;
        }
        is_special_[i]   = sp;
        ranks_[i]        = rk;
        byte_offsets_[i] = static_cast<uint32_t>(byte_arena_.size());
        byte_arena_.append(reinterpret_cast<const char*>(data + pos), blen);
        pos += blen;
    }
    byte_offsets_[v_sz] = static_cast<uint32_t>(byte_arena_.size());

    finalize_tables();
    if (!has_full_byte_fallback_) {
        if (err) *err = "STKN binary missing 256 byte fallback";
        return false;
    }
    return true;
}

TekkenTokenizer TekkenTokenizer::make_synthetic_tekken(uint32_t vocab_size) {
    const uint32_t min_vocab = 280u;
    const uint32_t eff_vocab = std::max(vocab_size, min_vocab);
    const uint32_t n_special = (eff_vocab >= 1280u) ? 1000u : 24u;

    TekkenTokenizer tok;
    tok.init_empty_vocab(eff_vocab, n_special);
    tok.version_       = "synthetic-n4-v6";
    tok.digit_max_len_ = 1u;

    std::vector<std::string> pieces(eff_vocab);
    for (uint32_t i = 0u; i < n_special; ++i) {
        tok.is_special_[i] = 1u;
        tok.ranks_[i]      = i;
        pieces[i]          = "<SPECIAL_" + std::to_string(i) + ">";
    }

    // Canonical special tokens matching specification
    auto set_sp = [&](uint32_t id, const char* str) {
        if (id < n_special) pieces[id] = str;
    };
    set_sp(0u,  "<unk>");
    set_sp(1u,  "<s>");
    set_sp(2u,  "</s>");
    set_sp(3u,  "[INST]");
    set_sp(4u,  "[/INST]");
    set_sp(5u,  "[AVAILABLE_TOOLS]");
    set_sp(6u,  "[/AVAILABLE_TOOLS]");
    set_sp(7u,  "[TOOL_RESULTS]");
    set_sp(8u,  "[/TOOL_RESULTS]");
    set_sp(9u,  "[TOOL_CALLS]");
    set_sp(10u, "[IMG]");
    set_sp(12u, "[IMG_BREAK]");
    set_sp(13u, "[IMG_END]");
    set_sp(17u, "[SYSTEM_PROMPT]");
    set_sp(18u, "[/SYSTEM_PROMPT]");
    set_sp(20u, "[THINK]");
    set_sp(21u, "[/THINK]");

    // 256 single-byte fallbacks immediately after special tokens
    uint32_t cursor = n_special;
    std::unordered_set<std::string> seen;
    seen.reserve(eff_vocab);
    for (uint32_t b = 0u; b < 256u; ++b) {
        std::string s(1u, static_cast<char>(b));
        pieces[cursor]          = s;
        tok.is_special_[cursor] = 0u;
        tok.ranks_[cursor]      = b;
        seen.insert(std::move(s));
        ++cursor;
    }

    auto try_add_piece = [&](const std::string& p) {
        if (cursor >= eff_vocab || p.size() < 2u) return;
        if (seen.find(p) != seen.end()) return;
        pieces[cursor]          = p;
        tok.is_special_[cursor] = 0u;
        tok.ranks_[cursor]      = cursor - n_special;
        seen.insert(p);
        ++cursor;
    };

    // Build words bottom-up pairwise so every multi-byte merge has valid BPE parents
    auto add_word_merges = [&](std::string_view word) {
        if (word.size() < 2u || cursor >= eff_vocab) return;
        std::vector<std::string> cur;
        cur.reserve(word.size());
        for (char c : word) cur.emplace_back(1u, c);
        while (cur.size() > 1u && cursor < eff_vocab) {
            std::vector<std::string> next;
            for (size_t i = 0u; i < cur.size();) {
                if (i + 1u < cur.size()) {
                    std::string merged = cur[i] + cur[i + 1u];
                    try_add_piece(merged);
                    next.push_back(std::move(merged));
                    i += 2u;
                } else {
                    next.push_back(std::move(cur[i]));
                    ++i;
                }
            }
            cur = std::move(next);
        }
        try_add_piece(std::string(word));
    };

    static constexpr const char* kCommonTokens[] = {
        "  ", "   ", "    ", "\r\n", "\n\n", ": ", ", ", "{\"", "\":", "\": ",
        "\": \"", "\", \"", "\"}", "}, ", "[]", "{}", "()", "():", "::", "->",
        "==", "!=", ">=", "<=", "&&", "||", "//", "/*", "*/",
        "true", "false", "null", "name", "arguments", "type", "string",
        "number", "integer", "boolean", "array", "object", "enum", "properties",
        "required", "description", "parameters", "function", "location", "city",
        "unit", "celsius", "fahrenheit", "query", "result", "status", "error",
        "message", "content", "tool", "call", "weather", "temperature", "count",
        "def ", "return ", "import ", "class ", "struct ", "const ", "int ",
        "void ", "auto ", "for ", "if ", "else ", "while ", "nullptr", "std",
        "the", " the", "and", " and", "for", " for", "with", " with", "that",
        " that", "this", " this", "from", " from", "hello", "world", "Hello",
        "World", "json", "code", "test", "San", " Francisco", "Tokyo", "Paris",
        "units", "limit", "active", "tags", "items", "value", "score", "index",
        "in", "er", "re", "on", "an", "en", "at", "es", "or", "ti", "is", "it",
        "ing", "tion", "ment", "ness", "able", "ight", "ough"
    };

    for (const char* w : kCommonTokens) {
        if (cursor >= eff_vocab) break;
        add_word_merges(w);
    }

    // Fill remaining capacity up to arbitrary `vocab_size` (e.g., 131072, 262144)
    // with valid deterministic 2-byte and 3-byte ASCII/UTF-8 combinations
    for (uint32_t a = 32u; a < 127u && cursor < eff_vocab; ++a) {
        for (uint32_t b = 32u; b < 127u && cursor < eff_vocab; ++b) {
            std::string p;
            p.push_back(static_cast<char>(a));
            p.push_back(static_cast<char>(b));
            try_add_piece(p);
        }
    }
    for (uint32_t a = 97u; a <= 122u && cursor < eff_vocab; ++a) {
        for (uint32_t b = 97u; b <= 122u && cursor < eff_vocab; ++b) {
            for (uint32_t c = 97u; c <= 122u && cursor < eff_vocab; ++c) {
                std::string p;
                p.push_back(static_cast<char>(a));
                p.push_back(static_cast<char>(b));
                p.push_back(static_cast<char>(c));
                try_add_piece(p);
            }
        }
    }
    uint32_t pad_idx = 0u;
    while (cursor < eff_vocab) {
        std::string p = "\xF0\x9F";
        p.push_back(static_cast<char>(0x80u + (pad_idx & 0x3Fu)));
        p.push_back(static_cast<char>(0x80u + ((pad_idx >> 6) & 0x3Fu)));
        p.push_back(static_cast<char>('0' + ((pad_idx >> 12) % 10u)));
        p.push_back(static_cast<char>('A' + ((pad_idx >> 16) % 26u)));
        if (seen.find(p) == seen.end()) {
            pieces[cursor]          = p;
            tok.is_special_[cursor] = 0u;
            tok.ranks_[cursor]      = cursor - n_special;
            seen.insert(std::move(p));
            ++cursor;
        }
        ++pad_idx;
    }

    size_t total_bytes = 0u;
    for (const auto& p : pieces) total_bytes += p.size();
    tok.byte_arena_.reserve(total_bytes);
    for (uint32_t i = 0u; i < eff_vocab; ++i) {
        tok.byte_offsets_[i] = static_cast<uint32_t>(tok.byte_arena_.size());
        tok.byte_arena_.append(pieces[i]);
    }
    tok.byte_offsets_[eff_vocab] = static_cast<uint32_t>(tok.byte_arena_.size());

    tok.finalize_tables();
    return tok;
}

void TekkenTokenizer::finalize_tables() {
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
    max_bpe_token_len_ = 0u;

    uint32_t non_special_count = 0u;
    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] == 0u) {
            const std::string_view sv = token_bytes(static_cast<int32_t>(id));
            if (!sv.empty()) {
                ++non_special_count;
                max_bpe_token_len_ = std::max(max_bpe_token_len_, static_cast<uint32_t>(sv.size()));
            }
        }
    }

    uint32_t cap = 64u;
    while (cap < non_special_count * 2u + 16u) {
        cap <<= 1u;
    }
    hash_slots_.assign(cap, -1);
    hash_mask_ = cap - 1u;

    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] != 0u) continue;
        const std::string_view sv = token_bytes(static_cast<int32_t>(id));
        if (sv.empty()) continue;

        if (sv.size() == 1u) {
            const uint8_t b = static_cast<uint8_t>(sv[0]);
            if (byte_to_id_[b] < 0 ||
                ranks_[id] < ranks_[static_cast<size_t>(byte_to_id_[b])]) {
                byte_to_id_[b] = static_cast<int32_t>(id);
            }
        }

        uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(sv)) & hash_mask_;
        for (;;) {
            const int32_t cur = hash_slots_[slot];
            if (cur < 0) {
                hash_slots_[slot] = static_cast<int32_t>(id);
                break;
            }
            if (token_bytes(cur) == sv) {
                if (ranks_[id] < ranks_[static_cast<size_t>(cur)]) {
                    hash_slots_[slot] = static_cast<int32_t>(id);
                }
                break;
            }
            slot = (slot + 1u) & hash_mask_;
        }
    }

    has_full_byte_fallback_ = true;
    for (int b = 0; b < 256; ++b) {
        if (byte_to_id_[b] < 0) {
            has_full_byte_fallback_ = false;
            break;
        }
    }

    resolve_special_ids_from_vocab();
    build_special_trie();
}

void TekkenTokenizer::resolve_special_ids_from_vocab() {
    auto find_sp = [&](std::string_view name, int32_t fallback) -> int32_t {
        for (uint32_t i = 0u; i < num_special_tokens_ && i < vocab_size_; ++i) {
            if (token_bytes(static_cast<int32_t>(i)) == name) {
                return static_cast<int32_t>(i);
            }
        }
        return fallback;
    };
    special_.unk                = find_sp("<unk>", 0);
    special_.bos                = find_sp("<s>", 1);
    special_.eos                = find_sp("</s>", 2);
    special_.inst_open          = find_sp("[INST]", 3);
    special_.inst_close         = find_sp("[/INST]", 4);
    special_.avail_tools_open   = find_sp("[AVAILABLE_TOOLS]", 5);
    special_.avail_tools_close  = find_sp("[/AVAILABLE_TOOLS]", 6);
    special_.tool_results_open  = find_sp("[TOOL_RESULTS]", 7);
    special_.tool_results_close = find_sp("[/TOOL_RESULTS]", 8);
    special_.tool_calls         = find_sp("[TOOL_CALLS]", 9);
    special_.img                = find_sp("[IMG]", 10);
    special_.img_break          = find_sp("[IMG_BREAK]", 12);
    special_.img_end            = find_sp("[IMG_END]", 13);
    special_.sys_open           = find_sp("[SYSTEM_PROMPT]", 17);
    special_.sys_close          = find_sp("[/SYSTEM_PROMPT]", 18);
    special_.think_open         = find_sp("[THINK]", find_sp("<think>", 20));
    special_.think_close        = find_sp("[/THINK]", find_sp("</think>", 21));
}

void TekkenTokenizer::build_special_trie() {
    special_trie_.clear();
    special_trie_.emplace_back();
    std::fill(std::begin(special_start_byte_), std::end(special_start_byte_), false);

    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] == 0u) continue;
        const std::string_view sv = token_bytes(static_cast<int32_t>(id));
        if (sv.empty()) continue;
        // Skip generic placeholder slots like <SPECIAL_123> unless explicitly named
        if (sv.rfind("<SPECIAL_", 0u) == 0u && sv.back() == '>') continue;

        special_start_byte_[static_cast<uint8_t>(sv[0])] = true;
        int32_t node = 0;
        for (unsigned char c : sv) {
            int32_t nx = special_trie_[static_cast<size_t>(node)].children[c];
            if (nx < 0) {
                nx = static_cast<int32_t>(special_trie_.size());
                special_trie_[static_cast<size_t>(node)].children[c] = nx;
                special_trie_.emplace_back();
            }
            node = nx;
        }
        special_trie_[static_cast<size_t>(node)].token_id = static_cast<int32_t>(id);
    }
}

int32_t TekkenTokenizer::find_token(std::string_view raw_bytes) const noexcept {
    if (hash_slots_.empty() || raw_bytes.empty()) return -1;
    uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(raw_bytes)) & hash_mask_;
    for (;;) {
        const int32_t id = hash_slots_[slot];
        if (id < 0) return -1;
        if (token_bytes(id) == raw_bytes) return id;
        slot = (slot + 1u) & hash_mask_;
    }
}

int32_t TekkenTokenizer::find_special_token(std::string_view special_str) const noexcept {
    for (uint32_t i = 0u; i < num_special_tokens_ && i < vocab_size_; ++i) {
        if (is_special_[i] != 0u && token_bytes(static_cast<int32_t>(i)) == special_str) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void TekkenTokenizer::bpe_encode_slice(std::string_view slice, std::vector<int32_t>& out) const {
    const size_t n = slice.size();
    if (n == 0u) return;
    if (n == 1u) {
        out.push_back(byte_to_id_[static_cast<uint8_t>(slice[0])]);
        return;
    }
    if (n <= max_bpe_token_len_) {
        const int32_t direct = find_token(slice);
        if (direct >= 0) {
            out.push_back(direct);
            return;
        }
    }

    // Doubly-linked byte-span list + min-heap O(N log N) BPE merge
    struct BpeNode {
        int32_t  tok_id     = -1;
        uint32_t span_start = 0u;
        uint32_t span_end   = 0u;
        int32_t  prev       = -1;
        int32_t  next       = -1;
        uint32_t version    = 0u;
        bool     alive      = true;
    };

    struct MergeCand {
        uint32_t rank       = UINT32_MAX;
        uint32_t span_start = 0u;
        int32_t  left_idx   = -1;
        int32_t  merged_id  = -1;
        uint32_t left_ver   = 0u;
        uint32_t right_ver  = 0u;

        bool operator>(const MergeCand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return span_start > o.span_start;
        }
    };

    std::vector<BpeNode> nodes(n);
    for (size_t i = 0u; i < n; ++i) {
        nodes[i].tok_id     = byte_to_id_[static_cast<uint8_t>(slice[i])];
        nodes[i].span_start = static_cast<uint32_t>(i);
        nodes[i].span_end   = static_cast<uint32_t>(i + 1u);
        nodes[i].prev       = (i > 0u) ? static_cast<int32_t>(i - 1u) : -1;
        nodes[i].next       = (i + 1u < n) ? static_cast<int32_t>(i + 1u) : -1;
    }

    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
    auto push_pair = [&](int32_t left) {
        if (left < 0 || !nodes[static_cast<size_t>(left)].alive) return;
        const int32_t right = nodes[static_cast<size_t>(left)].next;
        if (right < 0 || !nodes[static_cast<size_t>(right)].alive) return;
        const uint32_t s = nodes[static_cast<size_t>(left)].span_start;
        const uint32_t e = nodes[static_cast<size_t>(right)].span_end;
        const int32_t merged = find_token(slice.substr(s, e - s));
        if (merged >= 0) {
            pq.push(MergeCand{
                ranks_[static_cast<size_t>(merged)],
                s,
                left,
                merged,
                nodes[static_cast<size_t>(left)].version,
                nodes[static_cast<size_t>(right)].version
            });
        }
    };

    for (size_t i = 0u; i + 1u < n; ++i) {
        push_pair(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        const MergeCand cand = pq.top();
        pq.pop();
        BpeNode& ln = nodes[static_cast<size_t>(cand.left_idx)];
        if (!ln.alive || ln.version != cand.left_ver) continue;
        const int32_t right_idx = ln.next;
        if (right_idx < 0) continue;
        BpeNode& rn = nodes[static_cast<size_t>(right_idx)];
        if (!rn.alive || rn.version != cand.right_ver) continue;

        ln.tok_id   = cand.merged_id;
        ln.span_end = rn.span_end;
        ++ln.version;
        rn.alive = false;
        const int32_t rr = rn.next;
        ln.next = rr;
        if (rr >= 0) {
            nodes[static_cast<size_t>(rr)].prev = cand.left_idx;
        }

        if (ln.prev >= 0) push_pair(ln.prev);
        push_pair(cand.left_idx);
    }

    int32_t cur = 0;
    while (cur >= 0) {
        out.push_back(nodes[static_cast<size_t>(cur)].tok_id);
        cur = nodes[static_cast<size_t>(cur)].next;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(
    std::string_view text,
    bool             add_bos,
    bool             add_eos,
    bool             parse_special
) const {
    std::vector<int32_t> ids;
    if (!ready()) return ids;

    ids.reserve(text.size() / 3u + 4u);
    if (add_bos && special_.bos >= 0 && static_cast<uint32_t>(special_.bos) < vocab_size_) {
        ids.push_back(special_.bos);
    }

    auto encode_normal_chunk = [&](std::string_view chunk) {
        size_t p = 0u;
        while (p < chunk.size()) {
            const size_t end = next_tekken_pretoken_end(chunk, p, digit_max_len_);
            if (end <= p) {
                bpe_encode_slice(chunk.substr(p, 1u), ids);
                ++p;
            } else {
                bpe_encode_slice(chunk.substr(p, end - p), ids);
                p = end;
            }
        }
    };

    if (!parse_special || special_trie_.empty()) {
        encode_normal_chunk(text);
    } else {
        size_t chunk_start = 0u;
        size_t pos         = 0u;
        while (pos < text.size()) {
            const uint8_t b = static_cast<uint8_t>(text[pos]);
            if (special_start_byte_[b]) {
                int32_t node          = 0;
                int32_t best_tok      = -1;
                size_t  best_end_pos  = pos;
                size_t  cur           = pos;
                while (cur < text.size()) {
                    const int32_t nx = special_trie_[static_cast<size_t>(node)]
                                           .children[static_cast<uint8_t>(text[cur])];
                    if (nx < 0) break;
                    node = nx;
                    ++cur;
                    if (special_trie_[static_cast<size_t>(node)].token_id >= 0) {
                        best_tok     = special_trie_[static_cast<size_t>(node)].token_id;
                        best_end_pos = cur;
                    }
                }
                if (best_tok >= 0) {
                    if (pos > chunk_start) {
                        encode_normal_chunk(text.substr(chunk_start, pos - chunk_start));
                    }
                    ids.push_back(best_tok);
                    pos         = best_end_pos;
                    chunk_start = pos;
                    continue;
                }
            }
            ++pos;
        }
        if (chunk_start < text.size()) {
            encode_normal_chunk(text.substr(chunk_start));
        }
    }

    if (add_eos && special_.eos >= 0 && static_cast<uint32_t>(special_.eos) < vocab_size_) {
        ids.push_back(special_.eos);
    }
    return ids;
}

std::string TekkenTokenizer::decode(
    const int32_t* tokens,
    size_t         count,
    bool           skip_special_tokens
) const {
    std::string out;
    if (!ready() || tokens == nullptr || count == 0u) return out;
    out.reserve(count * 4u);
    for (size_t i = 0u; i < count; ++i) {
        const int32_t tid = tokens[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size_) continue;
        if (skip_special_tokens && is_special_[static_cast<size_t>(tid)] != 0u) continue;
        out.append(token_bytes(tid));
    }
    return out;
}

std::vector<std::string> TekkenTokenizer::export_vocab_pieces() const {
    std::vector<std::string> pieces;
    pieces.reserve(vocab_size_);
    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        pieces.emplace_back(token_bytes(static_cast<int32_t>(i)));
    }
    return pieces;
}

// -----------------------------------------------------------------------------
// `Utf8StreamDetokenizer` Implementation
// -----------------------------------------------------------------------------
std::string Utf8StreamDetokenizer::push_bytes(std::string_view bytes) {
    if (bytes.empty() && pending_.empty()) return {};
    pending_.append(bytes);

    std::string out;
    const size_t n = pending_.size();
    size_t i = 0u;

    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }

        size_t need = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4u;
        } else {
            // Invalid lead or stray continuation byte: emit U+FFFD and resync
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }

        const size_t avail = n - i;
        bool invalid = false;
        const size_t check_len = std::min(need, avail);
        for (size_t k = 1u; k < check_len; ++k) {
            const uint8_t bk = static_cast<uint8_t>(pending_[i + k]);
            if ((bk & 0xC0u) != 0x80u) {
                invalid = true;
                break;
            }
            if (k == 1u) {
                if ((need == 3u && b0 == 0xE0u && bk < 0xA0u) ||
                    (need == 3u && b0 == 0xEDu && bk > 0x9Fu) ||
                    (need == 4u && b0 == 0xF0u && bk < 0x90u) ||
                    (need == 4u && b0 == 0xF4u && bk > 0x8Fu)) {
                    invalid = true;
                    break;
                }
            }
        }

        if (invalid) {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (avail < need) {
            // Incomplete multi-byte sequence at tail: hold until next token arrives
            break;
        }

        out.append(pending_, i, need);
        i += need;
    }

    if (i > 0u) {
        pending_.erase(0u, i);
    }
    return out;
}

std::string Utf8StreamDetokenizer::push_token(
    int32_t                token_id,
    const TekkenTokenizer& tok,
    bool                   skip_special_tokens
) {
    if (!tok.ready() || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= tok.vocab_size()) {
        return {};
    }
    if (skip_special_tokens && tok.is_special_token(token_id)) {
        return {};
    }
    if (tok.is_special_token(token_id)) {
        std::string out = flush();
        out.append(tok.token_bytes(token_id));
        return out;
    }
    return push_bytes(tok.token_bytes(token_id));
}

std::string Utf8StreamDetokenizer::flush() {
    if (pending_.empty()) return {};
    std::string out;
    out.append("\xEF\xBF\xBD");
    pending_.clear();
    return out;
}

// -----------------------------------------------------------------------------
// `TekkenChatFormatter` Implementation
// -----------------------------------------------------------------------------
namespace {

std::string serialize_tools_json(const std::vector<ToolDefinition>& tools) {
    std::string out = "[";
    for (size_t i = 0u; i < tools.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const auto& t = tools[i];
        out += "{\"type\":\"function\",\"function\":{\"name\":\"";
        out += json_escape_str(t.name);
        out += "\"";
        if (!t.description.empty()) {
            out += ",\"description\":\"";
            out += json_escape_str(t.description);
            out += "\"";
        }
        if (!t.parameters_json.empty()) {
            out += ",\"parameters\":";
            out += t.parameters_json;
        } else {
            out += ",\"parameters\":{\"type\":\"object\",\"properties\":{}}";
        }
        out += "}}";
    }
    out.push_back(']');
    return out;
}

std::string serialize_tool_calls_json(const std::vector<ChatToolCall>& calls) {
    std::string out = "[";
    for (size_t i = 0u; i < calls.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const auto& c = calls[i];
        out += "{\"name\":\"";
        out += json_escape_str(c.name);
        out += "\",\"arguments\":";
        if (!c.arguments_json.empty()) {
            out += c.arguments_json;
        } else {
            out += "{}";
        }
        if (!c.id.empty()) {
            out += ",\"id\":\"";
            out += json_escape_str(c.id);
            out += "\"";
        }
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

std::string serialize_tool_result_json(const ChatMessage& m) {
    std::string out = "{";
    bool first = true;
    if (!m.tool_call_id.empty()) {
        out += "\"call_id\":\"";
        out += json_escape_str(m.tool_call_id);
        out += "\"";
        first = false;
    }
    if (!m.name.empty()) {
        if (!first) out.push_back(',');
        out += "\"name\":\"";
        out += json_escape_str(m.name);
        out += "\"";
        first = false;
    }
    if (!first) out.push_back(',');
    out += "\"content\":\"";
    out += json_escape_str(m.content);
    out += "\"}";
    return out;
}

size_t scan_json_string(std::string_view sv, size_t start) noexcept {
    if (start >= sv.size() || sv[start] != '"') return std::string_view::npos;
    bool esc = false;
    for (size_t i = start + 1u; i < sv.size(); ++i) {
        const char c = sv[i];
        if (esc) {
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '"') {
            return i + 1u;
        }
    }
    return std::string_view::npos;
}

size_t scan_balanced_json(std::string_view sv, size_t start, char open_ch, char close_ch) noexcept {
    if (open_ch == '"') return scan_json_string(sv, start);
    if (start >= sv.size() || sv[start] != open_ch) return std::string_view::npos;
    int  depth  = 0;
    bool in_str = false;
    bool esc    = false;
    for (size_t i = start; i < sv.size(); ++i) {
        const char c = sv[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) return i + 1u;
        }
    }
    return std::string_view::npos;
}

std::string unescape_json_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0u; i < sv.size(); ++i) {
        if (sv[i] == '\\' && i + 1u < sv.size()) {
            const char c = sv[++i];
            switch (c) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(c); break;
            }
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::string extract_obj_string_field(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc    = false;
    for (size_t i = 0u; i < obj.size(); ++i) {
        const char ch = obj[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= obj.size() && obj.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                if (p < obj.size() && obj[p] == ':') {
                    ++p;
                    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                    if (p < obj.size() && obj[p] == '"') {
                        const size_t str_end = scan_balanced_json(obj, p, '"', '"');
                        if (str_end != std::string_view::npos && str_end >= p + 2u) {
                            return unescape_json_str(obj.substr(p + 1u, str_end - p - 2u));
                        }
                    }
                }
            }
            in_str = true;
        }
    }
    return {};
}

std::string extract_obj_json_field(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc    = false;
    for (size_t i = 0u; i < obj.size(); ++i) {
        const char ch = obj[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= obj.size() && obj.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                if (p < obj.size() && obj[p] == ':') {
                    ++p;
                    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                    if (p < obj.size()) {
                        if (obj[p] == '{') {
                            const size_t e = scan_balanced_json(obj, p, '{', '}');
                            if (e != std::string_view::npos) return std::string(obj.substr(p, e - p));
                        } else if (obj[p] == '"') {
                            const size_t e = scan_balanced_json(obj, p, '"', '"');
                            if (e != std::string_view::npos && e >= p + 2u) {
                                return unescape_json_str(obj.substr(p + 1u, e - p - 2u));
                            }
                        }
                    }
                }
            }
            in_str = true;
        }
    }
    return {};
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1u);
    }
    return sv;
}

} // namespace

std::vector<int32_t> TekkenChatFormatter::format_prompt_tokens(
    const TekkenTokenizer&             tok,
    const std::vector<ChatMessage>&    messages,
    const std::vector<ToolDefinition>& tools,
    const ChatFormatOptions&           opts
) {
    std::vector<int32_t> ids;
    if (!tok.ready()) return ids;

    const auto& sp = tok.special_ids();
    auto push_sp = [&](int32_t id) {
        if (id >= 0 && static_cast<uint32_t>(id) < tok.vocab_size()) {
            ids.push_back(id);
        }
    };
    auto append_text = [&](std::string_view text) {
        if (text.empty()) return;
        const auto enc = tok.encode(text, false, false, false);
        ids.insert(ids.end(), enc.begin(), enc.end());
    };

    if (opts.add_bos) push_sp(sp.bos);

    std::string merged_system;
    for (const auto& m : messages) {
        if (m.role == "system" && !m.content.empty()) {
            if (!merged_system.empty()) merged_system.append("\n\n");
            merged_system.append(m.content);
        }
    }
    if (!merged_system.empty()) {
        push_sp(sp.sys_open);
        append_text(merged_system);
        push_sp(sp.sys_close);
    }

    if (!tools.empty()) {
        push_sp(sp.avail_tools_open);
        append_text(serialize_tools_json(tools));
        push_sp(sp.avail_tools_close);
    }

    for (const auto& m : messages) {
        if (m.role == "system") {
            continue;
        } else if (m.role == "user") {
            push_sp(sp.inst_open);
            append_text(m.content);
            push_sp(sp.inst_close);
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                push_sp(sp.think_open);
                append_text(m.reasoning_content);
                push_sp(sp.think_close);
            }
            if (!m.content.empty()) {
                append_text(m.content);
            }
            if (!m.tool_calls.empty()) {
                push_sp(sp.tool_calls);
                append_text(serialize_tool_calls_json(m.tool_calls));
            }
            push_sp(sp.eos);
        } else if (m.role == "tool") {
            push_sp(sp.tool_results_open);
            append_text(serialize_tool_result_json(m));
            push_sp(sp.tool_results_close);
        }
    }

    if (opts.add_generation_prompt && opts.start_thinking) {
        push_sp(sp.think_open);
    }
    return ids;
}

std::string TekkenChatFormatter::format_prompt_text(
    const TekkenTokenizer&             tok,
    const std::vector<ChatMessage>&    messages,
    const std::vector<ToolDefinition>& tools,
    const ChatFormatOptions&           opts
) {
    const auto ids = format_prompt_tokens(tok, messages, tools, opts);
    return tok.decode(ids, false);
}

ParsedAssistantResponse TekkenChatFormatter::parse_assistant_output(
    std::string_view raw_assistant_text
) {
    ParsedAssistantResponse res{};
    std::string_view sv = raw_assistant_text;

    // Strip trailing </s> if present
    while (sv.size() >= 4u && sv.substr(sv.size() - 4u) == "</s>") {
        sv.remove_suffix(4u);
    }

    // 1. Extract [THINK]...[/THINK] or <think>...</think>
    auto extract_think = [&](std::string_view open_tag, std::string_view close_tag) -> bool {
        const size_t open_pos = sv.find(open_tag);
        if (open_pos == std::string_view::npos) return false;
        const size_t body_start = open_pos + open_tag.size();
        const size_t close_pos  = sv.find(close_tag, body_start);
        res.has_reasoning = true;
        if (close_pos == std::string_view::npos) {
            res.reasoning_content.assign(trim_ascii_ws(sv.substr(body_start)));
            res.reasoning_unclosed = true;
            sv = sv.substr(0u, open_pos);
        } else {
            res.reasoning_content.assign(trim_ascii_ws(sv.substr(body_start, close_pos - body_start)));
            res.reasoning_unclosed = false;
            std::string merged;
            merged.reserve(sv.size());
            merged.append(sv.substr(0u, open_pos));
            merged.append(sv.substr(close_pos + close_tag.size()));
            // Store remaining text in res.content temporarily and re-view
            res.content = std::move(merged);
            sv = res.content;
        }
        return true;
    };

    bool extracted_think = extract_think("[THINK]", "[/THINK]");
    if (!extracted_think) {
        extracted_think = extract_think("<think>", "</think>");
    }

    std::string remaining_storage(sv);
    std::string_view rem(remaining_storage);

    // 2. Extract [TOOL_CALLS] payload (Format A JSON array or Format B fn{...})
    const std::string_view tc_tag = "[TOOL_CALLS]";
    const size_t tc_pos = rem.find(tc_tag);
    if (tc_pos != std::string_view::npos) {
        const std::string_view prose_before = rem.substr(0u, tc_pos);
        const std::string_view tc_rest      = rem.substr(tc_pos);

        auto skip_ws = [](std::string_view s, size_t p) -> size_t {
            while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) {
                ++p;
            }
            return p;
        };

        const size_t after_tag = skip_ws(tc_rest, tc_tag.size());
        if (after_tag < tc_rest.size() && tc_rest[after_tag] == '[') {
            const size_t arr_end = scan_balanced_json(tc_rest, after_tag, '[', ']');
            const size_t limit = (arr_end != std::string_view::npos) ? arr_end : tc_rest.size();
            size_t pos = skip_ws(tc_rest, after_tag + 1u);
            size_t call_idx = 0u;
            while (pos < limit) {
                if (tc_rest[pos] == ']') break;
                if (tc_rest[pos] == ',') { pos = skip_ws(tc_rest, pos + 1u); continue; }
                if (tc_rest[pos] != '{') break;
                const size_t obj_end = scan_balanced_json(tc_rest, pos, '{', '}');
                if (obj_end == std::string_view::npos || obj_end > limit) break;
                const std::string_view obj = tc_rest.substr(pos, obj_end - pos);
                ChatToolCall tc{};
                tc.name           = extract_obj_string_field(obj, "name");
                tc.arguments_json = extract_obj_json_field(obj, "arguments");
                tc.id             = extract_obj_string_field(obj, "id");
                if (tc.id.empty()) tc.id = "call_" + std::to_string(call_idx);
                if (!tc.name.empty()) {
                    res.tool_calls.push_back(std::move(tc));
                    ++call_idx;
                }
                pos = skip_ws(tc_rest, obj_end);
            }
        } else {
            size_t cur = 0u;
            size_t call_idx = 0u;
            while (cur < tc_rest.size()) {
                const size_t tpos = tc_rest.find(tc_tag, cur);
                if (tpos == std::string_view::npos) break;
                size_t p = skip_ws(tc_rest, tpos + tc_tag.size());
                const size_t nstart = p;
                while (p < tc_rest.size() && tc_rest[p] != '{' && tc_rest[p] != '[' &&
                       tc_rest[p] != ' ' && tc_rest[p] != '\t' && tc_rest[p] != '\n' && tc_rest[p] != '\r') {
                    ++p;
                }
                std::string fname(tc_rest.substr(nstart, p - nstart));
                p = skip_ws(tc_rest, p);
                if (fname.empty() || p >= tc_rest.size() || tc_rest[p] != '{') break;
                const size_t obj_end = scan_balanced_json(tc_rest, p, '{', '}');
                if (obj_end == std::string_view::npos) break;
                ChatToolCall tc{};
                tc.id             = "call_" + std::to_string(call_idx++);
                tc.name           = std::move(fname);
                tc.arguments_json = std::string(tc_rest.substr(p, obj_end - p));
                res.tool_calls.push_back(std::move(tc));
                cur = obj_end;
            }
        }
        res.has_tool_calls = !res.tool_calls.empty();
        res.content.assign(trim_ascii_ws(prose_before));
    } else {
        res.content.assign(trim_ascii_ws(rem));
    }
    return res;
}

ParsedAssistantResponse TekkenChatFormatter::parse_assistant_tokens(
    const TekkenTokenizer& tok,
    const int32_t*         tokens,
    size_t                 count
) {
    if (!tok.ready() || tokens == nullptr || count == 0u) {
        return ParsedAssistantResponse{};
    }
    const std::string decoded = tok.decode(tokens, count, false);
    return parse_assistant_output(decoded);
}

} // namespace strata::nemochonk
