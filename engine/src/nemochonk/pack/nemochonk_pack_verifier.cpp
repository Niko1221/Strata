// =============================================================================
// engine/src/nemochonk/nemochonk_pack_verifier.cpp
//
// First-party C++20 `.strata v1.2 / v3.1` Zero-Day Pack Auditor supporting all
// four NemoChonk-Nano-95B-A7B release shard profiles (`TieredCore`,
// `UnifiedCore`, `VisionShard`, `DrafterShard`), self-contained streaming
// SHA-256 verification, 16 KiB alignment checks, multi-part header checks,
// Section-0 ZSTD manifest checks, Section-3/4 expert slab + STRP validation,
// DMTP-5 header validation, and Section-5 `"STCHK31\0"` golden self-check.
// =============================================================================

#include "strata/nemochonk/nemochonk_pack_verifier.hpp"

#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "zstd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace strata::nemochonk {
namespace {

// -----------------------------------------------------------------------------
// 1. Self-Contained FIPS 180-4 SHA-256 (Zero OpenSSL Dependency)
// -----------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
            0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
        };
        total_bytes_ = 0ull;
        buf_len_     = 0u;
    }

    void update(const void* data, size_t len) noexcept {
        if (!data || len == 0u) {
            return;
        }
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);

        if (buf_len_ > 0u) {
            const size_t take = std::min(len, size_t{64u} - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                transform(buf_.data());
                buf_len_ = 0u;
            }
        }

        while (len >= 64u) {
            transform(p);
            p += 64u;
            len -= 64u;
        }

        if (len > 0u) {
            std::memcpy(buf_.data(), p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> final() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            if (buf_len_ < 64u) {
                std::memset(buf_.data() + buf_len_, 0, 64u - buf_len_);
            }
            transform(buf_.data());
            buf_len_ = 0u;
        }
        if (buf_len_ < 56u) {
            std::memset(buf_.data() + buf_len_, 0, 56u - buf_len_);
        }

        const uint64_t bit_len = total_bytes_ * 8ull;
        for (int i = 0; i < 8; ++i) {
            buf_[56u + static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        transform(buf_.data());

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[static_cast<size_t>(i)] & 0xFFu);
        }
        return out;
    }

private:
    static inline constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> k = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
            0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
            0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
            0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
            0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
            0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
            0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
            0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
            0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
        };

        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1   = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch   = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[static_cast<size_t>(i)] + w[i];
            const uint32_t S0   = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8>  state_{};
    uint64_t                 total_bytes_ = 0ull;
    std::array<uint8_t, 64>  buf_{};
    size_t                   buf_len_     = 0u;
};

// -----------------------------------------------------------------------------
// 2. File I/O & Formatting Helpers
// -----------------------------------------------------------------------------
struct FileCloser {
    void operator()(std::FILE* fp) const noexcept {
        if (fp) {
            std::fclose(fp);
        }
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

uint64_t query_file_size(std::FILE* fp) noexcept {
    if (!fp) {
        return 0ull;
    }
#if defined(_WIN32)
    const __int64 cur = _ftelli64(fp);
    if (cur < 0 || _fseeki64(fp, 0, SEEK_END) != 0) {
        return 0ull;
    }
    const __int64 end = _ftelli64(fp);
    _fseeki64(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0ull;
#else
    const off_t cur = ftello(fp);
    if (cur < 0 || fseeko(fp, 0, SEEK_END) != 0) {
        return 0ull;
    }
    const off_t end = ftello(fp);
    fseeko(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0ull;
#endif
}

bool read_exact_at(
    std::FILE*   fp,
    uint64_t     offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) {
    if (!fp) {
        err = "Null file handle";
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
    if (!seek_abs(fp, offset)) {
        err = "Seek failed at offset " + std::to_string(offset);
        return false;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < bytes) {
        const size_t n = std::fread(out + done, 1u, bytes - done, fp);
        if (n == 0u) {
            err = "Unexpected EOF reading " + std::to_string(bytes) +
                  " B at offset " + std::to_string(offset + done);
            return false;
        }
        done += n;
    }
    return true;
}

bool stream_sha256_range(
    std::FILE*               fp,
    uint64_t                 offset,
    uint64_t                 byte_length,
    std::array<uint8_t, 32>& digest_out,
    std::string&             err
) {
    if (!fp) {
        err = "Null file handle for SHA-256 stream";
        return false;
    }
    if (!seek_abs(fp, offset)) {
        err = "Seek failed during SHA-256 verification at offset " + std::to_string(offset);
        return false;
    }
    static constexpr size_t kChunkBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> buf(std::min<uint64_t>(kChunkBytes, std::max<uint64_t>(1ull, byte_length)));
    Sha256 hasher;
    uint64_t rem = byte_length;
    while (rem > 0ull) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        const size_t got  = std::fread(buf.data(), 1u, want, fp);
        if (got != want) {
            err = "Short read during SHA-256 verification at offset " +
                  std::to_string(offset + (byte_length - rem));
            return false;
        }
        hasher.update(buf.data(), got);
        rem -= static_cast<uint64_t>(got);
    }
    digest_out = hasher.final();
    return true;
}

bool is_all_zero(const uint8_t* p, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        if (p[i] != 0u) {
            return false;
        }
    }
    return true;
}

bool parse_multipart_suffix(
    const std::string& path,
    std::string&       prefix_out,
    uint32_t&          part_num_out,
    int&               digit_width_out
) {
    static constexpr const char kExt[] = ".strata";
    constexpr size_t kExtLen = 7u;
    if (path.size() < kExtLen + 3u) {
        return false;
    }
    if (path.compare(path.size() - kExtLen, kExtLen, kExt) != 0) {
        return false;
    }
    const size_t digits_end = path.size() - kExtLen;
    size_t pos = digits_end;
    while (pos > 0u && std::isdigit(static_cast<unsigned char>(path[pos - 1u])) != 0) {
        --pos;
    }
    if (pos == digits_end || pos == 0u || path[pos - 1u] != '-') {
        return false;
    }
    const int width = static_cast<int>(digits_end - pos);
    if (width < 2 || width > 6) {
        return false;
    }
    const uint64_t val = std::strtoull(path.substr(pos, static_cast<size_t>(width)).c_str(), nullptr, 10);
    if (val == 0ull || val > 65535ull) {
        return false;
    }
    prefix_out      = path.substr(0u, pos);
    part_num_out    = static_cast<uint32_t>(val);
    digit_width_out = width;
    return true;
}

std::string format_part_path(const std::string& prefix, uint32_t part_num, int width) {
    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%0*u", width, part_num);
    return prefix + buf + ".strata";
}

bool is_supported_profile(uint16_t profile) noexcept {
    return profile == 0u || profile == 1u || profile == 3u || profile == 4u;
}

bool is_valid_expert_codec(uint8_t code) noexcept {
    switch (code) {
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K:
        case CODEC_S2_E8P:
        case CODEC_S8_K:
        case CODEC_MXFP4:
        case CODEC_BF16:
        case CODEC_F32:
            return true;
        default:
            return false;
    }
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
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
                    char hex[8]{};
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3. Lightweight Self-Contained JSON Parser for Section-0 Manifest Validation
// -----------------------------------------------------------------------------
struct JsonMember;

struct JsonValue {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool                    b      = false;
    double                  num    = 0.0;
    int64_t                 i64    = 0;
    bool                    is_int = false;
    std::string             s;
    std::vector<JsonValue>  a;
    std::vector<JsonMember> o;

    const JsonValue* get(const char* key) const noexcept;
    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (type != Num) return def;
        if (is_int) return i64 >= 0 ? static_cast<uint64_t>(i64) : def;
        return (num >= 0.0 && num < 1.8e19) ? static_cast<uint64_t>(num) : def;
    }
};

struct JsonMember {
    std::string key;
    JsonValue   val;
    JsonMember(std::string k, JsonValue v) : key(std::move(k)), val(std::move(v)) {}
};

const JsonValue* JsonValue::get(const char* key) const noexcept {
    if (type != Obj) {
        return nullptr;
    }
    for (const auto& m : o) {
        if (m.key == key) {
            return &m.val;
        }
    }
    return nullptr;
}

class JsonParser {
public:
    JsonParser(const char* p, size_t n) : p_(p), e_(p + n) {}

    JsonValue parse() {
        JsonValue v = parse_value();
        skip_ws();
        if (p_ != e_) {
            fail("trailing characters after JSON root");
        }
        return v;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    [[noreturn]] void fail(const char* msg) {
        throw std::runtime_error(std::string("Section 0 manifest JSON parse error: ") + msg);
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= e_) fail("unexpected EOF");
        const char c = *p_;
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Str;
            v.s    = parse_string();
            return v;
        }
        if (c == 't') {
            if (e_ - p_ < 4 || std::memcmp(p_, "true", 4) != 0) fail("invalid literal");
            p_ += 4;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.b    = true;
            return v;
        }
        if (c == 'f') {
            if (e_ - p_ < 5 || std::memcmp(p_, "false", 5) != 0) fail("invalid literal");
            p_ += 5;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.b    = false;
            return v;
        }
        if (c == 'n') {
            if (e_ - p_ < 4 || std::memcmp(p_, "null", 4) != 0) fail("invalid literal");
            p_ += 4;
            return JsonValue{};
        }
        return parse_number();
    }

    JsonValue parse_number() {
        const char* start = p_;
        bool is_int = true;
        if (*p_ == '-') {
            ++p_;
        }
        while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' ||
                           *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
            if (*p_ == '.' || *p_ == 'e' || *p_ == 'E') {
                is_int = false;
            }
            ++p_;
        }
        if (p_ == start) fail("bad number");
        std::string tmp(start, static_cast<size_t>(p_ - start));
        JsonValue v;
        v.type   = JsonValue::Num;
        v.num    = std::strtod(tmp.c_str(), nullptr);
        v.is_int = is_int;
        if (is_int) {
            v.i64 = std::strtoll(tmp.c_str(), nullptr, 10);
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    std::string parse_string() {
        ++p_;
        std::string out;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) fail("unterminated escape");
                const char c = *p_++;
                switch (c) {
                    case 'n':  out.push_back('\n'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case '/':  out.push_back('/'); break;
                    case '\\': out.push_back('\\'); break;
                    case '"':  out.push_back('"'); break;
                    case 'u': {
                        if (e_ - p_ < 4) fail("short unicode escape");
                        uint32_t cp = static_cast<uint32_t>(
                            std::strtoul(std::string(p_, 4).c_str(), nullptr, 16));
                        p_ += 4;
                        if (cp >= 0xD800u && cp < 0xDC00u && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                            const uint32_t lo = static_cast<uint32_t>(
                                std::strtoul(std::string(p_ + 2, 4).c_str(), nullptr, 16));
                            p_ += 6;
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        fail("unknown escape");
                }
            } else {
                const char* s = p_;
                while (p_ < e_ && *p_ != '"' && *p_ != '\\') {
                    ++p_;
                }
                out.append(s, static_cast<size_t>(p_ - s));
            }
        }
        if (p_ >= e_) fail("unterminated string");
        ++p_;
        return out;
    }

    JsonValue parse_array() {
        ++p_;
        JsonValue v;
        v.type = JsonValue::Arr;
        skip_ws();
        if (p_ < e_ && *p_ == ']') {
            ++p_;
            return v;
        }
        for (;;) {
            v.a.push_back(parse_value());
            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == ']') {
                ++p_;
                break;
            }
            fail("expected ',' or ']'");
        }
        return v;
    }

    JsonValue parse_object() {
        ++p_;
        JsonValue v;
        v.type = JsonValue::Obj;
        skip_ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
            return v;
        }
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '"') fail("expected object key");
            std::string key = parse_string();
            skip_ws();
            if (p_ >= e_ || *p_ != ':') fail("expected ':'");
            ++p_;
            v.o.emplace_back(std::move(key), parse_value());
            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == '}') {
                ++p_;
                break;
            }
            fail("expected ',' or '}'");
        }
        return v;
    }
};

bool decompress_zstd_section0(
    const std::vector<uint8_t>& raw,
    std::string&                json_out,
    std::string&                err
) {
    if (raw.empty()) {
        err = "Section 0 manifest is empty";
        return false;
    }
    const uint8_t* ptr = raw.data();
    size_t         rem = raw.size();
    while (rem >= 4u) {
        uint32_t magic = 0u;
        std::memcpy(&magic, ptr, sizeof(uint32_t));
        const size_t fsz = ZSTD_findFrameCompressedSize(ptr, rem);
        if (ZSTD_isError(fsz) || fsz == 0u || fsz > rem) {
            err = std::string("Section 0 ZSTD framing error: ") + ZSTD_getErrorName(fsz);
            return false;
        }
        if ((magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START) {
            ptr += fsz;
            rem -= fsz;
            continue;
        }
        const unsigned long long rsize = ZSTD_getFrameContentSize(ptr, fsz);
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            return false;
        }
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > (256ull << 20)) {
                err = "Section 0 decompressed size exceeds 256 MiB limit";
                return false;
            }
            json_out.resize(static_cast<size_t>(rsize));
            const size_t dsize = ZSTD_decompress(json_out.data(), json_out.size(), ptr, fsz);
            if (ZSTD_isError(dsize)) {
                err = std::string("Section 0 ZSTD_decompress failed: ") + ZSTD_getErrorName(dsize);
                return false;
            }
            json_out.resize(dsize);
            return true;
        }

        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        if (!dctx) {
            err = "Failed to allocate ZSTD_DCtx";
            return false;
        }
        ZSTD_inBuffer in_buf{ptr, fsz, 0u};
        std::vector<char> chunk(1u << 18);
        json_out.clear();
        while (in_buf.pos < in_buf.size) {
            ZSTD_outBuffer out_buf{chunk.data(), chunk.size(), 0u};
            const size_t ret = ZSTD_decompressStream(dctx, &out_buf, &in_buf);
            if (ZSTD_isError(ret)) {
                err = std::string("Section 0 ZSTD_decompressStream failed: ") + ZSTD_getErrorName(ret);
                ZSTD_freeDCtx(dctx);
                return false;
            }
            json_out.append(chunk.data(), out_buf.pos);
            if (json_out.size() > (256u << 20)) {
                err = "Section 0 streamed manifest exceeds 256 MiB limit";
                ZSTD_freeDCtx(dctx);
                return false;
            }
        }
        ZSTD_freeDCtx(dctx);
        return true;
    }
    err = "Section 0 contains only skippable frames and no ZSTD manifest payload";
    return false;
}

struct PartValidation {
    std::string         path;
    uint32_t            part_index = 0u;
    uint64_t            file_size  = 0ull;
    StrataFileHeaderV12 hdr{};
    UniqueFile          fp;
};

bool validate_part_header_16k(
    const std::string& path,
    PartValidation&    out,
    std::string&       err
) {
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        err = "Missing or non-regular .strata file '" + path + "'";
        return false;
    }
    UniqueFile fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
        err = "Failed to open .strata file '" + path + "'";
        return false;
    }
    const uint64_t fsz = query_file_size(fp.get());
    if (fsz < sizeof(StrataFileHeaderV12)) {
        err = "Truncated .strata file '" + path + "' (" + std::to_string(fsz) + " < 16384 B header)";
        return false;
    }
    if ((fsz % kPageAlignBytes) != 0ull) {
        err = "File size " + std::to_string(fsz) + " B is not 16 KiB (16384 B) aligned in '" + path + "'";
        return false;
    }

    StrataFileHeaderV12 hdr{};
    if (!read_exact_at(fp.get(), 0ull, &hdr, sizeof(hdr), err)) {
        return false;
    }
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        err = "Invalid .strata magic in '" + path + "' (expected STRATA\\0\\x01)";
        return false;
    }
    if (hdr.num_sections != 6u) {
        err = "Invalid num_sections=" + std::to_string(hdr.num_sections) + " in '" + path + "'";
        return false;
    }
    if (hdr.tile_layout_id >= 4096u) {
        err = "Invalid tile_layout_id=" + std::to_string(hdr.tile_layout_id) +
              " (expected 16 KiB v1.2 section table at 0x20) in '" + path + "'";
        return false;
    }
    if (!is_supported_profile(hdr.profile)) {
        err = "Unsupported .strata profile=" + std::to_string(hdr.profile) +
              " (expected 0=TieredCore, 1=UnifiedCore, 3=VisionShard, 4=DrafterShard) in '" + path + "'";
        return false;
    }

    struct Range {
        uint64_t off;
        uint64_t end;
        uint32_t id;
    };
    std::vector<Range> ranges;
    ranges.reserve(6);

    for (uint32_t s = 0u; s < 6u; ++s) {
        const StrataSectionEntryV12& sec = hdr.sections[s];
        if (sec.section_id != s) {
            err = "Section table entry " + std::to_string(s) + " has mismatched section_id=" +
                  std::to_string(sec.section_id) + " in '" + path + "'";
            return false;
        }
        if (sec.byte_length == 0ull) {
            continue;
        }
        if ((sec.file_offset % kPageAlignBytes) != 0ull) {
            err = "Section " + std::to_string(s) + " file_offset=" + std::to_string(sec.file_offset) +
                  " is not 16 KiB aligned in '" + path + "'";
            return false;
        }
        if ((sec.byte_length % kPageAlignBytes) != 0ull) {
            err = "Section " + std::to_string(s) + " byte_length=" + std::to_string(sec.byte_length) +
                  " is not 16 KiB aligned in '" + path + "'";
            return false;
        }
        if (sec.file_offset < sizeof(StrataFileHeaderV12) ||
            sec.file_offset > fsz ||
            sec.byte_length > (fsz - sec.file_offset)) {
            err = "Section " + std::to_string(s) + " bounds [" + std::to_string(sec.file_offset) +
                  ", +" + std::to_string(sec.byte_length) + ") exceed file_size=" +
                  std::to_string(fsz) + " in '" + path + "'";
            return false;
        }
        ranges.push_back(Range{sec.file_offset, sec.file_offset + sec.byte_length, s});
    }

    if (ranges.empty()) {
        err = "All 6 sections are empty in '" + path + "'";
        return false;
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.off < b.off;
    });
    for (size_t i = 1u; i < ranges.size(); ++i) {
        if (ranges[i].off < ranges[i - 1u].end) {
            err = "Sections " + std::to_string(ranges[i - 1u].id) + " and " +
                  std::to_string(ranges[i].id) + " overlap in '" + path + "'";
            return false;
        }
    }

    out.path       = path;
    out.part_index = (hdr.part_count > 1u) ? hdr.part_index : (hdr.part_index == 0u ? 1u : hdr.part_index);
    out.file_size  = fsz;
    out.hdr        = hdr;
    out.fp         = std::move(fp);
    return true;
}

// What a pack is, from header profile + manifest architecture. The real release packs use
// the `nemochonk_mistral5_*` / `nemochonk_pixtral_*` tags; the synthetic CTest fixtures use the
// older `nemochonk_*_v31` tags. The real DMTP5 pack is header profile 0 (not 4).
enum class PackKind { Unknown, Core, Drafter, Vision };

struct ArchRule {
    uint16_t    profile;
    const char* arch;
    PackKind    kind;
    bool        real;
};

constexpr ArchRule kArchRules[] = {
    {0u, "nemochonk_mistral5_nano_95b_a7b",       PackKind::Core,    true},
    {1u, "nemochonk_mistral5_nano_95b_a7b",       PackKind::Core,    true},
    {0u, "nemochonk_mistral5_nano_95b_a7b_dmtp5", PackKind::Drafter, true},
    {4u, "nemochonk_mistral5_nano_95b_a7b_dmtp5", PackKind::Drafter, true},
    {3u, "nemochonk_pixtral_vision_30l",          PackKind::Vision,  true},
    {0u, "nemochonk_nano_v31",                    PackKind::Core,    false},
    {1u, "nemochonk_nano_v31",                    PackKind::Core,    false},
    {3u, "nemochonk_vision_v31",                  PackKind::Vision,  false},
    {4u, "nemochonk_dmtp5_v31",                   PackKind::Drafter, false},
};

const ArchRule* find_arch_rule(uint16_t profile, const std::string& arch) noexcept {
    for (const auto& r : kArchRules) {
        if (r.profile == profile && arch == r.arch) return &r;
    }
    return nullptr;
}

std::string accepted_archs_for_profile(uint16_t profile) {
    std::string out;
    for (const auto& r : kArchRules) {
        if (r.profile != profile) continue;
        if (!out.empty()) out += "' or '";
        out += r.arch;
    }
    return out;
}

uint64_t align_16k(uint64_t v) noexcept {
    return ((v + kPageAlignBytes - 1ull) / kPageAlignBytes) * kPageAlignBytes;
}

const JsonValue* find_manifest_key(const JsonValue& root, const char* key) noexcept {
    const JsonValue* mc       = root.get("model_config");
    const JsonValue* cfg_obj  = root.get("config");
    const JsonValue* text_cfg = (cfg_obj != nullptr) ? cfg_obj->get("text_config") : nullptr;
    if (mc)       { if (const JsonValue* v = mc->get(key)) return v; }
    if (text_cfg) { if (const JsonValue* v = text_cfg->get(key)) return v; }
    if (cfg_obj)  { if (const JsonValue* v = cfg_obj->get(key)) return v; }
    return root.get(key);
}

bool extract_manifest_arch(const JsonValue& root, std::string& arch_out) {
    const JsonValue* v = find_manifest_key(root, "arch");
    if (!v) v = find_manifest_key(root, "architecture");
    if (!v || v->type != JsonValue::Str || v->s.empty()) {
        return false;
    }
    arch_out = v->s;
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Static SHA-256 & Profile Helpers
// -----------------------------------------------------------------------------
const char* NemoChonkPackVerifier::profile_name(uint16_t profile) noexcept {
    switch (profile) {
        case 0u: return "TieredCore";
        case 1u: return "UnifiedCore";
        case 3u: return "VisionShard";
        case 4u: return "DrafterShard";
        default: return "Unknown";
    }
}

std::array<uint8_t, 32> NemoChonkPackVerifier::sha256_bytes(const void* data, size_t len) noexcept {
    Sha256 h;
    h.update(data, len);
    return h.final();
}

std::string NemoChonkPackVerifier::bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t b = data[i];
        out[i * 2u + 0u] = kHex[(b >> 4) & 0x0Fu];
        out[i * 2u + 1u] = kHex[b & 0x0Fu];
    }
    return out;
}

std::string NemoChonkPackVerifier::sha256_hex(const void* data, size_t len) {
    const auto d = sha256_bytes(data, len);
    return bytes_to_hex(d.data(), d.size());
}

// -----------------------------------------------------------------------------
// PackAuditReport Serialization
// -----------------------------------------------------------------------------
std::string PackAuditReport::to_json() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{"
       << "\"ok\":" << (ok ? "true" : "false") << ","
       << "\"path\":\"" << json_escape(path) << "\","
       << "\"part_paths\":[";
    for (size_t i = 0u; i < part_paths.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(part_paths[i]) << "\"";
    }
    os << "],"
       << "\"profile\":" << profile << ","
       << "\"profile_name\":\"" << json_escape(profile_name) << "\","
       << "\"arch\":\"" << json_escape(arch) << "\","
       << "\"vocab_size\":" << vocab_size << ","
       << "\"n_moe_layers\":" << n_moe_layers << ","
       << "\"n_experts\":" << n_experts << ","
       << "\"total_file_bytes\":" << total_file_bytes << ","
       << "\"part_count\":" << part_count << ","
       << "\"section5_checked\":" << (section5_checked ? "true" : "false") << ","
       << "\"section5_ok\":" << (section5_ok ? "true" : "false") << ","
       << "\"section5_vectors_checked\":" << section5_vectors_checked << ","
       << "\"section5_format\":\"" << json_escape(section5_format) << "\","
       << "\"section5_version\":" << section5_version << ","
       << "\"section5_records\":[";
    for (size_t i = 0u; i < section5_records.size(); ++i) {
        const auto& r = section5_records[i];
        if (i > 0u) os << ",";
        os << std::setprecision(9)
           << "{\"code\":\"" << json_escape(r.code) << "\",\"code_id\":" << static_cast<unsigned>(r.code_id)
           << ",\"n_elems\":" << r.n_elems << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"max_rel_err\":" << r.max_rel_err << ",\"has_dots\":" << (r.has_dots ? "true" : "false")
           << ",\"dot_f32_ref\":" << r.dot_f32_ref << ",\"dot_f32_got\":" << r.dot_f32_got
           << ",\"dot_fwht_ref\":" << r.dot_fwht_ref << ",\"dot_fwht_got\":" << r.dot_fwht_got
           << ",\"ok\":" << (r.ok ? "true" : "false") << "}";
    }
    os << std::setprecision(3) << "],"
       << "\"sha256_verified_all\":" << (sha256_verified_all ? "true" : "false") << ","
       << "\"elapsed_ms\":" << elapsed_ms << ","
       << "\"codec_histogram\":{";
    {
        bool first = true;
        for (const auto& kv : codec_histogram) {
            if (!first) os << ",";
            first = false;
            os << "\"" << json_escape(kv.first) << "\":" << kv.second;
        }
    }
    os << "},\"sections\":[";
    for (size_t i = 0u; i < sections.size(); ++i) {
        if (i > 0u) os << ",";
        const auto& s = sections[i];
        os << "{"
           << "\"section_id\":" << s.section_id << ","
           << "\"part_index\":" << s.part_index << ","
           << "\"file_offset\":" << s.file_offset << ","
           << "\"byte_length\":" << s.byte_length << ","
           << "\"sha256_checked\":" << (s.sha256_checked ? "true" : "false") << ","
           << "\"sha256_ok\":" << (s.sha256_ok ? "true" : "false") << ","
           << "\"sha256\":\"" << json_escape(s.sha256_hex) << "\""
           << "}";
    }
    os << "],\"errors\":[";
    for (size_t i = 0u; i < errors.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(errors[i]) << "\"";
    }
    os << "],\"warnings\":[";
    for (size_t i = 0u; i < warnings.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(warnings[i]) << "\"";
    }
    os << "]}";
    return os.str();
}

std::string PackAuditReport::to_human_summary() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Strata NemoChonk Pack Audit: " << (ok ? "PASS" : "FAIL") << "\n"
       << "  Path            : " << path << "\n"
       << "  Profile         : " << profile << " (" << profile_name << ")\n"
       << "  Architecture    : " << (arch.empty() ? "<unknown>" : arch) << "\n"
       << "  Vocab Size      : " << vocab_size << "\n"
       << "  Parts / Bytes   : " << part_count << " part(s), " << total_file_bytes << " B ("
       << (static_cast<double>(total_file_bytes) / static_cast<double>(1024ull * 1024ull * 1024ull))
       << " GiB)\n"
       << "  Section 5 Check : "
       << (!section5_checked ? "SKIPPED (empty)" : (section5_ok ? "PASS" : "FAIL"))
       << " (" << section5_vectors_checked << " vectors"
       << (section5_format.empty() ? std::string() : (", " + section5_format + " v" + std::to_string(section5_version)))
       << ")\n";
    for (const auto& r : section5_records) {
        char line[320];
        if (r.has_dots) {
            std::snprintf(line, sizeof(line),
                          "    %-7s n=%u max_abs=%.3e max_rel=%.3e dot_f32 %.7f/%.7f dot_fwht128 %.7f/%.7f (got/stored)\n",
                          r.code.c_str(), r.n_elems, r.max_abs_err, r.max_rel_err, r.dot_f32_got, r.dot_f32_ref,
                          r.dot_fwht_got, r.dot_fwht_ref);
        } else {
            std::snprintf(line, sizeof(line), "    %-7s n=%u max_abs=%.3e\n", r.code.c_str(), r.n_elems, r.max_abs_err);
        }
        os << line;
    }
    os
       << "  SHA-256 Stream  : " << (sha256_verified_all ? "VERIFIED" : "SKIPPED (metadata mode)") << "\n"
       << "  Elapsed         : " << elapsed_ms << " ms\n";
    if (!codec_histogram.empty()) {
        os << "  Codec Mix       :";
        for (const auto& kv : codec_histogram) {
            os << " " << kv.first << "=" << kv.second;
        }
        os << "\n";
    }
    for (const auto& w : warnings) {
        os << "  [WARN] " << w << "\n";
    }
    for (const auto& e : errors) {
        os << "  [ERR ] " << e << "\n";
    }
    return os.str();
}

// -----------------------------------------------------------------------------
// NemoChonkPackVerifier::verify_file
// -----------------------------------------------------------------------------
PackAuditReport NemoChonkPackVerifier::verify_file(
    const std::string& path,
    bool               verify_all_sha256
) {
    PackAuditOptions opts{};
    opts.verify_all_sha256 = verify_all_sha256;
    return verify_file(path, opts);
}

PackAuditReport NemoChonkPackVerifier::verify_file(
    const std::string&      path,
    const PackAuditOptions& opts
) {
    const auto t0 = std::chrono::steady_clock::now();
    PackAuditReport report{};
    report.path = path;

    auto finish = [&]() -> PackAuditReport {
        const auto t1 = std::chrono::steady_clock::now();
        report.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        report.ok         = report.errors.empty();
        return report;
    };

    // 1. Validate Part 1 entrypoint header + 16 KiB file size / section alignment
    PartValidation p1;
    std::string err;
    if (!validate_part_header_16k(path, p1, err)) {
        report.errors.push_back(err);
        return finish();
    }

    report.profile      = p1.hdr.profile;
    report.profile_name = profile_name(p1.hdr.profile);

    // Fail-closed refusal on non-Part-1 shard entrypoints
    std::string mp_prefix;
    uint32_t    mp_num   = 0u;
    int         mp_width = 0;
    const bool  has_mp_suffix = parse_multipart_suffix(path, mp_prefix, mp_num, mp_width);

    if (p1.hdr.part_index > 1u || (p1.hdr.part_count > 1u && p1.hdr.part_index != 1u)) {
        report.errors.push_back(
            "Non-Part-1 shard entrypoint refused: '" + path + "' has part_index=" +
            std::to_string(p1.hdr.part_index) + " (part_count=" +
            std::to_string(p1.hdr.part_count) + "); open -01.strata instead");
        return finish();
    }
    if (p1.hdr.part_count <= 1u && has_mp_suffix && mp_num != 1u) {
        report.errors.push_back(
            "Non-Part-1 shard entrypoint refused: '" + path + "' carries suffix -" +
            std::to_string(mp_num) + ".strata");
        return finish();
    }

    // 2. Discover & validate multi-part shards
    std::vector<PartValidation> parts;
    parts.push_back(std::move(p1));
    if (parts[0].hdr.part_count > 1u) {
        const uint16_t n_parts = parts[0].hdr.part_count;
        if (!has_mp_suffix || mp_num != 1u) {
            report.errors.push_back(
                "Multi-part .strata file '" + path + "' has part_count=" +
                std::to_string(n_parts) + " without a -01.strata entrypoint filename");
            return finish();
        }
        if ((parts[0].hdr.flags & 0x100u) == 0u) {
            report.warnings.push_back(
                "Multi-part header flags lack bit 8 (0x100) on '" + path + "'");
        }
        for (uint16_t pi = 2u; pi <= n_parts; ++pi) {
            const std::string pk_path = format_part_path(mp_prefix, pi, mp_width);
            PartValidation pk;
            if (!validate_part_header_16k(pk_path, pk, err)) {
                report.errors.push_back(err);
                return finish();
            }
            if (pk.hdr.part_index != pi) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' has part_index=" +
                    std::to_string(pk.hdr.part_index) + ", expected " + std::to_string(pi));
                return finish();
            }
            if (pk.hdr.part_count != n_parts) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' has part_count=" +
                    std::to_string(pk.hdr.part_count) + ", expected " + std::to_string(n_parts));
                return finish();
            }
            if (pk.hdr.profile != parts[0].hdr.profile) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' profile=" +
                    std::to_string(pk.hdr.profile) + " mismatches Part 1 profile=" +
                    std::to_string(parts[0].hdr.profile));
                return finish();
            }
            if (pk.hdr.tile_layout_id != parts[0].hdr.tile_layout_id) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' tile_layout_id mismatches Part 1");
                return finish();
            }
            parts.push_back(std::move(pk));
        }

        // Cross-part companion_sha256 binding consistency check (Section 3/4 split)
        if (n_parts == 2u) {
            const auto& h1 = parts[0].hdr;
            const auto& h2 = parts[1].hdr;
            if (!is_all_zero(h1.companion_sha256, 32u) &&
                h1.sections[4].byte_length == 0ull && h2.sections[4].byte_length > 0ull) {
                const bool match_sec4 = std::memcmp(h1.companion_sha256, h2.sections[4].sha256, 32u) == 0;
                const bool match_comp = std::memcmp(h1.companion_sha256, h2.companion_sha256, 32u) == 0;
                if (!match_sec4 && !match_comp) {
                    report.errors.push_back(
                        "Multi-part Part 1 companion_sha256 does not match Part 2 Section 4 digest");
                }
            }
            if (!is_all_zero(h2.companion_sha256, 32u) &&
                h2.sections[3].byte_length == 0ull && h1.sections[3].byte_length > 0ull) {
                const bool match_sec3 = std::memcmp(h2.companion_sha256, h1.sections[3].sha256, 32u) == 0;
                const bool match_comp = std::memcmp(h2.companion_sha256, h1.companion_sha256, 32u) == 0;
                if (!match_sec3 && !match_comp) {
                    report.errors.push_back(
                        "Multi-part Part 2 companion_sha256 does not match Part 1 Section 3 digest");
                }
            }
        }
    }

    report.part_count = static_cast<uint32_t>(parts.size());
    for (const auto& pt : parts) {
        report.part_paths.push_back(pt.path);
        report.total_file_bytes += pt.file_size;
    }

    if (parts[0].hdr.sections[0].byte_length == 0ull) {
        report.errors.push_back("Missing Section 0 ZSTD manifest in '" + path + "'");
        return finish();
    }

    // Also verify Part 2..N Section 0 ZSTD manifests when present
    for (size_t pi = 1u; pi < parts.size(); ++pi) {
        const auto& s0 = parts[pi].hdr.sections[0];
        if (s0.byte_length == 0ull) {
            continue;
        }
        std::vector<uint8_t> raw0(static_cast<size_t>(s0.byte_length));
        if (!read_exact_at(parts[pi].fp.get(), s0.file_offset, raw0.data(), raw0.size(), err)) {
            report.errors.push_back(err);
            return finish();
        }
        std::string jtxt;
        if (!decompress_zstd_section0(raw0, jtxt, err)) {
            report.errors.push_back("Part " + std::to_string(pi + 1u) + " " + err);
            return finish();
        }
        try {
            const JsonValue jroot = JsonParser(jtxt.data(), jtxt.size()).parse();
            if (jroot.type != JsonValue::Obj) {
                report.errors.push_back("Part " + std::to_string(pi + 1u) + " Section 0 is not a JSON object");
                return finish();
            }
            std::string part_arch;
            if (!extract_manifest_arch(jroot, part_arch) ||
                find_arch_rule(parts[0].hdr.profile, part_arch) == nullptr) {
                report.errors.push_back(
                    "Part " + std::to_string(pi + 1u) + " Section 0 arch mismatch (got '" +
                    part_arch + "', expected '" + accepted_archs_for_profile(parts[0].hdr.profile) + "')");
            }
        } catch (const std::exception& ex) {
            report.errors.push_back("Part " + std::to_string(pi + 1u) + " " + ex.what());
            return finish();
        }
    }

    // 3. Open via NemoChonkPackReader in fast metadata_only mode
    NemoChonkPackReader reader;
    if (!reader.open(path, err, /*metadata_only=*/true)) {
        report.errors.push_back(err);
        return finish();
    }

    // 4. Strict Section-0 manifest JSON parse + arch + vocab_size sanity
    JsonValue manifest_root;
    try {
        manifest_root = JsonParser(reader.manifest_json().data(), reader.manifest_json().size()).parse();
    } catch (const std::exception& ex) {
        report.errors.push_back(ex.what());
        return finish();
    }
    if (manifest_root.type != JsonValue::Obj) {
        report.errors.push_back("Section 0 manifest is not a JSON object");
        return finish();
    }

    std::string manifest_arch;
    const ArchRule* rule = nullptr;
    if (!extract_manifest_arch(manifest_root, manifest_arch)) {
        report.errors.push_back("Section 0 manifest missing required 'architecture' / 'arch' field");
    } else {
        report.arch = manifest_arch;
        rule = find_arch_rule(report.profile, manifest_arch);
        if (rule == nullptr) {
            report.errors.push_back(
                "Architecture mismatch for profile " + std::to_string(report.profile) +
                " (" + report.profile_name + "): got '" + manifest_arch +
                "', expected '" + accepted_archs_for_profile(report.profile) + "'");
        }
    }
    const PackKind kind      = rule ? rule->kind : PackKind::Unknown;
    const bool     real_pack = rule != nullptr && rule->real;
    if (real_pack) {
        const JsonValue* fv = manifest_root.get("format_version");
        if (!fv || fv->type != JsonValue::Str) {
            report.errors.push_back("Real pack manifest missing 'format_version'");
        } else if (fv->s != "strata_v3.1_c1.2") {
            report.warnings.push_back("Manifest format_version '" + fv->s + "' (this verifier knows strata_v3.1_c1.2)");
        }
        // Manifest profile, when given, must agree with the header profile.
        if (const JsonValue* pv = manifest_root.get("profile")) {
            const bool says_vision = pv->type == JsonValue::Str && pv->s.find("VISION") != std::string::npos;
            const bool mismatch =
                (pv->type == JsonValue::Num && pv->as_u64() != report.profile) ||
                (pv->type == JsonValue::Str && says_vision != (report.profile == 3u));
            if (mismatch) {
                report.errors.push_back("Manifest profile does not match header profile " +
                                        std::to_string(report.profile));
            }
        }
    }

    // vocab_size: the `vocab_size` key (fixtures) or, on real packs, tok_embeddings / output rows.
    const JsonValue* vocab_v = find_manifest_key(manifest_root, "vocab_size");
    const TrunkTensorMeta* emb_m = reader.find_trunk_tensor("tok_embeddings.weight");
    const TrunkTensorMeta* out_m = reader.find_trunk_tensor("output.weight");
    if (vocab_v != nullptr) {
        if (vocab_v->type != JsonValue::Num || !vocab_v->is_int || vocab_v->i64 <= 0 || vocab_v->i64 > 16777216) {
            report.errors.push_back("Invalid manifest vocab_size (must be integer in 1..16777216)");
        } else {
            report.vocab_size = static_cast<uint32_t>(vocab_v->i64);
        }
    } else if (kind == PackKind::Core && (emb_m || out_m)) {
        const uint64_t ve = (emb_m && emb_m->shape.size() == 2u) ? emb_m->shape[0] : 0ull;
        const uint64_t vo = (out_m && out_m->shape.size() == 2u) ? out_m->shape[0] : 0ull;
        if ((emb_m && ve == 0u) || (out_m && vo == 0u) || (ve != 0u && vo != 0u && ve != vo) ||
            std::max(ve, vo) > 16777216ull) {
            report.errors.push_back("Vocab from tok_embeddings / output.weight rows is inconsistent (" +
                                    std::to_string(ve) + " / " + std::to_string(vo) + ")");
        } else {
            report.vocab_size = static_cast<uint32_t>(std::max(ve, vo));
        }
    } else if (kind == PackKind::Core) {
        report.errors.push_back("Core pack manifest has neither 'vocab_size' nor tok_embeddings / output.weight");
    } else if (report.profile == 4u) {
        const JsonValue* sv = find_manifest_key(manifest_root, "screen_vocab_size");
        if (!sv) {
            if (const JsonValue* d5_obj = manifest_root.get("dmtp5")) {
                sv = d5_obj->get("screen_vocab_size");
            }
        }
        if (sv && sv->type == JsonValue::Num && sv->is_int && sv->i64 > 0) {
            report.vocab_size = static_cast<uint32_t>(sv->i64);
        }
    }

    const ModelConfig& cfg = reader.config();
    const uint64_t sec1_len = reader.header().sections[1].byte_length;
    const uint64_t sec2_len = reader.header().sections[2].byte_length;
    const uint64_t sec4_len = reader.header().sections[4].byte_length;
    const uint64_t sec5_len = reader.header().sections[5].byte_length;

    // Validate trunk tensor & section 2 blob ranges when declared in manifest
    for (const auto& t : reader.trunk_tensors()) {
        if (t.bytes == 0ull || t.offset > sec1_len || t.bytes > (sec1_len - t.offset)) {
            report.errors.push_back(
                "Trunk tensor '" + t.name + "' out of Section 1 bounds (offset=" +
                std::to_string(t.offset) + ", bytes=" + std::to_string(t.bytes) +
                ", sec1_bytes=" + std::to_string(sec1_len) + ")");
            break;
        }
    }
    for (const auto& b : reader.section2_blobs()) {
        if (b.bytes == 0ull || b.offset > sec2_len || b.bytes > (sec2_len - b.offset)) {
            report.errors.push_back(
                "Section 2 blob '" + b.name + "' out of bounds (offset=" +
                std::to_string(b.offset) + ", bytes=" + std::to_string(b.bytes) +
                ", sec2_bytes=" + std::to_string(sec2_len) + ")");
            break;
        }
    }

    // Byte length must match shape x codec; offsets 256 B aligned; no two tensors overlap.
    // (Only for codecs with a fixed size law; unknown format strings are reported.)
    auto check_layout = [&](const char* what, const std::string& name, uint64_t off, uint64_t bytes,
                            uint32_t rows, uint32_t cols, uint8_t code) -> bool {
        if (code == CODEC_NONE) {
            report.errors.push_back(std::string(what) + " '" + name + "' has an unknown format / dtype");
            return false;
        }
        const uint64_t n = static_cast<uint64_t>(rows) * cols;
        const bool sb_codec = code != CODEC_MXFP4 && code < CODEC_BF16;
        if (n == 0u || (sb_codec && (n % kSuperblockWeights) != 0u) ||
            (code == CODEC_MXFP4 && (cols % kMxfp4BlockWeights) != 0u)) {
            report.errors.push_back(std::string(what) + " '" + name + "' shape does not fit codec " + codec_name(code));
            return false;
        }
        const uint64_t want = encoded_matrix_bytes(rows, cols, code);
        if (bytes != want) {
            report.errors.push_back(std::string(what) + " '" + name + "' bytes=" + std::to_string(bytes) +
                                    " != " + std::to_string(want) + " for shape [" + std::to_string(rows) +
                                    ", " + std::to_string(cols) + "] " + codec_name(code));
            return false;
        }
        if ((off % kTensorAlignBytes) != 0u) {
            report.errors.push_back(std::string(what) + " '" + name + "' offset " + std::to_string(off) +
                                    " is not 256 B aligned");
            return false;
        }
        return true;
    };
    if (real_pack) {
        struct Span { uint64_t off, end; const std::string* name; };
        std::vector<Span> spans;
        for (const auto& t : reader.trunk_tensors()) {
            if (!check_layout("Trunk tensor", t.name, t.offset, t.bytes, t.rows, t.cols, t.code_id)) break;
            spans.push_back(Span{t.offset, t.offset + t.bytes, &t.name});
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.off < b.off; });
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i].off < spans[i - 1u].end) {
                report.errors.push_back("Trunk tensors '" + *spans[i - 1u].name + "' and '" + *spans[i].name + "' overlap");
                break;
            }
        }
        for (const auto& b : reader.section2_blobs()) {
            if (!check_layout("Section 2 blob", b.name, b.offset, b.bytes, b.rows, b.cols, b.code_id)) break;
        }
    }

    // 5. Profile-Specific Deep Validation
    if (kind == PackKind::Core || (kind == PackKind::Drafter && real_pack)) {
        // Core pack (`TieredCore` / `UnifiedCore`), and the real DMTP5 pack, which carries one
        // 512-expert MoE layer (`mtp_layers.0`) in the same Section 3/4 layout.
        if (sec1_len == 0ull) {
            report.errors.push_back("Core pack missing non-empty Section 1 trunk arena");
        }

        report.n_moe_layers = cfg.n_moe_layers;
        report.n_experts    = cfg.n_experts;

        if (cfg.n_moe_layers == 0u || cfg.n_experts == 0u) {
            report.errors.push_back("Core pack manifest has zero n_moe_layers or n_experts");
        } else {
            const uint64_t expected_experts =
                static_cast<uint64_t>(cfg.n_moe_layers) * static_cast<uint64_t>(cfg.n_experts);
            const auto& exps = reader.experts();
            if (exps.size() != expected_experts) {
                report.errors.push_back(
                    "Expert directory entry count mismatch: got " + std::to_string(exps.size()) +
                    ", expected " + std::to_string(expected_experts));
            }
            if (sec4_len == 0ull) {
                report.errors.push_back("Core pack has empty Section 4 expert slab arena");
            }

            struct SlabRange {
                uint64_t off;
                uint64_t end;
                size_t   idx;
            };
            std::vector<SlabRange> slabs;
            slabs.reserve(exps.size());

            for (size_t i = 0u; i < exps.size(); ++i) {
                const StrataExpertEntryV11& e = exps[i];
                if (e.expert_id >= cfg.n_experts) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has out-of-range expert_id=" +
                        std::to_string(e.expert_id) + " (n_experts=" + std::to_string(cfg.n_experts) + ")");
                    break;
                }
                if ((e.body_offset % kPageAlignBytes) != 0ull ||
                    e.body_bytes == 0u || (e.body_bytes % kPageAlignBytes) != 0u) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " slab is not 16 KiB aligned (offset=" +
                        std::to_string(e.body_offset) + ", bytes=" + std::to_string(e.body_bytes) + ")");
                    break;
                }
                if (e.w2_offset == 0u || (e.w2_offset % kTensorAlignBytes) != 0u || e.w2_offset >= e.body_bytes) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has invalid 256 B w2_offset=" +
                        std::to_string(e.w2_offset) + " (body_bytes=" + std::to_string(e.body_bytes) + ")");
                    break;
                }
                if (e.body_offset > sec4_len || e.body_bytes > (sec4_len - e.body_offset)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " slab exceeds Section 4 bounds");
                    break;
                }
                if (!is_valid_expert_codec(e.w1_code_id) || !is_valid_expert_codec(e.w2_code_id)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has invalid codec id (w1=" +
                        std::to_string(e.w1_code_id) + ", w2=" + std::to_string(e.w2_code_id) + ")");
                    break;
                }

                if (reader.expert_aux_is_byte_lengths()) {
                    // Real packs: aux0 = w1 bytes (== w2_offset), aux1 = w2 bytes; slab = w1 | w2,
                    // padded to 16 KiB. w1 is [expert_hidden, latent], w2 is [latent, expert_hidden].
                    const uint64_t w1_b = encoded_matrix_bytes(cfg.expert_hidden_dim, cfg.latent_dim, e.w1_code_id);
                    const uint64_t w2_b = encoded_matrix_bytes(cfg.latent_dim, cfg.expert_hidden_dim, e.w2_code_id);
                    if (e.aux0 != w1_b || e.aux1 != w2_b ||
                        e.body_bytes != align_16k(static_cast<uint64_t>(e.w2_offset) + e.aux1)) {
                        report.errors.push_back(
                            "Expert entry " + std::to_string(i) + " (" + codec_name(e.w1_code_id) + ", " +
                            codec_name(e.w2_code_id) + ") w1/w2 bytes " + std::to_string(e.aux0) + "/" +
                            std::to_string(e.aux1) + " body " + std::to_string(e.body_bytes) +
                            " do not match codec sizes " + std::to_string(w1_b) + "/" + std::to_string(w2_b));
                        break;
                    }
                } else {
                    const float p_hit = e.empirical_p_hit();
                    if (!std::isfinite(p_hit) || p_hit < 0.0f || p_hit > 1.0f) {
                        report.errors.push_back(
                            "Expert entry " + std::to_string(i) + " has invalid STRP aux1 p_hit=" +
                            std::to_string(p_hit) + " (expected in [0, 1])");
                        break;
                    }
                }
                if (real_pack && e.expert_id != (i % cfg.n_experts)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has expert_id=" + std::to_string(e.expert_id) +
                        " (expected entry index moe_slot * n_experts + expert_id)");
                    break;
                }

                report.codec_histogram[codec_name(e.w1_code_id)] += 1ull;
                report.codec_histogram[codec_name(e.w2_code_id)] += 1ull;
                slabs.push_back(SlabRange{e.body_offset, e.body_offset + e.body_bytes, i});
            }

            std::sort(slabs.begin(), slabs.end(), [](const SlabRange& a, const SlabRange& b) {
                return a.off < b.off;
            });
            for (size_t i = 1u; i < slabs.size(); ++i) {
                if (slabs[i].off < slabs[i - 1u].end) {
                    report.errors.push_back(
                        "Section 4 expert slabs overlap between directory entries " +
                        std::to_string(slabs[i - 1u].idx) + " and " + std::to_string(slabs[i].idx));
                    break;
                }
            }

            // Validate vram_load_order if present
            if (!reader.vram_load_order().empty()) {
                const auto& ord = reader.vram_load_order();
                if (ord.size() != exps.size()) {
                    report.errors.push_back("Section 3 vram_load_order length mismatches expert count");
                } else {
                    std::vector<uint8_t> seen(ord.size(), 0u);
                    for (size_t i = 0u; i < ord.size(); ++i) {
                        if (ord[i] >= ord.size() || seen[ord[i]] != 0u) {
                            report.errors.push_back("Section 3 vram_load_order contains invalid or duplicate index");
                            break;
                        }
                        seen[ord[i]] = 1u;
                    }
                }
            }

            // Validate STRP payload in Section 1 (`sq.expert_profile_strp`) or Section 2 (`strp_prior_f32`)
            if (const TrunkTensorMeta* strp_meta = reader.find_trunk_tensor("sq.expert_profile_strp")) {
                if (strp_meta->bytes < 8ull) {
                    report.errors.push_back("sq.expert_profile_strp is smaller than 8 B STRP header");
                } else {
                    std::vector<uint8_t> strp_raw;
                    if (!reader.read_trunk_tensor_bytes("sq.expert_profile_strp", strp_raw, err)) {
                        report.errors.push_back(err);
                    } else if (strp_raw.size() < 8u || std::memcmp(strp_raw.data(), "STRP", 4u) != 0) {
                        report.errors.push_back("sq.expert_profile_strp missing 'STRP' magic");
                    } else {
                        uint32_t cnt = 0u;
                        std::memcpy(&cnt, strp_raw.data() + 4u, sizeof(uint32_t));
                        const size_t need = 8u + static_cast<size_t>(cnt) * sizeof(StrpProfileRecord);
                        if (strp_raw.size() < need) {
                            report.errors.push_back("sq.expert_profile_strp truncated");
                        } else if (cnt != expected_experts) {
                            report.errors.push_back(
                                "sq.expert_profile_strp count=" + std::to_string(cnt) +
                                " mismatches expected_experts=" + std::to_string(expected_experts));
                        } else {
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                StrpProfileRecord rec{};
                                std::memcpy(&rec, strp_raw.data() + 8u + r * sizeof(rec), sizeof(rec));
                                if (rec.moe_slot >= cfg.n_moe_layers || rec.expert_id >= cfg.n_experts) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has out-of-range slot/expert");
                                    break;
                                }
                                if (!std::isfinite(rec.p_hit) || rec.p_hit < 0.0f || rec.p_hit > 1.0f) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has out-of-range p_hit=" +
                                        std::to_string(rec.p_hit));
                                    break;
                                }
                                if (!std::isfinite(rec.gate_mass) || rec.gate_mass < 0.0f) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has invalid gate_mass");
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if (const Section2BlobMeta* prior_meta = reader.find_section2_blob("strp_prior_f32")) {
                if (prior_meta->bytes != expected_experts * sizeof(float)) {
                    report.errors.push_back("Section 2 strp_prior_f32 size mismatches expert count");
                } else {
                    std::vector<uint8_t> prior_raw;
                    if (!reader.read_section2_blob("strp_prior_f32", prior_raw, err)) {
                        report.errors.push_back(err);
                    } else {
                        for (size_t i = 0u; i < expected_experts; ++i) {
                            float p = 0.0f;
                            std::memcpy(&p, prior_raw.data() + i * sizeof(float), sizeof(float));
                            if (!std::isfinite(p) || p < 0.0f || p > 1.0f) {
                                report.errors.push_back(
                                    "Section 2 strp_prior_f32[" + std::to_string(i) + "] out of [0, 1]");
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Real packs: the manifest's own expert codec counts must match the directory.
        if (real_pack) {
            const JsonValue* rco = manifest_root.get("rco_summary");
            const JsonValue* cc  = rco ? rco->get("codec_counts") : nullptr;
            if (cc && cc->type == JsonValue::Obj) {
                for (const auto& kv : cc->o) {
                    const auto it = report.codec_histogram.find(kv.key);
                    const uint64_t have = (it == report.codec_histogram.end()) ? 0ull : it->second;
                    if (have != kv.val.as_u64(UINT64_MAX)) {
                        report.errors.push_back("rco_summary.codec_counts[" + kv.key + "]=" +
                                                std::to_string(kv.val.as_u64(0)) + " but the directory has " +
                                                std::to_string(have));
                    }
                }
            }
            if (const JsonValue* tre = manifest_root.get("total_routed_experts")) {
                if (tre->as_u64(0) != reader.experts().size()) {
                    report.errors.push_back("total_routed_experts=" + std::to_string(tre->as_u64(0)) +
                                            " but the directory has " + std::to_string(reader.experts().size()));
                }
            }
        }

        // Real DMTP5 pack: MTP block tensors + adapter, hot MXFP4 / cold S2_E8P split, prior.
        if (kind == PackKind::Drafter && real_pack) {
            static constexpr const char* kReq[] = {
                "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wk.weight",
                "mtp_layers.0.attention.wv.weight", "mtp_layers.0.attention.wo.weight",
                "mtp_layers.0.gate.weight", "mtp_layers.0.router_biases",
                "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight",
                "dmtp5.slot_pos_emb", "dmtp5.lora_A", "dmtp5.lora_B", "dmtp5.W_tree",
                "dmtp5.conf_head.weight", "dmtp5.conf_head.bias", "sq.e8p_tables",
            };
            for (const char* nm : kReq) {
                if (!reader.find_trunk_tensor(nm)) {
                    report.errors.push_back(std::string("DMTP5 pack missing trunk tensor '") + nm + "'");
                }
            }
            auto key_u64 = [&](const char* k) -> uint64_t {
                const JsonValue* v = manifest_root.get(k);
                return v ? v->as_u64(UINT64_MAX) : UINT64_MAX;
            };
            const uint64_t hot = key_u64("hot_mxfp4_experts");
            const uint64_t cold = key_u64("cold_s2_e8p_experts");
            const JsonValue* hot_ids = manifest_root.get("hot_expert_ids");
            const auto& exps = reader.experts();
            if (hot == UINT64_MAX || cold == UINT64_MAX || !hot_ids || hot_ids->type != JsonValue::Arr ||
                hot + cold != exps.size() || hot_ids->a.size() != hot) {
                report.errors.push_back("DMTP5 manifest hot/cold expert counts do not add up to the directory (" +
                                        std::to_string(exps.size()) + " entries)");
            } else {
                std::vector<uint8_t> is_hot(exps.size(), 0u);
                for (const auto& v : hot_ids->a) {
                    const uint64_t id = v.as_u64(UINT64_MAX);
                    if (id < is_hot.size()) is_hot[id] = 1u;
                }
                for (size_t i = 0u; i < exps.size(); ++i) {
                    const uint8_t want = is_hot[exps[i].expert_id] ? CODEC_MXFP4 : CODEC_S2_E8P;
                    if (exps[i].w1_code_id != want || exps[i].w2_code_id != want) {
                        report.errors.push_back("DMTP5 expert " + std::to_string(exps[i].expert_id) +
                                                " codec does not match its hot/cold class");
                        break;
                    }
                }
            }
            // Section 2 is a bare float32[n_experts] MTP routing prior (sums to 1).
            const auto& prior = reader.expert_p_hit();
            double sum = 0.0;
            bool   bad = prior.size() != exps.size();
            for (float p : prior) {
                if (!std::isfinite(p) || p < 0.0f || p > 1.0f) bad = true;
                sum += p;
            }
            if (bad || std::fabs(sum - 1.0) > 1e-3) {
                report.errors.push_back("DMTP5 Section 2 routing prior is not a float32[" +
                                        std::to_string(exps.size()) + "] distribution (sum=" +
                                        std::to_string(sum) + ")");
            }
        }
    } else if (report.profile == 3u) {
        // VisionShard (`nemochonk_vision_v31` fixtures, `nemochonk_pixtral_vision_30l` real)
        if (real_pack) {
            const JsonValue* nl = manifest_root.get("num_hidden_layers");
            std::vector<uint32_t> lids;
            const std::string pre = "vision_encoder.transformer.layers.";
            for (const auto& t : reader.trunk_tensors()) {
                if (t.name.rfind(pre, 0) != 0) continue;
                const uint32_t lid = static_cast<uint32_t>(std::strtoul(t.name.c_str() + pre.size(), nullptr, 10));
                if (std::find(lids.begin(), lids.end(), lid) == lids.end()) lids.push_back(lid);
            }
            if (!nl || nl->as_u64(0) != lids.size()) {
                report.errors.push_back("Vision num_hidden_layers=" + std::to_string(nl ? nl->as_u64(0) : 0ull) +
                                        " but Section 1 holds " + std::to_string(lids.size()) + " encoder layers");
            }
        }
        if (sec1_len == 0ull) {
            report.errors.push_back("VisionShard missing non-empty Section 1 payload");
        } else {
            size_t vision_tensor_count = reader.trunk_tensors().size();
            if (vision_tensor_count == 0u) {
                const JsonValue* alt = manifest_root.get("tensors");
                if (alt && alt->type == JsonValue::Arr) {
                    vision_tensor_count = alt->a.size();
                    for (const auto& item : alt->a) {
                        if (item.type != JsonValue::Obj) continue;
                        const JsonValue* off_v = item.get("offset");
                        const JsonValue* byt_v = item.get("bytes");
                        if (!off_v || !byt_v || off_v->i64 < 0 || byt_v->i64 <= 0) {
                            report.errors.push_back("VisionShard tensor entry has invalid offset/bytes");
                            break;
                        }
                        const uint64_t off = static_cast<uint64_t>(off_v->i64);
                        const uint64_t byt = static_cast<uint64_t>(byt_v->i64);
                        if (off > sec1_len || byt > (sec1_len - off)) {
                            report.errors.push_back("VisionShard tensor exceeds Section 1 bounds");
                            break;
                        }
                    }
                }
            }
            if (vision_tensor_count == 0u) {
                report.errors.push_back("VisionShard Section 0 manifest declares 0 tensors");
            }
        }
    } else if (report.profile == 4u) {
        // DrafterShard (`nemochonk_dmtp5_v31`)
        if (sec1_len == 0ull) {
            report.errors.push_back("DrafterShard missing non-empty Section 1");
        }
        if (sec2_len == 0ull) {
            report.errors.push_back("DrafterShard missing non-empty Section 2");
        }

        const TrunkTensorMeta* hdr_m = reader.find_trunk_tensor("dmtp5.header");
        const TrunkTensorMeta* la_m  = reader.find_trunk_tensor("dmtp5.lora_A");
        const TrunkTensorMeta* lb_m  = reader.find_trunk_tensor("dmtp5.lora_B");
        const TrunkTensorMeta* lt_m  = reader.find_trunk_tensor("dmtp5.litetree_proj");
        if (!hdr_m) report.errors.push_back("DrafterShard missing required 'dmtp5.header' in Section 1");
        if (!la_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.lora_A' in Section 1");
        if (!lb_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.lora_B' in Section 1");
        if (!lt_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.litetree_proj' in Section 1");

        DMTP5Header d5{};
        bool have_d5 = false;
        if (hdr_m) {
            if (hdr_m->bytes != sizeof(DMTP5Header)) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.header' must be 64 bytes (got " +
                    std::to_string(hdr_m->bytes) + ")");
            } else {
                std::vector<uint8_t> d5_raw;
                if (!reader.read_trunk_tensor_bytes("dmtp5.header", d5_raw, err)) {
                    report.errors.push_back(err);
                } else {
                    std::memcpy(&d5, d5_raw.data(), sizeof(DMTP5Header));
                    have_d5 = true;
                    if (std::memcmp(d5.magic, kDmtp5Magic, sizeof(kDmtp5Magic)) != 0) {
                        report.errors.push_back("DrafterShard 'dmtp5.header' magic != DMTP5V31");
                    }
                    if (d5.version != 310u) {
                        report.errors.push_back(
                            "DrafterShard 'dmtp5.header' version=" + std::to_string(d5.version) +
                            " (expected 310)");
                    }
                    if (d5.num_continuation_slots == 0u || d5.lora_rank == 0u ||
                        d5.screen_vocab_size == 0u || d5.litetree_proj_dim == 0u) {
                        report.errors.push_back("DrafterShard 'dmtp5.header' has zero dimension field");
                    }
                    if (report.vocab_size == 0u) {
                        report.vocab_size = d5.screen_vocab_size;
                    }
                }
            }
        }

        const Section2BlobMeta* scr_m = reader.find_section2_blob("dmtp5.screen_head.weight");
        if (!scr_m) {
            report.errors.push_back("DrafterShard missing required 'dmtp5.screen_head.weight' in Section 2");
        } else {
            if (scr_m->code_id != CODEC_MXFP4) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.screen_head.weight' must use CODEC_MXFP4 (got " +
                    std::to_string(scr_m->code_id) + ")");
            } else {
                report.codec_histogram["MXFP4"] += 1ull;
            }
            if (scr_m->rows == 0u || scr_m->cols == 0u || (scr_m->cols % kMxfp4BlockWeights) != 0u) {
                report.errors.push_back("DrafterShard 'dmtp5.screen_head.weight' has invalid MXFP4 shape");
            } else if (scr_m->bytes != encoded_matrix_bytes(scr_m->rows, scr_m->cols, CODEC_MXFP4)) {
                report.errors.push_back("DrafterShard 'dmtp5.screen_head.weight' byte length mismatches MXFP4 shape");
            }
            if (have_d5 && scr_m->rows != d5.screen_vocab_size) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.screen_head.weight' rows=" + std::to_string(scr_m->rows) +
                    " mismatches dmtp5.screen_vocab_size=" + std::to_string(d5.screen_vocab_size));
            }
        }
    }

    // 6. Section 5 `"STCHK31\0"` golden self-check when Section 5 is non-empty
    if (opts.verify_section5 && sec5_len > 0ull) {
        report.section5_checked = true;
        if (const TrunkTensorMeta* e8p_meta = reader.find_trunk_tensor("sq.e8p_tables")) {
            if (e8p_meta->bytes == sizeof(uint8_t) * 256u * 8u) {
                std::vector<uint8_t> file_e8p;
                if (reader.read_trunk_tensor_bytes("sq.e8p_tables", file_e8p, err)) {
                    const uint8_t (*canon)[8] = default_e8p_table();
                    if (std::memcmp(file_e8p.data(), canon, 256u * 8u) != 0) {
                        report.warnings.push_back("sq.e8p_tables differs from canonical Gosset 2*E8 codebook");
                    }
                }
            }
        }
        std::string s5_err;
        Section5CheckReport s5rep{};
        const bool s5_ok = reader.verify_section5_selfcheck(s5_err, opts.selfcheck_tol, &s5rep);
        report.section5_format          = s5rep.format;
        report.section5_version         = s5rep.version;
        report.section5_records         = s5rep.records;
        report.section5_vectors_checked = s5rep.records.size();
        if (!s5_ok) {
            report.section5_ok = false;
            report.errors.push_back(s5_err);
        } else {
            report.section5_ok = true;
        }
    } else if ((report.profile == 0u || report.profile == 1u) && sec5_len == 0ull) {
        report.warnings.push_back("Core pack has empty Section 5 STCHK31 self-check");
    }

    // 7. Section summaries + optional full streaming SHA-256 verification
    bool all_sha_ok = true;
    for (size_t pi = 0u; pi < parts.size(); ++pi) {
        const auto& pt = parts[pi];
        for (uint32_t s = 0u; s < 6u; ++s) {
            const StrataSectionEntryV12& sec = pt.hdr.sections[s];
            if (sec.byte_length == 0ull) {
                continue;
            }
            PackSectionSummary sum{};
            sum.section_id  = s;
            sum.part_index  = static_cast<uint32_t>(pi + 1u);
            sum.file_offset = sec.file_offset;
            sum.byte_length = sec.byte_length;
            sum.sha256_hex  = bytes_to_hex(sec.sha256, 32u);

            if (opts.verify_all_sha256) {
                sum.sha256_checked = true;
                std::array<uint8_t, 32> actual{};
                if (!stream_sha256_range(pt.fp.get(), sec.file_offset, sec.byte_length, actual, err)) {
                    sum.sha256_ok = false;
                    all_sha_ok    = false;
                    report.errors.push_back(err);
                } else if (std::memcmp(actual.data(), sec.sha256, 32u) != 0) {
                    sum.sha256_ok = false;
                    all_sha_ok    = false;
                    report.errors.push_back(
                        "SHA-256 mismatch in part " + std::to_string(pi + 1u) +
                        " section " + std::to_string(s) +
                        ": header=" + sum.sha256_hex +
                        ", computed=" + bytes_to_hex(actual.data(), 32u));
                } else {
                    sum.sha256_ok = true;
                }
            }
            report.sections.push_back(std::move(sum));
        }
    }
    report.sha256_verified_all = opts.verify_all_sha256 && all_sha_ok;

    return finish();
}

} // namespace strata::nemochonk
