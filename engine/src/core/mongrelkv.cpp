// src/core/mongrelkv.cpp - Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) adapter for Strata.
//
// Consumes canonical `<mongrelkv.h>` directly (zero duplicated wire codec code).
// Zero ggml dependency; portable C++20.

#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>

#include "strata/core/mongrelkv.hpp"

#include "glimmer_kv_pool.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {

const char* mongrelkv_status_name(MongrelKvStatus st) noexcept {
    switch (st) {
        case MongrelKvStatus::Ok: return "ok";
        case MongrelKvStatus::Disabled: return "disabled";
        case MongrelKvStatus::InvalidRequest: return "invalid_request";
        case MongrelKvStatus::SecurityViolation: return "security_violation";
        case MongrelKvStatus::UnsupportedArchitecture: return "unsupported_architecture";
        case MongrelKvStatus::CapacityExceeded: return "capacity_exceeded";
        case MongrelKvStatus::IoError: return "io_error";
    }
    return "unknown";
}

namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kQwen4IdxRingLen = 64u;
constexpr uint32_t kQwen4IdxBlock = 4u;

struct MkBufGuard {
    uint8_t* ptr = nullptr;
    ~MkBufGuard() { mk_free(ptr); }
    MkBufGuard() = default;
    MkBufGuard(const MkBufGuard&) = delete;
    MkBufGuard& operator=(const MkBufGuard&) = delete;
};

struct MkMkkvGuard {
    mk_mkkv_page_t page{};
    ~MkMkkvGuard() { mk_mkkv_page_free(&page); }
    MkMkkvGuard() = default;
    MkMkkvGuard(const MkMkkvGuard&) = delete;
    MkMkkvGuard& operator=(const MkMkkvGuard&) = delete;
};

struct MkMhspGuard {
    mk_mhsp_page_t page{};
    ~MkMhspGuard() { mk_mhsp_page_free(&page); }
    MkMhspGuard() = default;
    MkMhspGuard(const MkMhspGuard&) = delete;
    MkMhspGuard& operator=(const MkMhspGuard&) = delete;
};

struct MkChspGuard {
    mk_chsp_page_t page{};
    ~MkChspGuard() { mk_chsp_page_free(&page); }
    MkChspGuard() = default;
    MkChspGuard(const MkChspGuard&) = delete;
    MkChspGuard& operator=(const MkChspGuard&) = delete;
};

MongrelKvStatus map_mk_status(mk_status_t st) noexcept {
    switch (st) {
        case MK_OK: return MongrelKvStatus::Ok;
        case MK_ERR_CRC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
        case MK_ERR_HMAC_MISMATCH:
        case MK_ERR_SECURITY:
            return MongrelKvStatus::SecurityViolation;
        case MK_ERR_UNSUPPORTED:
            return MongrelKvStatus::UnsupportedArchitecture;
        case MK_ERR_UNSUPPORTED_VERSION:
            return MongrelKvStatus::InvalidRequest;
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_BUFFER_TOO_SMALL:
        case MK_ERR_ALLOC:
            return MongrelKvStatus::CapacityExceeded;
        case MK_ERR_IO:
            return MongrelKvStatus::IoError;
        default:
            return MongrelKvStatus::InvalidRequest;
    }
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string trim_lower_ascii(const std::string& s) {
    size_t lo = 0;
    size_t hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    return to_lower_ascii(s.substr(lo, hi - lo));
}

bool has_embedded_nul(const std::string& s) noexcept {
    return s.find('\0') != std::string::npos;
}

bool validate_safe_relative_page_path(const std::string& p, std::string& err) {
    if (p.empty()) {
        err = "mongrel_kv_page_path must be non-empty";
        return false;
    }
    if (p[0] == '/' || p[0] == '~' || p.back() == '/') {
        err = "mongrel_kv_page_path must be a clean relative path without leading '/', '~', or trailing '/'";
        return false;
    }
    for (char c : p) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20u || uc == 0x7Fu || std::isspace(uc) || c == '\\') {
            err = "mongrel_kv_page_path contains forbidden whitespace, control character, or backslash";
            return false;
        }
    }
    return true;
}

bool decode_optional_fp_hex(const std::string& hex, uint8_t out[MK_SHA256_BYTES], bool& present, std::string& err) {
    present = false;
    if (hex.empty()) return true;
    const std::string norm = to_lower_ascii(hex);
    if (norm.size() != 64 || mk_hex_decode_32(norm.c_str(), out) != MK_OK) {
        err = "invalid 64-hex SHA-256 fingerprint";
        return false;
    }
    present = true;
    return true;
}

std::string strip_ext(const std::string& p) {
    const size_t slash = p.find_last_of('/');
    const size_t dot = p.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return p;
    return p.substr(0, dot);
}

bool is_valid_id(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
        if (!ok) return false;
    }
    return true;
}

// ---- Strict minimal JSON parser for MongrelKV sidecar manifests ----
// Rejects duplicate JSON object keys (including \u-escaped equivalents), lone surrogates,
// unescaped control characters, trailing garbage, and non-finite numbers.

struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool bval = false;
    bool is_int = false;
    int64_t ival = 0;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonVal> obj_vals;

    const JsonVal* get(const char* key) const {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static bool parse_hex4(const char*& q, const char* e, uint32_t& out) {
        if (e - q < 4) return false;
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *q++;
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            cp = (cp << 4) | d;
        }
        out = cp;
        return true;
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

    bool parse_str(std::string& out) {
        ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (static_cast<unsigned char>(*p) < 0x20u) return false;
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p++) {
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
                        if (cp >= 0xDC00u && cp <= 0xDFFFu) return false; // lone low surrogate
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end - p < 6 || p[0] != '\\' || p[1] != 'u') return false;
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(p, end, lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        if (++depth > 32) return false;
        ws();
        if (p >= end) { --depth; return false; }
        bool ok = false;
        if (*p == '{') {
            ++p;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Object;
            ws();
            if (p < end && *p == '}') { ++p; ok = true; }
            else {
                for (;;) {
                    std::string key;
                    if (!parse_str(key)) break;
                    // Reject duplicate JSON object keys (including \u-escaped equivalents).
                    bool dup = false;
                    for (const auto& existing : out.obj_keys) {
                        if (existing == key) { dup = true; break; }
                    }
                    if (dup) break;
                    ws();
                    if (p >= end || *p != ':') break;
                    ++p;
                    JsonVal val;
                    if (!parse_val(val)) break;
                    out.obj_keys.push_back(std::move(key));
                    out.obj_vals.push_back(std::move(val));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; ok = true; }
                    break;
                }
            }
        } else if (*p == '[') {
            ++p;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Array;
            ws();
            if (p < end && *p == ']') { ++p; ok = true; }
            else {
                for (;;) {
                    JsonVal elem;
                    if (!parse_val(elem)) break;
                    out.arr.push_back(std::move(elem));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; ok = true; }
                    break;
                }
            }
        } else if (*p == '"') {
            out = JsonVal{};
            out.kind = JsonVal::Kind::String;
            ok = parse_str(out.sval);
        } else if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bval = true;
            ok = true;
        } else if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bval = false;
            ok = true;
        } else if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Null;
            ok = true;
        } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
            const char* start = p;
            bool has_frac_or_exp = false;
            if (*p == '-') ++p;
            if (p < end && *p == '0') ++p;
            else if (p < end && *p >= '1' && *p <= '9') {
                while (p < end && *p >= '0' && *p <= '9') ++p;
            } else { --depth; return false; }
            if (p < end && *p == '.') {
                has_frac_or_exp = true;
                ++p;
                if (p >= end || *p < '0' || *p > '9') { --depth; return false; }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                has_frac_or_exp = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                if (p >= end || *p < '0' || *p > '9') { --depth; return false; }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num_s(start, static_cast<size_t>(p - start));
            char* ep = nullptr;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Number;
            out.nval = std::strtod(num_s.c_str(), &ep);
            ok = (ep == num_s.c_str() + num_s.size()) && std::isfinite(out.nval);
            if (ok && !has_frac_or_exp) {
                errno = 0;
                char* iep = nullptr;
                const long long iv = std::strtoll(num_s.c_str(), &iep, 10);
                if (errno == 0 && iep == num_s.c_str() + num_s.size()) {
                    out.is_int = true;
                    out.ival = static_cast<int64_t>(iv);
                }
            }
        }
        --depth;
        return ok;
    }
};

bool parse_json_object(const uint8_t* data, size_t len, JsonVal& out) {
    JsonParser jp{reinterpret_cast<const char*>(data), reinterpret_cast<const char*>(data) + len, 0};
    if (!jp.parse_val(out)) return false;
    jp.ws();
    return jp.p == jp.end && out.kind == JsonVal::Kind::Object;
}

bool check_hex64_str(const std::string& raw, std::string& norm_out) {
    if (raw.size() != 64) return false;
    uint8_t tmp[32];
    const std::string lo = to_lower_ascii(raw);
    if (mk_hex_decode_32(lo.c_str(), tmp) != MK_OK) return false;
    norm_out = lo;
    return true;
}

bool key_in_allowlist(const std::string& key, const char* const* list, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (key == list[i]) return true;
    }
    return false;
}

bool parse_base_fp_obj(const JsonVal& obj, bool require_schema,
                       std::string& vo_basis, bool& has_folded, bool& folded, std::string& err) {
    if (obj.kind != JsonVal::Kind::Object) {
        err = "base_fingerprint must be a JSON object";
        return false;
    }
    static constexpr const char* kBaseFpKeys[] = {
        "schema",
        "base_model_name_or_path",
        "vo_basis_sha256",
        "is_oscar_rv_folded",
        "rotation_kind",
        "rotation_layers",
        "rotation_sha256",
    };
    for (const auto& k : obj.obj_keys) {
        if (!key_in_allowlist(k, kBaseFpKeys, std::size(kBaseFpKeys))) {
            err = "base_fingerprint contains unknown field '" + k + "'";
            return false;
        }
    }
    const JsonVal* sch = obj.get("schema");
    if (!sch || sch->kind == JsonVal::Kind::Null) {
        if (require_schema) {
            err = "base_fingerprint missing required schema field";
            return false;
        }
    } else if (sch->kind != JsonVal::Kind::String ||
               (sch->sval != "mindfall.base_vo_fingerprint.v1" && sch->sval != "mindfall.base_vo_fingerprint.v2")) {
        err = "unsupported base_fingerprint schema";
        return false;
    }
    vo_basis.clear();
    if (const JsonVal* vo = obj.get("vo_basis_sha256"); vo && vo->kind != JsonVal::Kind::Null) {
        if (vo->kind != JsonVal::Kind::String || !check_hex64_str(vo->sval, vo_basis)) {
            err = "base_fingerprint.vo_basis_sha256 invalid 64-hex SHA-256";
            return false;
        }
    }
    has_folded = false;
    folded = false;
    if (const JsonVal* f = obj.get("is_oscar_rv_folded"); f && f->kind != JsonVal::Kind::Null) {
        if (f->kind != JsonVal::Kind::Bool) {
            err = "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean";
            return false;
        }
        has_folded = true;
        folded = f->bval;
    }
    if (const JsonVal* rs = obj.get("rotation_sha256"); rs && rs->kind != JsonVal::Kind::Null) {
        std::string tmp_rot;
        if (rs->kind != JsonVal::Kind::String || !check_hex64_str(rs->sval, tmp_rot)) {
            err = "base_fingerprint.rotation_sha256 invalid 64-hex SHA-256";
            return false;
        }
    }
    if (const JsonVal* rl = obj.get("rotation_layers"); rl && rl->kind != JsonVal::Kind::Null) {
        if (rl->kind != JsonVal::Kind::Array) {
            err = "base_fingerprint.rotation_layers must be an array of integers";
            return false;
        }
        for (const auto& elem : rl->arr) {
            if (elem.kind != JsonVal::Kind::Number || !elem.is_int) {
                err = "base_fingerprint.rotation_layers elements must be integers";
                return false;
            }
        }
    }
    return true;
}

bool validate_closed_manifest_schema(const JsonVal& mobj, std::string& err) {
    if (mobj.kind != JsonVal::Kind::Object) {
        err = "manifest must be a JSON object";
        return false;
    }
    static constexpr const char* kManifestAllowedKeys[] = {
        "memory_id",
        "revision_id",
        "parent_id",
        "lineage_id",
        "principal_scope",
        "policy_generation",
        "transaction_generation",
        "valid_from_ts",
        "valid_to_ts",
        "content_hash",
        "source_byte_ranges",
        "tokenizer_fingerprint",
        "token_ids",
        "byte_token_map",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "adapter_fingerprint",
        "layer_set",
        "shape",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
        "manifest_hmac_hex",
        "manifest_schema",
        "ordered_revisions",
        "prefix_token_sha256",
        "n_pos",
        "tmax",
        "enable_thinking",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "chunk_spans",
        "rank0_chunk_id",
        "chunk_layout_unknown",
        "constituent_memory_ids",
        "captured_token_origin",
        "base_fingerprint",
    };
    static constexpr const char* kOrderedRevisionKeys[] = {
        "memory_id",
        "revision_id",
        "lineage_id",
        "content_hash",
        "valid_from_ts",
        "valid_to_ts",
        "repo_id",
    };
    static constexpr const char* kChunkSpanKeys[] = {"id", "start", "end"};

    for (const auto& k : mobj.obj_keys) {
        if (!key_in_allowlist(k, kManifestAllowedKeys, std::size(kManifestAllowedKeys))) {
            err = "manifest contains unknown / unsigned top-level field '" + k + "'";
            return false;
        }
    }
    if (const JsonVal* revs = mobj.get("ordered_revisions"); revs && revs->kind != JsonVal::Kind::Null) {
        if (revs->kind != JsonVal::Kind::Array) {
            err = "manifest.ordered_revisions must be a JSON array";
            return false;
        }
        for (const auto& item : revs->arr) {
            if (item.kind != JsonVal::Kind::Object) {
                err = "manifest.ordered_revisions entries must be JSON objects";
                return false;
            }
            for (const auto& rk : item.obj_keys) {
                if (!key_in_allowlist(rk, kOrderedRevisionKeys, std::size(kOrderedRevisionKeys))) {
                    err = "manifest.ordered_revisions entry contains unknown key '" + rk + "'";
                    return false;
                }
            }
        }
    }
    if (const JsonVal* spans = mobj.get("chunk_spans"); spans && spans->kind != JsonVal::Kind::Null) {
        if (spans->kind != JsonVal::Kind::Array) {
            err = "manifest.chunk_spans must be a JSON array";
            return false;
        }
        for (const auto& item : spans->arr) {
            if (item.kind != JsonVal::Kind::Object) {
                err = "manifest.chunk_spans entries must be JSON objects";
                return false;
            }
            for (const auto& sk : item.obj_keys) {
                if (!key_in_allowlist(sk, kChunkSpanKeys, std::size(kChunkSpanKeys))) {
                    err = "manifest.chunk_spans entry contains unknown key '" + sk + "'";
                    return false;
                }
            }
        }
    }
    return true;
}

MongrelKvFormat detect_format_magic(const uint8_t* data, size_t len) noexcept {
    if (len < 4) return MongrelKvFormat::Unknown;
    if (std::memcmp(data, "MKKV", 4) == 0) return MongrelKvFormat::Mkkv;
    if (std::memcmp(data, "MHSP", 4) == 0) return MongrelKvFormat::Mhsp;
    if (std::memcmp(data, "CHSP", 4) == 0) return MongrelKvFormat::Chsp;
    return MongrelKvFormat::Unknown;
}

uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>((sign << 15) | (frac ? 0x7E00u : 0x7C00u));
    }
    const int unb = static_cast<int>(exp) - 127 + 15;
    if (unb >= 0x1F) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    if (unb <= 0) {
        if (unb < -10) return static_cast<uint16_t>(sign << 15);
        const uint32_t mant = frac | 0x800000u;
        const int shift = 14 - unb;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t out = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half || (rem == half && (out & 1u))) ++out;
        return static_cast<uint16_t>((sign << 15) | (out & 0xFFFFu));
    }
    uint32_t h_exp = static_cast<uint32_t>(unb);
    uint32_t h_frac = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u))) {
        ++h_frac;
        if (h_frac == 0x0400u) {
            h_frac = 0;
            ++h_exp;
            if (h_exp >= 0x1Fu) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
        }
    }
    return static_cast<uint16_t>((sign << 15) | (h_exp << 10) | h_frac);
}

float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) { f <<= 1; --e; }
            f &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool write_conv_buf(ConversationBuffer& dst, const void* src, size_t nbytes) {
    dst.resize(0);
    if (nbytes == 0) return true;
    dst.resize(nbytes, 0);
    const auto* src_u8 = static_cast<const uint8_t*>(src);
    return dst.visit(0, nbytes, [&](uint8_t* p, size_t n, size_t at) {
        std::memcpy(p, src_u8 + at, n);
        return true;
    });
}

bool read_conv_buf(const ConversationBuffer& src, std::vector<uint8_t>& dst) {
    const size_t n = src.size();
    dst.assign(n, 0);
    return n == 0 || src.read(dst.data(), 0, n);
}

uint32_t phys_gdn_head(bool tiled, uint32_t hk, uint32_t vpk, uint32_t qh, uint32_t v) noexcept {
    return tiled ? (v * hk + qh) : (qh * vpk + v);
}

}  // namespace

// ---- Base64 + Salt helpers ----

bool mongrelkv_base64_decode(const std::string& b64, size_t max_bytes,
                             std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (b64.empty() || (b64.size() % 4) != 0) {
        err = "base64 length must be a non-zero multiple of 4";
        return false;
    }
    size_t pad = 0;
    if (b64[b64.size() - 1] == '=') ++pad;
    if (b64[b64.size() - 2] == '=') ++pad;
    const size_t decoded_len = (b64.size() / 4) * 3 - pad;
    if (decoded_len == 0 || decoded_len > max_bytes) {
        err = "base64 payload empty or exceeds byte ceiling";
        return false;
    }
    auto dec = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.reserve(decoded_len);
    for (size_t i = 0; i < b64.size(); i += 4) {
        const bool last = (i + 4 == b64.size());
        const int a = dec(static_cast<unsigned char>(b64[i]));
        const int b = dec(static_cast<unsigned char>(b64[i + 1]));
        const bool p2 = last && b64[i + 2] == '=';
        const bool p3 = last && b64[i + 3] == '=';
        if (a < 0 || b < 0 || (p2 && !p3)) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        const int c = p2 ? 0 : dec(static_cast<unsigned char>(b64[i + 2]));
        const int d = p3 ? 0 : dec(static_cast<unsigned char>(b64[i + 3]));
        if (c < 0 || d < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        if ((p2 && (b & 0x0F) != 0) || (p3 && !p2 && (c & 0x03) != 0)) {
            out.clear();
            err = "non-canonical base64 trailing bits";
            return false;
        }
        out.push_back(static_cast<uint8_t>((a << 2) | (b >> 4)));
        if (!p2) out.push_back(static_cast<uint8_t>(((b & 0x0F) << 4) | (c >> 2)));
        if (!p3) out.push_back(static_cast<uint8_t>(((c & 0x03) << 6) | d));
    }
    return true;
}

std::string mongrelkv_compute_cache_salt(const std::string& tenant_id,
                                         int64_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& vo_basis_sha256,
                                         const std::vector<std::string>& page_sha256_list) {
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll) return {};
    if (has_embedded_nul(tenant_id) || has_embedded_nul(system_prompt_sha256) || has_embedded_nul(vo_basis_sha256)) {
        return {};
    }
    for (const auto& h : page_sha256_list) {
        if (has_embedded_nul(h)) return {};
    }

    // Normative spec/SECURITY.md section 5 cross-language binary transcript:
    //   mongrelkv:<hex(SHA256(
    //       "mongrelkv:salt_v1:" || tenant_id || "\0"
    //       || le32(pos_offset) || "\0"
    //       || norm_lower(system_prompt_sha256) || "\0"
    //       || norm_lower(base_fingerprint)
    //       || ("\0" || norm_lower(page_sha256))*
    //   ))>
    // Preserves page_sha256_list order (never sorted).
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    static const char kDomain[] = "mongrelkv:salt_v1:";
    static const uint8_t kNul = 0u;
    mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(kDomain), sizeof(kDomain) - 1u);
    if (!tenant_id.empty()) {
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(tenant_id.data()), tenant_id.size());
    }
    mk_sha256_update(&ctx, &kNul, 1u);
    const uint32_t upos = static_cast<uint32_t>(pos_offset);
    const uint8_t pos_le[4] = {
        static_cast<uint8_t>(upos & 0xFFu),
        static_cast<uint8_t>((upos >> 8) & 0xFFu),
        static_cast<uint8_t>((upos >> 16) & 0xFFu),
        static_cast<uint8_t>((upos >> 24) & 0xFFu),
    };
    mk_sha256_update(&ctx, pos_le, 4u);
    mk_sha256_update(&ctx, &kNul, 1u);
    const std::string norm_sys = trim_lower_ascii(system_prompt_sha256);
    if (!norm_sys.empty()) {
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(norm_sys.data()), norm_sys.size());
    }
    mk_sha256_update(&ctx, &kNul, 1u);
    const std::string norm_bfp = trim_lower_ascii(vo_basis_sha256);
    if (!norm_bfp.empty()) {
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(norm_bfp.data()), norm_bfp.size());
    }
    for (const auto& raw_h : page_sha256_list) {
        const std::string norm_h = trim_lower_ascii(raw_h);
        mk_sha256_update(&ctx, &kNul, 1u);
        if (!norm_h.empty()) {
            mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(norm_h.data()), norm_h.size());
        }
    }
    uint8_t digest[MK_SHA256_BYTES];
    mk_sha256_final(&ctx, digest);
    char hex[65];
    mk_hex_encode(digest, MK_SHA256_BYTES, hex);
    return std::string("mongrelkv:") + hex;
}

MongrelKvStatus mongrelkv_apply_model_dir_base_fingerprint(const std::string& model_dir,
                                                           MongrelKvPolicy& policy,
                                                           std::string& err) {
    err.clear();
    if (model_dir.empty()) return MongrelKvStatus::Ok;
#if defined(__unix__) || defined(__APPLE__)
    const std::string full = model_dir + "/mindfall_base_fingerprint.json";
    struct stat st{};
    if (::lstat(full.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return MongrelKvStatus::Ok;
        err = "cannot stat serving model mindfall_base_fingerprint.json";
        return MongrelKvStatus::SecurityViolation;
    }
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        err = "serving model mindfall_base_fingerprint.json must be a regular non-symlink file";
        return MongrelKvStatus::SecurityViolation;
    }
#endif
    MkBufGuard buf;
    size_t len = 0;
    const mk_status_t rst = mk_read_file_confined(
        model_dir.c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &buf.ptr, &len);
    if (rst == MK_ERR_IO) return MongrelKvStatus::Ok;
    if (rst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json rejected: ") + mk_status_str(rst);
        return MongrelKvStatus::SecurityViolation;
    }
    JsonVal obj;
    if (!parse_json_object(buf.ptr, len, obj)) {
        err = "serving model mindfall_base_fingerprint.json is malformed or has duplicate JSON keys";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string vo_basis;
    bool has_folded = false;
    bool folded = false;
    if (!parse_base_fp_obj(obj, /*require_schema=*/true, vo_basis, has_folded, folded, err)) {
        err = "serving model mindfall_base_fingerprint.json invalid: " + err;
        return MongrelKvStatus::SecurityViolation;
    }
    if (vo_basis.empty()) {
        err = "serving model mindfall_base_fingerprint.json missing required vo_basis_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string configured;
        if (!check_hex64_str(policy.expected_base_fingerprint, configured) ||
            !mk_ct_eq(configured.c_str(), vo_basis.c_str(), 64)) {
            err = "configured expected_base_fingerprint conflicts with serving model mindfall_base_fingerprint.json";
            return MongrelKvStatus::SecurityViolation;
        }
    } else {
        policy.expected_base_fingerprint = vo_basis;
    }
    policy.require_base_fingerprint = true;
    if (has_folded) {
        if (policy.check_is_oscar_rv_folded && policy.expected_is_oscar_rv_folded != folded) {
            err = "configured expected_is_oscar_rv_folded conflicts with serving model mindfall_base_fingerprint.json";
            return MongrelKvStatus::SecurityViolation;
        }
        policy.check_is_oscar_rv_folded = true;
        policy.expected_is_oscar_rv_folded = folded;
    }
    return MongrelKvStatus::Ok;
}

MongrelKvStatus mongrelkv_read_hmac_key_file(const std::string& path,
                                             std::string& out_key,
                                             std::string& err) {
    out_key.clear();
    err.clear();
    if (path.empty() || has_embedded_nul(path)) {
        err = "--mongrel-kv-hmac-key-file path must be non-empty";
        return MongrelKvStatus::SecurityViolation;
    }
    constexpr size_t kMaxHmacKeyBytes = 4096u;
#if defined(__unix__) || defined(__APPLE__)
    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err = "cannot safely open --mongrel-kv-hmac-key-file '" + path + "' (" + std::strerror(errno) + ")";
        return MongrelKvStatus::SecurityViolation;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = "cannot fstat --mongrel-kv-hmac-key-file '" + path + "' (" + std::strerror(e) + ")";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must be a regular file";
        return MongrelKvStatus::SecurityViolation;
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must have owner-only permissions (0600)";
        return MongrelKvStatus::SecurityViolation;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxHmacKeyBytes) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file is empty or exceeds 4096 bytes";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string raw;
    raw.reserve(static_cast<size_t>(st.st_size));
    char buf[1024];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = std::string("read failed on --mongrel-kv-hmac-key-file (") + std::strerror(e) + ")";
            return MongrelKvStatus::IoError;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > kMaxHmacKeyBytes) {
            ::close(fd);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return MongrelKvStatus::SecurityViolation;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
#else
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot open --mongrel-kv-hmac-key-file '" + path + "'";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string raw;
    char buf[1024];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        if (raw.size() + n > kMaxHmacKeyBytes) {
            std::fclose(fp);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return MongrelKvStatus::SecurityViolation;
        }
        raw.append(buf, n);
    }
    std::fclose(fp);
#endif
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
    if (raw.empty()) {
        err = "--mongrel-kv-hmac-key-file is empty";
        return MongrelKvStatus::SecurityViolation;
    }
    out_key = std::move(raw);
    return MongrelKvStatus::Ok;
}

uint64_t mongrelkv_isolation_tag(const std::string& isolation_salt) noexcept {
    if (isolation_salt.empty()) return 0;
    uint8_t digest[MK_SHA256_BYTES];
    mk_sha256(reinterpret_cast<const uint8_t*>(isolation_salt.data()), isolation_salt.size(), digest);
    uint64_t tag = 0;
    for (int i = 0; i < 8; ++i) tag |= static_cast<uint64_t>(digest[i]) << (8 * i);
    return tag == 0 ? 1ull : tag;
}

std::string mongrelkv_escape_standard_salt(const std::string& caller_salt) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return "standard:" + caller_salt;
    }
    return caller_salt;
}

// ---- Strict load + confinement + manifest/HMAC/.raw/provenance verification ----

MongrelKvStatus mongrelkv_load_and_verify(const MongrelKvPolicy& policy,
                                          const MongrelKvLoadRequest& req,
                                          MongrelKvLoadedPage& out,
                                          std::string& err) {
    out = MongrelKvLoadedPage{};
    err.clear();

    if (!policy.enabled()) {
        err = "MongrelKV is disabled; start Strata with --enable-mongrel-kv-dir";
        return MongrelKvStatus::Disabled;
    }
    if (!is_valid_id(req.tenant_id)) {
        err = "invalid mongrel_kv_tenant identifier";
        return MongrelKvStatus::InvalidRequest;
    }
    if (req.pos_offset < 0 || req.pos_offset > 0xFFFFFFFFll) {
        err = "mongrel_kv_pos_offset must be in [0, 2^32 - 1]";
        return MongrelKvStatus::InvalidRequest;
    }

    const size_t max_page = std::min<size_t>(policy.max_page_bytes, MK_MAX_PAGE_BYTES);
    const size_t max_inline = std::min<size_t>(policy.max_inline_bytes, max_page);
    const bool manifest_req = policy.manifest_required();

    std::vector<uint8_t> page_bytes;
    std::string matched_dir;
    std::vector<uint8_t> manifest_bytes;
    bool has_manifest = false;
    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_raw_sidecar = false;

    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled (pass --mongrel-kv-allow-inline)";
            return MongrelKvStatus::SecurityViolation;
        }
        if (manifest_req) {
            err = "inline MongrelKV payloads lack verified sidecar manifest provenance required by policy";
            return MongrelKvStatus::SecurityViolation;
        }
        if (req.inline_bytes.empty() || req.inline_bytes.size() > max_inline) {
            err = "inline MongrelKV payload empty or exceeds max_inline_bytes";
            return MongrelKvStatus::CapacityExceeded;
        }
        page_bytes = req.inline_bytes;
    } else {
        if (policy.allowed_dirs.empty()) {
            err = "MongrelKV disk loading is disabled (no --enable-mongrel-kv-dir allowlist configured)";
            return MongrelKvStatus::SecurityViolation;
        }
        if (!validate_safe_relative_page_path(req.page_path, err)) {
            return MongrelKvStatus::SecurityViolation;
        }
        mk_status_t last_st = MK_ERR_IO;
        bool loaded = false;
        for (const std::string& dir : policy.allowed_dirs) {
            MkBufGuard buf;
            size_t len = 0;
            const mk_status_t st = mk_read_file_confined(dir.c_str(), req.page_path.c_str(), max_page, &buf.ptr, &len);
            if (st == MK_OK) {
                page_bytes.assign(buf.ptr, buf.ptr + len);
                matched_dir = dir;
                loaded = true;
                break;
            }
            last_st = st;
            if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_INVALID_ARG) {
                err = std::string("MongrelKV path rejected: ") + mk_status_str(st);
                return map_mk_status(st);
            }
        }
        if (!loaded) {
            err = std::string("MongrelKV page could not be read from allowed directories: ") + mk_status_str(last_st);
            return map_mk_status(last_st);
        }

        // Probe optional/mandatory sidecar manifest confined to the SAME allowed directory.
        const std::string m_cands[2] = {strip_ext(req.page_path) + ".manifest.json", req.page_path + ".manifest.json"};
        for (const auto& mc : m_cands) {
            MkBufGuard mbuf;
            size_t mlen = 0;
            const mk_status_t mst = mk_read_file_confined(matched_dir.c_str(), mc.c_str(), kMaxManifestBytes, &mbuf.ptr, &mlen);
            if (mst == MK_OK) {
                manifest_bytes.assign(mbuf.ptr, mbuf.ptr + mlen);
                has_manifest = true;
                break;
            }
            if (mst == MK_ERR_SECURITY || mst == MK_ERR_SIZE_LIMIT) {
                err = std::string("sidecar manifest rejected by confinement: ") + mk_status_str(mst);
                return MongrelKvStatus::SecurityViolation;
            }
        }
    }

    if (manifest_req && !has_manifest) {
        err = "sidecar manifest provenance required by security policy (manifest-less page rejected fail closed)";
        return MongrelKvStatus::SecurityViolation;
    }

    const uint32_t actual_crc = mk_crc32(page_bytes.data(), page_bytes.size());
    uint8_t actual_sha[MK_SHA256_BYTES];
    mk_sha256(page_bytes.data(), page_bytes.size(), actual_sha);
    char actual_sha_hex[65];
    mk_hex_encode(actual_sha, MK_SHA256_BYTES, actual_sha_hex);

    if (req.check_crc32 && actual_crc != req.expected_crc32) {
        err = "MongrelKV CRC32 mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!req.expected_sha256.empty()) {
        std::string want_sha;
        if (!check_hex64_str(req.expected_sha256, want_sha)) {
            err = "invalid expected_sha256 format";
            return MongrelKvStatus::InvalidRequest;
        }
        if (!mk_ct_eq(actual_sha_hex, want_sha.c_str(), 64)) {
            err = "MongrelKV SHA-256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    std::string observed_sp;
    std::string observed_vo;
    bool has_obs_folded = false;
    bool obs_folded = false;
    bool has_obs_origin = false;
    uint32_t obs_origin = 0;
    std::string manifest_model_fp;
    JsonVal mobj;
    const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();

    if (has_manifest) {
        if (!parse_json_object(manifest_bytes.data(), manifest_bytes.size(), mobj)) {
            err = "malformed sidecar manifest JSON or duplicate JSON keys";
            return MongrelKvStatus::SecurityViolation;
        }
        // Closed schema per spec/SECURITY.md section 1.2 (rejects unknown / unsigned top-level aliases).
        if (!validate_closed_manifest_schema(mobj, err)) {
            return MongrelKvStatus::SecurityViolation;
        }
        // enable_thinking MUST be absent, null, or strict false.
        if (const JsonVal* et = mobj.get("enable_thinking")) {
            if (et->kind != JsonVal::Kind::Null && !(et->kind == JsonVal::Kind::Bool && !et->bval)) {
                err = "manifest enable_thinking must be absent, null, or false";
                return MongrelKvStatus::SecurityViolation;
            }
        }
        // captured_token_origin MUST be absent, null, or exact uint32 integer.
        if (const JsonVal* cto = mobj.get("captured_token_origin"); cto && cto->kind != JsonVal::Kind::Null) {
            if (cto->kind != JsonVal::Kind::Number || !cto->is_int ||
                cto->ival < 0 || cto->ival > 0xFFFFFFFFll) {
                err = "manifest captured_token_origin must be an integer in [0, 2^32 - 1]";
                return MongrelKvStatus::SecurityViolation;
            }
            has_obs_origin = true;
            obs_origin = static_cast<uint32_t>(cto->ival);
        }
        // RFC 2104 HMAC-SHA256 verification via canonical mongrelkv.h verifier.
        if (hmac_active) {
            if (policy.hmac_key.empty()) {
                err = "empty HMAC key rejected fail closed";
                return MongrelKvStatus::SecurityViolation;
            }
            const mk_status_t hst = mk_verify_manifest_json_hmac(
                manifest_bytes.data(), manifest_bytes.size(),
                reinterpret_cast<const uint8_t*>(policy.hmac_key.data()), policy.hmac_key.size());
            if (hst != MK_OK) {
                err = std::string("manifest HMAC-SHA256 verification failed: ") + mk_status_str(hst);
                return MongrelKvStatus::SecurityViolation;
            }
        }
        if (const JsonVal* sp = mobj.get("system_prompt_sha256"); sp && sp->kind != JsonVal::Kind::Null) {
            if (sp->kind != JsonVal::Kind::String || !check_hex64_str(sp->sval, observed_sp)) {
                err = "invalid manifest.system_prompt_sha256";
                return MongrelKvStatus::SecurityViolation;
            }
        }
        // Page base_fingerprint MUST come exclusively from the authenticated nested manifest object
        // (never from unsigned top-level aliases or unsigned files in untrusted page directories).
        if (const JsonVal* bf = mobj.get("base_fingerprint"); bf && bf->kind != JsonVal::Kind::Null) {
            if (!parse_base_fp_obj(*bf, /*require_schema=*/false, observed_vo, has_obs_folded, obs_folded, err)) {
                return MongrelKvStatus::SecurityViolation;
            }
        }
        if (const JsonVal* mf = mobj.get("model_fingerprint"); mf && mf->kind != JsonVal::Kind::Null) {
            if (mf->kind != JsonVal::Kind::String) {
                err = "invalid manifest.model_fingerprint";
                return MongrelKvStatus::SecurityViolation;
            }
            manifest_model_fp = mf->sval;
        }

        // Verify .raw sidecar content_hash and combined checksum SHA256(raw || 0x01 || page).
        // Per spec/SECURITY.md section 1.2 (Mandatory Page-Digest Binding), whenever HMAC is active
        // BOTH content_hash and checksum MUST be present, non-empty valid 64-hex digests verified against .raw!
        const JsonVal* ch = mobj.get("content_hash");
        const JsonVal* chk = mobj.get("checksum");
        if (ch && ch->kind != JsonVal::Kind::Null && ch->kind != JsonVal::Kind::String) {
            err = "manifest.content_hash must be a string";
            return MongrelKvStatus::SecurityViolation;
        }
        if (chk && chk->kind != JsonVal::Kind::Null && chk->kind != JsonVal::Kind::String) {
            err = "manifest.checksum must be a string";
            return MongrelKvStatus::SecurityViolation;
        }
        const bool has_ch = (ch && ch->kind == JsonVal::Kind::String && !trim_lower_ascii(ch->sval).empty());
        const bool has_chk = (chk && chk->kind == JsonVal::Kind::String && !trim_lower_ascii(chk->sval).empty());
        if (hmac_active && (!has_ch || !has_chk)) {
            err = "authenticated HMAC manifest must carry non-empty content_hash and checksum bound to .raw and page";
            return MongrelKvStatus::SecurityViolation;
        }
        if (has_ch || has_chk) {
            const std::string raw_path = strip_ext(req.page_path) + ".raw";
            MkBufGuard rbuf;
            size_t rlen = 0;
            const mk_status_t rst = mk_read_file_confined(matched_dir.c_str(), raw_path.c_str(), max_page, &rbuf.ptr, &rlen);
            if (rst != MK_OK) {
                err = std::string("manifest declares content_hash/checksum but .raw sidecar could not be read: ") +
                      mk_status_str(rst);
                return MongrelKvStatus::SecurityViolation;
            }
            raw_sidecar_bytes.assign(rbuf.ptr, rbuf.ptr + rlen);
            has_raw_sidecar = true;
            if (has_ch) {
                std::string want_raw;
                if (!check_hex64_str(ch->sval, want_raw)) {
                    err = "invalid manifest.content_hash";
                    return MongrelKvStatus::SecurityViolation;
                }
                uint8_t got_raw[MK_SHA256_BYTES];
                mk_sha256(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(), got_raw);
                char got_raw_hex[65];
                mk_hex_encode(got_raw, MK_SHA256_BYTES, got_raw_hex);
                if (!mk_ct_eq(got_raw_hex, want_raw.c_str(), 64)) {
                    err = "manifest content_hash does not match .raw sidecar";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (has_chk) {
                std::string want_chk;
                if (!check_hex64_str(chk->sval, want_chk)) {
                    err = "invalid manifest.checksum";
                    return MongrelKvStatus::SecurityViolation;
                }
                uint8_t got_chk[MK_SHA256_BYTES];
                mk_combined_page_checksum(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(),
                                          page_bytes.data(), page_bytes.size(), got_chk);
                char got_chk_hex[65];
                mk_hex_encode(got_chk, MK_SHA256_BYTES, got_chk_hex);
                if (!mk_ct_eq(got_chk_hex, want_chk.c_str(), 64)) {
                    err = "manifest combined checksum SHA256(raw || 0x01 || page) mismatch";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
        }
    }
    (void) has_raw_sidecar;

    // Enforce policy provenance requirements fail-closed.
    if (policy.require_system_prompt_sha256 && observed_sp.empty()) {
        err = "manifest missing required system_prompt_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_system_prompt_sha256.empty()) {
        std::string want_sp;
        if (!check_hex64_str(policy.expected_system_prompt_sha256, want_sp)) {
            err = "policy expected_system_prompt_sha256 is not valid 64-hex";
            return MongrelKvStatus::InvalidRequest;
        }
        if (observed_sp.empty() || !mk_ct_eq(observed_sp.c_str(), want_sp.c_str(), 64)) {
            err = "manifest system_prompt_sha256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    if (policy.require_base_fingerprint && observed_vo.empty()) {
        err = "manifest missing required base_fingerprint.vo_basis_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want_vo;
        if (!check_hex64_str(policy.expected_base_fingerprint, want_vo)) {
            err = "policy expected_base_fingerprint is not valid 64-hex";
            return MongrelKvStatus::InvalidRequest;
        }
        if (observed_vo.empty() || !mk_ct_eq(observed_vo.c_str(), want_vo.c_str(), 64)) {
            err = "manifest vo_basis_sha256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    if (policy.check_is_oscar_rv_folded) {
        if (!has_obs_folded || obs_folded != policy.expected_is_oscar_rv_folded) {
            err = "manifest is_oscar_rv_folded missing or does not match policy";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    const MongrelKvFormat fmt = detect_format_magic(page_bytes.data(), page_bytes.size());
    if (fmt == MongrelKvFormat::Unknown) {
        err = "unrecognized MongrelKV wire magic (expected MKKV, MHSP, or CHSP)";
        return MongrelKvStatus::InvalidRequest;
    }

    // Spec/SECURITY.md section 2.3: Hybrid manifests (MHSP/CHSP) MUST have captured_token_origin == None or 0,
    // and binary hybrid envelope fields MUST match both policy expectations and any declared sidecar manifest fields.
    if (fmt == MongrelKvFormat::Mhsp || fmt == MongrelKvFormat::Chsp) {
        if (obs_origin != 0u) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return MongrelKvStatus::SecurityViolation;
        }
        if (req.pos_offset != 0) {
            err = "hybrid pages require pos_offset == 0";
            return MongrelKvStatus::InvalidRequest;
        }
        mk_hybrid_envelope_t hyb_env{};
        const mk_status_t est = mk_hybrid_envelope_decode(page_bytes.data(), page_bytes.size(), &hyb_env);
        if (est != MK_OK) {
            err = std::string("hybrid envelope decode failed: ") + mk_status_str(est);
            return map_mk_status(est);
        }
        auto check_env_fp = [&](const std::string& want_hex, const uint8_t got[MK_FINGERPRINT_BYTES],
                                const char* label) -> bool {
            if (want_hex.empty()) return true;
            std::string norm;
            if (!check_hex64_str(want_hex, norm)) {
                err = std::string("invalid ") + label + " hex digest";
                return false;
            }
            uint8_t want_b[MK_FINGERPRINT_BYTES];
            if (mk_hex_decode_32(norm.c_str(), want_b) != MK_OK ||
                !mk_ct_eq(got, want_b, MK_FINGERPRINT_BYTES)) {
                err = std::string("hybrid envelope ") + label + " mismatch";
                return false;
            }
            return true;
        };
        if (!check_env_fp(policy.expected_model_fingerprint, hyb_env.model_fingerprint, "model_fingerprint") ||
            !check_env_fp(policy.expected_tokenizer_fingerprint, hyb_env.tokenizer_fingerprint, "tokenizer_fingerprint") ||
            !check_env_fp(policy.expected_adapter_fingerprint, hyb_env.adapter_fingerprint, "adapter_fingerprint")) {
            return MongrelKvStatus::SecurityViolation;
        }
        if (has_manifest) {
            if (const JsonVal* jn = mobj.get("n_pos"); jn && jn->kind != JsonVal::Kind::Null) {
                if (jn->kind != JsonVal::Kind::Number || !jn->is_int || jn->ival < 0 ||
                    static_cast<uint64_t>(jn->ival) != hyb_env.n_pos) {
                    err = "hybrid manifest n_pos does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jt = mobj.get("tmax"); jt && jt->kind != JsonVal::Kind::Null) {
                if (jt->kind != JsonVal::Kind::Number || !jt->is_int || jt->ival < 0 ||
                    static_cast<uint64_t>(jt->ival) != hyb_env.tmax) {
                    err = "hybrid manifest tmax does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jf = mobj.get("family"); jf && jf->kind != JsonVal::Kind::Null) {
                const char* exp_fam = (fmt == MongrelKvFormat::Mhsp) ? "qwen4" : "cascade";
                if (jf->kind != JsonVal::Kind::String || jf->sval != exp_fam) {
                    err = "hybrid manifest family does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jr = mobj.get("representation_kind");
                jr && jr->kind == JsonVal::Kind::String && !jr->sval.empty()) {
                const char* exp_rep = (fmt == MongrelKvFormat::Mhsp) ? "qwen4_hybrid_state" : "cascade_hybrid_state";
                if (jr->sval != exp_rep) {
                    err = "hybrid manifest representation_kind does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            auto check_mf_fp = [&](const char* key, const uint8_t env_fp[MK_FINGERPRINT_BYTES],
                                   bool allow_empty) -> bool {
                const JsonVal* jv = mobj.get(key);
                if (!jv || jv->kind == JsonVal::Kind::Null) return true;
                if (jv->kind != JsonVal::Kind::String) {
                    err = std::string("hybrid manifest ") + key + " must be a string";
                    return false;
                }
                if (allow_empty && jv->sval.empty()) return true;
                return check_env_fp(jv->sval, env_fp, key);
            };
            if (!check_mf_fp("model_fingerprint", hyb_env.model_fingerprint, true) ||
                !check_mf_fp("tokenizer_fingerprint", hyb_env.tokenizer_fingerprint, true) ||
                !check_mf_fp("adapter_fingerprint", hyb_env.adapter_fingerprint, true) ||
                !check_mf_fp("prefix_token_sha256", hyb_env.prefix_token_sha256, false)) {
                return MongrelKvStatus::SecurityViolation;
            }
            // When the manifest is a full canonical MemoryPageManifest (or HMAC is active),
            // also run canonical mk_verify_manifest_bundle(..., is_hybrid_page = 1).
            if (hmac_active || mobj.get("memory_id") != nullptr) {
                mk_bundle_policy_t bpol{};
                bpol.is_hybrid_page = 1;
                if (!policy.expected_model_fingerprint.empty()) {
                    bpol.expected_model_fingerprint = policy.expected_model_fingerprint.c_str();
                }
                if (!policy.expected_tokenizer_fingerprint.empty()) {
                    bpol.expected_tokenizer_fingerprint = policy.expected_tokenizer_fingerprint.c_str();
                }
                if (!policy.expected_adapter_fingerprint.empty()) {
                    bpol.expected_adapter_fingerprint = policy.expected_adapter_fingerprint.c_str();
                }
                mk_manifest_t mf{};
                const mk_status_t bst = mk_verify_manifest_bundle(
                    page_bytes.data(), page_bytes.size(),
                    manifest_bytes.data(), manifest_bytes.size(),
                    has_raw_sidecar ? raw_sidecar_bytes.data() : nullptr,
                    has_raw_sidecar ? raw_sidecar_bytes.size() : 0u,
                    has_raw_sidecar ? 1 : 0, &bpol, &mf);
                mk_manifest_free(&mf);
                if (bst != MK_OK) {
                    err = std::string("hybrid manifest/envelope bundle cross-check failed: ") + mk_status_str(bst);
                    return MongrelKvStatus::SecurityViolation;
                }
            }
        }
    } else if (fmt == MongrelKvFormat::Mkkv) {
        const int64_t delta_pos = req.pos_offset - static_cast<int64_t>(obs_origin);
        if (req.pos_offset > 0 || delta_pos != 0) {
            MkMkkvGuard mg;
            const mk_status_t pst = mk_mkkv_parse(page_bytes.data(), page_bytes.size(), 0, &mg.page);
            if (pst != MK_OK) {
                err = std::string("MKKV parse failed: ") + mk_status_str(pst);
                return map_mk_status(pst);
            }
            for (size_t li = 0; li < mg.page.n_layers; ++li) {
                if (!mg.page.layers[li].is_global) {
                    err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
                    return MongrelKvStatus::InvalidRequest;
                }
            }
        }
    }

    // Check optional expected_model_fingerprint for MKKV pages (hybrid pages verify envelope fingerprints too).
    if (!policy.expected_model_fingerprint.empty() && fmt == MongrelKvFormat::Mkkv) {
        const std::string want_m = policy.expected_model_fingerprint;
        if (manifest_model_fp.empty() || manifest_model_fp.size() != want_m.size() ||
            !mk_ct_eq(manifest_model_fp.c_str(), want_m.c_str(), want_m.size())) {
            err = "MKKV manifest model_fingerprint missing or mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    const std::string iso_salt = mongrelkv_compute_cache_salt(
        req.tenant_id, req.pos_offset, observed_sp, observed_vo, {actual_sha_hex});
    if (iso_salt.empty()) {
        err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
        return MongrelKvStatus::SecurityViolation;
    }

    out.format = fmt;
    out.wire_bytes = std::move(page_bytes);
    out.sha256_hex = actual_sha_hex;
    out.crc32 = actual_crc;
    out.observed_system_prompt_sha256 = observed_sp;
    out.observed_vo_basis_sha256 = observed_vo;
    out.has_observed_oscar_rv_folded = has_obs_folded;
    out.observed_oscar_rv_folded = obs_folded;
    out.has_captured_token_origin = has_obs_origin;
    out.captured_token_origin = obs_origin;
    out.isolation_salt = iso_salt;
    out.isolation_tag = mongrelkv_isolation_tag(out.isolation_salt);
    return MongrelKvStatus::Ok;
}

// ---- Fail-closed validators for CHSP and MKKV ----

MongrelKvStatus mongrelkv_validate_chsp_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    const MongrelKvPolicy& policy,
                                                    std::string& err) {
    MkChspGuard cg;
    const mk_status_t st = mk_chsp_decode(wire, wire_len, &cg.page);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return MongrelKvStatus::InvalidRequest;
    }
    if (has_m && !mk_ct_eq(cg.page.envelope.model_fingerprint, exp_m, MK_SHA256_BYTES)) {
        err = "CHSP envelope model_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_t && !mk_ct_eq(cg.page.envelope.tokenizer_fingerprint, exp_t, MK_SHA256_BYTES)) {
        err = "CHSP envelope tokenizer_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_a && !mk_ct_eq(cg.page.envelope.adapter_fingerprint, exp_a, MK_SHA256_BYTES)) {
        err = "CHSP envelope adapter_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    err = "UnsupportedArchitecture: Strata does not run Cascade 3 / Mamba-2 (CHSP) models";
    return MongrelKvStatus::UnsupportedArchitecture;
}

MongrelKvStatus mongrelkv_validate_mkkv_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    std::string& err) {
    MkMkkvGuard mg;
    const mk_status_t st = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (st != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    err = "UnsupportedArchitecture: MKKV attention-only pages cannot hydrate Qwen4 GDN/PLE models (use MHSP v1/v2)";
    return MongrelKvStatus::UnsupportedArchitecture;
}

// ---- Sparse global-only MKKV v1/v2 hydration + FP64 RoPE rebasing + empty-SWA semantics ----

SparseGlobalKvCache::SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens)
    : max_tokens_(max_tokens) {
    layers_.reserve(layers.size());
    for (const auto& lc : layers) {
        SparseKvLayerBuffer buf;
        buf.cfg = lc;
        const size_t stride = static_cast<size_t>(lc.n_kv_heads) * static_cast<size_t>(lc.head_dim);
        buf.k.assign(static_cast<size_t>(max_tokens) * stride, 0.0f);
        buf.v.assign(static_cast<size_t>(max_tokens) * stride, 0.0f);
        buf.populated.assign(max_tokens, 0u);
        layers_.push_back(std::move(buf));
    }
}

void SparseGlobalKvCache::clear() {
    for (auto& l : layers_) {
        std::fill(l.k.begin(), l.k.end(), 0.0f);
        std::fill(l.v.begin(), l.v.end(), 0.0f);
        std::fill(l.populated.begin(), l.populated.end(), 0u);
    }
    seq_len_ = 0;
    isolation_salt_.clear();
    isolation_tag_ = 0;
    swa_skips_.clear();
}

const SparseKvLayerBuffer* SparseGlobalKvCache::find_layer(uint16_t layer_id) const {
    for (const auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

SparseKvLayerBuffer* SparseGlobalKvCache::find_layer_mut(uint16_t layer_id) {
    for (auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

bool SparseGlobalKvCache::append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems) {
    if (seq_len_ >= max_tokens_ || !k_row || !v_row) return false;
    SparseKvLayerBuffer* l = find_layer_mut(layer_id);
    if (!l) return false;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * static_cast<size_t>(l->cfg.head_dim);
    if (elems != stride) return false;
    const size_t off = static_cast<size_t>(seq_len_) * stride;
    std::memcpy(l->k.data() + off, k_row, stride * sizeof(float));
    std::memcpy(l->v.data() + off, v_row, stride * sizeof(float));
    l->populated[seq_len_] = 1u;
    return true;
}

void SparseGlobalKvCache::advance_seq_len(uint32_t new_len) {
    if (new_len <= max_tokens_) seq_len_ = new_len;
}

MongrelKvStatus SparseGlobalKvCache::hydrate_mkkv(const uint8_t* wire,
                                                  size_t wire_len,
                                                  int64_t pos_offset,
                                                  int64_t captured_token_origin,
                                                  const SparseRopeConfig& rope,
                                                  const std::string& isolation_salt,
                                                  bool strict_bolt_geometry,
                                                  std::string& err,
                                                  strata::glimmer::SharedKvPageCore* glimmer_pool,
                                                  int glimmer_slot) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MKKV payload";
        return MongrelKvStatus::InvalidRequest;
    }
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "pos_offset and captured_token_origin must be in [0, 2^32 - 1]";
        return MongrelKvStatus::InvalidRequest;
    }

    MkMkkvGuard mg;
    const int parse_flags = strict_bolt_geometry ? 1 : 0;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, parse_flags, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    const mk_mkkv_page_t& mp = mg.page;
    // Overflow-checked span bound BEFORE adding pos_offset + n_tokens.
    if (static_cast<uint64_t>(pos_offset) > static_cast<uint64_t>(max_tokens_) ||
        static_cast<uint64_t>(mp.n_tokens) > static_cast<uint64_t>(max_tokens_) - static_cast<uint64_t>(pos_offset)) {
        err = "hydrated MKKV span exceeds cache max_tokens";
        return MongrelKvStatus::CapacityExceeded;
    }
    const int64_t end_pos = pos_offset + static_cast<int64_t>(mp.n_tokens);

    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool page_has_local = false;
    for (size_t li = 0; li < mp.n_layers; ++li) {
        if (!mp.layers[li].is_global) { page_has_local = true; break; }
    }
    if (page_has_local && (delta_pos != 0 || pos_offset > 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return MongrelKvStatus::InvalidRequest;
    }
    if (delta_pos != 0) {
        if (rope.post_rope_k_norm) {
            err = "UnsupportedArchitecture: RoPE rebasing is mathematically invalid for post-RoPE K-norm models";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "UnsupportedArchitecture: RoPE rebasing does not support YaRN (ext_factor != 0)";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.freq_base) || rope.freq_base <= 1.0 ||
            !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0) {
            err = "invalid RoPE freq_base or freq_scale";
            return MongrelKvStatus::InvalidRequest;
        }
    }

    // Phase 1 (pure staging — ZERO mutation of live cache on any failure!):
    struct StagedLayer {
        size_t dst_idx = 0;
        std::vector<float> k;
        std::vector<float> v;
    };
    std::vector<StagedLayer> staged;
    staged.reserve(mp.n_layers);

    mk_rope_style_t mk_style = MK_ROPE_NONE;
    switch (rope.style) {
        case SparseRopeStyle::None: mk_style = MK_ROPE_NONE; break;
        case SparseRopeStyle::Norm: mk_style = MK_ROPE_NORM; break;
        case SparseRopeStyle::Neox: mk_style = MK_ROPE_NEOX; break;
        case SparseRopeStyle::Gemma4Proportional: mk_style = MK_ROPE_PROPORTIONAL; break;
    }

    for (size_t li = 0; li < mp.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mp.layers[li];
        size_t dst_idx = SIZE_MAX;
        for (size_t j = 0; j < layers_.size(); ++j) {
            if (layers_[j].cfg.layer_id == ml.layer_id) { dst_idx = j; break; }
        }
        if (dst_idx == SIZE_MAX) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " not present in target model";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        const SparseLayerConfig& lc = layers_[dst_idx].cfg;
        if (lc.n_kv_heads != mp.n_kv_heads || lc.head_dim != ml.head_dim) {
            err = "MKKV geometry mismatch on layer " + std::to_string(ml.layer_id);
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        // Symmetric global vs local SWA layer-kind validation.
        if (static_cast<bool>(ml.is_global) != lc.is_global) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) +
                  (ml.is_global ? " is global but target layer is local SWA"
                                : " is local SWA but target layer is global");
            return MongrelKvStatus::UnsupportedArchitecture;
        }

        const size_t n_elems = static_cast<size_t>(mp.n_tokens) * mp.n_kv_heads * ml.head_dim;
        StagedLayer sl;
        sl.dst_idx = dst_idx;
        sl.k.assign(n_elems, 0.0f);
        sl.v.assign(n_elems, 0.0f);
        const mk_status_t dst = mk_mkkv_dequantize_layer(&mp, li, sl.k.data(), sl.v.data(), n_elems);
        if (dst != MK_OK) {
            err = std::string("MKKV dequantize failed: ") + mk_status_str(dst);
            return map_mk_status(dst);
        }
        // rot_dim == 0 means pure NoPE (NEVER coerce 0 to head_dim!).
        const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml.head_dim;
        if (rope.rot_dim > 0) {
            if (eff_hd != ml.head_dim || rope.rot_dim > eff_hd || (rope.rot_dim % 2u) != 0u) {
                err = "invalid RoPE head_dim / rot_dim for layer " + std::to_string(ml.layer_id);
                return MongrelKvStatus::UnsupportedArchitecture;
            }
        }
        if (delta_pos != 0 && mk_style != MK_ROPE_NONE && rope.rot_dim > 0) {
            mk_rope_params_t rp{};
            rp.style = mk_style;
            rp.head_dim = eff_hd;
            rp.rope_dim = rope.rot_dim;
            rp.rope_base = rope.freq_base;
            rp.freq_scale = rope.freq_scale;
            rp.has_k_norm_after_rope = rope.post_rope_k_norm ? 1 : 0;
            const size_t n_vecs = static_cast<size_t>(mp.n_tokens) * mp.n_kv_heads;
            const mk_status_t rst = mk_rope_rebase_keys_f32(sl.k.data(), n_vecs, delta_pos, &rp);
            if (rst != MK_OK) {
                err = std::string("RoPE key rebase failed: ") + mk_status_str(rst);
                return map_mk_status(rst);
            }
        }
        staged.push_back(std::move(sl));
    }

    // Phase 2 (atomic commit — cannot fail):
    // When switching isolation context (new tenant/request/page or unisolated reused cache),
    // scrub ALL prior-tenant SWA data across [0, max_tokens_) including [0, pos_offset) per spec/MKKV-v2.md §7!
    const bool new_isolation_ctx = isolation_salt.empty() || isolation_salt != isolation_salt_;
    if (new_isolation_ctx) {
        swa_skips_.clear();
        seq_len_ = 0;
    }

    std::vector<uint8_t> written(layers_.size(), 0u);
    for (const auto& sl : staged) {
        SparseKvLayerBuffer& dst = layers_[sl.dst_idx];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            // Clear stale tokens outside [pos_offset, end_pos) on context switch.
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        }
        const size_t off = static_cast<size_t>(pos_offset) * stride;
        std::memcpy(dst.k.data() + off, sl.k.data(), sl.k.size() * sizeof(float));
        std::memcpy(dst.v.data() + off, sl.v.data(), sl.v.size() * sizeof(float));
        for (uint32_t t = 0; t < mp.n_tokens; ++t) {
            dst.populated[static_cast<size_t>(pos_offset + t)] = 1u;
        }
        written[sl.dst_idx] = 1u;
    }

    // Scrub omitted (SWA) layers: full [0, max_tokens_) on a new isolation context (eliminating any
    // prior-tenant data in [0, pos_offset) as well as [pos_offset, end_pos)), or [pos_offset, end_pos)
    // when appending another page under the SAME verified isolation_salt.
    bool any_omitted_swa = false;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (written[j]) continue;
        SparseKvLayerBuffer& dst = layers_[j];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        } else {
            const size_t off = static_cast<size_t>(pos_offset) * stride;
            const size_t cnt = static_cast<size_t>(mp.n_tokens) * stride;
            std::fill(dst.k.begin() + static_cast<std::ptrdiff_t>(off),
                      dst.k.begin() + static_cast<std::ptrdiff_t>(off + cnt), 0.0f);
            std::fill(dst.v.begin() + static_cast<std::ptrdiff_t>(off),
                      dst.v.begin() + static_cast<std::ptrdiff_t>(off + cnt), 0.0f);
            for (uint32_t t = 0; t < mp.n_tokens; ++t) {
                dst.populated[static_cast<size_t>(pos_offset + t)] = 0u;
            }
        }
        if (!dst.cfg.is_global) any_omitted_swa = true;
    }

    if (any_omitted_swa && end_pos > 0) {
        if (new_isolation_ctx) {
            swa_skips_.push_back({0, end_pos});
        } else if (mp.n_tokens > 0) {
            swa_skips_.push_back({pos_offset, end_pos});
        }
    }
    if (static_cast<uint32_t>(end_pos) > seq_len_) {
        seq_len_ = static_cast<uint32_t>(end_pos);
    }
    isolation_salt_ = isolation_salt;
    isolation_tag_ = mongrelkv_isolation_tag(isolation_salt);

    // Isolate the target Glimmer SharedKvPageCore slot so it can never publish into or hit text radix cache!
    if (glimmer_pool != nullptr && glimmer_slot >= 0) {
        glimmer_pool->set_slot_isolated(glimmer_slot, true, isolation_tag_);
    }
    return MongrelKvStatus::Ok;
}

std::vector<int64_t> SparseGlobalKvCache::visible_positions(uint16_t layer_id, int64_t query_pos) const {
    std::vector<int64_t> out;
    const SparseKvLayerBuffer* l = find_layer(layer_id);
    if (!l || query_pos < 0) return out;
    const int64_t max_p = std::min<int64_t>(query_pos, static_cast<int64_t>(max_tokens_) - 1);
    int64_t lo = 0;
    if (!l->cfg.is_global && l->cfg.swa_window > 0) {
        lo = std::max<int64_t>(0, query_pos - static_cast<int64_t>(l->cfg.swa_window) + 1);
    }
    out.reserve(static_cast<size_t>(std::max<int64_t>(0, max_p - lo + 1)));
    for (int64_t p = lo; p <= max_p; ++p) {
        if (!l->populated[static_cast<size_t>(p)]) continue;
        if (!l->cfg.is_global) {
            bool skipped = false;
            for (const auto& sp : swa_skips_) {
                if (p >= sp.begin && p < sp.end) { skipped = true; break; }
            }
            if (skipped) continue;
        }
        out.push_back(p);
    }
    return out;
}

bool SparseGlobalKvCache::attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                                      const float* q_vec, std::vector<float>& out_vec, std::string& err) const {
    err.clear();
    const SparseKvLayerBuffer* l = find_layer(layer_id);
    if (!l || !q_vec || kv_head >= l->cfg.n_kv_heads) {
        err = "invalid layer_id, kv_head, or null query";
        return false;
    }
    const uint16_t hd = l->cfg.head_dim;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * hd;
    const size_t h_off = static_cast<size_t>(kv_head) * hd;
    const auto vis = visible_positions(layer_id, query_pos);
    out_vec.assign(hd, 0.0f);
    if (vis.empty()) return true;

    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> scores(vis.size(), 0.0);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vis.size(); ++i) {
        const float* k_ptr = l->k.data() + static_cast<size_t>(vis[i]) * stride + h_off;
        double dot = 0.0;
        for (uint16_t d = 0; d < hd; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_ptr[d]);
        scores[i] = dot * scale;
        if (scores[i] > max_s) max_s = scores[i];
    }
    double denom = 0.0;
    for (double& s : scores) {
        s = std::exp(s - max_s);
        denom += s;
    }
    if (denom <= 0.0 || !std::isfinite(denom)) {
        err = "non-finite attention softmax denominator";
        return false;
    }
    std::vector<double> acc(hd, 0.0);
    for (size_t i = 0; i < vis.size(); ++i) {
        const double w = scores[i] / denom;
        const float* v_ptr = l->v.data() + static_cast<size_t>(vis[i]) * stride + h_off;
        for (uint16_t d = 0; d < hd; ++d) acc[d] += w * static_cast<double>(v_ptr[d]);
    }
    for (uint16_t d = 0; d < hd; ++d) out_vec[d] = static_cast<float>(acc[d]);
    return true;
}

// ---- Native MHSP v1/v2 <-> Strata Qwen4 `SavedConversation` hydration & extraction ----

MongrelKvStatus mongrelkv_mhsp_to_saved_conversation(const uint8_t* wire,
                                                     size_t wire_len,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     int64_t pos_offset,
                                                     const MongrelKvPolicy& policy,
                                                     const std::string& isolation_salt,
                                                     SavedConversation& out_conv,
                                                     Qwen4MhspHydrationMeta& out_meta,
                                                     std::string& err) {
    err.clear();
    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix hybrid snapshots and require pos_offset == 0";
        return MongrelKvStatus::InvalidRequest;
    }

    MkMhspGuard mg;
    const mk_status_t dst = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (dst != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(dst);
        return map_mk_status(dst);
    }
    const mk_mhsp_page_t& mp = mg.page;

    // Verify each configured hybrid envelope fingerprint independently in constant time.
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return MongrelKvStatus::InvalidRequest;
    }
    if (has_m && !mk_ct_eq(mp.envelope.model_fingerprint, exp_m, MK_SHA256_BYTES)) {
        err = "MHSP envelope model_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_t && !mk_ct_eq(mp.envelope.tokenizer_fingerprint, exp_t, MK_SHA256_BYTES)) {
        err = "MHSP envelope tokenizer_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_a && !mk_ct_eq(mp.envelope.adapter_fingerprint, exp_a, MK_SHA256_BYTES)) {
        err = "MHSP envelope adapter_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }

    // Validate geometry against Strata HybridGeometry.
    const mk_mhsp_header_t& mh = mp.header;
    const uint32_t expected_conv_ch = 2u * mh.gdn_nk * mh.gdn_dk + mh.gdn_nv * mh.gdn_dv;
    if (mh.n_layers != geom.n_layers || mh.n_gdn != geom.n_gdn || mh.n_qsa != geom.n_qsa ||
        mh.n_kv_heads != geom.qsa_kv_heads || mh.head_dim != geom.qsa_head_dim ||
        mh.idx_hd != geom.idx_dim || mh.gdn_nk != geom.gdn_hk || mh.gdn_nv != geom.gdn_hv ||
        mh.gdn_dk != geom.gdn_dk || mh.gdn_dv != geom.gdn_dv ||
        expected_conv_ch != geom.conv_channels || mh.gdn_dconv != geom.conv_hist + 1u ||
        mh.hidden != geom.d_embed) {
        err = "MHSP geometry does not match Strata Qwen4 HybridGeometry";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (geom.gdn_hk == 0 || (geom.gdn_hv % geom.gdn_hk) != 0) {
        err = "invalid Strata HybridGeometry GDN head counts";
        return MongrelKvStatus::InvalidRequest;
    }
    const uint32_t idx_block = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    if (geom.idx_dim > 0 && mh.idx_kpool != idx_block) {
        err = "MHSP idx_kpool does not match Strata HybridGeometry idx_block";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    const uint32_t vpk = geom.gdn_hv / geom.gdn_hk;
    const uint32_t n_pos = mp.envelope.n_pos;
    if (n_pos == 0 || mp.tok_hist_len != n_pos) {
        err = "MHSP n_pos / tok_hist length mismatch";
        return MongrelKvStatus::InvalidRequest;
    }

    // Constant-time verification of prefix_token_sha256 against tok_hist (default ON).
    if (opts.verify_prefix_token_sha256) {
        std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
        for (uint32_t i = 0; i < n_pos; ++i) {
            const uint32_t v = static_cast<uint32_t>(mp.tok_hist[i]);
            tok_le[i * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
            tok_le[i * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            tok_le[i * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            tok_le[i * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
        uint8_t got_th[MK_SHA256_BYTES];
        mk_sha256(tok_le.data(), tok_le.size(), got_th);
        if (!mk_ct_eq(got_th, mp.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
            err = "MHSP prefix_token_sha256 does not match tok_hist";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    if (opts.kv_page_size <= 0) {
        err = "invalid Strata kv_page_size";
        return MongrelKvStatus::InvalidRequest;
    }
    if (opts.target_kv_format != 0 && opts.target_kv_format != 1) {
        err = "UnsupportedArchitecture: Strata MongrelKV MHSP hydration requires --kv fp16 or non-rotated --kv int8";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (opts.target_kv_format == 1 && (geom.qsa_head_dim % 64u) != 0u) {
        err = "UnsupportedArchitecture: Strata --kv int8 requires head_dim divisible by 64";
        return MongrelKvStatus::UnsupportedArchitecture;
    }

    auto decode_mhsp_linear_kv_to_f32 = [&](const uint8_t* src, size_t src_len, uint8_t kv_t,
                                            std::vector<float>& out_f32) -> MongrelKvStatus {
        const size_t total = static_cast<size_t>(n_pos) * geom.qsa_kv_heads * geom.qsa_head_dim;
        out_f32.assign(total, 0.0f);
        if (kv_t == MK_HYBRID_KV_F16) {
            if (src_len != total * 2u) {
                err = "MHSP F16 K/V byte length mismatch";
                return MongrelKvStatus::InvalidRequest;
            }
            for (size_t i = 0; i < total; ++i) {
                const uint16_t h = static_cast<uint16_t>(src[i * 2u]) |
                                   (static_cast<uint16_t>(src[i * 2u + 1u]) << 8);
                const float v = f16_bits_to_f32(h);
                if (!std::isfinite(v)) {
                    err = "non-finite F16 K/V value in MHSP";
                    return MongrelKvStatus::InvalidRequest;
                }
                out_f32[i] = v;
            }
            return MongrelKvStatus::Ok;
        }
        if (kv_t == MK_HYBRID_KV_Q8_0) {
            if ((geom.qsa_head_dim % 32u) != 0u) {
                err = "MHSP Q8_0 K/V requires head_dim divisible by 32";
                return MongrelKvStatus::InvalidRequest;
            }
            const size_t n_blocks = total / 32u;
            if (src_len != n_blocks * 34u) {
                err = "MHSP Q8_0 K/V byte length mismatch";
                return MongrelKvStatus::InvalidRequest;
            }
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* bp = src + b * 34u;
                const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float scale = f16_bits_to_f32(sh);
                if (!std::isfinite(scale)) {
                    err = "non-finite Q8_0 K/V scale in MHSP";
                    return MongrelKvStatus::InvalidRequest;
                }
                for (size_t j = 0; j < 32u; ++j) {
                    const float v = scale * static_cast<float>(static_cast<int8_t>(bp[2u + j]));
                    if (!std::isfinite(v)) {
                        err = "non-finite Q8_0 dequantized K/V value in MHSP";
                        return MongrelKvStatus::InvalidRequest;
                    }
                    out_f32[b * 32u + j] = v;
                }
            }
            return MongrelKvStatus::Ok;
        }
        err = "unsupported MHSP kv_type";
        return MongrelKvStatus::InvalidRequest;
    };

    auto pack_kv_to_strata_paged = [&](const uint8_t* k_src, const uint8_t* v_src, size_t kv_len,
                                       ConversationKv& ckv) -> MongrelKvStatus {
        const int64_t ps = opts.kv_page_size;
        const int64_t cells = ((static_cast<int64_t>(n_pos) + ps - 1) / ps) * ps;
        const uint32_t kh = geom.qsa_kv_heads;
        const uint32_t hd = geom.qsa_head_dim;
        ckv.format = opts.target_kv_format;
        ckv.cells = cells;
        ckv.heads = static_cast<int64_t>(kh);
        ckv.head_dim = static_cast<int64_t>(hd);
        ckv.page_size = ps;
        ckv.idx_dim = static_cast<int64_t>(geom.idx_dim);

        if (opts.target_kv_format == 0) {
            std::vector<uint16_t> kp(static_cast<size_t>(cells) * kh * hd, 0u);
            std::vector<uint16_t> vp(static_cast<size_t>(cells) * kh * hd, 0u);
            if (mh.kv_type == MK_HYBRID_KV_F16) {
                const size_t total = static_cast<size_t>(n_pos) * kh * hd;
                if (kv_len != total * 2u) {
                    err = "MHSP F16 K/V byte length mismatch";
                    return MongrelKvStatus::InvalidRequest;
                }
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                    const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t sbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const size_t si = (sbase + d) * 2u;
                            const uint16_t hk = static_cast<uint16_t>(k_src[si]) | (static_cast<uint16_t>(k_src[si + 1u]) << 8);
                            const uint16_t hv = static_cast<uint16_t>(v_src[si]) | (static_cast<uint16_t>(v_src[si + 1u]) << 8);
                            if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                                err = "non-finite F16 K/V value in MHSP";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            kp[row * hd + d] = hk;
                            vp[row * hd + d] = hv;
                        }
                    }
                }
            } else {
                std::vector<float> kf, vf;
                auto st = decode_mhsp_linear_kv_to_f32(k_src, kv_len, mh.kv_type, kf);
                if (st != MongrelKvStatus::Ok) return st;
                st = decode_mhsp_linear_kv_to_f32(v_src, kv_len, mh.kv_type, vf);
                if (st != MongrelKvStatus::Ok) return st;
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                    const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t sbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const uint16_t hk = f32_to_f16_bits(kf[sbase + d]);
                            const uint16_t hv = f32_to_f16_bits(vf[sbase + d]);
                            if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                                err = "MHSP K/V value overflows FP16";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            kp[row * hd + d] = hk;
                            vp[row * hd + d] = hv;
                        }
                    }
                }
            }
            if (!write_conv_buf(ckv.k, reinterpret_cast<const uint8_t*>(kp.data()), kp.size() * sizeof(uint16_t)) ||
                !write_conv_buf(ckv.v, reinterpret_cast<const uint8_t*>(vp.data()), vp.size() * sizeof(uint16_t))) {
                err = "failed to write FP16 paged ConversationKv K/V buffers";
                return MongrelKvStatus::CapacityExceeded;
            }
            return MongrelKvStatus::Ok;
        }

        // target_kv_format == 1: Strata --kv int8 (64-element groups, int8_t codes + fp16 scales matching kv_q8.cu).
        std::vector<float> kf, vf;
        auto st = decode_mhsp_linear_kv_to_f32(k_src, kv_len, mh.kv_type, kf);
        if (st != MongrelKvStatus::Ok) return st;
        st = decode_mhsp_linear_kv_to_f32(v_src, kv_len, mh.kv_type, vf);
        if (st != MongrelKvStatus::Ok) return st;
        const uint32_t groups = hd / 64u;
        std::vector<int8_t> kq(static_cast<size_t>(cells) * kh * hd, 0);
        std::vector<int8_t> vq(static_cast<size_t>(cells) * kh * hd, 0);
        std::vector<uint16_t> ks(static_cast<size_t>(cells) * kh * groups, 0u);
        std::vector<uint16_t> vs(static_cast<size_t>(cells) * kh * groups, 0u);
        auto quant_g64 = [](const float* src, int8_t* dst_q, uint16_t& dst_s) -> bool {
            float amax = 0.0f;
            for (uint32_t t = 0; t < 64u; ++t) amax = std::fmax(amax, std::fabs(src[t]));
            const uint16_t sbits = f32_to_f16_bits(amax / 127.0f);
            if ((sbits & 0x7C00u) == 0x7C00u) return false;
            dst_s = sbits;
            const float sf = f16_bits_to_f32(sbits);
            for (uint32_t t = 0; t < 64u; ++t) {
                int q = 0;
                if (sf > 0.0f) {
                    const long r = std::lrintf(src[t] / sf);
                    q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                }
                dst_q[t] = static_cast<int8_t>(q);
            }
            return true;
        };
        for (uint32_t pos = 0; pos < n_pos; ++pos) {
            const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
            const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
            for (uint32_t h = 0; h < kh; ++h) {
                const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                const size_t sbase = (static_cast<size_t>(pos) * kh + h) * hd;
                for (uint32_t g = 0; g < groups; ++g) {
                    if (!quant_g64(&kf[sbase + g * 64u], &kq[row * hd + g * 64u], ks[row * groups + g]) ||
                        !quant_g64(&vf[sbase + g * 64u], &vq[row * hd + g * 64u], vs[row * groups + g])) {
                        err = "MHSP K/V scale overflows FP16 for Strata --kv int8";
                        return MongrelKvStatus::InvalidRequest;
                    }
                }
            }
        }
        if (!write_conv_buf(ckv.k, reinterpret_cast<const uint8_t*>(kq.data()), kq.size()) ||
            !write_conv_buf(ckv.v, reinterpret_cast<const uint8_t*>(vq.data()), vq.size()) ||
            !write_conv_buf(ckv.k_scale, reinterpret_cast<const uint8_t*>(ks.data()), ks.size() * sizeof(uint16_t)) ||
            !write_conv_buf(ckv.v_scale, reinterpret_cast<const uint8_t*>(vs.data()), vs.size() * sizeof(uint16_t))) {
            err = "failed to write INT8 paged ConversationKv K/V buffers";
            return MongrelKvStatus::CapacityExceeded;
        }
        return MongrelKvStatus::Ok;
    };

    // Two-phase staging into a fresh SavedConversation (target untouched on any failure).
    SavedConversation staged;
    staged.cvec = true;
    staged.layer_lo = 0;
    staged.layer_hi = static_cast<int64_t>(geom.n_layers);
    if (opts.has_model_geometry_key) {
        staged.geometry = opts.model_geometry_key;
    } else {
        staged.geometry = {
            static_cast<int64_t>(geom.d_embed),
            static_cast<int64_t>(geom.n_layers),
            static_cast<int64_t>(geom.qsa_interval),
            static_cast<int64_t>(geom.gdn_dk),
            static_cast<int64_t>(geom.gdn_hk),
            static_cast<int64_t>(geom.gdn_hv),
            static_cast<int64_t>(geom.conv_hist + 1u),
            static_cast<int64_t>(geom.conv_channels),
            static_cast<int64_t>(geom.gdn_hv * geom.gdn_dv),
            static_cast<int64_t>(geom.qsa_kv_heads),
            static_cast<int64_t>(geom.qsa_kv_heads),
            static_cast<int64_t>(geom.qsa_head_dim),
            static_cast<int64_t>(geom.idx_dim > 0 ? 4 : 0),
            static_cast<int64_t>(geom.idx_dim),
            static_cast<int64_t>(mh.hc),
            static_cast<int64_t>(0),
            static_cast<int64_t>(0),
            static_cast<int64_t>(0),
        };
    }
    staged.mongrel_kv_isolated = true;
    staged.cache_isolation_tag = mongrelkv_isolation_tag(isolation_salt);

    staged.live.ids.assign(mp.tok_hist, mp.tok_hist + n_pos);

    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
    const size_t gdn_layer_floats = gdn_state_elems + gdn_conv_elems;
    std::vector<float> gdn_packed(static_cast<size_t>(geom.n_gdn) * gdn_layer_floats, 0.0f);

    std::vector<float> tails_all;
    std::vector<float> dead_all;
    std::vector<int32_t> block_pos_all;

    Qwen4MhspHydrationMeta meta;
    meta.n_pos = n_pos;
    meta.n_layers = mh.n_layers;
    meta.kv_type = mh.kv_type;
    meta.recurrent_quant = static_cast<uint32_t>(mp.envelope.recurrent_quant);
    meta.ple_conv_k = mh.ple_conv_k;
    meta.ple_ngram = mh.ple_ngram;
    meta.hc = mh.hc;
    if (mp.last_h_nextn && mp.last_h_nextn_len > 0) {
        meta.last_h_nextn.assign(mp.last_h_nextn, mp.last_h_nextn + mp.last_h_nextn_len);
    }

    uint32_t seen_gdn = 0;
    uint32_t seen_qsa = 0;
    std::vector<uint8_t> seen_layer(geom.n_layers, 0u);
    bool seen_mtp = false;
    bool have_mtp_kv = false;
    ConversationKv staged_mtp_kv;

    for (size_t ri = 0; ri < mp.n_layer_rows; ++ri) {
        const mk_mhsp_layer_t& lr = mp.layers[ri];
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= geom.n_layers || seen_layer[lr.row.layer_id]) {
                err = "MHSP GDN layer_id out of range or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if (seen_gdn >= geom.n_gdn) {
                err = "MHSP has more GDN layers than Strata HybridGeometry";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_GDN) == 0 ||
                (lr.row.presence & MK_MHSP_PRESENCE_CONV) == 0 ||
                lr.gdn_state_len != gdn_state_elems || lr.gdn_conv_len != gdn_conv_elems) {
                err = "MHSP GDN layer missing state or conv payload";
                return MongrelKvStatus::InvalidRequest;
            }
            float* layer_dst = gdn_packed.data() + static_cast<size_t>(seen_gdn) * gdn_layer_floats;
            float* s_dst = layer_dst;
            float* c_dst = layer_dst + gdn_state_elems;

            // GDN recurrent state: MHSP canonical [NV, DV, DK] (grouped qh=vh/vpk) -> Strata layout.
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    const float* src_head = lr.gdn_state + static_cast<size_t>(src_vh) * geom.gdn_dk * geom.gdn_dv;
                    for (uint32_t dk = 0; dk < geom.gdn_dk; ++dk) {
                        for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                            const float val = src_head[static_cast<size_t>(dv) * geom.gdn_dk + dk];
                            const size_t dst_idx = opts.gdn_state_row_head_col
                                ? ((static_cast<size_t>(dk) * geom.gdn_hv + dst_vh) * geom.gdn_dv + dv)
                                : ((static_cast<size_t>(dst_vh) * geom.gdn_dk + dk) * geom.gdn_dv + dv);
                            s_dst[dst_idx] = val;
                        }
                    }
                }
            }
            // GDN conv history: MHSP [conv_hist, conv_channels] -> Strata [conv_channels, conv_hist]
            // (with optional value-head pairing reorder on the V slice).
            const uint32_t qk_ch = 2u * geom.gdn_hk * geom.gdn_dk;
            for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                    c_dst[static_cast<size_t>(ch) * geom.conv_hist + t] =
                        lr.gdn_conv_state[static_cast<size_t>(t) * geom.conv_channels + ch];
                }
            }
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                        const uint32_t src_ch = qk_ch + src_vh * geom.gdn_dv + dv;
                        const uint32_t dst_ch = qk_ch + dst_vh * geom.gdn_dv + dv;
                        for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                            c_dst[static_cast<size_t>(dst_ch) * geom.conv_hist + t] =
                                lr.gdn_conv_state[static_cast<size_t>(t) * geom.conv_channels + src_ch];
                        }
                    }
                }
            }
            ++seen_gdn;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= geom.n_layers || seen_layer[lr.row.layer_id]) {
                err = "MHSP QSA layer_id out of range or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if (seen_qsa >= geom.n_qsa) {
                err = "MHSP has more QSA/attention layers than Strata HybridGeometry";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                err = "MHSP QSA layer missing K/V payload";
                return MongrelKvStatus::InvalidRequest;
            }
            ConversationKv ckv;
            const auto kv_st = pack_kv_to_strata_paged(lr.k_bytes, lr.v_bytes, lr.kv_bytes_len, ckv);
            if (kv_st != MongrelKvStatus::Ok) return kv_st;

            // Reconstruct Strata pooled indexer rows (including moving spare row: n_pos / block + 1)
            // + incomplete tail[block - 1][idx_dim] + dead[idx_dim] + block_pos.
            // Fail closed on missing indexer state or pool_stride / n_pool mismatch (never zero-fill!).
            const uint32_t idx_dim = geom.idx_dim;
            const uint32_t block = idx_block;
            std::vector<float> tail_layer(static_cast<size_t>(block - 1u) * idx_dim, 0.0f);
            std::vector<float> dead_layer(idx_dim, 0.0f);
            int32_t bpos = 0;
            const uint32_t n_complete_blocks = n_pos / block;
            const int64_t pooled_rows = static_cast<int64_t>(n_complete_blocks) + 1;
            std::vector<float> pooled_buf(static_cast<size_t>(pooled_rows) * idx_dim, 0.0f);
            if (idx_dim > 0) {
                if ((lr.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0 || !lr.indexer_ring ||
                    lr.indexer_ring_len != static_cast<size_t>(kQwen4IdxRingLen) * idx_dim) {
                    err = "MHSP QSA layer missing required indexer ring state for idx_dim > 0";
                    return MongrelKvStatus::InvalidRequest;
                }
                if (lr.row.pool_stride != block) {
                    err = "MHSP QSA layer pool_stride does not match Strata HybridGeometry idx_block";
                    return MongrelKvStatus::UnsupportedArchitecture;
                }
                if (lr.row.n_pool != n_complete_blocks) {
                    err = "MHSP QSA layer n_pool does not match n_pos / idx_block";
                    return MongrelKvStatus::InvalidRequest;
                }
                if (n_complete_blocks > 0u) {
                    const size_t want_pooled = static_cast<size_t>(n_complete_blocks) * idx_dim;
                    if (!lr.indexer_pooled_keys || lr.indexer_pooled_len != want_pooled) {
                        err = "MHSP QSA layer pooled indexer keys length mismatch";
                        return MongrelKvStatus::InvalidRequest;
                    }
                    std::memcpy(pooled_buf.data(), lr.indexer_pooled_keys, want_pooled * sizeof(float));
                }
                const uint32_t rem = n_pos % block;
                bpos = static_cast<int32_t>(rem);
                const uint32_t tail_start = n_complete_blocks * block;
                for (uint32_t r = 0; r < rem; ++r) {
                    const uint32_t pos = tail_start + r;
                    const uint32_t slot = pos & (kQwen4IdxRingLen - 1u);
                    const float* src_row = lr.indexer_ring + static_cast<size_t>(slot) * idx_dim;
                    for (uint32_t d = 0; d < idx_dim; ++d) {
                        tail_layer[static_cast<size_t>(r) * idx_dim + d] = f16_bits_to_f32(f32_to_f16_bits(src_row[d]));
                    }
                }
                if (n_pos <= kQwen4IdxRingLen) {
                    // Cell 0 is still inside the 64-slot ring at slot 0.
                    for (uint32_t d = 0; d < idx_dim; ++d) {
                        dead_layer[d] = f16_bits_to_f32(f32_to_f16_bits(lr.indexer_ring[d]));
                    }
                }
                ckv.pooled_rows = pooled_rows;
                if (!write_conv_buf(ckv.pooled, reinterpret_cast<const uint8_t*>(pooled_buf.data()),
                                    pooled_buf.size() * sizeof(float))) {
                    err = "failed to write ConversationKv pooled indexer buffer";
                    return MongrelKvStatus::CapacityExceeded;
                }
            }
            tails_all.insert(tails_all.end(), tail_layer.begin(), tail_layer.end());
            dead_all.insert(dead_all.end(), dead_layer.begin(), dead_layer.end());
            block_pos_all.push_back(bpos);
            staged.kv.push_back(std::move(ckv));
            ++seen_qsa;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            if (seen_mtp || lr.row.layer_id != geom.n_layers) {
                err = "MHSP MTP layer_id invalid or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_mtp = true;
            if (!opts.has_mtp) {
                meta.has_mtp_layer = true;
                if (lr.k_bytes && lr.v_bytes && lr.kv_bytes_len > 0) {
                    meta.mtp_k_bytes.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                    meta.mtp_v_bytes.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
                }
            } else {
                if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                    err = "MHSP MTP layer missing K/V payload";
                    return MongrelKvStatus::InvalidRequest;
                }
                meta.has_mtp_layer = true;
                const auto kv_st = pack_kv_to_strata_paged(lr.k_bytes, lr.v_bytes, lr.kv_bytes_len, staged_mtp_kv);
                if (kv_st != MongrelKvStatus::Ok) return kv_st;
                staged_mtp_kv.pooled_rows = 0;
                have_mtp_kv = true;
            }
        } else {
            err = "MHSP contains unsupported layer_type";
            return MongrelKvStatus::InvalidRequest;
        }
    }

    if (seen_gdn != geom.n_gdn || seen_qsa != geom.n_qsa) {
        err = "MHSP layer counts do not match Strata HybridGeometry";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (have_mtp_kv) {
        staged.kv.push_back(std::move(staged_mtp_kv));
    }

    // Pack GDN bytes.
    staged.live.gdn.resize(gdn_packed.size() * sizeof(float));
    if (!gdn_packed.empty()) {
        std::memcpy(staged.live.gdn.data(), gdn_packed.data(), staged.live.gdn.size());
    }

    // Pack PLE conv history: MHSP [(ple_conv_k - 1) * ple_ngram, hc * hidden] ->
    // Strata row-fastest ple_hist[row + NG_HIST * channel] where NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE.
    if (opts.expect_ple_state) {
        if (!mp.ple_conv || mp.ple_conv_len == 0) {
            if (geom.ple_hist > 0) {
                err = "MHSP missing required PLE conv state";
                return MongrelKvStatus::InvalidRequest;
            }
        } else {
            if (mh.ple_conv_k <= 1u || mh.ple_ngram == 0u || mh.hc == 0u) {
                err = "MHSP has invalid ple_conv_k, ple_ngram, or hc for non-empty ple_conv";
                return MongrelKvStatus::InvalidRequest;
            }
            const uint64_t ple_hist_u64 =
                static_cast<uint64_t>(mh.ple_conv_k - 1u) * static_cast<uint64_t>(mh.ple_ngram);
            const uint64_t mh_hc_dim_u64 =
                static_cast<uint64_t>(mh.hc) * static_cast<uint64_t>(geom.d_embed);
            if (ple_hist_u64 == 0u || ple_hist_u64 > 0xFFFFFFFFull ||
                mh_hc_dim_u64 == 0u || mh_hc_dim_u64 > 0xFFFFFFFFull) {
                err = "MHSP ple_conv dimensions overflow";
                return MongrelKvStatus::InvalidRequest;
            }
            const uint32_t ple_hist = static_cast<uint32_t>(ple_hist_u64);
            const uint32_t mh_hc_dim = static_cast<uint32_t>(mh_hc_dim_u64);
            if (geom.ple_hist > 0 && ple_hist != geom.ple_hist) {
                err = "MHSP ple_hist ((ple_conv_k - 1) * ple_ngram) does not match Strata HybridGeometry::ple_hist";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if (opts.ple_hc_dim > 0 && opts.ple_hc_dim != mh_hc_dim) {
                err = "MHSP hc * hidden does not match Strata NG_HC_DIM";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            const uint32_t hc_dim = opts.ple_hc_dim ? opts.ple_hc_dim : mh_hc_dim;
            if (static_cast<uint64_t>(ple_hist) * static_cast<uint64_t>(hc_dim) != mp.ple_conv_len) {
                err = "MHSP ple_conv length does not match ple_hist * hc_dim";
                return MongrelKvStatus::InvalidRequest;
            }
            std::vector<float> ple_strata(mp.ple_conv_len, 0.0f);
            for (uint32_t ch = 0; ch < hc_dim; ++ch) {
                for (uint32_t r = 0; r < ple_hist; ++r) {
                    ple_strata[static_cast<size_t>(ch) * ple_hist + r] =
                        mp.ple_conv[static_cast<size_t>(r) * hc_dim + ch];
                }
            }
            staged.live.ple.resize(ple_strata.size() * sizeof(float));
            std::memcpy(staged.live.ple.data(), ple_strata.data(), staged.live.ple.size());
        }
    }

    staged.live.tails.resize(tails_all.size() * sizeof(float));
    if (!tails_all.empty()) std::memcpy(staged.live.tails.data(), tails_all.data(), staged.live.tails.size());
    staged.live.dead.resize(dead_all.size() * sizeof(float));
    if (!dead_all.empty()) std::memcpy(staged.live.dead.data(), dead_all.data(), staged.live.dead.size());
    staged.live.block_pos.resize(block_pos_all.size() * sizeof(int32_t));
    if (!block_pos_all.empty()) {
        std::memcpy(staged.live.block_pos.data(), block_pos_all.data(), staged.live.block_pos.size());
    }

    // Atomic commit.
    out_conv = std::move(staged);
    out_meta = std::move(meta);
    return MongrelKvStatus::Ok;
}

MongrelKvStatus mongrelkv_saved_conversation_to_mhsp(const SavedConversation& conv,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     uint8_t kv_type,
                                                     int recurrent_quant,
                                                     const uint8_t model_fp[32],
                                                     const uint8_t tokenizer_fp[32],
                                                     const uint8_t adapter_fp[32],
                                                     const std::vector<float>& last_h_nextn,
                                                     std::vector<uint8_t>& out_mhsp,
                                                     std::string& err) {
    err.clear();
    out_mhsp.clear();

    if (conv.live.ids.empty() || geom.gdn_hk == 0 || (geom.gdn_hv % geom.gdn_hk) != 0) {
        err = "invalid SavedConversation or HybridGeometry for MHSP export";
        return MongrelKvStatus::InvalidRequest;
    }
    if (kv_type != MK_HYBRID_KV_F16 && kv_type != MK_HYBRID_KV_Q8_0) {
        err = "MHSP kv_type must be F16 (0) or Q8_0 (1)";
        return MongrelKvStatus::InvalidRequest;
    }
    mk_hybrid_recurrent_quant_t rquant = MK_RECURRENT_FP32;
    if (recurrent_quant == 1) rquant = MK_RECURRENT_INT8_G32;
    else if (recurrent_quant == 2) rquant = MK_RECURRENT_BF16;
    else if (recurrent_quant != 0) {
        err = "MHSP recurrent_quant must be 0 (FP32), 1 (Int8Group32), or 2 (BF16)";
        return MongrelKvStatus::InvalidRequest;
    }

    const uint32_t n_pos = static_cast<uint32_t>(conv.live.ids.size());
    const uint32_t vpk = geom.gdn_hv / geom.gdn_hk;
    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
    const size_t gdn_layer_floats = gdn_state_elems + gdn_conv_elems;
    if (conv.live.gdn.size() != static_cast<size_t>(geom.n_gdn) * gdn_layer_floats * sizeof(float)) {
        err = "SavedConversation gdn byte length does not match HybridGeometry";
        return MongrelKvStatus::InvalidRequest;
    }
    const size_t expected_kv = static_cast<size_t>(geom.n_qsa) + (opts.has_mtp ? 1u : 0u);
    if (conv.kv.size() < geom.n_qsa || conv.kv.size() > expected_kv) {
        err = "SavedConversation kv layer count does not match HybridGeometry";
        return MongrelKvStatus::InvalidRequest;
    }

    std::vector<float> gdn_packed(static_cast<size_t>(geom.n_gdn) * gdn_layer_floats);
    if (!gdn_packed.empty()) {
        std::memcpy(gdn_packed.data(), conv.live.gdn.data(), conv.live.gdn.size());
    }

    // Recompute prefix_token_sha256 from conv.live.ids.
    std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
    for (uint32_t i = 0; i < n_pos; ++i) {
        const uint32_t v = static_cast<uint32_t>(conv.live.ids[i]);
        tok_le[i * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
        tok_le[i * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        tok_le[i * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        tok_le[i * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    mk_mhsp_page_t mp{};
    mp.envelope.version = (rquant == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
    mp.envelope.flags = 0u;
    mp.envelope.n_pos = n_pos;
    mp.envelope.tmax = n_pos;
    std::memcpy(mp.envelope.model_fingerprint, model_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.tokenizer_fingerprint, tokenizer_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.adapter_fingerprint, adapter_fp, MK_SHA256_BYTES);
    mk_sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);

    const uint32_t ple_hist_cfg = geom.ple_hist
        ? geom.ple_hist
        : ((opts.ple_conv_k > 1u && opts.ple_ngram > 0u) ? ((opts.ple_conv_k - 1u) * opts.ple_ngram) : 9u);
    uint32_t ple_conv_k_out = 1u;
    uint32_t ple_ngram_out = 0u;
    uint32_t hc_out = 1u;
    if (!last_h_nextn.empty() && geom.d_embed > 0 && (last_h_nextn.size() % geom.d_embed) == 0) {
        hc_out = static_cast<uint32_t>(last_h_nextn.size() / geom.d_embed);
    }
    if (!conv.live.ple.empty()) {
        if ((conv.live.ple.size() % sizeof(float)) != 0 || ple_hist_cfg == 0u || geom.d_embed == 0u) {
            err = "invalid SavedConversation ple buffer size";
            return MongrelKvStatus::InvalidRequest;
        }
        const size_t total = conv.live.ple.size() / sizeof(float);
        if ((total % ple_hist_cfg) != 0) {
            err = "SavedConversation ple element count not divisible by ple_hist";
            return MongrelKvStatus::InvalidRequest;
        }
        const size_t hc_dim = total / ple_hist_cfg;
        if (opts.ple_hc_dim > 0 && hc_dim != opts.ple_hc_dim) {
            err = "SavedConversation ple hc_dim does not match opts.ple_hc_dim";
            return MongrelKvStatus::InvalidRequest;
        }
        if ((hc_dim % geom.d_embed) != 0) {
            err = "SavedConversation ple hc_dim is not a multiple of d_embed";
            return MongrelKvStatus::InvalidRequest;
        }
        hc_out = static_cast<uint32_t>(hc_dim / geom.d_embed);
        if (opts.ple_conv_k > 1u && opts.ple_ngram > 0u) {
            if (static_cast<uint64_t>(opts.ple_conv_k - 1u) * static_cast<uint64_t>(opts.ple_ngram) != ple_hist_cfg) {
                err = "opts.ple_conv_k and opts.ple_ngram inconsistent with ple_hist";
                return MongrelKvStatus::InvalidRequest;
            }
            ple_conv_k_out = opts.ple_conv_k;
            ple_ngram_out = opts.ple_ngram;
        } else if ((ple_hist_cfg % 3u) == 0u) {
            ple_ngram_out = 3u;
            ple_conv_k_out = (ple_hist_cfg / 3u) + 1u;
        } else {
            ple_ngram_out = 1u;
            ple_conv_k_out = ple_hist_cfg + 1u;
        }
    }

    mp.header.hidden = geom.d_embed;
    mp.header.n_layers = geom.n_layers;
    mp.header.n_qsa = geom.n_qsa;
    mp.header.n_gdn = geom.n_gdn;
    mp.header.n_kv_heads = geom.qsa_kv_heads;
    mp.header.head_dim = geom.qsa_head_dim;
    mp.header.idx_hd = geom.idx_dim;
    mp.header.idx_kpool = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    mp.header.ple_index = conv.live.ple.empty() ? 0u : 1u;
    mp.header.hc = hc_out;
    mp.header.gdn_nk = geom.gdn_hk;
    mp.header.gdn_nv = geom.gdn_hv;
    mp.header.gdn_dk = geom.gdn_dk;
    mp.header.gdn_dv = geom.gdn_dv;
    mp.header.gdn_dconv = geom.conv_hist + 1u;
    mp.header.ple_conv_k = ple_conv_k_out;
    mp.header.ple_ngram = ple_ngram_out;
    mp.header.vocab = geom.vocab ? geom.vocab : 151936u;
    mp.header.kv_type = kv_type;
    mp.header.has_mtp = (opts.has_mtp && conv.kv.size() == geom.n_qsa + 1u) ? 1u : 0u;
    mp.header.enable_thinking = 0u;

    // Backing buffers for layer rows (kept alive until mk_mhsp_encode returns).
    std::vector<std::vector<float>> gdn_s_bufs(geom.n_gdn);
    std::vector<std::vector<float>> gdn_c_bufs(geom.n_gdn);
    std::vector<std::vector<uint8_t>> kv_k_bufs(conv.kv.size());
    std::vector<std::vector<uint8_t>> kv_v_bufs(conv.kv.size());
    std::vector<std::vector<float>> ring_bufs(geom.n_qsa);
    std::vector<std::vector<float>> pool_bufs(geom.n_qsa);

    const uint32_t block = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    const uint32_t idx_dim = geom.idx_dim;
    const size_t tail_layer_floats = static_cast<size_t>(block - 1u) * idx_dim;
    std::vector<float> tails_all(conv.live.tails.size() / sizeof(float));
    if (!tails_all.empty()) std::memcpy(tails_all.data(), conv.live.tails.data(), conv.live.tails.size());
    std::vector<float> dead_all(conv.live.dead.size() / sizeof(float));
    if (!dead_all.empty()) std::memcpy(dead_all.data(), conv.live.dead.data(), conv.live.dead.size());

    auto unpack_strata_paged_kv_to_mhsp = [&](const ConversationKv& ckv,
                                              std::vector<uint8_t>& out_k,
                                              std::vector<uint8_t>& out_v) -> bool {
        const uint32_t kh = geom.qsa_kv_heads;
        const uint32_t hd = geom.qsa_head_dim;
        const int64_t ps = ckv.page_size > 0 ? ckv.page_size : opts.kv_page_size;
        if (ps <= 0 || ckv.cells < static_cast<int64_t>(n_pos)) {
            err = "SavedConversation QSA K/V page_size or cells invalid";
            return false;
        }
        std::vector<uint8_t> raw_k, raw_v;
        if (!read_conv_buf(ckv.k, raw_k) || !read_conv_buf(ckv.v, raw_v) || raw_k.size() != raw_v.size()) {
            err = "failed reading SavedConversation QSA K/V buffers";
            return false;
        }
        const size_t total = static_cast<size_t>(n_pos) * kh * hd;
        std::vector<float> kf(total, 0.0f), vf(total, 0.0f);
        if (ckv.format == 0) {
            const size_t need = static_cast<size_t>(ckv.cells) * kh * hd * sizeof(uint16_t);
            if (raw_k.size() != need) {
                err = "SavedConversation FP16 K/V buffer size mismatch";
                return false;
            }
            const auto* kp = reinterpret_cast<const uint16_t*>(raw_k.data());
            const auto* vp = reinterpret_cast<const uint16_t*>(raw_v.data());
            if (kv_type == MK_HYBRID_KV_F16) {
                out_k.resize(total * 2u);
                out_v.resize(total * 2u);
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                    const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const uint16_t hk = kp[row * hd + d];
                            const uint16_t hv = vp[row * hd + d];
                            out_k[(dbase + d) * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                            out_k[(dbase + d) * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                            out_v[(dbase + d) * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                            out_v[(dbase + d) * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                        }
                    }
                }
                return true;
            }
            for (uint32_t pos = 0; pos < n_pos; ++pos) {
                const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                    const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                    for (uint32_t d = 0; d < hd; ++d) {
                        kf[dbase + d] = f16_bits_to_f32(kp[row * hd + d]);
                        vf[dbase + d] = f16_bits_to_f32(vp[row * hd + d]);
                    }
                }
            }
        } else if (ckv.format == 1) {
            if ((hd % 64u) != 0u) {
                err = "SavedConversation INT8 K/V requires head_dim divisible by 64";
                return false;
            }
            std::vector<uint8_t> raw_ks, raw_vs;
            const uint32_t groups = hd / 64u;
            const size_t need_q = static_cast<size_t>(ckv.cells) * kh * hd;
            const size_t need_s = static_cast<size_t>(ckv.cells) * kh * groups * sizeof(uint16_t);
            if (raw_k.size() != need_q || !read_conv_buf(ckv.k_scale, raw_ks) ||
                !read_conv_buf(ckv.v_scale, raw_vs) || raw_ks.size() != need_s || raw_vs.size() != need_s) {
                err = "SavedConversation INT8 K/V or scale buffer size mismatch";
                return false;
            }
            const auto* kq = reinterpret_cast<const int8_t*>(raw_k.data());
            const auto* vq = reinterpret_cast<const int8_t*>(raw_v.data());
            const auto* ks = reinterpret_cast<const uint16_t*>(raw_ks.data());
            const auto* vs = reinterpret_cast<const uint16_t*>(raw_vs.data());
            for (uint32_t pos = 0; pos < n_pos; ++pos) {
                const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                    const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                    for (uint32_t g = 0; g < groups; ++g) {
                        const float sk = f16_bits_to_f32(ks[row * groups + g]);
                        const float sv = f16_bits_to_f32(vs[row * groups + g]);
                        for (uint32_t t = 0; t < 64u; ++t) {
                            kf[dbase + g * 64u + t] = sk * static_cast<float>(kq[row * hd + g * 64u + t]);
                            vf[dbase + g * 64u + t] = sv * static_cast<float>(vq[row * hd + g * 64u + t]);
                        }
                    }
                }
            }
        } else {
            err = "unsupported SavedConversation K/V format for MHSP export";
            return false;
        }

        if (kv_type == MK_HYBRID_KV_F16) {
            out_k.resize(total * 2u);
            out_v.resize(total * 2u);
            for (size_t i = 0; i < total; ++i) {
                const uint16_t hk = f32_to_f16_bits(kf[i]);
                const uint16_t hv = f32_to_f16_bits(vf[i]);
                out_k[i * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                out_k[i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                out_v[i * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                out_v[i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
            }
            return true;
        }
        // Encode linear FP32 -> ggml Q8_0 (32-element blocks, 34 bytes/block).
        if ((hd % 32u) != 0u) {
            err = "MHSP Q8_0 export requires head_dim divisible by 32";
            return false;
        }
        const size_t n_blocks = total / 32u;
        out_k.resize(n_blocks * 34u);
        out_v.resize(n_blocks * 34u);
        auto enc_q8_0 = [](const float* src, uint8_t* dst) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) amax = std::fmax(amax, std::fabs(src[j]));
            const uint16_t sh = f32_to_f16_bits(amax / 127.0f);
            dst[0] = static_cast<uint8_t>(sh & 0xFFu);
            dst[1] = static_cast<uint8_t>(sh >> 8);
            const float sf = f16_bits_to_f32(sh);
            for (size_t j = 0; j < 32u; ++j) {
                int q = 0;
                if (sf > 0.0f) {
                    const long r = std::lrintf(src[j] / sf);
                    q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                }
                dst[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        };
        for (size_t b = 0; b < n_blocks; ++b) {
            enc_q8_0(&kf[b * 32u], &out_k[b * 34u]);
            enc_q8_0(&vf[b * 32u], &out_v[b * 34u]);
        }
        return true;
    };

    const uint32_t qsa_interval = geom.qsa_interval ? geom.qsa_interval : 4u;
    std::vector<mk_mhsp_layer_t> rows;
    rows.reserve(geom.n_layers + (conv.kv.size() > geom.n_qsa ? 1u : 0u));

    uint32_t gdn_i = 0;
    uint32_t qsa_i = 0;
    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        const bool is_qsa = ((l + 1u) % qsa_interval == 0u) && (qsa_i < geom.n_qsa);
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(l);
        if (!is_qsa && gdn_i < geom.n_gdn) {
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
            lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            const float* src_layer = gdn_packed.data() + static_cast<size_t>(gdn_i) * gdn_layer_floats;
            const float* s_src = src_layer;
            const float* c_src = src_layer + gdn_state_elems;
            gdn_s_bufs[gdn_i].assign(gdn_state_elems, 0.0f);
            gdn_c_bufs[gdn_i].assign(gdn_conv_elems, 0.0f);
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t mhsp_vh = qh * vpk + v;
                    const uint32_t src_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    float* dst_head = gdn_s_bufs[gdn_i].data() + static_cast<size_t>(mhsp_vh) * geom.gdn_dk * geom.gdn_dv;
                    for (uint32_t dk = 0; dk < geom.gdn_dk; ++dk) {
                        for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                            const size_t src_idx = opts.gdn_state_row_head_col
                                ? ((static_cast<size_t>(dk) * geom.gdn_hv + src_vh) * geom.gdn_dv + dv)
                                : ((static_cast<size_t>(src_vh) * geom.gdn_dk + dk) * geom.gdn_dv + dv);
                            dst_head[static_cast<size_t>(dv) * geom.gdn_dk + dk] = s_src[src_idx];
                        }
                    }
                }
            }
            const uint32_t qk_ch = 2u * geom.gdn_hk * geom.gdn_dk;
            for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                    gdn_c_bufs[gdn_i][static_cast<size_t>(t) * geom.conv_channels + ch] =
                        c_src[static_cast<size_t>(ch) * geom.conv_hist + t];
                }
            }
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t mhsp_vh = qh * vpk + v;
                    const uint32_t src_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                        const uint32_t mhsp_ch = qk_ch + mhsp_vh * geom.gdn_dv + dv;
                        const uint32_t src_ch = qk_ch + src_vh * geom.gdn_dv + dv;
                        for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                            gdn_c_bufs[gdn_i][static_cast<size_t>(t) * geom.conv_channels + mhsp_ch] =
                                c_src[static_cast<size_t>(src_ch) * geom.conv_hist + t];
                        }
                    }
                }
            }
            lr.gdn_state = gdn_s_bufs[gdn_i].data();
            lr.gdn_state_len = gdn_state_elems;
            lr.gdn_conv_state = gdn_c_bufs[gdn_i].data();
            lr.gdn_conv_len = gdn_conv_elems;
            ++gdn_i;
        } else {
            const ConversationKv& ckv = conv.kv[qsa_i];
            if (!unpack_strata_paged_kv_to_mhsp(ckv, kv_k_bufs[qsa_i], kv_v_bufs[qsa_i])) {
                return MongrelKvStatus::InvalidRequest;
            }
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
            lr.row.presence = MK_MHSP_PRESENCE_KV;
            lr.k_bytes = kv_k_bufs[qsa_i].data();
            lr.v_bytes = kv_v_bufs[qsa_i].data();
            lr.kv_bytes_len = kv_k_bufs[qsa_i].size();

            if (idx_dim > 0 && tails_all.size() >= static_cast<size_t>(qsa_i + 1u) * tail_layer_floats) {
                lr.row.presence |= MK_MHSP_PRESENCE_INDEXER;
                const uint32_t n_complete = n_pos / block;
                lr.row.pool_stride = block;
                lr.row.n_pool = n_complete;
                std::vector<uint8_t> pbytes;
                const bool have_pooled = (n_complete > 0u && ckv.pooled.size() > 0 &&
                                          ckv.pooled_rows >= static_cast<int64_t>(n_complete) &&
                                          read_conv_buf(ckv.pooled, pbytes) &&
                                          pbytes.size() >= static_cast<size_t>(n_complete) * idx_dim * sizeof(float));
                if (have_pooled) {
                    pool_bufs[qsa_i].resize(static_cast<size_t>(n_complete) * idx_dim);
                    std::memcpy(pool_bufs[qsa_i].data(), pbytes.data(), pool_bufs[qsa_i].size() * sizeof(float));
                    lr.indexer_pooled_keys = pool_bufs[qsa_i].data();
                    lr.indexer_pooled_len = pool_bufs[qsa_i].size();
                } else if (n_complete > 0u) {
                    pool_bufs[qsa_i].assign(static_cast<size_t>(n_complete) * idx_dim, 0.0f);
                    lr.indexer_pooled_keys = pool_bufs[qsa_i].data();
                    lr.indexer_pooled_len = pool_bufs[qsa_i].size();
                }
                ring_bufs[qsa_i].assign(static_cast<size_t>(kQwen4IdxRingLen) * idx_dim, 0.0f);
                const uint32_t rem = n_pos % block;
                const uint32_t tail_start = (n_pos / block) * block;
                const float* tsrc = tails_all.data() + static_cast<size_t>(qsa_i) * tail_layer_floats;
                for (uint32_t r = 0; r < rem; ++r) {
                    const uint32_t slot = (tail_start + r) & (kQwen4IdxRingLen - 1u);
                    std::memcpy(ring_bufs[qsa_i].data() + static_cast<size_t>(slot) * idx_dim,
                                tsrc + static_cast<size_t>(r) * idx_dim, idx_dim * sizeof(float));
                }
                if (n_pos <= kQwen4IdxRingLen && dead_all.size() >= static_cast<size_t>(qsa_i + 1u) * idx_dim &&
                    (tail_start > 0 || rem == 0)) {
                    std::memcpy(ring_bufs[qsa_i].data(),
                                dead_all.data() + static_cast<size_t>(qsa_i) * idx_dim, idx_dim * sizeof(float));
                }
                lr.indexer_ring = ring_bufs[qsa_i].data();
                lr.indexer_ring_len = ring_bufs[qsa_i].size();
            } else {
                lr.row.pool_stride = 1u;
                lr.row.n_pool = n_pos;
            }
            ++qsa_i;
        }
        rows.push_back(lr);
    }

    if (opts.has_mtp && conv.kv.size() == geom.n_qsa + 1u) {
        const size_t di = geom.n_qsa;
        if (!unpack_strata_paged_kv_to_mhsp(conv.kv[di], kv_k_bufs[di], kv_v_bufs[di])) {
            return MongrelKvStatus::InvalidRequest;
        }
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(geom.n_layers);
        lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        lr.row.presence = MK_MHSP_PRESENCE_KV;
        lr.row.pool_stride = 1u;
        lr.row.n_pool = n_pos;
        lr.k_bytes = kv_k_bufs[di].data();
        lr.v_bytes = kv_v_bufs[di].data();
        lr.kv_bytes_len = kv_k_bufs[di].size();
        rows.push_back(lr);
    }

    // Transpose PLE conv back from Strata [hc_dim, ple_hist] -> MHSP [ple_hist, hc_dim].
    std::vector<float> ple_mhsp;
    if (!conv.live.ple.empty()) {
        const uint32_t ple_hist = ple_hist_cfg;
        const size_t total = conv.live.ple.size() / sizeof(float);
        const uint32_t hc_dim = static_cast<uint32_t>(total / ple_hist);
        std::vector<float> ple_src(total);
        std::memcpy(ple_src.data(), conv.live.ple.data(), conv.live.ple.size());
        ple_mhsp.assign(total, 0.0f);
        for (uint32_t ch = 0; ch < hc_dim; ++ch) {
            for (uint32_t r = 0; r < ple_hist; ++r) {
                ple_mhsp[static_cast<size_t>(r) * hc_dim + ch] = ple_src[static_cast<size_t>(ch) * ple_hist + r];
            }
        }
    }

    std::vector<float> last_h = last_h_nextn;
    if (last_h.empty()) last_h.assign(static_cast<size_t>(hc_out) * geom.d_embed, 0.0f);

    mp.layers = rows.data();
    mp.n_layer_rows = rows.size();
    mp.ple_conv = ple_mhsp.empty() ? nullptr : ple_mhsp.data();
    mp.ple_conv_len = ple_mhsp.size();
    mp.tok_hist = const_cast<int32_t*>(conv.live.ids.data());
    mp.tok_hist_len = conv.live.ids.size();
    mp.last_h_nextn = last_h.data();
    mp.last_h_nextn_len = last_h.size();

    MkBufGuard encoded;
    size_t encoded_len = 0;
    const mk_status_t est = mk_mhsp_encode(&mp, rquant, &encoded.ptr, &encoded_len);
    if (est != MK_OK) {
        err = std::string("mk_mhsp_encode failed: ") + mk_status_str(est);
        return map_mk_status(est);
    }
    out_mhsp.assign(encoded.ptr, encoded.ptr + encoded_len);
    return MongrelKvStatus::Ok;
}

}  // namespace strata::core
