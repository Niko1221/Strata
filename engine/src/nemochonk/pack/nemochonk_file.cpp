// =============================================================================
// engine/src/nemochonk/nemochonk_file.cpp
//
// `.strata v1.2` & multi-part pack container reader, ZSTD Section 0 manifest
// decoder, Section 5 `"STCHK31\0"` golden self-check verifier, Section 3/4
// expert slab reader, and `--gpu-plan` dry-run memory planner.
// =============================================================================

#include "strata/nemochonk/nemochonk_file.hpp"

#include "zstd.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct NemoChonkPackReader::PartFile {
    std::FILE*          fp        = nullptr;
    uint64_t            file_size = 0;
    StrataFileHeaderV12 hdr{};
    mutable std::mutex  io_mu;

    ~PartFile() {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
    }
};

namespace {

uint64_t query_file_size(std::FILE* fp) noexcept {
    if (!fp) {
        return 0;
    }
#if defined(_WIN32)
    const __int64 cur = _ftelli64(fp);
    if (cur < 0 || _fseeki64(fp, 0, SEEK_END) != 0) {
        return 0;
    }
    const __int64 end = _ftelli64(fp);
    _fseeki64(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0;
#else
    const off_t cur = ftello(fp);
    if (cur < 0 || fseeko(fp, 0, SEEK_END) != 0) {
        return 0;
    }
    const off_t end = ftello(fp);
    fseeko(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0;
#endif
}

bool read_part_exact(
    std::FILE*   fp,
    std::mutex&  mu,
    uint64_t     offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) {
    if (!fp) {
        err = "Part file handle is null";
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
#if defined(__unix__) || defined(__APPLE__)
    (void)mu;
    const int fd = fileno(fp);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "pread failed at offset " + std::to_string(offset + done) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "Unexpected EOF reading .strata file at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    std::lock_guard<std::mutex> lk(mu);
#if defined(_WIN32)
    if (_fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) != 0) {
#else
    if (fseeko(fp, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
        err = "Seek failed at offset " + std::to_string(offset);
        return false;
    }
    if (std::fread(dst, 1, bytes, fp) != bytes) {
        err = "Short read at offset " + std::to_string(offset) + " (" + std::to_string(bytes) + " B)";
        return false;
    }
    return true;
#endif
}

bool validate_header_frame(
    const StrataFileHeaderV12& hdr,
    uint64_t                   file_size,
    const std::string&         path,
    std::string&               err
) {
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        err = "Invalid .strata magic in '" + path + "' (expected STRATA\\0\\x01)";
        return false;
    }
    if (hdr.num_sections != 6u) {
        err = "Unexpected .strata num_sections=" + std::to_string(hdr.num_sections) + " in '" + path + "'";
        return false;
    }
    if (hdr.tile_layout_id >= 4096u) {
        err = "Unsupported .strata header layout (expected 16 KiB v1.2 table at 0x20) in '" + path + "'";
        return false;
    }

    struct Range {
        uint64_t off;
        uint64_t end;
        uint32_t id;
    };
    std::vector<Range> ranges;
    ranges.reserve(6);

    for (uint32_t s = 0; s < 6u; ++s) {
        const StrataSectionEntryV12& sec = hdr.sections[s];
        if (sec.section_id != s) {
            err = "Section entry " + std::to_string(s) + " has mismatched section_id=" +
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
            sec.file_offset + sec.byte_length < sec.file_offset) {
            err = "Section " + std::to_string(s) + " has invalid offset/length in '" + path + "'";
            return false;
        }
        if (file_size != 0ull && sec.file_offset + sec.byte_length > file_size) {
            err = "Truncated .strata file '" + path + "': section " + std::to_string(s) +
                  " ends at " + std::to_string(sec.file_offset + sec.byte_length) +
                  " beyond file size " + std::to_string(file_size);
            return false;
        }
        ranges.push_back(Range{sec.file_offset, sec.file_offset + sec.byte_length, s});
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.off < b.off;
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].off < ranges[i - 1].end) {
            err = "Sections " + std::to_string(ranges[i - 1].id) + " and " +
                  std::to_string(ranges[i].id) + " overlap in '" + path + "'";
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
    while (pos > 0 && std::isdigit(static_cast<unsigned char>(path[pos - 1])) != 0) {
        --pos;
    }
    if (pos == digits_end || pos == 0 || path[pos - 1] != '-') {
        return false;
    }
    const int width = static_cast<int>(digits_end - pos);
    if (width < 2 || width > 6) {
        return false;
    }
    const uint64_t val = std::strtoull(path.substr(pos, static_cast<size_t>(width)).c_str(), nullptr, 10);
    if (val == 0 || val > 65535ull) {
        return false;
    }
    prefix_out      = path.substr(0, pos);
    part_num_out    = static_cast<uint32_t>(val);
    digit_width_out = width;
    return true;
}

std::string format_part_path(const std::string& prefix, uint32_t part_num, int width) {
    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%0*u", width, part_num);
    return prefix + buf + ".strata";
}

// -----------------------------------------------------------------------------
// Lightweight Self-Contained JSON DOM Parser for Section 0 Manifest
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
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type != Num) return def;
        return is_int ? i64 : static_cast<int64_t>(num);
    }
    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (type != Num) return def;
        const int64_t v = as_i64(0);
        return (v >= 0) ? static_cast<uint64_t>(v) : def;
    }
    double as_f64(double def = 0.0) const noexcept { return (type == Num) ? num : def; }
    bool as_bool(bool def = false) const noexcept {
        if (type == Bool) return b;
        if (type == Num) return as_i64(0) != 0;
        return def;
    }
    const std::string& as_str() const noexcept { return s; }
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
        throw std::runtime_error(std::string("Manifest JSON parse error: ") + msg);
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= e_) {
            fail("unexpected EOF");
        }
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
        if (p_ == start) {
            fail("bad number");
        }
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
        ++p_; // skip opening '"'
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
                        uint32_t cp = static_cast<uint32_t>(std::strtoul(std::string(p_, 4).c_str(), nullptr, 16));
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
        if (p_ >= e_) {
            fail("unterminated string");
        }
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
            fail("expected ',' or ']' in array");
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
            if (p_ >= e_ || *p_ != '"') {
                fail("expected object key");
            }
            std::string key = parse_string();
            skip_ws();
            if (p_ >= e_ || *p_ != ':') {
                fail("expected ':' in object");
            }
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
            fail("expected ',' or '}' in object");
        }
        return v;
    }
};

uint8_t parse_codec_id_from_obj(const JsonValue& obj) noexcept {
    if (const JsonValue* cid = obj.get("code_id")) {
        if (cid->type == JsonValue::Num) {
            return static_cast<uint8_t>(cid->as_u64(CODEC_NONE));
        }
    }
    const JsonValue* fmt = obj.get("format");
    if (!fmt) fmt = obj.get("dtype");
    if (!fmt) fmt = obj.get("codec");
    if (!fmt || fmt->type != JsonValue::Str) {
        return CODEC_NONE;
    }
    const std::string& s = fmt->as_str();
    if (s == "MXFP4" || s == "mxfp4")     return CODEC_MXFP4;
    if (s == "S2_E8P" || s == "s2_e8p")   return CODEC_S2_E8P;
    if (s == "S1_5" || s == "S1.5")       return CODEC_S1_5;
    if (s == "S2_K" || s == "s2_k")       return CODEC_S2_K;
    if (s == "S3_K" || s == "s3_k")       return CODEC_S3_K;
    if (s == "S4_K" || s == "s4_k")       return CODEC_S4_K;
    if (s == "S5_K" || s == "s5_k")       return CODEC_S5_K;
    if (s == "S6_K" || s == "s6_k")       return CODEC_S6_K;
    if (s == "S8_K" || s == "s8_k")       return CODEC_S8_K;
    if (s == "BF16" || s == "bf16")       return CODEC_BF16;
    if (s == "F32" || s == "f32")         return CODEC_F32;
    if (s == "I32" || s == "i32")         return CODEC_I32;
    if (s == "I16" || s == "i16")         return CODEC_I16;
    if (s == "U16" || s == "u16" || s == "F16" || s == "fp16") return CODEC_U16;
    if (s == "U8" || s == "u8" || s == "I8" || s == "i8")     return CODEC_U8;
    return CODEC_NONE;
}

void parse_shape_full(const JsonValue* shp, std::vector<uint64_t>& out) {
    out.clear();
    if (!shp || shp->type != JsonValue::Arr) {
        return;
    }
    out.reserve(shp->a.size());
    for (const auto& d : shp->a) {
        out.push_back(d.as_u64(0));
    }
}

// Splits `layers.<lid>.<suffix>` / `model.layers.<lid>.<suffix>` / `mtp_layers.<lid>.<suffix>`.
// `stem_out` is "layers" or "mtp_layers" (the `model.` prefix is dropped).
bool split_layer_tensor_name(
    const std::string& name,
    std::string&       stem_out,
    uint32_t&          lid_out,
    std::string&       suffix_out
) {
    std::string n = name;
    if (n.rfind("model.", 0) == 0) {
        n = n.substr(6u);
    }
    size_t pos = 0;
    if (n.rfind("layers.", 0) == 0) {
        stem_out = "layers";
        pos = 7u;
    } else if (n.rfind("mtp_layers.", 0) == 0) {
        stem_out = "mtp_layers";
        pos = 11u;
    } else {
        return false;
    }
    const size_t dot = n.find('.', pos);
    if (dot == std::string::npos || dot == pos || dot - pos > 6u) {
        return false;
    }
    uint32_t lid = 0;
    for (size_t i = pos; i < dot; ++i) {
        if (n[i] < '0' || n[i] > '9') {
            return false;
        }
        lid = lid * 10u + static_cast<uint32_t>(n[i] - '0');
    }
    lid_out    = lid;
    suffix_out = n.substr(dot + 1u);
    return true;
}

struct RealTrunkCensus {
    uint32_t n_gdp     = 0;
    uint32_t n_dsa     = 0;
    uint32_t n_dense   = 0;
    uint32_t n_moe     = 0; // count of `router_biases` tensors (any stem)
    uint32_t n_experts = 0; // router_biases length
    std::vector<uint32_t> gdp_lids, dsa_lids, dense_lids, moe_lids, all_lids;
};

// Fills ModelConfig defaults from the real pack's trunk tensor names and shapes. The real
// manifests carry no `vocab_size` / `dim` / head counts: they follow from the tensors
// (tok_embeddings [V, D], decay.A_log [H], w_conv1d [C, K], wq/wk, indexer, ffn, experts).
// Manifest keys, when present, still override these values afterwards.
RealTrunkCensus infer_config_from_trunk(const std::vector<TrunkTensorMeta>& trunk, ModelConfig& cfg) {
    RealTrunkCensus c{};
    const TrunkTensorMeta* emb = nullptr;
    const TrunkTensorMeta* out = nullptr;
    uint64_t dsa_q_rows = 0;
    auto add_lid = [](std::vector<uint32_t>& v, uint32_t lid) {
        if (std::find(v.begin(), v.end(), lid) == v.end()) v.push_back(lid);
    };
    for (const auto& t : trunk) {
        std::string nm = t.name;
        if (nm.rfind("model.", 0) == 0) nm = nm.substr(6u);
        if (nm == "tok_embeddings.weight" && t.shape.size() == 2u) { emb = &t; continue; }
        if (nm == "output.weight" && t.shape.size() == 2u) { out = &t; continue; }
        std::string stem, suffix;
        uint32_t lid = 0;
        if (!split_layer_tensor_name(t.name, stem, lid, suffix)) continue;
        const uint64_t d0 = t.shape.empty() ? 0ull : t.shape[0];
        const uint64_t d1 = t.shape.size() >= 2u ? t.shape[1] : 0ull;
        if (suffix == "router_biases") {
            ++c.n_moe;
            c.n_experts = static_cast<uint32_t>(d0);
            if (stem == "layers") add_lid(c.moe_lids, lid);
        }
        if (stem != "layers") continue;
        add_lid(c.all_lids, lid);
        if (suffix == "attention.w_gdp_in.weight") { ++c.n_gdp; add_lid(c.gdp_lids, lid); }
        else if (suffix == "attention.decay.A_log" && d0 > 0) { cfg.gdp_heads = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.w_conv1d.weight" && d1 > 0) { cfg.gdp_conv_kernel = static_cast<uint32_t>(d1); }
        else if (suffix == "attention.wq.weight") { ++c.n_dsa; add_lid(c.dsa_lids, lid); dsa_q_rows = d0; }
        else if (suffix == "attention.wk.weight" && d0 > 0) { cfg.dsa_head_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.indexer.wk.weight" && d0 > 0) { cfg.dsa_idx_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.indexer.weights_proj.weight" && d0 > 0) { cfg.dsa_idx_heads = static_cast<uint32_t>(d0); }
        else if (suffix == "ffn.ffn.w1.weight") { ++c.n_dense; add_lid(c.dense_lids, lid); if (d0 > 0) cfg.dense_hidden_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "shared_experts.w1.weight" && d0 > 0) { cfg.shared_hidden_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "routed_expert_down_proj.weight" && d0 > 0) { cfg.latent_dim = static_cast<uint32_t>(d0); }
    }
    if (!emb) emb = out;
    if (emb) {
        cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        cfg.dim        = static_cast<uint32_t>(emb->shape[1]);
    }
    if (c.n_dsa > 0u && cfg.dsa_head_dim > 0u && dsa_q_rows > 0u) {
        cfg.dsa_q_heads       = static_cast<uint32_t>(dsa_q_rows / cfg.dsa_head_dim);
        cfg.dsa_kv_latent_dim = 2u * cfg.dsa_head_dim;
    }
    if (c.n_gdp > 0u || c.n_dsa > 0u) {
        cfg.n_gdp_layers   = c.n_gdp;
        cfg.n_dsa_layers   = c.n_dsa;
        cfg.n_dense_layers = c.n_dense;
        cfg.n_logical_sublayers = c.n_gdp + c.n_dsa + c.n_dense + c.n_moe;
    }
    return c;
}

// Real-pack tensor suffix -> engine-internal suffix (see NemoChonkModelWeights::set_trunk_tensor).
const char* engine_suffix_for(const std::string& suffix, MixerKind mixer) noexcept {
    struct Map { const char* real; const char* eng; };
    static constexpr Map kCommon[] = {
        {"attention_norm.weight", "attn_norm"},
        {"ffn_norm.weight", "ffn_norm"},
        {"ffn.ffn.w1.weight", "dense.w1"},
        {"ffn.ffn.w2.weight", "dense.w2"},
        {"gate.weight", "moe.gate"},
        {"router_biases", "moe.router_biases"},
        {"routed_expert_down_proj.weight", "moe.down_proj"},
        {"routed_expert_up_proj.weight", "moe.up_proj"},
        {"shared_experts.w1.weight", "moe.shared_w1"},
        {"shared_experts.w2.weight", "moe.shared_w2"},
        {"shortcut_moe_pre_norm.weight", "moe.sc_pre_norm"},
    };
    static constexpr Map kGdp[] = {
        {"attention.w_gdp_in.weight", "gdp.w_in"},
        {"attention.w_conv1d.weight", "gdp.w_conv"},
        {"attention.decay.A_log", "gdp.A_log"},
        {"attention.decay.dt_bias", "gdp.dt_bias"},
        {"attention.o_norm.weight", "gdp.o_norm"},
        {"attention.wo.weight", "gdp.wo"},
    };
    static constexpr Map kDsa[] = {
        {"attention.wq.weight", "dsa.wq"},
        {"attention.wk.weight", "dsa.wk"},
        {"attention.wv.weight", "dsa.wv"},
        {"attention.wo.weight", "dsa.wo"},
        {"attention.indexer.wq_b.weight", "dsa.indexer.wq_b"},
        {"attention.indexer.wk.weight", "dsa.indexer.wk"},
        {"attention.indexer.weights_proj.weight", "dsa.indexer.w_proj"},
        {"attention.indexer.q_input_norm.weight", "dsa.indexer.q_norm_w"},
        {"attention.indexer.q_input_norm.bias", "dsa.indexer.q_norm_b"},
        {"attention.indexer.k_norm.weight", "dsa.indexer.k_norm_w"},
        {"attention.indexer.k_norm.bias", "dsa.indexer.k_norm_b"},
        {"attention.attn_sinks", "dsa.attn_sinks"},
    };
    for (const auto& m : kCommon) if (suffix == m.real) return m.eng;
    if (mixer == MixerKind::GdpP3) {
        for (const auto& m : kGdp) if (suffix == m.real) return m.eng;
    } else if (mixer == MixerKind::NopeDsaMqa) {
        for (const auto& m : kDsa) if (suffix == m.real) return m.eng;
    }
    return nullptr;
}

void parse_shape_dims(const JsonValue* shp, uint32_t& rows, uint32_t& cols) noexcept {
    rows = 0;
    cols = 0;
    if (!shp || shp->type != JsonValue::Arr || shp->a.empty()) {
        return;
    }
    if (shp->a.size() == 1u) {
        rows = 1u;
        cols = static_cast<uint32_t>(shp->a[0].as_u64(0));
        return;
    }
    uint64_t r = 1ull;
    for (size_t i = 0; i + 1u < shp->a.size(); ++i) {
        r *= shp->a[i].as_u64(1);
    }
    rows = static_cast<uint32_t>(r);
    cols = static_cast<uint32_t>(shp->a.back().as_u64(0));
}

bool extract_manifest_data(
    const std::string&                     json_text,
    ModelConfig&                           cfg,
    std::vector<TrunkTensorMeta>&          trunk_out,
    std::unordered_map<std::string, size_t>& trunk_idx_out,
    std::vector<Section2BlobMeta>&         sec2_out,
    std::unordered_map<std::string, size_t>& sec2_idx_out,
    bool&                                  explicit_moe_counts_out,
    std::string&                           err
) {
    try {
        const JsonValue root = JsonParser(json_text.data(), json_text.size()).parse();
        if (root.type != JsonValue::Obj) {
            err = "Section 0 manifest is not a JSON object";
            return false;
        }

        const JsonValue* mc       = root.get("model_config");
        const JsonValue* cfg_obj  = root.get("config");
        const JsonValue* text_cfg = (cfg_obj != nullptr) ? cfg_obj->get("text_config") : nullptr;

        auto find_key = [&](const char* k) -> const JsonValue* {
            if (mc)       { if (const JsonValue* v = mc->get(k)) return v; }
            if (text_cfg) { if (const JsonValue* v = text_cfg->get(k)) return v; }
            if (cfg_obj)  { if (const JsonValue* v = cfg_obj->get(k)) return v; }
            return root.get(k);
        };
        auto get_u32 = [&](const char* k1, const char* k2, uint32_t def) -> uint32_t {
            if (const JsonValue* v = find_key(k1)) return static_cast<uint32_t>(v->as_u64(def));
            if (k2) { if (const JsonValue* v = find_key(k2)) return static_cast<uint32_t>(v->as_u64(def)); }
            return def;
        };
        auto get_f32 = [&](const char* k1, const char* k2, float def) -> float {
            if (const JsonValue* v = find_key(k1)) return static_cast<float>(v->as_f64(def));
            if (k2) { if (const JsonValue* v = find_key(k2)) return static_cast<float>(v->as_f64(def)); }
            return def;
        };

        // Parse trunk_tensors first: the real manifests derive vocab/dim/head counts from them.
        trunk_out.clear();
        trunk_idx_out.clear();
        if (const JsonValue* tt = root.get("trunk_tensors")) {
            if (tt->type == JsonValue::Arr) {
                trunk_out.reserve(tt->a.size());
                for (const auto& item : tt->a) {
                    if (item.type != JsonValue::Obj) continue;
                    TrunkTensorMeta m{};
                    if (const JsonValue* nm = item.get("name")) m.name = nm->as_str();
                    if (const JsonValue* of = item.get("offset")) m.offset = of->as_u64(0);
                    if (const JsonValue* by = item.get("bytes")) m.bytes = by->as_u64(0);
                    parse_shape_dims(item.get("shape"), m.rows, m.cols);
                    parse_shape_full(item.get("shape"), m.shape);
                    m.code_id = parse_codec_id_from_obj(item);
                    if (const JsonValue* fw = item.get("fwht128")) m.fwht128 = fw->as_bool(false);
                    if (!m.name.empty()) {
                        trunk_idx_out[m.name] = trunk_out.size();
                        trunk_out.push_back(std::move(m));
                    }
                }
            }
        }
        const RealTrunkCensus census = infer_config_from_trunk(trunk_out, cfg);

        if (const JsonValue* v = find_key("arch")) {
            if (v->type == JsonValue::Str && !v->as_str().empty()) cfg.arch = v->as_str();
        } else if (const JsonValue* v2 = find_key("architecture")) {
            if (v2->type == JsonValue::Str && !v2->as_str().empty()) cfg.arch = v2->as_str();
        }

        cfg.dim                   = get_u32("dim", "hidden_size", cfg.dim);
        cfg.vocab_size            = get_u32("vocab_size", nullptr, cfg.vocab_size);
        cfg.tekken_special_tokens = get_u32("tekken_num_special_tokens", "tekken_special_tokens", cfg.tekken_special_tokens);
        cfg.max_context           = get_u32("max_position_embeddings", "max_context", cfg.max_context);
        cfg.n_logical_sublayers   = get_u32("n_layers_logical", "n_logical_sublayers", cfg.n_logical_sublayers);
        cfg.n_megatron_blocks     = get_u32("n_megatron_blocks", nullptr, cfg.n_megatron_blocks);

        cfg.n_gdp_layers      = get_u32("n_gdp_layers", nullptr, cfg.n_gdp_layers);
        cfg.gdp_heads         = get_u32("gdp_heads", nullptr, cfg.gdp_heads);
        cfg.gdp_dk            = get_u32("gdp_dk", nullptr, cfg.gdp_dk);
        cfg.gdp_dv            = get_u32("gdp_dv", nullptr, cfg.gdp_dv);
        cfg.gdp_householder_p = get_u32("gdp_householder_p", nullptr, cfg.gdp_householder_p);
        cfg.gdp_conv_kernel   = get_u32("gdp_conv_kernel", nullptr, cfg.gdp_conv_kernel);

        cfg.n_dsa_layers      = get_u32("n_dsa_layers", nullptr, cfg.n_dsa_layers);
        cfg.dsa_q_heads       = get_u32("dsa_q_heads", nullptr, cfg.dsa_q_heads);
        cfg.dsa_kv_heads      = get_u32("dsa_kv_heads", nullptr, cfg.dsa_kv_heads);
        cfg.dsa_head_dim      = get_u32("dsa_head_dim", nullptr, cfg.dsa_head_dim);
        cfg.dsa_kv_latent_dim = get_u32("dsa_kv_latent_dim", nullptr, cfg.dsa_kv_latent_dim);
        cfg.dsa_idx_heads     = get_u32("dsa_idx_heads", nullptr, cfg.dsa_idx_heads);
        cfg.dsa_idx_dim       = get_u32("dsa_idx_dim", nullptr, cfg.dsa_idx_dim);
        cfg.dsa_topk          = get_u32("dsa_topk", nullptr, cfg.dsa_topk);
        if (const JsonValue* v = find_key("nope")) {
            if (v->type == JsonValue::Bool) cfg.nope = v->b;
            else if (v->type == JsonValue::Str) cfg.nope = (v->as_str() == "nope" || v->as_str() == "true");
        }

        cfg.n_dense_layers    = get_u32("n_dense_layers", nullptr, cfg.n_dense_layers);
        cfg.dense_hidden_dim  = get_u32("dense_hidden_dim", "intermediate_size", cfg.dense_hidden_dim);

        explicit_moe_counts_out = false;
        if (const JsonValue* v = find_key("n_moe_layers")) {
            cfg.n_moe_layers = static_cast<uint32_t>(v->as_u64(cfg.n_moe_layers));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v2 = find_key("num_moe_layers")) {
            cfg.n_moe_layers = static_cast<uint32_t>(v2->as_u64(cfg.n_moe_layers));
            explicit_moe_counts_out = true;
        } else if (census.n_moe > 0u) {
            // Real DMTP5 pack: no layer count key; one MoE layer (`mtp_layers.0.router_biases`).
            cfg.n_moe_layers = census.n_moe;
            if (census.n_experts > 0u) {
                cfg.n_experts = census.n_experts;
                explicit_moe_counts_out = true;
            }
        }
        if (const JsonValue* v = find_key("n_experts")) {
            cfg.n_experts = static_cast<uint32_t>(v->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v2 = find_key("num_experts_per_layer")) {
            cfg.n_experts = static_cast<uint32_t>(v2->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v3 = find_key("num_experts")) {
            cfg.n_experts = static_cast<uint32_t>(v3->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        }

        cfg.experts_top_k     = get_u32("experts_top_k", "num_experts_per_tok", cfg.experts_top_k);
        cfg.latent_dim        = get_u32("latent_dim", "moe_latent_dim", cfg.latent_dim);
        cfg.expert_hidden_dim = get_u32("expert_hidden_dim", "moe_intermediate_size", cfg.expert_hidden_dim);
        cfg.shared_hidden_dim = get_u32("shared_hidden_dim", "moe_shared_expert_intermediate_size", cfg.shared_hidden_dim);

        cfg.routed_scale      = get_f32("routed_scale", nullptr, cfg.routed_scale);
        cfg.clamp_scale       = get_f32("clamp_scale", nullptr, cfg.clamp_scale);
        cfg.wide_streams      = get_u32("wide_streams", nullptr, cfg.wide_streams);
        cfg.wide_max_forget   = get_f32("wide_max_forget", nullptr, cfg.wide_max_forget);
        cfg.rms_eps           = get_f32("rms_eps", "rms_norm_eps", cfg.rms_eps);
        if (const JsonValue* v = find_key("expert_norm_absorbed")) {
            cfg.expert_norm_absorbed = v->as_bool(cfg.expert_norm_absorbed);
        } else if (const JsonValue* v2 = find_key("expert_norm_absorbed_into_up_proj")) {
            cfg.expert_norm_absorbed = v2->as_bool(cfg.expert_norm_absorbed);
        }
        cfg.screen_vocab_size = get_u32("screen_vocab_size", nullptr, cfg.screen_vocab_size);
        cfg.draft_ctx_rows    = get_u32("draft_ctx_rows", nullptr, cfg.draft_ctx_rows);

        // Optional scaled-down block list for tiny test fixtures
        const JsonValue* all_lids = find_key("megatron_layer_ids");
        if (!all_lids) all_lids = find_key("all_megatron_layer_ids");
        const JsonValue* moe_lids = find_key("moe_layer_ids");
        const JsonValue* dsa_lids = find_key("dsa_layer_ids");
        const JsonValue* dns_lids = find_key("dense_layer_ids");
        if (census.n_gdp > 0u || census.n_dsa > 0u) {
            // Real pack: block kinds follow from which tensors each layer has.
            std::vector<uint32_t> lids;
            if (all_lids && all_lids->type == JsonValue::Arr && !all_lids->a.empty()) {
                for (const auto& lv : all_lids->a) lids.push_back(static_cast<uint32_t>(lv.as_u64(0)));
            } else {
                lids = census.all_lids;
                std::sort(lids.begin(), lids.end());
            }
            auto has = [](const std::vector<uint32_t>& v, uint32_t lid) {
                return std::find(v.begin(), v.end(), lid) != v.end();
            };
            std::vector<MegatronBlockDesc> real_blocks;
            real_blocks.reserve(lids.size());
            int16_t g_idx = 0, d_idx = 0, dns_idx = 0, m_idx = 0;
            for (uint32_t lid : lids) {
                MegatronBlockDesc bd{};
                bd.lid = static_cast<uint16_t>(lid);
                if (has(census.gdp_lids, lid)) {
                    bd.mixer = MixerKind::GdpP3;
                    bd.mixer_slot = g_idx++;
                } else if (has(census.dsa_lids, lid)) {
                    bd.mixer = MixerKind::NopeDsaMqa;
                    bd.mixer_slot = d_idx++;
                }
                if (has(census.dense_lids, lid)) {
                    bd.ffn = FfnKind::DenseRelu2;
                    bd.ffn_slot = dns_idx++;
                } else if (has(census.moe_lids, lid)) {
                    bd.ffn = FfnKind::ShortcutMoE;
                    bd.ffn_slot = m_idx++;
                }
                real_blocks.push_back(bd);
            }
            cfg.blocks = std::move(real_blocks);
            cfg.n_megatron_blocks = static_cast<uint32_t>(cfg.blocks.size());
        } else if (all_lids && all_lids->type == JsonValue::Arr && !all_lids->a.empty() &&
            all_lids->a.size() != 44u) {
            auto contains_u16 = [](const JsonValue* arr, uint16_t val) {
                if (!arr || arr->type != JsonValue::Arr) return false;
                for (const auto& item : arr->a) {
                    if (static_cast<uint16_t>(item.as_u64(0xFFFFu)) == val) return true;
                }
                return false;
            };
            std::vector<MegatronBlockDesc> custom_blocks;
            custom_blocks.reserve(all_lids->a.size());
            int16_t g_idx = 0, d_idx = 0, dns_idx = 0, m_idx = 0;
            for (const auto& lv : all_lids->a) {
                const uint16_t lid = static_cast<uint16_t>(lv.as_u64(0));
                const bool is_dns = contains_u16(dns_lids, lid);
                const bool is_dsa = contains_u16(dsa_lids, lid);
                const bool is_moe = contains_u16(moe_lids, lid);
                MegatronBlockDesc bd{};
                bd.lid = lid;
                if (is_dns) {
                    bd.mixer    = MixerKind::None;
                    bd.ffn      = FfnKind::DenseRelu2;
                    bd.ffn_slot = dns_idx++;
                } else if (is_dsa) {
                    bd.mixer      = MixerKind::NopeDsaMqa;
                    bd.mixer_slot = d_idx++;
                    bd.ffn        = is_moe ? FfnKind::ShortcutMoE : FfnKind::None;
                    bd.ffn_slot   = is_moe ? m_idx++ : -1;
                } else {
                    bd.mixer      = MixerKind::GdpP3;
                    bd.mixer_slot = g_idx++;
                    bd.ffn        = is_moe ? FfnKind::ShortcutMoE : FfnKind::None;
                    bd.ffn_slot   = is_moe ? m_idx++ : -1;
                }
                custom_blocks.push_back(bd);
            }
            cfg.blocks = std::move(custom_blocks);
            cfg.n_megatron_blocks = static_cast<uint32_t>(cfg.blocks.size());
        }

        // Parse section2_preknowing / section2_layout / section2_tensors
        sec2_out.clear();
        sec2_idx_out.clear();
        const JsonValue* s2 = root.get("section2_preknowing");
        if (!s2) s2 = root.get("section2_layout");
        if (!s2) s2 = root.get("section2_tensors");
        if (s2) {
            if (s2->type == JsonValue::Arr) {
                sec2_out.reserve(s2->a.size());
                for (const auto& item : s2->a) {
                    if (item.type != JsonValue::Obj) continue;
                    Section2BlobMeta b{};
                    if (const JsonValue* nm = item.get("name")) b.name = nm->as_str();
                    if (const JsonValue* of = item.get("offset")) b.offset = of->as_u64(0);
                    if (const JsonValue* by = item.get("bytes")) b.bytes = by->as_u64(0);
                    parse_shape_dims(item.get("shape"), b.rows, b.cols);
                    b.code_id = parse_codec_id_from_obj(item);
                    if (!b.name.empty()) {
                        sec2_idx_out[b.name] = sec2_out.size();
                        sec2_out.push_back(std::move(b));
                    }
                }
            } else if (s2->type == JsonValue::Obj) {
                sec2_out.reserve(s2->o.size());
                for (const auto& kv : s2->o) {
                    if (kv.val.type != JsonValue::Obj) continue;
                    Section2BlobMeta b{};
                    b.name = kv.key;
                    if (const JsonValue* of = kv.val.get("offset")) b.offset = of->as_u64(0);
                    if (const JsonValue* by = kv.val.get("bytes")) b.bytes = by->as_u64(0);
                    parse_shape_dims(kv.val.get("shape"), b.rows, b.cols);
                    b.code_id = parse_codec_id_from_obj(kv.val);
                    sec2_idx_out[b.name] = sec2_out.size();
                    sec2_out.push_back(std::move(b));
                }
            }
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

// Alias index: `model.<name>` <-> `<name>`, and the engine-internal names
// (`layers.<lid>.gdp.w_in`, ...) for real-pack tensors. Exact names always win.
void build_trunk_aliases(
    std::vector<TrunkTensorMeta>&                  trunk,
    const std::unordered_map<std::string, size_t>& exact,
    const ModelConfig&                             cfg,
    std::unordered_map<std::string, size_t>&       alias_out
) {
    alias_out.clear();
    auto add = [&](const std::string& a, size_t idx) {
        if (a.empty() || exact.count(a) != 0u) return;
        alias_out.emplace(a, idx);
    };
    for (size_t i = 0; i < trunk.size(); ++i) {
        TrunkTensorMeta& t = trunk[i];
        if (t.name.rfind("model.", 0) == 0) {
            add(t.name.substr(6u), i);
        } else {
            add("model." + t.name, i);
        }
        std::string stem, suffix;
        uint32_t lid = 0;
        if (!split_layer_tensor_name(t.name, stem, lid, suffix) || stem != "layers") continue;
        MixerKind mixer = MixerKind::None;
        for (const auto& b : cfg.blocks) {
            if (b.lid == lid) { mixer = b.mixer; break; }
        }
        const char* eng = engine_suffix_for(suffix, mixer);
        if (!eng) continue;
        t.engine_name = "layers." + std::to_string(lid) + "." + eng;
        add(t.engine_name, i);
        add("model." + t.engine_name, i);
    }
}

bool decompress_section0_zstd(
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
        uint32_t magic = 0;
        std::memcpy(&magic, ptr, sizeof(uint32_t));
        const size_t fsz = ZSTD_findFrameCompressedSize(ptr, rem);
        if (ZSTD_isError(fsz) || fsz == 0u || fsz > rem) {
            err = std::string("Section 0 ZSTD framing error: ") + ZSTD_getErrorName(fsz);
            return false;
        }
        // Skip ZSTD skippable padding frames (`0x184D2A50..0x184D2A5F`)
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
            err = "Failed to create ZSTD_DCtx";
            return false;
        }
        ZSTD_inBuffer in_buf{ptr, fsz, 0};
        std::vector<char> chunk(1u << 18);
        json_out.clear();
        while (in_buf.pos < in_buf.size) {
            ZSTD_outBuffer out_buf{chunk.data(), chunk.size(), 0};
            const size_t ret = ZSTD_decompressStream(dctx, &out_buf, &in_buf);
            if (ZSTD_isError(ret)) {
                err = std::string("Section 0 ZSTD_decompressStream failed: ") + ZSTD_getErrorName(ret);
                ZSTD_freeDCtx(dctx);
                return false;
            }
            json_out.append(chunk.data(), out_buf.pos);
        }
        ZSTD_freeDCtx(dctx);
        return true;
    }

    err = "Section 0 contains only skippable frames and no ZSTD manifest payload";
    return false;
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

double to_gib(uint64_t b) noexcept {
    return static_cast<double>(b) / static_cast<double>(1024ull * 1024ull * 1024ull);
}

double to_mib(uint64_t b) noexcept {
    return static_cast<double>(b) / static_cast<double>(1024ull * 1024ull);
}

} // namespace

// -----------------------------------------------------------------------------
// DryRunMemoryPlan Serialization
// -----------------------------------------------------------------------------
std::string DryRunMemoryPlan::to_json() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{"
       << "\"fits_at_start\":" << (fits_at_start ? "true" : "false") << ","
       << "\"refusal_reason\":\"" << json_escape(refusal_reason) << "\","
       << "\"fixed_vram_bytes\":" << fixed_vram_bytes << ","
       << "\"kv_floor_bytes\":" << kv_floor_bytes << ","
       << "\"expert_vram_bytes\":" << expert_vram_bytes << ","
       << "\"expert_ram_pinned_bytes\":" << expert_ram_pinned_bytes << ","
       << "\"expert_ssd_bytes\":" << expert_ssd_bytes << ","
       << "\"vram_resident_experts\":" << vram_resident_experts << ","
       << "\"total_experts\":" << total_experts << ","
       << "\"resident_pct\":" << resident_pct << ","
       << "\"max_start_context_fp8\":" << max_start_context_fp8 << ","
       << "\"max_start_context_k8v4\":" << max_start_context_k8v4 << ","
       << "\"max_full_vram_context_fp8\":" << max_full_vram_context_fp8
       << "}";
    return os.str();
}

std::string DryRunMemoryPlan::to_summary() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Strata NemoChonk Dry-Run GPU Plan:\n"
       << "  Status            : " << (fits_at_start ? "FITS_AT_START" : "REFUSED")
       << (refusal_reason.empty() ? "" : (" (" + refusal_reason + ")")) << "\n"
       << "  Fixed VRAM        : " << to_gib(fixed_vram_bytes) << " GiB (" << to_mib(fixed_vram_bytes) << " MiB)\n"
       << "  KV Floor VRAM     : " << to_mib(kv_floor_bytes) << " MiB\n"
       << "  Expert VRAM       : " << to_gib(expert_vram_bytes) << " GiB ("
       << vram_resident_experts << "/" << total_experts << " experts, " << resident_pct << "%)\n"
       << "  Expert RAM Pinned : " << to_gib(expert_ram_pinned_bytes) << " GiB (45% RAM roof)\n"
       << "  Expert SSD Spill  : " << to_gib(expert_ssd_bytes) << " GiB\n"
       << "  Max Start Context : FP8=" << max_start_context_fp8
       << " | K8V4=" << max_start_context_k8v4
       << " | Full-VRAM FP8=" << max_full_vram_context_fp8 << "\n";
    return os.str();
}

// -----------------------------------------------------------------------------
// NemoChonkPackReader Implementation
// -----------------------------------------------------------------------------
NemoChonkPackReader::NemoChonkPackReader() = default;
NemoChonkPackReader::NemoChonkPackReader(NemoChonkPackReader&&) noexcept = default;
NemoChonkPackReader& NemoChonkPackReader::operator=(NemoChonkPackReader&&) noexcept = default;

NemoChonkPackReader::~NemoChonkPackReader() {
    close();
}

void NemoChonkPackReader::close() noexcept {
    parts_.clear();
    part_paths_.clear();
    for (auto& sl : section_slices_) {
        sl.clear();
    }
    header_ = StrataFileHeaderV12{};
    cfg_ = ModelConfig{};
    manifest_json_.clear();
    trunk_tensors_.clear();
    trunk_index_.clear();
    trunk_alias_index_.clear();
    expert_p_hit_.clear();
    expert_aux_bytes_ = false;
    section2_blobs_.clear();
    section2_index_.clear();
    experts_.clear();
    vram_load_order_.clear();
    strp_records_.clear();
    fill_canonical_e8p_table(e8p_table_);
}

bool NemoChonkPackReader::open(const std::string& path, std::string& err, bool metadata_only) {
    close();

    auto open_part = [&](const std::string& p_path, std::unique_ptr<PartFile>& out) -> bool {
        auto pf = std::make_unique<PartFile>();
        pf->fp = std::fopen(p_path.c_str(), "rb");
        if (!pf->fp) {
            err = "Failed to open .strata file '" + p_path + "': " + std::strerror(errno);
            return false;
        }
        pf->file_size = query_file_size(pf->fp);
        if (pf->file_size < sizeof(StrataFileHeaderV12)) {
            err = "Truncated .strata file '" + p_path + "' (size " +
                  std::to_string(pf->file_size) + " < 16384 B header)";
            return false;
        }
        if (!read_part_exact(pf->fp, pf->io_mu, 0ull, &pf->hdr, sizeof(StrataFileHeaderV12), err)) {
            return false;
        }
        if (!validate_header_frame(pf->hdr, pf->file_size, p_path, err)) {
            return false;
        }
        out = std::move(pf);
        return true;
    };

    std::unique_ptr<PartFile> p1;
    if (!open_part(path, p1)) {
        close();
        return false;
    }

    // Fail-closed multi-part Part 1 check
    if (p1->hdr.part_index > 1u || (p1->hdr.part_count > 1u && p1->hdr.part_index != 1u)) {
        err = "Cannot open '" + path + "': part_index=" + std::to_string(p1->hdr.part_index) +
              " is not part 1 (open -01.strata instead)";
        close();
        return false;
    }

    std::string mp_prefix;
    uint32_t    mp_num   = 0;
    int         mp_width = 0;
    const bool  has_mp_name = parse_multipart_suffix(path, mp_prefix, mp_num, mp_width);

    if (p1->hdr.part_count > 1u) {
        if (!has_mp_name || mp_num != 1u) {
            err = "Multi-part .strata file '" + path + "' has part_count=" +
                  std::to_string(p1->hdr.part_count) + " but is not part 1 (-01.strata)";
            close();
            return false;
        }
        const uint16_t n_parts = p1->hdr.part_count;
        parts_.push_back(std::move(p1));
        part_paths_.push_back(path);

        for (uint16_t pi = 2u; pi <= n_parts; ++pi) {
            const std::string p_path = format_part_path(mp_prefix, pi, mp_width);
            std::unique_ptr<PartFile> pk;
            if (!open_part(p_path, pk)) {
                close();
                return false;
            }
            if (pk->hdr.part_index != pi) {
                err = "Multi-part shard '" + p_path + "' has part_index=" +
                      std::to_string(pk->hdr.part_index) + ", expected " + std::to_string(pi);
                close();
                return false;
            }
            if (pk->hdr.part_count != n_parts) {
                err = "Multi-part shard '" + p_path + "' has part_count=" +
                      std::to_string(pk->hdr.part_count) + ", expected " + std::to_string(n_parts);
                close();
                return false;
            }
            parts_.push_back(std::move(pk));
            part_paths_.push_back(p_path);
        }
    } else {
        if (has_mp_name && mp_num != 1u) {
            err = "File '" + path + "' has multi-part suffix -" + std::to_string(mp_num) +
                  ".strata and is not part 1";
            close();
            return false;
        }
        parts_.push_back(std::move(p1));
        part_paths_.push_back(path);
    }

    // Build unified section slice routing table from all parts
    header_ = parts_[0]->hdr;
    for (uint32_t s = 0; s < 6u; ++s) {
        header_.sections[s].file_offset = 0ull;
        header_.sections[s].byte_length = 0ull;
        header_.sections[s].section_id  = s;
        header_.sections[s].flags       = 0u;
    }
    for (size_t pi = 0; pi < parts_.size(); ++pi) {
        const StrataFileHeaderV12& ph = parts_[pi]->hdr;
        for (uint32_t s = 0; s < 6u; ++s) {
            const StrataSectionEntryV12& sec = ph.sections[s];
            if (sec.byte_length == 0ull) {
                continue;
            }
            SectionSlice sl{};
            sl.part_idx       = pi;
            sl.file_offset    = sec.file_offset;
            sl.logical_offset = header_.sections[s].byte_length;
            sl.byte_length    = sec.byte_length;
            section_slices_[s].push_back(sl);

            if (section_slices_[s].size() == 1u) {
                header_.sections[s] = sec;
            } else {
                header_.sections[s].byte_length += sec.byte_length;
                header_.sections[s].flags |= sec.flags;
            }
        }
    }

    // Section 0: ZSTD manifest decompression & metadata extraction
    if (header_.sections[0].byte_length == 0ull) {
        err = "Missing Section 0 manifest in '" + path + "'";
        close();
        return false;
    }
    std::vector<uint8_t> s0_raw;
    if (!read_section(0u, s0_raw, err)) {
        close();
        return false;
    }
    if (!decompress_section0_zstd(s0_raw, manifest_json_, err)) {
        close();
        return false;
    }

    bool explicit_moe_counts = false;
    if (!extract_manifest_data(
            manifest_json_,
            cfg_,
            trunk_tensors_,
            trunk_index_,
            section2_blobs_,
            section2_index_,
            explicit_moe_counts,
            err)) {
        close();
        return false;
    }
    build_trunk_aliases(trunk_tensors_, trunk_index_, cfg_, trunk_alias_index_);

    // Section 3: Expert directory (+ optional vram_load_order)
    if (header_.sections[3].byte_length > 0ull) {
        std::vector<uint8_t> s3_raw;
        if (!read_section(3u, s3_raw, err)) {
            close();
            return false;
        }
        const uint64_t s3_len = s3_raw.size();
        const bool flag_order = (header_.sections[3].flags & 1u) != 0u;
        const uint64_t manifest_n = explicit_moe_counts
            ? (static_cast<uint64_t>(cfg_.n_moe_layers) * cfg_.n_experts)
            : 0ull;

        size_t n_entries = 0;
        bool   has_order = false;
        if (manifest_n > 0ull) {
            const uint64_t need_order = manifest_n * (sizeof(StrataExpertEntryV11) + sizeof(uint16_t));
            const uint64_t need_plain = manifest_n * sizeof(StrataExpertEntryV11);
            if (flag_order && s3_len >= need_order && (s3_len - need_order) < kPageAlignBytes) {
                n_entries = static_cast<size_t>(manifest_n);
                has_order = true;
            } else if (s3_len >= need_plain && (s3_len - need_plain) < kPageAlignBytes) {
                n_entries = static_cast<size_t>(manifest_n);
                has_order = false;
            } else {
                err = "Section 3 size (" + std::to_string(s3_len) +
                      " B) does not match manifest expert count (" + std::to_string(manifest_n) + ")";
                close();
                return false;
            }
        } else {
            if (flag_order && (s3_len % 34ull) == 0ull) {
                n_entries = static_cast<size_t>(s3_len / 34ull);
                has_order = true;
            } else {
                n_entries = static_cast<size_t>(s3_len / sizeof(StrataExpertEntryV11));
                static constexpr uint8_t kZeroEntry[sizeof(StrataExpertEntryV11)] = {};
                while (n_entries > 0u &&
                       std::memcmp(
                           s3_raw.data() + (n_entries - 1u) * sizeof(StrataExpertEntryV11),
                           kZeroEntry,
                           sizeof(kZeroEntry)) == 0) {
                    --n_entries;
                }
                if (flag_order && n_entries > 0u) {
                    const uint64_t min_order_bytes = static_cast<uint64_t>(n_entries) * 34ull;
                    if (s3_len >= min_order_bytes && (s3_len - min_order_bytes) < kPageAlignBytes) {
                        has_order = true;
                    }
                }
            }
        }

        experts_.resize(n_entries);
        if (n_entries > 0u) {
            std::memcpy(experts_.data(), s3_raw.data(), n_entries * sizeof(StrataExpertEntryV11));
        }
        // The real packs set flags=1 on every section without writing an order; an all-zero
        // tail is the 16 KiB padding, not a vram_load_order.
        if (has_order && n_entries > 0u) {
            const uint8_t* ord = s3_raw.data() + n_entries * sizeof(StrataExpertEntryV11);
            const size_t   ord_bytes = n_entries * sizeof(uint16_t);
            if (std::all_of(ord, ord + ord_bytes, [](uint8_t b) { return b == 0u; })) {
                has_order = false;
            }
        }
        if (has_order && n_entries > 0u) {
            vram_load_order_.resize(n_entries);
            std::memcpy(
                vram_load_order_.data(),
                s3_raw.data() + n_entries * sizeof(StrataExpertEntryV11),
                n_entries * sizeof(uint16_t));
        }
    }

    // Real packs store the w1/w2 encoded byte lengths in aux0/aux1 (aux0 == w2_offset); the
    // synthetic fixtures store a layer id and a float p_hit there.
    if (!experts_.empty()) {
        expert_aux_bytes_ = std::all_of(experts_.begin(), experts_.end(), [](const StrataExpertEntryV11& e) {
            return e.aux0 == e.w2_offset && e.aux1 != 0u;
        });
        expert_p_hit_.assign(experts_.size(), 0.0f);
        const uint64_t need = static_cast<uint64_t>(experts_.size()) * sizeof(float);
        const Section2BlobMeta* prior = find_section2_blob("strp_prior_f32");
        const bool dmtp5_raw_prior =
            prior == nullptr && section2_blobs_.empty() &&
            cfg_.arch.size() > 6u && cfg_.arch.compare(cfg_.arch.size() - 6u, 6u, "_dmtp5") == 0 &&
            header_.sections[2].byte_length >= need;
        if (prior != nullptr && prior->bytes == need) {
            std::string tmp_err;
            if (!read_section_range(2u, prior->offset, expert_p_hit_.data(), static_cast<size_t>(need), tmp_err)) {
                err = tmp_err;
                close();
                return false;
            }
        } else if (dmtp5_raw_prior) {
            // Real DMTP5 pack: Section 2 is a bare float32[512] MTP routing prior (no layout key).
            std::string tmp_err;
            if (!read_section_range(2u, 0ull, expert_p_hit_.data(), static_cast<size_t>(need), tmp_err)) {
                err = tmp_err;
                close();
                return false;
            }
        } else if (!expert_aux_bytes_) {
            for (size_t i = 0; i < experts_.size(); ++i) {
                expert_p_hit_[i] = experts_[i].empirical_p_hit();
            }
        }
    }

    // When `metadata_only == true`, skip reading Section 1 and Section 4 payloads
    if (!metadata_only) {
        if (const TrunkTensorMeta* e8p_meta = find_trunk_tensor("sq.e8p_tables")) {
            if (e8p_meta->bytes == 2048ull) {
                std::string tmp_err;
                if (!read_trunk_tensor_bytes("sq.e8p_tables", e8p_table_, sizeof(e8p_table_), tmp_err)) {
                    err = tmp_err;
                    close();
                    return false;
                }
            }
        }

        if (const TrunkTensorMeta* strp_meta = find_trunk_tensor("sq.expert_profile_strp");
            strp_meta != nullptr && strp_meta->bytes >= 8ull) {
            std::vector<uint8_t> strp_raw;
            if (!read_trunk_tensor_bytes("sq.expert_profile_strp", strp_raw, err)) {
                close();
                return false;
            }
            if (strp_raw.size() >= 8u && std::memcmp(strp_raw.data(), "STRP", 4) == 0) {
                uint32_t cnt = 0;
                std::memcpy(&cnt, strp_raw.data() + 4, sizeof(uint32_t));
                const size_t need = 8u + static_cast<size_t>(cnt) * sizeof(StrpProfileRecord);
                if (strp_raw.size() < need) {
                    err = "Truncated sq.expert_profile_strp blob";
                    close();
                    return false;
                }
                strp_records_.resize(cnt);
                if (cnt > 0u) {
                    std::memcpy(
                        strp_records_.data(),
                        strp_raw.data() + 8u,
                        static_cast<size_t>(cnt) * sizeof(StrpProfileRecord));
                }
            }
        } else if (const Section2BlobMeta* prior_meta = find_section2_blob("strp_prior_f32")) {
            if (prior_meta->bytes == static_cast<uint64_t>(experts_.size()) * sizeof(float) &&
                !experts_.empty()) {
                std::vector<uint8_t> prior_raw;
                std::string tmp_err;
                if (read_section2_blob("strp_prior_f32", prior_raw, tmp_err)) {
                    strp_records_.resize(experts_.size());
                    const uint32_t n_exp_layer = std::max(1u, cfg_.n_experts);
                    for (size_t i = 0; i < experts_.size(); ++i) {
                        float ph = 0.0f;
                        std::memcpy(&ph, prior_raw.data() + i * sizeof(float), sizeof(float));
                        StrpProfileRecord rec{};
                        rec.moe_slot   = static_cast<uint16_t>(i / n_exp_layer);
                        rec.expert_id  = experts_[i].expert_id;
                        rec.p_hit      = ph;
                        rec.gate_mass  = ph;
                        rec.slab_bytes = experts_[i].body_bytes;
                        strp_records_[i] = rec;
                    }
                }
            }
        }
    }

    return true;
}

bool NemoChonkPackReader::read_section_range(
    uint32_t     section_id,
    uint64_t     rel_offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) const {
    if (!is_open()) {
        err = "Reader is not open";
        return false;
    }
    if (section_id >= 6u) {
        err = "Invalid section_id=" + std::to_string(section_id);
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
    if (!dst) {
        err = "Null destination buffer";
        return false;
    }
    const uint64_t sec_total = header_.sections[section_id].byte_length;
    if (rel_offset > sec_total || static_cast<uint64_t>(bytes) > sec_total - rel_offset) {
        err = "Read past end of section " + std::to_string(section_id) +
              " (offset=" + std::to_string(rel_offset) + ", bytes=" + std::to_string(bytes) +
              ", section_bytes=" + std::to_string(sec_total) + ")";
        return false;
    }

    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t cur = rel_offset;
    size_t   rem = bytes;

    for (const SectionSlice& sl : section_slices_[section_id]) {
        const uint64_t sl_end = sl.logical_offset + sl.byte_length;
        if (cur >= sl_end) {
            continue;
        }
        if (cur < sl.logical_offset) {
            err = "Section " + std::to_string(section_id) + " has internal slice gap";
            return false;
        }
        const uint64_t in_slice_off = cur - sl.logical_offset;
        const size_t   avail        = static_cast<size_t>(sl.byte_length - in_slice_off);
        const size_t   take         = std::min(rem, avail);

        const PartFile& pf = *parts_[sl.part_idx];
        if (!read_part_exact(pf.fp, pf.io_mu, sl.file_offset + in_slice_off, out, take, err)) {
            return false;
        }
        out += take;
        cur += take;
        rem -= take;
        if (rem == 0u) {
            return true;
        }
    }

    err = "Incomplete multi-part read in section " + std::to_string(section_id);
    return false;
}

bool NemoChonkPackReader::read_section(
    uint32_t              section_id,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    if (section_id >= 6u) {
        err = "Invalid section_id=" + std::to_string(section_id);
        return false;
    }
    const uint64_t len = header_.sections[section_id].byte_length;
    out.resize(static_cast<size_t>(len));
    if (len == 0ull) {
        return true;
    }
    return read_section_range(section_id, 0ull, out.data(), out.size(), err);
}

const TrunkTensorMeta* NemoChonkPackReader::find_trunk_tensor(const std::string& name) const noexcept {
    const auto it = trunk_index_.find(name);
    if (it != trunk_index_.end()) {
        return &trunk_tensors_[it->second];
    }
    const auto ia = trunk_alias_index_.find(name);
    if (ia != trunk_alias_index_.end()) {
        return &trunk_tensors_[ia->second];
    }
    return nullptr;
}

const Section2BlobMeta* NemoChonkPackReader::find_section2_blob(const std::string& name) const noexcept {
    const auto it = section2_index_.find(name);
    if (it == section2_index_.end()) {
        return nullptr;
    }
    return &section2_blobs_[it->second];
}

bool NemoChonkPackReader::read_trunk_tensor_bytes(
    const std::string& name,
    void*              dst,
    size_t             max_bytes,
    std::string&       err
) const {
    const TrunkTensorMeta* m = find_trunk_tensor(name);
    if (!m) {
        err = "Trunk tensor not found in manifest: " + name;
        return false;
    }
    if (m->bytes > max_bytes) {
        err = "Destination buffer too small for trunk tensor '" + name + "' (" +
              std::to_string(max_bytes) + " < " + std::to_string(m->bytes) + ")";
        return false;
    }
    return read_section_range(1u, m->offset, dst, static_cast<size_t>(m->bytes), err);
}

bool NemoChonkPackReader::read_trunk_tensor_bytes(
    const std::string&    name,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    const TrunkTensorMeta* m = find_trunk_tensor(name);
    if (!m) {
        err = "Trunk tensor not found in manifest: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(m->bytes));
    return read_section_range(1u, m->offset, out.data(), out.size(), err);
}

bool NemoChonkPackReader::read_section2_blob(
    const std::string& name,
    void*              dst,
    size_t             max_bytes,
    std::string&       err
) const {
    const Section2BlobMeta* m = find_section2_blob(name);
    if (!m) {
        err = "Section 2 blob not found in manifest: " + name;
        return false;
    }
    if (m->bytes > max_bytes) {
        err = "Destination buffer too small for section 2 blob '" + name + "' (" +
              std::to_string(max_bytes) + " < " + std::to_string(m->bytes) + ")";
        return false;
    }
    return read_section_range(2u, m->offset, dst, static_cast<size_t>(m->bytes), err);
}

bool NemoChonkPackReader::read_section2_blob(
    const std::string&    name,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    const Section2BlobMeta* m = find_section2_blob(name);
    if (!m) {
        err = "Section 2 blob not found in manifest: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(m->bytes));
    return read_section_range(2u, m->offset, out.data(), out.size(), err);
}

const StrataExpertEntryV11* NemoChonkPackReader::find_expert(
    uint32_t moe_slot,
    uint32_t expert_id
) const noexcept {
    if (moe_slot >= cfg_.n_moe_layers || expert_id >= cfg_.n_experts) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>(moe_slot) * cfg_.n_experts + expert_id;
    if (idx >= experts_.size()) {
        return nullptr;
    }
    return &experts_[idx];
}

bool NemoChonkPackReader::read_expert_slab(
    uint32_t     moe_slot,
    uint32_t     expert_id,
    void*        dst,
    size_t       max_bytes,
    std::string& err
) const {
    const StrataExpertEntryV11* e = find_expert(moe_slot, expert_id);
    if (!e) {
        err = "Expert out of bounds (moe_slot=" + std::to_string(moe_slot) +
              ", expert_id=" + std::to_string(expert_id) + ")";
        return false;
    }
    if ((e->body_offset % kPageAlignBytes) != 0ull || (e->body_bytes % kPageAlignBytes) != 0u) {
        err = "Expert slab (moe_slot=" + std::to_string(moe_slot) +
              ", expert_id=" + std::to_string(expert_id) + ") is not 16 KiB page-aligned";
        return false;
    }
    if (max_bytes < e->body_bytes) {
        err = "Destination buffer too small for expert slab (" + std::to_string(max_bytes) +
              " < " + std::to_string(e->body_bytes) + ")";
        return false;
    }
    return read_section_range(4u, e->body_offset, dst, e->body_bytes, err);
}

namespace {

// Real-pack Section 5 (packer `build_selfcheck_section_v31`, version 31; Vision uses 11):
//   [u32 json_len][JSON {"version","seed","x_offset","records":[{"code","code_id","sb_bytes",
//   "n_elems","enc_offset","enc_bytes","dec_f16_offset","dot_f32","dot_fwht128"}]}][blob]
// with all offsets relative to the blob start (4 + json_len). The blob holds each record's
// encoded bytes, its decoded fp16 reference, and one float32 test vector x at x_offset.
bool verify_section5_json(
    const std::vector<uint8_t>& s5,
    const uint8_t               tab[256][8],
    std::string&                err,
    Section5CheckReport*        report
) {
    if (s5.size() < 4u) {
        err = "Section 5 self-check is truncated (< 4 B)";
        return false;
    }
    uint32_t json_len = 0;
    std::memcpy(&json_len, s5.data(), sizeof(uint32_t));
    if (json_len == 0u || static_cast<uint64_t>(json_len) + 4u > s5.size() || s5[4] != '{') {
        err = "Invalid Section 5: neither STCHK31\\0 binary header nor u32 json_len + JSON object "
              "(json_len=" + std::to_string(json_len) + ", section bytes=" + std::to_string(s5.size()) + ")";
        return false;
    }
    JsonValue root;
    try {
        root = JsonParser(reinterpret_cast<const char*>(s5.data()) + 4, json_len).parse();
    } catch (const std::exception& ex) {
        err = std::string("Section 5 JSON: ") + ex.what();
        return false;
    }
    const JsonValue* ver  = root.get("version");
    const JsonValue* xoff = root.get("x_offset");
    const JsonValue* recs = root.get("records");
    if (root.type != JsonValue::Obj || !ver || !xoff || !recs || recs->type != JsonValue::Arr) {
        err = "Section 5 JSON lacks version / x_offset / records";
        return false;
    }
    const uint64_t version = ver->as_u64(0);
    if (version != 31u && version != 11u) {
        err = "Unsupported Section 5 self-check version " + std::to_string(version) + " (known: 31, 11)";
        return false;
    }
    if (recs->a.empty()) {
        err = "Section 5 self-check contains 0 records";
        return false;
    }
    if (report) {
        report->format  = "json";
        report->version = static_cast<uint32_t>(version);
        report->records.clear();
    }

    const size_t   base      = 4u + static_cast<size_t>(json_len);
    const uint64_t blob_len  = s5.size() - base;
    const uint64_t x_offset  = xoff->as_u64(UINT64_MAX);
    const uint8_t* blob      = s5.data() + base;
    auto in_blob = [&](uint64_t off, uint64_t len) { return off <= blob_len && len <= blob_len - off; };

    std::vector<float>  got, x, xf;
    for (size_t ri = 0; ri < recs->a.size(); ++ri) {
        const JsonValue& r = recs->a[ri];
        const std::string where = "Section 5 record " + std::to_string(ri);
        const JsonValue* code_v = r.get("code");
        const JsonValue* cid_v  = r.get("code_id");
        const JsonValue* n_v    = r.get("n_elems");
        const JsonValue* eo_v   = r.get("enc_offset");
        const JsonValue* eb_v   = r.get("enc_bytes");
        const JsonValue* do_v   = r.get("dec_f16_offset");
        if (r.type != JsonValue::Obj || !cid_v || !n_v || !eo_v || !eb_v || !do_v) {
            err = where + " lacks code_id / n_elems / enc_offset / enc_bytes / dec_f16_offset";
            return false;
        }
        const uint64_t cid64 = cid_v->as_u64(0);
        const uint8_t  code  = static_cast<uint8_t>(cid64);
        const uint64_t n     = n_v->as_u64(0);
        const uint64_t eoff  = eo_v->as_u64(UINT64_MAX);
        const uint64_t eb    = eb_v->as_u64(0);
        const uint64_t doff  = do_v->as_u64(UINT64_MAX);
        const std::string cname = codec_name(code);
        if (cid64 > 255u || cname == "UNKNOWN" || code == CODEC_BF16 || code == CODEC_F32) {
            err = where + " has unsupported code_id=" + std::to_string(cid64);
            return false;
        }
        if (code_v && code_v->type == JsonValue::Str && code_v->as_str() != cname) {
            err = where + " code '" + code_v->as_str() + "' does not match code_id=" +
                  std::to_string(cid64) + " (" + cname + ")";
            return false;
        }
        const uint64_t unit = (code == CODEC_MXFP4) ? kMxfp4BlockWeights : kSuperblockWeights;
        if (n == 0u || n > (1u << 24) || (n % unit) != 0u || (n % 128u) != 0u) {
            err = where + " (" + cname + ") has invalid n_elems=" + std::to_string(n);
            return false;
        }
        if (eb != encoded_matrix_bytes(1u, n, code)) {
            err = where + " (" + cname + ") enc_bytes=" + std::to_string(eb) + " != " +
                  std::to_string(encoded_matrix_bytes(1u, n, code)) + " for " + std::to_string(n) + " elems";
            return false;
        }
        if (!in_blob(eoff, eb) || !in_blob(doff, 2u * n) || !in_blob(x_offset, 4u * n)) {
            err = where + " (" + cname + ") enc/dec/x range exceeds the Section 5 blob";
            return false;
        }

        got.assign(static_cast<size_t>(n), 0.0f);
        if (!dequant_matrix(blob + eoff, 1u, static_cast<size_t>(n), code, got.data(), tab)) {
            err = where + " (" + cname + ") dequant_matrix failed";
            return false;
        }
        if (code == CODEC_MXFP4) {
            std::vector<float> iso(static_cast<size_t>(n));
            dequant_mxfp4_int8x2_isomorphism(blob + eoff, 1u, static_cast<size_t>(n), iso.data());
            for (size_t i = 0; i < n; ++i) {
                if (std::isnan(iso[i]) != std::isnan(got[i]) || (!std::isnan(got[i]) && iso[i] != got[i])) {
                    err = where + " MXFP4 2*E2M1 INT8 isomorphism mismatch at elem " + std::to_string(i);
                    return false;
                }
            }
        }

        Section5RecordCheck rc{};
        rc.code    = cname;
        rc.code_id = code;
        rc.n_elems = static_cast<uint32_t>(n);
        // fp16 reference: allow 1e-3 relative (fp16 rounding is <= 4.9e-4) plus a subnormal floor.
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, blob + doff + 2u * i, sizeof(uint16_t));
            const double ref  = static_cast<double>(fp16_to_fp32(h));
            const double g    = static_cast<double>(got[i]);
            const double diff = std::fabs(g - ref);
            if (std::isnan(diff) || diff > 1e-3 * std::fabs(ref) + 1e-7) {
                err = where + " (" + cname + ") decode mismatch at elem " + std::to_string(i) +
                      ": got=" + std::to_string(g) + ", fp16 reference=" + std::to_string(ref);
                return false;
            }
            rc.max_abs_err = std::max(rc.max_abs_err, diff);
            if (ref != 0.0) rc.max_rel_err = std::max(rc.max_rel_err, diff / std::fabs(ref));
        }

        const JsonValue* df_v = r.get("dot_f32");
        const JsonValue* dw_v = r.get("dot_fwht128");
        if (df_v && dw_v) {
            x.assign(static_cast<size_t>(n), 0.0f);
            std::memcpy(x.data(), blob + x_offset, static_cast<size_t>(4u * n));
            xf = x;
            fwht128_inplace(xf.data(), xf.size());
            double dot = 0.0, dotw = 0.0, mag = 0.0, magw = 0.0;
            for (size_t i = 0; i < n; ++i) {
                dot  += static_cast<double>(got[i]) * x[i];
                dotw += static_cast<double>(got[i]) * xf[i];
                mag  += std::fabs(static_cast<double>(got[i]) * x[i]);
                magw += std::fabs(static_cast<double>(got[i]) * xf[i]);
            }
            rc.has_dots     = true;
            rc.dot_f32_ref  = df_v->as_f64(0.0);
            rc.dot_fwht_ref = dw_v->as_f64(0.0);
            rc.dot_f32_got  = dot;
            rc.dot_fwht_got = dotw;
            if (!(std::fabs(dot - rc.dot_f32_ref) <= 1e-4 * mag + 1e-6)) {
                err = where + " (" + cname + ") dot(dec, x) = " + std::to_string(dot) +
                      " != stored dot_f32 " + std::to_string(rc.dot_f32_ref);
                return false;
            }
            if (!(std::fabs(dotw - rc.dot_fwht_ref) <= 1e-4 * magw + 1e-6)) {
                err = where + " (" + cname + ") dot(dec, FWHT128(x)) = " + std::to_string(dotw) +
                      " != stored dot_fwht128 " + std::to_string(rc.dot_fwht_ref);
                return false;
            }
        }
        rc.ok = true;
        if (report) report->records.push_back(rc);
    }
    return true;
}

} // namespace

bool NemoChonkPackReader::verify_section5_selfcheck(std::string& err, float tol) const {
    return verify_section5_selfcheck(err, tol, nullptr);
}

bool NemoChonkPackReader::verify_section5_selfcheck(
    std::string&         err,
    float                tol,
    Section5CheckReport* report
) const {
    if (!is_open()) {
        err = "Reader is not open";
        return false;
    }
    if (header_.sections[5].byte_length == 0ull) {
        err = "Section 5 self-check is empty";
        return false;
    }
    std::vector<uint8_t> s5;
    if (!read_section(5u, s5, err)) {
        return false;
    }
    if (s5.size() < sizeof(Section5SelfCheckHeader)) {
        err = "Section 5 self-check is truncated (< 16 B header)";
        return false;
    }

    // Golden vectors decode with the pack's own Gosset table when it ships one.
    alignas(64) uint8_t tab[256][8];
    std::memcpy(tab, e8p_table_, sizeof(tab));
    if (const TrunkTensorMeta* e8p_meta = find_trunk_tensor("sq.e8p_tables");
        e8p_meta != nullptr && e8p_meta->bytes == sizeof(tab)) {
        std::string tmp_err;
        if (!read_trunk_tensor_bytes("sq.e8p_tables", tab, sizeof(tab), tmp_err)) {
            err = "Section 5: cannot read sq.e8p_tables: " + tmp_err;
            return false;
        }
    }

    Section5SelfCheckHeader hdr{};
    std::memcpy(&hdr, s5.data(), sizeof(Section5SelfCheckHeader));
    if (std::memcmp(hdr.magic, kSelfCheckMagic, sizeof(kSelfCheckMagic)) != 0) {
        return verify_section5_json(s5, tab, err, report);
    }
    if (report) {
        report->format  = "STCHK31";
        report->version = 31u;
        report->records.clear();
    }
    if (hdr.num_records == 0u) {
        err = "Section 5 self-check contains 0 records";
        return false;
    }

    size_t pos = sizeof(Section5SelfCheckHeader);
    std::vector<float> got;
    std::vector<float> iso;

    for (uint32_t ri = 0; ri < hdr.num_records; ++ri) {
        if (pos + 8u > s5.size()) {
            err = "Section 5 self-check record " + std::to_string(ri) + " header truncated";
            return false;
        }
        uint32_t code_id = 0;
        uint32_t raw_len = 0;
        std::memcpy(&code_id, s5.data() + pos + 0u, sizeof(uint32_t));
        std::memcpy(&raw_len, s5.data() + pos + 4u, sizeof(uint32_t));

        size_t n_elems = 0;
        const uint8_t code_u8 = static_cast<uint8_t>(code_id);
        if (code_u8 == CODEC_MXFP4) {
            if (raw_len == 0u || (raw_len % 17u) != 0u) {
                err = "Section 5 MXFP4 record " + std::to_string(ri) + " has invalid raw_bytes_len=" +
                      std::to_string(raw_len);
                return false;
            }
            n_elems = (static_cast<size_t>(raw_len) / 17u) * 32u;
        } else if (code_u8 == CODEC_BF16) {
            if (raw_len == 0u || (raw_len % 2u) != 0u) {
                err = "Section 5 BF16 record " + std::to_string(ri) + " has invalid raw_bytes_len";
                return false;
            }
            n_elems = raw_len / 2u;
        } else if (code_u8 == CODEC_F32) {
            if (raw_len == 0u || (raw_len % 4u) != 0u) {
                err = "Section 5 F32 record " + std::to_string(ri) + " has invalid raw_bytes_len";
                return false;
            }
            n_elems = raw_len / 4u;
        } else {
            const uint32_t sb_bytes = codec_bytes_per_256(code_u8);
            if (sb_bytes == 0u || raw_len == 0u || (raw_len % sb_bytes) != 0u) {
                err = "Section 5 record " + std::to_string(ri) + " has unsupported code_id=" +
                      std::to_string(code_id) + " or raw_bytes_len=" + std::to_string(raw_len);
                return false;
            }
            n_elems = (static_cast<size_t>(raw_len) / sb_bytes) * kSuperblockWeights;
        }

        const size_t ref_off = static_cast<size_t>(align_up_u64(8ull + raw_len, 4ull));
        const size_t rec_sz  = ref_off + n_elems * sizeof(float);
        if (pos + rec_sz > s5.size()) {
            err = "Section 5 record " + std::to_string(ri) + " extends past section end";
            return false;
        }

        const uint8_t* raw_ptr = s5.data() + pos + 8u;
        const uint8_t* ref_ptr = s5.data() + pos + ref_off;

        got.resize(n_elems);
        if (!dequant_matrix(raw_ptr, 1u, n_elems, code_u8, got.data(), tab)) {
            err = "Section 5 dequant_matrix failed for code_id=" + std::to_string(code_id);
            return false;
        }

        if (code_u8 == CODEC_MXFP4) {
            iso.resize(n_elems);
            dequant_mxfp4_int8x2_isomorphism(raw_ptr, 1u, n_elems, iso.data());
            for (size_t i = 0; i < n_elems; ++i) {
                if (std::isnan(iso[i]) != std::isnan(got[i]) ||
                    (!std::isnan(got[i]) && iso[i] != got[i])) {
                    err = "Section 5 MXFP4 2*E2M1 INT8 isomorphism mismatch at elem " + std::to_string(i);
                    return false;
                }
            }
        }

        Section5RecordCheck rc{};
        rc.code    = codec_name(code_u8);
        rc.code_id = code_u8;
        rc.n_elems = static_cast<uint32_t>(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            float ref_v = 0.0f;
            std::memcpy(&ref_v, ref_ptr + i * sizeof(float), sizeof(float));
            const float diff = std::fabs(got[i] - ref_v);
            if (std::isnan(diff) || diff > tol) {
                err = "Section 5 self-check mismatch for code_id=" + std::to_string(code_id) +
                      " (" + codec_name(code_u8) + ") at elem " + std::to_string(i) +
                      ": got=" + std::to_string(got[i]) + ", expected=" + std::to_string(ref_v);
                return false;
            }
            rc.max_abs_err = std::max(rc.max_abs_err, static_cast<double>(diff));
        }
        rc.ok = true;
        if (report) report->records.push_back(rc);
        pos += rec_sz;
    }

    return true;
}

DryRunMemoryPlan NemoChonkPackReader::compute_dry_run_gpu_plan(const DryRunPlanOptions& opts) const {
    DryRunMemoryPlan plan{};
    plan.total_experts = static_cast<uint32_t>(experts_.size());

    // 1. Fixed VRAM footprint (Section 1 trunk + Section 2 lookahead/screen + GDP state + workspace)
    uint64_t trunk_bytes = 0;
    for (const auto& t : trunk_tensors_) {
        trunk_bytes += t.bytes;
    }
    if (trunk_bytes == 0ull) {
        trunk_bytes = header_.sections[1].byte_length;
    }

    uint64_t sec2_bytes = 0;
    for (const auto& b : section2_blobs_) {
        sec2_bytes += b.bytes;
    }
    if (sec2_bytes == 0ull) {
        sec2_bytes = header_.sections[2].byte_length;
    }

    uint64_t total_expert_bytes = 0;
    for (const auto& e : experts_) {
        total_expert_bytes += e.body_bytes;
    }

    const uint32_t slots = std::max(1u, opts.running_slots);
    const uint64_t gdp_s_bytes =
        static_cast<uint64_t>(cfg_.gdp_heads) * cfg_.gdp_dv * cfg_.gdp_dk * 2ull;
    const uint64_t gdp_conv_bytes =
        static_cast<uint64_t>(cfg_.gdp_conv_channels()) *
        (cfg_.gdp_conv_kernel > 0u ? (cfg_.gdp_conv_kernel - 1u) : 0u) * 2ull;
    const uint64_t gdp_state_bytes =
        static_cast<uint64_t>(cfg_.n_gdp_layers) * slots * (gdp_s_bytes + gdp_conv_bytes);

    const uint64_t dmtp5_vram_bytes = opts.include_dmtp5 ? (300ull << 20) : 0ull;
    const uint64_t logits_scratch =
        static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float) * slots;
    const uint64_t act_scratch =
        std::min<uint64_t>(256ull << 20, static_cast<uint64_t>(cfg_.dim) * 16384ull * slots + logits_scratch);
    const uint64_t model_bytes = trunk_bytes + total_expert_bytes;
    const uint64_t driver_headroom = (model_bytes >= (1ull << 30))
        ? (256ull << 20)
        : (model_bytes / 16ull);

    plan.fixed_vram_bytes =
        trunk_bytes + sec2_bytes + gdp_state_bytes + dmtp5_vram_bytes + act_scratch + driver_headroom;

    // 2. Per-token KV cache cost across all DSA layers (+1 mtp layer if DMTP5 active)
    const uint32_t kv_layers = cfg_.n_dsa_layers + (opts.include_dmtp5 ? 1u : 0u);
    const uint64_t bpt_fp8 = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(KvCacheFormat::FP8_E4M3, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);
    const uint64_t bpt_k8v4 = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(KvCacheFormat::K8V4_Paged, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);
    const uint64_t bpt_req = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(opts.kv_format, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);

    plan.kv_floor_bytes = opts.requested_context * bpt_req;

    // 3. Context ceilings
    const uint64_t vram_after_fixed =
        (opts.free_vram_bytes > plan.fixed_vram_bytes) ? (opts.free_vram_bytes - plan.fixed_vram_bytes) : 0ull;
    plan.max_start_context_fp8  = (bpt_fp8 > 0ull) ? (vram_after_fixed / bpt_fp8) : 0ull;
    plan.max_start_context_k8v4 = (bpt_k8v4 > 0ull) ? (vram_after_fixed / bpt_k8v4) : 0ull;

    const uint64_t vram_after_full_experts =
        (vram_after_fixed > total_expert_bytes) ? (vram_after_fixed - total_expert_bytes) : 0ull;
    plan.max_full_vram_context_fp8 = (bpt_fp8 > 0ull) ? (vram_after_full_experts / bpt_fp8) : 0ull;

    // 4. Start feasibility check
    if (opts.free_vram_bytes < plan.fixed_vram_bytes + plan.kv_floor_bytes) {
        plan.fits_at_start = false;
        std::ostringstream rs;
        rs << std::fixed << std::setprecision(1)
           << "Insufficient VRAM at start: need "
           << to_mib(plan.fixed_vram_bytes + plan.kv_floor_bytes) << " MiB (fixed="
           << to_mib(plan.fixed_vram_bytes) << " MiB + KV floor="
           << to_mib(plan.kv_floor_bytes) << " MiB), free="
           << to_mib(opts.free_vram_bytes) << " MiB";
        plan.refusal_reason = rs.str();

        // Still report where experts would live (all complement -> pinned RAM up to 45% roof, then SSD)
        const uint64_t pinned_ram_roof = opts.unified_memory ? 0ull : ((opts.avail_ram_bytes * 45ull) / 100ull);
        for (const auto& e : experts_) {
            if (!opts.unified_memory && plan.expert_ram_pinned_bytes + e.body_bytes <= pinned_ram_roof) {
                plan.expert_ram_pinned_bytes += e.body_bytes;
            } else {
                plan.expert_ssd_bytes += e.body_bytes;
            }
        }
        return plan;
    }

    plan.fits_at_start = true;

    // 5. Priority-ordered expert residency: VRAM -> 45% available-RAM pinned complement -> SSD
    const uint64_t expert_vram_budget = opts.free_vram_bytes - plan.fixed_vram_bytes - plan.kv_floor_bytes;
    std::vector<uint32_t> order(experts_.size());
    if (vram_load_order_.size() == experts_.size()) {
        for (size_t i = 0; i < experts_.size(); ++i) {
            const uint32_t idx = vram_load_order_[i];
            order[i] = (idx < experts_.size()) ? idx : static_cast<uint32_t>(i);
        }
    } else {
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const bool  have = expert_p_hit_.size() == experts_.size();
            const float pa = have ? expert_p_hit_[a] : experts_[a].empirical_p_hit();
            const float pb = have ? expert_p_hit_[b] : experts_[b].empirical_p_hit();
            const bool a_valid = std::isfinite(pa) && pa >= 0.0f && pa <= 1.0f;
            const bool b_valid = std::isfinite(pb) && pb >= 0.0f && pb <= 1.0f;
            if (a_valid && b_valid && pa != pb) {
                return pa > pb;
            }
            return experts_[a].expert_id < experts_[b].expert_id;
        });
    }

    const uint64_t pinned_ram_roof = opts.unified_memory ? 0ull : ((opts.avail_ram_bytes * 45ull) / 100ull);
    for (uint32_t idx : order) {
        const uint64_t sb = experts_[idx].body_bytes;
        if (plan.expert_vram_bytes + sb <= expert_vram_budget) {
            plan.expert_vram_bytes += sb;
            ++plan.vram_resident_experts;
        } else if (!opts.unified_memory && plan.expert_ram_pinned_bytes + sb <= pinned_ram_roof) {
            plan.expert_ram_pinned_bytes += sb;
        } else {
            plan.expert_ssd_bytes += sb;
        }
    }

    plan.resident_pct = (plan.total_experts > 0u)
        ? (100.0 * static_cast<double>(plan.vram_resident_experts) / static_cast<double>(plan.total_experts))
        : 100.0;

    return plan;
}

DryRunMemoryPlan NemoChonkPackReader::compute_dry_run_gpu_plan(
    uint64_t      free_vram_bytes,
    uint64_t      avail_ram_bytes,
    uint64_t      requested_context,
    KvCacheFormat kv_format,
    uint32_t      running_slots,
    bool          include_dmtp5,
    bool          unified_memory
) const {
    DryRunPlanOptions opts{};
    opts.free_vram_bytes   = free_vram_bytes;
    opts.avail_ram_bytes   = avail_ram_bytes;
    opts.requested_context = requested_context;
    opts.kv_format         = kv_format;
    opts.running_slots     = running_slots;
    opts.include_dmtp5     = include_dmtp5;
    opts.unified_memory    = unified_memory;
    return compute_dry_run_gpu_plan(opts);
}

} // namespace strata::nemochonk
