// Strata cleanroom Direct-GGUF + Safetensors loader for strata-dsv41 (DeepSeek-V4.1-Flash-1214).
// Zero ggml dependency: parses GGUF v3 headers and safetensors JSON headers directly.
#include "ds4_direct_gguf.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace strata::ds4 {
namespace {

struct TypeDesc {
    const char* name;
    int elems;
    int bytes;
};

const TypeDesc* gguf_type_desc(uint32_t t) {
    static const std::unordered_map<uint32_t, TypeDesc> kTypes = {
        {0,  {"F32",     1,   4}},
        {1,  {"F16",     1,   2}},
        {8,  {"Q8_0",    32,  34}},
        {10, {"Q2_K",    256, 84}},
        {11, {"Q3_K",    256, 110}},
        {12, {"Q4_K",    256, 144}},
        {13, {"Q5_K",    256, 176}},
        {14, {"Q6_K",    256, 210}},
        {16, {"IQ2_XXS", 256, 66}},
        {17, {"IQ2_XS",  256, 74}},
        {18, {"IQ3_XXS", 256, 98}},
        {19, {"IQ1_S",   256, 50}},
        {20, {"IQ4_NL",  32,  18}},
        {21, {"IQ3_S",   256, 110}},
        {22, {"IQ2_S",   256, 82}},
        {23, {"IQ4_XS",  256, 136}},
        {29, {"IQ1_M",   256, 56}},
        {30, {"BF16",    1,   2}},
        {39, {"MXFP4",   32,  17}},
        {41, {"Q1_0",    128, 18}},
        {43, {"MXFP8",   32,  33}},
        {67, {"MXFP8",   32,  33}},
    };
    auto it = kTypes.find(t);
    return it == kTypes.end() ? nullptr : &it->second;
}

bool is_meta_int_tensor_type(uint32_t t) {
    // I8 (24), I16 (25), I32 (26), I64 (27), F64 (28): non-weight metadata tensors
    return t >= 24 && t <= 28;
}

enum class ValType : uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12
};

struct GgufVal {
    ValType type = ValType::U32;
    int64_t i = 0;
    uint64_t u = 0;
    double f = 0.0;
    std::string s;
    ValType elem_type = ValType::U32;
    std::vector<int64_t> iv;
    std::vector<double> fv;
    std::vector<std::string> sv;

    bool is_int() const {
        return type == ValType::U8 || type == ValType::I8 || type == ValType::U16 || type == ValType::I16 ||
               type == ValType::U32 || type == ValType::I32 || type == ValType::U64 || type == ValType::I64 ||
               type == ValType::BOOL;
    }
    bool is_float() const { return type == ValType::F32 || type == ValType::F64; }
    int64_t as_i64() const {
        if (type == ValType::U64) return static_cast<int64_t>(u);
        if (is_float()) return static_cast<int64_t>(f);
        return i;
    }
    double as_f64() const {
        if (is_float()) return f;
        if (type == ValType::U64) return static_cast<double>(u);
        return static_cast<double>(i);
    }
};

struct GgufTensorRec {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;  // GGUF order (innermost first)
    uint64_t off = 0;            // relative to data_start
};

struct GgufHeader {
    std::string path;
    uint32_t version = 0;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, GgufVal> kv;
    std::vector<GgufTensorRec> tensors;
};

struct BinReader {
    std::FILE* f = nullptr;
    bool ok = true;

    template <typename T>
    bool read_pod(T& v) {
        if (!ok || std::fread(&v, 1, sizeof(T), f) != sizeof(T)) {
            ok = false;
            return false;
        }
        return true;
    }

    bool read_str(std::string& s) {
        uint64_t n = 0;
        if (!read_pod(n) || n > (1ull << 28)) {
            ok = false;
            return false;
        }
        s.resize(static_cast<size_t>(n));
        if (n > 0 && std::fread(s.data(), 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) {
            ok = false;
            return false;
        }
        return true;
    }

    bool skip(uint64_t n) {
        if (!ok) return false;
#if defined(_WIN32)
        if (_fseeki64(f, static_cast<long long>(n), SEEK_CUR) != 0) { ok = false; return false; }
#else
        if (std::fseek(f, static_cast<long>(n), SEEK_CUR) != 0) { ok = false; return false; }
#endif
        return true;
    }

    uint64_t tell() const {
#if defined(_WIN32)
        return static_cast<uint64_t>(_ftelli64(f));
#else
        return static_cast<uint64_t>(std::ftell(f));
#endif
    }
};

bool read_gguf_val(BinReader& r, ValType t, GgufVal& v, bool keep_strings) {
    v = GgufVal{};
    v.type = t;
    switch (t) {
        case ValType::U8:   { uint8_t x = 0; if (!r.read_pod(x)) return false; v.u = x; v.i = x; return true; }
        case ValType::I8:   { int8_t x = 0; if (!r.read_pod(x)) return false; v.i = x; v.u = static_cast<uint64_t>(x); return true; }
        case ValType::U16:  { uint16_t x = 0; if (!r.read_pod(x)) return false; v.u = x; v.i = x; return true; }
        case ValType::I16:  { int16_t x = 0; if (!r.read_pod(x)) return false; v.i = x; v.u = static_cast<uint64_t>(x); return true; }
        case ValType::U32:  { uint32_t x = 0; if (!r.read_pod(x)) return false; v.u = x; v.i = x; return true; }
        case ValType::I32:  { int32_t x = 0; if (!r.read_pod(x)) return false; v.i = x; v.u = static_cast<uint64_t>(x); return true; }
        case ValType::U64:  { uint64_t x = 0; if (!r.read_pod(x)) return false; v.u = x; v.i = static_cast<int64_t>(x); return true; }
        case ValType::I64:  { int64_t x = 0; if (!r.read_pod(x)) return false; v.i = x; v.u = static_cast<uint64_t>(x); return true; }
        case ValType::F32:  { float x = 0; if (!r.read_pod(x)) return false; v.f = x; return true; }
        case ValType::F64:  { double x = 0; if (!r.read_pod(x)) return false; v.f = x; return true; }
        case ValType::BOOL: { uint8_t x = 0; if (!r.read_pod(x)) return false; v.u = x ? 1 : 0; v.i = x ? 1 : 0; return true; }
        case ValType::STRING: return r.read_str(v.s);
        case ValType::ARRAY: {
            uint32_t et_raw = 0;
            uint64_t count = 0;
            if (!r.read_pod(et_raw) || !r.read_pod(count)) return false;
            if (count > (1ull << 24)) return false;
            const ValType et = static_cast<ValType>(et_raw);
            v.elem_type = et;
            if (et == ValType::STRING) {
                if (keep_strings) v.sv.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (keep_strings) {
                        std::string s;
                        if (!r.read_str(s)) return false;
                        v.sv.push_back(std::move(s));
                    } else {
                        uint64_t sl = 0;
                        if (!r.read_pod(sl) || !r.skip(sl)) return false;
                    }
                }
                return true;
            }
            if (et == ValType::F32 || et == ValType::F64) {
                v.fv.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    GgufVal e;
                    if (!read_gguf_val(r, et, e, false)) return false;
                    v.fv[static_cast<size_t>(i)] = e.f;
                }
                return true;
            }
            if (et == ValType::ARRAY) return false;
            v.iv.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                GgufVal e;
                if (!read_gguf_val(r, et, e, false)) return false;
                v.iv[static_cast<size_t>(i)] = e.as_i64();
            }
            return true;
        }
        default: return false;
    }
}

bool parse_gguf_header(const std::string& path, GgufHeader& h, std::string& err, bool keep_vocab_strings = false) {
    h = GgufHeader{};
    h.path = path;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = path + ": cannot open";
        return false;
    }
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    h.file_size = static_cast<uint64_t>(_ftelli64(f));
    _fseeki64(f, 0, SEEK_SET);
#else
    std::fseek(f, 0, SEEK_END);
    h.file_size = static_cast<uint64_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
#endif
    BinReader r{f, true};
    uint32_t magic = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read_pod(magic) || magic != 0x46554747u) {
        std::fclose(f);
        err = path + ": not a GGUF file";
        return false;
    }
    if (!r.read_pod(h.version) || (h.version != 2 && h.version != 3) ||
        !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
        std::fclose(f);
        err = path + ": corrupt GGUF header";
        return false;
    }
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(key) || !r.read_pod(vt)) {
            std::fclose(f);
            err = path + ": truncated GGUF metadata";
            return false;
        }
        const bool keep = keep_vocab_strings && (key == "tokenizer.ggml.tokens");
        GgufVal val;
        if (!read_gguf_val(r, static_cast<ValType>(vt), val, keep)) {
            std::fclose(f);
            err = path + ": unreadable metadata value for key " + key;
            return false;
        }
        h.kv.emplace(std::move(key), std::move(val));
    }
    h.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorRec rec;
        uint32_t nd = 0;
        if (!r.read_str(rec.name) || !r.read_pod(nd) || nd == 0 || nd > 4) {
            std::fclose(f);
            err = path + ": corrupt GGUF tensor directory";
            return false;
        }
        rec.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!r.read_pod(rec.dims[d])) {
                std::fclose(f);
                err = path + ": truncated GGUF tensor dims";
                return false;
            }
        }
        if (!r.read_pod(rec.type) || !r.read_pod(rec.off)) {
            std::fclose(f);
            err = path + ": truncated GGUF tensor entry";
            return false;
        }
        h.tensors.push_back(std::move(rec));
    }
    uint64_t align = 32;
    if (auto it = h.kv.find("general.alignment"); it != h.kv.end() && it->second.is_int() && it->second.u > 0) {
        align = it->second.u;
    }
    const uint64_t pos = r.tell();
    h.data_start = (pos + align - 1) / align * align;
    std::fclose(f);
    if (h.data_start > h.file_size && !h.tensors.empty()) {
        err = path + ": GGUF data section starts past EOF";
        return false;
    }
    return true;
}

// ---- Minimal cleanroom safetensors JSON header parser (handles nested tensor objects cleanly)
struct SfTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    bool str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (i + 4 > s.size()) return false;
                        i += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool u64(uint64_t& out) {
        ws();
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        uint64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + static_cast<uint64_t>(s[i++] - '0');
        }
        out = v;
        return true;
    }
    bool skip_val() {
        ws();
        if (i >= s.size()) return false;
        const char c = s[i];
        if (c == '"') { std::string tmp; return str(tmp); }
        if (c == '{') {
            ++i;
            if (eat('}')) return true;
            for (;;) {
                std::string k;
                if (!str(k) || !eat(':') || !skip_val()) return false;
                if (eat(',')) continue;
                return eat('}');
            }
        }
        if (c == '[') {
            ++i;
            if (eat(']')) return true;
            for (;;) {
                if (!skip_val()) return false;
                if (eat(',')) continue;
                return eat(']');
            }
        }
        // number, true, false, null
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
        return true;
    }
};

bool parse_safetensors_header(const std::string& path, uint64_t& data_base, uint64_t& file_size,
                              std::vector<SfTensor>& out, std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = path + ": cannot open safetensors file";
        return false;
    }
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    file_size = static_cast<uint64_t>(_ftelli64(f));
    _fseeki64(f, 0, SEEK_SET);
#else
    std::fseek(f, 0, SEEK_END);
    file_size = static_cast<uint64_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
#endif
    uint64_t hdr_len = 0;
    if (std::fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (128ull << 20) || 8 + hdr_len > file_size) {
        std::fclose(f);
        err = path + ": invalid safetensors header length";
        return false;
    }
    std::string json(static_cast<size_t>(hdr_len), '\0');
    if (std::fread(json.data(), 1, static_cast<size_t>(hdr_len), f) != static_cast<size_t>(hdr_len)) {
        std::fclose(f);
        err = path + ": failed reading safetensors header";
        return false;
    }
    std::fclose(f);
    data_base = 8 + hdr_len;

    JsonCursor c{json, 0};
    if (!c.eat('{')) { err = path + ": malformed safetensors JSON"; return false; }
    if (c.eat('}')) return true;
    for (;;) {
        std::string name;
        if (!c.str(name) || !c.eat(':')) { err = path + ": malformed safetensors JSON key"; return false; }
        if (name == "__metadata__") {
            if (!c.skip_val()) { err = path + ": malformed safetensors __metadata__"; return false; }
        } else {
            if (!c.eat('{')) { err = path + ": expected object for tensor " + name; return false; }
            SfTensor t;
            t.name = name;
            bool got_offs = false;
            if (!c.eat('}')) {
                for (;;) {
                    std::string field;
                    if (!c.str(field) || !c.eat(':')) { err = path + ": bad field in " + name; return false; }
                    if (field == "dtype") {
                        if (!c.str(t.dtype)) return false;
                    } else if (field == "shape") {
                        if (!c.eat('[')) return false;
                        if (!c.eat(']')) {
                            for (;;) {
                                uint64_t d = 0;
                                if (!c.u64(d)) return false;
                                t.shape.push_back(static_cast<int64_t>(d));
                                if (c.eat(',')) continue;
                                if (!c.eat(']')) return false;
                                break;
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!c.eat('[') || !c.u64(t.off_begin) || !c.eat(',') || !c.u64(t.off_end) || !c.eat(']')) {
                            err = path + ": bad data_offsets in " + name;
                            return false;
                        }
                        got_offs = true;
                    } else {
                        if (!c.skip_val()) return false;
                    }
                    if (c.eat(',')) continue;
                    if (!c.eat('}')) { err = path + ": unclosed tensor object " + name; return false; }
                    break;
                }
            }
            if (got_offs) out.push_back(std::move(t));
        }
        if (c.eat(',')) continue;
        if (!c.eat('}')) { err = path + ": unclosed safetensors root object"; return false; }
        break;
    }
    return true;
}

std::string join_i64(const std::vector<int64_t>& v) {
    std::ostringstream oss;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ',';
        oss << v[i];
    }
    return oss.str();
}

std::string fmt_double(double d) {
    std::ostringstream oss;
    oss.precision(17);
    oss << d;
    return oss.str();
}

bool is_engram_arch(const GgufHeader& g) {
    auto it = g.kv.find("general.architecture");
    if (it == g.kv.end()) return false;
    const std::string& a = it->second.s;
    return a == "engram" || (a.size() >= 7 && a.compare(a.size() - 7, 7, "-engram") == 0);
}

bool is_dflash_arch(const GgufHeader& g) {
    auto it = g.kv.find("general.architecture");
    return it != g.kv.end() && it->second.s == "dflash";
}

bool is_clip_arch(const GgufHeader& g) {
    auto it = g.kv.find("general.architecture");
    return it != g.kv.end() && it->second.s == "clip";
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

const std::unordered_map<std::string, std::string>& layer_tensor_map() {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"attn_norm.weight", "attn_norm.weight"},
        {"attn_sinks.weight", "attn.attn_sink"},
        {"attn_q_a.weight", "attn.wq_a.weight"},
        {"attn_q_a_norm.weight", "attn.q_norm.weight"},
        {"attn_q_b.weight", "attn.wq_b.weight"},
        {"attn_kv.weight", "attn.wkv.weight"},
        {"attn_kv_a_norm.weight", "attn.kv_norm.weight"},
        {"attn_output_a.weight", "attn.wo_a.slice"},
        {"attn_output_b.weight", "attn.wo_b.weight"},
        {"attn_compressor_kv.weight", "attn.compressor.wkv.weight"},
        {"attn_compressor_gate.weight", "attn.compressor.wgate.weight"},
        {"attn_compressor_norm.weight", "attn.compressor.norm.weight"},
        {"indexer.attn_q_b.weight", "attn.indexer.wq_b.weight"},
        {"indexer.attn_k.weight", "attn.indexer.wk.weight"},
        {"indexer.k_norm.weight", "attn.indexer.k_norm.weight"},
        {"indexer.proj.weight", "attn.indexer.weights_proj.weight"},
        {"hc_attn_fn.weight", "hc_attn_fn"},
        {"hc_attn_base.weight", "hc_attn_base"},
        {"hc_attn_scale.weight", "hc_attn_scale"},
        {"hc_ffn_fn.weight", "hc_ffn_fn"},
        {"hc_ffn_base.weight", "hc_ffn_base"},
        {"hc_ffn_scale.weight", "hc_ffn_scale"},
        {"ffn_norm.weight", "ffn_norm.weight"},
        {"ffn_gate_inp.weight", "ffn.gate.weight"},
        {"exp_probs_b.bias", "ffn.gate.bias"},
        {"exp_probs_b_vl.bias", "ffn.gate.bias_vl"},
        {"ffn_gate_shexp.weight", "ffn.shared_experts.w1.weight"},
        {"ffn_up_shexp.weight", "ffn.shared_experts.w3.weight"},
        {"ffn_down_shexp.weight", "ffn.shared_experts.w2.weight"},
        {"ffn_gate_exps.weight", "ffn.experts.w1"},
        {"ffn_up_exps.weight", "ffn.experts.w3"},
        {"ffn_down_exps.weight", "ffn.experts.w2"},
        {"engram_embd.weight", "engram.embed.weight"},
        {"engram_kv.weight", "engram.wkv.weight"},
        {"engram_gate.weight", "engram.gate.weight"},
        {"engram_wkv.weight", "engram.wkv.weight"},
        {"engram_q.weight", "engram.q_weight"},
        {"engram_k.weight", "engram.k_weight"},
    };
    return kMap;
}

const GgufVal* kv_get_alias(const std::unordered_map<std::string, GgufVal>& kv, const std::string& arch,
                            const std::string& key) {
    static const std::unordered_map<std::string, std::vector<std::string>> kAliases = {
        {"attention.kv_source_layers", {"kv_source_layer_ids"}},
        {"attention.indexer.source_layers", {"index_source_layer_ids"}},
        {"attention.indexer.candidate_source_layer", {"attention.candidate_source_layer_id"}},
        {"attention.indexer.candidate_top_k_blocks", {"attention.candidate_topk_blocks"}},
        {"attention.indexer.candidate_block_size", {"attention.candidate_block_size"}},
        {"dspark.target_layers", {"dspark_target_layer_ids"}},
        {"dspark.block_size", {"dspark_block_size"}},
        {"dspark.noise_token_id", {"dspark_noise_token_id"}},
        {"dspark.markov_rank", {"dspark_markov_rank"}},
        {"dspark.expert_count", {"dspark_n_routed_experts"}},
        {"dspark.expert_used_count", {"dspark_num_experts_per_tok"}},
        {"engram.layers", {"engram_layer_ids", "engram.layer_ids"}},
        {"engram.max_ngram_size", {"engram_max_ngram_size"}},
        {"engram.head_count", {"engram_n_heads"}},
        {"engram.head_dim", {"engram_head_dim", "engram.key_length"}},
        {"engram.pad_token_id", {"engram_pad_token_id", "engram.pad_id"}},
    };
    if (auto it = kv.find(arch + "." + key); it != kv.end()) return &it->second;
    if (auto ait = kAliases.find(key); ait != kAliases.end()) {
        for (const auto& alt : ait->second) {
            if (auto it = kv.find(arch + "." + alt); it != kv.end()) return &it->second;
        }
    }
    return nullptr;
}

void ple_to_engram(std::unordered_map<std::string, GgufVal>& kv, const std::string& arch) {
    if (kv_get_alias(kv, arch, "engram.layers")) return;
    const auto* pl = kv_get_alias(kv, arch, "ple.layers");
    if (!pl || pl->iv.empty()) return;
    const auto* png = kv_get_alias(kv, arch, "ple.ngram_size");
    const auto* phd = kv_get_alias(kv, arch, "ple.heads_per_ngram");
    const auto* poffs = kv_get_alias(kv, arch, "ple.head_offsets");
    const auto* psizes = kv_get_alias(kv, arch, "ple.head_vocab_sizes");
    const auto* pmult = kv_get_alias(kv, arch, "ple.layer_multipliers");
    const auto* pdim = kv_get_alias(kv, arch, "embedding_length_per_layer_input");
    if (!png || !phd || !poffs || !psizes || !pmult || !pdim) return;
    const int64_t ngram = png->as_i64();
    const int64_t heads = phd->as_i64();
    const size_t cols = static_cast<size_t>((ngram - 1) * heads);
    const size_t nl = pl->iv.size();
    if (poffs->iv.size() != nl * cols || psizes->iv.size() != nl * cols) return;
    GgufVal per, rows;
    per.type = ValType::ARRAY; per.elem_type = ValType::I64;
    rows.type = ValType::ARRAY; rows.elem_type = ValType::I64;
    for (size_t i = 0; i < nl; ++i) {
        const int64_t base = poffs->iv[i * cols];
        for (size_t c = 0; c < cols; ++c) per.iv.push_back(poffs->iv[i * cols + c] - base);
        rows.iv.push_back(poffs->iv[(i + 1) * cols - 1] + psizes->iv[(i + 1) * cols - 1] - base);
    }
    kv[arch + ".engram.layers"] = *pl;
    kv[arch + ".engram.max_ngram_size"] = *png;
    kv[arch + ".engram.head_count"] = *phd;
    kv[arch + ".engram.head_dim"] = *pdim;
    kv[arch + ".engram.multipliers"] = *pmult;
    kv[arch + ".engram.primes"] = *psizes;
    kv[arch + ".engram.offsets"] = std::move(per);
    kv[arch + ".engram.num_embeddings"] = std::move(rows);
}

void int_tensors_to_engram(const std::vector<GgufHeader>& gs, std::unordered_map<std::string, GgufVal>& kv,
                           const std::string& arch) {
    struct Spec { const char* key; bool is_i32; };
    static const std::unordered_map<std::string, Spec> kWant = {
        {"engram_token_map.weight", {"token_map", true}},
        {"engram_primes.weight", {"primes", false}},
        {"engram_offsets.weight", {"offsets", false}},
        {"engram_multipliers.weight", {"multipliers", false}},
    };
    for (const auto& g : gs) {
        for (const auto& t : g.tensors) {
            auto it = kWant.find(t.name);
            if (it == kWant.end()) continue;
            const std::string full_key = arch + ".engram." + it->second.key;
            if (kv.count(full_key)) continue;
            uint64_t nel = 1;
            for (uint64_t d : t.dims) nel *= d;
            std::FILE* f = std::fopen(g.path.c_str(), "rb");
            if (!f) continue;
#if defined(_WIN32)
            _fseeki64(f, static_cast<long long>(g.data_start + t.off), SEEK_SET);
#else
            std::fseek(f, static_cast<long>(g.data_start + t.off), SEEK_SET);
#endif
            GgufVal v;
            v.type = ValType::ARRAY;
            v.elem_type = it->second.is_i32 ? ValType::I32 : ValType::I64;
            v.iv.resize(static_cast<size_t>(nel));
            bool ok = true;
            if (it->second.is_i32) {
                std::vector<int32_t> tmp(static_cast<size_t>(nel));
                ok = std::fread(tmp.data(), 4, tmp.size(), f) == tmp.size();
                if (ok) for (size_t i = 0; i < tmp.size(); ++i) v.iv[i] = tmp[i];
            } else {
                ok = std::fread(v.iv.data(), 8, v.iv.size(), f) == v.iv.size();
            }
            std::fclose(f);
            if (ok) kv[full_key] = std::move(v);
        }
    }
    // Canonicalize alternate scalar spellings
    const std::pair<const char*, const char*> kAliasPairs[] = {
        {"engram.layers", "engram.layer_ids"},
        {"engram.layers", "engram_layer_ids"},
        {"engram.max_ngram_size", "engram_max_ngram_size"},
        {"engram.head_count", "engram_n_heads"},
        {"engram.head_dim", "engram_head_dim"},
        {"engram.head_dim", "engram.key_length"},
        {"engram.pad_token_id", "engram_pad_token_id"},
        {"engram.pad_token_id", "engram.pad_id"},
    };
    for (const auto& [dst, src] : kAliasPairs) {
        if (!kv.count(arch + "." + dst) && kv.count(arch + "." + src)) {
            kv[arch + "." + dst] = kv[arch + "." + src];
        }
    }
}

bool split_ple_tensor(GgufHeader& g, const std::unordered_map<std::string, GgufVal>& kv,
                      const std::string& arch, std::string& err) {
    auto it = std::find_if(g.tensors.begin(), g.tensors.end(),
                           [](const GgufTensorRec& r) { return r.name == "per_layer_token_embd.weight"; });
    if (it == g.tensors.end()) return true;
    const GgufTensorRec ple = *it;
    const auto* td = gguf_type_desc(ple.type);
    const auto* layers_v = kv_get_alias(kv, arch, "engram.layers");
    std::vector<int64_t> layers = layers_v ? layers_v->iv : std::vector<int64_t>{1, 14};
    std::vector<int64_t> rows;
    if (auto rit = kv.find(arch + ".engram.num_embeddings"); rit != kv.end() && !rit->second.iv.empty()) {
        rows = rit->second.iv;
    } else if (auto pit = kv.find(arch + ".engram.primes"); pit != kv.end() && !pit->second.iv.empty() && !layers.empty()) {
        const size_t cols = pit->second.iv.size() / layers.size();
        for (size_t li = 0; li < layers.size(); ++li) {
            int64_t sum = 0;
            for (size_t c = 0; c < cols; ++c) sum += pit->second.iv[li * cols + c];
            rows.push_back(sum);
        }
    } else if (layers.size() == 2 && ple.dims.size() == 2 && ple.dims[1] == (384006168ull + 384016682ull)) {
        rows = {384006168, 384016682};
    }
    int64_t total_rows = 0;
    for (int64_t r : rows) total_rows += r;
    if (!td || ple.dims.size() != 2 || rows.size() != layers.size() || static_cast<uint64_t>(total_rows) != ple.dims[1]) {
        err = g.path + ": per_layer_token_embd.weight cannot split into Engram layers";
        return false;
    }
    if (ple.dims[0] % static_cast<uint64_t>(td->elems) != 0) {
        err = g.path + ": per_layer_token_embd.weight row width not divisible by block size";
        return false;
    }
    const uint64_t row_b = (ple.dims[0] / static_cast<uint64_t>(td->elems)) * static_cast<uint64_t>(td->bytes);
    g.tensors.erase(it);
    uint64_t start = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        GgufTensorRec part;
        part.name = "blk." + std::to_string(layers[i]) + ".engram_embd.weight";
        part.type = ple.type;
        part.dims = {ple.dims[0], static_cast<uint64_t>(rows[i])};
        part.off = ple.off + start * row_b;
        g.tensors.push_back(std::move(part));
        start += static_cast<uint64_t>(rows[i]);
    }
    return true;
}

bool discover_model_shards(const std::string& model_path, std::vector<std::string>& out_paths,
                           std::string& model_dir, std::string& err) {
    out_paths.clear();
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(model_path), ec);
    if (ec || !fs::exists(p, ec)) {
        err = model_path + ": path does not exist";
        return false;
    }
    if (fs::is_directory(p, ec)) {
        model_dir = p.string();
        for (const auto& ent : fs::directory_iterator(p, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (ends_with(fn, ".gguf")) out_paths.push_back(ent.path().string());
        }
        std::sort(out_paths.begin(), out_paths.end());
        if (out_paths.empty()) {
            err = model_path + ": no .gguf files found in directory";
            return false;
        }
        return true;
    }
    model_dir = p.parent_path().string();
    const std::string fname = p.filename().string();
    static const std::regex kSplitRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (std::regex_match(fname, m, kSplitRe)) {
        const std::string prefix = m[1].str();
        const int total = std::atoi(m[3].str().c_str());
        if (total > 1 && total <= 256) {
            for (int i = 1; i <= total; ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
                fs::path cand = p.parent_path() / (prefix + buf);
                if (fs::is_regular_file(cand, ec)) out_paths.push_back(cand.string());
            }
            if (!out_paths.empty()) return true;
        }
    }
    out_paths.push_back(p.string());
    return true;
}

std::vector<std::string> split_comma_paths(const std::string& spec) {
    std::vector<std::string> res;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(item);
    }
    return res;
}

bool match_engram_safetensors_tensor(const std::string& name, int& layer_out, bool& is_scale) {
    static const std::regex kReW1(R"(^(?:model\.)?layers\.(\d+)\.engram\.(?:embed|embedding|embeddings|engram_embeddings)\.weight$)");
    static const std::regex kReW2(R"(^blk\.(\d+)\.engram_embd\.weight$)");
    static const std::regex kReS1(R"(^(?:model\.)?layers\.(\d+)\.engram\.(?:embed|embedding|embeddings|engram_embeddings)\.scale$)");
    static const std::regex kReS2(R"(^blk\.(\d+)\.engram_embd\.scale$)");
    std::smatch m;
    if (std::regex_match(name, m, kReW1) || std::regex_match(name, m, kReW2)) {
        layer_out = std::atoi(m[1].str().c_str());
        is_scale = false;
        return true;
    }
    if (std::regex_match(name, m, kReS1) || std::regex_match(name, m, kReS2)) {
        layer_out = std::atoi(m[1].str().c_str());
        is_scale = true;
        return true;
    }
    return false;
}

int add_file_unique(std::vector<std::string>& files, const std::string& abs_path) {
    for (size_t i = 0; i < files.size(); ++i) {
        if (files[i] == abs_path) return static_cast<int>(i);
    }
    files.push_back(abs_path);
    return static_cast<int>(files.size() - 1);
}

bool register_gguf_tensors(const GgufHeader& g, int fi, const std::string& blk_prefix, int o_groups,
                           bool is_dspark, int dspark_nb, DirectPackData& out, std::string& err) {
    const auto& lmap = layer_tensor_map();
    static const std::unordered_map<std::string, std::string> kGlobal = {
        {"token_embd.weight", "embed.weight"},
        {"output_norm.weight", "norm.weight"},
        {"output.weight", "head.weight"},
    };
    std::unordered_map<std::string, std::string> dspark_head;
    if (is_dspark) {
        const std::string last = "mtp." + std::to_string(std::max(0, dspark_nb - 1));
        dspark_head = {
            {"fc.weight", "mtp.0.main_proj.weight"},
            {"enc.output_norm.weight", "mtp.0.main_norm.weight"},
            {"output_norm.weight", last + ".norm.weight"},
            {"conf_proj.weight", last + ".confidence_head.proj.weight"},
            {"markov_w1.weight", last + ".markov_head.embed.weight"},
            {"markov_w2.weight", last + ".markov_head.head.weight"},
        };
    }

    for (const auto& rec : g.tensors) {
        const auto* td = gguf_type_desc(rec.type);
        if (!td) {
            if (is_meta_int_tensor_type(rec.type)) continue;
            err = g.path + ": tensor " + rec.name + " has unsupported GGUF type " + std::to_string(rec.type);
            return false;
        }
        uint64_t nel = 1;
        for (uint64_t d : rec.dims) nel *= d;
        if (rec.dims.empty() || rec.dims[0] % static_cast<uint64_t>(td->elems) != 0) {
            err = g.path + ": tensor " + rec.name + " inner dim not divisible by block size";
            return false;
        }
        const uint64_t nbytes = (nel / static_cast<uint64_t>(td->elems)) * static_cast<uint64_t>(td->bytes);
        if (g.data_start + rec.off + nbytes > g.file_size) {
            err = g.path + ": tensor " + rec.name + " extends past EOF (truncated download?)";
            return false;
        }

        std::string ck;
        if (rec.name.rfind("blk.", 0) == 0) {
            const size_t dot2 = rec.name.find('.', 4);
            if (dot2 == std::string::npos) continue;
            const std::string idx = rec.name.substr(4, dot2 - 4);
            const std::string sub = rec.name.substr(dot2 + 1);
            auto it = lmap.find(sub);
            if (it == lmap.end()) continue;
            ck = blk_prefix + idx + "." + it->second;
        } else if (is_dspark) {
            auto it = dspark_head.find(rec.name);
            if (it == dspark_head.end()) continue;
            ck = it->second;
        } else {
            auto it = kGlobal.find(rec.name);
            if (it == kGlobal.end()) continue;
            ck = it->second;
        }

        // Convert GGUF dims (innermost first) to outermost-first row-major shape.
        // GSQ-RCO writes some dense matrices as [K, N, 1, 1]. The extra 1s are not a batch.
        std::vector<int64_t> shape(rec.dims.size());
        for (size_t d = 0; d < rec.dims.size(); ++d) {
            shape[d] = static_cast<int64_t>(rec.dims[rec.dims.size() - 1 - d]);
        }
        while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
        const uint64_t base = g.data_start + rec.off;

        if (ends_with(ck, ".attn.wo_a.slice")) {
            if (o_groups <= 0) {
                err = g.path + ": missing output_group_count for " + rec.name;
                return false;
            }
            if (shape.size() == 3 && shape[0] == o_groups) {
                shape = {shape[0] * shape[1], shape[2]};
            }
            if (shape.size() != 2 || shape[0] % o_groups != 0) {
                err = g.path + ": " + rec.name + " shape does not split by o_groups=" + std::to_string(o_groups);
                return false;
            }
            const uint64_t part = nbytes / static_cast<uint64_t>(o_groups);
            for (int gi = 0; gi < o_groups; ++gi) {
                DirectTensor dt;
                dt.dtype = td->name;
                dt.file = fi;
                dt.off = base + static_cast<uint64_t>(gi) * part;
                dt.bytes = part;
                dt.shape = {shape[0] / o_groups, shape[1]};
                out.tensors[ck + "." + std::to_string(gi) + ".weight"] = std::move(dt);
            }
            continue;
        }
        if (ck.find(".ffn.experts.") != std::string::npos) {
            if (shape.size() != 3 || shape[0] <= 0) {
                err = g.path + ": " + rec.name + " expected 3D expert tensor";
                return false;
            }
            const int64_t n_exp = shape[0];
            const uint64_t part = nbytes / static_cast<uint64_t>(n_exp);
            const size_t dot = ck.rfind('.');
            const std::string pre = ck.substr(0, dot);
            const std::string role = ck.substr(dot + 1);
            for (int64_t e = 0; e < n_exp; ++e) {
                DirectTensor dt;
                dt.dtype = td->name;
                dt.file = fi;
                dt.off = base + static_cast<uint64_t>(e) * part;
                dt.bytes = part;
                dt.shape = {shape[1], shape[2]};
                out.tensors[pre + "." + std::to_string(e) + "." + role + ".weight"] = std::move(dt);
            }
            continue;
        }
        DirectTensor dt;
        dt.dtype = td->name;
        dt.file = fi;
        dt.off = base;
        dt.bytes = nbytes;
        dt.shape = std::move(shape);
        out.tensors[ck] = std::move(dt);
    }
    return true;
}

bool load_engram_source(const std::string& engram_spec, const std::string& arch,
                        std::unordered_map<std::string, GgufVal>& kv,
                        DirectPackData& out, std::string& err) {
    std::vector<std::string> raw_inputs = split_comma_paths(engram_spec);
    std::vector<std::string> sf_files, gguf_files;
    std::error_code ec;
    for (const auto& item : raw_inputs) {
        fs::path p = fs::absolute(fs::path(item), ec);
        if (ec || !fs::exists(p, ec)) {
            err = item + ": --engram path does not exist";
            return false;
        }
        if (fs::is_directory(p, ec)) {
            for (const auto& ent : fs::directory_iterator(p, ec)) {
                if (!ent.is_regular_file()) continue;
                const std::string fn = ent.path().filename().string();
                if (ends_with(fn, ".safetensors")) sf_files.push_back(ent.path().string());
                else if (ends_with(fn, ".gguf")) gguf_files.push_back(ent.path().string());
            }
        } else {
            const std::string s = p.string();
            if (ends_with(s, ".safetensors")) sf_files.push_back(s);
            else if (ends_with(s, ".gguf")) gguf_files.push_back(s);
            else {
                err = s + ": --engram file must be .safetensors or .gguf";
                return false;
            }
        }
    }
    std::sort(sf_files.begin(), sf_files.end());
    std::sort(gguf_files.begin(), gguf_files.end());

    // Format 1: Official DeepSeek-V4.1-Flash-1214 safetensors (model-00047/48-of-00048.safetensors):
    // supports BOTH MXFP8 (F8_E4M3 weight + F8_E8M0 scale -> fmt 3) AND BF16 (fmt 4).
    if (!sf_files.empty()) {
        int found = 0;
        for (const auto& sf_path : sf_files) {
            uint64_t data_base = 0, file_size = 0;
            std::vector<SfTensor> tensors;
            if (!parse_safetensors_header(sf_path, data_base, file_size, tensors, err)) return false;
            const int fi = add_file_unique(out.files, sf_path);
            for (const auto& st : tensors) {
                int layer = -1;
                bool is_scale = false;
                if (!match_engram_safetensors_tensor(st.name, layer, is_scale)) continue;
                if (st.shape.size() != 2 || st.off_end <= st.off_begin || data_base + st.off_end > file_size) {
                    err = sf_path + ": Engram tensor " + st.name + " has invalid shape or offsets";
                    return false;
                }
                const uint64_t bytes = st.off_end - st.off_begin;
                const uint64_t elems = static_cast<uint64_t>(st.shape[0]) * static_cast<uint64_t>(st.shape[1]);
                if (is_scale) {
                    if (st.dtype != "F8_E8M0" && st.dtype != "U8") {
                        err = sf_path + ": Engram scale " + st.name + " has dtype " + st.dtype + " (expected F8_E8M0/U8)";
                        return false;
                    }
                    if (bytes != elems) {
                        err = sf_path + ": Engram scale " + st.name + " byte size mismatch";
                        return false;
                    }
                    DirectTensor dt;
                    dt.dtype = "E8M0";
                    dt.file = fi;
                    dt.off = data_base + st.off_begin;
                    dt.bytes = bytes;
                    dt.shape = st.shape;
                    out.tensors["layers." + std::to_string(layer) + ".engram.embed.scale"] = std::move(dt);
                    continue;
                }
                if (st.dtype == "BF16") {
                    if (bytes != elems * 2ull) {
                        err = sf_path + ": Engram BF16 tensor " + st.name + " byte size mismatch";
                        return false;
                    }
                    DirectTensor dt;
                    dt.dtype = "BF16";
                    dt.file = fi;
                    dt.off = data_base + st.off_begin;
                    dt.bytes = bytes;
                    dt.shape = st.shape;
                    out.tensors["layers." + std::to_string(layer) + ".engram.embed.weight"] = std::move(dt);
                    out.engram_format = "BF16";
                    ++found;
                } else if (st.dtype == "F8_E4M3" || st.dtype == "U8") {
                    if (bytes != elems) {
                        err = sf_path + ": Engram FP8 tensor " + st.name + " byte size mismatch";
                        return false;
                    }
                    DirectTensor dt;
                    dt.dtype = "FP8";
                    dt.file = fi;
                    dt.off = data_base + st.off_begin;
                    dt.bytes = bytes;
                    dt.shape = st.shape;
                    out.tensors["layers." + std::to_string(layer) + ".engram.embed.weight"] = std::move(dt);
                    out.engram_format = "MXFP8_SF";
                    ++found;
                } else {
                    err = sf_path + ": Engram tensor " + st.name + " has unsupported dtype " + st.dtype +
                          " (expected F8_E4M3 or BF16)";
                    return false;
                }
            }
        }
        if (found == 0) {
            err = engram_spec + ": no Engram embedding tensors found in safetensors files";
            return false;
        }
        return true;
    }

    // Formats 2 & 3 (+ MXFP8/Q6_K/BF16): Engram GGUF (per_layer_token_embd.weight or blk.*.engram_embd/engram_embed/ple.weight)
    if (!gguf_files.empty()) {
        std::vector<GgufHeader> egs;
        for (const auto& gp : gguf_files) {
            GgufHeader g;
            if (!parse_gguf_header(gp, g, err)) return false;
            for (const auto& [k, v] : g.kv) {
                if (k.find(".engram.") != std::string::npos || k.find(".ple.") != std::string::npos ||
                    ends_with(k, ".embedding_length_per_layer_input")) {
                    kv.emplace(k, v);
                }
            }
            egs.push_back(std::move(g));
        }
        ple_to_engram(kv, arch);
        int_tensors_to_engram(egs, kv, arch);
        int found = 0;
        for (auto& g : egs) {
            if (!split_ple_tensor(g, kv, arch, err)) return false;
            const int fi = add_file_unique(out.files, g.path);
            for (const auto& rec : g.tensors) {
                const bool is_eg = rec.name.rfind("blk.", 0) == 0 &&
                                   (ends_with(rec.name, ".engram_embd.weight") ||
                                    ends_with(rec.name, ".engram_embed.weight") ||
                                    ends_with(rec.name, ".ple.weight"));
                if (!is_eg) continue;
                const auto* td = gguf_type_desc(rec.type);
                if (!td) {
                    err = g.path + ": unsupported Engram tensor type " + std::to_string(rec.type);
                    return false;
                }
                const size_t dot2 = rec.name.find('.', 4);
                const std::string idx = rec.name.substr(4, dot2 - 4);
                uint64_t nel = 1;
                for (uint64_t d : rec.dims) nel *= d;
                const uint64_t nbytes = (nel / static_cast<uint64_t>(td->elems)) * static_cast<uint64_t>(td->bytes);
                if (g.data_start + rec.off + nbytes > g.file_size) {
                    err = g.path + ": Engram tensor " + rec.name + " extends past EOF";
                    return false;
                }
                DirectTensor dt;
                dt.dtype = td->name;
                dt.file = fi;
                dt.off = g.data_start + rec.off;
                dt.bytes = nbytes;
                dt.shape = {static_cast<int64_t>(rec.dims[1]), static_cast<int64_t>(rec.dims[0])};
                out.tensors["layers." + idx + ".engram.embed.weight"] = std::move(dt);
                out.engram_format = td->name;
                ++found;
            }
        }
        if (found == 0) {
            err = engram_spec + ": no Engram embedding tensors found in GGUF files";
            return false;
        }
        return true;
    }

    err = engram_spec + ": no .safetensors or .gguf files found";
    return false;
}

bool load_dspark_gguf(const std::string& path, const std::string& arch, int o_groups,
                      std::unordered_map<std::string, GgufVal>& kv, DirectPackData& out, std::string& err) {
    GgufHeader dg;
    if (!parse_gguf_header(path, dg, err)) return false;
    if (!is_dflash_arch(dg)) {
        err = path + ": not a DSpark (general.architecture=dflash) GGUF";
        return false;
    }
    const std::pair<const char*, const char*> kDsparkKeys[] = {
        {"block_size", "block_size"},
        {"expert_count", "expert_count"},
        {"expert_used_count", "expert_used_count"},
        {"target_layers", "target_layers"},
    };
    for (const auto& [dst, src] : kDsparkKeys) {
        if (auto it = dg.kv.find(std::string("dflash.") + src); it != dg.kv.end()) {
            kv.emplace(arch + ".dspark." + dst, it->second);
        }
    }
    // DeepSeek-V4.1-Flash DSpark-3 defaults if omitted in model GGUF
    if (!kv_get_alias(kv, arch, "dspark.noise_token_id")) {
        GgufVal v; v.type = ValType::I32; v.i = 128799; v.u = 128799;
        kv[arch + ".dspark.noise_token_id"] = v;
    }
    if (!kv_get_alias(kv, arch, "dspark.markov_rank")) {
        int64_t rank = 256;
        for (const auto& rec : dg.tensors) {
            if (rec.name.find("markov") != std::string::npos && rec.dims.size() == 2) {
                rank = static_cast<int64_t>(rec.dims[0]);
                break;
            }
        }
        GgufVal v; v.type = ValType::I32; v.i = rank; v.u = static_cast<uint64_t>(rank);
        kv[arch + ".dspark.markov_rank"] = v;
    }
    int nb = 3;
    if (auto it = dg.kv.find("dflash.block_count"); it != dg.kv.end() && it->second.is_int()) {
        nb = static_cast<int>(it->second.as_i64());
    }
    const int fi = add_file_unique(out.files, fs::absolute(fs::path(path)).string());
    if (!register_gguf_tensors(dg, fi, "mtp.", o_groups, true, nb, out, err)) return false;
    out.has_dspark = true;
    return true;
}

bool load_mmproj_gguf(const std::string& path, const std::unordered_map<std::string, GgufVal>& kv,
                      DirectPackData& out, std::string& err) {
    GgufHeader mg;
    if (!parse_gguf_header(path, mg, err)) return false;
    auto pit = mg.kv.find("clip.projector_type");
    if (pit == mg.kv.end() || pit->second.s != "deepseek41v") {
        err = path + ": not a DeepSeek-V4.1 vision mmproj GGUF (clip.projector_type != deepseek41v)";
        return false;
    }
    static const std::unordered_map<std::string, std::string> kFix = {
        {"v.patch_embd.weight", "vision.patch_embed.proj.weight"},
        {"v.patch_embd.bias", "vision.patch_embed.proj.bias"},
        {"v.post_ln.weight", "vision.norm.weight"},
        {"mm.1.weight", "aligner.w1.weight"},
        {"mm.1.bias", "aligner.w1.bias"},
        {"mm.2.weight", "aligner.w2.weight"},
        {"mm.2.bias", "aligner.w2.bias"},
        {"v.token_embd.img_start", "image_start"},
        {"v.image_newline", "image_newline"},
        {"v.token_embd.img_end", "image_end"},
    };
    static const std::unordered_map<std::string, std::string> kBlk = {
        {"ln1.weight", "norm1.weight"},
        {"ln2.weight", "norm2.weight"},
        {"attn_qkv.weight", "attn.wqkv.weight"},
        {"attn_qkv.bias", "attn.wqkv.bias"},
        {"attn_out.weight", "attn.wo.weight"},
        {"attn_out.bias", "attn.wo.bias"},
        {"ffn_gate.weight", "mlp.gate.weight"},
        {"ffn_up.weight", "mlp.up.weight"},
        {"ffn_down.weight", "mlp.w2.weight"},
    };
    const int fi = add_file_unique(out.files, fs::absolute(fs::path(path)).string());
    for (const auto& rec : mg.tensors) {
        const auto* td = gguf_type_desc(rec.type);
        if (!td) {
            err = path + ": mmproj tensor " + rec.name + " has unsupported type " + std::to_string(rec.type);
            return false;
        }
        std::string ck;
        if (rec.name.rfind("v.blk.", 0) == 0) {
            const size_t dot2 = rec.name.find('.', 6);
            if (dot2 == std::string::npos) continue;
            const std::string idx = rec.name.substr(6, dot2 - 6);
            const std::string sub = rec.name.substr(dot2 + 1);
            auto it = kBlk.find(sub);
            if (it == kBlk.end()) continue;
            ck = "vision.blocks." + idx + "." + it->second;
        } else {
            auto it = kFix.find(rec.name);
            if (it == kFix.end()) continue;
            ck = it->second;
        }
        uint64_t nel = 1;
        for (uint64_t d : rec.dims) nel *= d;
        const uint64_t nbytes = (nel / static_cast<uint64_t>(td->elems)) * static_cast<uint64_t>(td->bytes);
        if (mg.data_start + rec.off + nbytes > mg.file_size) {
            err = path + ": mmproj tensor " + rec.name + " extends past EOF";
            return false;
        }
        std::vector<int64_t> shape(rec.dims.size());
        for (size_t d = 0; d < rec.dims.size(); ++d) {
            shape[d] = static_cast<int64_t>(rec.dims[rec.dims.size() - 1 - d]);
        }
        if (rec.name == "v.patch_embd.weight" && !shape.empty() && shape[0] > 0) {
            shape = {shape[0], static_cast<int64_t>(nel / static_cast<uint64_t>(shape[0]))};
        }
        DirectTensor dt;
        dt.dtype = td->name;
        dt.file = fi;
        dt.off = mg.data_start + rec.off;
        dt.bytes = nbytes;
        dt.shape = std::move(shape);
        out.tensors[ck] = std::move(dt);
    }
    auto vk = [&](const char* k, int64_t def) -> int64_t {
        auto it = mg.kv.find(std::string("clip.vision.") + k);
        return (it != mg.kv.end() && it->second.is_int()) ? it->second.as_i64() : def;
    };
    int64_t img_id = -1;
    if (auto it = kv.find("tokenizer.ggml.tokens"); it != kv.end()) {
        for (size_t i = 0; i < it->second.sv.size(); ++i) {
            if (it->second.sv[i] == "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>") {
                img_id = static_cast<int64_t>(i);
                break;
            }
        }
    }
    out.kv["vision.num_hidden_layers"] = std::to_string(vk("block_count", 32));
    out.kv["vision.hidden_size"] = std::to_string(vk("embedding_length", 1024));
    out.kv["vision.num_attention_heads"] = std::to_string(vk("attention.head_count", 16));
    out.kv["vision.intermediate_size"] = std::to_string(vk("feed_forward_length", 2816));
    out.kv["vision.patch_size"] = std::to_string(vk("patch_size", 14));
    out.kv["vision.downsample_ratio"] = std::to_string(vk("projector.scale_factor", 3));
    out.kv["vision.rope_theta"] = "10000";
    out.kv["vision.max_image_tokens"] = "1024";
    out.kv["vision.min_pixels"] = std::to_string(vk("image_min_pixels", 0));
    if (img_id >= 0) out.kv["image_token_id"] = std::to_string(img_id);
    out.has_vision = true;
    return true;
}

}  // namespace

bool ds4_is_abs_path(const std::string& p) {
    if (p.empty()) return false;
    if (p[0] == '/' || p[0] == '\\') return true;
    if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':') return true;
    return false;
}

bool load_direct_gguf(const DirectLoadRequest& req, DirectPackData& out, std::string& err) {
    out = DirectPackData{};
    std::vector<std::string> shard_paths;
    if (!discover_model_shards(req.model_path, shard_paths, out.model_dir, err)) return false;

    std::vector<GgufHeader> gs;
    std::unordered_map<std::string, GgufVal> kv;
    std::string arch;
    for (const auto& sp : shard_paths) {
        GgufHeader g;
        if (!parse_gguf_header(sp, g, err, req.load_vision && !req.mmproj_path.empty())) return false;
        if (is_engram_arch(g) || is_dflash_arch(g) || is_clip_arch(g)) {
            // Standalone companion file sitting in the same folder; skip from main model shards.
            continue;
        }
        if (arch.empty()) {
            if (auto it = g.kv.find("general.architecture"); it != g.kv.end() && it->second.s == "deepseek41") {
                arch = it->second.s;
                kv = g.kv;
            }
        }
        gs.push_back(std::move(g));
    }
    if (gs.empty() || arch.empty()) {
        err = req.model_path + ": not a DeepSeek-V4.1 (general.architecture=deepseek41) GGUF";
        return false;
    }

    // Optional --engram-meta GGUF for hash metadata
    if (!req.engram_meta_path.empty()) {
        GgufHeader mg;
        if (!parse_gguf_header(req.engram_meta_path, mg, err)) return false;
        for (const auto& [k, v] : mg.kv) {
            if (k.find(".engram.") != std::string::npos || k.find(".ple.") != std::string::npos ||
                ends_with(k, ".embedding_length_per_layer_input")) {
                kv.emplace(k, v);
            }
        }
        int_tensors_to_engram({mg}, kv, arch);
    }

    ple_to_engram(kv, arch);
    int_tensors_to_engram(gs, kv, arch);

    const auto* og_v = kv_get_alias(kv, arch, "attention.output_group_count");
    const int o_groups = og_v ? static_cast<int>(og_v->as_i64()) : 8;

    for (auto& g : gs) {
        if (!split_ple_tensor(g, kv, arch, err)) return false;
        const int fi = add_file_unique(out.files, fs::absolute(fs::path(g.path)).string());
        if (!register_gguf_tensors(g, fi, "layers.", o_groups, false, 0, out, err)) return false;
    }

    // Track if Engram embed weight already came from the model shards
    const auto* eg_layers_v = kv_get_alias(kv, arch, "engram.layers");
    std::vector<int64_t> eg_layers = eg_layers_v ? eg_layers_v->iv : std::vector<int64_t>{};
    auto missing_engram_embed = [&]() -> bool {
        if (eg_layers.empty()) return false;
        for (int64_t il : eg_layers) {
            if (!out.tensors.count("layers." + std::to_string(il) + ".engram.embed.weight")) return true;
        }
        return false;
    };

    if (!req.engram_path.empty()) {
        if (!load_engram_source(req.engram_path, arch, kv, out, err)) return false;
    } else if (missing_engram_embed()) {
        // Auto-detect sibling Engram/ folder beside the model
        std::error_code ec;
        fs::path md(out.model_dir);
        for (const fs::path& cand : {md / "Engram", md.parent_path() / "Engram"}) {
            if (fs::is_directory(cand, ec)) {
                std::string dummy_err;
                if (load_engram_source(cand.string(), arch, kv, out, dummy_err)) break;
            }
        }
    }

    // Record detected Engram format if it came from the main GGUF
    if (out.engram_format.empty() && !eg_layers.empty()) {
        auto it = out.tensors.find("layers." + std::to_string(eg_layers[0]) + ".engram.embed.weight");
        if (it != out.tensors.end()) out.engram_format = it->second.dtype;
    }

    // Optional DSpark-3 GGUF (--dspark FILE.gguf)
    if (req.load_dspark && !req.dspark_path.empty()) {
        if (!load_dspark_gguf(req.dspark_path, arch, o_groups, kv, out, err)) return false;
    }

    // Optional Vision mmproj GGUF (--mmproj FILE.gguf)
    if (req.load_vision && !req.mmproj_path.empty()) {
        if (!load_mmproj_gguf(req.mmproj_path, kv, out, err)) return false;
    }

    // Resolve vocab size from embed.weight
    auto emb_it = out.tensors.find("embed.weight");
    if (emb_it == out.tensors.end() || emb_it->second.shape.size() != 2) {
        err = req.model_path + ": embed.weight (token_embd.weight) missing";
        return false;
    }
    const int64_t vocab = emb_it->second.shape[0];

    // Translate GGUF metadata -> Pack::kv (matching pack_gguf.py / ds4.txt keys)
    auto set_i = [&](const char* out_k, const char* gguf_k, int64_t def) {
        const auto* v = kv_get_alias(kv, arch, gguf_k);
        out.kv[out_k] = std::to_string(v ? v->as_i64() : def);
    };
    auto set_f = [&](const char* out_k, const char* gguf_k, double def) {
        const auto* v = kv_get_alias(kv, arch, gguf_k);
        out.kv[out_k] = fmt_double(v ? v->as_f64() : def);
    };
    auto set_iv = [&](const char* out_k, const char* gguf_k) {
        if (const auto* v = kv_get_alias(kv, arch, gguf_k); v && !v->iv.empty()) {
            out.kv[out_k] = join_i64(v->iv);
        }
    };

    out.kv["format"] = "gguf";
    out.kv["model_dir"] = out.model_dir;
    out.kv["vocab_size"] = std::to_string(vocab);
    set_i("hidden_size", "embedding_length", 5120);
    set_i("num_hidden_layers", "block_count", 40);
    set_i("num_attention_heads", "attention.head_count", 64);
    set_i("head_dim", "attention.key_length", 512);
    set_i("qk_rope_head_dim", "rope.dimension_count", 64);
    set_i("q_lora_rank", "attention.q_lora_rank", 1280);
    set_i("o_lora_rank", "attention.output_lora_rank", 1024);
    set_i("o_groups", "attention.output_group_count", 8);
    set_i("n_routed_experts", "expert_count", 384);
    set_i("num_experts_per_tok", "expert_used_count", 6);
    set_i("moe_intermediate_size", "expert_feed_forward_length", 2304);
    set_i("sliding_window", "attention.sliding_window", 128);
    set_i("hc_mult", "hyper_connection.count", 4);
    set_i("hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations", 20);
    set_f("hc_eps", "hyper_connection.epsilon", 1e-6);
    set_i("index_n_heads", "attention.indexer.head_count", 32);
    set_i("index_head_dim", "attention.indexer.key_length", 128);
    set_i("index_topk", "attention.indexer.top_k", 512);
    set_i("candidate_source_layer_id", "attention.indexer.candidate_source_layer", 20);
    set_i("candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks", 2048);
    set_i("candidate_block_size", "attention.indexer.candidate_block_size", 8);
    set_i("rope_scaling.original_max_position_embeddings", "rope.scaling.original_context_length", 4096);
    set_f("rope_scaling.factor", "rope.scaling.factor", 256.0);
    set_f("rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast", 32.0);
    set_f("rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow", 1.0);
    set_f("rms_norm_eps", "attention.layer_norm_rms_epsilon", 1e-6);
    set_f("routed_scaling_factor", "expert_weights_scale", 1.5);
    set_f("rope_theta", "rope.freq_base", 10000.0);
    set_f("compress_rope_theta", "attention.compress_rope_freq_base", 10000.0);
    set_i("max_position_embeddings", "context_length", 1048576);
    set_i("dspark_block_size", "dspark.block_size", 0);
    set_i("dspark_noise_token_id", "dspark.noise_token_id", 128799);
    set_i("dspark_markov_rank", "dspark.markov_rank", 0);
    set_i("dspark_n_routed_experts", "dspark.expert_count", 0);
    set_i("dspark_num_experts_per_tok", "dspark.expert_used_count", 0);

    if (auto it = kv.find("tokenizer.ggml.eos_token_id"); it != kv.end() && it->second.is_int()) {
        out.kv["eos_token_id"] = std::to_string(it->second.as_i64());
    } else {
        out.kv["eos_token_id"] = "1";
    }
    if (const auto* cl = kv_get_alias(kv, arch, "swiglu_clamp_exp"); cl && !cl->fv.empty()) {
        out.kv["swiglu_limit"] = fmt_double(cl->fv[0]);
    } else {
        out.kv["swiglu_limit"] = "10.0";
    }

    set_iv("compress_ratios", "attention.compress_ratios");
    set_iv("kv_source_layer_ids", "attention.kv_source_layers");
    set_iv("index_source_layer_ids", "attention.indexer.source_layers");
    set_iv("engram_layer_ids", "engram.layers");
    set_iv("dspark_target_layer_ids", "dspark.target_layers");

    // Populate Engram hash tables in memory (same layout as engram.bin)
    const auto* eg_l = kv_get_alias(kv, arch, "engram.layers");
    if (eg_l && !eg_l->iv.empty()) {
        const auto* ng_v = kv_get_alias(kv, arch, "engram.max_ngram_size");
        const auto* nh_v = kv_get_alias(kv, arch, "engram.head_count");
        const auto* hd_v = kv_get_alias(kv, arch, "engram.head_dim");
        const auto* pad_v = kv_get_alias(kv, arch, "engram.pad_token_id");
        const auto* tm_v = kv_get_alias(kv, arch, "engram.token_map");
        const auto* mu_v = kv_get_alias(kv, arch, "engram.multipliers");
        const auto* pr_v = kv_get_alias(kv, arch, "engram.primes");
        const auto* of_v = kv_get_alias(kv, arch, "engram.offsets");
        if (!tm_v || !mu_v || !pr_v || !of_v || tm_v->iv.empty()) {
            err = "Engram hash metadata (token_map/multipliers/primes/offsets) missing from GGUF; pass --engram-meta <gguf>";
            return false;
        }
        const int nl = static_cast<int>(eg_l->iv.size());
        const int ngram = ng_v ? static_cast<int>(ng_v->as_i64()) : 4;
        const int heads = nh_v ? static_cast<int>(nh_v->as_i64()) : 8;
        const int hd = hd_v ? static_cast<int>(hd_v->as_i64()) : 256;
        const int pad_tok = pad_v ? static_cast<int>(pad_v->as_i64()) : 2;
        const int cols = (ngram - 1) * heads;
        if (static_cast<int>(mu_v->iv.size()) != nl * ngram ||
            static_cast<int>(pr_v->iv.size()) != nl * cols ||
            static_cast<int>(of_v->iv.size()) != nl * cols) {
            err = "Engram hash metadata array sizes do not match layers x ngram x heads";
            return false;
        }
        out.eg_vocab = static_cast<int>(vocab);
        out.eg_layers = nl;
        out.eg_ngram = ngram;
        out.eg_heads = heads;
        out.eg_hd = hd;
        out.eg_map.assign(static_cast<size_t>(vocab), 0);
        const size_t copy_n = std::min(out.eg_map.size(), tm_v->iv.size());
        for (size_t i = 0; i < copy_n; ++i) out.eg_map[i] = static_cast<int32_t>(tm_v->iv[i]);
        out.eg_pad = (pad_tok >= 0 && static_cast<size_t>(pad_tok) < out.eg_map.size()) ? out.eg_map[static_cast<size_t>(pad_tok)] : 0;
        out.eg_mult = mu_v->iv;
        out.eg_primes = pr_v->iv;
        out.eg_off = of_v->iv;
    }

    if (req.verbose) {
        std::fprintf(stderr, "ds4: direct GGUF loaded %zu tensors from %zu file(s) (engram=%s, dspark=%s, vision=%s)\n",
                     out.tensors.size(), out.files.size(),
                     out.engram_format.empty() ? "none" : out.engram_format.c_str(),
                     out.has_dspark ? "yes" : "no",
                     out.has_vision ? "yes" : "no");
    }
    return true;
}

}  // namespace strata::ds4
