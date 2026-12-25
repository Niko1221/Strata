// lora_adapter.hpp — Universal PEFT Safetensors & GGUF LoRA adapter loader for Strata engines.
// Supports:
//   * PEFT directory (adapter_config.json + adapter_model.safetensors; F32, F16, BF16)
//   * Direct .safetensors LoRA file (with optional sibling adapter_config.json)
//   * GGUF LoRA file (*.lora_a / *.lora_b; F32, F16, BF16, Q8_0)
// Normalizes tensor names across MiniCPM5, Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8, and NemoChonk.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

struct LoraConfig {
    int r = 0;
    float lora_alpha = 0.0f;
    float lora_dropout = 0.0f;
    std::string base_model;
    std::string peft_type;
};

struct LoraPair {
    std::string name;      // Canonical GGUF-style projection name, e.g. "blk.0.attn_q"
    std::string raw_name;  // Original tensor prefix
    int layer = -1;
    int expert = -1;
    int rank = 0;
    int in_features = 0;
    int out_features = 0;
    float alpha = 1.0f;
    float scale = 1.0f;        // user_scale * alpha / rank
    std::vector<float> a;      // [rank, in_features] row-major
    std::vector<float> b;      // [out_features, rank] row-major
};

namespace lora_detail {

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t f = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline bool decode_floats_from_dtype(const uint8_t* src, size_t n_bytes, const std::string& dtype,
                                     size_t count, std::vector<float>& out) {
    out.resize(count);
    if (dtype == "F32" || dtype == "float32") {
        if (n_bytes < count * 4) return false;
        std::memcpy(out.data(), src, count * 4);
        return true;
    }
    if (dtype == "F16" || dtype == "float16") {
        if (n_bytes < count * 2) return false;
        for (size_t i = 0; i < count; ++i) out[i] = fp16_to_f32(rd_u16(src + i * 2));
        return true;
    }
    if (dtype == "BF16" || dtype == "bfloat16") {
        if (n_bytes < count * 2) return false;
        for (size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(rd_u16(src + i * 2));
        return true;
    }
    return false;
}

inline bool decode_ggml_tensor(const uint8_t* src, uint32_t ggml_type, size_t count, std::vector<float>& out) {
    out.resize(count);
    switch (ggml_type) {
        case 0: // F32
            std::memcpy(out.data(), src, count * 4);
            return true;
        case 1: // F16
            for (size_t i = 0; i < count; ++i) out[i] = fp16_to_f32(rd_u16(src + i * 2));
            return true;
        case 30: // BF16
            for (size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(rd_u16(src + i * 2));
            return true;
        case 8: { // Q8_0
            if (count % 32 != 0) return false;
            const size_t nb = count / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                const float d = fp16_to_f32(rd_u16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float)qs[i];
            }
            return true;
        }
        default:
            return false;
    }
}

inline void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

inline bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            ++pos;
            switch (s[pos]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(s[pos]); break;
            }
        } else {
            out.push_back(s[pos]);
        }
        ++pos;
    }
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    return true;
}

inline bool parse_json_number_str(const std::string& s, size_t& pos, std::string& num_str) {
    skip_ws(s, pos);
    size_t start = pos;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) ++pos;
    while (pos < s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos] == '.' ||
           s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) {
        ++pos;
    }
    if (pos == start) return false;
    num_str = s.substr(start, pos - start);
    return true;
}

inline bool skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp);
    }
    if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (pos < s.size()) {
            char ch = s[pos];
            if (in_str) {
                if (ch == '\\' && pos + 1 < s.size()) { pos += 2; continue; }
                if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == open) ++depth;
                else if (ch == close) {
                    --depth;
                    ++pos;
                    if (depth == 0) return true;
                    continue;
                }
            }
            ++pos;
        }
        return false;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           !std::isspace((unsigned char)s[pos])) {
        ++pos;
    }
    return true;
}

inline bool parse_int_array(const std::string& s, size_t& pos, std::vector<uint64_t>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    out.clear();
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        std::string num;
        if (!parse_json_number_str(s, pos, num)) return false;
        out.push_back((uint64_t)std::strtoull(num.c_str(), nullptr, 10));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

struct StTensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

inline bool parse_safetensors_header(const std::string& json, std::unordered_map<std::string, StTensorMeta>& out) {
    size_t pos = 0;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') return false;
    ++pos;
    out.clear();
    while (pos < json.size()) {
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == '}') return true;
        std::string tname;
        if (!parse_json_string(json, pos, tname)) return false;
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') return false;
        ++pos;
        skip_ws(json, pos);
        if (tname == "__metadata__") {
            if (!skip_json_value(json, pos)) return false;
        } else {
            if (pos >= json.size() || json[pos] != '{') return false;
            ++pos;
            StTensorMeta meta;
            while (pos < json.size()) {
                skip_ws(json, pos);
                if (pos < json.size() && json[pos] == '}') { ++pos; break; }
                std::string k;
                if (!parse_json_string(json, pos, k)) return false;
                skip_ws(json, pos);
                if (pos >= json.size() || json[pos] != ':') return false;
                ++pos;
                if (k == "dtype") {
                    if (!parse_json_string(json, pos, meta.dtype)) return false;
                } else if (k == "shape") {
                    if (!parse_int_array(json, pos, meta.shape)) return false;
                } else if (k == "data_offsets") {
                    std::vector<uint64_t> offs;
                    if (!parse_int_array(json, pos, offs) || offs.size() != 2) return false;
                    meta.off_begin = offs[0];
                    meta.off_end = offs[1];
                } else {
                    if (!skip_json_value(json, pos)) return false;
                }
                skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ',') ++pos;
            }
            out.emplace(std::move(tname), std::move(meta));
        }
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') ++pos;
    }
    return false;
}

inline void parse_adapter_config_json(const std::string& json, LoraConfig& cfg) {
    size_t pos = 0;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') return;
    ++pos;
    while (pos < json.size()) {
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == '}') break;
        std::string key;
        if (!parse_json_string(json, pos, key)) break;
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') break;
        ++pos;
        skip_ws(json, pos);
        if (key == "r") {
            std::string num;
            if (parse_json_number_str(json, pos, num)) cfg.r = std::atoi(num.c_str());
        } else if (key == "lora_alpha") {
            std::string num;
            if (parse_json_number_str(json, pos, num)) cfg.lora_alpha = (float)std::atof(num.c_str());
        } else if (key == "lora_dropout") {
            std::string num;
            if (parse_json_number_str(json, pos, num)) cfg.lora_dropout = (float)std::atof(num.c_str());
        } else if (key == "base_model_name_or_path") {
            (void)parse_json_string(json, pos, cfg.base_model);
        } else if (key == "peft_type") {
            (void)parse_json_string(json, pos, cfg.peft_type);
        } else {
            if (!skip_json_value(json, pos)) break;
        }
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') ++pos;
    }
}

inline bool parse_int_token(const std::string& s, size_t start, int& val, size_t& end_pos) {
    if (start >= s.size() || !std::isdigit((unsigned char)s[start])) return false;
    char* ep = nullptr;
    long v = std::strtol(s.c_str() + start, &ep, 10);
    if (ep == s.c_str() + start) return false;
    val = (int)v;
    end_pos = (size_t)(ep - s.c_str());
    return true;
}

}  // namespace lora_detail

class LoraAdapter {
public:
    /// Split optional "PATH[:SCALE]" only when full string is not an existing path and suffix is a float.
    static std::pair<std::string, float> split_path_scale(const std::string& spec, float default_scale = 1.0f) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::exists(spec, ec)) return {spec, default_scale};
        const size_t colon = spec.rfind(':');
        if (colon != std::string::npos && colon > 0 && colon + 1 < spec.size()) {
            const std::string tail = spec.substr(colon + 1);
            char* end = nullptr;
            const float sc = std::strtof(tail.c_str(), &end);
            if (end == tail.c_str() + tail.size() && std::isfinite(sc)) {
                return {spec.substr(0, colon), sc};
            }
        }
        return {spec, default_scale};
    }

    /// Normalize PEFT / GGUF tensor names across MiniCPM5, Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8, NemoChonk.
    /// Accepts either full tensor names ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight")
    /// or stripped base names ("model.layers.0.self_attn.q_proj").
    static std::string normalize_name(const std::string& raw, int* out_layer = nullptr, int* out_expert = nullptr) {
        if (out_layer) *out_layer = -1;
        if (out_expert) *out_expert = -1;

        std::string s = raw;
        auto strip_suffix = [&](const std::string& suf) {
            if (s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
                s.resize(s.size() - suf.size());
                return true;
            }
            return false;
        };
        // Strip PEFT / GGUF LoRA suffixes repeatedly in order
        for (int pass = 0; pass < 4; ++pass) {
            bool changed = false;
            changed |= strip_suffix(".weight");
            changed |= strip_suffix(".default");
            changed |= strip_suffix(".lora_A");
            changed |= strip_suffix(".lora_B");
            changed |= strip_suffix(".lora_a");
            changed |= strip_suffix(".lora_b");
            changed |= strip_suffix(".base_layer");
            if (!changed) break;
        }

        auto strip_prefix = [&](const std::string& pfx) {
            if (s.compare(0, pfx.size(), pfx) == 0) {
                s.erase(0, pfx.size());
                return true;
            }
            return false;
        };
        for (int pass = 0; pass < 4; ++pass) {
            bool changed = false;
            changed |= strip_prefix("base_model.model.");
            changed |= strip_prefix("model.language_model.");
            changed |= strip_prefix("language_model.model.");
            changed |= strip_prefix("model.");
            changed |= strip_prefix("transformer.");
            if (!changed) break;
        }

        auto map_proj = [](const std::string& tail) -> std::string {
            if (tail == "self_attn.q_proj" || tail == "attn.q_proj" || tail == "attn_q") return "attn_q";
            if (tail == "self_attn.k_proj" || tail == "attn.k_proj" || tail == "attn_k") return "attn_k";
            if (tail == "self_attn.v_proj" || tail == "attn.v_proj" || tail == "attn_v") return "attn_v";
            if (tail == "self_attn.o_proj" || tail == "attn.o_proj" || tail == "attn_output") return "attn_output";
            if (tail == "self_attn.g_proj" || tail == "self_attn.q_gate_proj" ||
                tail == "self_attn.gate_proj" || tail == "attn_gate") return "attn_gate";
            if (tail == "mlp.gate_proj" || tail == "ffn_gate") return "ffn_gate";
            if (tail == "mlp.up_proj" || tail == "ffn_up") return "ffn_up";
            if (tail == "mlp.down_proj" || tail == "ffn_down") return "ffn_down";
            if (tail == "mlp.shared_experts.gate_proj" || tail == "mlp.shared_expert.gate_proj" ||
                tail == "ffn_gate_shexp") return "ffn_gate_shexp";
            if (tail == "mlp.shared_experts.up_proj" || tail == "mlp.shared_expert.up_proj" ||
                tail == "ffn_up_shexp") return "ffn_up_shexp";
            if (tail == "mlp.shared_experts.down_proj" || tail == "mlp.shared_expert.down_proj" ||
                tail == "ffn_down_shexp") return "ffn_down_shexp";
            if (tail == "mlp.gate" || tail == "ffn_gate_inp") return "ffn_gate_inp";
            // Qwen4 / Inkling-2 / Qwen3.8 / NemoChonk linear attention / SSM / Mamba2 names
            if (tail == "linear_attn.in_proj_qkvz" || tail == "attn_qkvz") return "attn_qkvz";
            if (tail == "linear_attn.in_proj_qkv" || tail == "attn_qkv") return "attn_qkv";
            if (tail == "linear_attn.out_proj" || tail == "ssm_out") return "ssm_out";
            if (tail == "linear_attn.in_proj_a" || tail == "ssm_a") return "ssm_a";
            if (tail == "linear_attn.in_proj_b" || tail == "ssm_b") return "ssm_b";
            return tail;
        };

        // Already GGUF "blk.L...."
        if (s.compare(0, 4, "blk.") == 0) {
            int l = -1;
            size_t end_l = 0;
            if (lora_detail::parse_int_token(s, 4, l, end_l) && end_l < s.size() && s[end_l] == '.') {
                if (out_layer) *out_layer = l;
                const std::string rest = s.substr(end_l + 1);
                if (rest.compare(0, 4, "exp.") == 0) {
                    int e = -1;
                    size_t end_e = 0;
                    if (lora_detail::parse_int_token(rest, 4, e, end_e) && end_e < rest.size() && rest[end_e] == '.') {
                        if (out_expert) *out_expert = e;
                        return "blk." + std::to_string(l) + ".exp." + std::to_string(e) + "." +
                               map_proj(rest.substr(end_e + 1));
                    }
                }
                return "blk." + std::to_string(l) + "." + map_proj(rest);
            }
        }

        // HF "layers.L...." or "h.L...."
        size_t l_start = std::string::npos;
        if (s.compare(0, 7, "layers.") == 0) l_start = 7;
        else if (s.compare(0, 2, "h.") == 0) l_start = 2;
        if (l_start != std::string::npos) {
            int l = -1;
            size_t end_l = 0;
            if (lora_detail::parse_int_token(s, l_start, l, end_l) && end_l < s.size() && s[end_l] == '.') {
                if (out_layer) *out_layer = l;
                const std::string rest = s.substr(end_l + 1);
                const std::string exp_pfx = "mlp.experts.";
                if (rest.compare(0, exp_pfx.size(), exp_pfx) == 0) {
                    int e = -1;
                    size_t end_e = 0;
                    if (lora_detail::parse_int_token(rest, exp_pfx.size(), e, end_e) &&
                        end_e < rest.size() && rest[end_e] == '.') {
                        if (out_expert) *out_expert = e;
                        const std::string ep = rest.substr(end_e + 1);
                        std::string mapped = ep;
                        if (ep == "gate_proj") mapped = "ffn_gate";
                        else if (ep == "up_proj") mapped = "ffn_up";
                        else if (ep == "down_proj") mapped = "ffn_down";
                        return "blk." + std::to_string(l) + ".exp." + std::to_string(e) + "." + mapped;
                    }
                }
                return "blk." + std::to_string(l) + "." + map_proj(rest);
            }
        }

        if (s == "embed_tokens" || s == "tok_embeddings" || s == "token_embd") return "token_embd";
        if (s == "lm_head" || s == "output") return "output";
        return s;
    }

    bool load(const std::string& path_spec, std::string& err, float default_scale = 1.0f) {
        namespace fs = std::filesystem;
        pairs_.clear();
        by_name_.clear();
        config_ = LoraConfig{};

        auto [path_str, u_scale] = split_path_scale(path_spec, default_scale);
        user_scale_ = u_scale;
        path_ = path_str;

        std::error_code ec;
        if (!fs::exists(path_str, ec)) {
            err = "LoRA path does not exist: " + path_str;
            return false;
        }

        if (fs::is_directory(path_str, ec)) {
            const fs::path dir(path_str);
            const fs::path cfg_p = dir / "adapter_config.json";
            if (fs::exists(cfg_p, ec)) {
                std::ifstream cf(cfg_p);
                if (cf) {
                    std::ostringstream ss;
                    ss << cf.rdbuf();
                    lora_detail::parse_adapter_config_json(ss.str(), config_);
                }
            }
            const fs::path st_p = dir / "adapter_model.safetensors";
            if (fs::exists(st_p, ec)) return load_safetensors(st_p.string(), err);
            const fs::path st_alt = dir / "model.safetensors";
            if (fs::exists(st_alt, ec)) return load_safetensors(st_alt.string(), err);
            for (const auto& entry : fs::directory_iterator(dir, ec)) {
                if (!entry.is_regular_file()) continue;
                const auto ext = entry.path().extension().string();
                if (ext == ".safetensors") return load_safetensors(entry.path().string(), err);
                if (ext == ".gguf") return load_gguf(entry.path().string(), err);
            }
            err = "no adapter_model.safetensors or .gguf found in directory: " + path_str;
            return false;
        }

        // Regular file: detect GGUF magic vs Safetensors
        std::ifstream f(path_str, std::ios::binary);
        if (!f) {
            err = "cannot open LoRA file: " + path_str;
            return false;
        }
        char magic[4] = {0};
        f.read(magic, 4);
        f.close();
        if (magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F') {
            return load_gguf(path_str, err);
        }

        // Optional sibling adapter_config.json
        const fs::path sibling_cfg = fs::path(path_str).parent_path() / "adapter_config.json";
        if (fs::exists(sibling_cfg, ec)) {
            std::ifstream cf(sibling_cfg);
            if (cf) {
                std::ostringstream ss;
                ss << cf.rdbuf();
                lora_detail::parse_adapter_config_json(ss.str(), config_);
            }
        }
        return load_safetensors(path_str, err);
    }

    const std::vector<LoraPair>& pairs() const noexcept { return pairs_; }
    const LoraConfig& config() const noexcept { return config_; }
    float user_scale() const noexcept { return user_scale_; }
    const std::string& path() const noexcept { return path_; }

    const LoraPair* find(const std::string& canonical_name) const noexcept {
        auto it = by_name_.find(canonical_name);
        return it == by_name_.end() ? nullptr : &pairs_[it->second];
    }

private:
    std::string path_;
    float user_scale_ = 1.0f;
    LoraConfig config_;
    std::vector<LoraPair> pairs_;
    std::unordered_map<std::string, size_t> by_name_;

    static bool is_lora_a_key(const std::string& name) {
        return name.find(".lora_A") != std::string::npos || name.find(".lora_a") != std::string::npos;
    }
    static bool is_lora_b_key(const std::string& name) {
        return name.find(".lora_B") != std::string::npos || name.find(".lora_b") != std::string::npos;
    }

    void finalize_pair(const std::string& canon, const std::string& raw, int layer, int expert,
                       int r, int in_f, int out_f, std::vector<float> a, std::vector<float> b) {
        LoraPair p;
        p.name = canon;
        p.raw_name = raw;
        p.layer = layer;
        p.expert = expert;
        p.rank = r;
        p.in_features = in_f;
        p.out_features = out_f;
        p.alpha = (config_.lora_alpha > 0.0f) ? config_.lora_alpha : (float)r;
        p.scale = user_scale_ * (r > 0 ? (p.alpha / (float)r) : 1.0f);
        p.a = std::move(a);
        p.b = std::move(b);
        by_name_[p.name] = pairs_.size();
        pairs_.push_back(std::move(p));
    }

    bool load_safetensors(const std::string& st_path, std::string& err) {
        std::ifstream f(st_path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "failed to open safetensors: " + st_path;
            return false;
        }
        const size_t file_size = (size_t)f.tellg();
        if (file_size < 8) {
            err = "invalid safetensors file (too small): " + st_path;
            return false;
        }
        f.seekg(0, std::ios::beg);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (hdr_len == 0 || 8 + hdr_len > file_size || hdr_len > (64ull << 20)) {
            err = "invalid safetensors header length";
            return false;
        }
        std::string hdr_json((size_t)hdr_len, '\0');
        if (!f.read(hdr_json.data(), (std::streamsize)hdr_len)) {
            err = "failed reading safetensors header";
            return false;
        }
        std::unordered_map<std::string, lora_detail::StTensorMeta> metas;
        if (!lora_detail::parse_safetensors_header(hdr_json, metas)) {
            err = "failed parsing safetensors JSON header";
            return false;
        }

        const size_t data_base = 8 + (size_t)hdr_len;
        struct RawTensor {
            std::string raw_name;
            int layer = -1;
            int expert = -1;
            int d0 = 0, d1 = 0;
            std::vector<float> data;
        };
        std::unordered_map<std::string, RawTensor> a_map, b_map;
        std::vector<uint8_t> scratch;

        for (const auto& [name, meta] : metas) {
            const bool is_a = is_lora_a_key(name);
            const bool is_b = is_lora_b_key(name);
            if (!is_a && !is_b) continue;
            if (meta.shape.size() != 2) continue;
            if (meta.off_end < meta.off_begin || data_base + meta.off_end > file_size) {
                err = "safetensors data_offsets out of bounds for " + name;
                return false;
            }
            const size_t n_bytes = (size_t)(meta.off_end - meta.off_begin);
            scratch.resize(n_bytes);
            f.seekg((std::streamoff)(data_base + meta.off_begin), std::ios::beg);
            if (n_bytes > 0 && !f.read(reinterpret_cast<char*>(scratch.data()), (std::streamsize)n_bytes)) {
                err = "failed reading tensor " + name;
                return false;
            }
            const size_t count = (size_t)meta.shape[0] * (size_t)meta.shape[1];
            RawTensor rt;
            rt.raw_name = name;
            rt.d0 = (int)meta.shape[0];
            rt.d1 = (int)meta.shape[1];
            if (!lora_detail::decode_floats_from_dtype(scratch.data(), n_bytes, meta.dtype, count, rt.data)) {
                err = "unsupported safetensors dtype '" + meta.dtype + "' for " + name;
                return false;
            }
            const std::string canon = normalize_name(name, &rt.layer, &rt.expert);
            if (is_a) a_map[canon] = std::move(rt);
            else b_map[canon] = std::move(rt);
        }

        for (auto& [canon, ta] : a_map) {
            auto it = b_map.find(canon);
            if (it == b_map.end()) continue;
            auto& tb = it->second;
            const int r = ta.d0;
            const int in_f = ta.d1;
            const int out_f = tb.d0;
            if (r <= 0 || tb.d1 != r) {
                err = "LoRA rank mismatch for " + canon + ": A=[" + std::to_string(ta.d0) + "," +
                      std::to_string(ta.d1) + "] vs B=[" + std::to_string(tb.d0) + "," + std::to_string(tb.d1) + "]";
                return false;
            }
            if (config_.r == 0) config_.r = r;
            finalize_pair(canon, ta.raw_name, ta.layer, ta.expert, r, in_f, out_f,
                          std::move(ta.data), std::move(tb.data));
        }

        if (pairs_.empty()) {
            err = "no paired lora_A/lora_B tensors found in " + st_path;
            return false;
        }
        return true;
    }

    bool load_gguf(const std::string& gguf_path, std::string& err) {
        std::ifstream f(gguf_path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "failed to open GGUF LoRA: " + gguf_path;
            return false;
        }
        const size_t file_size = (size_t)f.tellg();
        f.seekg(0, std::ios::beg);

        auto rd = [&](void* dst, size_t n) { return (bool)f.read(reinterpret_cast<char*>(dst), (std::streamsize)n); };
        auto r_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto r_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto r_f32 = [&]() { float v = 0.0f; rd(&v, 4); return v; };
        auto r_str = [&]() {
            const uint64_t n = r_u64();
            std::string s;
            if (n <= (1ull << 24)) {
                s.resize((size_t)n);
                if (n > 0) rd(s.data(), (size_t)n);
            }
            return s;
        };
        auto skip_val = [&](auto& self, uint32_t t) -> void {
            switch (t) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
                case 2: case 3: f.seekg(2, std::ios::cur); break;
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
                case 8: { uint64_t n = r_u64(); f.seekg((std::streamoff)n, std::ios::cur); break; }
                case 9: {
                    uint32_t et = r_u32();
                    uint64_t cnt = r_u64();
                    for (uint64_t k = 0; k < cnt; ++k) self(self, et);
                    break;
                }
                default: break;
            }
        };

        const uint32_t magic = r_u32();
        if (magic != 0x46554747u) {
            err = "invalid GGUF magic";
            return false;
        }
        const uint32_t ver = r_u32();
        if (ver < 2 || ver > 3) {
            err = "unsupported GGUF version";
            return false;
        }
        const uint64_t n_tensors = r_u64();
        const uint64_t n_kv = r_u64();
        uint64_t align = 32;

        for (uint64_t i = 0; i < n_kv && f; ++i) {
            const std::string key = r_str();
            const uint32_t type = r_u32();
            if (key == "general.alignment" && (type == 4 || type == 5)) {
                align = std::max<uint64_t>(1, r_u32());
            } else if (key == "adapter.lora.alpha" && type == 6) {
                config_.lora_alpha = r_f32();
            } else if (key == "adapter.lora.r" && (type == 4 || type == 5)) {
                config_.r = (int)r_u32();
            } else {
                skip_val(skip_val, type);
            }
        }

        struct GgufTen {
            std::string name;
            std::vector<uint64_t> dims;
            uint32_t type = 0;
            uint64_t offset = 0;
        };
        std::vector<GgufTen> tens;
        tens.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors && f; ++i) {
            GgufTen t;
            t.name = r_str();
            const uint32_t nd = r_u32();
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = r_u64();
            t.type = r_u32();
            t.offset = r_u64();
            tens.push_back(std::move(t));
        }

        const uint64_t hdr_end = (uint64_t)f.tellg();
        const uint64_t data_start = ((hdr_end + align - 1) / align) * align;

        auto tensor_bytes = [&](uint32_t t, uint64_t ne0, uint64_t ne1) -> size_t {
            switch (t) {
                case 0: return (size_t)(ne0 * ne1 * 4);
                case 1: case 30: return (size_t)(ne0 * ne1 * 2);
                case 8: return (size_t)((ne0 / 32) * 34 * ne1);
                default: return 0;
            }
        };

        struct RawTensor {
            std::string raw_name;
            int layer = -1;
            int expert = -1;
            int ne0 = 0, ne1 = 0;
            std::vector<float> data;
        };
        std::unordered_map<std::string, RawTensor> a_map, b_map;
        std::vector<uint8_t> scratch;

        for (const auto& t : tens) {
            const bool is_a = is_lora_a_key(t.name);
            const bool is_b = is_lora_b_key(t.name);
            if (!is_a && !is_b) continue;
            if (t.dims.size() != 2) continue;
            const size_t nbytes = tensor_bytes(t.type, t.dims[0], t.dims[1]);
            if (nbytes == 0 || data_start + t.offset + nbytes > file_size) {
                err = "GGUF tensor out of bounds or unsupported type for " + t.name;
                return false;
            }
            scratch.resize(nbytes);
            f.seekg((std::streamoff)(data_start + t.offset), std::ios::beg);
            if (!rd(scratch.data(), nbytes)) {
                err = "failed reading GGUF tensor " + t.name;
                return false;
            }
            RawTensor rt;
            rt.raw_name = t.name;
            rt.ne0 = (int)t.dims[0];
            rt.ne1 = (int)t.dims[1];
            if (!lora_detail::decode_ggml_tensor(scratch.data(), t.type, (size_t)rt.ne0 * rt.ne1, rt.data)) {
                err = "failed decoding GGUF tensor " + t.name;
                return false;
            }
            const std::string canon = normalize_name(t.name, &rt.layer, &rt.expert);
            if (is_a) a_map[canon] = std::move(rt);
            else b_map[canon] = std::move(rt);
        }

        for (auto& [canon, ta] : a_map) {
            auto it = b_map.find(canon);
            if (it == b_map.end()) continue;
            auto& tb = it->second;
            // In GGML: dims=[ne0, ne1] means ne1 rows of ne0 cols.
            // lora_a has ne0=in_features, ne1=rank -> [rank, in_features] row-major.
            const int r = ta.ne1;
            const int in_f = ta.ne0;
            int out_f = 0;
            std::vector<float> b_mat;
            if (tb.ne0 == r) {
                // Already [out_f, r] row-major (ne1 rows of ne0=r cols)
                out_f = tb.ne1;
                b_mat = std::move(tb.data);
            } else if (tb.ne1 == r) {
                // Transposed [r, out_f] row-major -> transpose to [out_f, r]
                out_f = tb.ne0;
                b_mat.resize((size_t)out_f * r);
                for (int rr = 0; rr < r; ++rr) {
                    for (int oo = 0; oo < out_f; ++oo) {
                        b_mat[(size_t)oo * r + rr] = tb.data[(size_t)rr * out_f + oo];
                    }
                }
            } else {
                err = "GGUF LoRA rank mismatch for " + canon;
                return false;
            }
            if (config_.r == 0) config_.r = r;
            finalize_pair(canon, ta.raw_name, ta.layer, ta.expert, r, in_f, out_f,
                          std::move(ta.data), std::move(b_mat));
        }

        if (pairs_.empty()) {
            err = "no paired lora_a/lora_b tensors found in " + gguf_path;
            return false;
        }
        return true;
    }
};

}  // namespace strata::core
