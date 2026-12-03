// include/strata/qwen35/loop_adapter.hpp - pure C++17 safetensors + JSON loader and pass-gate pre-folder for
// Looped Qwen3.8-27B (`gated_workspace` recurrent-depth adapters: `ckpt_*.safetensors` + sibling `.json`).
//
// Matches `jasontitus/loopedqwen` (`vllm_looped_qwen38/layers.py` and `modeling_looped_qwen3_5.py`) bit-for-bit,
// including `(p_idx, rem_idx)` slot clamping (`T_max` / `clamp_pass_idx`) and the HF grouped `[h_k, rep]` -> GGUF
// tiled `[rep, h_k]` GatedDeltaNet V-head permutation on `in_proj_a`, `in_proj_b`, `in_proj_qkv` (V slice), and
// `out_proj`. Header-only and GPU-free so `tests/core/loop_adapter_test.cpp` verifies it without a GPU.
#pragma once

#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::qwen35 {

struct LoopConfig {
    int core_start = 24;
    int core_end = 40;
    int num_passes = 3;
    std::string mode = "gated_workspace";
    int mixer_rank = 128;
    int entry_rank = 128;
    int lora_rank = 16;
    float lora_alpha = 32.0f;
    std::string lora_targets = "routing_and_out";
    int coda_lora_rank = 16;
    int coda_lora_layers = 12;
    bool per_pass_conditioning = true;
    bool fp32_lora_eval = true;
    int t_max = -1;               ///< < 0: unset; >= 2 clamps pass/rem slot to max(0, t_max - 2)
    int clamp_pass_idx = -1;      ///< < 0: unset; >= 0 clamps pass/rem slot to clamp_pass_idx
    float loop_cd_omega = 0.15f;
    bool loop_cd_omega_set = false;
    std::string loop_cd_ref = "prev";   ///< "prev" (m_{T-2}) or "first" (m_0)
    bool loop_cd_rms_match = true;
    float loop_cd_outlier_thresh = 0.0f;

    int core_len() const { return std::max(0, core_end - core_start); }

    int effective_max_slot() const {
        int ms = (t_max >= 2) ? std::max(0, t_max - 2) : -1;
        if (clamp_pass_idx >= 0) {
            const int cc = std::max(0, clamp_pass_idx);
            ms = (ms < 0) ? cc : std::min(ms, cc);
        }
        return ms;
    }
};

inline int clamp_loop_slot(int idx, int n_slots, int max_slot) {
    if (n_slots <= 0) return 0;
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, std::max(0, max_slot));
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryHost {
    int hidden = 0;
    int rank = 0;
    std::vector<float> norm_s_w;   ///< [N]
    std::vector<float> norm_a_w;   ///< [N]
    std::vector<float> entry_a;    ///< [R_e, 2*N] row-major
    std::vector<float> entry_b;    ///< [N, R_e] row-major
    std::vector<float> gs_eff;     ///< [N] = tanh(g_state_base + pass + rem)
    std::vector<float> gm_eff;     ///< [N] = g_mix_base + pass + rem
};

struct CrossPassMixerHost {
    int hidden = 0;
    int rank = 0;
    std::vector<float> norm_w;     ///< [N]
    std::vector<float> mix_a;      ///< [R_m, N] row-major
    std::vector<float> mix_b;      ///< [N, R_m] row-major
    std::vector<float> g_eff;      ///< [N] = gamma + pass + rem
    std::vector<float> dk_eff;     ///< [N] = delta_kappa + pass + rem
};

struct LoRAPairHost {
    int rank = 0;
    int n_in = 0;
    int n_out = 0;
    std::vector<float> a;          ///< [rank, n_in] row-major
    std::vector<float> b_eff;      ///< [n_out, rank] row-major (gate * scale folded)

    bool present() const { return rank > 0 && !a.empty() && !b_eff.empty(); }
};

struct LayerLoRAHost {
    LoRAPairHost in_proj_qkv;
    LoRAPairHost in_proj_a;
    LoRAPairHost in_proj_b;
    LoRAPairHost out_proj;
    LoRAPairHost q_proj;
    LoRAPairHost k_proj;
    LoRAPairHost v_proj;
    LoRAPairHost o_proj;
    LoRAPairHost gate_proj;
    LoRAPairHost up_proj;
    LoRAPairHost down_proj;
};

struct LoopAdapter {
    LoopConfig cfg;
    /// Indexed by `[p - 1]` for `p = 1 .. cfg.num_passes - 1`
    std::vector<WorkspaceEntryHost> workspace_entries;
    /// Indexed by `[p - 1][i]` for `p = 1 .. cfg.num_passes - 1`, `i = 0 .. core_len - 1`
    std::vector<std::vector<CrossPassMixerHost>> cross_pass_mixers;
    /// Indexed by `[p - 1][i]` for `p = 1 .. cfg.num_passes - 1`, `i = 0 .. core_len - 1`
    std::vector<std::vector<LayerLoRAHost>> pass_loras;
    /// Indexed by `[j]` for `j = 0 .. n_coda_lora - 1` (`l = core_end + j`)
    std::vector<LayerLoRAHost> coda_loras;
    size_t total_lora_hooks = 0;

    bool active() const { return cfg.num_passes > 1 && !workspace_entries.empty(); }
};

namespace detail {

inline float loop_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float loop_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            uint32_t m = man, shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* p, size_t len) : s_(p), len_(len), i_(0) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != len_) {
            err = "trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const char* s_;
    size_t len_;
    size_t i_;

    void skip_ws() {
        while (i_ < len_ && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }

    bool match_lit(const char* lit) {
        const size_t n = std::strlen(lit);
        if (i_ + n > len_ || std::memcmp(s_ + i_, lit, n) != 0) return false;
        i_ += n;
        return true;
    }

    bool parse_str(std::string& out, std::string& err) {
        if (i_ >= len_ || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < len_) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= len_) {
                    err = "unterminated escape in JSON string";
                    return false;
                }
                const char e = s_[i_++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i_ + 4 > len_) {
                        err = "short \\u escape in JSON string";
                        return false;
                    }
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s_[i_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t) (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t) (h - 'A' + 10);
                        else {
                            err = "bad hex digit in \\u escape";
                            return false;
                        }
                    }
                    if (cp < 0x80u) out.push_back((char) cp);
                    else if (cp < 0x800u) {
                        out.push_back((char) (0xc0u | (cp >> 6)));
                        out.push_back((char) (0x80u | (cp & 0x3fu)));
                    } else {
                        out.push_back((char) (0xe0u | (cp >> 12)));
                        out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
                        out.push_back((char) (0x80u | (cp & 0x3fu)));
                    }
                    break;
                }
                default:
                    err = "invalid escape in JSON string";
                    return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_val(JsonVal& v, std::string& err) {
        skip_ws();
        if (i_ >= len_) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            v.type = JsonVal::Str;
            return parse_str(v.s, err);
        }
        if (c == '{') {
            v.type = JsonVal::Obj;
            ++i_;
            skip_ws();
            if (i_ < len_ && s_[i_] == '}') {
                ++i_;
                return true;
            }
            for (;;) {
                skip_ws();
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= len_ || s_[i_] != ':') {
                    err = "expected ':' in JSON object";
                    return false;
                }
                ++i_;
                JsonVal child;
                if (!parse_val(child, err)) return false;
                v.obj.emplace(std::move(k), std::move(child));
                skip_ws();
                if (i_ < len_ && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < len_ && s_[i_] == '}') {
                    ++i_;
                    return true;
                }
                err = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            v.type = JsonVal::Arr;
            ++i_;
            skip_ws();
            if (i_ < len_ && s_[i_] == ']') {
                ++i_;
                return true;
            }
            for (;;) {
                JsonVal item;
                if (!parse_val(item, err)) return false;
                v.arr.push_back(std::move(item));
                skip_ws();
                if (i_ < len_ && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < len_ && s_[i_] == ']') {
                    ++i_;
                    return true;
                }
                err = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (match_lit("true")) {
            v.type = JsonVal::Bool;
            v.b = true;
            return true;
        }
        if (match_lit("false")) {
            v.type = JsonVal::Bool;
            v.b = false;
            return true;
        }
        if (match_lit("null")) {
            v.type = JsonVal::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = i_;
            if (s_[i_] == '-') ++i_;
            while (i_ < len_ && std::isdigit((unsigned char) s_[i_])) ++i_;
            if (i_ < len_ && s_[i_] == '.') {
                ++i_;
                while (i_ < len_ && std::isdigit((unsigned char) s_[i_])) ++i_;
            }
            if (i_ < len_ && (s_[i_] == 'e' || s_[i_] == 'E')) {
                ++i_;
                if (i_ < len_ && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
                while (i_ < len_ && std::isdigit((unsigned char) s_[i_])) ++i_;
            }
            const std::string num(s_ + start, i_ - start);
            char* endp = nullptr;
            const double d = std::strtod(num.c_str(), &endp);
            if (!endp || *endp != '\0' || !std::isfinite(d)) {
                err = "invalid JSON number: " + num;
                return false;
            }
            v.type = JsonVal::Num;
            v.n = d;
            return true;
        }
        err = std::string("unexpected character in JSON: ") + c;
        return false;
    }
};

enum class StDtype { F32, BF16, F16 };

struct StTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

inline bool read_safetensors_f32(const std::string& path, std::unordered_map<std::string, StTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open safetensors file: " + path;
        return false;
    }
    const std::streamoff fsize_s = f.tellg();
    if (fsize_s < 8) {
        err = path + ": file shorter than 8-byte safetensors header length";
        return false;
    }
    const uint64_t fsize = (uint64_t) fsize_s;
    f.seekg(0, std::ios::beg);
    uint8_t hlen_b[8] = {};
    if (!f.read((char*) hlen_b, 8)) {
        err = path + ": failed reading header length";
        return false;
    }
    uint64_t hlen = 0;
    for (int k = 0; k < 8; ++k) hlen |= (uint64_t) hlen_b[k] << (8 * k);
    if (hlen == 0 || hlen > (128ull << 20) || 8ull + hlen > fsize) {
        err = path + ": invalid safetensors header length " + std::to_string(hlen);
        return false;
    }
    std::string hdr_str((size_t) hlen, '\0');
    if (!f.read(hdr_str.data(), (std::streamsize) hlen)) {
        err = path + ": failed reading safetensors header JSON";
        return false;
    }
    JsonVal root;
    if (!JsonParser(hdr_str.data(), hdr_str.size()).parse(root, err) || root.type != JsonVal::Obj) {
        err = path + ": invalid safetensors header JSON: " + err;
        return false;
    }
    const uint64_t data_base = 8ull + hlen;
    out.clear();
    std::vector<uint8_t> raw;
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const JsonVal& meta = kv.second;
        const JsonVal* dt = meta.get("dtype");
        const JsonVal* sh = meta.get("shape");
        const JsonVal* offs = meta.get("data_offsets");
        if (!dt || dt->type != JsonVal::Str || !sh || sh->type != JsonVal::Arr || !offs || offs->type != JsonVal::Arr ||
            offs->arr.size() != 2 || offs->arr[0].type != JsonVal::Num || offs->arr[1].type != JsonVal::Num) {
            err = path + ": malformed entry for tensor " + kv.first;
            return false;
        }
        size_t elem_bytes = 0;
        StDtype dtype = StDtype::F32;
        if (dt->s == "F32") { elem_bytes = 4; dtype = StDtype::F32; }
        else if (dt->s == "BF16") { elem_bytes = 2; dtype = StDtype::BF16; }
        else if (dt->s == "F16") { elem_bytes = 2; dtype = StDtype::F16; }
        else {
            err = path + ": unsupported dtype '" + dt->s + "' on tensor " + kv.first;
            return false;
        }
        StTensor t;
        uint64_t numel = 1;
        for (const JsonVal& d : sh->arr) {
            if (d.type != JsonVal::Num || d.n < 0) {
                err = path + ": invalid shape on tensor " + kv.first;
                return false;
            }
            const int64_t di = (int64_t) d.n;
            t.shape.push_back(di);
            numel *= (uint64_t) di;
        }
        const uint64_t s_off = (uint64_t) offs->arr[0].n;
        const uint64_t e_off = (uint64_t) offs->arr[1].n;
        if (s_off > e_off || e_off - s_off != numel * elem_bytes || data_base + e_off > fsize) {
            err = path + ": out-of-bounds data_offsets on tensor " + kv.first;
            return false;
        }
        t.data.resize((size_t) numel);
        if (numel > 0) {
            f.seekg((std::streamoff) (data_base + s_off), std::ios::beg);
            if (dtype == StDtype::F32) {
                if (!f.read((char*) t.data.data(), (std::streamsize) (numel * 4))) {
                    err = path + ": short read on tensor " + kv.first;
                    return false;
                }
            } else {
                raw.resize((size_t) (numel * 2));
                if (!f.read((char*) raw.data(), (std::streamsize) raw.size())) {
                    err = path + ": short read on tensor " + kv.first;
                    return false;
                }
                for (size_t idx = 0; idx < (size_t) numel; ++idx) {
                    const uint16_t w = (uint16_t) (raw[2 * idx] | ((uint16_t) raw[2 * idx + 1] << 8));
                    t.data[idx] = (dtype == StDtype::BF16) ? loop_bf16_to_f32(w) : loop_f16_to_f32(w);
                }
            }
        }
        out.emplace(kv.first, std::move(t));
    }
    return true;
}

inline void apply_json_obj_to_cfg(const JsonVal& obj, LoopConfig& cfg) {
    auto rd_int = [&](const char* k, int& dst) {
        if (const JsonVal* v = obj.get(k); v && v->type == JsonVal::Num) dst = (int) v->n;
    };
    auto rd_flt = [&](const char* k, float& dst, bool* was_set = nullptr) {
        if (const JsonVal* v = obj.get(k); v && v->type == JsonVal::Num) {
            dst = (float) v->n;
            if (was_set) *was_set = true;
        }
    };
    auto rd_bool = [&](const char* k, bool& dst) {
        if (const JsonVal* v = obj.get(k); v && v->type == JsonVal::Bool) dst = v->b;
    };
    auto rd_str = [&](const char* k, std::string& dst) {
        if (const JsonVal* v = obj.get(k); v && v->type == JsonVal::Str) dst = v->s;
    };
    rd_int("core_start", cfg.core_start);
    rd_int("core_end", cfg.core_end);
    rd_int("num_passes", cfg.num_passes);
    rd_str("mode", cfg.mode);
    if (const JsonVal* mr = obj.get("mixer_rank"); mr && mr->type == JsonVal::Num) {
        cfg.mixer_rank = (int) mr->n;
        if (!obj.get("entry_rank")) cfg.entry_rank = cfg.mixer_rank;
    }
    rd_int("entry_rank", cfg.entry_rank);
    rd_int("lora_rank", cfg.lora_rank);
    rd_flt("lora_alpha", cfg.lora_alpha);
    rd_str("lora_targets", cfg.lora_targets);
    rd_int("coda_lora_rank", cfg.coda_lora_rank);
    rd_int("coda_lora_layers", cfg.coda_lora_layers);
    rd_bool("per_pass_conditioning", cfg.per_pass_conditioning);
    rd_bool("fp32_lora_eval", cfg.fp32_lora_eval);
    rd_int("t_max", cfg.t_max);
    rd_int("T_max", cfg.t_max);
    rd_int("clamp_pass_idx", cfg.clamp_pass_idx);
    rd_flt("loop_cd_omega", cfg.loop_cd_omega, &cfg.loop_cd_omega_set);
    rd_str("loop_cd_ref", cfg.loop_cd_ref);
    rd_bool("loop_cd_rms_match", cfg.loop_cd_rms_match);
    rd_flt("loop_cd_outlier_thresh", cfg.loop_cd_outlier_thresh);
}

inline std::string sibling_json_path(const std::string& ckpt_path) {
    const size_t slash = ckpt_path.find_last_of("/\\");
    const size_t dot = ckpt_path.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        return ckpt_path.substr(0, dot) + ".json";
    return ckpt_path + ".json";
}

}

/// Permutes row blocks `[row0 .. row0 + h_v * block_rows)` of a `[n_rows, n_cols]` row-major matrix from HuggingFace
/// grouped order `hf_vh = kh * rep + r` (`[h_k, rep]`) to GGUF tiled order `gguf_vh = r * h_k + kh` (`[rep, h_k]`).
inline void permute_hf_to_gguf_vhead_rows(std::vector<float>& mat, int n_cols, int row0, int h_k, int h_v, int block_rows) {
    if (h_k <= 0 || h_v <= h_k || h_v % h_k != 0 || block_rows <= 0 || n_cols <= 0) return;
    const int rep = h_v / h_k;
    const size_t blk_elems = (size_t) block_rows * (size_t) n_cols;
    std::vector<float> tmp((size_t) h_v * blk_elems);
    float* base = mat.data() + (size_t) row0 * (size_t) n_cols;
    for (int kh = 0; kh < h_k; ++kh) {
        for (int r = 0; r < rep; ++r) {
            const int hf_vh = kh * rep + r;
            const int gguf_vh = r * h_k + kh;
            std::memcpy(tmp.data() + (size_t) gguf_vh * blk_elems, base + (size_t) hf_vh * blk_elems, blk_elems * sizeof(float));
        }
    }
    std::memcpy(base, tmp.data(), tmp.size() * sizeof(float));
}

/// Permutes column blocks `[0 .. h_v * block_cols)` of a `[n_rows, h_v * block_cols]` row-major matrix from HuggingFace
/// grouped order `hf_vh = kh * rep + r` to GGUF tiled order `gguf_vh = r * h_k + kh`.
inline void permute_hf_to_gguf_vhead_cols(std::vector<float>& mat, int n_rows, int h_k, int h_v, int block_cols) {
    if (h_k <= 0 || h_v <= h_k || h_v % h_k != 0 || block_cols <= 0 || n_rows <= 0) return;
    const int rep = h_v / h_k;
    const int total_cols = h_v * block_cols;
    std::vector<float> row_buf((size_t) total_cols);
    for (int row = 0; row < n_rows; ++row) {
        float* rp = mat.data() + (size_t) row * (size_t) total_cols;
        for (int kh = 0; kh < h_k; ++kh) {
            for (int r = 0; r < rep; ++r) {
                const int hf_vh = kh * rep + r;
                const int gguf_vh = r * h_k + kh;
                std::memcpy(row_buf.data() + (size_t) gguf_vh * (size_t) block_cols,
                            rp + (size_t) hf_vh * (size_t) block_cols, (size_t) block_cols * sizeof(float));
            }
        }
        std::memcpy(rp, row_buf.data(), (size_t) total_cols * sizeof(float));
    }
}

/// Parses optional sibling `.json` metadata beside `ckpt_path` into `cfg`. Missing `.json` is allowed (keeps defaults).
inline bool load_loop_config_json(const std::string& json_path, LoopConfig& cfg, std::string& err) {
    std::ifstream jf(json_path, std::ios::binary);
    if (!jf) return true;
    const std::string content((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    detail::JsonVal root;
    if (!detail::JsonParser(content.data(), content.size()).parse(root, err) || root.type != detail::JsonVal::Obj) {
        err = json_path + ": invalid JSON: " + err;
        return false;
    }
    if (const detail::JsonVal* lc = root.get("loop_config"); lc && lc->type == detail::JsonVal::Obj)
        detail::apply_json_obj_to_cfg(*lc, cfg);
    detail::apply_json_obj_to_cfg(root, cfg);
    return true;
}

/// Loads `ckpt_path` (`.safetensors` + optional sibling `.json`), validates every tensor shape against `g`, pre-folds
/// `(p_idx, rem_idx)` gates for `num_passes`, and permutes GDN V-head slices to GGUF order.
inline bool load_loop_adapter(const std::string& ckpt_path, const strata::core::ModelGeometry& g, int num_passes,
                              LoopAdapter& out, std::string& err) {
    out = LoopAdapter{};
    if (!load_loop_config_json(detail::sibling_json_path(ckpt_path), out.cfg, err)) return false;
    if (num_passes >= 1) out.cfg.num_passes = num_passes;
    if (out.cfg.num_passes < 1 || out.cfg.num_passes > 16) {
        err = "loop num_passes must be in 1..16, got " + std::to_string(out.cfg.num_passes);
        return false;
    }
    if (!out.cfg.loop_cd_omega_set)
        out.cfg.loop_cd_omega = (out.cfg.num_passes >= 3) ? 0.15f : 0.0f;
    if (out.cfg.mode != "gated_workspace") {
        err = "unsupported loop mode '" + out.cfg.mode + "' (expected 'gated_workspace')";
        return false;
    }
    if (out.cfg.loop_cd_ref != "prev" && out.cfg.loop_cd_ref != "first") {
        err = "loop_cd_ref must be 'prev' or 'first', got '" + out.cfg.loop_cd_ref + "'";
        return false;
    }
    const int n_layers = (int) g.n_layers;
    if (out.cfg.core_start < 0 || out.cfg.core_end <= out.cfg.core_start || out.cfg.core_end > n_layers) {
        err = "loop core range [" + std::to_string(out.cfg.core_start) + ", " + std::to_string(out.cfg.core_end) +
              ") out of bounds for model with " + std::to_string(n_layers) + " trunk layers";
        return false;
    }

    std::unordered_map<std::string, detail::StTensor> tensors;
    if (!detail::read_safetensors_f32(ckpt_path, tensors, err)) return false;

    if (out.cfg.num_passes == 1) return true;

    const int N = (int) g.n_embd;
    const int FF = (int) g.n_ff;
    const int HK = (int) g.ssm_k_heads;
    const int HV = (int) g.ssm_v_heads;
    const int D = (int) g.ssm_state_size;
    const int C = (int) g.ssm_conv_channels;
    const int H = (int) g.n_head;
    const int HKV = (int) g.n_head_kv;
    const int HD = (int) g.head_dim;
    const int R_e = out.cfg.entry_rank;
    const int R_m = out.cfg.mixer_rank;
    const int max_slot = out.cfg.effective_max_slot();
    const int T = out.cfg.num_passes;
    const int core_len = out.cfg.core_len();

    auto req1d = [&](const std::string& name, int d0) -> const detail::StTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = ckpt_path + ": missing tensor " + name;
            return nullptr;
        }
        if (it->second.shape.size() != 1 || it->second.shape[0] != d0) {
            err = ckpt_path + ": tensor " + name + " shape mismatch (expected [" + std::to_string(d0) + "])";
            return nullptr;
        }
        return &it->second;
    };
    auto req2d = [&](const std::string& name, int d0, int d1) -> const detail::StTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = ckpt_path + ": missing tensor " + name;
            return nullptr;
        }
        if (it->second.shape.size() != 2 || it->second.shape[0] != d0 || it->second.shape[1] != d1) {
            err = ckpt_path + ": tensor " + name + " shape mismatch (expected [" + std::to_string(d0) + ", " +
                  std::to_string(d1) + "])";
            return nullptr;
        }
        return &it->second;
    };
    auto opt_slots2d = [&](const std::string& name, int d1, bool& bad) -> const detail::StTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) return nullptr;
        if (it->second.shape.size() != 2 || it->second.shape[0] <= 0 || it->second.shape[1] != d1) {
            err = ckpt_path + ": tensor " + name + " shape mismatch (expected [n_slots, " + std::to_string(d1) + "])";
            bad = true;
            return nullptr;
        }
        return &it->second;
    };

    const detail::StTensor* we_ns = req1d("workspace_entry.norm_s.weight", N);
    const detail::StTensor* we_na = req1d("workspace_entry.norm_a.weight", N);
    const detail::StTensor* we_ea = req2d("workspace_entry.entry_a", R_e, 2 * N);
    const detail::StTensor* we_eb = req2d("workspace_entry.entry_b", N, R_e);
    const detail::StTensor* we_gs = req1d("workspace_entry.g_state_base", N);
    const detail::StTensor* we_gm = req1d("workspace_entry.g_mix_base", N);
    if (!we_ns || !we_na || !we_ea || !we_eb || !we_gs || !we_gm) return false;
    bool bad_opt = false;
    const detail::StTensor* we_gsp = opt_slots2d("workspace_entry.g_state_pass", N, bad_opt);
    const detail::StTensor* we_gsr = opt_slots2d("workspace_entry.g_state_rem", N, bad_opt);
    const detail::StTensor* we_gmp = opt_slots2d("workspace_entry.g_mix_pass", N, bad_opt);
    const detail::StTensor* we_gmr = opt_slots2d("workspace_entry.g_mix_rem", N, bad_opt);
    if (bad_opt) return false;

    auto fold_lora = [&](const std::string& pfx, int want_in, int want_out, int p_idx, int rem_idx, bool per_pass,
                         LoRAPairHost& dst) -> bool {
        auto ita = tensors.find(pfx + ".lora_a");
        auto itb = tensors.find(pfx + ".lora_b");
        if (ita == tensors.end() && itb == tensors.end()) return true;
        if (ita == tensors.end() || itb == tensors.end()) {
            err = ckpt_path + ": incomplete LoRA pair at " + pfx;
            return false;
        }
        const detail::StTensor& ta = ita->second;
        const detail::StTensor& tb = itb->second;
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] <= 0 || ta.shape[0] != tb.shape[1] ||
            ta.shape[1] != want_in || tb.shape[0] != want_out) {
            err = ckpt_path + ": LoRA shape mismatch at " + pfx + " (expected a=[r," + std::to_string(want_in) +
                  "], b=[" + std::to_string(want_out) + ",r])";
            return false;
        }
        const int r = (int) ta.shape[0];
        const float scale = (r > 0 && out.cfg.lora_alpha > 0.0f) ? (out.cfg.lora_alpha / (float) r) : (r > 0 ? 1.0f : 0.0f);
        std::vector<float> gate((size_t) r, 1.0f);
        if (per_pass && p_idx >= 0 && rem_idx >= 0) {
            bool bopt = false;
            const detail::StTensor* tp = opt_slots2d(pfx + ".pass_delta", r, bopt);
            const detail::StTensor* tr = opt_slots2d(pfx + ".rem_delta", r, bopt);
            if (bopt) return false;
            if (tp && tr) {
                const int ns = (int) std::min(tp->shape[0], tr->shape[0]);
                const int pi = clamp_loop_slot(p_idx, ns, max_slot);
                const int ri = clamp_loop_slot(rem_idx, ns, max_slot);
                for (int k = 0; k < r; ++k)
                    gate[(size_t) k] += tp->data[(size_t) pi * r + k] + tr->data[(size_t) ri * r + k];
            }
        }
        dst.rank = r;
        dst.n_in = want_in;
        dst.n_out = want_out;
        dst.a = ta.data;
        dst.b_eff.resize((size_t) want_out * (size_t) r);
        for (int o = 0; o < want_out; ++o) {
            for (int k = 0; k < r; ++k) {
                dst.b_eff[(size_t) o * r + k] = tb.data[(size_t) o * r + k] * (gate[(size_t) k] * scale);
            }
        }
        ++out.total_lora_hooks;
        return true;
    };

    auto load_layer_loras = [&](int phys_layer, const std::string& pfx, int p_idx, int rem_idx, bool per_pass,
                                LayerLoRAHost& ll) -> bool {
        const bool is_attn = strata::core::is_qsa_layer(g, phys_layer);
        if (!is_attn) {
            if (!fold_lora(pfx + ".linear_attn.in_proj_qkv", N, C, p_idx, rem_idx, per_pass, ll.in_proj_qkv)) return false;
            if (ll.in_proj_qkv.present())
                permute_hf_to_gguf_vhead_rows(ll.in_proj_qkv.b_eff, ll.in_proj_qkv.rank, 2 * HK * D, HK, HV, D);
            if (!fold_lora(pfx + ".linear_attn.in_proj_a", N, HV, p_idx, rem_idx, per_pass, ll.in_proj_a)) return false;
            if (ll.in_proj_a.present())
                permute_hf_to_gguf_vhead_rows(ll.in_proj_a.b_eff, ll.in_proj_a.rank, 0, HK, HV, 1);
            if (!fold_lora(pfx + ".linear_attn.in_proj_b", N, HV, p_idx, rem_idx, per_pass, ll.in_proj_b)) return false;
            if (ll.in_proj_b.present())
                permute_hf_to_gguf_vhead_rows(ll.in_proj_b.b_eff, ll.in_proj_b.rank, 0, HK, HV, 1);
            if (!fold_lora(pfx + ".linear_attn.out_proj", HV * D, N, p_idx, rem_idx, per_pass, ll.out_proj)) return false;
            if (ll.out_proj.present())
                permute_hf_to_gguf_vhead_cols(ll.out_proj.a, ll.out_proj.rank, HK, HV, D);
        } else {
            if (!fold_lora(pfx + ".self_attn.q_proj", N, 2 * H * HD, p_idx, rem_idx, per_pass, ll.q_proj)) return false;
            if (!fold_lora(pfx + ".self_attn.k_proj", N, HKV * HD, p_idx, rem_idx, per_pass, ll.k_proj)) return false;
            if (!fold_lora(pfx + ".self_attn.v_proj", N, HKV * HD, p_idx, rem_idx, per_pass, ll.v_proj)) return false;
            if (!fold_lora(pfx + ".self_attn.o_proj", H * HD, N, p_idx, rem_idx, per_pass, ll.o_proj)) return false;
        }
        if (!fold_lora(pfx + ".mlp.gate_proj", N, FF, p_idx, rem_idx, per_pass, ll.gate_proj)) return false;
        if (!fold_lora(pfx + ".mlp.up_proj", N, FF, p_idx, rem_idx, per_pass, ll.up_proj)) return false;
        if (!fold_lora(pfx + ".mlp.down_proj", FF, N, p_idx, rem_idx, per_pass, ll.down_proj)) return false;
        return true;
    };

    out.workspace_entries.resize((size_t) (T - 1));
    out.cross_pass_mixers.resize((size_t) (T - 1));
    out.pass_loras.resize((size_t) (T - 1));

    for (int p = 1; p < T; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = T - 1 - p;
        WorkspaceEntryHost& we = out.workspace_entries[(size_t) (p - 1)];
        we.hidden = N;
        we.rank = R_e;
        we.norm_s_w = we_ns->data;
        we.norm_a_w = we_na->data;
        we.entry_a = we_ea->data;
        we.entry_b = we_eb->data;
        we.gs_eff.resize((size_t) N);
        we.gm_eff.resize((size_t) N);
        const bool have_we_pp = out.cfg.per_pass_conditioning && we_gsp && we_gsr && we_gmp && we_gmr;
        const int ns_gs = have_we_pp ? (int) std::min(we_gsp->shape[0], we_gsr->shape[0]) : 0;
        const int ns_gm = have_we_pp ? (int) std::min(we_gmp->shape[0], we_gmr->shape[0]) : 0;
        const int pi_s = clamp_loop_slot(p_idx, ns_gs, max_slot), ri_s = clamp_loop_slot(rem_idx, ns_gs, max_slot);
        const int pi_m = clamp_loop_slot(p_idx, ns_gm, max_slot), ri_m = clamp_loop_slot(rem_idx, ns_gm, max_slot);
        for (int c = 0; c < N; ++c) {
            float gs = we_gs->data[(size_t) c];
            float gm = we_gm->data[(size_t) c];
            if (have_we_pp) {
                gs += we_gsp->data[(size_t) pi_s * N + c] + we_gsr->data[(size_t) ri_s * N + c];
                gm += we_gmp->data[(size_t) pi_m * N + c] + we_gmr->data[(size_t) ri_m * N + c];
            }
            we.gs_eff[(size_t) c] = std::tanh(gs);
            we.gm_eff[(size_t) c] = gm;
        }

        out.cross_pass_mixers[(size_t) (p - 1)].resize((size_t) core_len);
        out.pass_loras[(size_t) (p - 1)].resize((size_t) core_len);
        for (int i = 0; i < core_len; ++i) {
            const std::string mpfx = "core_steps." + std::to_string(i) + ".mixer.";
            const detail::StTensor* mnw = req1d(mpfx + "norm.weight", N);
            const detail::StTensor* mma = req2d(mpfx + "mix_a", R_m, N);
            const detail::StTensor* mmb = req2d(mpfx + "mix_b", N, R_m);
            const detail::StTensor* mg = req1d(mpfx + "gamma", N);
            const detail::StTensor* mdk = req1d(mpfx + "delta_kappa", N);
            if (!mnw || !mma || !mmb || !mg || !mdk) return false;
            bool bm = false;
            const detail::StTensor* mgp = opt_slots2d(mpfx + "gamma_pass", N, bm);
            const detail::StTensor* mgr = opt_slots2d(mpfx + "gamma_rem", N, bm);
            const detail::StTensor* mdkp = opt_slots2d(mpfx + "dkappa_pass", N, bm);
            const detail::StTensor* mdkr = opt_slots2d(mpfx + "dkappa_rem", N, bm);
            if (bm) return false;

            CrossPassMixerHost& mx = out.cross_pass_mixers[(size_t) (p - 1)][(size_t) i];
            mx.hidden = N;
            mx.rank = R_m;
            mx.norm_w = mnw->data;
            mx.mix_a = mma->data;
            mx.mix_b = mmb->data;
            mx.g_eff.resize((size_t) N);
            mx.dk_eff.resize((size_t) N);
            const bool have_mx_pp = out.cfg.per_pass_conditioning && mgp && mgr && mdkp && mdkr;
            const int ns_g = have_mx_pp ? (int) std::min(mgp->shape[0], mgr->shape[0]) : 0;
            const int ns_d = have_mx_pp ? (int) std::min(mdkp->shape[0], mdkr->shape[0]) : 0;
            const int pig = clamp_loop_slot(p_idx, ns_g, max_slot), rig = clamp_loop_slot(rem_idx, ns_g, max_slot);
            const int pid = clamp_loop_slot(p_idx, ns_d, max_slot), rid = clamp_loop_slot(rem_idx, ns_d, max_slot);
            for (int c = 0; c < N; ++c) {
                float gv = mg->data[(size_t) c];
                float dkv = mdk->data[(size_t) c];
                if (have_mx_pp) {
                    gv += mgp->data[(size_t) pig * N + c] + mgr->data[(size_t) rig * N + c];
                    dkv += mdkp->data[(size_t) pid * N + c] + mdkr->data[(size_t) rid * N + c];
                }
                mx.g_eff[(size_t) c] = gv;
                mx.dk_eff[(size_t) c] = dkv;
            }

            if (!load_layer_loras(out.cfg.core_start + i, "core_steps." + std::to_string(i) + ".layer", p_idx, rem_idx,
                                  out.cfg.per_pass_conditioning, out.pass_loras[(size_t) (p - 1)][(size_t) i]))
                return false;
        }
    }

    const int n_coda = std::max(0, std::min(out.cfg.coda_lora_layers, n_layers - out.cfg.core_end));
    out.coda_loras.resize((size_t) n_coda);
    for (int j = 0; j < n_coda; ++j) {
        if (!load_layer_loras(out.cfg.core_end + j, "coda." + std::to_string(j), -1, -1, false, out.coda_loras[(size_t) j]))
            return false;
    }
    return true;
}

}
