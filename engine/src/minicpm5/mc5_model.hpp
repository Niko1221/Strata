// mc5_model.hpp — MiniCPM5-15B-A2.5B GGUF loader reusing Strata's gguf_reader, family_layout, and safety planner.
// Uses POSIX mmap (PROT_READ, MAP_PRIVATE) for instant loading and zero double-RAM allocation,
// with a portable heap-read fallback (`use_mmap = false`).
#pragma once

#include "mc5_quant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/gpu_duty_limiter.hpp"
#include "strata/core/minicpm5_config.hpp"

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define MC5_HAS_MMAP 1
#else
#define MC5_HAS_MMAP 0
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::mc5 {

struct TensorView {
    const uint8_t* data = nullptr;
    uint32_t type = GGML_F32;
    size_t n_cols = 0;
    size_t n_rows = 0;
    size_t n_experts = 1;
    size_t expert_bytes = 0;

    const uint8_t* expert_ptr(size_t e) const noexcept {
        return data + e * expert_bytes;
    }
};

struct LayerWeights {
    bool is_dense = false;
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    TensorView attn_q;
    TensorView attn_k;
    TensorView attn_v;
    TensorView attn_output;
    TensorView attn_gate;

    // Dense layer (layer < n_dense_layers)
    TensorView ffn_gate;
    TensorView ffn_up;
    TensorView ffn_down;

    // MoE layer (layer >= n_dense_layers)
    std::vector<float> router_weight; // [n_expert * n_embd] row-major (e * n_embd + i)
    std::vector<float> router_bias;   // [n_expert]
    TensorView ffn_gate_exps;
    TensorView ffn_up_exps;
    TensorView ffn_down_exps;
    TensorView ffn_gate_shexp;
    TensorView ffn_up_shexp;
    TensorView ffn_down_shexp;
};

struct ModelConfig {
    int n_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_rot = 0;
    int n_vocab = 0;
    int n_dense_layers = 0;
    int n_ff_dense = 0;
    int n_expert = 0;
    int top_k = 0;
    int n_ff = 0;
    int n_ff_shexp = 0;
    bool expert_weights_norm = true;
    float expert_weights_scale = 3.66f;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    int eos_token_id = 1;
    int bos_token_id = 0;
    bool add_bos_token = true;
    std::string tokenizer_model; // "gpt2", "llama", etc.
};

struct ChatMessage {
    std::string role;
    std::string content;
};

namespace bpe_bytes {

// Build standard GPT-2 byte <-> unicode codepoint tables (used by Llama3/Qwen/MiniCPM5 GPT-2 BPE GGUFs).
inline std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

inline bool is_direct_byte(uint32_t b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

inline const std::vector<std::string>& byte_to_tok() {
    static const std::vector<std::string> tbl = [] {
        std::vector<std::string> t(256);
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
            if (is_direct_byte(b)) {
                t[b] = utf8_encode_cp(b);
            } else {
                t[b] = utf8_encode_cp(256 + extra++);
            }
        }
        return t;
    }();
    return tbl;
}

inline const std::unordered_map<uint32_t, uint8_t>& cp_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> map = [] {
        std::unordered_map<uint32_t, uint8_t> m;
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) {
            if (is_direct_byte(b)) {
                m[b] = (uint8_t)b;
            } else {
                m[256 + extra++] = (uint8_t)b;
            }
        }
        return m;
    }();
    return map;
}

inline std::string encode_bytes_gpt2(const std::string& raw) {
    const auto& tbl = byte_to_tok();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += tbl[c];
    return out;
}

inline std::string decode_bytes_gpt2(const std::string& tok) {
    const auto& map = cp_to_byte();
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        unsigned char c0 = (unsigned char)tok[i];
        uint32_t cp = 0;
        size_t step = 1;
        if (c0 < 0x80u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < tok.size()) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((unsigned char)tok[i + 1] & 0x3Fu);
            step = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < tok.size()) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                 ((uint32_t)((unsigned char)tok[i + 1] & 0x3Fu) << 6) |
                 (uint32_t)((unsigned char)tok[i + 2] & 0x3Fu);
            step = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < tok.size()) {
            cp = ((uint32_t)(c0 & 0x07u) << 18) |
                 ((uint32_t)((unsigned char)tok[i + 1] & 0x3Fu) << 12) |
                 ((uint32_t)((unsigned char)tok[i + 2] & 0x3Fu) << 6) |
                 (uint32_t)((unsigned char)tok[i + 3] & 0x3Fu);
            step = 4;
        } else {
            out.push_back((char)c0);
            ++i;
            continue;
        }
        auto it = map.find(cp);
        if (it != map.end()) out.push_back((char)it->second);
        else out.append(tok, i, step);
        i += step;
    }
    return out;
}

inline std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        size_t len = 1;
        if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        len = std::min(len, s.size() - i);
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

}  // namespace bpe_bytes

/// Format messages using ChatML template (`<|im_start|>role\ncontent<|im_end|>\n`).
inline std::string format_chatml(const std::vector<ChatMessage>& messages, bool add_generation_prompt = true) {
    std::string out;
    for (const auto& m : messages) {
        const std::string role = m.role.empty() ? "user" : m.role;
        out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

class Mc5Model {
public:
    ModelConfig cfg;
    TensorView token_embd;
    std::vector<float> output_norm;
    TensorView output_weight;
    std::vector<LayerWeights> layers;
    std::vector<std::string> vocab;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::vector<std::string> special_tokens;
    size_t total_tensor_bytes = 0;
    bool is_mmapped = false;
    double load_ms = 0.0;
    std::string path;

    Mc5Model() = default;
    ~Mc5Model() { release_mapping(); }

    Mc5Model(const Mc5Model&) = delete;
    Mc5Model& operator=(const Mc5Model&) = delete;

    bool load(const std::string& gguf_path, std::string& err, bool use_mmap = true) {
        const auto t0 = std::chrono::steady_clock::now();
        release_mapping();
        data_buf_.clear();
        data_ptr_ = nullptr;
        is_mmapped = false;
        path = gguf_path;

        std::unique_ptr<strata::GgufModel> model_ptr;
        try {
            model_ptr = std::make_unique<strata::GgufModel>(strata::GgufModel::open(gguf_path));
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        const strata::GgufModel& model = *model_ptr;

        const auto& meta = model.shard(0);
        const strata::ModelFamily fam = strata::model_family(meta);
        if (fam != strata::ModelFamily::MiniCPM5Moe) {
            const auto* av = meta.get("general.architecture");
            err = "expected architecture minicpm5_moe, got " + (av ? av->s : std::string("unknown"));
            return false;
        }
        const std::string arch_err = strata::check_architecture_minicpm5(meta);
        if (!arch_err.empty()) {
            err = arch_err;
            return false;
        }

        strata::core::ModelGeometry geom;
        int64_t top_k = 0;
        if (!strata::core::geometry_from_gguf(meta, geom, top_k, err)) return false;
        size_t checked = 0;
        if (!strata::core::check_gguf_layout(model, geom, err, &checked)) return false;

        cfg.n_layers = (int)geom.n_layers;
        cfg.n_embd = (int)geom.n_embd;
        cfg.n_head = (int)geom.n_head;
        cfg.n_head_kv = (int)geom.n_head_kv;
        cfg.head_dim = (int)geom.head_dim;
        cfg.n_rot = (int)geom.n_rot;
        cfg.n_vocab = (int)geom.n_vocab;
        cfg.n_dense_layers = (int)geom.n_dense_layers;
        cfg.n_ff_dense = (int)geom.n_ff_dense;
        cfg.n_expert = (int)geom.n_expert;
        cfg.top_k = (int)top_k;
        cfg.n_ff = (int)geom.n_ff;
        cfg.n_ff_shexp = (int)geom.n_ff_shexp;
        cfg.expert_weights_norm = geom.expert_weights_norm;
        cfg.expert_weights_scale = (float)geom.expert_weights_scale;

        if (const auto* v = meta.get("minicpm5_moe.attention.layer_norm_rms_epsilon"); v && v->is_num())
            cfg.rms_eps = (float)v->num();
        if (const auto* v = meta.get("minicpm5_moe.rope.freq_base"); v && v->is_num())
            cfg.rope_theta = (float)v->num();
        if (const auto* v = meta.get("tokenizer.ggml.bos_token_id"); v && v->is_num())
            cfg.bos_token_id = (int)v->u;
        if (const auto* v = meta.get("tokenizer.ggml.eos_token_id"); v && v->is_num())
            cfg.eos_token_id = (int)v->u;
        if (const auto* v = meta.get("tokenizer.ggml.add_bos_token"); v)
            cfg.add_bos_token = (v->u != 0);
        if (const auto* v = meta.get("tokenizer.ggml.model"); v && !v->s.empty())
            cfg.tokenizer_model = v->s;

        // Check supported types for all tensors.
        for (const auto& t : meta.tensors()) {
            if (!is_supported_type(t.type)) {
                err = std::string("unsupported quantization type ") + t.type_name() + " for tensor " + t.name +
                      " (v1 supports F32, F16, BF16, Q8_0, Q4_K, Q6_K)";
                return false;
            }
        }

        const size_t data_start = (size_t)meta.data_start();
#if MC5_HAS_MMAP
        if (use_mmap) {
            int fd = open(gguf_path.c_str(), O_RDONLY);
            if (fd < 0) {
                err = "failed to open " + gguf_path;
                return false;
            }
            struct stat st{};
            if (fstat(fd, &st) != 0 || (size_t)st.st_size < data_start) {
                close(fd);
                err = "invalid GGUF file size";
                return false;
            }
            const size_t file_size = (size_t)st.st_size;
            void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mapped == MAP_FAILED) {
                err = "mmap failed for " + gguf_path;
                return false;
            }
            mmap_base_ = mapped;
            mmap_len_ = file_size;
            data_ptr_ = reinterpret_cast<const uint8_t*>(mapped) + data_start;
            total_tensor_bytes = file_size - data_start;
            is_mmapped = true;
        }
#endif
        if (!is_mmapped) {
            std::ifstream f(gguf_path, std::ios::binary | std::ios::ate);
            if (!f) {
                err = "failed to open " + gguf_path;
                return false;
            }
            const size_t file_size = (size_t)f.tellg();
            if (data_start > file_size) {
                err = "invalid GGUF data_start";
                return false;
            }
            data_buf_.resize(file_size - data_start);
            f.seekg((std::streamoff)data_start, std::ios::beg);
            if (!data_buf_.empty() &&
                !f.read(reinterpret_cast<char*>(data_buf_.data()), (std::streamsize)data_buf_.size())) {
                err = "failed reading GGUF tensor data";
                return false;
            }
            data_ptr_ = data_buf_.data();
            total_tensor_bytes = data_buf_.size();
        }

        auto view_of = [&](const std::string& name, size_t n_cols, size_t n_rows, size_t n_exps = 1) -> TensorView {
            size_t shard_idx = 0;
            const auto* ti = model.find(name, &shard_idx);
            TensorView tv;
            if (!ti) return tv;
            tv.data = data_ptr_ + ti->offset;
            tv.type = ti->type;
            tv.n_cols = n_cols;
            tv.n_rows = n_rows;
            tv.n_experts = n_exps;
            tv.expert_bytes = row_bytes(ti->type, n_cols) * n_rows;
            return tv;
        };

        auto f32_vec_of = [&](const std::string& name, size_t count) -> std::vector<float> {
            size_t shard_idx = 0;
            const auto* ti = model.find(name, &shard_idx);
            std::vector<float> out(count, 0.0f);
            if (!ti) return out;
            dequant_row(data_ptr_ + ti->offset, ti->type, count, out.data());
            return out;
        };

        token_embd = view_of("token_embd.weight", cfg.n_embd, cfg.n_vocab);
        output_norm = f32_vec_of("output_norm.weight", cfg.n_embd);
        output_weight = view_of("output.weight", cfg.n_embd, cfg.n_vocab);
        if (!output_weight.data && token_embd.data) {
            output_weight = token_embd; // tied embeddings support
        }

        const size_t q_dim = (size_t)cfg.n_head * cfg.head_dim;
        const size_t kv_dim = (size_t)cfg.n_head_kv * cfg.head_dim;
        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerWeights& lw = layers[l];
            lw.is_dense = l < cfg.n_dense_layers;
            lw.attn_norm = f32_vec_of(p + "attn_norm.weight", cfg.n_embd);
            lw.ffn_norm = f32_vec_of(p + "ffn_norm.weight", cfg.n_embd);
            lw.attn_q = view_of(p + "attn_q.weight", cfg.n_embd, q_dim);
            lw.attn_k = view_of(p + "attn_k.weight", cfg.n_embd, kv_dim);
            lw.attn_v = view_of(p + "attn_v.weight", cfg.n_embd, kv_dim);
            lw.attn_output = view_of(p + "attn_output.weight", q_dim, cfg.n_embd);
            lw.attn_gate = view_of(p + "attn_gate.weight", cfg.n_embd, q_dim);

            if (lw.is_dense) {
                lw.ffn_gate = view_of(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff_dense);
                lw.ffn_up = view_of(p + "ffn_up.weight", cfg.n_embd, cfg.n_ff_dense);
                lw.ffn_down = view_of(p + "ffn_down.weight", cfg.n_ff_dense, cfg.n_embd);
            } else {
                lw.router_weight = f32_vec_of(p + "ffn_gate_inp.weight", (size_t)cfg.n_embd * cfg.n_expert);
                lw.router_bias = f32_vec_of(p + "exp_probs_b.bias", cfg.n_expert);
                lw.ffn_gate_exps = view_of(p + "ffn_gate_exps.weight", cfg.n_embd, cfg.n_ff, cfg.n_expert);
                lw.ffn_up_exps = view_of(p + "ffn_up_exps.weight", cfg.n_embd, cfg.n_ff, cfg.n_expert);
                lw.ffn_down_exps = view_of(p + "ffn_down_exps.weight", cfg.n_ff, cfg.n_embd, cfg.n_expert);
                lw.ffn_gate_shexp = view_of(p + "ffn_gate_shexp.weight", cfg.n_embd, cfg.n_ff_shexp);
                lw.ffn_up_shexp = view_of(p + "ffn_up_shexp.weight", cfg.n_embd, cfg.n_ff_shexp);
                lw.ffn_down_shexp = view_of(p + "ffn_down_shexp.weight", cfg.n_ff_shexp, cfg.n_embd);
            }
        }

        // Load full tokenizer vocab, merges, and token types in one header scan.
        load_tokenizer(gguf_path);
        const auto t1 = std::chrono::steady_clock::now();
        load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    bool is_gpt2_bpe() const noexcept {
        return cfg.tokenizer_model == "gpt2";
    }

    bool is_stop_token(int32_t id) const noexcept {
        if (id == cfg.eos_token_id) return true;
        if (id >= 0 && (size_t)id < vocab.size()) {
            const auto& t = vocab[id];
            if (t == "<|im_end|>" || t == "<|endoftext|>" || t == "</s>" || t == "<eos>") return true;
        }
        return false;
    }

    std::vector<int32_t> encode_text(const std::string& text, bool prepend_bos = true) const {
        std::vector<int32_t> ids;
        if (prepend_bos && cfg.add_bos_token && cfg.bos_token_id >= 0 && cfg.bos_token_id < cfg.n_vocab) {
            ids.push_back(cfg.bos_token_id);
        }
        // Split around special tokens (control/added tokens like <|im_start|>, <|im_end|>, <think>, </think>).
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_pos = std::string::npos;
            std::string matched_tok;
            for (const auto& sp : special_tokens) {
                if (sp.empty()) continue;
                const size_t f = text.find(sp, pos);
                if (f != std::string::npos &&
                    (f < next_pos || (f == next_pos && sp.size() > matched_tok.size()))) {
                    next_pos = f;
                    matched_tok = sp;
                }
            }
            if (next_pos == std::string::npos) {
                encode_plain_segment(text.substr(pos), ids);
                break;
            }
            if (next_pos > pos) {
                encode_plain_segment(text.substr(pos, next_pos - pos), ids);
            }
            auto it = token_to_id.find(matched_tok);
            if (it != token_to_id.end()) ids.push_back(it->second);
            pos = next_pos + matched_tok.size();
        }
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id >= 0 && (size_t)id < vocab.size()) {
            std::string s = vocab[id];
            if (is_special_token_id(id)) {
                return s;
            }
            // SentencePiece <0xXX> byte fallback
            if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
                char* end = nullptr;
                unsigned long val = std::strtoul(s.c_str() + 3, &end, 16);
                if (end == s.c_str() + 5 && val <= 0xFFul) {
                    return std::string(1, (char)(unsigned char)val);
                }
            }
            if (is_gpt2_bpe()) {
                return bpe_bytes::decode_bytes_gpt2(s);
            }
            size_t pos = 0;
            while ((pos = s.find("\xe2\x96\x81", pos)) != std::string::npos) {
                s.replace(pos, 3, " ");
                pos += 1;
            }
            return s;
        }
        return "<tok:" + std::to_string(id) + ">";
    }

    std::string decode_tokens(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

private:
    const uint8_t* data_ptr_ = nullptr;
    std::vector<uint8_t> data_buf_;
    void* mmap_base_ = nullptr;
    size_t mmap_len_ = 0;

    void release_mapping() {
#if MC5_HAS_MMAP
        if (mmap_base_ && mmap_len_ > 0) {
            munmap(mmap_base_, mmap_len_);
        }
#endif
        mmap_base_ = nullptr;
        mmap_len_ = 0;
    }

    bool is_special_token_id(int32_t id) const noexcept {
        if (id >= 0 && (size_t)id < token_types.size()) {
            // GGML_TOKEN_TYPE_CONTROL = 3, USER_DEFINED = 4
            return token_types[id] == 3 || token_types[id] == 4;
        }
        return false;
    }

    void encode_bpe_word(const std::string& piece, std::vector<int32_t>& out) const {
        std::vector<std::string> syms = bpe_bytes::split_utf8_chars(piece);
        if (syms.empty()) return;
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_ranks.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_rank == std::numeric_limits<int32_t>::max()) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + (std::ptrdiff_t)(best_i + 1));
        }
        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : s) {
                    char hex[8];
                    std::snprintf(hex, sizeof hex, "<0x%02X>", b);
                    auto bt = token_to_id.find(hex);
                    if (bt != token_to_id.end()) out.push_back(bt->second);
                    else out.push_back((int32_t)(b % std::max(1, cfg.n_vocab)));
                }
            }
        }
    }

    void encode_plain_segment(const std::string& raw, std::vector<int32_t>& ids) const {
        if (raw.empty()) return;
        if (!merge_ranks.empty()) {
            if (is_gpt2_bpe()) {
                // Split into whitespace-prefixed chunks (GPT-2 style) for fast BPE merging.
                size_t i = 0;
                while (i < raw.size()) {
                    size_t j = i;
                    if (raw[j] == ' ' && j + 1 < raw.size() && raw[j + 1] != ' ' && raw[j + 1] != '\n') {
                        ++j;
                    }
                    while (j < raw.size() && raw[j] != ' ' && raw[j] != '\n') ++j;
                    if (j == i) {
                        while (j < raw.size() && (raw[j] == ' ' || raw[j] == '\n')) ++j;
                    }
                    encode_bpe_word(bpe_bytes::encode_bytes_gpt2(raw.substr(i, j - i)), ids);
                    i = j;
                }
                return;
            }
            // SentencePiece BPE: replace leading/interior spaces with U+2581.
            std::string sp;
            sp.reserve(raw.size() + 16);
            for (char c : raw) {
                if (c == ' ') sp += "\xe2\x96\x81";
                else sp.push_back(c);
            }
            encode_bpe_word(sp, ids);
            return;
        }
        // Fallback: greedy longest-match against vocab (for tiny/synthetic fixtures without merges).
        size_t i = 0;
        while (i < raw.size()) {
            int32_t best_id = -1;
            size_t best_len = 0;
            const size_t max_len = std::min<size_t>(16, raw.size() - i);
            for (size_t len = max_len; len >= 1; --len) {
                auto it = token_to_id.find(raw.substr(i, len));
                if (it != token_to_id.end()) {
                    best_id = it->second;
                    best_len = len;
                    break;
                }
            }
            if (best_id >= 0) {
                ids.push_back(best_id);
                i += best_len;
            } else {
                ids.push_back((int32_t)((uint8_t)raw[i] % std::max(1, cfg.n_vocab)));
                ++i;
            }
        }
    }

    // Load tokens, merges, and token_type straight from the GGUF header in a single pass.
    void load_tokenizer(const std::string& gguf_path) {
        vocab.clear();
        token_types.clear();
        token_to_id.clear();
        merge_ranks.clear();
        special_tokens.clear();

        std::ifstream f(gguf_path, std::ios::binary);
        if (!f) return;
        auto rd = [&](void* dst, size_t n) { return (bool)f.read(reinterpret_cast<char*>(dst), (std::streamsize)n); };
        auto r_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto r_i32 = [&]() { int32_t v = 0; rd(&v, 4); return v; };
        auto r_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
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

        uint32_t magic = r_u32();
        if (magic != 0x46554747u) return; // "GGUF"
        (void)r_u32(); // version
        (void)r_u64(); // n_tensors
        uint64_t n_kv = r_u64();
        int got_parts = 0;
        for (uint64_t i = 0; i < n_kv && f; ++i) {
            std::string key = r_str();
            uint32_t type = r_u32();
            if (key == "tokenizer.ggml.tokens" && type == 9) {
                uint32_t et = r_u32();
                uint64_t cnt = r_u64();
                if (et == 8 && cnt <= 2000000) {
                    vocab.reserve((size_t)cnt);
                    for (uint64_t k = 0; k < cnt; ++k) {
                        std::string tok = r_str();
                        if (token_to_id.find(tok) == token_to_id.end())
                            token_to_id.emplace(tok, (int32_t)k);
                        vocab.push_back(std::move(tok));
                    }
                    ++got_parts;
                    continue;
                }
            } else if (key == "tokenizer.ggml.merges" && type == 9) {
                uint32_t et = r_u32();
                uint64_t cnt = r_u64();
                if (et == 8 && cnt <= 4000000) {
                    merge_ranks.reserve((size_t)cnt);
                    for (uint64_t k = 0; k < cnt; ++k) {
                        std::string m = r_str();
                        merge_ranks.emplace(std::move(m), (int32_t)k);
                    }
                    ++got_parts;
                    continue;
                }
            } else if (key == "tokenizer.ggml.token_type" && type == 9) {
                uint32_t et = r_u32();
                uint64_t cnt = r_u64();
                if ((et == 5 || et == 4) && cnt <= 2000000) {
                    token_types.reserve((size_t)cnt);
                    for (uint64_t k = 0; k < cnt; ++k) {
                        token_types.push_back(r_i32());
                    }
                    ++got_parts;
                    continue;
                }
            }
            skip_val(skip_val, type);
            if (got_parts == 3) break;
        }

        // Collect well-known ChatML/reasoning markers and control tokens that exist in vocab.
        const char* known_special[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<think>", "</think>", "[THINK]", "[/THINK]",
            "<bos>", "<eos>", "<s>", "</s>",
        };
        for (const char* s : known_special) {
            if (token_to_id.find(s) != token_to_id.end()) special_tokens.emplace_back(s);
        }
        for (size_t i = 0; i < vocab.size() && i < token_types.size(); ++i) {
            if ((token_types[i] == 3 || token_types[i] == 4) && vocab[i].size() >= 3) {
                if (std::find(special_tokens.begin(), special_tokens.end(), vocab[i]) == special_tokens.end()) {
                    special_tokens.push_back(vocab[i]);
                }
            }
        }
    }
};

}  // namespace strata::mc5
