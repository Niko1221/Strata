// mc5_dspark.hpp — DSpark block drafter GGUF loader for MiniCPM5-15B-A2.5B.
// Loads official MiniCPM5-15B-A2.5B-DSpark.gguf (general.architecture = "dflash"):
//   * 5 Qwen3-style GQA layers with per-head Q/K RMSNorm and bidirectional block attention
//   * fc + enc.output_norm over concatenated target taps [1, 7, 13, 19, 25]
//   * rank-256 Markov bigram head + optional confidence head
#pragma once

#include "mc5_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace strata::mc5 {

struct DsparkConfig {
    int n_layers = 5;
    int n_embd = 2048;
    int n_ff = 8192;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int n_rot = 128;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    int block_size = 7;
    int mask_token_id = 5;
    int markov_rank = 256;
    int n_vocab = 130560;
    bool sample_from_anchor = true;  // true => crop_first = false (all block_size rows predict)
    bool has_confidence_head = false;
    std::vector<int> target_layer_ids = {1, 7, 13, 19, 25};
};

struct DsparkLayerWeights {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> attn_q_norm;
    std::vector<float> attn_k_norm;
    TensorView attn_q;
    TensorView attn_k;
    TensorView attn_v;
    TensorView attn_output;
    TensorView ffn_gate;
    TensorView ffn_up;
    TensorView ffn_down;
};

class Mc5DsparkModel {
public:
    DsparkConfig cfg;
    TensorView fc;
    std::vector<float> enc_norm;
    std::vector<float> output_norm;
    TensorView markov_w1;
    TensorView markov_w2;
    std::vector<float> conf_w;  // [n_embd + markov_rank]
    float conf_b = 0.0f;
    std::vector<DsparkLayerWeights> layers;
    size_t total_tensor_bytes = 0;
    bool is_mmapped = false;
    double load_ms = 0.0;
    std::string path;

    Mc5DsparkModel() = default;
    ~Mc5DsparkModel() { release_mapping(); }

    Mc5DsparkModel(const Mc5DsparkModel&) = delete;
    Mc5DsparkModel& operator=(const Mc5DsparkModel&) = delete;

    bool load(const std::string& gguf_path, const ModelConfig& target_cfg, std::string& err, bool use_mmap = true) {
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
            err = std::string("DSpark open failed: ") + e.what();
            return false;
        }
        const strata::GgufModel& model = *model_ptr;
        const auto& meta = model.shard(0);

        const auto* arch = meta.get("general.architecture");
        if (!arch || (arch->s != "dflash" && arch->s != "dspark" && arch->s != "qwen3")) {
            err = "DSpark expected architecture 'dflash', got '" + (arch ? arch->s : "unknown") + "'";
            return false;
        }
        const std::string pfx = arch->s + ".";

        auto get_i = [&](const char* k, int def) -> int {
            if (const auto* v = meta.get(pfx + k); v && v->is_num()) return (int)v->u;
            if (const auto* v = meta.get(std::string("dflash.") + k); v && v->is_num()) return (int)v->u;
            return def;
        };
        auto get_f = [&](const char* k, float def) -> float {
            if (const auto* v = meta.get(pfx + k); v && v->is_num()) return (float)v->num();
            if (const auto* v = meta.get(std::string("dflash.") + k); v && v->is_num()) return (float)v->num();
            return def;
        };

        cfg.n_layers = get_i("block_count", 5);
        cfg.n_embd = get_i("embedding_length", target_cfg.n_embd);
        cfg.n_ff = get_i("feed_forward_length", 8192);
        cfg.n_head = get_i("attention.head_count", 32);
        cfg.n_head_kv = get_i("attention.head_count_kv", 2);
        cfg.head_dim = get_i("attention.key_length", 128);
        cfg.n_rot = get_i("rope.dimension_count", cfg.head_dim);
        cfg.rms_eps = get_f("attention.layer_norm_rms_epsilon", 1e-6f);
        cfg.rope_theta = get_f("rope.freq_base", target_cfg.rope_theta);
        cfg.block_size = get_i("block_size", 7);
        cfg.sample_from_anchor = get_i("sample_from_anchor", 1) != 0;
        cfg.has_confidence_head = get_i("has_confidence_head", 0) != 0;
        if (const auto* v = meta.get("tokenizer.ggml.mask_token_id"); v && v->is_num()) {
            cfg.mask_token_id = (int)v->u;
        }
        cfg.n_vocab = target_cfg.n_vocab;

        // Read dflash.target_layers from GGUF header array (stored 1-based in llama.cpp/GGUF converter)
        std::vector<int> raw_targets;
        if (!read_i32_array(gguf_path, pfx + "target_layers", raw_targets)) {
            (void)read_i32_array(gguf_path, "dflash.target_layers", raw_targets);
        }
        if (!raw_targets.empty()) {
            const bool has_zero = std::find(raw_targets.begin(), raw_targets.end(), 0) != raw_targets.end();
            cfg.target_layer_ids.clear();
            for (int lid : raw_targets) {
                cfg.target_layer_ids.push_back(has_zero ? lid : (lid - 1));
            }
        }
        for (int lid : cfg.target_layer_ids) {
            if (lid < 0 || lid >= target_cfg.n_layers) {
                err = "DSpark target_layer_id " + std::to_string(lid) + " out of target layer range";
                return false;
            }
        }
        if (cfg.n_embd != target_cfg.n_embd) {
            err = "DSpark hidden size mismatch vs target model";
            return false;
        }

        for (const auto& t : meta.tensors()) {
            if (!is_supported_type(t.type)) {
                err = std::string("DSpark unsupported tensor type ") + t.type_name() + " for " + t.name;
                return false;
            }
        }

        const size_t data_start = (size_t)meta.data_start();
#if MC5_HAS_MMAP
        if (use_mmap) {
            int fd = open(gguf_path.c_str(), O_RDONLY);
            if (fd < 0) { err = "failed to open " + gguf_path; return false; }
            struct stat st{};
            if (fstat(fd, &st) != 0 || (size_t)st.st_size < data_start) {
                close(fd);
                err = "invalid DSpark GGUF file size";
                return false;
            }
            const size_t file_size = (size_t)st.st_size;
            void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mapped == MAP_FAILED) { err = "mmap failed for " + gguf_path; return false; }
            mmap_base_ = mapped;
            mmap_len_ = file_size;
            data_ptr_ = reinterpret_cast<const uint8_t*>(mapped) + data_start;
            total_tensor_bytes = file_size - data_start;
            is_mmapped = true;
        }
#endif
        if (!is_mmapped) {
            std::ifstream f(gguf_path, std::ios::binary | std::ios::ate);
            if (!f) { err = "failed to open " + gguf_path; return false; }
            const size_t file_size = (size_t)f.tellg();
            if (data_start > file_size) { err = "invalid DSpark data_start"; return false; }
            data_buf_.resize(file_size - data_start);
            f.seekg((std::streamoff)data_start, std::ios::beg);
            if (!data_buf_.empty() &&
                !f.read(reinterpret_cast<char*>(data_buf_.data()), (std::streamsize)data_buf_.size())) {
                err = "failed reading DSpark tensor data";
                return false;
            }
            data_ptr_ = data_buf_.data();
            total_tensor_bytes = data_buf_.size();
        }

        auto view_of = [&](const std::string& name, size_t n_cols, size_t n_rows) -> TensorView {
            size_t shard_idx = 0;
            const auto* ti = model.find(name, &shard_idx);
            TensorView tv;
            if (!ti) return tv;
            tv.data = data_ptr_ + ti->offset;
            tv.type = ti->type;
            tv.n_cols = n_cols;
            tv.n_rows = n_rows;
            tv.n_experts = 1;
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

        const size_t n_taps = cfg.target_layer_ids.size();
        fc = view_of("fc.weight", n_taps * cfg.n_embd, cfg.n_embd);
        if (!fc.data) { err = "DSpark missing fc.weight"; return false; }

        if (model.find("enc.output_norm.weight")) enc_norm = f32_vec_of("enc.output_norm.weight", cfg.n_embd);
        else enc_norm = f32_vec_of("hidden_norm.weight", cfg.n_embd);

        if (model.find("output_norm.weight")) output_norm = f32_vec_of("output_norm.weight", cfg.n_embd);
        else output_norm = f32_vec_of("norm.weight", cfg.n_embd);

        // Markov head (rank inferred from markov_w1.weight shape[0] if available)
        if (const auto* w1i = model.find("markov_w1.weight"); w1i && w1i->shape.size() >= 2) {
            cfg.markov_rank = (int)w1i->shape[0];
            const size_t m_vocab = (size_t)w1i->shape[1];
            markov_w1 = view_of("markov_w1.weight", cfg.markov_rank, m_vocab);
            markov_w2 = view_of("markov_w2.weight", cfg.markov_rank, m_vocab);
        }

        if (model.find("conf_proj.weight")) {
            const size_t cin = (size_t)cfg.n_embd + cfg.markov_rank;
            conf_w = f32_vec_of("conf_proj.weight", cin);
            auto cb = f32_vec_of("conf_proj.bias", 1);
            if (!cb.empty()) conf_b = cb[0];
            cfg.has_confidence_head = true;
        } else {
            cfg.has_confidence_head = false;
        }

        const size_t q_dim = (size_t)cfg.n_head * cfg.head_dim;
        const size_t kv_dim = (size_t)cfg.n_head_kv * cfg.head_dim;
        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& dl = layers[l];
            dl.attn_norm = f32_vec_of(p + "attn_norm.weight", cfg.n_embd);
            dl.ffn_norm = f32_vec_of(p + "ffn_norm.weight", cfg.n_embd);
            dl.attn_q_norm = f32_vec_of(p + "attn_q_norm.weight", cfg.head_dim);
            dl.attn_k_norm = f32_vec_of(p + "attn_k_norm.weight", cfg.head_dim);
            dl.attn_q = view_of(p + "attn_q.weight", cfg.n_embd, q_dim);
            dl.attn_k = view_of(p + "attn_k.weight", cfg.n_embd, kv_dim);
            dl.attn_v = view_of(p + "attn_v.weight", cfg.n_embd, kv_dim);
            dl.attn_output = view_of(p + "attn_output.weight", q_dim, cfg.n_embd);
            dl.ffn_gate = view_of(p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff);
            dl.ffn_up = view_of(p + "ffn_up.weight", cfg.n_embd, cfg.n_ff);
            dl.ffn_down = view_of(p + "ffn_down.weight", cfg.n_ff, cfg.n_embd);
            if (!dl.attn_q.data || !dl.attn_k.data || !dl.attn_v.data || !dl.attn_output.data ||
                !dl.ffn_gate.data || !dl.ffn_up.data || !dl.ffn_down.data) {
                err = "DSpark missing layer tensor at layer " + std::to_string(l);
                return false;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

private:
    const uint8_t* data_ptr_ = nullptr;
    std::vector<uint8_t> data_buf_;
    void* mmap_base_ = nullptr;
    size_t mmap_len_ = 0;

    void release_mapping() {
#if MC5_HAS_MMAP
        if (mmap_base_ && mmap_len_ > 0) munmap(mmap_base_, mmap_len_);
#endif
        mmap_base_ = nullptr;
        mmap_len_ = 0;
    }

    static bool read_i32_array(const std::string& gguf_path, const std::string& target_key, std::vector<int>& out) {
        std::ifstream f(gguf_path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](void* dst, size_t n) { return (bool)f.read(reinterpret_cast<char*>(dst), (std::streamsize)n); };
        auto r_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto r_i32 = [&]() { int32_t v = 0; rd(&v, 4); return v; };
        auto r_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto r_str = [&]() {
            const uint64_t n = r_u64();
            std::string s;
            if (n <= (1ull << 24)) { s.resize((size_t)n); if (n > 0) rd(s.data(), (size_t)n); }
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
        if (r_u32() != 0x46554747u) return false;
        (void)r_u32();
        (void)r_u64();
        const uint64_t n_kv = r_u64();
        for (uint64_t i = 0; i < n_kv && f; ++i) {
            const std::string key = r_str();
            const uint32_t type = r_u32();
            if (key == target_key && type == 9) {
                const uint32_t et = r_u32();
                const uint64_t cnt = r_u64();
                if ((et == 4 || et == 5) && cnt <= 256) {
                    out.resize((size_t)cnt);
                    for (uint64_t k = 0; k < cnt; ++k) out[(size_t)k] = r_i32();
                    return true;
                }
            }
            skip_val(skip_val, type);
        }
        return false;
    }
};

}  // namespace strata::mc5
