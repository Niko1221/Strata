// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_weight_store.hpp - Direct multi-shard HuggingFace safetensors
// streaming loader for Amazon-FMR/Ergo with bounded Tier-1 Host RAM LRU expert cache
// and exact byte-slice Tier-2 NVMe reads (zero full-model RAM loading).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../image/vae/safetensors_lite.hpp"
#include "../inkling2/ink_json.h"
#include "ergo_config.hpp"
#include "ergo_mxfp4.hpp"

namespace strata::ergo {

struct ErgoLayerTrunkHost {
    int layer_idx = -1;
    bool is_dense = false;

    std::vector<float>    attn_norm;           // [H]
    std::vector<uint16_t> wqkv_bf16;           // [QKV, H]
    std::vector<float>    q_norm;              // [head_dim]
    std::vector<float>    k_norm;              // [head_dim]
    std::vector<uint16_t> wo_bf16;             // [H, Q]
    std::vector<float>    post_attn_norm;      // [H] (pre-folded with sigmoid(post_attention_residual.scale))
    std::vector<float>    attn_resid_scale;    // [H] (sqrt(1+sig)*exp(-0.5*softplus))

    std::vector<float>    ffn_norm;            // [H]
    std::vector<float>    post_ffn_norm;       // [H] (pre-folded)
    std::vector<float>    ffn_resid_scale;     // [H]

    // MoE trunk (il >= num_dense_blocks): already transposed to row-major [out, in]
    std::vector<uint16_t> gate_kernel_bf16;    // [E, H]
    std::vector<float>    router_bias;         // [E]
    std::vector<uint16_t> shared_up_bf16;      // [SH, H]
    std::vector<uint16_t> shared_down_bf16;    // [H, SH]
    std::vector<float>    shared_out_norm;     // [H]
    std::vector<float>    expert_out_norms;    // [E * H]
};

// One routed expert stored in contiguous flat bytes for direct PCIe H2D DMA.
struct ErgoExpertHost {
    int layer_idx = -1;
    int expert_id = -1;
    bool is_mxfp4 = true;

    // MXFP4 layout:
    //   up_packed  : [I, H/2]  U8
    //   up_scale   : [I, H/32] U8
    //   down_packed: [H, I/2]  U8
    //   down_scale : [H, I/32] U8
    //   out_norm   : [H]       F32
    std::vector<uint8_t> flat_bytes;
    uint64_t up_packed_off   = 0;
    uint64_t up_scale_off    = 0;
    uint64_t down_packed_off = 0;
    uint64_t down_scale_off  = 0;
    uint64_t out_norm_off    = 0;
};

class ErgoWeightStore {
public:
    ErgoWeightStore() = default;
    ~ErgoWeightStore() { close(); }

    ErgoWeightStore(const ErgoWeightStore&) = delete;
    ErgoWeightStore& operator=(const ErgoWeightStore&) = delete;

    bool open(const std::string& model_dir, int ram_expert_cache_slots, std::string& err) {
        close();
        namespace fs = std::filesystem;
        model_dir_ = model_dir;
        ram_cache_cap_ = std::max(16, ram_expert_cache_slots);

        const fs::path cfg_path = fs::path(model_dir) / "config.json";
        if (!load_ergo_config(cfg_path.string(), cfg_, err)) {
            return false;
        }

        // Discover safetensors shards from model.safetensors.index.json or single model.safetensors.
        std::vector<std::string> shard_rel_paths;
        const fs::path idx_path = fs::path(model_dir) / "model.safetensors.index.json";
        if (fs::exists(idx_path)) {
            std::ifstream f(idx_path, std::ios::binary);
            if (!f) {
                err = "Cannot open " + idx_path.string();
                return false;
            }
            std::ostringstream ss;
            ss << f.rdbuf();
            try {
                const ink2::JVal root = ink2::json_parse(ss.str());
                const auto* wm = root.get("weight_map");
                if (!wm || wm->t != ink2::JVal::OBJ) {
                    err = "model.safetensors.index.json missing weight_map";
                    return false;
                }
                std::unordered_map<std::string, bool> seen;
                for (const auto& kv : wm->o) {
                    if (kv.second.t == ink2::JVal::STR) {
                        const std::string& rel = kv.second.str();
                        if (!seen[rel]) {
                            seen[rel] = true;
                            shard_rel_paths.push_back(rel);
                        }
                    }
                }
                std::sort(shard_rel_paths.begin(), shard_rel_paths.end());
            } catch (const std::exception& e) {
                err = std::string("index.json parse error: ") + e.what();
                return false;
            }
        } else {
            const fs::path single = fs::path(model_dir) / "model.safetensors";
            if (!fs::exists(single)) {
                err = "Neither model.safetensors.index.json nor model.safetensors found in " + model_dir;
                return false;
            }
            shard_rel_paths.push_back("model.safetensors");
        }

        shards_.resize(shard_rel_paths.size());
        for (size_t i = 0; i < shard_rel_paths.size(); ++i) {
            shards_[i].path = (fs::path(model_dir) / shard_rel_paths[i]).string();
            std::string serr = strata::image::st_read_header(shards_[i].path, shards_[i].st);
            if (!serr.empty()) {
                err = "Shard header error (" + shards_[i].path + "): " + serr;
                return false;
            }
            for (const auto& kv : shards_[i].st.tensors) {
                tensor_map_[kv.first] = TensorLoc{i, &kv.second};
            }
        }

        // Validate essential top-level tensors exist.
        for (const char* req : {"tok_embeddings.weight", "norm.weight", "output.weight"}) {
            if (tensor_map_.find(req) == tensor_map_.end()) {
                err = std::string("Missing required Ergo tensor: ") + req;
                return false;
            }
        }
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(io_mu_);
        for (auto& s : shards_) {
            if (s.fp) {
                std::fclose(s.fp);
                s.fp = nullptr;
            }
        }
        shards_.clear();
        tensor_map_.clear();
        ram_lru_.clear();
        ram_map_.clear();
    }

    const ErgoConfig& config() const noexcept { return cfg_; }

    uint64_t ram_cache_hits() const noexcept { return ram_hits_; }
    uint64_t ram_cache_misses() const noexcept { return ram_misses_; }

    bool read_token_embedding(int token_id, float* dst_f32, std::string& err) {
        if (token_id < 0 || token_id >= cfg_.vocab_size) {
            err = "Token ID out of range: " + std::to_string(token_id);
            return false;
        }
        const auto* loc = find_tensor("tok_embeddings.weight", err);
        if (!loc) return false;

        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        if (loc->tensor->dtype == "F32") {
            const uint64_t rel_off = static_cast<uint64_t>(token_id) * H * sizeof(float);
            return read_tensor_slice(*loc, rel_off, dst_f32, H * sizeof(float), err);
        }
        if (loc->tensor->dtype == "BF16") {
            std::vector<uint16_t> tmp(H);
            const uint64_t rel_off = static_cast<uint64_t>(token_id) * H * sizeof(uint16_t);
            if (!read_tensor_slice(*loc, rel_off, tmp.data(), H * sizeof(uint16_t), err)) return false;
            for (size_t i = 0; i < H; ++i) dst_f32[i] = bf16_to_f32(tmp[i]);
            return true;
        }
        err = "Unsupported tok_embeddings dtype: " + loc->tensor->dtype;
        return false;
    }

    bool read_final_norm(std::vector<float>& out, std::string& err) {
        return read_f32_tensor("norm.weight", out, err);
    }

    bool read_lm_head_chunk(int vocab_start, int vocab_count, uint16_t* dst_bf16, std::string& err) {
        const auto* loc = find_tensor("output.weight", err);
        if (!loc) return false;
        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t count = static_cast<size_t>(vocab_count) * H;
        if (loc->tensor->dtype == "BF16") {
            const uint64_t rel_off = static_cast<uint64_t>(vocab_start) * H * sizeof(uint16_t);
            return read_tensor_slice(*loc, rel_off, dst_bf16, count * sizeof(uint16_t), err);
        }
        if (loc->tensor->dtype == "F32") {
            std::vector<float> tmp(count);
            const uint64_t rel_off = static_cast<uint64_t>(vocab_start) * H * sizeof(float);
            if (!read_tensor_slice(*loc, rel_off, tmp.data(), count * sizeof(float), err)) return false;
            for (size_t i = 0; i < count; ++i) dst_bf16[i] = f32_to_bf16(tmp[i]);
            return true;
        }
        err = "Unsupported output.weight dtype: " + loc->tensor->dtype;
        return false;
    }

    // Stream one layer's trunk weights from safetensors and fold Ergo residual gates.
    bool load_layer_trunk(int il, ErgoLayerTrunkHost& out, std::string& err) {
        out.layer_idx = il;
        out.is_dense = cfg_.is_dense_layer(il);
        const std::string pfx = "layers." + std::to_string(il) + ".";

        if (!read_f32_tensor(pfx + "attention_norm.weight", out.attn_norm, err)) return false;
        if (!read_bf16_tensor(pfx + "attention.wqkv.weight", out.wqkv_bf16, err)) return false;
        if (!read_f32_tensor(pfx + "attention.q_norm.weight", out.q_norm, err)) return false;
        if (!read_f32_tensor(pfx + "attention.k_norm.weight", out.k_norm, err)) return false;
        if (!read_bf16_tensor(pfx + "attention.wo.weight", out.wo_bf16, err)) return false;

        // Fold post_attention_norm + post_attention_residual.scale
        std::vector<float> raw_post_attn, raw_attn_res;
        if (!read_f32_tensor(pfx + "post_attention_norm.weight", raw_post_attn, err)) return false;
        if (!read_f32_tensor(pfx + "post_attention_residual.scale", raw_attn_res, err)) return false;
        fold_residual_gate(raw_post_attn, raw_attn_res, out.post_attn_norm, out.attn_resid_scale);

        if (!read_f32_tensor(pfx + "ffn_norm.weight", out.ffn_norm, err)) return false;

        std::vector<float> raw_post_ffn, raw_ffn_res;
        if (!read_f32_tensor(pfx + "post_ffn_norm.weight", raw_post_ffn, err)) return false;
        if (!read_f32_tensor(pfx + "post_ffn_residual.scale", raw_ffn_res, err)) return false;
        fold_residual_gate(raw_post_ffn, raw_ffn_res, out.post_ffn_norm, out.ffn_resid_scale);

        if (!out.is_dense) {
            // gate_kernel is stored as [H, E] in Amazon-FMR/Ergo -> transpose to [E, H]
            std::vector<uint16_t> gate_raw;
            if (!read_bf16_tensor(pfx + "feed_forward.gate_kernel", gate_raw, err)) return false;
            transpose_bf16(gate_raw.data(), cfg_.hidden_size, cfg_.num_experts, out.gate_kernel_bf16);

            if (!read_f32_tensor(pfx + "feed_forward.router_bias", out.router_bias, err)) return false;

            // shared_up_proj: stored [H, SH] -> transpose to [SH, H]
            std::vector<uint16_t> sh_up_raw;
            if (!read_bf16_tensor(pfx + "feed_forward.shared_up_proj", sh_up_raw, err)) return false;
            transpose_bf16(sh_up_raw.data(), cfg_.hidden_size, cfg_.shared_intermediate_size, out.shared_up_bf16);

            // shared_down_proj: stored [SH, H] -> transpose to [H, SH]
            std::vector<uint16_t> sh_dn_raw;
            if (!read_bf16_tensor(pfx + "feed_forward.shared_down_proj", sh_dn_raw, err)) return false;
            transpose_bf16(sh_dn_raw.data(), cfg_.shared_intermediate_size, cfg_.hidden_size, out.shared_down_bf16);

            if (!read_f32_tensor(pfx + "feed_forward.shared_expert_output_norm.scale", out.shared_out_norm, err)) return false;
            if (!read_f32_tensor(pfx + "feed_forward.expert_output_norm.scale", out.expert_out_norms, err)) return false;
        }
        return true;
    }

    // Stream a chunk of Layer 0 dense FFN weights:
    //   up_bf16  : [row_count, H] (rows [row_start .. row_start + row_count) of feed_forward.up.weight [I_dense, H])
    //   down_bf16: [H, row_count] (columns [row_start .. row_start + row_count) of feed_forward.down.weight [H, I_dense])
    bool read_dense_ffn_chunk(int il, int row_start, int row_count,
                              std::vector<uint16_t>& up_bf16,
                              std::vector<uint16_t>& down_bf16,
                              std::string& err) {
        const std::string pfx = "layers." + std::to_string(il) + ".feed_forward.";
        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t I = static_cast<size_t>(cfg_.first_dense_intermediate_size);
        const size_t rc = static_cast<size_t>(row_count);

        const auto* up_loc = find_tensor(pfx + "up.weight", err);
        if (!up_loc) return false;
        up_bf16.resize(rc * H);
        if (!read_bf16_slice(*up_loc, static_cast<uint64_t>(row_start) * H, rc * H, up_bf16.data(), err)) {
            return false;
        }

        const auto* dn_loc = find_tensor(pfx + "down.weight", err);
        if (!dn_loc) return false;
        down_bf16.resize(H * rc);
        // Read row_count columns per output row h in [0..H)
        for (size_t h = 0; h < H; ++h) {
            const uint64_t elem_off = h * I + static_cast<uint64_t>(row_start);
            if (!read_bf16_slice(*dn_loc, elem_off, rc, down_bf16.data() + h * rc, err)) {
                return false;
            }
        }
        return true;
    }

    // Tier-1 RAM LRU + Tier-2 Direct Disk Slice lookup for one routed expert (il, expert_id).
    bool get_expert(int il, int expert_id, const ErgoExpertHost*& out, std::string& err) {
        const uint64_t key = (static_cast<uint64_t>(il) << 32) | static_cast<uint32_t>(expert_id);
        {
            std::lock_guard<std::mutex> lk(lru_mu_);
            auto it = ram_map_.find(key);
            if (it != ram_map_.end()) {
                ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
                out = &it->second->val;
                ++ram_hits_;
                return true;
            }
        }

        ErgoExpertHost exp;
        if (!load_expert_from_disk(il, expert_id, exp, err)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(lru_mu_);
        ++ram_misses_;
        if (static_cast<int>(ram_lru_.size()) >= ram_cache_cap_) {
            const uint64_t evict_key = ram_lru_.back().key;
            ram_map_.erase(evict_key);
            ram_lru_.pop_back();
        }
        ram_lru_.push_front(LruEntry{key, std::move(exp)});
        ram_map_[key] = ram_lru_.begin();
        out = &ram_lru_.front().val;
        return true;
    }

private:
    struct Shard {
        std::string path;
        strata::image::StFile st;
        std::FILE* fp = nullptr;
    };
    struct TensorLoc {
        size_t shard_idx = 0;
        const strata::image::StTensor* tensor = nullptr;
    };
    struct LruEntry {
        uint64_t key = 0;
        ErgoExpertHost val;
    };

    static bool fseek64(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
        return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
        return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
    }

    const TensorLoc* find_tensor(const std::string& name, std::string& err) const {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) {
            err = "Tensor not found in safetensors: " + name;
            return nullptr;
        }
        return &it->second;
    }

    bool read_tensor_slice(const TensorLoc& loc, uint64_t rel_off, void* dst, size_t bytes, std::string& err) {
        if (rel_off + bytes > (loc.tensor->end - loc.tensor->begin)) {
            err = "Safetensors read out of bounds";
            return false;
        }
        std::lock_guard<std::mutex> lk(io_mu_);
        Shard& s = shards_[loc.shard_idx];
        if (!s.fp) {
            s.fp = std::fopen(s.path.c_str(), "rb");
            if (!s.fp) {
                err = "Cannot open shard: " + s.path;
                return false;
            }
        }
        const uint64_t abs_off = s.st.data_start + loc.tensor->begin + rel_off;
        if (!fseek64(s.fp, abs_off) || std::fread(dst, 1, bytes, s.fp) != bytes) {
            err = "Short read in shard: " + s.path;
            return false;
        }
        return true;
    }

    bool read_f32_tensor(const std::string& name, std::vector<float>& out, std::string& err) {
        const auto* loc = find_tensor(name, err);
        if (!loc) return false;
        const uint64_t nbytes = loc->tensor->end - loc->tensor->begin;
        if (loc->tensor->dtype == "F32") {
            out.resize(static_cast<size_t>(nbytes / sizeof(float)));
            return read_tensor_slice(*loc, 0, out.data(), static_cast<size_t>(nbytes), err);
        }
        if (loc->tensor->dtype == "BF16") {
            const size_t n = static_cast<size_t>(nbytes / sizeof(uint16_t));
            std::vector<uint16_t> tmp(n);
            if (!read_tensor_slice(*loc, 0, tmp.data(), static_cast<size_t>(nbytes), err)) return false;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(tmp[i]);
            return true;
        }
        err = "Unsupported F32 tensor dtype (" + loc->tensor->dtype + ") for " + name;
        return false;
    }

    bool read_bf16_tensor(const std::string& name, std::vector<uint16_t>& out, std::string& err) {
        const auto* loc = find_tensor(name, err);
        if (!loc) return false;
        const uint64_t nbytes = loc->tensor->end - loc->tensor->begin;
        if (loc->tensor->dtype == "BF16") {
            out.resize(static_cast<size_t>(nbytes / sizeof(uint16_t)));
            return read_tensor_slice(*loc, 0, out.data(), static_cast<size_t>(nbytes), err);
        }
        if (loc->tensor->dtype == "F32") {
            const size_t n = static_cast<size_t>(nbytes / sizeof(float));
            std::vector<float> tmp(n);
            if (!read_tensor_slice(*loc, 0, tmp.data(), static_cast<size_t>(nbytes), err)) return false;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(tmp[i]);
            return true;
        }
        err = "Unsupported BF16 tensor dtype (" + loc->tensor->dtype + ") for " + name;
        return false;
    }

    bool read_bf16_slice(const TensorLoc& loc, uint64_t elem_off, size_t count, uint16_t* dst, std::string& err) {
        if (loc.tensor->dtype == "BF16") {
            return read_tensor_slice(loc, elem_off * sizeof(uint16_t), dst, count * sizeof(uint16_t), err);
        }
        if (loc.tensor->dtype == "F32") {
            std::vector<float> tmp(count);
            if (!read_tensor_slice(loc, elem_off * sizeof(float), tmp.data(), count * sizeof(float), err)) return false;
            for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16(tmp[i]);
            return true;
        }
        err = "Unsupported slice dtype: " + loc.tensor->dtype;
        return false;
    }

    static void transpose_bf16(const uint16_t* src, int rows, int cols, std::vector<uint16_t>& dst) {
        dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            const uint16_t* srow = src + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                dst[static_cast<size_t>(c) * rows + r] = srow[c];
            }
        }
    }

    static void fold_residual_gate(const std::vector<float>& norm_w,
                                   const std::vector<float>& res_w,
                                   std::vector<float>& folded_norm,
                                   std::vector<float>& resid_scale) {
        const size_t n = norm_w.size();
        folded_norm.resize(n);
        resid_scale.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float bs = 1.0f, rs = 1.0f;
            ergo_residual_gate_scales(res_w[i], bs, rs);
            folded_norm[i] = norm_w[i] * bs;
            resid_scale[i] = rs;
        }
    }

    bool load_expert_from_disk(int il, int e, ErgoExpertHost& out, std::string& err) {
        out.layer_idx = il;
        out.expert_id = e;
        out.is_mxfp4 = cfg_.is_mxfp4;

        const std::string pfx = "layers." + std::to_string(il) + ".feed_forward.";
        const uint64_t H = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t I = static_cast<uint64_t>(cfg_.moe_intermediate_size);

        const auto* norm_loc = find_tensor(pfx + "expert_output_norm.scale", err);
        if (!norm_loc) return false;

        if (cfg_.is_mxfp4) {
            const auto* up_loc  = find_tensor(pfx + "up_proj", err);        if (!up_loc)  return false;
            const auto* ups_loc = find_tensor(pfx + "up_proj_scale", err);  if (!ups_loc) return false;
            const auto* dn_loc  = find_tensor(pfx + "down_proj", err);      if (!dn_loc)  return false;
            const auto* dns_loc = find_tensor(pfx + "down_proj_scale", err); if (!dns_loc) return false;

            const uint64_t up_bytes  = I * (H / 2);
            const uint64_t ups_bytes = I * (H / 32);
            const uint64_t dn_bytes  = H * (I / 2);
            const uint64_t dns_bytes = H * (I / 32);
            const uint64_t n_bytes   = H * sizeof(float);

            out.up_packed_off   = 0;
            out.up_scale_off    = out.up_packed_off + up_bytes;
            out.down_packed_off = out.up_scale_off + ups_bytes;
            out.down_scale_off  = out.down_packed_off + dn_bytes;
            out.out_norm_off    = align_up_u64(out.down_scale_off + dns_bytes, 16ULL);
            out.flat_bytes.resize(static_cast<size_t>(out.out_norm_off + n_bytes));

            if (!read_tensor_slice(*up_loc,  static_cast<uint64_t>(e) * up_bytes,  out.flat_bytes.data() + out.up_packed_off,   static_cast<size_t>(up_bytes),  err)) return false;
            if (!read_tensor_slice(*ups_loc, static_cast<uint64_t>(e) * ups_bytes, out.flat_bytes.data() + out.up_scale_off,    static_cast<size_t>(ups_bytes), err)) return false;
            if (!read_tensor_slice(*dn_loc,  static_cast<uint64_t>(e) * dn_bytes,  out.flat_bytes.data() + out.down_packed_off, static_cast<size_t>(dn_bytes),  err)) return false;
            if (!read_tensor_slice(*dns_loc, static_cast<uint64_t>(e) * dns_bytes, out.flat_bytes.data() + out.down_scale_off,  static_cast<size_t>(dns_bytes), err)) return false;
            if (!read_tensor_slice(*norm_loc, static_cast<uint64_t>(e) * n_bytes,  out.flat_bytes.data() + out.out_norm_off,    static_cast<size_t>(n_bytes),   err)) return false;
            return true;
        }

        // BF16 fallback: stored as [E, in, out] -> transpose to [out, in]
        const auto* up_loc = find_tensor(pfx + "up_proj", err);   if (!up_loc) return false;
        const auto* dn_loc = find_tensor(pfx + "down_proj", err); if (!dn_loc) return false;

        const uint64_t up_bytes = H * I * sizeof(uint16_t);
        const uint64_t dn_bytes = I * H * sizeof(uint16_t);
        const uint64_t n_bytes  = H * sizeof(float);

        std::vector<uint16_t> up_raw(static_cast<size_t>(H * I)), up_t;
        std::vector<uint16_t> dn_raw(static_cast<size_t>(I * H)), dn_t;
        if (!read_tensor_slice(*up_loc, static_cast<uint64_t>(e) * up_bytes, up_raw.data(), static_cast<size_t>(up_bytes), err)) return false;
        if (!read_tensor_slice(*dn_loc, static_cast<uint64_t>(e) * dn_bytes, dn_raw.data(), static_cast<size_t>(dn_bytes), err)) return false;
        transpose_bf16(up_raw.data(), static_cast<int>(H), static_cast<int>(I), up_t);
        transpose_bf16(dn_raw.data(), static_cast<int>(I), static_cast<int>(H), dn_t);

        out.up_packed_off   = 0;
        out.up_scale_off    = up_bytes;
        out.down_packed_off = up_bytes;
        out.down_scale_off  = up_bytes + dn_bytes;
        out.out_norm_off    = align_up_u64(up_bytes + dn_bytes, 16ULL);
        out.flat_bytes.resize(static_cast<size_t>(out.out_norm_off + n_bytes));

        std::memcpy(out.flat_bytes.data() + out.up_packed_off, up_t.data(), static_cast<size_t>(up_bytes));
        std::memcpy(out.flat_bytes.data() + out.down_packed_off, dn_t.data(), static_cast<size_t>(dn_bytes));
        if (!read_tensor_slice(*norm_loc, static_cast<uint64_t>(e) * n_bytes, out.flat_bytes.data() + out.out_norm_off, static_cast<size_t>(n_bytes), err)) return false;
        return true;
    }

    std::string model_dir_;
    ErgoConfig cfg_;
    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorLoc> tensor_map_;

    std::mutex io_mu_;
    std::mutex lru_mu_;
    int ram_cache_cap_ = 256;
    std::list<LruEntry> ram_lru_;
    std::unordered_map<uint64_t, std::list<LruEntry>::iterator> ram_map_;
    uint64_t ram_hits_   = 0;
    uint64_t ram_misses_ = 0;
};

}  // namespace strata::ergo
