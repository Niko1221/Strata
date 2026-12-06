// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_weight_store.hpp - Direct multi-shard HuggingFace safetensors
// streaming loader for Amazon-FMR/Ergo with bounded Tier-1 Host RAM LRU expert cache
// and exact byte-slice Tier-2 NVMe reads (zero full-model RAM loading).
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <thread>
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

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::ergo {

// Small fixed thread pool for parallel shard reads (expert slices, layer trunks).
class ErgoIoPool {
public:
    // One group of jobs that the caller waits for together.
    struct Batch {
        std::mutex mu;
        std::condition_variable cv;
        int pending = 0;
        std::string err;
        void wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return pending == 0; });
        }
    };

    explicit ErgoIoPool(int n_threads) {
        const int n = std::max(1, n_threads);
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back([this] { run(); });
        }
    }
    ~ErgoIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    ErgoIoPool(const ErgoIoPool&) = delete;
    ErgoIoPool& operator=(const ErgoIoPool&) = delete;

    // `fn` returns false and fills its string on failure; the first error of a batch is kept.
    void submit(Batch& b, std::function<bool(std::string&)> fn) {
        {
            std::lock_guard<std::mutex> lk(b.mu);
            ++b.pending;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_.push_back(Job{&b, std::move(fn)});
        }
        cv_.notify_one();
    }

private:
    struct Job {
        Batch* batch;
        std::function<bool(std::string&)> fn;
    };
    void run() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                j = std::move(jobs_.front());
                jobs_.pop_front();
            }
            std::string e;
            const bool ok = j.fn(e);
            {
                std::lock_guard<std::mutex> lk(j.batch->mu);
                if (!ok && j.batch->err.empty()) j.batch->err = e;
                --j.batch->pending;
            }
            j.batch->cv.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

// Where the five parts of one routed expert sit inside a flat expert slot. The same layout is used in
// host RAM and in VRAM, so a slot is uploaded with one copy. Each part starts in its own 4096-aligned
// region so that it can be read straight from the shard with direct I/O.
struct ErgoExpertLayout {
    bool     is_mxfp4        = true;
    uint64_t up_packed_off   = 0;
    uint64_t up_scale_off    = 0;
    uint64_t down_packed_off = 0;
    uint64_t down_scale_off  = 0;
    uint64_t out_norm_off    = 0;
    uint64_t total_bytes     = 0;
    // Start of each part's 4096-aligned region and the file misalignment kept in front of the data.
    uint64_t region_off[5]   = {0, 0, 0, 0, 0};
    uint64_t lead[5]         = {0, 0, 0, 0, 0};
    uint64_t bytes[5]        = {0, 0, 0, 0, 0};
};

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
#if !defined(_WIN32)
            shards_[i].fd = ::open(shards_[i].path.c_str(), O_RDONLY | O_CLOEXEC);
            if (shards_[i].fd < 0) {
                err = "Cannot open shard: " + shards_[i].path;
                return false;
            }
#if defined(O_DIRECT)
            if (use_direct_io_) {
                // Fails on file systems without direct I/O (tmpfs); reads then go through the page cache.
                shards_[i].fd_direct = ::open(shards_[i].path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            }
#endif
#endif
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
#if !defined(_WIN32)
            if (s.fd >= 0) { ::close(s.fd); s.fd = -1; }
            if (s.fd_direct >= 0) { ::close(s.fd_direct); s.fd_direct = -1; }
#endif
        }
        layouts_.clear();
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

    // Call before open(). Direct I/O keeps expert reads out of the page cache (the engine has its own
    // RAM tier, so caching them twice wastes RAM).
    void set_direct_io(bool on) noexcept { use_direct_io_ = on; }
    bool direct_io_active() const noexcept {
        for (const auto& s : shards_) if (s.fd_direct >= 0) return true;
        return false;
    }

    // Host copy of one layer's router bias only.
    bool read_router_bias(int il, std::vector<float>& out, std::string& err) {
        return read_f32_tensor("layers." + std::to_string(il) + ".feed_forward.router_bias", out, err);
    }

    // Whole Layer-0 dense FFN: up [I_dense, H] and down [H, I_dense], both already row-major [out, in].
    bool read_dense_ffn_full(int il, std::vector<uint16_t>& up_bf16, std::vector<uint16_t>& down_bf16, std::string& err) {
        const std::string pfx = "layers." + std::to_string(il) + ".feed_forward.";
        if (!read_bf16_tensor(pfx + "up.weight", up_bf16, err)) return false;
        return read_bf16_tensor(pfx + "down.weight", down_bf16, err);
    }

    // Largest flat expert slot over all MoE layers (the slot stride for RAM and VRAM caches).
    uint64_t max_expert_slot_bytes(std::string& err) {
        uint64_t m = 0;
        for (int il = cfg_.num_dense_blocks; il < cfg_.num_hidden_layers; ++il) {
            const ErgoExpertLayout* lay = expert_layout(il, err);
            if (!lay) return 0;
            m = std::max(m, lay->total_bytes);
        }
        return m;
    }

    // Layout of layer `il`'s routed experts inside a flat slot. Not thread-safe on first use per layer:
    // call it for every MoE layer once before reading from threads (max_expert_slot_bytes does).
    const ErgoExpertLayout* expert_layout(int il, std::string& err) {
        if (layouts_.empty()) layouts_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
        ErgoExpertLayout& lay = layouts_[static_cast<size_t>(il)];
        if (lay.total_bytes != 0) return &lay;

        const std::string pfx = "layers." + std::to_string(il) + ".feed_forward.";
        const uint64_t H = static_cast<uint64_t>(cfg_.hidden_size);
        const uint64_t I = static_cast<uint64_t>(cfg_.moe_intermediate_size);
        lay.is_mxfp4 = cfg_.is_mxfp4;
        const char* names[5] = {"up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"};
        if (cfg_.is_mxfp4) {
            lay.bytes[0] = I * (H / 2);
            lay.bytes[1] = I * (H / 32);
            lay.bytes[2] = H * (I / 2);
            lay.bytes[3] = H * (I / 32);
        } else {
            lay.bytes[0] = I * H * sizeof(uint16_t);
            lay.bytes[1] = 0;
            lay.bytes[2] = H * I * sizeof(uint16_t);
            lay.bytes[3] = 0;
        }
        lay.bytes[4] = H * sizeof(float);

        uint64_t off = 0;
        for (int p = 0; p < 5; ++p) {
            lay.region_off[p] = off;
            lay.lead[p] = 0;
            if (cfg_.is_mxfp4 && lay.bytes[p] > 0) {
                const auto* loc = find_tensor(pfx + names[p], err);
                if (!loc) return nullptr;
                const Shard& s = shards_[loc->shard_idx];
                // The data keeps its position within a 4096-byte page when every expert's slice starts at
                // the same page offset and that offset keeps 8-byte alignment for the GPU kernels (safetensors pads its header to 8 bytes).
                const uint64_t mis = (s.st.data_start + loc->tensor->begin) % 4096ULL;
                if (s.fd_direct >= 0 && (lay.bytes[p] % 4096ULL) == 0 && (mis % 8ULL) == 0) {
                    lay.lead[p] = mis;
                }
            }
            off += align_up_u64(lay.lead[p] + lay.bytes[p], 4096ULL);
        }
        lay.up_packed_off   = lay.region_off[0] + lay.lead[0];
        lay.up_scale_off    = lay.region_off[1] + lay.lead[1];
        lay.down_packed_off = lay.region_off[2] + lay.lead[2];
        lay.down_scale_off  = lay.region_off[3] + lay.lead[3];
        lay.out_norm_off    = lay.region_off[4] + lay.lead[4];
        lay.total_bytes     = off;
        return &lay;
    }

    // Read part `part` (0..4) of routed expert (il, e) into a flat slot (`slot` must be 4096-aligned and
    // hold layout.total_bytes). Thread-safe; different parts may be read by different threads.
    bool read_expert_part(int il, int e, int part, uint8_t* slot, std::string& err) {
        const ErgoExpertLayout& lay = layouts_[static_cast<size_t>(il)];
        if (lay.bytes[part] == 0) return true;
        const std::string pfx = "layers." + std::to_string(il) + ".feed_forward.";
        static const char* names[5] = {"up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"};

        if (!lay.is_mxfp4 && part != 4) {
            // BF16 experts are stored [E, in, out]; transpose to row-major [out, in].
            const auto* loc = find_tensor(pfx + names[part], err);
            if (!loc) return false;
            const int H = cfg_.hidden_size, I = cfg_.moe_intermediate_size;
            std::vector<uint16_t> raw(static_cast<size_t>(lay.bytes[part] / sizeof(uint16_t))), tr;
            if (!read_tensor_slice(*loc, static_cast<uint64_t>(e) * lay.bytes[part], raw.data(), static_cast<size_t>(lay.bytes[part]), err)) return false;
            if (part == 0) transpose_bf16(raw.data(), H, I, tr);
            else           transpose_bf16(raw.data(), I, H, tr);
            std::memcpy(slot + lay.region_off[part], tr.data(), static_cast<size_t>(lay.bytes[part]));
            return true;
        }

        const auto* loc = find_tensor(pfx + names[part], err);
        if (!loc) return false;
        const uint64_t rel = static_cast<uint64_t>(e) * lay.bytes[part];
        if (rel + lay.bytes[part] > (loc->tensor->end - loc->tensor->begin)) {
            err = "Expert slice out of bounds: " + pfx + names[part];
            return false;
        }
        uint8_t* dst = slot + lay.region_off[part] + lay.lead[part];
#if !defined(_WIN32)
        Shard& s = shards_[loc->shard_idx];
        const uint64_t abs_off = s.st.data_start + loc->tensor->begin + rel;
        if (s.fd_direct >= 0 && (abs_off % 4096ULL) == lay.lead[part] && (lay.lead[part] != 0 || (abs_off % 4096ULL) == 0)) {
            // Direct read of the whole pages that cover the slice, straight into the slot region.
            const uint64_t a_off = abs_off - lay.lead[part];
            const uint64_t want  = lay.lead[part] + lay.bytes[part];
            const uint64_t a_len = align_up_u64(want, 4096ULL);
            uint8_t* a_dst = slot + lay.region_off[part];
            uint64_t got = 0;
            while (got < want) {
                const ssize_t r = ::pread(s.fd_direct, a_dst + got, static_cast<size_t>(a_len - got), static_cast<off_t>(a_off + got));
                if (r <= 0) break;
                got += static_cast<uint64_t>(r);
                if ((got % 4096ULL) != 0) break;  // end of file inside the last page
            }
            if (got >= want) { direct_reads_.fetch_add(1, std::memory_order_relaxed); return true; }
            // fall through to a buffered read
        }
#endif
        buffered_reads_.fetch_add(1, std::memory_order_relaxed);
        return read_tensor_slice(*loc, rel, dst, static_cast<size_t>(lay.bytes[part]), err);
    }

    uint64_t expert_direct_reads() const noexcept { return direct_reads_.load(); }
    uint64_t expert_buffered_reads() const noexcept { return buffered_reads_.load(); }

private:
    struct Shard {
        std::string path;
        strata::image::StFile st;
        std::FILE* fp = nullptr;
        int fd = -1;
        int fd_direct = -1;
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

#if !defined(_WIN32)
    static bool pread_exact(int fd, void* dst, size_t bytes, uint64_t off) noexcept {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::pread(fd, p + done, bytes - done, static_cast<off_t>(off + done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }
#endif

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
        Shard& s = shards_[loc.shard_idx];
#if !defined(_WIN32)
        if (s.fd >= 0) {
            // pread needs no lock, so slices are read from many threads at once.
            if (!pread_exact(s.fd, dst, bytes, s.st.data_start + loc.tensor->begin + rel_off)) {
                err = "Short read in shard: " + s.path;
                return false;
            }
            return true;
        }
#endif
        std::lock_guard<std::mutex> lk(io_mu_);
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

    // Cache-blocked transpose: [rows, cols] -> [cols, rows].
    static void transpose_bf16(const uint16_t* src, int rows, int cols, std::vector<uint16_t>& dst) {
        dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        constexpr int B = 64;
        uint16_t* d = dst.data();
        for (int r0 = 0; r0 < rows; r0 += B) {
            const int r1 = std::min(rows, r0 + B);
            for (int c0 = 0; c0 < cols; c0 += B) {
                const int c1 = std::min(cols, c0 + B);
                for (int r = r0; r < r1; ++r) {
                    const uint16_t* srow = src + static_cast<size_t>(r) * cols;
                    for (int c = c0; c < c1; ++c) {
                        d[static_cast<size_t>(c) * rows + r] = srow[c];
                    }
                }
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
    bool use_direct_io_  = true;
    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> buffered_reads_{0};
    std::vector<ErgoExpertLayout> layouts_;
};

}  // namespace strata::ergo
