#pragma once
// engine/src/glimmer/glimmer_model.hpp - GGUF model & metadata loader for Muse-Glimmer 1.5 (+ DFlash-2)

#include "glimmer_config.hpp"
#include "glimmer_plan.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

struct GpuMatrix {
    void* d_ptr = nullptr;
    int ggml_type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t bytes = 0;
    int device = 0;
};

struct GpuVec {
    float* d_ptr = nullptr;
    int len = 0;
    int device = 0;
};

struct GlimmerLayerWeights {
    int device = 0;
    GpuVec attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    GpuVec q_norm, k_norm;
    GpuMatrix wq, wk, wv, wgate, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
};

struct DFlashLayerWeights {
    GpuVec attn_norm, ffn_norm, q_norm, k_norm;
    GpuMatrix wq, wk, wv, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
    GpuVec attn_conv_base, ffn_conv_base;   // F32 [n_embd * 4]
    GpuMatrix attn_conv_proj, ffn_conv_proj; // [n_embd, 1664]
};

struct HostEmbedding {
    std::vector<uint8_t> data;
    int ggml_type = 0;
    int n_embd = 0;
    int vocab_size = 0;
    size_t row_bytes = 0;
};

inline void cuda_check(cudaError_t err, const char* what, int line) {
    if (err != cudaSuccess) {
        throw CudaError(std::string(what) + " (line " + std::to_string(line) + "): " +
                        cudaGetErrorString(err));
    }
}
#define GLIMMER_CUDA_CHECK(expr) ::strata::glimmer::cuda_check((expr), #expr, __LINE__)

inline size_t row_byte_size(uint32_t ggml_type, int64_t cols) {
    int elems = 0, bpb = 0;
    if (!strata::block_geometry(ggml_type, elems, bpb) || elems <= 0 || (cols % elems) != 0) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ggml_type) +
                                 " for cols=" + std::to_string(cols));
    }
    return static_cast<size_t>(cols / elems) * static_cast<size_t>(bpb);
}

inline void read_gguf_tensor_bytes(const strata::GgufModel& gm, const std::string& name,
                                   std::vector<uint8_t>& out, const strata::TensorInfo** out_ti = nullptr) {
    size_t shard_idx = 0;
    const strata::TensorInfo* ti = gm.find(name, &shard_idx);
    if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
    if (!gm.in_bounds(*ti, shard_idx)) {
        throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
    }
    const uint64_t bytes = strata::tensor_payload_bytes(*ti);
    out.resize(bytes);
    const auto& shard = gm.shard(shard_idx);
    std::ifstream f(shard.path(), std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open GGUF shard: " + shard.path());
    f.seekg(static_cast<std::streamoff>(shard.data_start() + ti->offset), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Failed to read GGUF tensor payload: " + name);
    }
    if (out_ti) *out_ti = ti;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = static_cast<float>(mant) * (1.0f / (1 << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

inline void convert_to_f32(uint32_t ggml_type, const uint8_t* src, float* dst, int64_t count) {
    if (ggml_type == 0) { // F32
        std::memcpy(dst, src, static_cast<size_t>(count) * 4);
        return;
    }
    if (ggml_type == 1) { // F16
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(h[i]);
        return;
    }
    if (ggml_type == 30) { // BF16
        const auto* b = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(b[i]) << 16;
            std::memcpy(&dst[i], &u, 4);
        }
        return;
    }
    auto qt = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::dequant_row(qt, src, dst, count)) {
        throw std::runtime_error("Cannot dequantize tensor type " + std::to_string(ggml_type));
    }
}

class GlimmerModelData {
public:
    GlimmerConfig cfg;
    DFlashConfig df_cfg;
    HostEmbedding tok_embd;
    std::vector<GlimmerLayerWeights> layers;
    GpuVec output_norm;
    GpuMatrix output_weight;
    GpuMatrix output_weight_draft; // alias of output_weight when draft_device == tail_dev

    // Optional DFlash-2 drafter weights (resident on draft_device)
    int draft_device = 0;
    GpuMatrix df_fc;
    GpuVec df_hidden_norm;
    GpuVec df_output_norm;
    GpuMatrix df_sel_hidden, df_sel_pred, df_sel_succ;
    std::vector<DFlashLayerWeights> df_layers;

    int num_gpus = 1;
    int split_layer = 52; // layers [0..split_layer) on GPU 0, [split_layer..n_layers) on GPU 1
    size_t vram_bytes[2] = {0, 0};
    size_t draft_weight_bytes = 0;
    size_t host_mapped_bytes = 0;
    bool sel_pred_host = false;
    bool sel_succ_host = false;
    bool sel_on_host = false;

    ~GlimmerModelData() { free_all(); }

    void free_all() {
        for (void* p : allocs_dev0_) { cudaSetDevice(0); cudaFree(p); }
        for (void* p : allocs_dev1_) { cudaSetDevice(1); cudaFree(p); }
        for (void* p : host_allocs_) { cudaFreeHost(p); }
        allocs_dev0_.clear();
        allocs_dev1_.clear();
        host_allocs_.clear();
    }

    static bool selector_host_pref(int dev) {
        const char* env = std::getenv("GLIMMER_SELECTOR_HOST");
        if (env && *env) {
            if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
                return true;
            }
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
                return false;
            }
        }
        // auto: map selectors to pinned host memory when GPU VRAM is tight (<= 17 GiB total or <= 4 GiB free).
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t kTightTotal = 17ull * 1024ull * 1024ull * 1024ull;
            constexpr size_t kTightFree  = 4ull * 1024ull * 1024ull * 1024ull;
            return (total_b <= kTightTotal) || (free_b <= kTightFree);
        }
        return false;
    }

    void* host_alloc_mapped_upload(int dev, const void* host_ptr, size_t bytes, bool& used_host) {
        used_host = false;
        int can_map = 0;
        if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess || !can_map) {
            return gpu_alloc_upload(dev, host_ptr, bytes);
        }
        host_allocs_.reserve(host_allocs_.size() + 1);
        void* h_ptr = nullptr;
        if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || !h_ptr) {
            cudaGetLastError();
            return gpu_alloc_upload(dev, host_ptr, bytes);
        }
        std::memcpy(h_ptr, host_ptr, bytes);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        void* d_ptr = nullptr;
        if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) != cudaSuccess || !d_ptr) {
            cudaGetLastError();
            cudaFreeHost(h_ptr);
            return gpu_alloc_upload(dev, host_ptr, bytes);
        }
        host_allocs_.push_back(h_ptr);
        host_mapped_bytes += bytes;
        used_host = true;
        return d_ptr;
    }

    void* gpu_alloc_upload(int dev, const void* host_ptr, size_t bytes) {
        auto& vec = (dev == 0) ? allocs_dev0_ : allocs_dev1_;
        vec.reserve(vec.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        void* d = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d, bytes));
        vec.push_back(d);
        vram_bytes[dev] += bytes;
        GLIMMER_CUDA_CHECK(cudaMemcpy(d, host_ptr, bytes, cudaMemcpyHostToDevice));
        return d;
    }

    GpuVec load_vec(const strata::GgufModel& gm, const std::string& name, int dev,
                    int64_t expected_elems) {
        if (expected_elems <= 0) {
            throw std::runtime_error("Invalid expected element count for " + name);
        }
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        int64_t count = 1;
        for (uint64_t d : ti->shape) {
            if (d == 0 || d > static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(count)) {
                throw std::runtime_error("Overflowing/zero vector shape for " + name);
            }
            count *= static_cast<int64_t>(d);
        }
        if (count != expected_elems) {
            throw std::runtime_error("Unexpected vector length for " + name + ": got " +
                                     std::to_string(count) + ", expected " +
                                     std::to_string(expected_elems));
        }
        if (count > static_cast<int64_t>(INT32_MAX)) {
            throw std::runtime_error("Vector too large for " + name);
        }
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(ti->type, raw.data(), f32.data(), count);
        GpuVec v;
        v.len = static_cast<int>(count);
        v.device = dev;
        v.d_ptr = static_cast<float*>(gpu_alloc_upload(dev, f32.data(), f32.size() * sizeof(float)));
        return v;
    }

    GpuMatrix load_mat(const strata::GgufModel& gm, const std::string& name, int dev,
                       int expected_in = 0, int expected_out = 0) {
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (ti->shape.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        for (size_t d = 2; d < ti->shape.size(); ++d) {
            if (ti->shape[d] != 1) {
                throw std::runtime_error("Expected 2D matrix (trailing dim != 1): " + name);
            }
        }
        if (ti->shape[0] == 0 || ti->shape[1] == 0 ||
            ti->shape[0] > static_cast<uint64_t>(INT32_MAX) ||
            ti->shape[1] > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("Matrix dimension out of range for " + name);
        }
        if ((expected_in > 0 && ti->shape[0] != static_cast<uint64_t>(expected_in)) ||
            (expected_out > 0 && ti->shape[1] != static_cast<uint64_t>(expected_out))) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(ti->shape[0]) + ", " +
                                     std::to_string(ti->shape[1]) + "]");
        }
        const int n_in = static_cast<int>(ti->shape[0]);
        const int n_out = static_cast<int>(ti->shape[1]);
        const int gt = static_cast<int>(ti->type);
        if (gt == 9) {
            throw std::runtime_error("Unsupported GGML tensor type 9 (Q8_1) for " + name +
                                     ": Q8_1 is the activation layout, not a weight type this engine reads");
        }
        const bool supported_type = (gt == 0 || gt == 1 || gt == 2 || gt == 3 || gt == 6 || gt == 7 ||
                                     gt == 8 || gt == 10 || gt == 11 || gt == 12 || gt == 13 ||
                                     gt == 14 || gt == 16 || gt == 17 || gt == 18 || gt == 19 || gt == 20 ||
                                     gt == 21 || gt == 22 || gt == 23 || gt == 29 || gt == 30 || gt == 39 ||
                                     gt == 42);
        if (!supported_type) {
            throw std::runtime_error("Unsupported GGML tensor type " + std::to_string(gt) + " for " + name);
        }
        GpuMatrix m;
        m.ggml_type = gt;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = raw.size();
        m.device = dev;
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), raw.size());
        return m;
    }

    GpuMatrix load_selector_bf16(const strata::GgufModel& gm, const std::string& name, int dev,
                                 int expected_in, int expected_out, bool prefer_host = false,
                                 bool* out_on_host = nullptr) {
        size_t shard_idx = 0;
        const strata::TensorInfo* ti = gm.find(name, &shard_idx);
        if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
        if (ti->shape.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        for (size_t d = 2; d < ti->shape.size(); ++d) {
            if (ti->shape[d] != 1) throw std::runtime_error("Expected 2D matrix (trailing dim != 1): " + name);
        }
        if (expected_in <= 0 || expected_out <= 0) {
            throw std::runtime_error("Invalid expected selector dimensions for " + name);
        }
        if (ti->shape[0] != static_cast<uint64_t>(expected_in) ||
            ti->shape[1] != static_cast<uint64_t>(expected_out)) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(ti->shape[0]) + ", " +
                                     std::to_string(ti->shape[1]) + "]");
        }
        const int n_in = expected_in;
        const int n_out = expected_out;
        const uint32_t gt = ti->type;
        const size_t row_bytes = row_byte_size(gt, n_in);
        if (!gm.in_bounds(*ti, shard_idx)) {
            throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
        }
        const size_t expected_raw_bytes = row_bytes * static_cast<size_t>(n_out);
        const size_t min_sel_bytes = static_cast<size_t>(expected_in) *
                                     static_cast<size_t>(expected_out) * sizeof(uint16_t);
        if (strata::tensor_payload_bytes(*ti) != expected_raw_bytes) {
            throw std::runtime_error("Malformed payload size for " + name);
        }

        std::vector<uint8_t> raw;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (raw.size() != expected_raw_bytes) {
            throw std::runtime_error("Truncated payload for " + name);
        }

        GpuMatrix m;
        m.ggml_type = 30;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = min_sel_bytes;
        m.device = dev;

        auto upload_sel = [&](const void* src) -> void* {
            if (prefer_host) {
                bool used_host = false;
                void* ptr = host_alloc_mapped_upload(dev, src, min_sel_bytes, used_host);
                if (out_on_host) *out_on_host = used_host;
                return ptr;
            }
            if (out_on_host) *out_on_host = false;
            return gpu_alloc_upload(dev, src, min_sel_bytes);
        };

        if (gt == 30) {
            if (raw.size() < min_sel_bytes) {
                throw std::runtime_error("Truncated BF16 selector table: " + name);
            }
            m.d_ptr = upload_sel(raw.data());
            return m;
        }

        std::vector<uint16_t> bf16(static_cast<size_t>(n_in) * static_cast<size_t>(n_out));
        std::vector<float> row_f32(static_cast<size_t>(n_in));
        try {
            for (int r = 0; r < n_out; ++r) {
                convert_to_f32(gt, raw.data() + static_cast<size_t>(r) * row_bytes, row_f32.data(), n_in);
                uint16_t* dst = bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in);
                for (int c = 0; c < n_in; ++c) dst[c] = f32_to_bf16_rne(row_f32[c]);
            }
        } catch (const std::exception& e) {
            throw std::runtime_error("Unsupported or malformed tensor type " + std::to_string(gt) +
                                     " for " + name + ": " + e.what());
        }
        m.d_ptr = upload_sel(bf16.data());
        std::fprintf(stderr, "[glimmer] converted %s from quant_type=%u to BF16 (%dx%d)%s\n",
                     name.c_str(), gt, n_in, n_out,
                     (out_on_host && *out_on_host) ? " [host-mapped]" : "");
        return m;
    }

    void load(const std::string& target_gguf, const std::string& draft_gguf, int gpus, int split_override = 0) {
        if (gpus != 1 && gpus != 2) throw std::runtime_error("Supported --gpus: 1 or 2");
        num_gpus = gpus;

        auto gm = strata::GgufModel::open(target_gguf);
        const auto& meta = gm.meta();
        const auto* arch = meta.get("general.architecture");
        const std::string arch_key = arch ? arch->s : "";
        if (arch_key != kMuseGlimmerDescriptor.arch_key &&
            arch_key != kMuseGlimmerDescriptor.arch_alias) {
            throw std::runtime_error("Expected GGUF general.architecture='muse-glimmer' or 'muse_glimmer'");
        }
        const std::string key_prefix = arch_key + ".";

        auto read_meta_int = [&](const strata::MetaValue& mv, const std::string& key,
                                 int64_t lo, int64_t hi) -> int64_t {
            if (!strata::meta_is_int_type(mv.type)) {
                throw std::runtime_error("GGUF metadata key '" + key + "' must be an integer");
            }
            int64_t val = 0;
            if (mv.type == strata::MetaType::U64) {
                if (mv.u > static_cast<uint64_t>(INT64_MAX)) {
                    throw std::runtime_error("GGUF metadata key '" + key + "' overflows int64");
                }
                val = static_cast<int64_t>(mv.u);
            } else {
                val = static_cast<int64_t>(mv.u);
            }
            if (val < lo || val > hi) {
                throw std::runtime_error("GGUF metadata key '" + key + "' out of range: " +
                                         std::to_string(val));
            }
            return val;
        };
        auto get_int = [&](const std::string& key, int def, int64_t lo, int64_t hi) -> int {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY) {
                    if (v->items.empty()) {
                        throw std::runtime_error("GGUF metadata array key '" + key + "' is empty");
                    }
                    return static_cast<int>(read_meta_int(v->items[0], key, lo, hi));
                }
                return static_cast<int>(read_meta_int(*v, key, lo, hi));
            }
            return def;
        };
        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                const strata::MetaValue* scalar = v;
                if (v->type == strata::MetaType::ARRAY) {
                    if (v->items.empty()) {
                        throw std::runtime_error("GGUF metadata array key '" + key + "' is empty");
                    }
                    scalar = &v->items[0];
                }
                if (!scalar->is_num() || scalar->type == strata::MetaType::BOOL) {
                    throw std::runtime_error("GGUF metadata key '" + key + "' must be numeric (not BOOL)");
                }
                const double dv = scalar->num();
                if (!std::isfinite(dv) || !std::isfinite(static_cast<float>(dv))) {
                    throw std::runtime_error("GGUF metadata key '" + key + "' must be finite float32");
                }
                return dv;
            }
            return def;
        };

        cfg.n_layers       = get_int(key_prefix + "block_count", 52, 1, 1024);
        cfg.n_embd         = get_int(key_prefix + "embedding_length", 6656, 32, 1 << 20);
        cfg.n_ff           = get_int(key_prefix + "feed_forward_length", 19968, 32, 1 << 22);
        cfg.n_head         = get_int(key_prefix + "attention.head_count", 32, 1, 1024);
        cfg.n_kv           = get_int(key_prefix + "attention.head_count_kv", 2, 1, 1024);
        cfg.head_dim       = get_int(key_prefix + "attention.key_length", 128, 1, 1024);
        if (meta.get(key_prefix + "attention.value_length")) {
            const int vlen = get_int(key_prefix + "attention.value_length", cfg.head_dim, 1, 1024);
            if (vlen != cfg.head_dim) {
                throw std::runtime_error("GGUF " + key_prefix + "attention.value_length (" +
                                         std::to_string(vlen) + ") must equal key_length (" +
                                         std::to_string(cfg.head_dim) + ")");
            }
        }
        cfg.sliding_window = get_int(key_prefix + "attention.sliding_window", 2048, INT32_MIN, INT32_MAX);
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window (got " +
                                     std::to_string(cfg.sliding_window) + ")");
        }
        cfg.rms_eps        = static_cast<float>(get_num(key_prefix + "attention.layer_norm_rms_epsilon", 1e-5));
        if (!std::isfinite(cfg.rms_eps) || cfg.rms_eps <= 0.0f) {
            throw std::runtime_error("GGUF " + key_prefix + "attention.layer_norm_rms_epsilon must be finite and > 0");
        }
        cfg.rope_base      = static_cast<float>(get_num(key_prefix + "rope.freq_base", 500000.0));
        cfg.logit_softcap  = static_cast<float>(get_num(key_prefix + "final_logit_softcapping", 20.0));
        cfg.logit_scale    = static_cast<float>(get_num(key_prefix + "logit_scale", 1.0));
        if (!std::isfinite(cfg.rope_base) || !std::isfinite(cfg.logit_softcap) || !std::isfinite(cfg.logit_scale)) {
            throw std::runtime_error("GGUF rope_base, logit_softcap, and logit_scale must be finite");
        }
        cfg.bos_id         = get_int("tokenizer.ggml.bos_token_id", 200000, 0, INT32_MAX);
        cfg.eos_id         = get_int("tokenizer.ggml.eos_token_id", 200001, 0, INT32_MAX);
        cfg.eot_id         = get_int("tokenizer.ggml.eot_token_id", 200008, 0, INT32_MAX);

        const int64_t q_dim64 = static_cast<int64_t>(cfg.n_head) * cfg.head_dim;
        const int64_t kv_dim64 = static_cast<int64_t>(cfg.n_kv) * cfg.head_dim;
        if (q_dim64 <= 0 || q_dim64 > INT32_MAX || kv_dim64 <= 0 || kv_dim64 > INT32_MAX) {
            throw std::runtime_error("GGUF target attention dimensions overflow int32");
        }
        if (num_gpus == 2 && cfg.n_layers < 2) {
            throw std::runtime_error("--gpus 2 requires target n_layers >= 2 (got " +
                                     std::to_string(cfg.n_layers) + ")");
        }

        cfg.sw_pattern.assign(static_cast<size_t>(cfg.n_layers), 1);
        if (const auto* pat = meta.get(key_prefix + "attention.sliding_window_pattern")) {
            const bool elem_ok = (pat->elem == strata::MetaType::BOOL || strata::meta_is_int_type(pat->elem));
            if (pat->type != strata::MetaType::ARRAY || !elem_ok ||
                pat->count != static_cast<uint64_t>(cfg.n_layers) ||
                static_cast<int>(pat->items.size()) != cfg.n_layers) {
                throw std::runtime_error("Malformed " + key_prefix + "attention.sliding_window_pattern");
            }
            for (int i = 0; i < cfg.n_layers; ++i) {
                const uint64_t raw_v = pat->items[i].u;
                if (raw_v != 0 && raw_v != 1) {
                    throw std::runtime_error(key_prefix + "attention.sliding_window_pattern entry " +
                                             std::to_string(i) + " must be 0 or 1");
                }
                cfg.sw_pattern[i] = static_cast<uint8_t>(raw_v);
            }
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        // Load token_embd into host RAM (saves ~740 MiB VRAM on 16 GiB GPUs)
        {
            const strata::TensorInfo* ti = nullptr;
            read_gguf_tensor_bytes(gm, "token_embd.weight", tok_embd.data, &ti);
            if (ti->shape.size() < 2) {
                throw std::runtime_error("Expected 2D matrix: token_embd.weight");
            }
            for (size_t d = 2; d < ti->shape.size(); ++d) {
                if (ti->shape[d] != 1) {
                    throw std::runtime_error("Expected 2D matrix: token_embd.weight");
                }
            }
            if (ti->shape[0] != static_cast<uint64_t>(cfg.n_embd) ||
                ti->shape[1] == 0 || ti->shape[1] > static_cast<uint64_t>(INT32_MAX)) {
                throw std::runtime_error("Unexpected shape for token_embd.weight: [" +
                                         std::to_string(ti->shape[0]) + ", " +
                                         std::to_string(ti->shape[1]) +
                                         "] expected n_embd=" + std::to_string(cfg.n_embd));
            }
            tok_embd.ggml_type = static_cast<int>(ti->type);
            tok_embd.n_embd = static_cast<int>(ti->shape[0]);
            tok_embd.vocab_size = static_cast<int>(ti->shape[1]);
            tok_embd.row_bytes = row_byte_size(ti->type, tok_embd.n_embd);
            if (tok_embd.row_bytes == 0 ||
                tok_embd.data.size() % tok_embd.row_bytes != 0 ||
                tok_embd.data.size() / tok_embd.row_bytes != static_cast<size_t>(tok_embd.vocab_size)) {
                throw std::runtime_error("Unexpected token_embd.weight payload size");
            }
            // Validate embedding quant type is supported by convert_to_f32 up front.
            std::vector<float> probe_row(static_cast<size_t>(tok_embd.n_embd));
            convert_to_f32(static_cast<uint32_t>(tok_embd.ggml_type), tok_embd.data.data(),
                           probe_row.data(), tok_embd.n_embd);
            cfg.vocab_size = tok_embd.vocab_size;
        }

        if (num_gpus == 1) {
            split_layer = cfg.n_layers;
        } else if (split_override > 0 && split_override < cfg.n_layers) {
            split_layer = split_override;
        } else {
            const char* env_sl = std::getenv("GLIMMER_SPLIT_LAYER");
            const int env_s = env_sl ? std::atoi(env_sl) : 0;
            if (env_s > 0 && env_s < cfg.n_layers) {
                split_layer = env_s;
                std::fprintf(stderr, "[glimmer] env GLIMMER_SPLIT_LAYER=%d/%d\n", split_layer, cfg.n_layers);
            } else {
                // Auto asymmetric split weighted by SM count x memory bus width (puts more layers on faster GPU, e.g. RTX 5080 vs 4060 Ti).
                double bw0 = 1.0, bw1 = 1.0;
                cudaDeviceProp p0{}, p1{};
                if (cudaGetDeviceProperties(&p0, 0) == cudaSuccess &&
                    cudaGetDeviceProperties(&p1, 1) == cudaSuccess) {
                    bw0 = std::max(1.0, static_cast<double>(p0.multiProcessorCount) * p0.memoryBusWidth);
                    bw1 = std::max(1.0, static_cast<double>(p1.multiProcessorCount) * p1.memoryBusWidth);
                }
                const int auto_s = static_cast<int>(std::llround(cfg.n_layers * (bw0 / (bw0 + bw1))));
                int target_s = std::max(1, std::min(cfg.n_layers - 1, auto_s));
                // Optional VRAM-aware bump: GLIMMER_SPLIT_TARGET_FREE_MIB=2560 (default 0 keeps BW split)
                if (const char* env_res = std::getenv("GLIMMER_SPLIT_TARGET_FREE_MIB")) {
                    const int res_mib = std::atoi(env_res);
                    if (res_mib > 0) {
                        const size_t reserve = static_cast<size_t>(res_mib) * 1024ull * 1024ull;
                        size_t free0 = 0, total0 = 0;
                        if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free0, &total0) == cudaSuccess) {
                            constexpr size_t kLayerBytesEst = 365ull * 1024ull * 1024ull;
                            constexpr size_t kDraftAndLmEst = 2048ull * 1024ull * 1024ull;
                            const size_t budget = (free0 > reserve + kDraftAndLmEst) ? (free0 - reserve - kDraftAndLmEst) : 0;
                            const int fit_s = static_cast<int>(budget / kLayerBytesEst);
                            if (fit_s > target_s) target_s = std::min(cfg.n_layers - 1, fit_s);
                        }
                    }
                }
                split_layer = target_s;
                std::fprintf(stderr, "[glimmer] auto asymmetric split_layer=%d/%d (bw0=%.0f bw1=%.0f)\n",
                             split_layer, cfg.n_layers, bw0, bw1);
            }
        }
        if (num_gpus == 2 && (split_layer <= 0 || split_layer >= cfg.n_layers)) {
            throw std::runtime_error("Invalid dual-GPU split_layer=" + std::to_string(split_layer) +
                                     " for n_layers=" + std::to_string(cfg.n_layers));
        }
        const int tail_dev = (num_gpus == 1) ? 0 : 1;

        layers.resize(cfg.n_layers);
        const int q_dim = static_cast<int>(q_dim64);
        const int kv_dim = static_cast<int>(kv_dim64);
        for (int l = 0; l < cfg.n_layers; ++l) {
            int dev = (l < split_layer) ? 0 : 1;
            auto& lw = layers[l];
            lw.device = dev;
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = load_vec(gm, p + "attn_norm.weight", dev, cfg.n_embd);
            lw.post_attn_norm = load_vec(gm, p + "post_attention_norm.weight", dev, cfg.n_embd);
            lw.ffn_norm       = load_vec(gm, p + "ffn_norm.weight", dev, cfg.n_embd);
            lw.post_ffw_norm  = load_vec(gm, p + "post_ffw_norm.weight", dev, cfg.n_embd);
            lw.q_norm         = load_vec(gm, p + "attn_q_norm.weight", dev, cfg.head_dim);
            lw.k_norm         = load_vec(gm, p + "attn_k_norm.weight", dev, cfg.head_dim);
            lw.wq             = load_mat(gm, p + "attn_q.weight", dev, cfg.n_embd, q_dim);
            lw.wk             = load_mat(gm, p + "attn_k.weight", dev, cfg.n_embd, kv_dim);
            lw.wv             = load_mat(gm, p + "attn_v.weight", dev, cfg.n_embd, kv_dim);
            lw.wgate          = load_mat(gm, p + "attn_gate.weight", dev, cfg.n_embd, q_dim);
            lw.wo             = load_mat(gm, p + "attn_output.weight", dev, q_dim, cfg.n_embd);
            lw.wffn_gate      = load_mat(gm, p + "ffn_gate.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_up        = load_mat(gm, p + "ffn_up.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_down      = load_mat(gm, p + "ffn_down.weight", dev, cfg.n_ff, cfg.n_embd);
        }

        output_norm = load_vec(gm, "output_norm.weight", tail_dev, cfg.n_embd);
        output_weight = load_mat(gm, gm.find("output.weight") ? "output.weight" : "token_embd.weight",
                                 tail_dev, cfg.n_embd, cfg.vocab_size);

        if (!draft_gguf.empty()) {
            const int chosen_draft_dev = pick_draft_device(draft_gguf, gm, tail_dev);
            if (chosen_draft_dev != tail_dev) {
                output_weight_draft = load_mat(
                    gm, gm.find("output.weight") ? "output.weight" : "token_embd.weight",
                    chosen_draft_dev, cfg.n_embd, cfg.vocab_size);
            } else {
                output_weight_draft = output_weight;
            }
            load_draft(draft_gguf, chosen_draft_dev);
            if (chosen_draft_dev != tail_dev) {
                draft_weight_bytes += output_weight_draft.bytes;
            }
        }
    }

    int pick_draft_device(const std::string& draft_gguf, const strata::GgufModel& gm, int tail_dev) const {
        if (num_gpus < 2 || tail_dev == 0) return tail_dev;
        const char* env = std::getenv("GLIMMER_DRAFT_DEVICE");
        if (env && std::strcmp(env, "tail") == 0) return tail_dev;
        if (env && std::strcmp(env, "0") == 0) return 0;
        // auto: prefer GPU 0 only when strictly faster than tail GPU and VRAM fits with 512 MiB headroom.
        int sm0 = 0, sm1 = 0, clk0 = 0, clk1 = 0;
        cudaDeviceGetAttribute(&sm0, cudaDevAttrMultiProcessorCount, 0);
        cudaDeviceGetAttribute(&sm1, cudaDevAttrMultiProcessorCount, tail_dev);
        cudaDeviceGetAttribute(&clk0, cudaDevAttrClockRate, 0);
        cudaDeviceGetAttribute(&clk1, cudaDevAttrClockRate, tail_dev);
        if (static_cast<double>(sm0) * clk0 <= static_cast<double>(sm1) * clk1) return tail_dev;
        auto dm = strata::GgufModel::open(draft_gguf);
        size_t draft_bytes = 0;
        for (size_t s = 0; s < dm.size(); ++s) {
            for (const auto& t : dm.shard(s).tensors()) draft_bytes += strata::tensor_payload_bytes(t);
        }
        const char* out_name = gm.find("output.weight") ? "output.weight" : "token_embd.weight";
        const auto* out_ti = gm.find(out_name);
        const size_t lm_bytes = out_ti ? strata::tensor_payload_bytes(*out_ti) : 0;
        constexpr size_t kWsBytes = 128ull * 1024ull * 1024ull;
        constexpr size_t kSafety  = 512ull * 1024ull * 1024ull;
        size_t free0 = 0, total0 = 0;
        if (cudaSetDevice(0) != cudaSuccess || cudaMemGetInfo(&free0, &total0) != cudaSuccess) {
            return tail_dev;
        }
        return (free0 >= draft_bytes + lm_bytes + kWsBytes + kSafety) ? 0 : tail_dev;
    }

    void load_draft(const std::string& path, int dev) {
        auto dm = strata::GgufModel::open(path);
        const auto& meta = dm.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "dflash") {
            throw std::runtime_error("Expected draft GGUF general.architecture='dflash'");
        }
        auto read_meta_int = [&](const strata::MetaValue& mv, const std::string& key,
                                 int64_t lo, int64_t hi) -> int64_t {
            if (!strata::meta_is_int_type(mv.type)) {
                throw std::runtime_error("Draft GGUF metadata key '" + key + "' must be an integer");
            }
            int64_t val = 0;
            if (mv.type == strata::MetaType::U64) {
                if (mv.u > static_cast<uint64_t>(INT64_MAX)) {
                    throw std::runtime_error("Draft GGUF metadata key '" + key + "' overflows int64");
                }
                val = static_cast<int64_t>(mv.u);
            } else {
                val = static_cast<int64_t>(mv.u);
            }
            if (val < lo || val > hi) {
                throw std::runtime_error("Draft GGUF metadata key '" + key + "' out of range: " +
                                         std::to_string(val));
            }
            return val;
        };
        auto get_int = [&](const std::string& key, int def, int64_t lo, int64_t hi) -> int {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY) {
                    if (v->items.empty()) {
                        throw std::runtime_error("Draft GGUF metadata array key '" + key + "' is empty");
                    }
                    return static_cast<int>(read_meta_int(v->items[0], key, lo, hi));
                }
                return static_cast<int>(read_meta_int(*v, key, lo, hi));
            }
            return def;
        };
        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
                if (v->is_num()) return v->num();
            }
            return def;
        };

        df_cfg.enabled        = true;
        df_cfg.n_layers       = get_int("dflash.block_count", 5, 1, 256);
        df_cfg.n_embd         = get_int("dflash.embedding_length", cfg.n_embd, 32, 1 << 20);
        df_cfg.n_ff           = get_int("dflash.feed_forward_length", cfg.n_ff, 32, 1 << 22);
        df_cfg.n_head         = get_int("dflash.attention.head_count", 32, 1, 1024);
        df_cfg.n_kv           = get_int("dflash.attention.head_count_kv", 8, 1, 1024);
        df_cfg.head_dim       = get_int("dflash.attention.key_length", 128, 1, 1024);
        df_cfg.sliding_window = get_int("dflash.attention.sliding_window", 2048, 0, INT32_MAX);
        df_cfg.block_size     = get_int("dflash.block_size", 16, 2, 16);
        df_cfg.conv_kernel    = get_int("dflash.conv_kernel_size", 2, 1, 32);
        df_cfg.conv_groups    = get_int("dflash.conv_group_size", 16, 1, 1024);
        df_cfg.selector_rank  = get_int("dflash.selector_rank", 256, 1, 16384);
        df_cfg.selector_topk  = get_int("dflash.selector_top_k", 16, 1, 64);
        df_cfg.mask_id        = get_int("tokenizer.ggml.mask_token_id", 201818, 0, INT32_MAX);
        df_cfg.rms_eps        = static_cast<float>(get_num("dflash.attention.layer_norm_rms_epsilon", 1e-5));
        df_cfg.rope_base      = static_cast<float>(get_num("dflash.rope.freq_base", 500000.0));
        df_cfg.logit_scale    = static_cast<float>(get_num("dflash.logit_scale", 1.0));
        df_cfg.logit_softcap  = static_cast<float>(get_num("dflash.final_logit_softcapping", 0.0));

        const int64_t dq_dim64 = static_cast<int64_t>(df_cfg.n_head) * df_cfg.head_dim;
        const int64_t dkv_dim64 = static_cast<int64_t>(df_cfg.n_kv) * df_cfg.head_dim;
        if (dq_dim64 <= 0 || dq_dim64 > INT32_MAX || dkv_dim64 <= 0 || dkv_dim64 > INT32_MAX) {
            throw std::runtime_error("Draft GGUF attention dimensions overflow int32");
        }

        df_cfg.target_layers.clear();
        if (const auto* tl = meta.get("dflash.target_layers")) {
            if (tl->type != strata::MetaType::ARRAY || !strata::meta_is_int_type(tl->elem) ||
                tl->items.empty() || tl->items.size() != tl->count) {
                throw std::runtime_error("Malformed dflash.target_layers array");
            }
            for (const auto& item : tl->items) {
                df_cfg.target_layers.push_back(
                    static_cast<int>(read_meta_int(item, "dflash.target_layers", 1, cfg.n_layers)));
            }
        }
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        const int64_t n_taps64 = static_cast<int64_t>(df_cfg.target_layers.size());
        const int64_t fc_in64 = n_taps64 * df_cfg.n_embd;
        if (fc_in64 <= 0 || fc_in64 > INT32_MAX) {
            throw std::runtime_error("Draft GGUF fc.weight input dimension overflow");
        }

        draft_device = dev;
        const size_t draft_vram_start = vram_bytes[dev];
        const bool sel_prefer_host = selector_host_pref(dev);
        bool pred_host = false, succ_host = false;
        df_fc          = load_mat(dm, "fc.weight", dev, static_cast<int>(fc_in64), df_cfg.n_embd);
        df_hidden_norm = load_vec(dm, "enc.output_norm.weight", dev, df_cfg.n_embd);
        df_output_norm = load_vec(dm, "output_norm.weight", dev, df_cfg.n_embd);
        df_sel_hidden  = load_mat(dm, "selector_hidden.weight", dev, df_cfg.n_embd, df_cfg.selector_rank);
        df_sel_pred    = load_selector_bf16(dm, "selector_predecessor.weight", dev, df_cfg.selector_rank, cfg.vocab_size,
                                            sel_prefer_host, &pred_host);
        df_sel_succ    = load_selector_bf16(dm, "selector_successor.weight", dev, df_cfg.selector_rank, cfg.vocab_size,
                                            sel_prefer_host, &succ_host);
        sel_pred_host = pred_host;
        sel_succ_host = succ_host;
        sel_on_host = pred_host && succ_host;
        if (pred_host || succ_host) {
            const size_t saved = (pred_host ? df_sel_pred.bytes : 0u) + (succ_host ? df_sel_succ.bytes : 0u);
            std::fprintf(stderr, "[glimmer] selector tables host-mapped (saved %.2f MiB VRAM)\n",
                         static_cast<double>(saved) / (1024.0 * 1024.0));
        }

        const int dq_dim = static_cast<int>(dq_dim64);
        const int dkv_dim = static_cast<int>(dkv_dim64);
        const int64_t conv_base_len = static_cast<int64_t>(4) * df_cfg.n_embd;
        df_layers.resize(df_cfg.n_layers);
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_vec(dm, p + "attn_norm.weight", dev, df_cfg.n_embd);
            dl.ffn_norm       = load_vec(dm, p + "ffn_norm.weight", dev, df_cfg.n_embd);
            dl.q_norm         = load_vec(dm, p + "attn_q_norm.weight", dev, df_cfg.head_dim);
            dl.k_norm         = load_vec(dm, p + "attn_k_norm.weight", dev, df_cfg.head_dim);
            dl.wq             = load_mat(dm, p + "attn_q.weight", dev, df_cfg.n_embd, dq_dim);
            dl.wk             = load_mat(dm, p + "attn_k.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wv             = load_mat(dm, p + "attn_v.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wo             = load_mat(dm, p + "attn_output.weight", dev, dq_dim, df_cfg.n_embd);
            dl.wffn_gate      = load_mat(dm, p + "ffn_gate.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_up        = load_mat(dm, p + "ffn_up.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_down      = load_mat(dm, p + "ffn_down.weight", dev, df_cfg.n_ff, df_cfg.n_embd);
            dl.attn_conv_base = load_vec(dm, p + "attn_conv_base", dev, conv_base_len);
            dl.attn_conv_proj = load_mat(dm, p + "attn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
            dl.ffn_conv_base  = load_vec(dm, p + "ffn_conv_base", dev, conv_base_len);
            dl.ffn_conv_proj  = load_mat(dm, p + "ffn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
        }
        draft_weight_bytes = vram_bytes[dev] - draft_vram_start;
    }

    void dequant_embeddings_to_f32(const int32_t* ids, int count, float* dst_host, bool rms_norm = true) const {
        for (int t = 0; t < count; ++t) {
            int id = ids[t];
            if (id < 0 || id >= tok_embd.vocab_size) id = 0;
            const uint8_t* row = tok_embd.data.data() + static_cast<size_t>(id) * tok_embd.row_bytes;
            float* out = dst_host + static_cast<size_t>(t) * tok_embd.n_embd;
            convert_to_f32(static_cast<uint32_t>(tok_embd.ggml_type), row, out, tok_embd.n_embd);
            if (rms_norm) {
                double sum = 0.0;
                for (int i = 0; i < tok_embd.n_embd; ++i) sum += static_cast<double>(out[i]) * out[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum / tok_embd.n_embd) + cfg.rms_eps);
                for (int i = 0; i < tok_embd.n_embd; ++i) out[i] *= inv;
            }
        }
    }

private:
    std::vector<void*> allocs_dev0_;
    std::vector<void*> allocs_dev1_;
    std::vector<void*> host_allocs_;
};

} // namespace strata::glimmer
