#pragma once
// engine/src/glimmer/glimmer_model.hpp - GGUF model & metadata loader for Muse-Glimmer 1.5 (+ DFlash-2)

#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
#include "hip/glimmer_hip_compat.hpp"
#elif defined(STRATA_GLIMMER_METAL) || defined(STRATA_GLIMMER_SYCL)
#include <cuda_runtime.h>
#else
#include "glimmer_tiles70.hpp"
#include "glimmer_v70.hpp"
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

struct GlimmerConfig {
    int n_layers = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float rope_base = 500000.0f;
    float logit_softcap = 20.0f;
    float logit_scale = 1.0f;
    int bos_id = 200000;
    int eos_id = 200001;
    int eot_id = 200008;
    std::vector<uint8_t> sw_pattern; // 1 = sliding_attention (RoPE), 0 = full_attention (NoPE)
};

struct DFlashConfig {
    bool enabled = false;
    int n_layers = 5;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 16;
    int conv_kernel = 2;
    int conv_groups = 16;
    int selector_rank = 256;
    int selector_topk = 16;
    int mask_id = 201818;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> target_layers; // 1-based layer indices in GGUF (e.g. {2,14,26,38,50})
};

struct GpuMatrix {
    void* d_ptr = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t bytes = 0;
    int device = 0;
    bool owns_mem = true;      // false for non-owning offset views (e.g. stacked wk/wv)
    float nvfp4_scale = 1.0f;  // optional per-tensor FP32 scale for qtype == 40
    uint8_t* d_nvfp4_fp4 = nullptr; // Blackwell load-time pre-repacked contiguous E2M1 [N, K/2]
    uint8_t* d_nvfp4_sf  = nullptr; // Blackwell load-time pre-repacked 128x4 swizzled UE4M3 [N_pad128, kb16_pad]
    int nvfp4_kb16_pad = 0;
    bool nvfp4_prepacked = false;
    void*  d_repack = nullptr;      // Optional evictable GPU shadow tile (RepackR4Block) for lossless IQ* acceleration
    size_t repack_bytes = 0;
    int    repack_mode = -1;        // -1 = none, 0..5 = r4::RepackR4Mode
    bool   packed = false;          // Volta (sm_70) 16-row tiles: Q4_K (glimmer_v70) or low-bit (glimmer_tiles70)
    int    tiles_kind = 0;          // tiles70::Kind (0 = kNone -> Q4_K when packed == true)
    int    sm86_tiled_kind = 0;     // tiled86::TiledKind (0=none, 1=Q4_K 144B, 2=Q6_K 210B lossless MMA tiles)
    bool packed_q4k() const noexcept { return packed && tiles_kind == 0; }
};

struct GpuVec {
    float* d_ptr = nullptr;
    int len = 0;
    int device = 0;
};

// CPU-resident slice of a layer's FFN along the 256-channel intermediate boundary (78 * 256 = 19968).
struct HostFfnLayer {
    static constexpr int kGroupSize = 256;
    int gate_qtype = 0;
    int up_qtype = 0;
    int down_qtype = 0;
    int n_embd = 0;
    int n_ff_total = 0;
    int n_cpu_groups = 0;
    int n_gpu_groups = 0;
    int cpu_ff = 0;             // n_cpu_groups * kGroupSize
    int gpu_ff = 0;             // n_gpu_groups * kGroupSize
    size_t gate_row_stride = 0; // bytes per intermediate channel in gate (n_embd cols)
    size_t up_row_stride = 0;   // bytes per intermediate channel in up (n_embd cols)
    size_t down_row_stride = 0; // bytes per output row in down (cpu_ff cols)
    float gate_nvfp4_scale = 1.0f;
    float up_nvfp4_scale = 1.0f;
    float down_nvfp4_scale = 1.0f;
    std::vector<uint8_t> gate;  // [cpu_ff, n_embd] packed
    std::vector<uint8_t> up;    // [cpu_ff, n_embd] packed
    std::vector<uint8_t> down;  // [n_embd, cpu_ff] packed
    bool active() const noexcept { return n_cpu_groups > 0; }
};

struct GlimmerLayerWeights {
    int device = 0;
    GpuVec attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    GpuVec q_norm, k_norm;
    GpuMatrix wq, wk, wv, wkv, wgate, wo; // wkv owns memory when Q8_0 K+V stacked; wk/wv are views
    GpuMatrix wffn_gate, wffn_up, wffn_down;
    HostFfnLayer host_ffn;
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
    int qtype = 0;
    int n_embd = 0;
    int vocab_size = 0;
    size_t row_bytes = 0;
};

struct GlimmerLoadOptions {
    std::vector<int> layer_dev;   // 3..8 cards (or an explicit split): the card of each layer
    bool host_selector = false;     // keep DFlash-2 pred/succ tables in pinned host RAM
    int cpu_ffn_groups[52] = {};    // per-layer FFN intermediate groups (x256) kept on CPU before upload
    bool pack_q4k_sm70 = true;      // GLIMMER_PACK_Q4K (read in GlimmerEngine::Impl init list)
    bool tiles70_sm70 = true;       // GLIMMER_TILES70 (read in GlimmerEngine::Impl init list)
    bool tp_mode = false;           // 2-GPU Tensor Parallelism (shard all 52 layers 50/50 across GPU 0 & GPU 1)
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
    // Optional load-time direct GPU repack callback (#11065: IQ* -> RP_Q* via a single staging buffer,
    // avoiding hundreds of post-load hipMalloc+hipFree cycles and WDDM suballocator heap retention).
    using DirectRepackFn = std::function<bool(int dev, const std::string& name, int src_qt,
                                              int n_in, int n_out, const uint8_t* raw_data, size_t raw_bytes,
                                              void*& out_d_ptr, int& out_qt, size_t& out_bytes)>;
    DirectRepackFn direct_repack_fn;
#endif
};

struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void cuda_check(cudaError_t err, const char* what, int line) {
    if (err != cudaSuccess) {
        throw CudaError(std::string(what) + " (line " + std::to_string(line) + "): " +
                        cudaGetErrorString(err));
    }
}
#define GLIMMER_CUDA_CHECK(expr) ::strata::glimmer::cuda_check((expr), #expr, __LINE__)

inline size_t row_byte_size(uint32_t qtype, int64_t cols) {
    const size_t rb = qtype_row_bytes(static_cast<int>(qtype), cols);
    if (rb == 0 && cols > 0) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(qtype) +
                                 " for cols=" + std::to_string(cols));
    }
    return rb;
}

inline void read_gguf_tensor_bytes(const GgufReader& gm, const std::string& name,
                                   std::vector<uint8_t>& out, const GgufTensorInfo** out_ti = nullptr) {
    gm.read_tensor_bytes(name, out, out_ti);
}

inline void convert_to_f32(uint32_t qtype, const uint8_t* src, float* dst, int64_t count) {
    if (count > std::numeric_limits<int>::max() ||
        !dequant_row(static_cast<int>(qtype), src, dst, static_cast<int>(count))) {
        throw std::runtime_error("Cannot dequantize tensor type " + std::to_string(qtype));
    }
}

class GlimmerModelData {
public:
    GlimmerConfig cfg;
    DFlashConfig df_cfg;
    HostEmbedding tok_embd;
    std::vector<GlimmerLayerWeights> layers;
    std::vector<GlimmerLayerWeights> tp_peer_layers; // Rank-1 shards for all 52 layers when tp_mode == true
    GpuVec output_norm;
    GpuMatrix output_weight;
    GpuMatrix output_weight_draft; // alias of output_weight when draft_device == tail_dev

    // Optional DFlash-2 drafter weights (resident on draft_device; selector pred/succ may live in host RAM)
    int draft_device = 0;
    GpuMatrix df_fc;
    GpuVec df_hidden_norm;
    GpuVec df_output_norm;
    GpuMatrix df_sel_hidden, df_sel_pred, df_sel_succ;
    bool selector_on_host = false;
    uint16_t* h_sel_pred = nullptr; // pinned BF16 [vocab_size, selector_rank] when selector_on_host
    uint16_t* h_sel_succ = nullptr; // pinned BF16 [vocab_size, selector_rank] when selector_on_host
    size_t h_sel_pred_bytes = 0;
    size_t h_sel_succ_bytes = 0;
    std::vector<DFlashLayerWeights> df_layers;

    int num_gpus = 1;
    bool tp_mode = false;
    int split_layer = 52; // layers [0..split_layer) on GPU 0, [split_layer..n_layers) on GPU 1
    static constexpr int kMaxGpus = 8;
    size_t vram_bytes[kMaxGpus] = {};

    ~GlimmerModelData() { free_all(); }

    void free_all() {
        for (int d = 0; d < kMaxGpus; ++d) {
            for (void* p : allocs_[d]) { cudaSetDevice(d); cudaFree(p); }
            allocs_[d].clear();
        }
        if (h_sel_pred) { cudaFreeHost(h_sel_pred); h_sel_pred = nullptr; }
        if (h_sel_succ) { cudaFreeHost(h_sel_succ); h_sel_succ = nullptr; }
        h_sel_pred_bytes = 0;
        h_sel_succ_bytes = 0;
        selector_on_host = false;
        for (size_t& b : vram_bytes) b = 0;
    }

    void* gpu_alloc_upload(int dev, const void* host_ptr, size_t bytes) {
        auto& vec = allocs_[dev];
        vec.reserve(vec.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        void* d = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d, bytes));
        vec.push_back(d);
        vram_bytes[dev] += bytes;
        if (bytes > 0) {
            GLIMMER_CUDA_CHECK(cudaMemcpy(d, host_ptr, bytes, cudaMemcpyHostToDevice));
        }
        return d;
    }

    void replace_gpu_alloc(int dev, void* old_ptr, void* new_ptr, size_t old_bytes, size_t new_bytes) {
        auto& vec = allocs_[dev];
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        bool replaced = false;
        for (void*& p : vec) {
            if (p == old_ptr) {
                p = new_ptr;
                replaced = true;
                break;
            }
        }
        if (!replaced && new_ptr != nullptr) {
            vec.push_back(new_ptr);
        }
        if (vram_bytes[dev] >= old_bytes) {
            vram_bytes[dev] -= old_bytes;
        } else {
            vram_bytes[dev] = 0;
        }
        vram_bytes[dev] += new_bytes;
        if (old_ptr != nullptr) {
            GLIMMER_CUDA_CHECK(cudaFree(old_ptr));
        }
    }

    float probe_nvfp4_scale(const GgufReader& gm, const std::string& weight_name) const {
        std::vector<std::string> candidates;
        candidates.push_back(weight_name + ".scale");
        candidates.push_back(weight_name + "_scale");
        const std::string wsuf = ".weight";
        if (weight_name.size() > wsuf.size() &&
            weight_name.compare(weight_name.size() - wsuf.size(), wsuf.size(), wsuf) == 0) {
            const std::string base = weight_name.substr(0, weight_name.size() - wsuf.size());
            candidates.push_back(base + ".scale");
            candidates.push_back(base + ".weight_scale_2");
            candidates.push_back(base + ".weight_scale_inv");
        }
        for (const auto& cand : candidates) {
            const auto* ti = gm.find_tensor(cand);
            if (!ti) continue;
            uint64_t n = 1;
            for (uint64_t d : ti->dims) n *= d;
            if (n != 1) continue;
            std::vector<uint8_t> sraw;
            gm.read_tensor_bytes(cand, sraw);
            float val = 1.0f;
            convert_to_f32(static_cast<uint32_t>(ti->qtype), sraw.data(), &val, 1);
            if (std::isfinite(val) && val > 0.0f) return val;
        }
        return 1.0f;
    }

    GpuVec load_vec(const GgufReader& gm, const std::string& name, int dev) {
        std::vector<uint8_t> raw;
        const GgufTensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        int64_t count = 1;
        for (uint64_t d : ti->dims) count *= static_cast<int64_t>(d);
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(static_cast<uint32_t>(ti->qtype), raw.data(), f32.data(), count);
        GpuVec v;
        v.len = static_cast<int>(count);
        v.device = dev;
        v.d_ptr = static_cast<float*>(gpu_alloc_upload(dev, f32.data(), f32.size() * sizeof(float)));
        return v;
    }

    GpuMatrix load_mat(const GgufReader& gm, const std::string& name, int dev,
                       int expected_in = 0, int expected_out = 0,
                       bool allow_volta_pack = true, size_t max_pack_elems = 0,
                       bool pack_q4k_on = true, bool tiles70_on = true) {
        std::vector<uint8_t> raw;
        const GgufTensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (ti->dims.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        const int n_in = static_cast<int>(ti->dims[0]);
        const int n_out = static_cast<int>(ti->dims[1]);
        if ((expected_in && n_in != expected_in) || (expected_out && n_out != expected_out)) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        }
        const int qt = ti->qtype;
        if (!is_supported_weight_qtype(qt)) {
            throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(qt) + " for " + name);
        }
        GpuMatrix m;
        m.qtype = qt;
        m.n_in = n_in;
        m.n_out = n_out;
        m.device = dev;
        m.owns_mem = true;
        if (qt == 40) m.nvfp4_scale = probe_nvfp4_scale(gm, name);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_METAL) && !defined(STRATA_GLIMMER_SYCL)
        const bool within_pack_cap =
            allow_volta_pack &&
            (max_pack_elems == 0 ||
             static_cast<size_t>(n_in) * static_cast<size_t>(n_out) <= max_pack_elems);
        if (within_pack_cap) {
            if (v70::pack_supported(dev, qt, n_in, n_out, pack_q4k_on)) {
                std::vector<uint8_t> tiles(raw.size());
                if (v70::pack_q4k(raw.data(), tiles.data(), n_in, n_out)) {
                    m.packed = true;
                    m.tiles_kind = 0;
                    m.bytes = tiles.size();
                    m.d_ptr = gpu_alloc_upload(dev, tiles.data(), tiles.size());
                    return m;
                }
            } else if (const auto kind = tiles70::kind_of(dev, qt, n_in, n_out, tiles70_on);
                       kind != tiles70::kNone) {
                std::vector<uint8_t> tiles(tiles70::packed_bytes(kind, n_in, n_out));
                if (tiles70::pack(kind, qt, raw.data(), tiles.data(), n_in, n_out)) {
                    m.packed = true;
                    m.tiles_kind = static_cast<int>(kind);
                    m.bytes = tiles.size();
                    m.d_ptr = gpu_alloc_upload(dev, tiles.data(), tiles.size());
                    return m;
                }
            }
        }
#else
        (void)allow_volta_pack;
        (void)max_pack_elems;
        (void)pack_q4k_on;
        (void)tiles70_on;
#endif
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
        if (active_direct_repack_ && qt != 40) {
            void* rep_ptr = nullptr;
            int rep_qt = 0;
            size_t rep_bytes = 0;
            if (active_direct_repack_(dev, name, qt, n_in, n_out, raw.data(), raw.size(),
                                      rep_ptr, rep_qt, rep_bytes) &&
                rep_ptr != nullptr && rep_qt != 0 && rep_bytes > 0) {
                allocs_[dev].push_back(rep_ptr);
                vram_bytes[dev] += rep_bytes;
                m.d_ptr = rep_ptr;
                m.qtype = rep_qt;
                m.bytes = rep_bytes;
                return m;
            }
        }
#endif
        m.bytes = raw.size();
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), raw.size());
        return m;
    }

    // Load contiguous output-row slice [row0, row0 + n_rows) of a 2D matrix [n_in, n_out_full] (column-sharded TP).
    GpuMatrix load_mat_row_slice(const GgufReader& gm, const std::string& name, int dev,
                                 int expected_in, int expected_out_full, int row0, int n_rows) {
        size_t shard_idx = 0;
        const GgufTensorInfo* ti = gm.find_tensor(name, &shard_idx);
        if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
        if (ti->dims.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        const int n_in = static_cast<int>(ti->dims[0]);
        const int n_out_full = static_cast<int>(ti->dims[1]);
        if ((expected_in && n_in != expected_in) || (expected_out_full && n_out_full != expected_out_full) ||
            row0 < 0 || n_rows <= 0 || row0 + n_rows > n_out_full) {
            throw std::runtime_error("Unexpected row-slice shape for " + name);
        }
        if (!is_supported_weight_qtype(ti->qtype)) {
            throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ti->qtype) + " for " + name);
        }
        const size_t rb = row_byte_size(static_cast<uint32_t>(ti->qtype), n_in);
        const size_t slice_bytes = static_cast<size_t>(n_rows) * rb;
        std::vector<uint8_t> raw(slice_bytes);
        gm.read_tensor_slice(shard_idx, *ti, static_cast<uint64_t>(row0) * rb, raw.data(), slice_bytes);
        GpuMatrix m;
        m.qtype = ti->qtype;
        m.n_in = n_in;
        m.n_out = n_rows;
        m.device = dev;
        m.owns_mem = true;
        if (m.qtype == 40) m.nvfp4_scale = probe_nvfp4_scale(gm, name);
        m.bytes = slice_bytes;
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), slice_bytes);
        return m;
    }

    // Load contiguous input-column slice [col0, col0 + n_cols) of a 2D matrix [n_in_full, n_out] (row-sharded TP).
    // Requires col0 and n_cols to align on 256-column superblock boundaries so every GGUF qtype slices losslessly.
    GpuMatrix load_mat_col_slice(const GgufReader& gm, const std::string& name, int dev,
                                 int expected_in_full, int expected_out, int col0, int n_cols) {
        if ((col0 % 256) != 0 || n_cols <= 0 || (n_cols % 256) != 0) {
            throw std::runtime_error("TP column slice must align to 256-col superblocks for " + name);
        }
        size_t shard_idx = 0;
        const GgufTensorInfo* ti = gm.find_tensor(name, &shard_idx);
        if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
        if (ti->dims.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        const int n_in_full = static_cast<int>(ti->dims[0]);
        const int n_out = static_cast<int>(ti->dims[1]);
        if ((expected_in_full && n_in_full != expected_in_full) || (expected_out && n_out != expected_out) ||
            col0 < 0 || col0 + n_cols > n_in_full) {
            throw std::runtime_error("Unexpected col-slice shape for " + name);
        }
        if (!is_supported_weight_qtype(ti->qtype)) {
            throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ti->qtype) + " for " + name);
        }
        const size_t full_rb = row_byte_size(static_cast<uint32_t>(ti->qtype), n_in_full);
        const size_t col0_b  = (col0 > 0) ? row_byte_size(static_cast<uint32_t>(ti->qtype), col0) : 0;
        const size_t slice_rb = row_byte_size(static_cast<uint32_t>(ti->qtype), n_cols);
        std::vector<uint8_t> dst(static_cast<size_t>(n_out) * slice_rb);
        const uint8_t* mmap_ptr = gm.shard(shard_idx).tensor_ptr(*ti);
        std::vector<uint8_t> row_tmp;
        if (!mmap_ptr) row_tmp.resize(full_rb);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* src_row = nullptr;
            if (mmap_ptr) {
                src_row = mmap_ptr + static_cast<size_t>(r) * full_rb;
            } else {
                gm.read_tensor_slice(shard_idx, *ti, static_cast<uint64_t>(r) * full_rb, row_tmp.data(), full_rb);
                src_row = row_tmp.data();
            }
            std::memcpy(dst.data() + static_cast<size_t>(r) * slice_rb, src_row + col0_b, slice_rb);
        }
        GpuMatrix m;
        m.qtype = ti->qtype;
        m.n_in = n_cols;
        m.n_out = n_out;
        m.device = dev;
        m.owns_mem = true;
        if (m.qtype == 40) m.nvfp4_scale = probe_nvfp4_scale(gm, name);
        m.bytes = dst.size();
        m.d_ptr = gpu_alloc_upload(dev, dst.data(), dst.size());
        return m;
    }

    // Stack Q8_0 K+V row-slices for TP=2 rank (or load split slices for non-Q8_0 KV projections).
    void load_kv_row_slice_stacked_or_split(const GgufReader& gm, const std::string& k_name, const std::string& v_name,
                                            int dev, int expected_in, int expected_out_full, int row0, int n_rows,
                                            GpuMatrix& out_wk, GpuMatrix& out_wv, GpuMatrix& out_wkv) {
        size_t k_sh = 0, v_sh = 0;
        const GgufTensorInfo* k_ti = gm.find_tensor(k_name, &k_sh);
        const GgufTensorInfo* v_ti = gm.find_tensor(v_name, &v_sh);
        if (!k_ti || !v_ti) throw std::runtime_error("Missing KV tensor: " + k_name + " / " + v_name);
        if (k_ti->qtype == 8 && v_ti->qtype == 8 &&
            static_cast<int>(k_ti->dims[0]) == expected_in && static_cast<int>(v_ti->dims[0]) == expected_in &&
            static_cast<int>(k_ti->dims[1]) == expected_out_full && static_cast<int>(v_ti->dims[1]) == expected_out_full) {
            const size_t rb = row_byte_size(8u, expected_in);
            const size_t half_b = static_cast<size_t>(n_rows) * rb;
            std::vector<uint8_t> stacked(2u * half_b);
            gm.read_tensor_slice(k_sh, *k_ti, static_cast<uint64_t>(row0) * rb, stacked.data(), half_b);
            gm.read_tensor_slice(v_sh, *v_ti, static_cast<uint64_t>(row0) * rb, stacked.data() + half_b, half_b);
            void* d_base = gpu_alloc_upload(dev, stacked.data(), stacked.size());
            out_wkv = {d_base, 8, expected_in, 2 * n_rows, 2u * half_b, dev, true};
            out_wk  = {d_base, 8, expected_in, n_rows, half_b, dev, false};
            out_wv  = {static_cast<uint8_t*>(d_base) + half_b, 8, expected_in, n_rows, half_b, dev, false};
            return;
        }
        out_wkv = GpuMatrix{};
        out_wk = load_mat_row_slice(gm, k_name, dev, expected_in, expected_out_full, row0, n_rows);
        out_wv = load_mat_row_slice(gm, v_name, dev, expected_in, expected_out_full, row0, n_rows);
    }

    // Stack Q8_0 K and V rows into a single contiguous GPU allocation with non-owning offset views.
    void load_kv_stacked_or_split(const GgufReader& gm, const std::string& k_name, const std::string& v_name,
                                  int dev, int expected_in, int expected_out,
                                  GpuMatrix& out_wk, GpuMatrix& out_wv, GpuMatrix& out_wkv,
                                  bool allow_volta_pack = true, size_t max_pack_elems = 0,
                                  bool pack_q4k_on = true, bool tiles70_on = true) {
        size_t k_shard = 0, v_shard = 0;
        const GgufTensorInfo* k_ti = gm.find_tensor(k_name, &k_shard);
        const GgufTensorInfo* v_ti = gm.find_tensor(v_name, &v_shard);
        if (!k_ti) throw std::runtime_error("Missing GGUF tensor: " + k_name);
        if (!v_ti) throw std::runtime_error("Missing GGUF tensor: " + v_name);
        if (k_ti->dims.size() < 2 || v_ti->dims.size() < 2) {
            throw std::runtime_error("Expected 2D matrices for " + k_name + " / " + v_name);
        }
        const int k_in = static_cast<int>(k_ti->dims[0]);
        const int k_out = static_cast<int>(k_ti->dims[1]);
        const int v_in = static_cast<int>(v_ti->dims[0]);
        const int v_out = static_cast<int>(v_ti->dims[1]);
        if ((expected_in && k_in != expected_in) || (expected_out && k_out != expected_out) ||
            (expected_in && v_in != expected_in) || (expected_out && v_out != expected_out)) {
            throw std::runtime_error("Unexpected shape for " + k_name + " / " + v_name);
        }

        if (k_ti->qtype == 8 && v_ti->qtype == 8 && k_in == v_in) {
            const size_t k_bytes = static_cast<size_t>(tensor_payload_bytes(k_ti->qtype, k_ti->dims));
            const size_t v_bytes = static_cast<size_t>(tensor_payload_bytes(v_ti->qtype, v_ti->dims));
            std::vector<uint8_t> stacked(k_bytes + v_bytes);
            gm.read_tensor_slice(k_shard, *k_ti, 0, stacked.data(), k_bytes);
            gm.read_tensor_slice(v_shard, *v_ti, 0, stacked.data() + k_bytes, v_bytes);
            void* d_base = gpu_alloc_upload(dev, stacked.data(), stacked.size());

            out_wkv.d_ptr = d_base;
            out_wkv.qtype = 8;
            out_wkv.n_in = k_in;
            out_wkv.n_out = k_out + v_out;
            out_wkv.bytes = k_bytes + v_bytes;
            out_wkv.device = dev;
            out_wkv.owns_mem = true;

            out_wk.d_ptr = d_base;
            out_wk.qtype = 8;
            out_wk.n_in = k_in;
            out_wk.n_out = k_out;
            out_wk.bytes = k_bytes;
            out_wk.device = dev;
            out_wk.owns_mem = false;

            out_wv.d_ptr = static_cast<uint8_t*>(d_base) + k_bytes;
            out_wv.qtype = 8;
            out_wv.n_in = v_in;
            out_wv.n_out = v_out;
            out_wv.bytes = v_bytes;
            out_wv.device = dev;
            out_wv.owns_mem = false;
            return;
        }

        out_wkv = GpuMatrix{};
        out_wk = load_mat(gm, k_name, dev, expected_in, expected_out, allow_volta_pack, max_pack_elems, pack_q4k_on, tiles70_on);
        out_wv = load_mat(gm, v_name, dev, expected_in, expected_out, allow_volta_pack, max_pack_elems, pack_q4k_on, tiles70_on);
    }

    // Slice FFN gate/up/down along 256-channel intermediate boundaries before GPU upload.
    void load_ffn_sliced(const GgufReader& gm, int layer_idx, int dev,
                         int n_embd, int n_ff, int cpu_groups, GlimmerLayerWeights& lw,
                         bool allow_volta_pack = true, size_t max_pack_elems = 0,
                         bool pack_q4k_on = true, bool tiles70_on = true) {
        const std::string p = "blk." + std::to_string(layer_idx) + ".";
        const std::string g_name = p + "ffn_gate.weight";
        const std::string u_name = p + "ffn_up.weight";
        const std::string d_name = p + "ffn_down.weight";

        if (cpu_groups <= 0) {
            lw.wffn_gate = load_mat(gm, g_name, dev, n_embd, n_ff, allow_volta_pack, max_pack_elems, pack_q4k_on, tiles70_on);
            lw.wffn_up   = load_mat(gm, u_name, dev, n_embd, n_ff, allow_volta_pack, max_pack_elems, pack_q4k_on, tiles70_on);
            lw.wffn_down = load_mat(gm, d_name, dev, n_ff, n_embd, allow_volta_pack, max_pack_elems, pack_q4k_on, tiles70_on);
            lw.host_ffn = HostFfnLayer{};
            return;
        }

        constexpr int kGrp = HostFfnLayer::kGroupSize;
        if ((n_ff % kGrp) != 0) {
            throw std::runtime_error("Cannot slice FFN layer " + std::to_string(layer_idx) +
                                     ": n_ff=" + std::to_string(n_ff) + " not divisible by " +
                                     std::to_string(kGrp));
        }
        const int total_groups = n_ff / kGrp;
        if (cpu_groups > total_groups) {
            throw std::runtime_error("cpu_ffn_groups=" + std::to_string(cpu_groups) +
                                     " exceeds total_groups=" + std::to_string(total_groups) +
                                     " on layer " + std::to_string(layer_idx));
        }

        size_t g_sh = 0, u_sh = 0, d_sh = 0;
        const GgufTensorInfo* g_ti = gm.find_tensor(g_name, &g_sh);
        const GgufTensorInfo* u_ti = gm.find_tensor(u_name, &u_sh);
        const GgufTensorInfo* d_ti = gm.find_tensor(d_name, &d_sh);
        if (!g_ti || !u_ti || !d_ti) {
            throw std::runtime_error("Missing FFN tensor on layer " + std::to_string(layer_idx));
        }
        if (g_ti->dims.size() < 2 || u_ti->dims.size() < 2 || d_ti->dims.size() < 2 ||
            static_cast<int>(g_ti->dims[0]) != n_embd || static_cast<int>(g_ti->dims[1]) != n_ff ||
            static_cast<int>(u_ti->dims[0]) != n_embd || static_cast<int>(u_ti->dims[1]) != n_ff ||
            static_cast<int>(d_ti->dims[0]) != n_ff   || static_cast<int>(d_ti->dims[1]) != n_embd) {
            throw std::runtime_error("Unexpected FFN tensor shape on layer " + std::to_string(layer_idx));
        }
        if (!is_supported_weight_qtype(g_ti->qtype) ||
            !is_supported_weight_qtype(u_ti->qtype) ||
            !is_supported_weight_qtype(d_ti->qtype)) {
            throw std::runtime_error("Unsupported GGUF tensor type in FFN layer " + std::to_string(layer_idx));
        }

        const int gpu_groups = total_groups - cpu_groups;
        const int cpu_ff = cpu_groups * kGrp;
        const int gpu_ff = gpu_groups * kGrp;

        const size_t g_row = row_byte_size(static_cast<uint32_t>(g_ti->qtype), n_embd);
        const size_t u_row = row_byte_size(static_cast<uint32_t>(u_ti->qtype), n_embd);
        const size_t d_full_row = row_byte_size(static_cast<uint32_t>(d_ti->qtype), n_ff);
        const size_t d_cpu_row  = row_byte_size(static_cast<uint32_t>(d_ti->qtype), cpu_ff);
        const size_t d_gpu_row  = (gpu_ff > 0) ? row_byte_size(static_cast<uint32_t>(d_ti->qtype), gpu_ff) : 0;

        auto& hf = lw.host_ffn;
        hf.gate_qtype = g_ti->qtype;
        hf.up_qtype = u_ti->qtype;
        hf.down_qtype = d_ti->qtype;
        hf.n_embd = n_embd;
        hf.n_ff_total = n_ff;
        hf.n_cpu_groups = cpu_groups;
        hf.n_gpu_groups = gpu_groups;
        hf.cpu_ff = cpu_ff;
        hf.gpu_ff = gpu_ff;
        hf.gate_row_stride = g_row;
        hf.up_row_stride = u_row;
        hf.down_row_stride = d_cpu_row;
        hf.gate_nvfp4_scale = (g_ti->qtype == 40) ? probe_nvfp4_scale(gm, g_name) : 1.0f;
        hf.up_nvfp4_scale   = (u_ti->qtype == 40) ? probe_nvfp4_scale(gm, u_name) : 1.0f;
        hf.down_nvfp4_scale = (d_ti->qtype == 40) ? probe_nvfp4_scale(gm, d_name) : 1.0f;

        // Read CPU slices directly into host_ffn buffers.
        hf.gate.resize(static_cast<size_t>(cpu_ff) * g_row);
        hf.up.resize(static_cast<size_t>(cpu_ff) * u_row);
        hf.down.resize(static_cast<size_t>(n_embd) * d_cpu_row);
        gm.read_tensor_slice(g_sh, *g_ti, 0, hf.gate.data(), hf.gate.size());
        gm.read_tensor_slice(u_sh, *u_ti, 0, hf.up.data(), hf.up.size());

        // Read GPU slices directly without duplicating the CPU rows in VRAM.
        std::vector<uint8_t> d_gpu_stage;
        if (gpu_ff > 0) {
            d_gpu_stage.resize(static_cast<size_t>(n_embd) * d_gpu_row);
        }
        const uint8_t* d_mmap = gm.shard(d_sh).tensor_ptr(*d_ti);
        std::vector<uint8_t> row_tmp;
        if (!d_mmap) row_tmp.resize(d_full_row);

        for (int r = 0; r < n_embd; ++r) {
            const uint8_t* row_src = nullptr;
            if (d_mmap) {
                row_src = d_mmap + static_cast<size_t>(r) * d_full_row;
            } else {
                gm.read_tensor_slice(d_sh, *d_ti, static_cast<uint64_t>(r) * d_full_row,
                                     row_tmp.data(), d_full_row);
                row_src = row_tmp.data();
            }
            std::memcpy(hf.down.data() + static_cast<size_t>(r) * d_cpu_row, row_src, d_cpu_row);
            if (gpu_ff > 0) {
                std::memcpy(d_gpu_stage.data() + static_cast<size_t>(r) * d_gpu_row,
                            row_src + d_cpu_row, d_gpu_row);
            }
        }

        if (gpu_ff > 0) {
            const size_t g_gpu_bytes = static_cast<size_t>(gpu_ff) * g_row;
            const size_t u_gpu_bytes = static_cast<size_t>(gpu_ff) * u_row;
            std::vector<uint8_t> g_gpu_stage(g_gpu_bytes);
            std::vector<uint8_t> u_gpu_stage(u_gpu_bytes);
            gm.read_tensor_slice(g_sh, *g_ti, static_cast<uint64_t>(cpu_ff) * g_row,
                                 g_gpu_stage.data(), g_gpu_bytes);
            gm.read_tensor_slice(u_sh, *u_ti, static_cast<uint64_t>(cpu_ff) * u_row,
                                 u_gpu_stage.data(), u_gpu_bytes);

            lw.wffn_gate.qtype = g_ti->qtype;
            lw.wffn_gate.n_in = n_embd;
            lw.wffn_gate.n_out = gpu_ff;
            lw.wffn_gate.bytes = g_gpu_bytes;
            lw.wffn_gate.device = dev;
            lw.wffn_gate.owns_mem = true;
            if (g_ti->qtype == 40) lw.wffn_gate.nvfp4_scale = probe_nvfp4_scale(gm, g_name);
            lw.wffn_gate.d_ptr = gpu_alloc_upload(dev, g_gpu_stage.data(), g_gpu_bytes);

            lw.wffn_up.qtype = u_ti->qtype;
            lw.wffn_up.n_in = n_embd;
            lw.wffn_up.n_out = gpu_ff;
            lw.wffn_up.bytes = u_gpu_bytes;
            lw.wffn_up.device = dev;
            lw.wffn_up.owns_mem = true;
            if (u_ti->qtype == 40) lw.wffn_up.nvfp4_scale = probe_nvfp4_scale(gm, u_name);
            lw.wffn_up.d_ptr = gpu_alloc_upload(dev, u_gpu_stage.data(), u_gpu_bytes);

            lw.wffn_down.qtype = d_ti->qtype;
            lw.wffn_down.n_in = gpu_ff;
            lw.wffn_down.n_out = n_embd;
            lw.wffn_down.bytes = d_gpu_stage.size();
            lw.wffn_down.device = dev;
            lw.wffn_down.owns_mem = true;
            if (d_ti->qtype == 40) lw.wffn_down.nvfp4_scale = probe_nvfp4_scale(gm, d_name);
            lw.wffn_down.d_ptr = gpu_alloc_upload(dev, d_gpu_stage.data(), d_gpu_stage.size());
        } else {
            lw.wffn_gate = GpuMatrix{};
            lw.wffn_up = GpuMatrix{};
            lw.wffn_down = GpuMatrix{};
        }
    }

    GpuMatrix load_selector_bf16(const GgufReader& gm, const std::string& name, int dev,
                                 int expected_in, int expected_out, bool to_pinned_host,
                                 uint16_t** out_host_ptr = nullptr, size_t* out_host_bytes = nullptr) {
        size_t shard_idx = 0;
        const GgufTensorInfo* ti = gm.find_tensor(name, &shard_idx);
        if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
        if (ti->dims.size() != 2) throw std::runtime_error("Expected 2D matrix: " + name);
        if (expected_in <= 0 || expected_out <= 0) {
            throw std::runtime_error("Invalid expected selector dimensions for " + name);
        }
        if (ti->dims[0] != static_cast<uint64_t>(expected_in) ||
            ti->dims[1] != static_cast<uint64_t>(expected_out)) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(ti->dims[0]) + ", " +
                                     std::to_string(ti->dims[1]) + "]");
        }
        const int n_in = expected_in;
        const int n_out = expected_out;
        const int qt = ti->qtype;
        if (!gm.tensor_in_bounds(*ti, shard_idx)) {
            throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
        }
        const size_t rb = row_byte_size(static_cast<uint32_t>(qt), n_in);
        const size_t expected_raw_bytes = rb * static_cast<size_t>(n_out);
        const size_t min_sel_bytes = static_cast<size_t>(expected_in) *
                                     static_cast<size_t>(expected_out) * sizeof(uint16_t);
        if (tensor_payload_bytes(ti->qtype, ti->dims) != expected_raw_bytes) {
            throw std::runtime_error("Malformed payload size for " + name);
        }

        if (to_pinned_host) {
            if (!out_host_ptr || !out_host_bytes) {
                throw std::runtime_error("Null host output pointer for selector " + name);
            }
            void* hp = nullptr;
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&hp, min_sel_bytes, cudaHostAllocDefault));
            try {
                if (qt == 30) {
                    gm.read_tensor_slice(shard_idx, *ti, 0, hp, min_sel_bytes);
                } else {
                    std::vector<uint8_t> raw_h;
                    read_gguf_tensor_bytes(gm, name, raw_h, &ti);
                    if (raw_h.size() != expected_raw_bytes) {
                        throw std::runtime_error("Truncated payload for " + name);
                    }
                    auto* dst_all = static_cast<uint16_t*>(hp);
                    std::vector<float> row_f32(static_cast<size_t>(n_in));
                    for (int r = 0; r < n_out; ++r) {
                        convert_to_f32(static_cast<uint32_t>(qt),
                                       raw_h.data() + static_cast<size_t>(r) * rb,
                                       row_f32.data(), n_in);
                        uint16_t* dst = dst_all + static_cast<size_t>(r) * static_cast<size_t>(n_in);
                        for (int c = 0; c < n_in; ++c) dst[c] = f32_to_bf16_rne(row_f32[c]);
                    }
                    std::fprintf(stderr, "[glimmer] converted host %s from qtype=%d to BF16 (%dx%d)\n",
                                 name.c_str(), qt, n_in, n_out);
                }
            } catch (...) {
                cudaFreeHost(hp);
                throw;
            }
            *out_host_ptr = static_cast<uint16_t*>(hp);
            *out_host_bytes = min_sel_bytes;

            GpuMatrix m;
            m.d_ptr = nullptr;
            m.qtype = 30;
            m.n_in = n_in;
            m.n_out = n_out;
            m.bytes = min_sel_bytes;
            m.device = dev;
            m.owns_mem = false;
            return m;
        }

        std::vector<uint8_t> raw;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (raw.size() != expected_raw_bytes) {
            throw std::runtime_error("Truncated payload for " + name);
        }

        GpuMatrix m;
        m.qtype = 30;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = min_sel_bytes;
        m.device = dev;
        m.owns_mem = true;

        if (qt == 30) {
            if (raw.size() < min_sel_bytes) {
                throw std::runtime_error("Truncated BF16 selector table: " + name);
            }
            m.d_ptr = gpu_alloc_upload(dev, raw.data(), min_sel_bytes);
            return m;
        }

        std::vector<uint16_t> bf16(static_cast<size_t>(n_in) * static_cast<size_t>(n_out));
        std::vector<float> row_f32(static_cast<size_t>(n_in));
        try {
            for (int r = 0; r < n_out; ++r) {
                convert_to_f32(static_cast<uint32_t>(qt), raw.data() + static_cast<size_t>(r) * rb,
                               row_f32.data(), n_in);
                uint16_t* dst = bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in);
                for (int c = 0; c < n_in; ++c) dst[c] = f32_to_bf16_rne(row_f32[c]);
            }
        } catch (const std::exception& e) {
            throw std::runtime_error("Unsupported or malformed tensor type " + std::to_string(qt) +
                                     " for " + name + ": " + e.what());
        }
        m.d_ptr = gpu_alloc_upload(dev, bf16.data(), min_sel_bytes);
        std::fprintf(stderr, "[glimmer] converted %s from qtype=%d to BF16 (%dx%d)\n",
                     name.c_str(), qt, n_in, n_out);
        return m;
    }

    void load(const std::string& target_gguf, const std::string& draft_gguf, int gpus,
              int split_override = 0, const GlimmerLoadOptions& opts = {}) {
        if (gpus < 1 || gpus > kMaxGpus) throw std::runtime_error("Supported --gpus: 1 to 8");
        num_gpus = gpus;

        auto gm = GgufReader::open(target_gguf);
        const std::string arch = gm.get_str("general.architecture");
        if (arch != "muse-glimmer") {
            throw std::runtime_error("Expected GGUF general.architecture='muse-glimmer'");
        }

        cfg.n_layers       = gm.get_i32("muse-glimmer.block_count", 52);
        cfg.n_embd         = gm.get_i32("muse-glimmer.embedding_length", 6656);
        cfg.n_ff           = gm.get_i32("muse-glimmer.feed_forward_length", 19968);
        cfg.n_head         = gm.get_i32("muse-glimmer.attention.head_count", 32);
        cfg.n_kv           = gm.get_i32("muse-glimmer.attention.head_count_kv", 2);
        cfg.head_dim       = gm.get_i32("muse-glimmer.attention.key_length", 128);
        cfg.sliding_window = gm.get_i32("muse-glimmer.attention.sliding_window", 2048);
        cfg.rms_eps        = gm.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.post_norm_eps  = gm.get_f32("muse-glimmer.attention.post_norm_eps", 1e-8f);
        cfg.rope_base      = gm.get_f32("muse-glimmer.rope.freq_base", 500000.0f);
        cfg.logit_softcap  = gm.get_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        cfg.logit_scale    = gm.get_f32("muse-glimmer.logit_scale", 1.0f);
        cfg.bos_id         = gm.get_i32("tokenizer.ggml.bos_token_id", 200000);
        cfg.eos_id         = gm.get_i32("tokenizer.ggml.eos_token_id", 200001);
        cfg.eot_id         = gm.get_i32("tokenizer.ggml.eot_token_id", 200008);

        cfg.sw_pattern.resize(static_cast<size_t>(cfg.n_layers), 1);
        const auto pat = gm.get_bool_array("muse-glimmer.attention.sliding_window_pattern");
        if (static_cast<int>(pat.size()) == cfg.n_layers) {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = pat[i] ? 1 : 0;
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        // Load token_embd into host RAM (saves ~740 MiB VRAM on 16 GiB GPUs)
        {
            const GgufTensorInfo* ti = nullptr;
            read_gguf_tensor_bytes(gm, "token_embd.weight", tok_embd.data, &ti);
            if (ti->dims.size() < 2) {
                throw std::runtime_error("Expected 2D matrix: token_embd.weight");
            }
            for (size_t d = 2; d < ti->dims.size(); ++d) {
                if (ti->dims[d] != 1) {
                    throw std::runtime_error("Expected 2D matrix: token_embd.weight");
                }
            }
            if (ti->dims[0] != static_cast<uint64_t>(cfg.n_embd) ||
                ti->dims[1] == 0 || ti->dims[1] > static_cast<uint64_t>(INT32_MAX)) {
                throw std::runtime_error("Unexpected shape for token_embd.weight: [" +
                                         std::to_string(ti->dims[0]) + ", " +
                                         std::to_string(ti->dims[1]) +
                                         "] expected n_embd=" + std::to_string(cfg.n_embd));
            }
            tok_embd.qtype = ti->qtype;
            tok_embd.n_embd = static_cast<int>(ti->dims[0]);
            tok_embd.vocab_size = static_cast<int>(ti->dims[1]);
            tok_embd.row_bytes = row_byte_size(static_cast<uint32_t>(ti->qtype), tok_embd.n_embd);
            if (tok_embd.row_bytes == 0 ||
                tok_embd.data.size() % tok_embd.row_bytes != 0 ||
                tok_embd.data.size() / tok_embd.row_bytes != static_cast<size_t>(tok_embd.vocab_size)) {
                throw std::runtime_error("Unexpected token_embd.weight payload size");
            }
            std::vector<float> probe_row(static_cast<size_t>(tok_embd.n_embd));
            convert_to_f32(static_cast<uint32_t>(tok_embd.qtype), tok_embd.data.data(),
                           probe_row.data(), tok_embd.n_embd);
            cfg.vocab_size = tok_embd.vocab_size;
        }

        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const bool can_tp2 = opts.tp_mode && num_gpus == 2 &&
                             (cfg.n_head % 2 == 0) && (cfg.n_kv % 2 == 0) &&
                             ((q_dim / 2) % 256 == 0) && ((cfg.n_ff / 2) % 256 == 0);
        tp_mode = can_tp2;
        if (opts.tp_mode && num_gpus == 2 && !can_tp2) {
            std::fprintf(stderr, "[glimmer] TP=2 requested but model dims not 256-aligned; falling back to layer-split\n");
        }

        if (!opts.layer_dev.empty() &&
            (static_cast<int>(opts.layer_dev.size()) != cfg.n_layers ||
             *std::min_element(opts.layer_dev.begin(), opts.layer_dev.end()) < 0 ||
             *std::max_element(opts.layer_dev.begin(), opts.layer_dev.end()) >= num_gpus)) {
            throw std::runtime_error("layer split does not match the layer and card count");
        }
        if (num_gpus == 1 || tp_mode) {
            split_layer = cfg.n_layers;
        } else if (!opts.layer_dev.empty()) {
            if (static_cast<int>(opts.layer_dev.size()) != cfg.n_layers || opts.layer_dev.front() != 0 ||
                opts.layer_dev.back() != num_gpus - 1) {
                throw std::runtime_error("layer split does not cover all layers and cards");
            }
            for (int l = 1; l < cfg.n_layers; ++l) {
                const int step = opts.layer_dev[static_cast<size_t>(l)] - opts.layer_dev[static_cast<size_t>(l - 1)];
                if (step != 0 && step != 1) throw std::runtime_error("layer split must give every card consecutive layers");
            }
            split_layer = 0;
            while (opts.layer_dev[static_cast<size_t>(split_layer)] == 0) ++split_layer;
            std::string cuts;
            for (int d = 0; d < num_gpus; ++d) {
                cuts += (d ? "," : "") + std::to_string(std::count(opts.layer_dev.begin(), opts.layer_dev.end(), d));
            }
            std::fprintf(stderr, "[glimmer] layers per card: %s\n", cuts.c_str());
        } else if (split_override > 0 && split_override < cfg.n_layers) {
            split_layer = split_override;
        } else {
            double bw0 = 1.0, bw1 = 1.0;
            cudaDeviceProp p0{}, p1{};
            if (cudaGetDeviceProperties(&p0, 0) == cudaSuccess &&
                cudaGetDeviceProperties(&p1, 1) == cudaSuccess) {
                bw0 = std::max(1.0, static_cast<double>(p0.multiProcessorCount) * p0.memoryBusWidth);
                bw1 = std::max(1.0, static_cast<double>(p1.multiProcessorCount) * p1.memoryBusWidth);
            }
            const int auto_s = static_cast<int>(std::llround(cfg.n_layers * (bw0 / (bw0 + bw1))));
            split_layer = std::max(1, std::min(cfg.n_layers - 1, auto_s));
            std::fprintf(stderr, "[glimmer] auto asymmetric split_layer=%d/%d (bw0=%.0f bw1=%.0f)\n",
                         split_layer, cfg.n_layers, bw0, bw1);
        }
        const int tail_dev = tp_mode ? 0 : num_gpus - 1;

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
        active_direct_repack_ = opts.direct_repack_fn;
        struct DirectRepackGuard {
            GlimmerLoadOptions::DirectRepackFn& fn;
            ~DirectRepackGuard() { fn = nullptr; }
        } repack_guard{active_direct_repack_};
#endif
        layers.resize(static_cast<size_t>(cfg.n_layers));
        tp_peer_layers.clear();
        const size_t max_pack_elems = static_cast<size_t>(cfg.n_ff) * static_cast<size_t>(cfg.n_embd);
        if (tp_mode) {
            tp_peer_layers.resize(static_cast<size_t>(cfg.n_layers));
            const int q_half = q_dim / 2;
            const int kv_half = kv_dim / 2;
            const int ff_half = cfg.n_ff / 2;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                for (int r = 0; r < 2; ++r) {
                    auto& lw = (r == 0) ? layers[l] : tp_peer_layers[l];
                    lw.device = r;
                    lw.attn_norm      = load_vec(gm, p + "attn_norm.weight", r);
                    lw.post_attn_norm = load_vec(gm, p + "post_attention_norm.weight", r);
                    lw.ffn_norm       = load_vec(gm, p + "ffn_norm.weight", r);
                    lw.post_ffw_norm  = load_vec(gm, p + "post_ffw_norm.weight", r);
                    lw.q_norm         = load_vec(gm, p + "attn_q_norm.weight", r);
                    lw.k_norm         = load_vec(gm, p + "attn_k_norm.weight", r);
                    lw.wq             = load_mat_row_slice(gm, p + "attn_q.weight", r, cfg.n_embd, q_dim, r * q_half, q_half);
                    load_kv_row_slice_stacked_or_split(gm, p + "attn_k.weight", p + "attn_v.weight",
                                                       r, cfg.n_embd, kv_dim, r * kv_half, kv_half,
                                                       lw.wk, lw.wv, lw.wkv);
                    lw.wgate          = load_mat_row_slice(gm, p + "attn_gate.weight", r, cfg.n_embd, q_dim, r * q_half, q_half);
                    lw.wo             = load_mat_col_slice(gm, p + "attn_output.weight", r, q_dim, cfg.n_embd, r * q_half, q_half);
                    lw.wffn_gate      = load_mat_row_slice(gm, p + "ffn_gate.weight", r, cfg.n_embd, cfg.n_ff, r * ff_half, ff_half);
                    lw.wffn_up        = load_mat_row_slice(gm, p + "ffn_up.weight", r, cfg.n_embd, cfg.n_ff, r * ff_half, ff_half);
                    lw.wffn_down      = load_mat_col_slice(gm, p + "ffn_down.weight", r, cfg.n_ff, cfg.n_embd, r * ff_half, ff_half);
                    lw.host_ffn       = HostFfnLayer{};
                }
            }
            std::fprintf(stderr, "[glimmer] loaded TP=2 sharded weights across 2 GPUs (q=%d kv=%d ff=%d per rank)\n",
                         q_half, kv_half, ff_half);
        } else {
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int dev = opts.layer_dev.empty() ? ((l < split_layer) ? 0 : 1) : opts.layer_dev[static_cast<size_t>(l)];
                auto& lw = layers[l];
                lw.device = dev;
                const std::string p = "blk." + std::to_string(l) + ".";
                lw.attn_norm      = load_vec(gm, p + "attn_norm.weight", dev);
                lw.post_attn_norm = load_vec(gm, p + "post_attention_norm.weight", dev);
                lw.ffn_norm       = load_vec(gm, p + "ffn_norm.weight", dev);
                lw.post_ffw_norm  = load_vec(gm, p + "post_ffw_norm.weight", dev);
                lw.q_norm         = load_vec(gm, p + "attn_q_norm.weight", dev);
                lw.k_norm         = load_vec(gm, p + "attn_k_norm.weight", dev);
                lw.wq             = load_mat(gm, p + "attn_q.weight", dev, cfg.n_embd, q_dim, true, max_pack_elems,
                                             opts.pack_q4k_sm70, opts.tiles70_sm70);
                load_kv_stacked_or_split(gm, p + "attn_k.weight", p + "attn_v.weight",
                                         dev, cfg.n_embd, kv_dim, lw.wk, lw.wv, lw.wkv,
                                         true, max_pack_elems, opts.pack_q4k_sm70, opts.tiles70_sm70);
                lw.wgate          = load_mat(gm, p + "attn_gate.weight", dev, cfg.n_embd, q_dim, true, max_pack_elems,
                                             opts.pack_q4k_sm70, opts.tiles70_sm70);
                lw.wo             = load_mat(gm, p + "attn_output.weight", dev, q_dim, cfg.n_embd, true, max_pack_elems,
                                             opts.pack_q4k_sm70, opts.tiles70_sm70);
                const int cpu_grp = (l < 52) ? opts.cpu_ffn_groups[l] : 0;
                load_ffn_sliced(gm, l, dev, cfg.n_embd, cfg.n_ff, cpu_grp, lw,
                                true, max_pack_elems, opts.pack_q4k_sm70, opts.tiles70_sm70);
            }
        }

        output_norm = load_vec(gm, "output_norm.weight", tail_dev);
        const char* out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
        output_weight = load_mat(gm, out_name, tail_dev, cfg.n_embd, cfg.vocab_size, true, max_pack_elems,
                                 opts.pack_q4k_sm70, opts.tiles70_sm70);
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
        active_direct_repack_ = nullptr;
#endif

        if (!draft_gguf.empty()) {
            const int chosen_draft_dev = pick_draft_device(draft_gguf, gm, tail_dev, opts.host_selector);
            if (chosen_draft_dev != tail_dev) {
                output_weight_draft = load_mat(gm, out_name, chosen_draft_dev, cfg.n_embd, cfg.vocab_size,
                                               true, max_pack_elems, opts.pack_q4k_sm70, opts.tiles70_sm70);
            } else {
                output_weight_draft = output_weight;
                output_weight_draft.owns_mem = false;
            }
            load_draft(draft_gguf, chosen_draft_dev, opts.host_selector, max_pack_elems,
                       opts.pack_q4k_sm70, opts.tiles70_sm70);
        }
    }

    int pick_draft_device(const std::string& draft_gguf, const GgufReader& gm, int tail_dev,
                          bool host_selector = false) const {
        if (num_gpus != 2 || tail_dev == 0) return tail_dev;
        const char* env = std::getenv("GLIMMER_DRAFT_DEVICE");
        if (env && std::strcmp(env, "tail") == 0) return tail_dev;
        if (env && std::strcmp(env, "0") == 0) return 0;
        int sm0 = 0, sm1 = 0, clk0 = 0, clk1 = 0;
        cudaDeviceGetAttribute(&sm0, cudaDevAttrMultiProcessorCount, 0);
        cudaDeviceGetAttribute(&sm1, cudaDevAttrMultiProcessorCount, tail_dev);
        cudaDeviceGetAttribute(&clk0, cudaDevAttrClockRate, 0);
        cudaDeviceGetAttribute(&clk1, cudaDevAttrClockRate, tail_dev);
        if (static_cast<double>(sm0) * clk0 <= static_cast<double>(sm1) * clk1) return tail_dev;
        auto dm = GgufReader::open(draft_gguf);
        size_t draft_bytes = dm.total_tensor_bytes();
        if (host_selector) {
            for (const char* sn : {"selector_predecessor.weight", "selector_successor.weight"}) {
                if (const auto* ti = dm.find_tensor(sn)) {
                    const size_t sb = static_cast<size_t>(tensor_payload_bytes(ti->qtype, ti->dims));
                    draft_bytes = (draft_bytes > sb) ? (draft_bytes - sb) : 0;
                }
            }
        }
        const char* out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
        const auto* out_ti = gm.find_tensor(out_name);
        const size_t lm_bytes = out_ti ? static_cast<size_t>(tensor_payload_bytes(out_ti->qtype, out_ti->dims)) : 0;
        constexpr size_t kWsBytes = 128ull * 1024ull * 1024ull;
        constexpr size_t kSafety  = 512ull * 1024ull * 1024ull;
        size_t free0 = 0, total0 = 0;
        if (cudaSetDevice(0) != cudaSuccess || cudaMemGetInfo(&free0, &total0) != cudaSuccess) {
            return tail_dev;
        }
        return (free0 >= draft_bytes + lm_bytes + kWsBytes + kSafety) ? 0 : tail_dev;
    }

    void load_draft(const std::string& path, int dev, bool host_selector = false,
                    size_t max_pack_elems = 0, bool pack_q4k_on = true, bool tiles70_on = true) {
        auto dm = GgufReader::open(path);
        const std::string arch = dm.get_str("general.architecture");
        if (arch != "dflash") {
            throw std::runtime_error("Expected draft GGUF general.architecture='dflash'");
        }

        df_cfg.enabled        = true;
        df_cfg.n_layers       = dm.get_i32("dflash.block_count", 5);
        df_cfg.n_embd         = dm.get_i32("dflash.embedding_length", cfg.n_embd);
        df_cfg.n_ff           = dm.get_i32("dflash.feed_forward_length", cfg.n_ff);
        df_cfg.n_head         = dm.get_i32("dflash.attention.head_count", 32);
        df_cfg.n_kv           = dm.get_i32("dflash.attention.head_count_kv", 8);
        df_cfg.head_dim       = dm.get_i32("dflash.attention.key_length", 128);
        df_cfg.sliding_window = dm.get_i32("dflash.attention.sliding_window", 2048);
        df_cfg.block_size     = dm.get_i32("dflash.block_size", 16);
        df_cfg.conv_kernel    = dm.get_i32("dflash.conv_kernel_size", 2);
        df_cfg.conv_groups    = dm.get_i32("dflash.conv_group_size", 16);
        df_cfg.selector_rank  = dm.get_i32("dflash.selector_rank", 256);
        df_cfg.selector_topk  = dm.get_i32("dflash.selector_top_k", 16);
        df_cfg.mask_id        = dm.get_i32("tokenizer.ggml.mask_token_id", 201818);
        df_cfg.rms_eps        = dm.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        df_cfg.rope_base      = dm.get_f32("dflash.rope.freq_base", 500000.0f);
        df_cfg.logit_scale    = dm.get_f32("dflash.logit_scale", 1.0f);
        df_cfg.logit_softcap  = dm.get_f32("dflash.final_logit_softcapping", 0.0f);

        df_cfg.target_layers.clear();
        const auto tl_arr = dm.get_u32_array("dflash.target_layers");
        for (uint32_t v : tl_arr) df_cfg.target_layers.push_back(static_cast<int>(v));
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        draft_device = dev;
        selector_on_host = host_selector;
        const int n_taps = static_cast<int>(df_cfg.target_layers.size());
        // Exclude df_fc from Volta packing: shape [5*H, H] can exceed scratch and tap paths expect raw layout.
        df_fc          = load_mat(dm, "fc.weight", dev, n_taps * df_cfg.n_embd, df_cfg.n_embd,
                                  /*allow_volta_pack=*/false, max_pack_elems, pack_q4k_on, tiles70_on);
        df_hidden_norm = load_vec(dm, "enc.output_norm.weight", dev);
        df_output_norm = load_vec(dm, "output_norm.weight", dev);
        df_sel_hidden  = load_mat(dm, "selector_hidden.weight", dev, df_cfg.n_embd, df_cfg.selector_rank,
                                  true, max_pack_elems, pack_q4k_on, tiles70_on);
        df_sel_pred    = load_selector_bf16(dm, "selector_predecessor.weight", dev,
                                            df_cfg.selector_rank, cfg.vocab_size,
                                            host_selector, &h_sel_pred, &h_sel_pred_bytes);
        df_sel_succ    = load_selector_bf16(dm, "selector_successor.weight", dev,
                                            df_cfg.selector_rank, cfg.vocab_size,
                                            host_selector, &h_sel_succ, &h_sel_succ_bytes);

        const int dq_dim = df_cfg.n_head * df_cfg.head_dim;
        const int dkv_dim = df_cfg.n_kv * df_cfg.head_dim;
        df_layers.resize(static_cast<size_t>(df_cfg.n_layers));
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_vec(dm, p + "attn_norm.weight", dev);
            dl.ffn_norm       = load_vec(dm, p + "ffn_norm.weight", dev);
            dl.q_norm         = load_vec(dm, p + "attn_q_norm.weight", dev);
            dl.k_norm         = load_vec(dm, p + "attn_k_norm.weight", dev);
            dl.wq             = load_mat(dm, p + "attn_q.weight", dev, df_cfg.n_embd, dq_dim,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wk             = load_mat(dm, p + "attn_k.weight", dev, df_cfg.n_embd, dkv_dim,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wv             = load_mat(dm, p + "attn_v.weight", dev, df_cfg.n_embd, dkv_dim,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wo             = load_mat(dm, p + "attn_output.weight", dev, dq_dim, df_cfg.n_embd,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wffn_gate      = load_mat(dm, p + "ffn_gate.weight", dev, df_cfg.n_embd, df_cfg.n_ff,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wffn_up        = load_mat(dm, p + "ffn_up.weight", dev, df_cfg.n_embd, df_cfg.n_ff,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.wffn_down      = load_mat(dm, p + "ffn_down.weight", dev, df_cfg.n_ff, df_cfg.n_embd,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.attn_conv_base = load_vec(dm, p + "attn_conv_base", dev);
            dl.attn_conv_proj = load_mat(dm, p + "attn_conv_proj.weight", dev, df_cfg.n_embd, 1664,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
            dl.ffn_conv_base  = load_vec(dm, p + "ffn_conv_base", dev);
            dl.ffn_conv_proj  = load_mat(dm, p + "ffn_conv_proj.weight", dev, df_cfg.n_embd, 1664,
                                         true, max_pack_elems, pack_q4k_on, tiles70_on);
        }
    }

    void dequant_embeddings_to_f32(const int32_t* ids, int count, float* dst_host, bool rms_norm = true) const {
        for (int t = 0; t < count; ++t) {
            int id = ids[t];
            if (id < 0 || id >= tok_embd.vocab_size) id = 0;
            const uint8_t* row = tok_embd.data.data() + static_cast<size_t>(id) * tok_embd.row_bytes;
            float* out = dst_host + static_cast<size_t>(t) * tok_embd.n_embd;
            convert_to_f32(static_cast<uint32_t>(tok_embd.qtype), row, out, tok_embd.n_embd);
            if (rms_norm) {
                double sum = 0.0;
                for (int i = 0; i < tok_embd.n_embd; ++i) sum += static_cast<double>(out[i]) * out[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum / tok_embd.n_embd) + cfg.rms_eps);
                for (int i = 0; i < tok_embd.n_embd; ++i) out[i] *= inv;
            }
        }
    }

private:
    std::vector<void*> allocs_[kMaxGpus];
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_GLIMMER_HIP)
    GlimmerLoadOptions::DirectRepackFn active_direct_repack_;
#endif
};

} // namespace strata::glimmer
