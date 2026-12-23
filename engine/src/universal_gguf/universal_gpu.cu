// engine/src/universal_gguf/universal_gpu.cu
// Pure-native CUDA 13.5 (sm_86;sm_120, C++20) Multi-GPU + VRAM/RAM Hybrid Universal GGUF Runner.
// Supports ALL 27 GGUF quant formats (GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0, TQ2_0,
// legacy, F32/F16/BF16), Dense & MoE Transformers, QSA Query-Sparse Attention, Mamba-2 SSD,
// and Hybrid Mamba-2+Attention models. ZERO llama.cpp dependencies.

#include "universal_gpu.hpp"
#include "universal_cpu_isa.h"
#include "universal_quant_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::universal {
namespace {

inline void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

struct DevTensor {
    void* d_ptr = nullptr;          // resident GPU pointer (nullptr if streamed from host)
    const uint8_t* h_ptr = nullptr; // host mmap pointer (always kept for streaming fallback)
    size_t bytes = 0;
    int32_t qtype = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    size_t row_bytes = 0;
    int64_t n_slices = 1;
    size_t slice_bytes = 0;
    int gpu_id = -1;

    bool valid() const noexcept { return (d_ptr != nullptr || h_ptr != nullptr) && rows > 0 && cols > 0; }
};

struct DevVec {
    float* d_ptr = nullptr;
    int64_t n = 0;
    int gpu_id = -1;
};

struct GpuWorkspace {
    int gpu_id = 0;
    cudaStream_t stream = nullptr;
    float* x = nullptr;
    float* xn = nullptr;
    float* x_pre_block = nullptr;  // gptneox parallel-residual snapshot (pre-mixer x)
    float* delta = nullptr;
    float* scratch_a = nullptr; // large scratch for QKV / gate / zxbcdt / logits
    float* scratch_b = nullptr; // up / K / xbc_act
    float* scratch_c = nullptr; // V / act / attn_out
    float* scratch_d = nullptr; // attn_gate / eout
    float* attn_scores = nullptr; // [max_n_head * max_ctx]
    int32_t* d_sel = nullptr;   // QSA selected indices [max_ctx]
    uint8_t* stream_buf = nullptr;
    size_t stream_buf_bytes = 0;
    size_t vram_budget = 0;
    size_t vram_used = 0;
};

struct GpuLayer {
    int gpu_idx = 0; // index into GpuUniversalRunner::Impl::gpus_
    DevVec attn_norm_w, attn_norm_b, post_attn_norm_w;
    DevVec ffn_norm_w, ffn_norm_b, post_ffn_norm_w;

    // Attention / QSA
    DevTensor wq, wk, wv, wqkv, wo, wgate;
    DevVec bq, bk, bv, bqkv, bo, q_norm_w, k_norm_w;
    __half* k_cache = nullptr;
    __half* v_cache = nullptr;

    // QSA indexer (runs exact lightweight scoring on host/GPU hybrid to keep bit-exact top-k)
    DevTensor idx_q_proj, idx_k_proj, idx_w_proj;
    std::vector<float> idx_q_norm, idx_k_norm;
    std::vector<float> qsa_tail, qsa_pooled;

    // Mamba-2
    DevTensor ssm_in, ssm_out;
    DevVec ssm_conv_w, ssm_conv_b, ssm_a, ssm_d, ssm_dt_bias, ssm_norm_w;
    float* conv_state = nullptr;
    float* ssm_state = nullptr;

    // Dense FFN
    DevTensor ffn_gate, ffn_up, ffn_down;
    DevVec ffn_gate_b, ffn_up_b, ffn_down_b;

    // MoE
    DevTensor moe_router;
    DevVec moe_router_b;
    DevTensor gate_exps, up_exps, down_exps;
    std::vector<DevTensor> exp_gate, exp_up, exp_down;
    DevTensor shexp_gate, shexp_up, shexp_down, shexp_gate_inp;
};

}  // namespace

struct GpuUniversalRunner::Impl {
    const GgufModel& model_;
    ModelConfig cfg_;
    int64_t max_ctx_ = 4096;
    std::vector<GpuWorkspace> gpus_;
    std::vector<GpuLayer> layers_;
    std::vector<void*> owned_allocs_;
    std::vector<int> owned_alloc_gpus_;

    DevTensor emb_;
    DevTensor lm_head_;
    DevVec out_norm_w_, out_norm_b_, rope_freq_factors_;
    int head_gpu_idx_ = 0;
    size_t resident_tensors_ = 0;
    size_t streamed_tensors_ = 0;

    Impl(const GgufModel& model, const ModelConfig& cfg, int64_t max_ctx, const std::vector<int>& gpu_ids)
        : model_(model), cfg_(cfg), max_ctx_(max_ctx) {
        strata_cpu_isa_init();
        int count = 0;
        ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0) throw std::runtime_error("universal_gguf: no CUDA devices detected");

        std::vector<int> ids = gpu_ids;
        if (ids.empty()) ids.push_back(0);
        for (int id : ids) {
            if (id < 0 || id >= count) {
                throw std::runtime_error("universal_gguf: invalid CUDA device id " + std::to_string(id));
            }
        }

        // Probe free VRAM on each GPU and allocate reusable workspaces
        gpus_.resize(ids.size());
        std::vector<size_t> free_mem(ids.size(), 0);
        size_t total_free = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            gpus_[i].gpu_id = ids[i];
            ck(cudaSetDevice(ids[i]), "cudaSetDevice");
            ck(cudaStreamCreate(&gpus_[i].stream), "cudaStreamCreate");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            free_mem[i] = fr;
            // Reserve 512 MiB headroom per card for CUDA driver/workspace safety
            gpus_[i].vram_budget = (fr > (512ull << 20)) ? (fr - (512ull << 20)) : (fr * 3 / 4);
            total_free += gpus_[i].vram_budget;
        }

        // Compute max scratch dimensions across all layers
        int64_t max_q = cfg_.n_embd;
        int64_t max_kv = cfg_.n_embd;
        int64_t max_ff = std::max<int64_t>(cfg_.n_ff, cfg_.n_ff_exp);
        int64_t max_head = std::max<int64_t>(1, cfg_.n_head);
        int64_t max_ssm = 0;
        for (const auto& ls : cfg_.layers) {
            max_head = std::max(max_head, ls.n_head);
            max_q = std::max(max_q, std::max<int64_t>(2 * ls.n_head * ls.head_dim_k,
                                                      ls.n_head * ls.head_dim_k + 2 * ls.n_head_kv * std::max(ls.head_dim_k, ls.head_dim_v)));
            max_kv = std::max(max_kv, ls.n_head_kv * std::max(ls.head_dim_k, ls.head_dim_v));
            max_ff = std::max(max_ff, std::max(ls.n_ff, cfg_.n_ff_shexp));
            if (ls.mixer == LayerMixer::Mamba2) {
                const int64_t conv_dim = ls.ssm_d_inner + 2 * ls.ssm_n_groups * ls.ssm_d_state;
                max_ssm = std::max(max_ssm, ls.ssm_d_inner + conv_dim + ls.ssm_n_heads);
            }
        }
        const int64_t scratch_a_n = std::max<int64_t>({cfg_.n_vocab, 2 * max_ff, max_q, max_ssm, cfg_.n_embd, cfg_.n_expert});
        const int64_t scratch_b_n = std::max<int64_t>({max_ff, max_kv, max_ssm, cfg_.n_embd});
        const int64_t scratch_c_n = std::max<int64_t>({max_ff, max_q, max_kv, max_ssm, cfg_.n_embd});

        for (size_t i = 0; i < gpus_.size(); ++i) {
            auto& g = gpus_[i];
            g.x           = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.xn          = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.x_pre_block = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.delta       = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.scratch_a   = alloc_dev<float>(i, static_cast<size_t>(scratch_a_n));
            g.scratch_b   = alloc_dev<float>(i, static_cast<size_t>(scratch_b_n));
            g.scratch_c   = alloc_dev<float>(i, static_cast<size_t>(scratch_c_n));
            g.scratch_d   = alloc_dev<float>(i, static_cast<size_t>(std::max<int64_t>(max_q, cfg_.n_embd)));
            g.attn_scores = alloc_dev<float>(i, static_cast<size_t>(max_head * max_ctx_));
            g.d_sel       = alloc_dev<int32_t>(i, static_cast<size_t>(max_ctx_));
        }

        // Partition layers proportionally to each GPU's free VRAM budget
        std::vector<int> layer_gpu(static_cast<size_t>(cfg_.n_layers), 0);
        if (gpus_.size() > 1 && total_free > 0) {
            size_t cum = 0;
            size_t gi = 0;
            for (int64_t l = 0; l < cfg_.n_layers; ++l) {
                const double frac = static_cast<double>(l + 1) / static_cast<double>(cfg_.n_layers);
                while (gi + 1 < gpus_.size() &&
                       static_cast<double>(cum + gpus_[gi].vram_budget) / static_cast<double>(total_free) < frac) {
                    cum += gpus_[gi].vram_budget;
                    ++gi;
                }
                layer_gpu[static_cast<size_t>(l)] = static_cast<int>(gi);
            }
        }
        head_gpu_idx_ = layer_gpu.empty() ? 0 : layer_gpu.back();

        // Embeddings live on GPU 0 (or host-streamed per row); final norm + LM head live on last GPU
        emb_ = load_tensor(0, "token_embd.weight", /*prefer_resident=*/false);
        out_norm_w_ = load_vec(head_gpu_idx_, "output_norm.weight");
        out_norm_b_ = load_vec(head_gpu_idx_, "output_norm.bias");
        rope_freq_factors_ = load_vec(0, "rope_freqs.weight");

        // Load layers (with KV cache / Mamba-2 state always resident in VRAM; weights resident if budget allows, else streamed)
        layers_.resize(static_cast<size_t>(cfg_.n_layers));
        for (int64_t l = 0; l < cfg_.n_layers; ++l) {
            init_layer(l, layer_gpu[static_cast<size_t>(l)], layers_[static_cast<size_t>(l)]);
        }

        // Load LM head on head_gpu_idx_
        lm_head_ = load_tensor(head_gpu_idx_, "output.weight", /*prefer_resident=*/true);
        if (!lm_head_.valid()) {
            lm_head_ = load_tensor(head_gpu_idx_, "token_embd.weight", /*prefer_resident=*/true);
        }

        // Allocate streaming staging buffer on any GPU that has streamed tensors
        size_t max_tensor_bytes = 0;
        auto track = [&](const DevTensor& t) {
            if (t.valid() && t.d_ptr == nullptr) {
                const size_t unit = (t.n_slices > 1) ? t.slice_bytes : t.bytes;
                if (unit > max_tensor_bytes) max_tensor_bytes = unit;
            }
        };
        track(lm_head_);
        for (const auto& lw : layers_) {
            track(lw.wq); track(lw.wk); track(lw.wv); track(lw.wqkv); track(lw.wo); track(lw.wgate);
            track(lw.ssm_in); track(lw.ssm_out);
            track(lw.ffn_gate); track(lw.ffn_up); track(lw.ffn_down);
            track(lw.moe_router); track(lw.gate_exps); track(lw.up_exps); track(lw.down_exps);
            for (const auto& e : lw.exp_gate) track(e);
            for (const auto& e : lw.exp_up)   track(e);
            for (const auto& e : lw.exp_down) track(e);
            track(lw.shexp_gate); track(lw.shexp_up); track(lw.shexp_down); track(lw.shexp_gate_inp);
        }
        if (max_tensor_bytes > 0) {
            for (size_t i = 0; i < gpus_.size(); ++i) {
                gpus_[i].stream_buf = alloc_dev<uint8_t>(i, max_tensor_bytes);
                gpus_[i].stream_buf_bytes = max_tensor_bytes;
            }
        }
        reset_state();
    }

    ~Impl() {
        for (size_t i = 0; i < owned_allocs_.size(); ++i) {
            cudaSetDevice(owned_alloc_gpus_[i]);
            cudaFree(owned_allocs_[i]);
        }
        for (auto& g : gpus_) {
            if (g.stream) {
                cudaSetDevice(g.gpu_id);
                cudaStreamDestroy(g.stream);
            }
        }
    }

    template <typename T>
    T* alloc_dev(size_t gpu_idx, size_t count) {
        if (count == 0) return nullptr;
        ck(cudaSetDevice(gpus_[gpu_idx].gpu_id), "alloc_dev cudaSetDevice");
        void* p = nullptr;
        const size_t nbytes = count * sizeof(T);
        ck(cudaMalloc(&p, nbytes), "cudaMalloc");
        owned_allocs_.push_back(p);
        owned_alloc_gpus_.push_back(gpus_[gpu_idx].gpu_id);
        gpus_[gpu_idx].vram_used += nbytes;
        return static_cast<T*>(p);
    }

    DevTensor load_tensor(size_t gpu_idx, const std::string& name, bool prefer_resident) {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (!t || t->shape.empty()) return {};
        DevTensor dt;
        dt.qtype = static_cast<int32_t>(t->type);
        dt.cols = static_cast<int64_t>(t->shape[0]);
        if (t->shape.size() == 3) {
            dt.rows = static_cast<int64_t>(t->shape[1]);
            dt.n_slices = static_cast<int64_t>(t->shape[2]);
        } else {
            dt.rows = 1;
            for (size_t i = 1; i < t->shape.size(); ++i) dt.rows *= static_cast<int64_t>(t->shape[i]);
            dt.n_slices = 1;
        }
        dt.row_bytes = strata_cpu_quant_row_bytes(dt.qtype, dt.cols);
        dt.slice_bytes = static_cast<size_t>(dt.rows) * dt.row_bytes;
        dt.bytes = dt.slice_bytes * static_cast<size_t>(dt.n_slices);
        dt.h_ptr = model_.shard(shard).tensor_data(*t);
        dt.gpu_id = gpus_[gpu_idx].gpu_id;

        auto& g = gpus_[gpu_idx];
        if (prefer_resident && dt.bytes > 0 && g.vram_used + dt.bytes <= g.vram_budget) {
            ck(cudaSetDevice(g.gpu_id), "load_tensor setDevice");
            void* p = nullptr;
            if (cudaMalloc(&p, dt.bytes) == cudaSuccess) {
                ck(cudaMemcpy(p, dt.h_ptr, dt.bytes, cudaMemcpyHostToDevice), "upload tensor");
                dt.d_ptr = p;
                owned_allocs_.push_back(p);
                owned_alloc_gpus_.push_back(g.gpu_id);
                g.vram_used += dt.bytes;
                ++resident_tensors_;
                return dt;
            }
        }
        ++streamed_tensors_;
        return dt;
    }

    std::vector<float> read_host_vec(const std::string& name) const {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (!t) return {};
        int64_t total = static_cast<int64_t>(t->elements());
        std::vector<float> out(static_cast<size_t>(total));
        const uint8_t* ptr = model_.shard(shard).tensor_data(*t);
        if (t->shape.size() <= 1 || static_cast<int64_t>(t->shape[0]) == total) {
            strata_cpu_dequant_row(static_cast<int>(t->type), ptr, out.data(), total);
        } else {
            int64_t cols = static_cast<int64_t>(t->shape[0]);
            int64_t rows = total / cols;
            size_t rb = strata_cpu_quant_row_bytes(static_cast<int>(t->type), cols);
            for (int64_t r = 0; r < rows; ++r) {
                strata_cpu_dequant_row(static_cast<int>(t->type), ptr + static_cast<size_t>(r) * rb,
                                       out.data() + static_cast<size_t>(r * cols), cols);
            }
        }
        return out;
    }

    DevVec load_vec(size_t gpu_idx, const std::string& name) {
        std::vector<float> hv = read_host_vec(name);
        if (hv.empty()) return {};
        DevVec dv;
        dv.n = static_cast<int64_t>(hv.size());
        dv.gpu_id = gpus_[gpu_idx].gpu_id;
        dv.d_ptr = alloc_dev<float>(gpu_idx, hv.size());
        ck(cudaMemcpy(dv.d_ptr, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "upload vec");
        return dv;
    }

    void init_layer(int64_t l, int gpu_idx, GpuLayer& lw) {
        const LayerSpec& ls = cfg_.layers[static_cast<size_t>(l)];
        const std::string lp = "blk." + std::to_string(l) + ".";
        lw.gpu_idx = gpu_idx;

        lw.attn_norm_w      = load_vec(gpu_idx, lp + "attn_norm.weight");
        lw.attn_norm_b      = load_vec(gpu_idx, lp + "attn_norm.bias");
        lw.post_attn_norm_w = load_vec(gpu_idx, lp + "post_attention_norm.weight");
        lw.ffn_norm_w       = load_vec(gpu_idx, lp + "ffn_norm.weight");
        lw.ffn_norm_b       = load_vec(gpu_idx, lp + "ffn_norm.bias");
        lw.post_ffn_norm_w  = load_vec(gpu_idx, lp + "post_ffw_norm.weight");

        if (ls.mixer == LayerMixer::Attention || ls.mixer == LayerMixer::QSA) {
            if (ls.has_fused_qkv) {
                lw.wqkv = load_tensor(gpu_idx, lp + "attn_qkv.weight", true);
                lw.bqkv = load_vec(gpu_idx, lp + "attn_qkv.bias");
            } else {
                lw.wq = load_tensor(gpu_idx, lp + "attn_q.weight", true);
                lw.wk = load_tensor(gpu_idx, lp + "attn_k.weight", true);
                lw.wv = load_tensor(gpu_idx, lp + "attn_v.weight", true);
                lw.bq = load_vec(gpu_idx, lp + "attn_q.bias");
                lw.bk = load_vec(gpu_idx, lp + "attn_k.bias");
                lw.bv = load_vec(gpu_idx, lp + "attn_v.bias");
            }
            lw.wo = load_tensor(gpu_idx, lp + "attn_output.weight", true);
            lw.bo = load_vec(gpu_idx, lp + "attn_output.bias");
            if (ls.has_attn_gate) lw.wgate = load_tensor(gpu_idx, lp + "attn_gate.weight", true);
            if (ls.has_qk_norm) {
                lw.q_norm_w = load_vec(gpu_idx, lp + "attn_q_norm.weight");
                lw.k_norm_w = load_vec(gpu_idx, lp + "attn_k_norm.weight");
            }
            lw.k_cache = alloc_dev<__half>(gpu_idx, static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_k));
            lw.v_cache = alloc_dev<__half>(gpu_idx, static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_v));

            if (ls.mixer == LayerMixer::QSA) {
                lw.idx_q_proj = load_tensor(gpu_idx, lp + "indexer.q_proj.weight", true);
                lw.idx_k_proj = load_tensor(gpu_idx, lp + "indexer.k_proj.weight", true);
                lw.idx_w_proj = load_tensor(gpu_idx, lp + "indexer.w_proj.weight", true);
                lw.idx_q_norm = read_host_vec(lp + "indexer.q_norm.weight");
                lw.idx_k_norm = read_host_vec(lp + "indexer.k_norm.weight");
                const int64_t tail_len = std::max<int64_t>(1, ls.qsa_idx_block - 1);
                const int64_t max_blk = max_ctx_ / std::max<int64_t>(1, ls.qsa_idx_block) + 2;
                lw.qsa_tail.resize(static_cast<size_t>(tail_len * ls.qsa_idx_dim), 0.0f);
                lw.qsa_pooled.resize(static_cast<size_t>(max_blk * ls.qsa_idx_dim), 0.0f);
            }
        } else if (ls.mixer == LayerMixer::Mamba2) {
            lw.ssm_in      = load_tensor(gpu_idx, lp + "ssm_in.weight", true);
            lw.ssm_out     = load_tensor(gpu_idx, lp + "ssm_out.weight", true);
            lw.ssm_conv_w  = load_vec(gpu_idx, lp + "ssm_conv1d.weight");
            lw.ssm_conv_b  = load_vec(gpu_idx, lp + "ssm_conv1d.bias");
            lw.ssm_a       = load_vec(gpu_idx, lp + "ssm_a");
            lw.ssm_d       = load_vec(gpu_idx, lp + "ssm_d");
            lw.ssm_dt_bias = load_vec(gpu_idx, lp + "ssm_dt.bias");
            lw.ssm_norm_w  = load_vec(gpu_idx, lp + "ssm_norm.weight");
            const int64_t conv_dim = ls.ssm_d_inner + 2 * ls.ssm_n_groups * ls.ssm_d_state;
            lw.conv_state = alloc_dev<float>(gpu_idx, static_cast<size_t>(std::max<int64_t>(1, ls.ssm_d_conv - 1) * conv_dim));
            lw.ssm_state  = alloc_dev<float>(gpu_idx, static_cast<size_t>(ls.ssm_n_heads * ls.ssm_head_dim * ls.ssm_d_state));
        }

        if (ls.has_moe) {
            lw.moe_router   = load_tensor(gpu_idx, lp + "ffn_gate_inp.weight", true);
            lw.moe_router_b = load_vec(gpu_idx, lp + "ffn_gate_inp.bias");
            lw.gate_exps    = load_tensor(gpu_idx, lp + "ffn_gate_exps.weight", true);
            lw.up_exps      = load_tensor(gpu_idx, lp + "ffn_up_exps.weight", true);
            lw.down_exps    = load_tensor(gpu_idx, lp + "ffn_down_exps.weight", true);
            if (!lw.gate_exps.valid()) {
                lw.exp_gate.resize(static_cast<size_t>(cfg_.n_expert));
                lw.exp_up.resize(static_cast<size_t>(cfg_.n_expert));
                lw.exp_down.resize(static_cast<size_t>(cfg_.n_expert));
                for (int64_t e = 0; e < cfg_.n_expert; ++e) {
                    const std::string es = "." + std::to_string(e) + ".weight";
                    lw.exp_gate[static_cast<size_t>(e)] = load_tensor(gpu_idx, lp + "ffn_gate" + es, true);
                    lw.exp_up[static_cast<size_t>(e)]   = load_tensor(gpu_idx, lp + "ffn_up" + es, true);
                    lw.exp_down[static_cast<size_t>(e)] = load_tensor(gpu_idx, lp + "ffn_down" + es, true);
                }
            }
            if (ls.has_shared_expert) {
                lw.shexp_gate     = load_tensor(gpu_idx, lp + "ffn_gate_shexp.weight", true);
                lw.shexp_up       = load_tensor(gpu_idx, lp + "ffn_up_shexp.weight", true);
                lw.shexp_down     = load_tensor(gpu_idx, lp + "ffn_down_shexp.weight", true);
                lw.shexp_gate_inp = load_tensor(gpu_idx, lp + "ffn_gate_inp_shexp.weight", true);
            }
        } else if (ls.has_ffn) {
            lw.ffn_gate   = load_tensor(gpu_idx, lp + "ffn_gate.weight", true);
            lw.ffn_up     = load_tensor(gpu_idx, lp + "ffn_up.weight", true);
            lw.ffn_down   = load_tensor(gpu_idx, lp + "ffn_down.weight", true);
            lw.ffn_gate_b = load_vec(gpu_idx, lp + "ffn_gate.bias");
            lw.ffn_up_b   = load_vec(gpu_idx, lp + "ffn_up.bias");
            lw.ffn_down_b = load_vec(gpu_idx, lp + "ffn_down.bias");
        }
    }

    void reset_state() {
        for (size_t l = 0; l < layers_.size(); ++l) {
            auto& lw = layers_[l];
            const auto& ls = cfg_.layers[l];
            auto& g = gpus_[static_cast<size_t>(lw.gpu_idx)];
            ck(cudaSetDevice(g.gpu_id), "reset_state setDevice");
            if (lw.k_cache) {
                ck(cudaMemsetAsync(lw.k_cache, 0, static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_k) * sizeof(__half), g.stream), "zero k_cache");
                ck(cudaMemsetAsync(lw.v_cache, 0, static_cast<size_t>(ls.n_head_kv * max_ctx_ * ls.head_dim_v) * sizeof(__half), g.stream), "zero v_cache");
            }
            if (lw.conv_state) {
                const int64_t conv_dim = ls.ssm_d_inner + 2 * ls.ssm_n_groups * ls.ssm_d_state;
                ck(cudaMemsetAsync(lw.conv_state, 0, static_cast<size_t>(std::max<int64_t>(1, ls.ssm_d_conv - 1) * conv_dim) * sizeof(float), g.stream), "zero conv_state");
                ck(cudaMemsetAsync(lw.ssm_state, 0, static_cast<size_t>(ls.ssm_n_heads * ls.ssm_head_dim * ls.ssm_d_state) * sizeof(float), g.stream), "zero ssm_state");
            }
            std::fill(lw.qsa_tail.begin(), lw.qsa_tail.end(), 0.0f);
            std::fill(lw.qsa_pooled.begin(), lw.qsa_pooled.end(), 0.0f);
        }
        for (auto& g : gpus_) {
            ck(cudaSetDevice(g.gpu_id), "reset sync");
            ck(cudaStreamSynchronize(g.stream), "reset stream sync");
        }
    }

    void run_gemv(size_t gpu_idx, const DevTensor& W, int64_t slice, const float* x, float* y, const float* bias) {
        auto& g = gpus_[gpu_idx];
        const void* wptr = nullptr;
        if (W.d_ptr != nullptr) {
            wptr = static_cast<const uint8_t*>(W.d_ptr) + static_cast<size_t>(slice) * W.slice_bytes;
        } else {
            const uint8_t* hsrc = W.h_ptr + static_cast<size_t>(slice) * W.slice_bytes;
            ck(cudaMemcpyAsync(g.stream_buf, hsrc, W.slice_bytes, cudaMemcpyHostToDevice, g.stream), "stream weight H2D");
            wptr = g.stream_buf;
        }
        if (!cuda::gemv_f32(W.qtype, wptr, x, y, W.rows, W.cols, bias, g.stream)) {
            throw std::runtime_error("universal_gguf CUDA: unsupported quant type " + std::to_string(W.qtype));
        }
    }

    void apply_norm(size_t gpu_idx, const float* x, const DevVec& w, const DevVec& b, float* y, int64_t n) {
        auto& g = gpus_[gpu_idx];
        if (cfg_.use_layernorm) {
            cuda::layernorm_f32(x, w.d_ptr, b.d_ptr, y, n, cfg_.rms_eps, g.stream);
        } else {
            cuda::rmsnorm_f32(x, w.d_ptr, y, n, cfg_.rms_eps, cfg_.norm_add_one ? 1 : 0, g.stream);
        }
    }

    void transfer_x(int from_gpu, int to_gpu) {
        if (from_gpu == to_gpu) return;
        const size_t nbytes = static_cast<size_t>(cfg_.n_embd) * sizeof(float);
        ck(cudaSetDevice(gpus_[static_cast<size_t>(from_gpu)].gpu_id), "xfer sync from");
        ck(cudaStreamSynchronize(gpus_[static_cast<size_t>(from_gpu)].stream), "xfer stream sync");
        ck(cudaMemcpyPeer(gpus_[static_cast<size_t>(to_gpu)].x, gpus_[static_cast<size_t>(to_gpu)].gpu_id,
                          gpus_[static_cast<size_t>(from_gpu)].x, gpus_[static_cast<size_t>(from_gpu)].gpu_id, nbytes),
           "cudaMemcpyPeer x");
    }

    void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out) {
        if (token_id < 0 || token_id >= cfg_.n_vocab) {
            throw std::runtime_error("universal_gguf CUDA: token_id out of range");
        }
        if (pos < 0 || pos >= max_ctx_) {
            throw std::runtime_error("universal_gguf CUDA: position exceeds context limit");
        }

        // 1. Dequantize embedding row on CPU (1 tiny row) and upload to GPU 0
        std::vector<float> h_emb(static_cast<size_t>(cfg_.n_embd));
        strata_cpu_dequant_row(emb_.qtype, emb_.h_ptr + static_cast<size_t>(token_id) * emb_.row_bytes,
                               h_emb.data(), cfg_.n_embd);
        if (cfg_.emb_scale != 1.0f) {
            for (float& v : h_emb) v *= cfg_.emb_scale;
        }

        int cur_gpu = 0;
        ck(cudaSetDevice(gpus_[0].gpu_id), "emb setDevice");
        ck(cudaMemcpyAsync(gpus_[0].x, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice, gpus_[0].stream), "emb H2D");

        // 2. Layers
        for (int64_t l = 0; l < cfg_.n_layers; ++l) {
            const LayerSpec& ls = cfg_.layers[static_cast<size_t>(l)];
            GpuLayer& lw = layers_[static_cast<size_t>(l)];
            if (lw.gpu_idx != cur_gpu) {
                transfer_x(cur_gpu, lw.gpu_idx);
                cur_gpu = lw.gpu_idx;
            }
            auto& g = gpus_[static_cast<size_t>(cur_gpu)];
            ck(cudaSetDevice(g.gpu_id), "layer setDevice");

            // gptneox parallel residual: attention & FFN deltas both read the same pre-block x.
            const bool parallel_residual = (cfg_.use_parallel_residual && ls.mixer == LayerMixer::Attention &&
                                            ls.has_ffn && !ls.has_moe);
            if (parallel_residual) {
                ck(cudaMemcpyAsync(g.x_pre_block, g.x, static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, g.stream),
                   "parallel residual snapshot");
            }

            // Mixer (Attention / QSA / Mamba-2 / GDN)
            if (ls.mixer != LayerMixer::None) {
                apply_norm(cur_gpu, g.x, lw.attn_norm_w, lw.attn_norm_b, g.xn, cfg_.n_embd);
                ck(cudaMemsetAsync(g.delta, 0, static_cast<size_t>(cfg_.n_embd) * sizeof(float), g.stream), "zero mixer delta");
                if (ls.mixer == LayerMixer::Attention || ls.mixer == LayerMixer::QSA) {
                    run_attention_gpu(cur_gpu, ls, lw, pos);
                } else if (ls.mixer == LayerMixer::Mamba2) {
                    run_mamba2_gpu(cur_gpu, ls, lw);
                } else if (ls.mixer == LayerMixer::GDN) {
                    throw std::runtime_error("universal_gguf CUDA: GDN layers require --cpu (mirror in progress)");
                }
                // Residual FIRST: post_attention_norm (below) normalizes this sum for the FFN block.
                cuda::add_residual_f32(g.x, g.delta, cfg_.residual_scale, cfg_.n_embd, g.stream);
            }

            // FFN / MoE
            if (ls.has_ffn) {
                const DevVec& nw = ls.has_ffn_norm ? lw.ffn_norm_w : lw.attn_norm_w;
                const DevVec& nb = ls.has_ffn_norm ? lw.ffn_norm_b : lw.attn_norm_b;
                if (ls.has_post_attn_norm && lw.post_attn_norm_w.d_ptr) {
                    apply_norm(cur_gpu, g.x, lw.post_attn_norm_w, {}, g.xn, cfg_.n_embd);
                } else {
                    const float* ffn_in = parallel_residual ? g.x_pre_block : g.x;
                    apply_norm(cur_gpu, ffn_in, nw, nb, g.xn, cfg_.n_embd);
                }
                if (ls.has_moe) {
                    run_moe_gpu(cur_gpu, ls, lw);
                } else {
                    run_dense_ffn_gpu(cur_gpu, ls, lw);
                }
                if (ls.has_post_ffn_norm && lw.post_ffn_norm_w.d_ptr) {
                    apply_norm(cur_gpu, g.delta, lw.post_ffn_norm_w, {}, g.delta, cfg_.n_embd);
                }
                cuda::add_residual_f32(g.x, g.delta, cfg_.residual_scale, cfg_.n_embd, g.stream);
            }
        }

        // 3. Final norm + LM head
        if (head_gpu_idx_ != cur_gpu) {
            transfer_x(cur_gpu, head_gpu_idx_);
            cur_gpu = head_gpu_idx_;
        }
        auto& hg = gpus_[static_cast<size_t>(cur_gpu)];
        ck(cudaSetDevice(hg.gpu_id), "head setDevice");
        apply_norm(cur_gpu, hg.x, out_norm_w_, out_norm_b_, hg.xn, cfg_.n_embd);
        run_gemv(cur_gpu, lm_head_, 0, hg.xn, hg.scratch_a, nullptr);
        if (cfg_.logit_scale != 1.0f) {
            cuda::scale_f32(hg.scratch_a, cfg_.logit_scale, cfg_.n_vocab, hg.stream);
        }
        if (cfg_.final_logit_softcap > 0.0f) {
            cuda::softcap_f32(hg.scratch_a, cfg_.final_logit_softcap, cfg_.n_vocab, hg.stream);
        }

        logits_out.resize(static_cast<size_t>(cfg_.n_vocab));
        ck(cudaMemcpyAsync(logits_out.data(), hg.scratch_a, static_cast<size_t>(cfg_.n_vocab) * sizeof(float),
                           cudaMemcpyDeviceToHost, hg.stream), "logits D2H");
        ck(cudaStreamSynchronize(hg.stream), "final sync");
    }

    void run_attention_gpu(size_t gpu_idx, const LayerSpec& ls, GpuLayer& lw, int64_t pos) {
        auto& g = gpus_[gpu_idx];
        const int64_t q_dim = ls.n_head * ls.head_dim_k;
        const int64_t k_dim = ls.n_head_kv * ls.head_dim_k;

        float* d_q = g.scratch_a;
        float* d_k = g.scratch_b;
        float* d_v = g.scratch_c;
        bool has_gate = false;

        if (ls.has_fused_qkv) {
            run_gemv(gpu_idx, lw.wqkv, 0, g.xn, g.scratch_a, lw.bqkv.d_ptr);
            d_q = g.scratch_a;
            d_k = g.scratch_a + q_dim;
            d_v = g.scratch_a + q_dim + k_dim;
        } else {
            if (ls.has_q_gate_interleaved) {
                run_gemv(gpu_idx, lw.wq, 0, g.xn, g.scratch_a, lw.bq.d_ptr);
                // De-interleave [h, 2*head_dim] -> q in scratch_a (first half via host/device copy) & gate in scratch_d
                std::vector<float> hqg(static_cast<size_t>(2 * q_dim));
                std::vector<float> hq(static_cast<size_t>(q_dim)), hgt(static_cast<size_t>(q_dim));
                ck(cudaMemcpyAsync(hqg.data(), g.scratch_a, hqg.size() * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "qg D2H");
                ck(cudaStreamSynchronize(g.stream), "qg sync");
                for (int64_t h = 0; h < ls.n_head; ++h) {
                    const float* s = hqg.data() + static_cast<size_t>(h * 2 * ls.head_dim_k);
                    std::memcpy(hq.data() + static_cast<size_t>(h * ls.head_dim_k), s, static_cast<size_t>(ls.head_dim_k) * sizeof(float));
                    std::memcpy(hgt.data() + static_cast<size_t>(h * ls.head_dim_k), s + ls.head_dim_k, static_cast<size_t>(ls.head_dim_k) * sizeof(float));
                }
                ck(cudaMemcpyAsync(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice, g.stream), "q H2D");
                ck(cudaMemcpyAsync(g.scratch_d, hgt.data(), hgt.size() * sizeof(float), cudaMemcpyHostToDevice, g.stream), "gate H2D");
                has_gate = true;
            } else {
                run_gemv(gpu_idx, lw.wq, 0, g.xn, d_q, lw.bq.d_ptr);
            }
            run_gemv(gpu_idx, lw.wk, 0, g.xn, d_k, lw.bk.d_ptr);
            run_gemv(gpu_idx, lw.wv, 0, g.xn, d_v, lw.bv.d_ptr);
            if (ls.has_attn_gate && lw.wgate.valid()) {
                run_gemv(gpu_idx, lw.wgate, 0, g.xn, g.scratch_d, nullptr);
                has_gate = true;
            }
        }

        if (ls.has_qk_norm) {
            const int add1 = cfg_.norm_add_one ? 1 : 0;
            cuda::rmsnorm_heads_f32(d_q, lw.q_norm_w.d_ptr, static_cast<int>(ls.n_head), static_cast<int>(ls.head_dim_k), cfg_.rms_eps, add1, g.stream);
            cuda::rmsnorm_heads_f32(d_k, lw.k_norm_w.d_ptr, static_cast<int>(ls.n_head_kv), static_cast<int>(ls.head_dim_k), cfg_.rms_eps, add1, g.stream);
        }

        const float rbase = (cfg_.arch == "gemma3" && ls.use_sliding_window) ? cfg_.rope_freq_base_local : cfg_.rope_freq_base;
        const int rdim = static_cast<int>(cfg_.rope_dim > 0 ? cfg_.rope_dim : ls.head_dim_k);
        const float* rfac = (gpu_idx == 0) ? rope_freq_factors_.d_ptr : nullptr;
        cuda::rope_f32(d_q, static_cast<int>(ls.n_head), static_cast<int>(ls.head_dim_k), rdim,
                       static_cast<int>(pos), rbase, cfg_.rope_freq_scale, cfg_.rope_neox ? 1 : 0, rfac,
                       cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx), g.stream);
        cuda::rope_f32(d_k, static_cast<int>(ls.n_head_kv), static_cast<int>(ls.head_dim_k), rdim,
                       static_cast<int>(pos), rbase, cfg_.rope_freq_scale, cfg_.rope_neox ? 1 : 0, rfac,
                       cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx), g.stream);

        cuda::kv_store_f16(d_k, d_v, lw.k_cache, lw.v_cache,
                           static_cast<int>(ls.n_head_kv), static_cast<int>(ls.head_dim_k), static_cast<int>(ls.head_dim_v),
                           static_cast<int>(max_ctx_), static_cast<int>(pos), g.stream);

        // Optional QSA Lightning Indexer sparse selection
        const int32_t* d_sel_ptr = nullptr;
        int n_sel = 0;
        if (ls.mixer == LayerMixer::QSA) {
            const int64_t r = ls.qsa_idx_block;
            const int64_t idim = ls.qsa_idx_dim;
            const int64_t inh = ls.qsa_idx_n_head;
            std::vector<float> h_iq(static_cast<size_t>(inh * idim));
            std::vector<float> h_ik(static_cast<size_t>(idim));
            // Compute idx_q and idx_k on GPU using scratch_b/c (K/V already saved to cache!)
            run_gemv(gpu_idx, lw.idx_q_proj, 0, g.xn, g.scratch_b, nullptr);
            run_gemv(gpu_idx, lw.idx_k_proj, 0, g.xn, g.scratch_c, nullptr);
            ck(cudaMemcpyAsync(h_iq.data(), g.scratch_b, h_iq.size() * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "iq D2H");
            ck(cudaMemcpyAsync(h_ik.data(), g.scratch_c, h_ik.size() * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "ik D2H");
            std::vector<float> h_iw;
            if (lw.idx_w_proj.valid()) {
                h_iw.resize(static_cast<size_t>(inh));
                run_gemv(gpu_idx, lw.idx_w_proj, 0, g.xn, g.scratch_b, nullptr);
                ck(cudaMemcpyAsync(h_iw.data(), g.scratch_b, h_iw.size() * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "iw D2H");
            }
            ck(cudaStreamSynchronize(g.stream), "qsa idx sync");

            const int64_t rem = pos % r;
            const int64_t blk_id = pos / r;
            const int idx_rdim = static_cast<int>(std::min<int64_t>(rdim, idim));
            if (rem < r - 1) {
                std::memcpy(lw.qsa_tail.data() + static_cast<size_t>(rem * idim), h_ik.data(), static_cast<size_t>(idim) * sizeof(float));
            } else {
                float* pooled = lw.qsa_pooled.data() + static_cast<size_t>(blk_id * idim);
                for (int64_t d = 0; d < idim; ++d) {
                    float s = h_ik[static_cast<size_t>(d)];
                    for (int64_t t = 0; t < r - 1; ++t) s += lw.qsa_tail[static_cast<size_t>(t * idim + d)];
                    pooled[d] = s / static_cast<float>(r);
                }
                if (!lw.idx_k_norm.empty()) strata_cpu_rmsnorm_f32(pooled, lw.idx_k_norm.data(), pooled, idim, cfg_.rms_eps, 0);
                strata_cpu_rope_f32(pooled, 1, static_cast<int>(idim), idx_rdim,
                                    static_cast<int>(blk_id * r), rbase, cfg_.rope_freq_scale, 1, nullptr,
                                    cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));
            }
            const int64_t n_kv = pos + 1;
            const int64_t width = std::min<int64_t>(n_kv, ls.qsa_idx_top_k + r - 1);
            if (width < n_kv) {
                if (!lw.idx_q_norm.empty()) {
                    for (int64_t ih = 0; ih < inh; ++ih) {
                        float* iqh = h_iq.data() + static_cast<size_t>(ih * idim);
                        strata_cpu_rmsnorm_f32(iqh, lw.idx_q_norm.data(), iqh, idim, cfg_.rms_eps, 0);
                    }
                }
                strata_cpu_rope_f32(h_iq.data(), static_cast<int>(inh), static_cast<int>(idim), idx_rdim,
                                    static_cast<int>(pos), rbase, cfg_.rope_freq_scale, 1, nullptr,
                                    cfg_.yarn_attn_factor, cfg_.yarn_beta_fast, cfg_.yarn_beta_slow, static_cast<int>(cfg_.yarn_orig_ctx));
                const int64_t n_complete = n_kv / r;
                std::vector<std::pair<float, int32_t>> scored;
                scored.reserve(static_cast<size_t>(n_kv));
                for (int64_t b = 0; b < n_complete; ++b) {
                    const float* kp = lw.qsa_pooled.data() + static_cast<size_t>(b * idim);
                    float sc = 0.0f;
                    for (int64_t ih = 0; ih < inh; ++ih) {
                        const float d = strata_cpu_dot_f32(h_iq.data() + static_cast<size_t>(ih * idim), kp, idim);
                        const float rval = (d > 0.0f) ? d : 0.0f;
                        sc += h_iw.empty() ? rval : (h_iw[static_cast<size_t>(ih)] * rval);
                    }
                    for (int64_t t = 0; t < r; ++t) scored.emplace_back(sc, static_cast<int32_t>(b * r + t));
                }
                for (int64_t t = n_complete * r; t < n_kv; ++t) scored.emplace_back(1e9f, static_cast<int32_t>(t));
                std::partial_sort(scored.begin(), scored.begin() + width, scored.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                std::vector<int32_t> sel(static_cast<size_t>(width));
                for (int64_t i = 0; i < width; ++i) sel[static_cast<size_t>(i)] = scored[static_cast<size_t>(i)].second;
                std::sort(sel.begin(), sel.end());
                ck(cudaMemcpyAsync(g.d_sel, sel.data(), sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "qsa sel H2D");
                d_sel_ptr = g.d_sel;
                n_sel = static_cast<int>(width);
            }
        }

        const int start_pos = (ls.use_sliding_window && cfg_.sliding_window > 0)
                                  ? static_cast<int>(std::max<int64_t>(0, pos - cfg_.sliding_window + 1))
                                  : 0;
        const float scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : (1.0f / std::sqrt(static_cast<float>(ls.head_dim_k)));

        cuda::gqa_attn_decode_f32(d_q, lw.k_cache, lw.v_cache, g.scratch_c, g.attn_scores,
                                  static_cast<int>(ls.n_head), static_cast<int>(ls.n_head_kv),
                                  static_cast<int>(ls.head_dim_k), static_cast<int>(ls.head_dim_v),
                                  static_cast<int>(max_ctx_), start_pos, static_cast<int>(pos + 1),
                                  scale, cfg_.attn_logit_softcap, d_sel_ptr, n_sel, g.stream);
        if (has_gate) {
            cuda::sigmoid_mul_f32(g.scratch_c, g.scratch_d, ls.n_head * ls.head_dim_v, g.stream);
        }
        run_gemv(gpu_idx, lw.wo, 0, g.scratch_c, g.delta, lw.bo.d_ptr);
    }

    void run_mamba2_gpu(size_t gpu_idx, const LayerSpec& ls, GpuLayer& lw) {
        auto& g = gpus_[gpu_idx];
        run_gemv(gpu_idx, lw.ssm_in, 0, g.xn, g.scratch_a, nullptr);
        cuda::mamba2_step_ex_f32(g.scratch_a, g.scratch_b, lw.conv_state,
                                 lw.ssm_conv_w.d_ptr, lw.ssm_conv_b.d_ptr,
                                 lw.ssm_a.d_ptr, lw.ssm_d.d_ptr, lw.ssm_dt_bias.d_ptr,
                                 lw.ssm_norm_w.d_ptr, lw.ssm_state, g.scratch_c,
                                 static_cast<int>(ls.ssm_d_inner), static_cast<int>(ls.ssm_d_state),
                                 static_cast<int>(ls.ssm_d_conv), static_cast<int>(ls.ssm_n_heads),
                                 static_cast<int>(ls.ssm_head_dim), static_cast<int>(ls.ssm_n_groups),
                                 cfg_.rms_eps, g.stream);
        run_gemv(gpu_idx, lw.ssm_out, 0, g.scratch_c, g.delta, nullptr);
    }

    void run_dense_ffn_gpu(size_t gpu_idx, const LayerSpec& ls, GpuLayer& lw) {
        auto& g = gpus_[gpu_idx];
        const int64_t n_ff = ls.n_ff;
        if (cfg_.use_gelu_plain && !lw.ffn_gate.valid()) {
            run_gemv(gpu_idx, lw.ffn_up, 0, g.xn, g.scratch_a, lw.ffn_up_b.d_ptr);
            cuda::gelu_plain_f32(g.scratch_a, g.scratch_c, n_ff, g.stream);
        } else if (ls.has_fused_gate_up) {
            run_gemv(gpu_idx, lw.ffn_up, 0, g.xn, g.scratch_a, lw.ffn_up_b.d_ptr);
            if (cfg_.use_geglu) cuda::gelu_mul_f32(g.scratch_a, g.scratch_a + n_ff, g.scratch_c, n_ff, g.stream);
            else                cuda::silu_mul_f32(g.scratch_a, g.scratch_a + n_ff, g.scratch_c, n_ff, g.stream);
        } else {
            run_gemv(gpu_idx, lw.ffn_gate, 0, g.xn, g.scratch_a, lw.ffn_gate_b.d_ptr);
            run_gemv(gpu_idx, lw.ffn_up,   0, g.xn, g.scratch_b, lw.ffn_up_b.d_ptr);
            if (cfg_.use_geglu) cuda::gelu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
            else                cuda::silu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
        }
        run_gemv(gpu_idx, lw.ffn_down, 0, g.scratch_c, g.delta, lw.ffn_down_b.d_ptr);
    }

    void run_moe_gpu(size_t gpu_idx, const LayerSpec& ls, GpuLayer& lw) {
        auto& g = gpus_[gpu_idx];
        const int64_t ne = cfg_.n_expert;
        const int64_t k = std::min<int64_t>(cfg_.n_expert_used, ne);
        run_gemv(gpu_idx, lw.moe_router, 0, g.xn, g.scratch_a, lw.moe_router_b.d_ptr);

        std::vector<float> rlogits(static_cast<size_t>(ne));
        ck(cudaMemcpyAsync(rlogits.data(), g.scratch_a, rlogits.size() * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "router D2H");
        ck(cudaStreamSynchronize(g.stream), "router sync");

        if (cfg_.moe_sigmoid_gate) {
            for (float& v : rlogits) v = 1.0f / (1.0f + std::exp(-v));
        } else {
            strata_cpu_softmax_f32(rlogits.data(), ne);
        }
        std::vector<int64_t> idx(static_cast<size_t>(ne));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int64_t a, int64_t b) { return rlogits[static_cast<size_t>(a)] > rlogits[static_cast<size_t>(b)]; });

        std::vector<float> weights(static_cast<size_t>(k));
        float wsum = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            weights[static_cast<size_t>(i)] = rlogits[static_cast<size_t>(idx[static_cast<size_t>(i)])];
            wsum += weights[static_cast<size_t>(i)];
        }
        if (cfg_.norm_topk_prob && wsum > 0.0f) {
            for (float& w : weights) w = (w / wsum) * cfg_.moe_weights_scale;
        }

        ck(cudaMemsetAsync(g.delta, 0, static_cast<size_t>(cfg_.n_embd) * sizeof(float), g.stream), "zero moe delta");
        const int64_t n_ff = ls.n_ff;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = idx[static_cast<size_t>(i)];
            const float w = weights[static_cast<size_t>(i)];
            if (lw.gate_exps.valid()) {
                run_gemv(gpu_idx, lw.gate_exps, e, g.xn, g.scratch_a, nullptr);
                run_gemv(gpu_idx, lw.up_exps,   e, g.xn, g.scratch_b, nullptr);
                if (cfg_.use_geglu) cuda::gelu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
                else                cuda::silu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
                run_gemv(gpu_idx, lw.down_exps, e, g.scratch_c, g.scratch_d, nullptr);
            } else {
                run_gemv(gpu_idx, lw.exp_gate[static_cast<size_t>(e)], 0, g.xn, g.scratch_a, nullptr);
                run_gemv(gpu_idx, lw.exp_up[static_cast<size_t>(e)],   0, g.xn, g.scratch_b, nullptr);
                if (cfg_.use_geglu) cuda::gelu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
                else                cuda::silu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, n_ff, g.stream);
                run_gemv(gpu_idx, lw.exp_down[static_cast<size_t>(e)], 0, g.scratch_c, g.scratch_d, nullptr);
            }
            cuda::add_residual_f32(g.delta, g.scratch_d, w, cfg_.n_embd, g.stream);
        }

        if (ls.has_shared_expert && lw.shexp_gate.valid() && lw.shexp_down.valid()) {
            const int64_t sff = lw.shexp_gate.rows;
            run_gemv(gpu_idx, lw.shexp_gate, 0, g.xn, g.scratch_a, nullptr);
            run_gemv(gpu_idx, lw.shexp_up,   0, g.xn, g.scratch_b, nullptr);
            if (cfg_.use_geglu) cuda::gelu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, sff, g.stream);
            else                cuda::silu_mul_f32(g.scratch_a, g.scratch_b, g.scratch_c, sff, g.stream);
            run_gemv(gpu_idx, lw.shexp_down, 0, g.scratch_c, g.scratch_d, nullptr);
            float sscale = 1.0f;
            if (lw.shexp_gate_inp.valid()) {
                run_gemv(gpu_idx, lw.shexp_gate_inp, 0, g.xn, g.scratch_a, nullptr);
                float gv = 0.0f;
                ck(cudaMemcpyAsync(&gv, g.scratch_a, sizeof(float), cudaMemcpyDeviceToHost, g.stream), "shgate D2H");
                ck(cudaStreamSynchronize(g.stream), "shgate sync");
                sscale = 1.0f / (1.0f + std::exp(-gv));
            }
            cuda::add_residual_f32(g.delta, g.scratch_d, sscale, cfg_.n_embd, g.stream);
        }
    }

    std::string summary() const {
        std::ostringstream os;
        os << "GPUs=" << gpus_.size() << " [";
        for (size_t i = 0; i < gpus_.size(); ++i) {
            if (i) os << ", ";
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, gpus_[i].gpu_id);
            os << gpus_[i].gpu_id << ":" << prop.name << " ("
               << (gpus_[i].vram_used >> 20) << " MiB)";
        }
        os << "], resident_tensors=" << resident_tensors_ << ", streamed_tensors=" << streamed_tensors_;
        return os.str();
    }
};

GpuUniversalRunner::GpuUniversalRunner(const GgufModel& model, const ModelConfig& cfg,
                                       int64_t max_ctx, const std::vector<int>& gpu_ids)
    : impl_(std::make_unique<Impl>(model, cfg, max_ctx, gpu_ids)) {}

GpuUniversalRunner::~GpuUniversalRunner() = default;

void GpuUniversalRunner::reset_state() { impl_->reset_state(); }

void GpuUniversalRunner::forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out) {
    impl_->forward_token(token_id, pos, logits_out);
}

std::string GpuUniversalRunner::summary() const { return impl_->summary(); }

}  // namespace strata::universal
