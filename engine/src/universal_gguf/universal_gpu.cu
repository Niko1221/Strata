// engine/src/universal_gguf/universal_gpu.cu
// Pure-native CUDA 13.5 (sm_86;sm_120, C++20) Multi-GPU + VRAM/RAM Hybrid Universal GGUF Runner.
// Supports ALL 27 GGUF quant formats (GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0, TQ2_0,
// legacy, F32/F16/BF16), Dense & MoE Transformers, QSA Query-Sparse Attention, Mamba-2 SSD,
// and Hybrid Mamba-2+Attention models. ZERO llama.cpp dependencies.

#include "universal_gpu.hpp"
#include "universal_cpu_isa.h"
#include "universal_quant_cuda.cuh"
#include "universal_mla_cuda.cuh"
#include "strata/kernels/qsa_indexer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <future>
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
    float* cycle_base = nullptr;   // glm-loop: residual stream snapshot at the loop gate
    float* scratch_a = nullptr; // large scratch for QKV / gate / zxbcdt / logits
    float* scratch_b = nullptr; // up / K / xbc_act
    float* scratch_c = nullptr; // V / act / attn_out
    float* scratch_d = nullptr; // attn_gate / eout
    float* attn_scores = nullptr; // [max_n_head * max_ctx]
    int32_t* d_sel = nullptr;   // QSA selected indices [max_ctx]
    int32_t* d_mla_sel = nullptr; // glm-loop: DSA top-k selection [idx_top_k]
    float* mla_scores = nullptr;  // glm-loop: per-head attention scores [n_head*(topk+swa+8)]
    float* d_beta = nullptr;      // glm-loop: gate beta scalar (device)
    float* ple_vec = nullptr;     // n-gram (PLE/Engram) vector for this token [n_embd]
    // dedicated glm-loop scratch (small, per GPU)
    float* m_qr = nullptr;    // [mla_q_lora]
    float* m_qb = nullptr;    // [n_head * qk_head]
    float* m_qcur = nullptr;  // [n_head * (kv_lora + rope)]
    float* m_abs = nullptr;   // [n_head * kv_lora]
    float* m_c = nullptr;     // [n_head * kv_lora]
    float* m_out = nullptr;   // [n_head * v_head]
    float* m_kv = nullptr;    // [kv_lora + rope]
    float* m_idxq = nullptr;  // [idx_heads * idx_dim]
    float* m_idxk = nullptr;  // [idx_dim] (also the store scratch)
    float* m_idxw = nullptr;  // [idx_heads]
    float* m_ones = nullptr;  // [n_embd] ones, for the weightless loop-gate norm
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

    // glm-loop absorbed MLA (GLM-5.x): K-only cache (latent + rope), DSA indexer caches
    DevTensor wq_a, wq_b, wkv_a_mqa, w_k_b, w_v_b;
    DevVec q_a_norm_w, kv_a_norm_w;
    DevTensor idx_qb, idx_k, idx_w;
    DevVec idx_kn_w, idx_kn_b;      // indexer k norm (weight + bias)
    __half* mla_k_cache = nullptr;  // [max_ctx][kv_lora + rope] fp16
    __half* win_cache = nullptr;    // loop second pass: ring of `swa` rows [kv_lora + rope]
    __half* idx_cache = nullptr;    // DSA indexer k rows [max_ctx][idx_dim] (full layers only)
    int32_t* d_loop_sel = nullptr;  // top-k indices captured from pass 1 (looped layers)
    int loop_sel_count = 0;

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

    // n-gram (PLE / Engram) sidecar, attached when a table is available
    const bool optimize_glm54_;
    std::shared_ptr<PleSidecar> ple_;
    std::future<std::vector<float>> next_ple_;
    int32_t next_ple_token_ = -1;
    int64_t next_ple_pos_ = -1;
    std::vector<int32_t> ple_hist_;       // token history for the hash (n-gram window)
    std::vector<float> ple_gather_;       // host gather output (n_embd)
    std::vector<float> ple_row_buf_;      // one row scratch (head_dim)
    std::vector<uint64_t> ple_rows_;      // per-head row indices

    // glm-loop (GLM-5.x) state —gate weights live on every GPU (a few KiB each)
    std::vector<DevVec> loop_gate_w_[2];
    float loop_gate_b_[2] = {0.0f, 0.0f};
    float loop_beta_[2] = {1.0f, 1.0f};
    int64_t mla_row_ = 0;   // kv_lora_rank + rope_dim (K-cache row width)
    int64_t swa_cap_ = 0;   // second-pass window capacity (ring)

    void attach_ple(std::shared_ptr<PleSidecar> ple) {
        if (!ple || !ple->valid() || !ple->fits(cfg_.n_embd)) return;
        next_ple_ = {};
        ple_ = std::move(ple);
        for (size_t i = 0; i < gpus_.size(); ++i) {
            gpus_[i].ple_vec = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
        }
        ple_gather_.assign(static_cast<size_t>(cfg_.n_embd), 0.0f);
        ple_rows_.resize(static_cast<size_t>(ple_->heads()));
    }

    Impl(const GgufModel& model, const ModelConfig& cfg, int64_t max_ctx, const std::vector<int>& gpu_ids, bool optimize_glm54)
        : model_(model), cfg_(cfg), max_ctx_(max_ctx), optimize_glm54_(optimize_glm54 && cfg.is_mla) {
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

        // glm-loop MLA scratch: absorbed q, Qcur, weighted-latent c, per-head score rows
        int64_t mla_scratch = 0;
        int64_t mla_scores_n = 0;
        if (cfg_.is_mla) {
            const int64_t qk_head = cfg_.mla_qk_nope + cfg_.mla_rope;
            mla_row_ = cfg_.mla_kv_lora + cfg_.mla_rope;
            swa_cap_ = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 128;
            mla_scratch = std::max<int64_t>(
                mla_scratch, cfg_.n_head * qk_head);                       // q_b output
            mla_scratch = std::max<int64_t>(mla_scratch, cfg_.n_head * mla_row_); // Qcur
            mla_scratch = std::max<int64_t>(mla_scratch, cfg_.n_head * cfg_.mla_kv_lora); // absorbed / c
            mla_scratch = std::max<int64_t>(mla_scratch, cfg_.n_head * cfg_.mla_v_head);  // attn out
            mla_scratch = std::max<int64_t>(mla_scratch, cfg_.idx_heads * cfg_.idx_dim);  // indexer q
            mla_scores_n = cfg_.n_head * (cfg_.idx_top_k + swa_cap_ + 8);
        }

        for (size_t i = 0; i < gpus_.size(); ++i) {
            auto& g = gpus_[i];
            g.x           = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.xn          = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.x_pre_block = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.delta       = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            g.scratch_a   = alloc_dev<float>(i, static_cast<size_t>(std::max(scratch_a_n, mla_scratch)));
            g.scratch_b   = alloc_dev<float>(i, static_cast<size_t>(std::max(scratch_b_n, mla_scratch)));
            g.scratch_c   = alloc_dev<float>(i, static_cast<size_t>(std::max(scratch_c_n, mla_scratch)));
            g.scratch_d   = alloc_dev<float>(i, static_cast<size_t>(std::max<int64_t>(max_q, cfg_.n_embd)));
            g.attn_scores = alloc_dev<float>(i, static_cast<size_t>(max_head * max_ctx_));
            g.d_sel       = alloc_dev<int32_t>(i, static_cast<size_t>(max_ctx_));
            if (cfg_.is_mla) {
                const int64_t qk_head = cfg_.mla_qk_nope + cfg_.mla_rope;
                g.d_mla_sel   = alloc_dev<int32_t>(i, static_cast<size_t>(cfg_.idx_top_k + 8));
                g.mla_scores  = alloc_dev<float>(i, static_cast<size_t>(mla_scores_n));
                g.d_beta      = alloc_dev<float>(i, 1);
                g.cycle_base  = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
                g.m_qr        = alloc_dev<float>(i, static_cast<size_t>(cfg_.mla_q_lora));
                g.m_qb        = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_head * qk_head));
                g.m_qcur      = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_head * mla_row_));
                g.m_abs       = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_head * cfg_.mla_kv_lora));
                g.m_c         = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_head * cfg_.mla_kv_lora));
                g.m_out       = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_head * cfg_.mla_v_head));
                g.m_kv        = alloc_dev<float>(i, static_cast<size_t>(mla_row_));
                g.m_idxq      = alloc_dev<float>(i, static_cast<size_t>(cfg_.idx_heads * cfg_.idx_dim));
                g.m_idxk      = alloc_dev<float>(i, static_cast<size_t>(cfg_.idx_dim));
                g.m_idxw      = alloc_dev<float>(i, static_cast<size_t>(cfg_.idx_heads));
                g.m_ones      = alloc_dev<float>(i, static_cast<size_t>(cfg_.n_embd));
            }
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

        // glm-loop gates: tiny per-channel ternary weights; keep a copy on every GPU
        if (cfg_.is_mla) {
            for (int c = 0; c < 2; ++c) {
                loop_gate_w_[c].resize(gpus_.size());
                for (size_t i = 0; i < gpus_.size(); ++i) {
                    loop_gate_w_[c][i] = load_vec(i, "loop_gate_" + std::to_string(c) + ".weight");
                }
                const std::string bk = "loop_gate_" + std::to_string(c) + ".bias";
                size_t shard = 0;
                if (const TensorInfo* t = model_.find(bk, &shard)) {
                    std::vector<float> hv = read_host_vec(bk);
                    if (!hv.empty()) loop_gate_b_[c] = hv[0];
                }
            }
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
        for (size_t i = 0; i < gpus_.size(); ++i) {
            if (gpus_[i].m_ones) {
                std::vector<float> ones(static_cast<size_t>(cfg_.n_embd), 1.0f);
                ck(cudaSetDevice(gpus_[i].gpu_id), "ones setDevice");
                ck(cudaMemcpy(gpus_[i].m_ones, ones.data(), ones.size() * sizeof(float),
                              cudaMemcpyHostToDevice), "ones H2D");
                if (optimize_glm54_) {
                    // The non-MLA QSA scratch is unused by GLM. Both passes can share
                    // an immutable identity selection until the context exceeds top-k.
                    std::vector<int32_t> prefix(static_cast<size_t>(std::min(max_ctx_, cfg_.idx_top_k)));
                    std::iota(prefix.begin(), prefix.end(), 0);
                    ck(cudaMemcpy(gpus_[i].d_sel, prefix.data(), prefix.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice), "GLM prefix H2D");
                }
            }
        }
        // Only spend spare VRAM after KV, workspaces, stream buffers and the LM head
        // have been allocated. The n-gram table stays file-backed. Loop experts are
        // visited twice, so prefer them over the single-pass layers.
        if (optimize_glm54_) {
            for (bool loop : {true, false}) {
                for (int64_t i = 0; i < cfg_.n_layers; ++i) {
                    if ((i >= cfg_.loop_start && i < cfg_.loop_end) != loop) continue;
                    auto& layer = layers_[static_cast<size_t>(i)];
                    for (auto* expert : {&layer.gate_exps, &layer.up_exps, &layer.down_exps}) {
                        if (expert->valid() && !expert->d_ptr && try_resident(layer.gpu_idx, *expert)) {
                            --streamed_tensors_;
                        }
                    }
                }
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
        if (t->shape.size() >= 3) {
            // GGUF writes trailing 1s (e.g. [192, 512, 64, 1]): rows = ne1, slices = the rest.
            dt.rows = static_cast<int64_t>(t->shape[1]);
            dt.n_slices = 1;
            for (size_t i = 2; i < t->shape.size(); ++i) dt.n_slices *= static_cast<int64_t>(t->shape[i]);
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

        if (!prefer_resident || !try_resident(gpu_idx, dt)) ++streamed_tensors_;
        return dt;
    }

    bool try_resident(size_t gpu_idx, DevTensor& dt) {
        auto& g = gpus_[gpu_idx];
        if (!dt.bytes || g.vram_used >= g.vram_budget || dt.bytes > g.vram_budget - g.vram_used) return false;
        ck(cudaSetDevice(g.gpu_id), "load_tensor setDevice");
        void* p = nullptr;
        const auto status = cudaMalloc(&p, dt.bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();  // This optional upload can fall back to streamed slices.
            return false;
        }
        ck(status, "allocate resident tensor");
        owned_allocs_.push_back(p);
        owned_alloc_gpus_.push_back(g.gpu_id);
        ck(cudaMemcpy(p, dt.h_ptr, dt.bytes, cudaMemcpyHostToDevice), "upload tensor");
        dt.d_ptr = p;
        g.vram_used += dt.bytes;
        ++resident_tensors_;
        return true;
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

    bool phys_is_looped(int64_t l) const {
        return cfg_.is_mla && l >= cfg_.loop_start && l < cfg_.loop_end;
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
            if (cfg_.is_mla) {
                // glm-loop absorbed MLA (GLM-5.x)
                lw.wq_a       = load_tensor(gpu_idx, lp + "attn_q_a.weight", true);
                lw.q_a_norm_w = load_vec(gpu_idx, lp + "attn_q_a_norm.weight");
                lw.wq_b       = load_tensor(gpu_idx, lp + "attn_q_b.weight", true);
                lw.wkv_a_mqa  = load_tensor(gpu_idx, lp + "attn_kv_a_mqa.weight", true);
                lw.kv_a_norm_w = load_vec(gpu_idx, lp + "attn_kv_a_norm.weight");
                lw.w_k_b      = load_tensor(gpu_idx, lp + "attn_k_b.weight", true);
                lw.w_v_b      = load_tensor(gpu_idx, lp + "attn_v_b.weight", true);
                lw.wo         = load_tensor(gpu_idx, lp + "attn_output.weight", true);
                lw.mla_k_cache = alloc_dev<__half>(
                    gpu_idx, static_cast<size_t>(max_ctx_ * mla_row_));
                if (phys_is_looped(l)) {
                    lw.win_cache = alloc_dev<__half>(
                        gpu_idx, static_cast<size_t>(swa_cap_ * mla_row_));
                    lw.d_loop_sel = alloc_dev<int32_t>(gpu_idx, static_cast<size_t>(cfg_.idx_top_k + 8));
                }
                if (cfg_.indexer_full[static_cast<size_t>(l)]) {
                    lw.idx_qb = load_tensor(gpu_idx, lp + "indexer.attn_q_b.weight", true);
                    lw.idx_k  = load_tensor(gpu_idx, lp + "indexer.attn_k.weight", true);
                    lw.idx_w  = load_tensor(gpu_idx, lp + "indexer.proj.weight", true);
                    lw.idx_kn_w = load_vec(gpu_idx, lp + "indexer.k_norm.weight");
                    lw.idx_kn_b = load_vec(gpu_idx, lp + "indexer.k_norm.bias");
                    lw.idx_cache = alloc_dev<__half>(
                        gpu_idx, static_cast<size_t>(max_ctx_ * cfg_.idx_dim));
                }
            } else {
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
            }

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
            if (!lw.moe_router_b.d_ptr) lw.moe_router_b = load_vec(gpu_idx, lp + "exp_probs_b.bias");
            // Defer MLA experts until all mandatory allocations have been made.
            const bool experts_resident = !cfg_.is_mla;
            lw.gate_exps    = load_tensor(gpu_idx, lp + "ffn_gate_exps.weight", experts_resident);
            lw.up_exps      = load_tensor(gpu_idx, lp + "ffn_up_exps.weight", experts_resident);
            lw.down_exps    = load_tensor(gpu_idx, lp + "ffn_down_exps.weight", experts_resident);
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
            if (lw.mla_k_cache) {
                ck(cudaMemsetAsync(lw.mla_k_cache, 0, static_cast<size_t>(max_ctx_ * mla_row_) * sizeof(__half), g.stream), "zero mla k_cache");
            }
            if (lw.win_cache) {
                ck(cudaMemsetAsync(lw.win_cache, 0, static_cast<size_t>(swa_cap_ * mla_row_) * sizeof(__half), g.stream), "zero mla window cache");
            }
            if (lw.idx_cache) {
                ck(cudaMemsetAsync(lw.idx_cache, 0, static_cast<size_t>(max_ctx_ * cfg_.idx_dim) * sizeof(__half), g.stream), "zero indexer cache");
            }
            lw.loop_sel_count = 0;
            std::fill(lw.qsa_tail.begin(), lw.qsa_tail.end(), 0.0f);
            std::fill(lw.qsa_pooled.begin(), lw.qsa_pooled.end(), 0.0f);
        }
        next_ple_ = {};
        ple_hist_.clear();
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
#ifdef _WIN32
            // The mmapped shards fault in 4 KiB pages; a streamed slice touched through the
            // page fault handler crawls at ~tens of MB/s. PrefetchVirtualMemory brings the
            // whole slice in with large reads first (measured: the single biggest win of the
            // expert-streaming path on NVMe).
            static const bool s_prefetch = [] {
                char b[8] = {};
                size_t sz = 0;
                getenv_s(&sz, b, sizeof(b), "STRATA_NO_MMAP_PREFETCH");
                return !(sz > 0 && b[0] == '1');
            }();
            if (s_prefetch) {
                WIN32_MEMORY_RANGE_ENTRY e;
                e.VirtualAddress = const_cast<uint8_t*>(hsrc);
                e.NumberOfBytes = W.slice_bytes;
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
            }
#endif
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

    // Debug trace (STRATA_GLM54_TRACE=1): per-visit checksums to localize divergences.
    void trace_vec(const char* tag, int visit, int phys, bool second, const float* d_x, int n) {
        std::vector<float> h(static_cast<size_t>(n));
        auto& g = gpus_[static_cast<size_t>(g_trace_gpu)];
        ck(cudaMemcpy(h.data(), d_x, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost), "trace D2H");
        double sum = 0.0;
        float mx = 0.0f;
        for (float v : h) { sum += static_cast<double>(v); mx = std::fmax(mx, std::fabs(v)); }
        std::fprintf(stderr, "TRACE %s visit=%d phys=%d second=%d sum=%.8e max=%.8e\n",
                     tag, visit, phys, second ? 1 : 0, sum, mx);
    }
    int g_trace_gpu = 0;
    bool trace_enabled_ = false;
    int pos_ = 0;      // current token position (trace context for shared helpers)
    int phys_ = 0;     // current physical block (trace context)

    // ------------------------------------------------------------------
    // glm-loop (GLM-5.x) forward: 106 visits over 78 physical blocks.
    //   visits 0..53          physical blocks 0..53 (loop region 26..53, pass 1)
    //   visits 54..81         second pass of blocks 26..53 (own SWA window cache,
    //                         attention = pass-1 indexed rows + the window)
    //   visits 82..105        physical blocks 54..77
    // Loop gates: beta_c = sigmoid(gate_c . rms_norm(x, FLT_EPS) + b_c) applied at the
    // end of each loop cycle as x = cycle_input + (x - cycle_input) * beta_c.
    // Research guards default ON (STRATA_HP_RESIDUAL=0 / STRATA_HP_LIGHTCONE=0 to disable):
    // the mHC soft-clamp residual guard (bit-identical for |x| <= 32768) runs after every
    // block, and the Light-Cone score guard watches the DSA top-k selection.
    // ------------------------------------------------------------------
    static bool hp_residual_on() {
        const char* v = std::getenv("STRATA_HP_RESIDUAL");
        return !(v && (v[0] == '0'));
    }
    static bool hp_lightcone_on() {
        const char* v = std::getenv("STRATA_HP_LIGHTCONE");
        return !(v && (v[0] == '0'));
    }
    void forward_glm54(int32_t token_id, int cur_gpu, int64_t pos, std::vector<float>& logits_out, int32_t next_token_hint, bool need_logits) {
        static const bool s_trace = [] {
            const char* trace = std::getenv("STRATA_GLM54_TRACE");
            return trace && trace[0] == '1';
        }();
        trace_enabled_ = s_trace;
        g_trace_gpu = cur_gpu;

        // n-gram (PLE/Engram) gather for this token, uploaded to every GPU
        if (ple_ && ple_->valid()) {
            if (static_cast<int64_t>(ple_hist_.size()) <= pos) {
                ple_hist_.resize(static_cast<size_t>(pos) + 1, -1);
            }
            ple_hist_[static_cast<size_t>(pos)] = token_id;
            bool gathered;
            if (next_ple_.valid() && pos == next_ple_pos_ && token_id == next_ple_token_) {
                ple_gather_ = next_ple_.get();
                gathered = !ple_gather_.empty();
            } else {
                next_ple_ = {};
                ple_->row_indices(ple_hist_.data(), pos, token_id, ple_rows_.data());
                gathered = ple_->gather(ple_rows_.data(), ple_gather_, ple_row_buf_);
            }
            // A decode hint can be wrong. Only reuse rows at the exact position and token above.
            if (optimize_glm54_ && next_token_hint >= 0 && pos + 1 < max_ctx_) {
                ple_->row_indices(ple_hist_.data(), pos + 1, next_token_hint, ple_rows_.data());
                next_ple_pos_ = pos + 1;
                next_ple_token_ = next_token_hint;
                next_ple_ = std::async(std::launch::async, [table = ple_, rows = ple_rows_] {
                    std::vector<float> values, scratch;
                    if (!table->gather(rows.data(), values, scratch)) values.clear();
                    return values;
                });
            }
            if (gathered) {
                for (auto& gw : gpus_) {
                    ck(cudaMemcpyAsync(gw.ple_vec, ple_gather_.data(),
                                       static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                                       cudaMemcpyHostToDevice, gw.stream), "ple H2D");
                }
            } else {
                for (auto& gw : gpus_) {
                    ck(cudaMemsetAsync(gw.ple_vec, 0, static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                                       gw.stream), "ple zero");
                }
            }
        }
        if (s_trace) {
            ck(cudaSetDevice(gpus_[0].gpu_id), "trace setDevice");
            ck(cudaStreamSynchronize(gpus_[0].stream), "trace sync");
            trace_vec("emb", -1, -1, false, gpus_[0].x, static_cast<int>(cfg_.n_embd));
        }
        const int64_t start = cfg_.loop_start;
        const int64_t end = cfg_.loop_end;
        const int64_t width = end - start;
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.mla_qk_nope + cfg_.mla_rope));

        // DSA selection state shared by the pass-1 chain ("shared" layers reuse the
        // previous full indexer layer's top-k, exactly like the reference graph).
        int prev_sel_count = 0;
        int prev_sel_gpu = -1;

        for (int64_t visit = 0; visit < cfg_.n_visits; ++visit) {
            const bool second = visit >= end && visit < end + width;
            const int64_t phys = second ? (visit - width) : (visit < end ? visit : visit - width);
            GpuLayer& lw = layers_[static_cast<size_t>(phys)];
            if (lw.gpu_idx != cur_gpu) {
                transfer_x(cur_gpu, lw.gpu_idx);
                cur_gpu = lw.gpu_idx;
            }
            auto& g = gpus_[static_cast<size_t>(cur_gpu)];
            ck(cudaSetDevice(g.gpu_id), "glm54 layer setDevice");

            // n-gram (PLE/Engram) per-layer token embedding: added to the residual stream
            // at the entry of every enabled physical block (first pass only), BEFORE the
            // loop gate reads the stream.
            if (ple_ && ple_->valid() && !second && ple_->layer_enabled(phys)) {
                // PleSidecar::gather already applied the table scale.
                cuda::add_residual_f32(g.x, g.ple_vec, 1.0f, cfg_.n_embd, g.stream);
            }

            // loop-region gate (at the entry of each cycle, on the residual stream).
            // The reference normalizes WITHOUT the weight (torch rms_norm default) and the
            // gate weight only enters the dot product afterwards.
            if (visit == start || visit == end) {
                const int cycle = (visit == end) ? 1 : 0;
                ck(cudaMemcpyAsync(g.cycle_base, g.x, static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, g.stream), "cycle snapshot");
                cuda::rmsnorm_f32(g.x, g.m_ones, g.xn, cfg_.n_embd, cfg_.loop_gate_eps, 0, g.stream);
                cuda::gate_beta_f32(g.xn, loop_gate_w_[cycle][static_cast<size_t>(cur_gpu)].d_ptr,
                                    loop_gate_b_[cycle], cfg_.n_embd, g.d_beta, g.stream);
                float hb = 0.0f;
                ck(cudaMemcpyAsync(&hb, g.d_beta, sizeof(float), cudaMemcpyDeviceToHost, g.stream),
                   "gate beta D2H");
                ck(cudaStreamSynchronize(g.stream), "gate beta sync");
                loop_beta_[cycle] = hb;
            }

            run_mla_visit(static_cast<size_t>(cur_gpu), static_cast<int>(phys), second,
                          static_cast<int>(pos), kq_scale, prev_sel_count, prev_sel_gpu);


            // FFN (dense lead blocks, then sigmoid-MoE + shared expert on every later block)
            const auto& ls = cfg_.layers[static_cast<size_t>(phys)];
            cuda::add_residual_f32(g.x, g.delta, 1.0f, cfg_.n_embd, g.stream);
            apply_norm(cur_gpu, g.x, lw.ffn_norm_w, lw.ffn_norm_b, g.xn, cfg_.n_embd);
            if (ls.has_moe) {
                run_moe_gpu(static_cast<size_t>(cur_gpu), ls, lw);
            } else {
                run_dense_ffn_gpu(static_cast<size_t>(cur_gpu), ls, lw);
            }
            cuda::add_residual_f32(g.x, g.delta, 1.0f, cfg_.n_embd, g.stream);

            // close the cycle with the gated residual mix
            if (visit + 1 == end || visit + 1 == end + width) {
                const int cycle = (visit + 1 == end) ? 0 : 1;
                // A loop can straddle the layer split. The entry device owns the
                // snapshot and has synchronized it before transferring the residual.
                const auto& entry = gpus_[layers_[start].gpu_idx];
                if (entry.gpu_id != g.gpu_id) {
                    ck(cudaMemcpyPeerAsync(g.cycle_base, g.gpu_id, entry.cycle_base, entry.gpu_id,
                                           static_cast<size_t>(cfg_.n_embd) * sizeof(float), g.stream),
                       "cycle snapshot peer copy");
                }
                cuda::gate_mix_f32(g.x, g.cycle_base, loop_beta_[cycle], cfg_.n_embd, g.stream);
            }
            // Hakua mHC residual guard (default ON, bit-identical in the normal range)
            if (hp_residual_on()) {
                cuda::hp_sanitize_f32(g.x, cfg_.n_embd, 0, g.stream);
            }
            if (s_trace) {
                ck(cudaSetDevice(g.gpu_id), "trace setDevice");
                ck(cudaStreamSynchronize(g.stream), "trace sync");
                trace_vec("visit-end", static_cast<int>(visit), static_cast<int>(phys), second,
                          g.x, static_cast<int>(cfg_.n_embd));
                if (visit == start || visit == end) {
                    std::fprintf(stderr, "TRACE beta[%d]=%.8e\n",
                                 (visit == end) ? 1 : 0, loop_beta_[(visit == end) ? 1 : 0]);
                }
                if (second) {
                    GpuLayer& lw2 = layers_[static_cast<size_t>(phys)];
                    std::fprintf(stderr, "TRACE nsel phys=%d count=%d\n", static_cast<int>(phys),
                                 lw2.loop_sel_count);
                }
            }
        }

        // Earlier prompt tokens only populate state. Preserve the completion boundary
        // for host staging buffers and the next token on the first device.
        auto& hg = gpus_[static_cast<size_t>(cur_gpu)];
        ck(cudaSetDevice(hg.gpu_id), "glm54 head setDevice");
        if (optimize_glm54_ && !need_logits) {
            ck(cudaStreamSynchronize(hg.stream), "glm54 prefill sync");
            logits_out.clear();
            return;
        }
        apply_norm(cur_gpu, hg.x, out_norm_w_, out_norm_b_, hg.xn, cfg_.n_embd);
        run_gemv(static_cast<size_t>(cur_gpu), lm_head_, 0, hg.xn, hg.scratch_a, nullptr);
        logits_out.resize(static_cast<size_t>(cfg_.n_vocab));
        ck(cudaMemcpyAsync(logits_out.data(), hg.scratch_a, static_cast<size_t>(cfg_.n_vocab) * sizeof(float),
                           cudaMemcpyDeviceToHost, hg.stream), "logits D2H");
        ck(cudaStreamSynchronize(hg.stream), "glm54 final sync");
    }

    void run_mla_visit(size_t gpu_idx, int phys, bool second, int pos, float kq_scale,
                       int& prev_sel_count, int& prev_sel_gpu) {
        auto& g = gpus_[gpu_idx];
        GpuLayer& lw = layers_[static_cast<size_t>(phys)];
        pos_ = pos;
        phys_ = phys;
        const float rbase = cfg_.rope_freq_base;
        const float rscale = cfg_.rope_freq_scale;
        const int kv_lora = static_cast<int>(cfg_.mla_kv_lora);
        const int nope = static_cast<int>(cfg_.mla_qk_nope);
        const int rope_dim = static_cast<int>(cfg_.mla_rope);
        const int qk_head = nope + rope_dim;
        const int n_head = static_cast<int>(cfg_.n_head);
        const int row_width = kv_lora + rope_dim;

        // --- attention norm + q path ---
        apply_norm(gpu_idx, g.x, lw.attn_norm_w, lw.attn_norm_b, g.xn, cfg_.n_embd);
        run_gemv(gpu_idx, lw.wq_a, 0, g.xn, g.m_qr, nullptr);
        cuda::rmsnorm_f32(g.m_qr, lw.q_a_norm_w.d_ptr, g.m_qr, cfg_.mla_q_lora, cfg_.rms_eps, 0, g.stream);

        // --- DSA indexer (pass 1 only; full layers compute, shared layers reuse) ---
        const int32_t* sel = nullptr;
        int n_sel = 0;
        const bool full_indexer = !second && cfg_.indexer_full[static_cast<size_t>(phys)];
        if (full_indexer) {
            // Always store the key for later positions. Query and score weights
            // are only needed once the context exceeds the selection budget.
            run_gemv(gpu_idx, lw.idx_k, 0, g.xn, g.m_idxk, nullptr);
            cuda::dsa_store_k(g.m_idxk, lw.idx_kn_w.d_ptr, lw.idx_kn_b.d_ptr, g.m_idxk, lw.idx_cache,
                              pos, pos, static_cast<int>(cfg_.idx_dim), rope_dim,
                              cfg_.rms_eps, rbase, rscale, g.stream);
        }
        const int n_kv = pos + 1;
        const bool dense_prefix = optimize_glm54_ && n_kv <= cfg_.idx_top_k;
        if (dense_prefix) {
            sel = g.d_sel;
            n_sel = n_kv;
        } else if (full_indexer) {
            n_sel = static_cast<int>(std::min<int64_t>(n_kv, cfg_.idx_top_k));
            std::vector<float> h_scores;
            {
                run_gemv(gpu_idx, lw.idx_qb, 0, g.m_qr, g.m_idxq, nullptr);
                cuda::dsa_rope_q(g.m_idxq, static_cast<int>(cfg_.idx_heads), static_cast<int>(cfg_.idx_dim),
                                 rope_dim, pos, rbase, rscale, g.stream);
                run_gemv(gpu_idx, lw.idx_w, 0, g.xn, g.m_idxw, nullptr);
                cuda::scale_f32(g.m_idxw, 1.0f / std::sqrt(float(cfg_.idx_dim) * float(cfg_.idx_heads)),
                                static_cast<int>(cfg_.idx_heads), g.stream);
            }
            if (n_sel < n_kv) {
                cuda::dsa_scores(g.m_idxq, lw.idx_cache, g.m_idxw, g.attn_scores, pos,
                                 static_cast<int>(cfg_.idx_heads), static_cast<int>(cfg_.idx_dim), g.stream);
                h_scores.resize(static_cast<size_t>(n_kv));
                ck(cudaMemcpyAsync(h_scores.data(), g.attn_scores, h_scores.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, g.stream), "dsa scores D2H");
                ck(cudaStreamSynchronize(g.stream), "dsa scores sync");
            }
            const std::vector<int32_t> h_sel = strata::kernels::qsa::top_k_indices(
                h_scores.data(), n_kv, cfg_.idx_top_k, hp_lightcone_on());
            ck(cudaMemcpyAsync(g.d_mla_sel, h_sel.data(), h_sel.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, g.stream), "dsa sel H2D");
            sel = g.d_mla_sel;
            prev_sel_count = n_sel;
            prev_sel_gpu = static_cast<int>(gpu_idx);
        } else if (!second) {
            // shared layer: reuse the previous full layer's top-k (peer-copy if needed)
            if (prev_sel_gpu >= 0 && prev_sel_gpu != static_cast<int>(gpu_idx)) {
                ck(cudaMemcpyPeerAsync(g.d_mla_sel, g.gpu_id,
                                       gpus_[static_cast<size_t>(prev_sel_gpu)].d_mla_sel,
                                       gpus_[static_cast<size_t>(prev_sel_gpu)].gpu_id,
                                       static_cast<size_t>(prev_sel_count) * sizeof(int32_t), g.stream),
                   "dsa sel peer copy");
                prev_sel_gpu = static_cast<int>(gpu_idx);
            }
            sel = g.d_mla_sel;
            n_sel = prev_sel_count;
        } else {
            sel = lw.d_loop_sel;
            n_sel = lw.loop_sel_count;
        }
        if (!dense_prefix && !second && phys >= cfg_.loop_start && phys < cfg_.loop_end && sel != nullptr) {
            // capture this visit's effective selection for the second pass (same GPU)
            ck(cudaMemcpyAsync(lw.d_loop_sel, sel, static_cast<size_t>(n_sel) * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, g.stream), "dsa sel capture");
            lw.loop_sel_count = n_sel;
        }

        // --- kv path (store before attending: the current row is visible) ---
        run_gemv(gpu_idx, lw.wkv_a_mqa, 0, g.xn, g.m_kv, nullptr);
        __half* kdst = second ? lw.win_cache : lw.mla_k_cache;
        const int kslot = second ? (pos % static_cast<int>(swa_cap_)) : pos;
        cuda::mla_store_kv(g.m_kv, lw.kv_a_norm_w.d_ptr, kdst, kslot, pos,
                           kv_lora, rope_dim, cfg_.rms_eps, rbase, rscale, g.stream);

        if (trace_enabled_) {
            ck(cudaStreamSynchronize(g.stream), "trace sync");
            // trace the STORED cache row (post norm + rope), matching the reference
            std::vector<__half> hrow(static_cast<size_t>(row_width));
            ck(cudaMemcpy(hrow.data(), kdst + static_cast<int64_t>(kslot) * row_width,
                          hrow.size() * sizeof(__half), cudaMemcpyDeviceToHost), "trace kv D2H");
            double s2 = 0.0;
            float mx2 = 0.0f;
            for (auto v : hrow) {
                const float f = __half2float(v);
                s2 += static_cast<double>(f);
                mx2 = std::fmax(mx2, std::fabs(f));
            }
            std::fprintf(stderr, "TRACE mla-kv visit=%d phys=%d second=%d sum=%.8e max=%.8e\n",
                         pos, phys, second ? 1 : 0, s2, mx2);
        }

        // --- q_b + per-head absorbed q_nope (one batched launch for all heads) ---
        run_gemv(gpu_idx, lw.wq_b, 0, g.m_qr, g.m_qb, nullptr);
        cuda::mla_rope_q_pe(g.m_qb, n_head, qk_head, nope, rope_dim, pos, rbase, rscale, g.stream);
        {
            const DevTensor& Wk = lw.w_k_b;
            const void* wptr = Wk.d_ptr;
            if (wptr == nullptr) {
                // streamed weight: stage the whole tensor (the slice loop stays as fallback)
                auto& gw = gpus_[gpu_idx];
                if (Wk.bytes <= gw.stream_buf_bytes) {
                    ck(cudaMemcpyAsync(gw.stream_buf, Wk.h_ptr, Wk.bytes, cudaMemcpyHostToDevice, gw.stream),
                       "stream k_b H2D");
                    wptr = gw.stream_buf;
                }
            }
            if (wptr != nullptr &&
                cuda::gemv_sliced_f32(Wk.qtype, wptr, static_cast<int64_t>(Wk.slice_bytes),
                                      g.m_qb, qk_head, g.m_abs, kv_lora,
                                      cfg_.mla_kv_lora, cfg_.mla_qk_nope, n_head, g.stream)) {
                // batched path taken
            } else {
                for (int h = 0; h < n_head; ++h) {
                    run_gemv(gpu_idx, lw.w_k_b, h, g.m_qb + static_cast<int64_t>(h) * qk_head,
                             g.m_abs + static_cast<int64_t>(h) * kv_lora, nullptr);
                }
            }
        }
        cuda::mla_assemble_q(g.m_abs, g.m_qb, g.m_qcur, n_head, kv_lora, nope, rope_dim, g.stream);
        if (trace_enabled_) {
            ck(cudaStreamSynchronize(g.stream), "trace sync");
            trace_vec("mla-qr", pos, phys, second, g.m_qr, static_cast<int>(cfg_.mla_q_lora));
            trace_vec("mla-qb", pos, phys, second, g.m_qb, n_head * qk_head);
            trace_vec("mla-abs", pos, phys, second, g.m_abs, n_head * kv_lora);
            if (phys == 0 && !second) {
                std::vector<float> hb(static_cast<size_t>(qk_head)), ha(static_cast<size_t>(kv_lora));
                ck(cudaMemcpy(hb.data(), g.m_qb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "probe qb");
                ck(cudaMemcpy(ha.data(), g.m_abs, ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "probe abs");
                std::fprintf(stderr, "PROBE qb0[0..4] = %.6e %.6e %.6e %.6e\n",
                             hb[0], hb[1], hb[2], hb[3]);
                std::fprintf(stderr, "PROBE abs0[0..4] = %.6e %.6e %.6e %.6e\n",
                             ha[0], ha[1], ha[2], ha[3]);
                std::fprintf(stderr, "PROBE k_b geo: cols=%lld rows=%lld slices=%lld row_bytes=%zu qtype=%d\n",
                             (long long)lw.w_k_b.cols, (long long)lw.w_k_b.rows,
                             (long long)lw.w_k_b.n_slices, lw.w_k_b.row_bytes, lw.w_k_b.qtype);
            }
        }

        // --- attention over the base bank (+ the second-pass window) ---
        const int win_start = second ? static_cast<int>(std::max<int64_t>(0, pos - swa_cap_ + 1)) : 0;
        cuda::mla_attn_decode_f32(g.m_qcur, lw.mla_k_cache, sel, n_sel,
                                  second ? lw.win_cache : nullptr, win_start, pos,
                                  static_cast<int>(swa_cap_), row_width, g.mla_scores, g.m_c,
                                  n_head, kv_lora, kq_scale, g.stream);

        // --- value projection per head (one batched launch), then wo ---
        {
            const DevTensor& Wv = lw.w_v_b;
            const void* wptr = Wv.d_ptr;
            if (wptr == nullptr) {
                auto& gw = gpus_[gpu_idx];
                if (Wv.bytes <= gw.stream_buf_bytes) {
                    ck(cudaMemcpyAsync(gw.stream_buf, Wv.h_ptr, Wv.bytes, cudaMemcpyHostToDevice, gw.stream),
                       "stream v_b H2D");
                    wptr = gw.stream_buf;
                }
            }
            if (wptr == nullptr ||
                !cuda::gemv_sliced_f32(Wv.qtype, wptr, static_cast<int64_t>(Wv.slice_bytes),
                                       g.m_c, kv_lora, g.m_out, cfg_.mla_v_head,
                                       cfg_.mla_v_head, cfg_.mla_kv_lora, n_head, g.stream)) {
                for (int h = 0; h < n_head; ++h) {
                    run_gemv(gpu_idx, lw.w_v_b, h, g.m_c + static_cast<int64_t>(h) * kv_lora,
                             g.m_out + static_cast<int64_t>(h) * static_cast<int>(cfg_.mla_v_head), nullptr);
                }
            }
        }
        run_gemv(gpu_idx, lw.wo, 0, g.m_out, g.delta, nullptr);
        if (trace_enabled_) {
            ck(cudaStreamSynchronize(g.stream), "trace sync");
            trace_vec("mla-qcur", pos, phys, second, g.m_qcur, n_head * row_width);
            trace_vec("mla-attnout", pos, phys, second, g.m_out, n_head * static_cast<int>(cfg_.mla_v_head));
            trace_vec("mla-delta", pos, phys, second, g.delta, static_cast<int>(cfg_.n_embd));
        }
    }

    void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out, int32_t next_token_hint, bool need_logits) {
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

        if (cfg_.is_mla) {
#ifdef _WIN32
            // Warm only the predicted embedding row. The verified ID always selects the actual row.
            if (optimize_glm54_ && next_token_hint >= 0 && next_token_hint < cfg_.n_vocab) {
                WIN32_MEMORY_RANGE_ENTRY row{};
                row.VirtualAddress = const_cast<uint8_t*>(emb_.h_ptr + static_cast<size_t>(next_token_hint) * emb_.row_bytes);
                row.NumberOfBytes = emb_.row_bytes;
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &row, 0);
            }
#endif
            forward_glm54(token_id, cur_gpu, pos, logits_out, next_token_hint, need_logits);
            return;
        }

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
                std::vector<float> scored;
                scored.reserve(static_cast<size_t>(n_kv));
                for (int64_t b = 0; b < n_complete; ++b) {
                    const float* kp = lw.qsa_pooled.data() + static_cast<size_t>(b * idim);
                    float sc = 0.0f;
                    for (int64_t ih = 0; ih < inh; ++ih) {
                        const float d = strata_cpu_dot_f32(h_iq.data() + static_cast<size_t>(ih * idim), kp, idim);
                        const float rval = (d > 0.0f) ? d : 0.0f;
                        sc += h_iw.empty() ? rval : (h_iw[static_cast<size_t>(ih)] * rval);
                    }
                    scored.insert(scored.end(), static_cast<size_t>(r), sc);
                }
                scored.resize(static_cast<size_t>(n_kv), 1e9f);
                const auto sel = strata::kernels::qsa::top_k_indices(scored.data(), n_kv, width, false);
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
        if (trace_enabled_ && cfg_.is_mla) {
            std::fprintf(stderr, "TRACE moe pos=%d phys=%d experts=", static_cast<int>(pos_), static_cast<int>(phys_));
            for (int64_t i = 0; i < k; ++i) {
                std::fprintf(stderr, " %d:%.6f", static_cast<int>(idx[static_cast<size_t>(i)]),
                             static_cast<double>(weights[static_cast<size_t>(i)]));
            }
            std::fprintf(stderr, "\n");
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
                                       int64_t max_ctx, const std::vector<int>& gpu_ids, bool optimize_glm54)
    : impl_(std::make_unique<Impl>(model, cfg, max_ctx, gpu_ids, optimize_glm54)) {}

GpuUniversalRunner::~GpuUniversalRunner() = default;

void GpuUniversalRunner::attach_ple(std::shared_ptr<PleSidecar> ple) { impl_->attach_ple(std::move(ple)); }

void GpuUniversalRunner::reset_state() { impl_->reset_state(); }

void GpuUniversalRunner::forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out, int32_t next_token_hint, bool need_logits) {
    impl_->forward_token(token_id, pos, logits_out, next_token_hint, need_logits);
}

std::string GpuUniversalRunner::summary() const { return impl_->summary(); }

}  // namespace strata::universal
