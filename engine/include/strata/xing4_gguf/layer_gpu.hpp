// Xing4.0-29B-A4B's decoder layer on CUDA: mHC around MLA, then mHC around dense FFN or standard MoE.
#pragma once

#include "strata/xing4_gguf/mat.hpp"
#include "strata/xing4_gguf/moe_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::xing4_0 {

struct LayerGpuShape {
    int n_tok = 0;
    int n_embd = 0;
    int hc = 0;
    float rms_eps = 1.0e-6f;
    int sinkhorn_iters = 20;
    float hc_eps = 1.0e-6f;
    float clamp_min = -30.0f;
    float clamp_max = 30.0f;
    int n_head = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int qk_nope = 0;
    int qk_rope = 0;
    int v_head = 0;
    int n_ff = 0;          ///< dense MLP width, or routed expert width
    int n_expert = 0;      ///< 0 = dense layer
    int top_k = 0;
    int n_shared_ff = 0;
    float routed_scale = 2.0f;
    float kq_scale = 0.0f; ///< 0 = 1/sqrt(qk_nope + qk_rope)
    float rope_base = 1.0e4f;
    int n_kv = 0;          ///< visible cache slots for the attention scratch; 0 = n_tok
    int kv_stride = 0;     ///< slots between token rows in the cache; 0 = n_kv
    bool mla_prefill_unabsorbed = false;  ///< strict unabsorbed attention: absorbed scratch is not reserved
    int layer_index = -1;  ///< only names the XING4_DEBUG_LAYER dumps
    const MoeStage* moe_stage = nullptr;  ///< upload only the routed experts after the router runs
};

struct LayerGpuWeights {
    const void* attn_hc_fn = nullptr;
    int attn_hc_fn_type = 0;
    const float* attn_hc_base = nullptr;
    const float* attn_hc_scale = nullptr;
    const float* attn_norm = nullptr;
    const void* q_a_weight = nullptr;
    int q_a_type = 0;
    const float* q_a_norm = nullptr;
    const void* q_b_weight = nullptr;
    int q_b_type = 0;
    const void* kv_a_weight = nullptr;
    int kv_a_type = 0;
    const float* kv_a_norm = nullptr;
    const void* k_b_weight = nullptr;  ///< quantised per-head [n_head][qk_nope][kv_lora]
    int k_b_type = 0;
    const void* v_b_weight = nullptr;  ///< quantised per-head [n_head][v_head][kv_lora]
    int v_b_type = 0;
    const void* o_weight = nullptr;
    int o_type = 0;

    const void* ffn_hc_fn = nullptr;
    int ffn_hc_fn_type = 0;
    const float* ffn_hc_base = nullptr;
    const float* ffn_hc_scale = nullptr;
    const float* ffn_norm = nullptr;
    const void* dense_gate = nullptr;
    const void* dense_up = nullptr;
    const void* dense_down = nullptr;
    int dense_type = 0;
    MoeGpuWeights moe{};
};

std::size_t layer_gpu_scratch_bytes(const LayerGpuShape& shape);

/// Opt-in CUDA Graph replay of the attention half of a decode layer (see layer_gpu.cu).  Owned by the model;
/// null keeps every call on the eager path.
struct LayerGpuGraphs;

/// Allocate / release the graph cache.  A HIP build returns a cache that never captures (the pointer may still
/// be passed; layer_forward ignores it there).
LayerGpuGraphs* layer_gpu_graphs_new();
void layer_gpu_graphs_free(LayerGpuGraphs* graphs);

/// `cos`/`sin` are not needed here: the process YaRN config is consumed by rope_norm through rope_base.
/// `positions` is the device [n_tok] absolute position array. `kv_cmpr`/`k_pe` are the current block's cache
/// rows (or this chunk's projected rows when no cache is used); `n_kv` is the number of visible slots.
/// `ids`/`weights` are caller-owned device arrays [n_tok*top_k], unused for a dense layer.
bool layer_forward(const float* streams, const int32_t* positions, const int32_t* kv_pos, const void* kv_cmpr,
                   const void* k_pe, int kv_format, int n_kv, int kv_stride, const LayerGpuWeights& weights,
                   const LayerGpuShape& shape, float* out_streams, int32_t* ids, float* topk_weights, void* scratch,
                   void* stream, xing4_0::MatCtx* mc = nullptr, bool kv_pos_dense = false,
                   const int32_t* d_n_kv = nullptr, LayerGpuGraphs* graphs = nullptr);

/// STRATA_XING4_STAGE_PROFILE=1: print the attention / FFN / tail time of the layers since the previous call,
/// then clear it. Recording per layer waits for that layer's final event, so use it for shares, not for a
/// production benchmark. Off by default.
void layer_stage_dump();

}  // namespace strata::xing4_0
