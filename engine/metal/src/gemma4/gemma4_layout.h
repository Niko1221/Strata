// metal/src/gemma4/gemma4_layout.h - Gemma 4 26B-A4B-IT GGUF geometry and per-expert
// byte layout, parsed from a gguf::File (see ../gguf_lite.h).
//
// This is the single unit the Metal engine consumes: it turns the GGUF header into
// executable geometry (which layers are sliding-window, head counts/dims, RoPE bases)
// and the byte ranges of every routed expert, without reading any weight values.
// No GPU, no Metal device, no model file needed beyond the already-open gguf::File.
//
// Fixed model this describes (unsloth gemma-4-26B-A4B-it-UD-Q4_K_S.gguf):
// 30 layers, hidden 2816, shared FFN 2112, routed FFN 704, 128 experts top-8,
// vocab 262144, sliding window 1024, final logit softcap 30.  Attention: 16 Q heads;
// sliding layers (5 of every 6, i.e. layer % 6 != 5) have 8 KV heads of dim 256,
// RoPE base 10000, and a separate attn_v.weight projection; full layers have 2 KV
// heads of dim 512, RoPE base 1000000, no attn_v.weight (V reuses the raw K
// projection), sharing one model-level rope_freqs.weight (256 proportional factors).
// Per-layer expert payloads: fused ffn_gate_up_exps (Q4_K, shape [2816, 1408, 128],
// gate rows then up rows) and ffn_down_exps (Q5_0 on layers 0-28, Q8_0 on layer 29,
// shape [704, 2816, 128]).  Anything else (dense 31B, E2B/E4B, Qwen, ...) fails
// validation because its shapes do not match; validation is never relaxed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf_lite.h"

namespace strata {
namespace metal_gemma4 {

// One layer's dense (non-expert) weights: raw gguf::Tensor views owned by the
// gguf::File the layout was parsed from (null only when validation failed, in
// which case parse() returns false).  Shapes are ggml order: shape[0] is the
// contiguous (row) dimension.
struct Gemma4Dense {
    const gguf::Tensor* attn_norm = nullptr;            // blk.L.attn_norm.weight [n_embd] F32
    const gguf::Tensor* attn_q = nullptr;               // blk.L.attn_q.weight [n_embd, 16*head_dim] Q8_0
    const gguf::Tensor* attn_q_norm = nullptr;          // blk.L.attn_q_norm.weight [head_dim] F32
    const gguf::Tensor* attn_k = nullptr;               // blk.L.attn_k.weight [n_embd, n_kv*head_dim] Q8_0
    const gguf::Tensor* attn_k_norm = nullptr;          // blk.L.attn_k_norm.weight [head_dim] F32
    const gguf::Tensor* attn_v = nullptr;               // blk.L.attn_v.weight [n_embd, n_kv*head_dim] Q8_0 (sliding layers only; full layers have none and reuse the raw K projection as V)
    const gguf::Tensor* attn_output = nullptr;          // blk.L.attn_output.weight [16*head_dim, n_embd] Q8_0
    const gguf::Tensor* post_attention_norm = nullptr;  // blk.L.post_attention_norm.weight [n_embd] F32
    const gguf::Tensor* ffn_norm = nullptr;             // blk.L.ffn_norm.weight [n_embd] F32 (shared pre-norm)
    const gguf::Tensor* ffn_gate = nullptr;             // blk.L.ffn_gate.weight [n_embd, 2112] Q8_0 (shared)
    const gguf::Tensor* ffn_up = nullptr;               // blk.L.ffn_up.weight [n_embd, 2112] Q8_0 (shared)
    const gguf::Tensor* ffn_down = nullptr;             // blk.L.ffn_down.weight [2112, n_embd] Q8_0 (shared)
    const gguf::Tensor* post_ffw_norm = nullptr;        // blk.L.post_ffw_norm.weight [n_embd] F32
    const gguf::Tensor* pre_ffw_norm_2 = nullptr;       // blk.L.pre_ffw_norm_2.weight [n_embd] F32 (routed pre-norm)
    const gguf::Tensor* post_ffw_norm_1 = nullptr;      // blk.L.post_ffw_norm_1.weight [n_embd] F32 (shared post-norm)
    const gguf::Tensor* post_ffw_norm_2 = nullptr;      // blk.L.post_ffw_norm_2.weight [n_embd] F32 (routed post-norm)
    const gguf::Tensor* ffn_gate_inp = nullptr;         // blk.L.ffn_gate_inp.weight [n_embd, 128] F32 (router)
    const gguf::Tensor* ffn_gate_inp_scale = nullptr;   // blk.L.ffn_gate_inp.scale [n_embd] F32
    const gguf::Tensor* ffn_down_exps_scale = nullptr;  // blk.L.ffn_down_exps.scale [128] F32 (per-expert down scale)
    const gguf::Tensor* layer_output_scale = nullptr;   // blk.L.layer_output_scale.weight [1] F32
    // No per-layer rope table: the file carries one model-level rope_freqs.weight.
};

// One layer's attention geometry plus its routed experts' byte layout.
struct Gemma4Layer {
    // --- attention geometry ---
    bool is_swa = false;        // true: sliding-window layer, false: full-attention layer
    uint32_t n_head = 0;        // query heads (16 on every layer)
    uint32_t n_head_kv = 0;     // KV heads: 8 on sliding layers, 2 on full layers
    uint32_t head_dim = 0;      // per-head dim: 256 on sliding layers, 512 on full layers
    uint32_t swa_window = 0;    // sliding-window length (1024) on SWA layers, 0 on full layers
    double rope_base = 0;       // RoPE base: 10000 on sliding layers, 1000000 on full layers
    uint32_t rope_dim = 0;       // RoPE dimension: 256 on sliding layers, 512 on full layers
    // --- fused routed-expert byte layout (ggml order: shape[0] is contiguous) ---
    // gate_up holds gate rows then up rows per expert: expert e's gate slice starts
    // at gate_up->offset + e * fused_stride, its up slice follows after gate_bytes.
    const gguf::Tensor* gate_up = nullptr;  // blk.L.ffn_gate_up_exps.weight [2816, 1408, 128] Q4_K
    const gguf::Tensor* down = nullptr;     // blk.L.ffn_down_exps.weight [704, 2816, 128] (Q5_0, Q8_0 on L29)
    uint64_t gate_bytes = 0;    // gs: one expert's gate slice = 704 * row_bytes(type, 2816)
    uint64_t up_bytes = 0;      // us: one expert's up slice (= gs)
    uint64_t fused_stride = 0;  // gs + us: byte distance between expert e and e+1 in gate_up
    uint64_t down_stride = 0;   // ds: = 2816 * row_bytes(down type, 704)
    uint64_t slot_bytes = 0;    // gs + us + ds: one expert's total source bytes (differs on layer 29)
    // --- dense weights (see Gemma4Dense) ---
    Gemma4Dense dense;

    // Absolute file offsets (add the GGUF mapping base to get pointers) of expert e's slices.
    uint64_t gate_offset(uint32_t e) const { return gate_up->offset + (uint64_t)e * fused_stride; }
    uint64_t up_offset(uint32_t e) const { return gate_offset(e) + gate_bytes; }
    uint64_t down_offset(uint32_t e) const { return down->offset + (uint64_t)e * down_stride; }
};

// Whole-model geometry and per-layer expert layouts.
struct Gemma4Layout {
    uint32_t n_layers = 0;    // 30
    uint32_t n_embd = 0;      // 2816
    uint32_t n_vocab = 0;     // 262144
    uint32_t n_expert = 0;    // 128
    uint32_t top_k = 0;       // 8
    uint32_t ffn_shared = 0;  // shared-expert width 2112
    uint32_t ffn_exp = 0;     // routed-expert width 704
    double final_softcap = 0;   // final logit softcapping (30)
    // Model-level dense weights: tied output head, so there is no output.weight.
    const gguf::Tensor* token_embd = nullptr;   // token_embd.weight [n_embd, n_vocab]
    const gguf::Tensor* output_norm = nullptr;  // output_norm.weight [n_embd]
    // One model-level rope table shared by all full layers (llama loads it
    // TENSOR_DUPLICATED): proportional RoPE factors, length head_dim/2 == 256.
    // Sliding layers use none.
    const gguf::Tensor* rope_freqs = nullptr;  // rope_freqs.weight [256]
    std::vector<Gemma4Layer> layers;  // size n_layers

    // Parses f; on success fills out and returns true.  On any mismatch returns
    // false with err naming the offending metadata key or tensor (never a bare
    // "mismatch").  The returned views borrow from f: f must outlive out.
    static bool parse(const gguf::File& f, Gemma4Layout& out, std::string& err);
};

}  // namespace metal_gemma4
}  // namespace strata
