// weights: the trunk tensors of a Nemotron 3.5 Lightning GGUF, bound by name.
// src/nemotron/nemotron_weights.hpp - the trunk tensors of a Nemotron 3.5 Lightning GGUF, bound by name.
// Every layer is exactly one of: Mamba-2 mixer (recurrent), attention (NoPE GQA) or MoE; the
// nextn (blk.52) block is not part of the first port and is bound nowhere.
#pragma once

#include <string>
#include <vector>

#include "geometry/geometry.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

struct LayerWeights {
    const TensorInfo* attn_norm = nullptr;
    // Mamba-2 mixer
    const TensorInfo* ssm_in = nullptr;
    const TensorInfo* ssm_conv1d = nullptr;
    const TensorInfo* ssm_conv1d_b = nullptr;
    const TensorInfo* ssm_dt_b = nullptr;
    const TensorInfo* ssm_a = nullptr;
    const TensorInfo* ssm_d = nullptr;
    const TensorInfo* ssm_norm = nullptr;
    const TensorInfo* ssm_out = nullptr;
    // attention (NoPE)
    const TensorInfo* attn_q = nullptr;
    const TensorInfo* attn_k = nullptr;
    const TensorInfo* attn_v = nullptr;
    const TensorInfo* attn_output = nullptr;
    // MoE
    const TensorInfo* ffn_gate_inp = nullptr;
    const TensorInfo* exp_probs_b = nullptr;
    const TensorInfo* ffn_up_exps = nullptr;
    const TensorInfo* ffn_down_exps = nullptr;
    const TensorInfo* ffn_up_shexp = nullptr;
    const TensorInfo* ffn_down_shexp = nullptr;
    bool is_mamba = false;
    bool is_attn = false;
    bool is_moe = false;
    // nextn (MTP) block only (the entry at index n_trunk): the RMSNorm applied after the attention half
    // (post_attention_norm), the two input norms and the joint projection of [enorm(emb), hnorm(hidden)],
    // and the norm before the shared lm_head.
    const TensorInfo* post_attn_norm = nullptr;
    const TensorInfo* nextn_eh_proj = nullptr;
    const TensorInfo* nextn_enorm = nullptr;
    const TensorInfo* nextn_hnorm = nullptr;
    const TensorInfo* nextn_shared_head_norm = nullptr;
};

struct Weights {
    const GgufFile* file = nullptr;
    const TensorInfo* token_embd = nullptr;
    const TensorInfo* output_norm = nullptr;
    const TensorInfo* output = nullptr;
    // n_trunk trunk layers; when has_nextn the last entry is the nextn (MTP) block (block index n_trunk)
    std::vector<LayerWeights> layers;
    bool has_nextn = false;     // the GGUF carries the nextn block and its nextn.* tensors (g.nextn == 1)
};

/// Binds the trunk tensors and checks their shapes and quant types. Returns "" on success, else the reason.
std::string bind_weights(const GgufFile& f, const Geometry& g, Weights& w);

}  // namespace strata::nemotron
