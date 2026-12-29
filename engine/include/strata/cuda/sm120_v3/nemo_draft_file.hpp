#pragma once
// nemo_draft_file.hpp — finds the tensors of NemoChonk's draft file (mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) for nemo_draft_load.cuh and checks type and shape of each.
//   strata::gguf::Model m;  m.open({path});   nemo_draft::File f;  std::string error;   if (!nemo_draft::find_tensors(m, &f, &error)) ...
// The addresses point into the mapped file: keep the Model open until build_layer() has returned. Not needed: the file's own embedding, output matrix and tokenizer.
#include "gguf_loader.hpp"
#include "nemo_draft_load.cuh"

#include <string>

namespace strata::cuda::sm120_v3::nemo_draft {

inline bool find_tensors(const gguf::Model& m, File* out, std::string* error) {
    const auto get = [&](const char* name, const char* type, int rows, int columns, int matrices) -> const std::uint8_t* {
        const std::string full = std::string("blk.40.") + name;
        const gguf::Tensor* t = m.find(full);
        const auto is = [](std::uint64_t have, int want) { return have == static_cast<std::uint64_t>(want); };
        if (t != nullptr && t->data != nullptr && t->is(type) && is(t->K(), columns) && is(t->N(), rows) && is(t->matrices(), matrices)) return t->data;
        if (error->empty()) *error = full + (t == nullptr ? " is missing" : " has another type or shape");
        return nullptr;
    };
    const auto q8 = [&](const char* name, int rows, int columns) { return get(name, "Q8_0", rows, columns, 1); };
    const auto f32 = [&](const char* name, int rows, int columns) { return reinterpret_cast<const float*>(get(name, "F32", rows, columns, 1)); };
    error->clear();
    File f{};
    f.up_exps = get("ffn_up_exps.weight", "MXFP4", kWidth, kLatent, kExperts), f.down_exps = get("ffn_down_exps.weight", "MXFP4", kLatent, kWidth, kExperts);
    f.eh = q8("nextn.eh_proj.weight", kDim, 2 * kDim), f.q = q8("attn_q.weight", kHeadsDim, kDim), f.k = q8("attn_k.weight", kRow, kDim), f.v = q8("attn_v.weight", kRow, kDim), f.out = q8("attn_output.weight", kDim, kHeadsDim);
    f.shared_up = q8("ffn_up_shexp.weight", kWidth, kDim), f.shared_down = q8("ffn_down_shexp.weight", kDim, kWidth), f.latent_down = q8("ffn_latent_down.weight", kLatent, kDim), f.latent_up = q8("ffn_latent_up.weight", kDim, kLatent);
    f.index_q = q8("indexer.attn_q_b.weight", kIndexQuery, kDim), f.index_k = q8("indexer.attn_k.weight", kIndexDim, kDim);
    f.index_w = f32("indexer.proj.weight", 4, kDim), f.router = f32("ffn_gate_inp.weight", kExperts, kDim);
    f.enorm = f32("nextn.enorm.weight", 1, kDim), f.hnorm = f32("nextn.hnorm.weight", 1, kDim), f.attn_norm = f32("attn_norm.weight", 1, kDim), f.moe_norm = f32("ffn_pre_exp_norm.weight", 1, kDim);
    f.ffn_norm = f32("ffn_norm.weight", 1, kDim), f.routed_norm = f32("ffn_routed_norm.weight", 1, kLatent), f.head_norm = f32("nextn.shared_head_norm.weight", 1, kDim);
    f.index_q_norm = f32("indexer.q_norm.weight", 1, kDim), f.index_q_bias = f32("indexer.q_norm.bias", 1, kDim), f.index_k_norm = f32("indexer.k_norm.weight", 1, kIndexDim), f.index_k_bias = f32("indexer.k_norm.bias", 1, kIndexDim);
    f.router_bias = f32("exp_probs_b.bias", 1, kExperts);
    *out = f;
    return error->empty();
}

}  // namespace strata::cuda::sm120_v3::nemo_draft
