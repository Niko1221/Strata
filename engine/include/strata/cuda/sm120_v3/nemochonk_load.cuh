#pragma once
// nemochonk_load.cuh — loads all weights of NemoChonk-Nano-95B-A7B from its GGUF file into one block of device memory and fills nemochonk_weights.hpp.
//
//   gguf::Model file;  file.open({path});
//   gguf::Uploader up;                                         // owns the memory: keep it as long as the weights are used
//   nemochonk::Weights w;  std::string error;
//   if (!nemochonk::load_nemochonk(file, &up, &w, &error)) ...
// Every tensor is checked for its shape. Of the types, only those that a kernel depends on are checked here (BF16 and F32 where a struct comment says so).
#include "gguf_upload.cuh"
#include "nemochonk_weights.hpp"

namespace strata::nemochonk {

namespace detail {

class BlockLoader {
  public:
    BlockLoader(const gguf::Model& file, gguf::Uploader* up) : file_(file), up_(*up) {}
    std::string error;

    bool has(const std::string& name) const { return file_.find(name) != nullptr; }
    bool matrix(const std::string& where, const std::vector<const char*>& names, int N, int K, Matrix* out, int type = -1) {
        gguf::Tensors parts;
        gguf::Matrix m;
        if (!collect(where, names, &parts)) return false;
        if (parts[0]->matrices() != 1) return fail(parts[0]->name + " is not one matrix");
        if (!up_.matrix(parts, &m)) return fail(up_.error());
        if (m.N != N || m.K != K) return fail(parts[0]->name + ": " + std::to_string(m.N) + " x " + std::to_string(m.K) + " instead of " + std::to_string(N) + " x " + std::to_string(K));
        if (type >= 0 && m.type_id != static_cast<std::uint32_t>(type)) return fail(parts[0]->name + " has another type than its kernel reads");
        *out = {m.data, m.type_id, m.N, m.K};
        return true;
    }
    bool experts(const std::string& name, int N, int K, Experts* out) {
        const gguf::Tensor* t = file_.find(name);
        gguf::Experts e;
        if (t == nullptr) return fail("tensor " + name + " is missing");
        if (t->N() != static_cast<std::uint64_t>(N) || t->K() != static_cast<std::uint64_t>(K) || t->matrices() != static_cast<std::uint64_t>(kExperts)) return fail(name + " has an unexpected shape");
        if (!up_.experts({t}, &e)) return fail(up_.error());
        *out = {e.ptr, e.type_id, e.N, e.K, e.count};
        return true;
    }
    // FP32 values for the device.
    bool values(const std::string& name, std::uint64_t count, const float** out) {
        const std::uint8_t *data = floats(name, count), *at = nullptr;
        if (data == nullptr) return false;
        if (!up_.bytes(data, static_cast<std::size_t>(count) * 4, &at)) return fail(up_.error());
        *out = reinterpret_cast<const float*>(at);
        return true;
    }
    // Factors of the residual streams, for the host.
    bool factors(const std::string& name, float (&out)[kStreams]) {
        const std::uint8_t* data = floats(name, kStreams);
        if (data != nullptr) std::memcpy(out, data, sizeof(out));
        return data != nullptr;
    }
    bool write(const std::string& where, Write* out) {
        float m[kStreams * kStreams];
        const std::uint8_t* data = floats(where + "_mix.weight", kStreams * kStreams);
        if (data == nullptr || !factors(where + "_write.weight", out->write)) return false;
        std::memcpy(m, data, sizeof(m));
        for (int i = 0; i < kStreams * kStreams; ++i) {
            if (i % (kStreams + 1) == 0) out->mix[i / (kStreams + 1)] = m[i];
            else if (m[i] != 0.0f) return fail(where + "_mix is not diagonal: the kernels have no form for that");
        }
        return true;
    }

  private:
    bool fail(const std::string& why) {
        error = why;
        return false;
    }
    const std::uint8_t* floats(const std::string& name, std::uint64_t count) {
        const gguf::Tensor* t = file_.find(name);
        if (t == nullptr || t->data == nullptr) return fail("tensor " + name + " is missing"), nullptr;
        if (t->type_id != kF32 || t->bytes != 4 * count) return fail(name + " has an unexpected shape or type"), nullptr;
        return t->data;
    }
    bool collect(const std::string& where, const std::vector<const char*>& names, gguf::Tensors* parts) {
        for (const char* n : names) {
            const gguf::Tensor* t = file_.find(where + n + ".weight");
            if (t == nullptr) return fail("tensor " + where + n + ".weight is missing");
            parts->push_back(t);
        }
        return true;
    }
    const gguf::Model& file_;
    gguf::Uploader& up_;
};

}  // namespace detail

// embedding_on_device = false leaves the token embedding (1.61 GB) out: Weights::embedding.data is then null and the caller supplies it, for example as mapped memory.
inline bool load_nemochonk(const gguf::Model& file, gguf::Uploader* up, Weights* w, std::string* error, bool embedding_on_device = true) {
    *w = Weights();
    const auto fail = [&](const std::string& why) {
        *error = why;
        return false;
    };
    std::string arch;
    int blocks = 0;
    if (!file.text("general.architecture", &arch) || arch != "nemochonk" || !file.number("nemochonk.block_count", &blocks)) return fail("this is not a file of NemoChonk");
    if (blocks != kBlocks) return fail("the model has " + std::to_string(blocks) + " blocks instead of 40");
    std::size_t room = std::size_t{64} << 20;
    for (const gguf::Tensor& t : file.tensors()) {
        if (t.name != "token_embd.weight" || embedding_on_device) room += static_cast<std::size_t>(t.bytes) + 256 * static_cast<std::size_t>(t.matrices()) + 256;
    }
    if (!up->init(room)) return fail(up->error());
    for (std::uint32_t type : {kIQ1_S, kIQ1_M}) up->accept(type);

    detail::BlockLoader in(file, up);
    for (int l = 0; l < kBlocks; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        Block& y = w->block[l];
        y.linear = in.has(b + "ssm_conv1d.weight");
        y.ffn = in.has(b + "ffn_up_exps.weight") ? FeedForward::kExperts : in.has(b + "ffn_up.weight") ? FeedForward::kDense : FeedForward::kNone;
        bool good = in.factors(b + "hc_attn_read.weight", y.attn_read) && in.write(b + "hc_attn", &y.attn_write) && in.values(b + "attn_norm.weight", kHidden, &y.attn_norm);
        if (y.linear) {
            good = good && in.matrix(b, {"attn_q"}, kQueryRows, kHidden, &y.q) && in.matrix(b, {"attn_k"}, kKeyRows, kHidden, &y.k) && in.matrix(b, {"attn_v"}, kValueRows, kHidden, &y.v) &&
                   in.matrix(b, {"attn_gate"}, kGateRows, kHidden, &y.gate) && in.matrix(b, {"ssm_beta", "ssm_alpha"}, 96, kHidden, &y.beta_alpha, kBF16) && in.matrix(b, {"attn_output"}, kHidden, kGateRows, &y.output) &&
                   in.values(b + "ssm_conv1d.weight", 4 * 16896, &y.conv) && in.values(b + "ssm_a.weight", 24, &y.a) && in.values(b + "ssm_dt.bias", 24, &y.dt) && in.values(b + "ssm_norm.weight", kGateRows, &y.ssm_norm);
        } else {
            good = good && in.matrix(b, {"attn_q"}, 4096, kHidden, &y.q) && in.matrix(b, {"attn_k", "attn_v", "indexer.attn_k"}, 640, kHidden, &y.kv_index, kBF16) && in.matrix(b, {"indexer.attn_q_b"}, 512, kHidden, &y.index_q, kBF16) &&
                   in.matrix(b, {"indexer.proj"}, 4, kHidden, &y.index_weight, kF32) && in.matrix(b, {"attn_output"}, kHidden, 4096, &y.output) && in.values(b + "indexer.q_norm.weight", kHidden, &y.index_q_norm) &&
                   in.values(b + "indexer.q_norm.bias", kHidden, &y.index_q_bias) && in.values(b + "indexer.k_norm.weight", 128, &y.index_k_norm) && in.values(b + "indexer.k_norm.bias", 128, &y.index_k_bias);
        }
        if (y.ffn != FeedForward::kNone) {
            good = good && in.factors(b + "hc_ffn_read.weight", y.ffn_read) && in.write(b + "hc_ffn", &y.ffn_write) && in.values(b + "ffn_norm.weight", kHidden, &y.ffn_norm);
        }
        if (y.ffn == FeedForward::kDense) good = good && in.matrix(b, {"ffn_up"}, kDenseDim, kHidden, &y.up) && in.matrix(b, {"ffn_down"}, kHidden, kDenseDim, &y.down);
        if (y.ffn == FeedForward::kExperts) {
            good = good && in.factors(b + "hc_moe_read.weight", y.moe_read) && in.values(b + "ffn_pre_exp_norm.weight", kHidden, &y.moe_norm) && in.matrix(b, {"ffn_up_shexp"}, kExpertDim, kHidden, &y.up) &&
                   in.matrix(b, {"ffn_down_shexp"}, kHidden, kExpertDim, &y.down) && in.matrix(b, {"ffn_gate_inp"}, kExperts, kHidden, &y.router, kF32) && in.values(b + "exp_probs_b.bias", kExperts, &y.router_bias) &&
                   in.matrix(b, {"ffn_latent_down"}, kLatent, kHidden, &y.latent_down) && in.matrix(b, {"ffn_latent_up"}, kHidden, kLatent, &y.latent_up) && in.values(b + "ffn_routed_norm.weight", kLatent, &y.routed_norm) &&
                   in.experts(b + "ffn_up_exps.weight", kExpertDim, kLatent, &y.experts_up) && in.experts(b + "ffn_down_exps.weight", kLatent, kExpertDim, &y.experts_down);
        }
        if (!good) return fail(in.error);
    }
    if (embedding_on_device && !in.matrix("", {"token_embd"}, kVocab, kHidden, &w->embedding, kBF16)) return fail(in.error);
    if (!in.factors("hc_head_read.weight", w->head_read) || !in.values("output_norm.weight", kHidden, &w->out_norm) || !in.matrix("", {"output"}, kVocab, kHidden, &w->output)) return fail(in.error);
    if (!up->finish()) return fail(up->error());
    w->bytes = up->used();
    return true;
}

}  // namespace strata::nemochonk
