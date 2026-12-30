#pragma once
// qwen4_load.cuh — loads all weights of Qwen4-35B-A3B from its GGUF file into one block of device memory and fills qwen4_weights.hpp.
//
//   gguf::Model file;  file.open({path}, gguf::Parts::kMayBeMissing);
//   gguf::Uploader up;                                         // owns the memory: keep it as long as the weights are used
//   qwen4::Weights w;  std::string error;
//   if (!qwen4::load_qwen4(file, &up, &w, &error)) ...
// The n-gram table itself (41 GB) stays on the host. Every tensor is checked for its shape; the types are left to the caller, whose kernels know them.
#include "gguf_upload.cuh"
#include "qwen4_weights.hpp"

namespace strata::qwen4 {

namespace detail {

class LayerLoader {
  public:
    LayerLoader(const gguf::Model& file, gguf::Uploader* up, bool experts_stay) : file_(file), up_(*up), stay_(experts_stay) {}
    std::string error;

    bool matrix(const std::string& where, const std::vector<const char*>& names, int N, int K, Matrix* out) {
        gguf::Tensors parts;
        gguf::Matrix m;
        if (!collect(where, names, &parts)) return false;
        if (!up_.matrix(parts, &m)) return fail(up_.error());
        if (m.N != N || m.K != K || parts[0]->matrices() != 1) return fail(parts[0]->name + ": " + std::to_string(m.N) + " x " + std::to_string(m.K) + " instead of " + std::to_string(N) + " x " + std::to_string(K));
        *out = {m.data, m.type_id, m.N, m.K};
        return true;
    }
    bool experts(const std::string& where, const std::vector<const char*>& names, int N, int K, Experts* out) {
        gguf::Tensors parts;
        gguf::Experts e;
        if (!collect(where, names, &parts)) return false;
        if (parts[0]->N() * parts.size() != static_cast<std::uint64_t>(N) || parts[0]->K() != static_cast<std::uint64_t>(K) || parts[0]->matrices() != static_cast<std::uint64_t>(kExperts)) return fail(parts[0]->name + " has an unexpected shape");
        if (stay_) {  // Task 27: only type and shape, the bytes stay in the file. The checks that the upload would make
            for (const gguf::Tensor* t : parts) {
                if (t->type_id != parts[0]->type_id || t->N() != parts[0]->N() || t->K() != parts[0]->K() || t->matrices() != parts[0]->matrices())
                    return fail(t->name + " and " + parts[0]->name + " have different types or shapes and cannot be one matrix");
                if (t->data == nullptr) return fail("tensor " + t->name + " is missing: its part of the file is not open");
            }
            *out = {nullptr, parts[0]->type_id, N, K, kExperts};
            return true;
        }
        if (!up_.experts(parts, &e)) return fail(up_.error());
        if (e.N != N || e.K != K || e.count != kExperts) return fail(parts[0]->name + " and its other parts have " + std::to_string(e.N) + " rows instead of " + std::to_string(N));  // the check above knows only the first part
        *out = {e.ptr, e.type_id, e.N, e.K, e.count};
        return true;
    }
    // FP32 values. A BF16 tensor is widened, which is exact.
    bool values(const std::string& name, std::uint64_t count, const float** out) {
        const gguf::Tensor* t = file_.find(name);
        if (t == nullptr || t->data == nullptr) return fail("tensor " + name + " is missing");
        if (t->dims[0] * t->dims[1] * t->matrices() != count || (t->type_id != kF32 && t->type_id != kBF16)) return fail(name + " has an unexpected shape or type");
        const std::uint8_t* at = nullptr;
        std::vector<float> wide;
        if (t->type_id == kBF16) {
            wide.resize(static_cast<std::size_t>(count));
            for (std::size_t i = 0; i < wide.size(); ++i) {
                const std::uint32_t bits = (t->data[2 * i] | static_cast<std::uint32_t>(t->data[2 * i + 1]) << 8) << 16;
                std::memcpy(&wide[i], &bits, 4);
            }
        }
        if (!up_.bytes(wide.empty() ? static_cast<const void*>(t->data) : wide.data(), static_cast<std::size_t>(count) * 4, &at)) return fail(up_.error());
        *out = reinterpret_cast<const float*>(at);
        return true;
    }

  private:
    bool fail(const std::string& why) {
        error = why;
        return false;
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
    bool stay_;
};

}  // namespace detail

// accept: types without a kernel in the pack for which the caller has one (Q5_K, IQ1_S, IQ1_M in the public IQ builds).
// experts_stay: for a card that cannot hold all experts. They are not copied: Experts::ptr is null, only type and shape are entered, and the caller brings the experts of every step to the card
// and sets the pointers. A decoder that launches them without that is refused by the kernels.
inline bool load_qwen4(const gguf::Model& file, gguf::Uploader* up, Weights* w, std::string* error, const std::vector<std::uint32_t>& accept = {kQ5_K, kIQ1_S, kIQ1_M}, bool experts_stay = false) {
    *w = Weights();
    const auto fail = [&](const std::string& why) {
        *error = why;
        return false;
    };
    std::string arch;
    int blocks = 0, draft = 0;
    if (!file.text("general.architecture", &arch) || arch != "qwen4exp" || !file.number("qwen4exp.block_count", &blocks)) return fail("this is not a file of Qwen4");
    file.number("qwen4exp.nextn_predict_layers", &draft);
    if (blocks - draft != kLayers) return fail("the model has " + std::to_string(blocks - draft) + " layers instead of 40");
    std::size_t room = std::size_t{64} << 20;
    for (const gguf::Tensor& t : file.tensors()) {
        if (experts_stay && t.name.find("_exps.") != std::string::npos) continue;
        if (t.name.compare(0, 7, "blk.40.") != 0) room += static_cast<std::size_t>(t.bytes) * (t.name.find("ple_conv1d") != std::string::npos ? 2 : 1) + 256 * static_cast<std::size_t>(t.matrices()) + 256;
    }
    if (!up->init(room)) return fail(up->error());
    for (std::uint32_t type : accept) up->accept(type);

    detail::LayerLoader in(file, up, experts_stay);
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        Layer& y = w->layer[l];
        y.linear = file.find(b + "attn_qkv_gate.weight") != nullptr;
        bool good = in.matrix(b, {"hc_attn_down_inject"}, 260, 8192, &y.attn_down) && in.matrix(b, {"hc_ffn_down_inject"}, 260, 8192, &y.ffn_down_read) && in.matrix(b, {"hc_attn_up"}, 8192, 256, &y.attn_up) &&
                    in.matrix(b, {"hc_ffn_up"}, 8192, 256, &y.ffn_up_read) && in.values(b + "hc_attn_norm.weight", 8192, &y.attn_norm) && in.values(b + "hc_ffn_norm.weight", 8192, &y.ffn_norm);
        if (y.linear) {
            good = good && in.matrix(b, {"attn_qkv_gate"}, 12288, 2048, &y.qkv_gate) && in.matrix(b, {"ssm_beta_alpha"}, 64, 2048, &y.beta_alpha) && in.matrix(b, {"ssm_out"}, 2048, 4096, &y.ssm_out) &&
                   in.values(b + "ssm_conv1d.weight", 4 * 8192, &y.conv) && in.values(b + "ssm_a", 32, &y.a) && in.values(b + "ssm_dt.bias", 32, &y.dt) && in.values(b + "ssm_norm.weight", 128, &y.ssm_norm);
        } else {
            good = good && in.matrix(b, {"attn_q"}, 8192, 2048, &y.q_gate) && in.matrix(b, {"attn_k", "attn_v", "indexer.q_proj", "indexer.k_proj"}, 1664, 2048, &y.kv_index) && y.kv_index.type == kBF16 &&
                   in.matrix(b, {"attn_output"}, 2048, 4096, &y.attn_output) && in.values(b + "attn_q_norm.weight", 256, &y.q_norm) && in.values(b + "attn_k_norm.weight", 256, &y.k_norm) &&
                   in.values(b + "indexer.q_norm.weight", 128, &y.index_q_norm) && in.values(b + "indexer.k_norm.weight", 128, &y.index_k_norm);
            y.kv = {y.kv_index.data, kBF16, 1024, 2048};
            y.index_qk = {y.kv_index.data + std::size_t{1024} * 2048 * 2, kBF16, 640, 2048};
        }
        good = good && in.matrix(b, {"ffn_gate_inp", "ffn_gate_inp_shexp"}, 257, 2048, &y.router) && in.experts(b, {"ffn_gate_exps", "ffn_up_exps"}, 1024, 2048, &y.gate_up) &&
               in.experts(b, {"ffn_down_exps"}, 2048, 512, &y.down) && in.matrix(b, {"ffn_gate_shexp", "ffn_up_shexp"}, 1024, 2048, &y.shared_gate_up) && in.matrix(b, {"ffn_down_shexp"}, 2048, 512, &y.shared_down);
        if (!good) return fail(in.error.empty() ? b + "attn_k, attn_v and the indexer have to be BF16" : in.error);
    }

    Ngram& n = w->ngram;
    n.layer = 1;
    bool good = in.matrix("blk.1.", {"ple_key", "ple_value"}, 10240, 2048, &n.key_value) && in.values("blk.1.ple_norm_key.weight", 8192, &n.norm_key) && in.values("blk.1.ple_norm_query.weight", 8192, &n.norm_query) &&
                in.values("blk.1.ple_norm_conv.weight", 8192, &n.norm_conv) && in.values("blk.1.ple_conv1d.weight", 4 * 8192, &n.conv) && in.matrix("", {"token_embd"}, kVocab, 2048, &w->embedding) &&
                in.matrix("", {"output_hc_down"}, 256, 8192, &w->out_down) && in.matrix("", {"output_hc_up"}, 8192, 256, &w->out_up) && in.values("output_hc_norm.weight", 8192, &w->out_norm) &&
                in.matrix("", {"output"}, kVocab, 2048, &w->output);
    if (!good) return fail(in.error);
    bool numbers = file.number("qwen4exp.ple.eos_token_id", &n.eos);
    for (int i = 0; i < 3; ++i) numbers = numbers && file.number("qwen4exp.ple.layer_multipliers", &n.multipliers[i], static_cast<std::uint64_t>(i));
    for (int i = 0; i < 16; ++i) numbers = numbers && file.number("qwen4exp.ple.head_offsets", &n.offsets[i], static_cast<std::uint64_t>(i)) && file.number("qwen4exp.ple.head_vocab_sizes", &n.primes[i], static_cast<std::uint64_t>(i));
    if (!numbers) return fail("the numbers of the n-gram hash are missing in the metadata");
    if (!up->finish()) return fail(up->error());
    w->bytes = up->used();
    return true;
}

}  // namespace strata::qwen4
