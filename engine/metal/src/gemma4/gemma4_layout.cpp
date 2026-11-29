// metal/src/gemma4/gemma4_layout.cpp - see gemma4_layout.h.
#include "gemma4/gemma4_layout.h"

#include "ref_quant.h"

namespace strata {
namespace metal_gemma4 {
namespace {

// Expected geometry of gemma-4-26B-A4B-IT (see the header for the fixed file).
constexpr uint32_t kLayers = 30;
constexpr uint32_t kEmb = 2816;
constexpr uint32_t kFfnShared = 2112;
constexpr uint32_t kFfnExp = 704;
constexpr uint32_t kExperts = 128;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kVocab = 262144;
constexpr uint32_t kSwaWindow = 1024;
constexpr uint32_t kHeads = 16;
constexpr uint32_t kKvSwa = 8;
constexpr uint32_t kKvFull = 2;
constexpr uint32_t kDimSwa = 256;
constexpr uint32_t kDimFull = 512;
constexpr double kSoftcap = 30.0;
constexpr double kRopeBaseSwa = 10000.0;
constexpr double kRopeBaseFull = 1000000.0;

// A full layer sits at the end of every 6-layer group: 5 sliding + 1 full, 5 groups.
bool layer_is_swa(uint32_t l) { return l % 6 != 5; }

// Scalar-or-uniform-array check: geometry keys are usually scalars, but head counts
// may be stored per layer; accept either as long as every present value equals want.
// All checked values are integral (or exactly representable), so == is exact.
bool num_or_uniform_vec(const gguf::File& f, const char* key, double want, uint32_t n_expected) {
    auto it = f.meta_num.find(key);
    if (it != f.meta_num.end()) return it->second == want;
    auto jt = f.meta_num_vec.find(key);
    if (jt == f.meta_num_vec.end() || jt->second.size() != n_expected) return false;
    for (double v : jt->second)
        if (v != want) return false;
    return true;
}

// Optional scalar-or-array key: absent means "default to the spec value"; present
// values must all equal want.  Used for keys llama loads optionally.
bool opt_num_or_vec(const gguf::File& f, const char* key, double want) {
    auto it = f.meta_num.find(key);
    if (it != f.meta_num.end()) return it->second == want;
    auto jt = f.meta_num_vec.find(key);
    if (jt == f.meta_num_vec.end()) return true;
    if (jt->second.empty()) return false;
    for (double v : jt->second)
        if (v != want) return false;
    return true;
}

bool shape_is(const gguf::Tensor* t, std::initializer_list<uint64_t> want) {
    if (t->shape.size() != want.size()) return false;
    size_t i = 0;
    for (uint64_t d : want)
        if (t->shape[i++] != d) return false;
    return true;
}

}  // namespace

bool Gemma4Layout::parse(const gguf::File& f, Gemma4Layout& out, std::string& err) {
    out = Gemma4Layout();

    // Architecture gate: only gemma4 enters; Qwen and everything else stops here.
    {
        auto it = f.meta_str.find("general.architecture");
        const std::string arch = (it == f.meta_str.end()) ? "" : it->second;
        if (arch != "gemma4") {
            err = "gemma4 layout: general.architecture is '" + arch + "', want 'gemma4'";
            return false;
        }
    }
    // This model has no per-layer token embeddings; their presence means another model.
    if (f.find("per_layer_token_embd.weight") != nullptr) {
        err = "gemma4 layout: tensor 'per_layer_token_embd.weight' must be absent";
        return false;
    }
    // Shared KV layers: absent means 0 (the llama default); present must be 0.
    {
        auto it = f.meta_num.find("gemma4.attention.shared_kv_layers");
        if (it != f.meta_num.end() && it->second != 0.0) {
            err = "gemma4 layout: metadata 'gemma4.attention.shared_kv_layers' must be 0";
            return false;
        }
    }

    // Fixed-geometry scalars (error names the key).
    const struct {
        const char* key;
        double want;
    } nums[] = {
        {"gemma4.block_count", (double)kLayers},
        {"gemma4.embedding_length", (double)kEmb},
        {"gemma4.feed_forward_length", (double)kFfnShared},
        {"gemma4.expert_feed_forward_length", (double)kFfnExp},
        {"gemma4.expert_count", (double)kExperts},
        {"gemma4.expert_used_count", (double)kTopK},
        // No gemma4.vocab_size key in this file: the vocab is the embedding width.
        {"gemma4.attention.head_count", (double)kHeads},
        {"gemma4.attention.key_length", (double)kDimFull},
        {"gemma4.attention.key_length_swa", (double)kDimSwa},
        {"gemma4.attention.sliding_window", (double)kSwaWindow},
        {"gemma4.final_logit_softcapping", kSoftcap},
    };
    for (const auto& kv : nums) {
        if (!num_or_uniform_vec(f, kv.key, kv.want, kLayers)) {
            err = std::string("gemma4 layout: metadata '") + kv.key + "' does not match 26B-A4B-IT";
            return false;
        }
    }
    // value_length must agree with key_length when present (llama requires k == v).
    {
        auto it = f.meta_num.find("gemma4.attention.value_length");
        if (it != f.meta_num.end() && it->second != (double)kDimFull) {
            err = "gemma4 layout: metadata 'gemma4.attention.value_length' must equal key_length (512)";
            return false;
        }
        it = f.meta_num.find("gemma4.attention.value_length_swa");
        if (it != f.meta_num.end() && it->second != (double)kDimSwa) {
            err = "gemma4 layout: metadata 'gemma4.attention.value_length_swa' must equal key_length_swa (256)";
            return false;
        }
    }
    // RoPE bases/dims: absent defaults to spec; present must match spec.
    if (!opt_num_or_vec(f, "gemma4.rope.freq_base", kRopeBaseFull)) {
        err = "gemma4 layout: metadata 'gemma4.rope.freq_base' must be 1000000";
        return false;
    }
    if (!opt_num_or_vec(f, "gemma4.rope.freq_base_swa", kRopeBaseSwa)) {
        err = "gemma4 layout: metadata 'gemma4.rope.freq_base_swa' must be 10000";
        return false;
    }
    if (!opt_num_or_vec(f, "gemma4.rope.dimension_count", (double)kDimFull)) {
        err = "gemma4 layout: metadata 'gemma4.rope.dimension_count' must be 512";
        return false;
    }
    if (!opt_num_or_vec(f, "gemma4.rope.dimension_count_swa", (double)kDimSwa)) {
        err = "gemma4 layout: metadata 'gemma4.rope.dimension_count_swa' must be 256";
        return false;
    }

    // Per-layer KV-head counts and the SWA pattern.
    auto kv_it = f.meta_num_vec.find("gemma4.attention.head_count_kv");
    if (kv_it == f.meta_num_vec.end() || kv_it->second.size() != kLayers) {
        err = "gemma4 layout: metadata 'gemma4.attention.head_count_kv' must have 30 entries";
        return false;
    }
    auto pat_it = f.meta_num_vec.find("gemma4.attention.sliding_window_pattern");
    if (pat_it == f.meta_num_vec.end() || pat_it->second.size() != kLayers) {
        err = "gemma4 layout: metadata 'gemma4.attention.sliding_window_pattern' must have 30 entries";
        return false;
    }
    for (uint32_t l = 0; l < kLayers; ++l) {
        const double p = pat_it->second[l];
        if ((p != 0.0 && p != 1.0) || ((p != 0.0) != layer_is_swa(l))) {
            err = "gemma4 layout: metadata 'gemma4.attention.sliding_window_pattern' is not 5 sliding + 1 full x5";
            return false;
        }
        const double want_kv = (double)(layer_is_swa(l) ? kKvSwa : kKvFull);
        if (kv_it->second[l] != want_kv) {
            err = "gemma4 layout: metadata 'gemma4.attention.head_count_kv' must be 8 on sliding layers, 2 on full layers";
            return false;
        }
    }

    // Tensor lookup with exact-shape check; error names the tensor.
    auto req = [&](const std::string& name, std::initializer_list<uint64_t> shape,
                   const gguf::Tensor*& dst) -> bool {
        const gguf::Tensor* t = f.find(name);
        if (t == nullptr || !shape_is(t, shape)) {
            err = "gemma4 layout: tensor '" + name + "' missing or wrong shape";
            return false;
        }
        dst = t;
        return true;
    };

    Gemma4Layout lay;
    lay.n_layers = kLayers;
    lay.n_embd = kEmb;
    lay.n_vocab = kVocab;
    lay.n_expert = kExperts;
    lay.top_k = kTopK;
    lay.ffn_shared = kFfnShared;
    lay.ffn_exp = kFfnExp;
    lay.final_softcap = kSoftcap;
    // The vocab is the embedding width: this file has no gemma4.vocab_size key.
    {
        const gguf::Tensor* t = f.find("token_embd.weight");
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != kEmb || t->shape[1] != kVocab) {
            err = "gemma4 layout: tensor 'token_embd.weight' must be [2816, 262144]";
            return false;
        }
        lay.token_embd = t;
    }
    if (!req("output_norm.weight", {kEmb}, lay.output_norm)) return false;
    // One model-level rope table shared by all full layers (llama loads it
    // TENSOR_DUPLICATED); sliding layers use none.
    if (!req("rope_freqs.weight", {kDimFull / 2}, lay.rope_freqs)) return false;

    lay.layers.resize(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) {
        Gemma4Layer& ll = lay.layers[l];
        const bool swa = layer_is_swa(l);
        ll.is_swa = swa;
        ll.n_head = kHeads;
        ll.n_head_kv = swa ? kKvSwa : kKvFull;
        ll.head_dim = swa ? kDimSwa : kDimFull;
        ll.swa_window = swa ? kSwaWindow : 0;
        ll.rope_base = swa ? kRopeBaseSwa : kRopeBaseFull;
        ll.rope_dim = swa ? kDimSwa : kDimFull;
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t qn = (uint64_t)kHeads * ll.head_dim;    // 4096 sliding, 8192 full
        const uint64_t kvn = (uint64_t)ll.n_head_kv * ll.head_dim;  // 2048 sliding, 1024 full
        Gemma4Dense& d = ll.dense;
        if (!req(b + "attn_norm.weight", {kEmb}, d.attn_norm)) return false;
        if (!req(b + "attn_q.weight", {kEmb, qn}, d.attn_q)) return false;
        if (!req(b + "attn_q_norm.weight", {ll.head_dim}, d.attn_q_norm)) return false;
        if (!req(b + "attn_k.weight", {kEmb, kvn}, d.attn_k)) return false;
        if (!req(b + "attn_k_norm.weight", {ll.head_dim}, d.attn_k_norm)) return false;
        if (swa) {
            if (!req(b + "attn_v.weight", {kEmb, kvn}, d.attn_v)) return false;
        } else {
            d.attn_v = nullptr;
            if (f.find(b + "attn_v.weight") != nullptr) {
                err = "gemma4 layout: tensor '" + b + "attn_v.weight' must be absent on full layers";
                return false;
            }
        }
        if (!req(b + "attn_output.weight", {qn, kEmb}, d.attn_output)) return false;
        if (!req(b + "post_attention_norm.weight", {kEmb}, d.post_attention_norm)) return false;
        if (!req(b + "ffn_norm.weight", {kEmb}, d.ffn_norm)) return false;
        if (!req(b + "ffn_gate.weight", {kEmb, kFfnShared}, d.ffn_gate)) return false;
        if (!req(b + "ffn_up.weight", {kEmb, kFfnShared}, d.ffn_up)) return false;
        if (!req(b + "ffn_down.weight", {kFfnShared, kEmb}, d.ffn_down)) return false;
        if (!req(b + "post_ffw_norm.weight", {kEmb}, d.post_ffw_norm)) return false;
        if (!req(b + "pre_ffw_norm_2.weight", {kEmb}, d.pre_ffw_norm_2)) return false;
        if (!req(b + "post_ffw_norm_1.weight", {kEmb}, d.post_ffw_norm_1)) return false;
        if (!req(b + "post_ffw_norm_2.weight", {kEmb}, d.post_ffw_norm_2)) return false;
        if (!req(b + "ffn_gate_inp.weight", {kEmb, kExperts}, d.ffn_gate_inp)) return false;
        if (!req(b + "ffn_gate_inp.scale", {kEmb}, d.ffn_gate_inp_scale)) return false;
        if (!req(b + "ffn_down_exps.scale", {kExperts}, d.ffn_down_exps_scale)) return false;
        if (!req(b + "layer_output_scale.weight", {1}, d.layer_output_scale)) return false;

        // Fused routed experts: gate rows then up rows per expert in gate_up.
        if (!req(b + "ffn_gate_up_exps.weight", {kEmb, 2 * (uint64_t)kFfnExp, kExperts}, ll.gate_up))
            return false;
        if (!req(b + "ffn_down_exps.weight", {kFfnExp, kEmb, kExperts}, ll.down)) return false;
        if (!ref::block_known(ll.gate_up->type) || !ref::block_known(ll.down->type)) {
            err = "gemma4 layout: tensor '" + b + "ffn_gate_up_exps.weight' or '" + b +
                  "ffn_down_exps.weight' has an unknown block type";
            return false;
        }
        const int gbe = ref::block_elems(ll.gate_up->type);
        const int dbe = ref::block_elems(ll.down->type);
        // Row lengths must be whole blocks before row_bytes is used.
        if (gbe <= 0 || kEmb % (uint64_t)gbe != 0) {
            err = "gemma4 layout: tensor '" + b + "ffn_gate_up_exps.weight' row length is not a block multiple";
            return false;
        }
        if (dbe <= 0 || kFfnExp % (uint64_t)dbe != 0) {
            err = "gemma4 layout: tensor '" + b + "ffn_down_exps.weight' row length is not a block multiple";
            return false;
        }
        ll.gate_bytes = (uint64_t)kFfnExp * ref::row_bytes(ll.gate_up->type, (int)kEmb);
        ll.up_bytes = ll.gate_bytes;
        ll.fused_stride = ll.gate_bytes + ll.up_bytes;
        ll.down_stride = (uint64_t)kEmb * ref::row_bytes(ll.down->type, (int)kFfnExp);
        ll.slot_bytes = ll.fused_stride + ll.down_stride;
        // The payload must be exactly one stride per expert (catches transposed layouts).
        if (ll.gate_up->bytes != (uint64_t)kExperts * ll.fused_stride) {
            err = "gemma4 layout: tensor '" + b + "ffn_gate_up_exps.weight' size is not 128 expert strides";
            return false;
        }
        if (ll.down->bytes != (uint64_t)kExperts * ll.down_stride) {
            err = "gemma4 layout: tensor '" + b + "ffn_down_exps.weight' size is not 128 expert strides";
            return false;
        }
    }

    out = lay;
    return true;
}

}  // namespace metal_gemma4
}  // namespace strata
