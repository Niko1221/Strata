// forward: CPU reference forward for a Nemotron 3.5 Lightning trunk.
// src/nemotron/nemotron_forward.hpp - CPU reference forward for a Nemotron 3.5 Lightning trunk.
// One token at a time (prefill = repeated step); Mamba-2 conv/ssm state per mamba layer, K/V pool
// per attention layer (NoPE: the rope fields in the metadata are not used by the architecture).
#pragma once

#include <cstdint>
#include <vector>

#include "geometry/geometry.hpp"
#include "weights/weights.hpp"

namespace strata::nemotron {

class Forward {
public:
    /// Prepares the state buffers (zeroed). The Geometry and Weights must outlive this object.
    void init(const Geometry& g, const Weights& w);
    void reset();

    /// Runs one token through the trunk and fills logits() [n_vocab].
    void step(int32_t token);
    /// Sequential prefill helper (same as repeated step()).
    void step_many(const int32_t* tokens, int n) {
        for (int i = 0; i < n; ++i) step(tokens[i]);
    }

    const std::vector<float>& logits() const { return logits_; }
    const std::vector<float>& hidden() const { return x_; }
    int64_t pos() const { return pos_; }

private:
    void rmsnorm(const float* x, const float* w, float* y) const;
    void mamba(int64_t il, const float* xn, float* out);
    void attn(int64_t il, const float* xn, float* out);
    void moe(int64_t il, const float* xn, float* out);

    const Geometry* g_ = nullptr;
    const Weights* w_ = nullptr;
    int64_t pos_ = 0;

    std::vector<float> x_;        // n_embd, residual stream
    std::vector<float> xn_;       // n_embd, normalized
    std::vector<float> logits_;   // n_vocab

    // per-trunk-layer state (empty for layers that do not use it)
    std::vector<std::vector<float>> k_cache_, v_cache_;  // [pos * kv_dim]
    std::vector<std::vector<float>> conv_state_;         // (conv-1) * conv_dim
    std::vector<std::vector<float>> ssm_state_;          // head_dim * n_head * d_state

    // scratch
    std::vector<float> out_, proj_, xbc_, y_, hff_, tmp_, q_, k_, v_, scores_, attn_out_;
    std::vector<int> top_idx_;
    std::vector<float> router_, probs_;
};

}  // namespace strata::nemotron
