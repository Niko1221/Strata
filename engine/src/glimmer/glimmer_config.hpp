#pragma once
#include "glimmer_plan.hpp"
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace strata::glimmer {
struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GlimmerConfig {
    int n_layers = kMuseGlimmerDescriptor.num_layers;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
    int vocab_size = kMuseGlimmerDescriptor.default_vocab_size;
    int sliding_window = kMuseGlimmerDescriptor.swa_window;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_softcap = 20.0f;
    float logit_scale = 1.0f;
    int bos_id = 200000;
    int eos_id = 200001;
    int eot_id = 200008;
    std::vector<uint8_t> sw_pattern; // 1 = sliding_attention (RoPE), 0 = full_attention (NoPE)
};

struct DFlashConfig {
    bool enabled = false;
    int n_layers = 5;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 16;
    int conv_kernel = 2;
    int conv_groups = 16;
    int selector_rank = 256;
    int selector_topk = 16;
    int mask_id = 201818;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> target_layers; // 1-based layer indices in GGUF (e.g. {2,14,26,38,50})
};

} // namespace strata::glimmer
