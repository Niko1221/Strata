#pragma once
// engine/src/glimmer/glimmer_config.hpp - engine configuration types shared by the CUDA and HIP
// implementations of GlimmerEngine, the CLI and the protocol helpers.  Deliberately free of CUDA
// headers so the shared translation units (glimmer_main.cpp, glimmer_protocol.hpp) build in a HIP
// or CPU-only tree without the CUDA include path.  Ported from cobra91/Strata-DualGPU PR #60
// (@aiordanescu); CudaError lives here for the same reason (the CLI rethrows it around ERR paths).
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {
struct GlimmerConfig {
    int n_layers = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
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

struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace strata::glimmer
